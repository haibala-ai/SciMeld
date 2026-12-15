"""Reflexion: bounded ReAct trials, public-feedback evaluation and verbal memory.

Adapted from noahshinn/reflexion's ReactReflectAgent. The evaluator uses the
task and execution evidence. All roles share one resource ledger and trajectory.
"""

# MIT License
#
# Copyright (c) 2023 Noah Shinn
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import copy
from datetime import datetime, timezone
from pathlib import Path
import re
import time
import uuid

from scimeld.baselines.common.resources import TaskResources, ResourceLimit, remaining
from scimeld.baselines.common.session import SessionOptions
from scimeld.baselines.react.context import preview
from scimeld.baselines.react.runtime import run_react
from scimeld.baselines.common.metrics import task_metrics
from scimeld.interfaces import local_schema
from scimeld.utils.io import atomic_json

from .prompts import method_prompt


EVALUATION_SCHEMA = {
    "type": "object",
    "properties": {
        "success": {"type": "boolean"},
        "feedback": {"type": "string", "minLength": 1},
    },
    "required": ["success", "feedback"],
    "additionalProperties": False,
}
REFLECTION_SCHEMA = {
    "type": "object",
    "properties": {"reflection": {"type": "string", "minLength": 1, "maxLength": 8000}},
    "required": ["reflection"],
    "additionalProperties": False,
}


def run_reflexion(
    question,
    *,
    catalog,
    client,
    trace_dir,
    invoke=None,
    case_id="case",
    dataset="custom",
    inputs=None,
    files=None,
    answer_schema=None,
    max_iterations=None,
    max_calls=None,
    max_actions=8,
    max_discovery_calls=None,
    max_reasoning_turns=None,
    max_consecutive_thinks=None,
    max_protocol_errors=5,
    max_failures_per_action=0,
    max_identical_tool_steps=10,
    answer_schema_guard=True,
    protocol_schema_guard=True,
    task_timeout=7200,
    max_model_requests=400,
    tool_timeout=180,
    max_context_chars=200000,
    max_output_tokens=4096,
    max_trials=None,
    trial_max_steps=None,
    clock=time.monotonic,
):
    """Run bounded actor, review and reflection sessions on one caller-supplied task."""
    if answer_schema is not None:
        local_schema(answer_schema)
    if invoke is None:
        invoke = catalog.invoke
    if not isinstance(question, str) or not question.strip():
        raise ValueError("A nonempty question is required")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", case_id):
        raise ValueError("Unsafe task identifier")
    config = {
        "max_trials": 3,
        "trial_max_steps": 100,
        "review_max_steps": 3,
        "reflection_max_steps": 3,
        "memory_size": 3,
    }
    if max_trials is not None:
        config["max_trials"] = max_trials
    if trial_max_steps is not None:
        config["trial_max_steps"] = trial_max_steps
    if any(type(v) is not int or v < 1 for v in config.values()):
        raise ValueError("Reflexion configuration values must be positive integers")
    resources = TaskResources(max_model_requests, task_timeout, clock)
    started = resources.started
    run_id = case_id + "-" + uuid.uuid4().hex[:12]
    path = Path(trace_dir) / run_id / "trajectory.json"
    trajectory = {
        "schema_version": "scimeld.trajectory.v1",
        "baseline": "reflexion",
        "run_id": run_id,
        "task_id": case_id,
        "dataset": dataset,
        "model": getattr(client, "model", "injected"),
        "backend": getattr(client, "backend", "injected"),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "initial_messages": [],
        "steps": [],
        "phases": [],
        "trials": [],
        "reflections": [],
        "limits": {
            "resource_policy": "task-resources.v1",
            "model_requests": max_model_requests,
            "decisions": max_iterations,
            "scientific_calls": max_calls,
            "discovery_calls": max_discovery_calls,
            "think_steps": max_reasoning_turns,
            "consecutive_thinks": max_consecutive_thinks,
            "consecutive_protocol_errors": max_protocol_errors,
            "failures_per_identical_action": max_failures_per_action,
            "consecutive_identical_tool_steps": max_identical_tool_steps,
            "answer_schema_guard": bool(answer_schema_guard),
            "protocol_schema_guard": bool(protocol_schema_guard),
            "task_seconds": task_timeout,
            "tool_seconds": tool_timeout,
            "actions_per_decision": max_actions,
            **config,
        },
    }
    stats, observations = {}, {}
    memory = []
    calls = []
    answer = failure = None
    interrupted = False

    def save():
        trajectory.update(stats=dict(stats), resource_usage=resources.snapshot())
        trajectory["metrics"] = task_metrics(
            trajectory["resource_usage"],
            [call for step in trajectory["steps"] for call in step.get("calls", [])],
            runtime_seconds=trajectory.get("duration_seconds"),
            runtime_started_monotonic=started,
            finished=trajectory["status"] not in {"running", "interrupted"},
            infrastructure_failure=trajectory.get("infrastructure_failure"),
        )
        atomic_json(path, trajectory)

    def evidence():
        scientific = [row for row in observations.values() if row.get("kind") == "scientific"]
        recent = [
            {
                "observation_id": row["observation_id"],
                "tool": row["tool"],
                "status": row["status"],
                "arguments": preview(row["arguments"], 512),
                "output": preview(row["output"], 900),
                "error": preview(row.get("error"), 400),
            }
            for row in scientific[-8:]
        ]
        return {"recent": recent, "earlier_ids": [row["observation_id"] for row in scientific[:-8]]}

    def terminal_failure(result):
        reason = result.get("failure_reason")
        if result.get("infrastructure_failure"):
            return reason or "InfrastructureFailure"
        if reason in {"TaskDeadline", "ModelRequestBudget"}:
            return reason
        return None

    def phase(role, trial, schema, extra):
        resources.check()
        decisions = remaining(max_iterations, stats.get("model_turns", 0))
        if decisions == 0:
            raise ResourceLimit("DecisionBudget")
        prefix = list(trajectory["steps"])
        previous_stats = dict(stats)
        record = {"role": role, "trial": trial}
        trajectory["phases"].append(record)

        def update(inner):
            record.update(
                initial_messages=inner["initial_messages"],
                limits=inner["limits"],
                status=inner["status"],
            )
            if not trajectory["initial_messages"]:
                trajectory["initial_messages"] = inner["initial_messages"]
            steps = copy.deepcopy(inner["steps"])
            for i, step in enumerate(steps, 1):
                step.update(phase=role, trial=trial, phase_step=i, step=len(prefix) + i)
            trajectory["steps"] = prefix + steps
            for key, value in inner.get("stats", {}).items():
                prior = previous_stats.get(key, 0)
                stats[key] = (
                    max(prior, value)
                    if key == "max_consecutive_identical_tool_steps"
                    else prior + value
                )
            save()

        cap = config["trial_max_steps" if role == "actor" else role + "_max_steps"]
        result = run_react(
            question,
            catalog=catalog,
            client=client,
            invoke=invoke,
            trace_dir=trace_dir,
            case_id=case_id,
            dataset=dataset,
            inputs=inputs,
            files=files,
            answer_schema=schema,
            max_iterations=min(cap, decisions) if decisions is not None else cap,
            max_calls=remaining(max_calls, stats.get("scientific_calls", 0)),
            max_discovery_calls=remaining(max_discovery_calls, stats.get("discovery_calls", 0)),
            max_reasoning_turns=remaining(max_reasoning_turns, stats.get("think_steps", 0)),
            max_consecutive_thinks=max_consecutive_thinks,
            max_actions=max_actions,
            max_protocol_errors=max_protocol_errors,
            max_failures_per_action=max_failures_per_action,
            max_identical_tool_steps=max_identical_tool_steps,
            answer_schema_guard=answer_schema_guard,
            protocol_schema_guard=protocol_schema_guard,
            task_timeout=task_timeout,
            max_model_requests=max_model_requests,
            tool_timeout=tool_timeout,
            max_context_chars=max_context_chars,
            max_output_tokens=max_output_tokens,
            clock=clock,
            session=SessionOptions(
                baseline="reflexion",
                phase=role,
                system_prompt=method_prompt(catalog, role),
                allowed_tools=None if role == "actor" else set(),
                allow_discovery=role == "actor",
                extra_inputs={
                    "trial": trial,
                    "task_answer_schema": answer_schema,
                    "reflections": list(memory),
                    "previous_observations": evidence(),
                    **extra,
                },
                observations=observations,
                counter_offsets={key: stats.get(key, 0) for key in (
                    "scientific_calls", "discovery_calls", "model_turns"
                )},
                persist=False,
                on_update=update,
                resources=resources,
            ),
        )
        observations.update(result["observations"])
        calls.extend(result["calls"])
        record["failure_reason"] = result["failure_reason"]
        if result.get("infrastructure_failure"):
            trajectory["infrastructure_failure"] = result["infrastructure_failure"]
        return result

    save()
    try:
        for trial in range(1, config["max_trials"] + 1):
            attempt = phase("actor", trial, answer_schema, {})
            candidate = attempt["final_answer"]
            record = {
                "trial": trial,
                "status": attempt["status"],
                "candidate_answer": candidate,
                "failure_reason": attempt["failure_reason"],
            }
            trajectory["trials"].append(record)
            failure = terminal_failure(attempt)
            if failure:
                break
            if attempt["status"] == "completed":
                review = phase("review", trial, EVALUATION_SCHEMA, {"candidate_answer": candidate})
                failure = terminal_failure(review)
                if failure:
                    break
                feedback = review["final_answer"] if review["status"] == "completed" else {
                    "success": False, "feedback": review["failure_reason"] or "Self-evaluation failed"
                }
            else:
                feedback = {"success": False, "feedback": attempt["failure_reason"] or "Actor failed"}
            record["self_evaluation"] = feedback
            save()
            if attempt["status"] == "completed" and feedback["success"]:
                resources.complete()
                answer = candidate
                break
            failure = "ReflexionTrialsExhausted"
            if trial < config["max_trials"]:
                reflection = phase("reflection", trial, REFLECTION_SCHEMA, {
                    "previous_attempt": {
                        **record,
                        "decisions": [
                            {key: preview(step[key], 600) for key in ("type", "decision", "error") if key in step}
                            for step in attempt["steps"][-8:]
                        ],
                    },
                    "evaluation_feedback": feedback,
                })
                if reflection["status"] != "completed":
                    failure = reflection["failure_reason"] or "ReflectionFailed"
                    break
                note = reflection["final_answer"]["reflection"]
                memory.append(note)
                memory[:] = memory[-config["memory_size"]:]
                trajectory["reflections"].append({"trial": trial, "reflection": note})
                save()
    except KeyboardInterrupt:
        interrupted = True
        failure = "Interrupted"
        raise
    except Exception as error:
        failure = str(error) if isinstance(error, ResourceLimit) else type(error).__name__ + ": " + str(error)[:1000]
    finally:
        trajectory.update(
            status="interrupted" if interrupted else "completed" if answer is not None else "failed",
            final_answer=answer,
            failure_reason=None if answer is not None else failure,
            duration_seconds=max(0, clock() - started),
        )
        save()
    return {**trajectory, "trace_path": str(path), "calls": calls, "observations": observations}
