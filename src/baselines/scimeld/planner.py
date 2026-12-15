"""Bounded public-input planning: decompose, retrieve, propose, validate, revise."""

from contextlib import nullcontext
from copy import deepcopy
import json
import difflib
import re
from pathlib import Path
import time
from scimeld.contracts import contract_errors
from .schema import DECOMPOSITION_SCHEMA, PLAN_SCHEMA, TEXT, obj, decoding_schema
from .task_graph import TaskGraph, public_task, digest
from .validation import validate_graph, grounded
from .assets import evidence_sources
from .context import encode_payload
from .knowledge import fresh_queries, embedding_usage_since
from .protocol import (loads_action, syntax_context, format_messages,
                       eligible_format_repair, repair_metadata, misplaced_containers, length_feedback)

ACTION_SCHEMA = {
    "oneOf": [
        obj({"plan": {k: v for k, v in PLAN_SCHEMA.items() if k != "$defs"}}),
        obj(
            {"queries": {"type": "array", "minItems": 1, "maxItems": 8, "items": TEXT}}
        ),
        obj(
            {
                "describe_tools": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 20,
                    "items": TEXT,
                }
            }
        ),
        obj({"stop": TEXT}),
    ],
    "$defs": PLAN_SCHEMA["$defs"],
}


class PlanningFailure(RuntimeError):
    def __init__(self, report):
        self.report = report
        super().__init__(report.get("error", "Planning failed"))


class Planner:
    def __init__(
        self,
        knowledge,
        client,
        *,
        max_requests=8,
        max_retrieval_rounds=3,
        max_output_tokens=8192,
        max_context_chars=180000,
        timeout=600,
        describe=None,
        schema_guard=True,
        on_update=None,
    ):
        for value in (
            max_requests,
            max_retrieval_rounds,
            max_output_tokens,
            max_context_chars,
            timeout,
        ):
            if value <= 0:
                raise ValueError("Planning limits must be positive")
        self.knowledge, self.client = knowledge, client
        self.describe = describe
        self.on_update = on_update
        self.schema_guard = schema_guard
        self.max_requests, self.max_retrieval_rounds = (
            max_requests,
            max_retrieval_rounds,
        )
        self.max_output_tokens, self.max_context_chars, self.timeout = (
            max_output_tokens,
            max_context_chars,
            timeout,
        )
        protocol = "\n" + (Path(__file__).parent / "prompts/json_protocol.md").read_text()
        self.prompt = (Path(__file__).parent / "prompts/planner.md").read_text() + protocol
        self.decomposition_prompt = (Path(__file__).parent / "prompts/decompose.md").read_text() + protocol

    def plan(self, task, *, dataset="custom", assets=None):
        public = public_task(task)
        embedding_baseline = deepcopy(self.knowledge.embedding.stats)
        report = {
            "schema_version": "scimeld.planning_run.v1",
            "status": "planning",
            "dataset": dataset,
            "task_id": public["id"],
            "public_task_sha256": digest(public),
            "public_assets_sha256": digest(assets or []),
            "kg_sha256": self.knowledge.manifest["graph_sha256"],
            "steps": [],
            "retrievals": [],
            "contract_queries": [],
            "scientific_calls": 0,
            "scientific_correctness": "not_evaluated",
        }
        deadline = time.monotonic() + self.timeout
        if self.on_update:
            self.on_update(report)

        def request(stage, payload, schema):
            format_feedback = None
            recovered_length = False
            format_source, used_format_repair = None, 0
            while (
                len(report["steps"]) < self.max_requests and time.monotonic() < deadline
            ):
                messages = [
                    {"role": "system", "content": self.decomposition_prompt
                     if stage == "decompose" else self.prompt},
                    {
                        "role": "user",
                        "content": encode_payload(
                            {
                                "task": public,
                                "public_assets": assets or [],
                                "stage": stage,
                                "response_schema": schema,
                                "instructions": payload,
                                "format_feedback": format_feedback,
                            },
                        ),
                    },
                ]
                ordinary_messages = messages
                format_skipped = None
                editing_source = format_source
                if editing_source is not None:
                    messages = format_messages(editing_source, schema, format_feedback, stage=stage)
                format_source = None
                if editing_source is not None and sum(len(m["content"]) for m in messages) > self.max_context_chars:
                    messages, editing_source, used_format_repair = ordinary_messages, None, 2
                    format_skipped = "Full format input exceeds the character limit; using bounded planning feedback"
                if sum(len(m["content"]) for m in messages) > self.max_context_chars:
                    raise ValueError(
                        "Planning context exceeds configured limit; use more focused retrieval"
                    )
                if getattr(self.client, "backend", None) == "vllm":
                    budget = self.client.input_budget(
                        self.max_output_tokens, timeout=deadline - time.monotonic()
                    )
                    count = self.client.count_tokens(
                        messages, timeout=deadline - time.monotonic()
                    )
                    if editing_source is not None and count > budget:
                        messages, editing_source, used_format_repair = ordinary_messages, None, 2
                        format_skipped = "Full format input exceeds model token capacity; using bounded planning feedback"
                        if sum(len(m["content"]) for m in messages) > self.max_context_chars:
                            raise ValueError("Planning context exceeds configured limit; use more focused retrieval")
                        count = self.client.count_tokens(messages, timeout=deadline - time.monotonic())
                    if count > budget:
                        raise ValueError(
                            f"Planning context has {count} tokens; model permits {budget} input tokens"
                        )
                step = {"stage": stage, "messages": messages}
                if format_skipped:
                    step["format_repair_skipped"] = format_skipped
                if editing_source is not None:
                    step["protocol_operation"] = "json_format_repair"
                report["steps"].append(step)
                options = (
                    {"response_schema": decoding_schema(schema)}
                    if self.schema_guard
                    and getattr(self.client, "supports_response_schema", False)
                    else {}
                )
                step["validation_schema_sha256"] = digest(schema)
                step["decoding_schema_sha256"] = (
                    digest(options["response_schema"]) if options else None
                )
                scope = (
                    self.client.generation_scope()
                    if hasattr(self.client, "generation_scope")
                    else nullcontext()
                )
                try:
                    with scope:
                        reply = self.client.request(
                            messages,
                            max_tokens=self.max_output_tokens,
                            timeout=deadline - time.monotonic(),
                            **options,
                        )
                except RuntimeError as error:
                    response = getattr(error, "generation_response", {}) or {}
                    if (response.get("finish_reason") != "length" or recovered_length
                            or len(report["steps"]) >= self.max_requests):
                        raise
                    recovered_length = True
                    step.update(response=response, protocol_errors=["Output truncated; no plan applied"])
                    if hasattr(self.client, "record_validation"):
                        self.client.record_validation(None, step["protocol_errors"])
                    format_feedback = length_feedback(response, schema)
                    format_source = None
                    continue
                step["response"] = reply
                text = reply["text"].strip()
                if text.startswith("```json") and text.endswith("```"):
                    text = text[7:-3].strip()
                try:
                    value = loads_action(text)
                    errors = contract_errors(value, schema)
                except (ValueError, TypeError) as error:
                    value = None
                    errors = [
                        "Expected finite JSON matching response_schema: "
                        + str(error)[:2000]
                    ]
                    parse_context = syntax_context(text, error)
                    syntax_failure = isinstance(error, json.JSONDecodeError)
                else:
                    parse_context = {}
                    syntax_failure = False
                if editing_source is not None:
                    metadata = repair_metadata(editing_source, text)
                    step["format_repair"] = metadata
                    if hasattr(self.client, "record_format_repair"):
                        self.client.record_format_repair(metadata)
                    if not metadata["content_atoms_preserved"]:
                        errors.append("Format-only repair changed content. Preserve every original string, number, Boolean and null in order.")
                if hasattr(self.client, "record_validation"):
                    self.client.record_validation(value, errors)
                if not errors:
                    return value
                step["protocol_errors"] = errors
                format_feedback = {
                    "errors": [str(e)[:2000] for e in errors[:8]],
                    "previous_response": text[:24000],
                    "previous_response_truncated": len(text) > 24000,
                    **parse_context,
                    "instruction": "Correct the reported JSON syntax/structure at its exact position using response_schema. "
                        "Check braces and array delimiters around that position. Return one complete JSON action; "
                        "no scientific answer information is supplied.",
                }
                if ((syntax_failure or value is not None and misplaced_containers(value, schema))
                        and used_format_repair < 2 and len(report["steps"]) < self.max_requests
                        and (editing_source is None or metadata["content_atoms_preserved"])
                        and eligible_format_repair(text, schema, format_feedback, self.max_context_chars)):
                    format_source, used_format_repair = text, used_format_repair + 1
                elif editing_source is not None and errors:
                    format_feedback.update(previous_response=editing_source[:24000],
                        previous_response_truncated=len(editing_source) > 24000,
                        instruction="Format-only correction failed and was not applied. Correct the original decision using the public task and schema; changed formatter values are not evidence.")
                    try:
                        original_value = loads_action(editing_source)
                    except ValueError as error:
                        format_feedback.update(syntax_context(editing_source, error),
                            formatter_errors=list(errors), errors=[str(error)])
                    else:
                        format_feedback.update(formatter_errors=list(errors),
                                               errors=contract_errors(original_value, schema))
                    used_format_repair = 2
            raise ValueError("Planning request/time limit reached")

        try:
            instruction = {
                "instruction": "Extract required deliverables and focused scientific subtask queries. Copy each evidence quote as a contiguous verbatim span; do not join fragments or add ellipses."
            }
            while True:
                decomposition = request("decompose", instruction, DECOMPOSITION_SCHEMA)
                invalid = [
                    r["id"]
                    for r in decomposition["requirements"]
                    if not grounded(r["evidence"], public)
                ]
                if not invalid:
                    break
                report["steps"][-1]["grounding_errors"] = invalid
                source = "\n".join(evidence_sources(public))
                options = {}
                for requirement in decomposition["requirements"]:
                    if requirement["id"] not in invalid:
                        continue
                    quote = requirement["evidence"]
                    position = source.lower().find(quote.lower())
                    if position >= 0:
                        options[requirement["id"]] = [
                            source[position : position + len(quote)]
                        ]
                    else:
                        spans = re.split(r"(?<=[.!?。])\s+", source)
                        options[requirement["id"]] = sorted(
                            spans,
                            key=lambda text: difflib.SequenceMatcher(
                                None, quote.lower(), text.lower()
                            ).ratio(),
                            reverse=True,
                        )[:3]
                instruction = {
                    "instruction": "Correct these evidence fields by copying a contiguous original sentence. Do not paraphrase or join excerpts. Preserve scientific requirements.",
                    "invalid_requirements": invalid,
                    "verbatim_source_options": options,
                    "copy_instruction": "Copy a suitable source option exactly, including capitalization. These options are public question text, not answers. Revise unsupported requirements rather than using unrelated quotes.",
                    "previous": decomposition,
                }
            report["requirements"] = decomposition["requirements"]
            candidates, feedback, contracts = {}, [], {}
            search_history = []
            completed_queries = set()
            queries = decomposition["queries"]
            capability_reconsidered = False
            while len(report["steps"]) < self.max_requests:
                if queries:
                    queries, skipped = fresh_queries(queries, completed_queries)
                    if skipped:
                        feedback.append({"retrieval_notice": "Repeated or blank queries were skipped; use existing candidates or query a genuinely missing capability.",
                                         "skipped_queries": skipped})
                    if queries:
                        if len(report["retrievals"]) >= self.max_retrieval_rounds:
                            raise ValueError("Retrieval round limit reached")
                        search_history.append(list(queries))
                        retrieval = self.knowledge.search(queries, deadline)
                        report["retrievals"].append(retrieval)
                        candidates.update(retrieval["tools"])
                summaries = {}
                for name, record in candidates.items():
                    contract = record.get("contract", record)
                    summaries[name] = {
                        "description": contract["description"],
                        "call_signature": contract.get("call_signature"),
                        "output_access": record.get("planning", {}).get(
                            "output_access"
                        ),
                        "planning_constraints": record.get("planning", {})
                        .get("reviewed_annotation", {})
                        .get("constraints", []),
                    }
                action_schema = deepcopy(ACTION_SCHEMA)
                if len(report["retrievals"]) >= self.max_retrieval_rounds:
                    action_schema["oneOf"] = [
                        branch
                        for branch in action_schema["oneOf"]
                        if "queries" not in branch["properties"]
                    ]
                action = request(
                    "graph",
                    {
                        "requirements": decomposition["requirements"],
                        "candidates": summaries,
                        "contracts": contracts,
                        "feedback": feedback,
                        "search_history": search_history,
                        "remaining_retrieval_rounds": self.max_retrieval_rounds
                        - len(report["retrievals"]),
                        "remaining_generation_requests": self.max_requests
                        - len(report["steps"]),
                        "instruction": "Return plan; describe_tools to inspect full contracts for selected names; or queries for missing capabilities.",
                    },
                    action_schema,
                )
                queries = []
                if "stop" in action:
                    if not capability_reconsidered and len(report["steps"]) < self.max_requests:
                        capability_reconsidered = True
                        common = [name for name in (
                            "ParseJSONDocument", "GetJSONPointer", "SliceNumericArray",
                            "FilterRecords", "ExtractNumericColumns", "AggregateRecordGroups",
                            "SplitTrainTest", "CrossValidateRegressor", "StandardizeNumericFeatures",
                            "FitRidgeRegression", "PredictLinearModel", "RegressionMetrics",
                            "ElementwiseNumericOperations", "MatrixMultiply", "SelectOrderStatistic",
                            "ConvexHalfspaceGeometry", "ExecuteNumericalCode",
                        ) if name in self.knowledge.catalog.tools
                            and self.knowledge.allowed(name)]
                        # Names alone proved insufficient when retrieval missed a
                        # basic reader/adapter. Supply a bounded set of actual
                        # contracts once; never infer that a missing tool exists.
                        core = [n for n in ("ParseJSONDocument", "SliceNumericArray",
                                            "ExecuteNumericalCode") if n in common]
                        described = (self.knowledge.planning_view(core)
                                     if hasattr(self.knowledge, "planning_view") else {
                                         n: self.knowledge.catalog.describe(n)["tools"][n]
                                         for n in core})
                        contracts.update(described)
                        candidates.update(described)
                        report["contract_queries"].append({"mode": "capability_reconsideration",
                            "names": core, "contracts": described, "scientific_call": False})
                        feedback.append({"proposed_stop": action["stop"],
                            "available_primitives": common,
                            "instruction": "Before declaring a capability missing, consider a composition of registered primitives. "
                                "ParseJSONDocument reads complete nested JSON; array slicing and train/test tools preserve subsets. "
                                "ExecuteNumericalCode.code accepts the python_code binding to safely bind observed values. "
                                "Final JSON formatting needs no tool node. Describe uncertain contracts. "
                                "If the actual scientific operation still cannot be expressed, stop with that precise gap."})
                        continue
                    raise ValueError("PlannerStopped: " + action["stop"])
                if "queries" in action:
                    queries = action["queries"]
                    continue
                if "describe_tools" in action:
                    described, lookup_errors = {}, []
                    if self.describe is not None:
                        try:
                            self.describe(action["describe_tools"])
                        except ValueError as error:
                            lookup_errors.append(str(error))
                    for name in action["describe_tools"]:
                        try:
                            canonical = self.knowledge.catalog.canonical(name)
                            if canonical not in self.knowledge.catalog.tools:
                                raise ValueError("Unknown or retired tool: " + name)
                            if not self.knowledge.allowed(canonical):
                                raise ValueError("Tool excluded by scope: " + name)
                            described.update(self.knowledge.planning_view([name]))
                        except ValueError as error:
                            lookup_errors.append(str(error))
                    feedback = [f for f in feedback if "contract_query_errors" not in f]
                    if lookup_errors:
                        feedback.append({"contract_query_errors": lookup_errors})
                    contracts.update(described)
                    candidates.update(described)
                    report["contract_queries"].append(
                        {
                            "tool": "DescribeTools",
                            "names": action["describe_tools"],
                            "mode": "public_catalogue_and_scimeld_knowledge_lookup",
                            "contracts": described,
                            "scientific_call": False,
                        }
                    )
                    continue
                plan = action["plan"]
                graph = TaskGraph.create(
                    public,
                    decomposition["requirements"],
                    plan,
                    self.knowledge.catalog,
                    dataset,
                )
                validation = validate_graph(
                    graph, self.knowledge.catalog, allowed=self.knowledge.allowed
                )
                undiscovered = (
                    {n["tool"] for n in plan["nodes"]}
                    - set(candidates)
                    - {"DescribeTools"}
                )
                # Retrieval proposes useful tools; it is not an allowlist. The
                # canonical catalogue and scope decide availability, and the
                # reviewer receives full current contracts before execution.
                available = sorted(name for name in undiscovered
                                   if name in self.knowledge.catalog.tools
                                   and self.knowledge.allowed(name))
                if available:
                    described = (
                        self.knowledge.planning_view(available)
                        if hasattr(self.knowledge, "planning_view") else {
                            name: self.knowledge.catalog.describe(name)["tools"][name]
                            for name in available
                        }
                    )
                    contracts.update(described)
                    candidates.update(described)
                    report["contract_queries"].append({
                        "mode": "plan_contract_resolution", "names": available,
                        "contracts": described, "scientific_call": False,
                    })
                report["steps"][-1]["validation"] = validation
                report["validation"] = validation
                if validation["valid"]:
                    report.update(
                        status="planned",
                        graph=graph.document(),
                        graph_sha256=graph.identity,
                        embedding_usage=embedding_usage_since(self.knowledge.embedding, embedding_baseline),
                    )
                    return report
                # Give actionable contract evidence with errors, without requiring
                # a separate discovery decision or exposing scientific answers.
                used = sorted(
                    {
                        n["tool"]
                        for n in plan["nodes"]
                        if n["tool"] in self.knowledge.catalog.tools
                        and self.knowledge.allowed(n["tool"])
                    }
                )
                if hasattr(self.knowledge, "planning_view"):
                    described = self.knowledge.planning_view(used)
                else:
                    described = {
                        n: self.knowledge.catalog.describe(n)["tools"][n] for n in used
                    }
                contracts.update(described)
                report["contract_queries"].append(
                    {
                        "mode": "validation_feedback",
                        "names": used,
                        "contracts": described,
                        "scientific_call": False,
                    }
                )
                feedback = [{"rejected_plan": plan, "errors": validation["errors"]}]
            raise ValueError("No valid graph within the planning request limit")
        except Exception as error:
            report.update(
                status="failed",
                error=type(error).__name__ + ": " + str(error),
                embedding_usage=embedding_usage_since(self.knowledge.embedding, embedding_baseline),
            )
            raise PlanningFailure(report) from error
