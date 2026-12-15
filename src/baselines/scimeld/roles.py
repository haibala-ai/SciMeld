"""Independent role contexts with one shared generation ledger and durable requests."""

from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
from scimeld.baselines.common.resources import BudgetedClient, ResourceLimit
from scimeld.contracts import contract_errors
from .schema import decoding_schema
from .context import role_messages, request_diagnostics
from .trajectory import append_step, timestamp
from .protocol import (FORMAT_PROMPT, loads_action, syntax_context, format_messages,
                       eligible_format_repair, repair_metadata, misplaced_containers, length_feedback)
from scimeld.models.communication import infrastructure_failure


class RecordedClient(BudgetedClient):
    def __init__(self, client, resources, phase, trace, save, max_decisions=None,
                 request_guard=None, request_context=None):
        super().__init__(client, resources, phase)
        self.trace, self.save, self.max_decisions = trace, save, max_decisions
        self.request_guard = request_guard
        self.request_context = request_context

    def context_updates(self):
        return self.request_context() if self.request_context is not None else {}

    def request(self, messages, **kwargs):
        if self.request_guard is not None:
            self.request_guard()
        if (
            self.max_decisions is not None
            and len(self.resources.requests) >= self.max_decisions
        ):
            raise ResourceLimit("DecisionBudget")
        self.resources.check()
        phase_context = self.context_updates()
        previous = next(
            (
                s["model"]["messages"]
                for s in reversed(self.trace["steps"])
                if s.get("role") == self.phase and "model" in s
            ),
            None,
        )
        step = append_step(
            self.trace,
            {
                "type": "decision",
                "role": self.phase,
                **({"protocol_operation": "json_format_repair"}
                   if messages and messages[0]["content"] == FORMAT_PROMPT else {}),
                **({"stage": phase_context["revision_stage"]}
                   if "revision_stage" in phase_context else {}),
                "model": {
                    "messages": deepcopy(messages),
                    "response": None,
                    "request_index": len(self.resources.requests) + 1,
                    "options": deepcopy(kwargs),
                    "started_at": timestamp(),
                },
                "context_usage": request_diagnostics(messages, previous),
            },
            self.resources,
        )
        self.last_step = step
        self.save()
        started = self.resources.clock()
        try:
            reply = super().request(messages, **kwargs)
            step["model"]["response"] = deepcopy(reply)
            return reply
        except (Exception, KeyboardInterrupt) as error:
            step["model"]["error"] = type(error).__name__ + ": " + str(error)
            if infrastructure_failure(error):
                step["model"]["infrastructure_failure"] = infrastructure_failure(error)
            if getattr(error, "generation_response", None) is not None:
                step["model"]["response"] = deepcopy(error.generation_response)
            raise
        finally:
            step["model"].update(
                finished_at=timestamp(),
                duration_seconds=max(0, self.resources.clock() - started),
                usage=(
                    deepcopy(self.resources.requests[-1].get("usage"))
                    if len(self.resources.requests) >= step["model"]["request_index"]
                    else None
                ),
            )
            self.save()

    def record_validation(self, value, errors):
        # The next existing checkpoint persists this metadata; no extra write.
        self.last_step["validation_errors"] = list(errors)
        if not errors:
            self.last_step["decision"] = deepcopy(value)

    def record_format_repair(self, metadata):
        self.last_step["format_repair"] = deepcopy(metadata)


class Roles:
    def __init__(
        self,
        client_factory,
        *,
        max_tokens,
        max_chars,
        retries=3,
        schema_guard=True,
        on_protocol_error=None,
        prompt_suffix="",
    ):
        self.client_factory, self.max_tokens, self.max_chars = (
            client_factory,
            max_tokens,
            max_chars,
        )
        self.retries, self.schema_guard = retries, schema_guard
        self.on_protocol_error = on_protocol_error
        self.prompts = {}
        self.prompt_suffix = prompt_suffix

    def ask(self, role, payload, schema, *, response_schema=None, max_attempts=None):
        client = self.client_factory(role)
        if role not in self.prompts:
            self.prompts[role] = (
                Path(__file__).parent / "prompts" / (role + ".md")
            ).read_text() + "\n" + (Path(__file__).parent / "prompts/json_protocol.md").read_text()
        prompt = self.prompts[role] + self.prompt_suffix
        feedback = None
        recovered_length = False
        format_source, used_format_repair = None, 0
        guidance = response_schema or schema
        attempts = self.retries if max_attempts is None else min(self.retries, max_attempts)
        for attempt in range(attempts):
            if hasattr(client, "context_updates"):
                payload = {**payload, **client.context_updates()}
            editing_source = format_source
            messages = (format_messages(editing_source, guidance, feedback)
                        if editing_source is not None else role_messages(prompt, payload, guidance, feedback))
            format_source = None
            if editing_source is not None and sum(len(m["content"]) for m in messages) > self.max_chars:
                editing_source, used_format_repair = None, 2
                messages = role_messages(prompt, payload, guidance, feedback)
            if sum(len(m["content"]) for m in messages) > self.max_chars:
                raise ValueError(
                    "Role context too large; narrow the plan or inspect smaller evidence fields"
                )
            if getattr(client, "backend", None) == "vllm":
                budget = client.input_budget(self.max_tokens)
                count = client.count_tokens(messages)
                if editing_source is not None and count > budget:
                    # Keep bounded feedback unchanged: optional formatting
                    # must not make an otherwise fitting request larger.
                    editing_source, used_format_repair = None, 2
                    messages = role_messages(prompt, payload, guidance, feedback)
                    if sum(len(m["content"]) for m in messages) > self.max_chars:
                        raise ValueError("Role context too large; narrow the plan or inspect smaller evidence fields")
                    count = client.count_tokens(messages)
                if count > budget:
                    raise ValueError("Role context exceeds model input capacity")
            options = (
                {"response_schema": decoding_schema(guidance)}
                if self.schema_guard
                and getattr(client, "supports_response_schema", False)
                else {}
            )
            scope = (
                client.generation_scope()
                if hasattr(client, "generation_scope")
                else nullcontext()
            )
            try:
                with scope:
                    reply = client.request(messages, max_tokens=self.max_tokens, **options)
            except RuntimeError as error:
                response = getattr(error, "generation_response", {}) or {}
                if (response.get("finish_reason") != "length" or recovered_length
                        or attempt + 1 == attempts):
                    raise
                # Never parse/execute a truncated action. One fresh, compact
                # decision is charged normally; transport/filter errors propagate.
                recovered_length = True
                feedback = length_feedback(response, schema)
                format_source = None
                if self.on_protocol_error is not None:
                    self.on_protocol_error(feedback["errors"])
                continue
            text = reply["text"].strip()
            if text.startswith("```json") and text.endswith("```"):
                text = text[7:-3].strip()
            try:
                value = loads_action(text)
                errors = contract_errors(value, schema)
            except (ValueError, TypeError) as error:
                value = None
                errors = [str(error)]
                parse_context = syntax_context(text, error)
                syntax_failure = isinstance(error, json.JSONDecodeError)
            else:
                parse_context = {}
                syntax_failure = False
            if editing_source is not None:
                metadata = repair_metadata(editing_source, text)
                if hasattr(client, "record_format_repair"):
                    client.record_format_repair(metadata)
                if not metadata["content_atoms_preserved"]:
                    errors.append("Format-only repair changed content. Preserve every original string, number, Boolean and null in order.")
            if hasattr(client, "record_validation"):
                client.record_validation(value, errors)
            if not errors:
                return value
            if self.on_protocol_error is not None:
                self.on_protocol_error(errors)
            feedback = {
                "errors": [str(error)[:2000] for error in errors[:8]],
                "previous_response": text[:8000],
                "previous_response_truncated": len(text) > 8000,
                **parse_context,
                "instruction": "Return exactly one JSON action matching response_schema. "
                    "Do not emit native tool calls, XML, DSML tags or several JSON objects. "
                    "For inspection use the JSON inspect action with its required fields.",
                "allowed_top_level_actions": [key for branch in schema.get("oneOf", [])
                                              for key in branch.get("properties", {})],
                "remaining_format_attempts": attempts - attempt - 1,
            }
            if ((syntax_failure or value is not None and misplaced_containers(value, schema))
                    and used_format_repair < 2 and attempt + 1 < attempts
                    and (editing_source is None or metadata["content_atoms_preserved"])
                    and eligible_format_repair(text, guidance, feedback, self.max_chars)):
                format_source, used_format_repair = text, used_format_repair + 1
            elif editing_source is not None and errors:
                # A failed formatter must not seed a scientific role with
                # invented/changed values. Return to the original decision.
                feedback.update(previous_response=editing_source[:8000],
                    previous_response_truncated=len(editing_source) > 8000,
                    instruction="The format-only attempt failed and was not applied. Reconsider the original decision with the task and schema; no changed formatter content was accepted.")
                try:
                    original_value = loads_action(editing_source)
                except ValueError as error:
                    feedback.update(syntax_context(editing_source, error),
                        formatter_errors=list(errors), errors=[str(error)])
                else:
                    feedback.update(formatter_errors=list(errors),
                                    errors=contract_errors(original_value, schema))
                used_format_repair = 2
        raise ValueError(
            "Role protocol retry limit reached: " + str(feedback["errors"])
        )
