"""Public tool contracts and dispatch for functions supplied by the caller."""

from collections import defaultdict
from copy import deepcopy
from difflib import get_close_matches

from jsonschema import Draft202012Validator

from .contracts import contract_errors
from .execution import CALL_CANCEL

DISCOVERY_TOOL = "DescribeTools"
PUBLIC_FIELDS = (
    "name", "domain", "kind", "description", "call_signature", "parameters",
    "input_schema", "output_description", "output_schema", "returns",
    "output_encoding", "limitations", "indexing", "dataflow", "failure_feedback",
)


def local_schema(schema):
    """Reject remote reference resolution in contracts supplied to the harness."""
    if isinstance(schema, dict):
        for key, value in schema.items():
            if key in {"$ref", "$dynamicRef"} and (
                not isinstance(value, str) or not value.startswith("#")
            ):
                raise ValueError("Public contracts require local JSON Schema references")
            local_schema(value)
    elif isinstance(schema, list):
        for value in schema:
            local_schema(value)
    return schema


class ToolCatalog:
    """A caller-owned collection of JSON Schema tool contracts and handlers.

    A handler accepts an argument dictionary and keyword-only files and timeout.
    It returns a JSON value. Custom adapters can supply a separate invoke callback.
    """

    def __init__(self, tools, handlers=None, aliases=None):
        if DISCOVERY_TOOL in tools:
            raise ValueError(f"{DISCOVERY_TOOL} is reserved")
        self.tools = {}
        for name, spec in tools.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Tool names must be nonempty strings")
            record = deepcopy(spec)
            record.update(name=name, kind="tool")
            record.setdefault("domain", "General")
            record.setdefault("call_signature", f"{name}(arguments)")
            if not isinstance(record.get("description"), str) or not record["description"].strip():
                raise ValueError(f"{name} needs a description")
            for key in ("input_schema", "output_schema"):
                schema = local_schema(record[key])
                Draft202012Validator.check_schema(schema)
            if record["input_schema"].get("type") != "object":
                raise ValueError(f"{name} needs an object input schema")
            self.tools[name] = record
        self.tools[DISCOVERY_TOOL] = {
            "name": DISCOVERY_TOOL,
            "domain": "General",
            "kind": "discovery",
            "description": "Read the public signatures and input/output schemas of tools by name.",
            "call_signature": "DescribeTools(tools)",
            "input_schema": {
                "type": "object", "required": ["tools"], "additionalProperties": False,
                "properties": {
                    "tools": {"anyOf": [{"type": "string", "minLength": 1},
                                        {"type": "array", "items": {"type": "string", "minLength": 1},
                                         "minItems": 1, "maxItems": 20}]},
                },
            },
            "output_schema": {"type": "object"},
            "indexing": {"graph": False, "embedding": False},
        }
        self.aliases = dict(aliases or {})
        self.handlers = dict(handlers or {})
        if any(alias in self.tools or name not in self.tools for alias, name in self.aliases.items()):
            raise ValueError("Aliases must be distinct and target canonical tools")
        if not self.handlers.keys() <= self.tools.keys() or DISCOVERY_TOOL in self.handlers:
            raise ValueError("Handlers must belong to caller-supplied canonical tools")

    def canonical(self, name):
        return self.aliases.get(name, name)

    def describe(self, names):
        names = [names] if isinstance(names, str) else names
        if not (isinstance(names, list) and 1 <= len(names) <= 20
                and all(isinstance(name, str) and name.strip() for name in names)):
            raise ValueError("Supply one to twenty nonempty tool names")
        found, unknown = {}, []
        for requested in dict.fromkeys(names):
            name = self.canonical(requested)
            if name not in self.tools:
                unknown.append({"name": requested, "suggestions": get_close_matches(requested, self.tools)})
            else:
                spec = self.tools[name]
                found[requested] = {key: deepcopy(spec[key]) for key in PUBLIC_FIELDS if key in spec}
        return {"tools": found, "unknown": unknown, "count": len(found)}

    def names_by_domain(self):
        groups = defaultdict(list)
        for name, spec in sorted(self.tools.items()):
            groups[spec["domain"]].append(name)
        return dict(groups)

    def indexed_tools(self, index):
        return {name: spec for name, spec in self.tools.items()
                if name != DISCOVERY_TOOL and spec.get("indexing", {}).get(index, True)}

    def invoke(self, name, arguments, *, files=(), timeout=None):
        name = self.canonical(name)
        try:
            spec = self.tools[name]
            errors = contract_errors(arguments, spec["input_schema"])
            if errors:
                raise ValueError("; ".join(errors))
            cancel = CALL_CANCEL.get()
            if cancel is not None and cancel.is_set():
                raise RuntimeError("Tool call cancelled")
            if name == DISCOVERY_TOOL:
                output = self.describe(arguments["tools"])
            else:
                if name not in self.handlers:
                    raise ValueError(f"No handler registered for {name}")
                output = self.handlers[name](deepcopy(arguments), files=tuple(files), timeout=timeout)
            errors = contract_errors(output, spec["output_schema"])
            if errors:
                raise ValueError("; ".join(errors))
            return {"tool": name, "status": "success", "output": output}
        except Exception as error:
            return {"tool": name, "status": "error", "output": None,
                    "error_type": type(error).__name__, "error": str(error)[:1000]}
