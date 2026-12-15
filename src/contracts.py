"""Complete JSON Schema validation for public tool input and output contracts."""

from functools import lru_cache
import json
import math
import re
from jsonschema import Draft202012Validator


@lru_cache(maxsize=512)
def _validator(encoded):
    schema = json.loads(encoded)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _json_errors(value, path="$", depth=0):
    if depth > 64:
        return [path + ": JSON nesting exceeds64 levels"]
    if value is None or type(value) in (str, bool, int):
        return []
    if type(value) is float:
        return [] if math.isfinite(value) else [path + ": number must be finite"]
    if isinstance(value, list):
        return [
            e
            for i, v in enumerate(value)
            for e in _json_errors(v, path + "[" + str(i) + "]", depth + 1)
        ]
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return [
            e
            for k, v in value.items()
            for e in _json_errors(v, path + "." + k, depth + 1)
        ]
    return [path + ": require a JSON value with string object keys"]


def _alternatives(error):
    """Select useful diagnostics, without changing the validation decision."""
    if error.validator not in {"oneOf", "anyOf"} or not error.context:
        yield error
        return
    if any(not child.schema_path for child in error.context):
        # A Boolean false schema has no indexed child path in jsonschema.
        # Keep a bounded root diagnostic instead of guessing a branch.
        yield error
        return
    groups = {}
    for child in error.context:
        groups.setdefault(child.schema_path[0], []).append(child)
    instance = error.instance
    choices = list(groups)
    if isinstance(instance, dict):
        branches = error.schema[error.validator]
        properties = {i: branches[i].get("properties", {}) if isinstance(branches[i], dict) else {}
                      for i in choices}
        # Tagged bindings and role actions identify their intended alternative.
        tagged = [i for i in choices if any(
            key in instance and isinstance(spec, dict) and (
                ("const" in spec and instance[key] == spec["const"])
                or ("enum" in spec and instance[key] in spec["enum"])
            ) for key, spec in properties[i].items()
        )]
        named = [i for i in choices if set(instance) & set(properties[i])]
        if tagged:
            choices = tagged
        elif named:
            choices = named
    # With no discriminator, show the nearest alternatives instead of dumping
    # the entire instance into a root-level oneOf error. Ambiguity stays invalid.
    if len(choices) > 1:
        penalty = {i: sum(1 for child in groups[i] for _ in _alternatives(child)) for i in choices}
        best = min(penalty.values())
        choices = [i for i in choices if penalty[i] == best][:2]
    for i in choices:
        for child in groups[i]:
            yield from _alternatives(child)


def _message(error):
    """Explain the constraint and location; never echo a whole graph or array."""
    kind, value, limit = error.validator, error.instance, error.validator_value
    if kind == "required":
        missing = [key for key in limit if key not in value]
        return "Missing required properties: " + ", ".join(missing)
    if kind == "additionalProperties" and isinstance(value, dict):
        patterns = error.schema.get("patternProperties", {})
        unknown = [key for key in value if key not in error.schema.get("properties", {})
                   and not any(re.search(pattern, key) for pattern in patterns)]
        return ("Unexpected properties: " + ", ".join(unknown) if unknown
                else "Properties violate additionalProperties")
    if kind == "type":
        actual = ("null" if value is None else "boolean" if isinstance(value, bool)
                  else "object" if isinstance(value, dict) else "array" if isinstance(value, list)
                  else "string" if isinstance(value, str) else "number")
        return "Expected " + str(limit) + "; got " + actual
    if kind in {"maxProperties", "minProperties", "maxItems", "minItems", "maxLength", "minLength"}:
        return kind + "=" + str(limit) + "; actual=" + str(len(value))
    if kind in {"const", "enum", "pattern", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"}:
        return "Must satisfy " + kind + "=" + json.dumps(limit, ensure_ascii=False)[:400]
    if kind == "uniqueItems":
        return "Array items must be unique"
    if kind in {"oneOf", "anyOf"}:
        return "Must satisfy " + ("exactly one" if kind == "oneOf" else "at least one") + " schema alternative"
    return "Constraint failed: " + str(kind)


def contract_error_details(value, schema):
    """Bounded field-level diagnostics; acceptance still uses the full schema."""
    errors = _json_errors(value)
    if errors:
        return [{"path": "$", "validator": "finite_json", "message": e} for e in errors[:8]]
    validator = _validator(json.dumps(schema, sort_keys=True, ensure_ascii=False))
    found = sorted(validator.iter_errors(value), key=lambda e: str(list(e.absolute_path)))
    result, seen = [], set()
    for root in found:
        for error in _alternatives(root):
            path = "$" + "".join("[" + str(p) + "]" if isinstance(p, int)
                                   else "." + p for p in error.absolute_path)
            message = _message(error)[:600]
            identity = path, message
            if identity not in seen:
                result.append({"path": path, "validator": error.validator, "message": message})
                seen.add(identity)
            if len(result) == 8:
                return result
    return result


def contract_errors(value, schema):
    """Check finite JSON values and all declared JSON Schema keywords."""
    return [e["path"] + ": " + e["message"] for e in contract_error_details(value, schema)]
