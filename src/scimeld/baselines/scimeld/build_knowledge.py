"""Build SciMeld's port graph from caller-supplied public contracts."""

from scimeld.interfaces import PUBLIC_FIELDS
from .task_graph import digest
from .validation import output_schema, path_schema


def build_graph(catalog, annotations=None):
    annotations = annotations or {"tools": {}}
    indexed = catalog.indexed_tools("graph")
    if set(annotations["tools"]) - set(indexed):
        raise ValueError("Annotations reference excluded or missing tools")
    nodes, edges, records = {}, [], {}
    for name, spec in sorted(indexed.items()):
        source = spec.get("source", {})
        public = {k: spec[k] for k in (*PUBLIC_FIELDS, "failure_feedback") if k in spec}
        contract_sha = digest(spec)
        annotation = annotations["tools"].get(name)
        if annotation and annotation.get("contract_sha256") != contract_sha:
            raise ValueError("Stale SciMeld annotation: " + name)
        execution = spec.get("execution", {})
        encoding = spec.get("output_encoding", {})
        planning = {
            "basis": "derived_from_current_contract",
            "required_inputs": spec["input_schema"].get("required", []),
            "output_access": (
                "reviewer_extraction"
                if encoding.get("decoded_type") == "text"
                else (
                    "declared_json_decode"
                    if encoding.get("decoded_type") in {"json_object", "json_array"}
                    else "native_fields"
                )
            ),
            "environment": execution.get("environment"),
            "declared_resources": execution.get("requires", []),
            "reuse_requirements": [
                "same_inputs_and_parameters",
                "same_tool_and_source_version",
                "same_environment_and_model",
                "valid_dependencies",
                "resource_content_identity",
            ],
            "cache_safe": "unknown",
            "parallel_safe": "unknown",
            "cost_class": "unknown",
            "scientific_substitution": "requires_task_specific_review",
            "limitations": spec.get("limitations", []),
        }
        if annotation:
            planning["reviewed_annotation"] = annotation
            planning.update(annotation.get("execution_hints", {}))
        tool_id = "tool:" + name
        nodes[tool_id] = {"type": "tool", "name": name, "domain": spec["domain"]}
        records[name] = {
            "contract": public,
            "contract_sha256": contract_sha,
            "planning": planning,
            "source_sha256": source.get("sha256"),
            "ports": {"inputs": [], "outputs": []},
        }
        for direction in ("inputs", "outputs"):
            ports = [dict(p) for p in spec.get("dataflow", {}).get(direction, [])]
            for enhancement in (annotation or {}).get("ports", {}).get(direction, []):
                identity_key = "parameter" if direction == "inputs" else "path"
                matches = [
                    p
                    for p in ports
                    if p.get(identity_key) == enhancement.get(identity_key)
                ]
                if matches:
                    matches[0]["source_concept"] = matches[0]["concept"]
                    matches[0].update(enhancement)
                else:
                    ports.append(dict(enhancement))
            for index, port in enumerate(ports):
                if not isinstance(port.get("concept"), str) or not port["concept"].strip():
                    raise ValueError(f"{name} has an empty port concept")
                pid = f"port:{name}:{direction}:{index}"
                if direction == "inputs":
                    schema = spec["input_schema"]["properties"][port["parameter"]]
                else:
                    schema = path_schema(
                        output_schema(spec, port.get("decoded", False)),
                        port["path"],
                        allow_wildcards=True,
                    )
                record = {
                    **port,
                    "type": "port",
                    "tool": name,
                    "direction": direction,
                    "schema": schema,
                    "contract_sha256": contract_sha,
                }
                records[name]["ports"][direction].append({"id": pid, **record})
                nodes[pid] = record
                edges.append([tool_id, "has_" + direction + "_port", pid])
                for concept in port.get("concepts", [port["concept"]]):
                    cid = "concept:" + concept
                    nodes.setdefault(cid, {"type": "concept", "name": concept})
                    edges.append([pid, "represents", cid])
        annotation_constraints = (annotation or {}).get("constraints", [])
        for index, constraint in enumerate(annotation_constraints):
            cid = f"constraint:{name}:{index}"
            nodes[cid] = {
                "type": "constraint",
                **constraint,
                "tool": name,
                "contract_sha256": contract_sha,
            }
            edges.append([tool_id, "requires", cid])
    return {
        "schema_version": "scimeld.tool_kg.v1",
        "catalog_sha256": digest(catalog.tools),
        "annotations_sha256": digest(annotations),
        "nodes": nodes,
        "edges": edges,
        "tools": records,
    }
