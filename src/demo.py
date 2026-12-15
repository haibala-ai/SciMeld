"""Offline demonstration using two tiny arithmetic callbacks and scripted decisions."""

import argparse
import json
from pathlib import Path

from . import Embeddings, ToolCatalog, run
from .baselines.scimeld.context import request_payload

QUESTION = "Add the integers, then scale the sum by the provided factor."
VALUES = {"values": [2, 4], "factor": 3}
METHODS = ("scimeld", "react", "reflexion", "scitoolagent")


def object_schema(**fields):
    return {"type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False}


INTEGER = {"type": "integer"}
ANSWER = object_schema(result=INTEGER)


def sample_catalog():
    return ToolCatalog({
        "SumIntegers": {
            "description": "Sum a short list of integers.",
            "input_schema": object_schema(values={"type": "array", "items": INTEGER, "maxItems": 32}),
            "output_schema": object_schema(total=INTEGER),
            "dataflow": {"inputs": [{"parameter": "values", "concept": "integer-list"}],
                         "outputs": [{"path": ["total"], "concept": "integer-value"}]},
        },
        "ScaleInteger": {
            "description": "Multiply an integer value by a factor.",
            "input_schema": object_schema(value=INTEGER, factor=INTEGER),
            "output_schema": ANSWER,
            "dataflow": {"inputs": [{"parameter": "value", "concept": "integer-value"},
                                    {"parameter": "factor", "concept": "integer-factor"}],
                         "outputs": [{"path": ["result"], "concept": "scaled-integer"}]},
        },
    }, handlers={
        "SumIntegers": lambda args, **_: {"total": sum(args["values"])},
        "ScaleInteger": lambda args, **_: {"result": args["value"] * args["factor"]},
    })


def demo_embeddings():
    def encode(texts, *, timeout):
        return [[1 + text.casefold().count("sum"), 1 + text.casefold().count("scale"), 1]
                for text in texts]
    return Embeddings(encode, dimension=3, model="demo-counts")


def decomposition():
    return {
        "requirements": [{"id": "compute", "description": "Report the scaled sum.",
                          "evidence": QUESTION, "mode": "complete"}],
        "queries": ["sum integers", "scale an integer"],
    }


def plan():
    return {"nodes": [
        {"id": "sum", "tool": "SumIntegers", "purpose": "Sum input values", "object": "integers",
         "arguments": {"values": {"kind": "task", "path": ["inputs", "values"]}}},
        {"id": "scale", "tool": "ScaleInteger", "purpose": "Scale the sum", "object": "sum",
         "arguments": {"value": {"kind": "node", "node": "sum", "path": ["total"]},
                       "factor": {"kind": "task", "path": ["inputs", "factor"]}}},
    ], "deliverables": [{"requirement": "compute", "nodes": ["scale"],
                        "description": "Return the scaled sum"}]}


def action(tool, **arguments):
    return {"actions": [{"tool": tool, "arguments": arguments}]}


class DemoClient:
    """Return protocol fixtures. It consumes no API or model weights."""

    model = "scripted-demo"
    backend = "injected"
    supports_response_schema = True

    def __init__(self, method):
        self.method = method
        sequence = [
            action("SumIntegers", values=VALUES["values"]),
            action("ScaleInteger", value={"$observation": "o001", "field": ["total"]},
                   factor=VALUES["factor"]),
            {"finish": {"result": {"$observation": "o002", "field": ["result"]}}},
        ]
        if method == "react":
            sequence.insert(0, action("DescribeTools", tools=["SumIntegers", "ScaleInteger"]))
        elif method == "reflexion":
            corrected = sequence[-1]
            sequence[-1:] = [
                {"finish": {"result": 17}},
                {"finish": {"success": False, "feedback": "The answer differs from the observed result."}},
                {"finish": {"reflection": "Use the recorded ScaleInteger output directly."}},
                corrected,
                {"finish": {"success": True, "feedback": "The answer matches the observed result."}},
            ]
        elif method == "scitoolagent":
            sequence.insert(0, {"finish": {"plan": ["SumIntegers", "ScaleInteger"]}})
        self.actions = iter(sequence)

    def request(self, messages, **kwargs):
        if self.method != "scimeld":
            decision = next(self.actions)
        else:
            payload = request_payload(messages)
            ctx = payload.get("context", {})
            if payload.get("stage") == "decompose":
                decision = decomposition()
            elif payload.get("stage") == "graph":
                decision = {"plan": plan()}
            elif ctx.get("stage") == "result":
                decision = {"accept": {"reason": "The result follows the supplied operation.", "semantics": []}}
            elif ctx.get("stage") in {"graph", "final"}:
                decision = {"approve": {"reason": "The plan and observations address the public question.",
                                        "gates": []}}
            else:
                observation = next(key for key, row in ctx["observations"].items()
                                   if row["node"] == "scale" and row["accepted_for_current_graph"])
                decision = {"finish": {"result": {"$observation": observation, "field": ["result"]}}}
        return {"text": json.dumps(decision), "usage": {"prompt_tokens": 0, "completion_tokens": 0}}


def run_demo(method, trace_dir):
    options = {"config": {"review_batch_size": 1}} if method == "scimeld" else {}
    embedding = demo_embeddings() if method in {"scimeld", "scitoolagent"} else None
    return run(method, QUESTION, catalog=sample_catalog(), client=DemoClient(method),
               trace_dir=trace_dir, embedding=embedding, inputs=VALUES,
               answer_schema=ANSWER, case_id=f"demo-{method}", task_timeout=30,
               max_model_requests=30, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=(*METHODS, "all"), default="all")
    parser.add_argument("--trace-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()
    for method in METHODS if args.method == "all" else (args.method,):
        result = run_demo(method, args.trace_dir)
        if result["status"] != "completed" or result["final_answer"] != {"result": 18}:
            parser.exit(1, f"{method}: {result['status']}: {result.get('failure_reason')}\n"
                           f"Trace: {result['trace_path']}\n")
        print(json.dumps({"method": method, "answer": result["final_answer"], "trace": result["trace_path"]}))


if __name__ == "__main__":
    main()
