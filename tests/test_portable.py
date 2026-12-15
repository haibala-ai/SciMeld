"""Integration tests for the isolated public package."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

import httpx

from scimeld import OpenAICompatible, ToolCatalog, run
from scimeld.baselines.scimeld.knowledge import ToolKnowledge
from scimeld.baselines.scitoolagent.retrieval import GraphRetriever
from scimeld.demo import ANSWER, DemoClient, METHODS, QUESTION, VALUES, demo_embeddings, run_demo, sample_catalog


class PortableTest(unittest.TestCase):
    def test_all_methods_complete_a_task_with_a_trace(self):
        with TemporaryDirectory() as path:
            for method in METHODS:
                with self.subTest(method=method):
                    report = run_demo(method, path)
                    self.assertEqual(report["status"], "completed", report["failure_reason"])
                    self.assertEqual(report["final_answer"], {"result": 18})
                    self.assertEqual(Path(report["trace_path"]).parent.parent, Path(path))
                    trace = json.loads(Path(report["trace_path"]).read_text())
                    self.assertEqual(trace["baseline"], method)
                    self.assertEqual(trace["stats"]["scientific_calls"], 2)

    def test_two_retrievers_from_the_supplied_catalogue(self):
        catalog = sample_catalog()
        knowledge = ToolKnowledge(catalog, demo_embeddings())
        retrieval = knowledge.search(["scale a sum"], time.monotonic()+10)
        self.assertIn("ScaleInteger", retrieval["tools"])
        self.assertIn("SumIntegers", retrieval["tools"])
        self.assertNotIn("DescribeTools", retrieval["tools"])
        connections = knowledge.connections("ScaleInteger", "predecessors")["connections"]
        self.assertTrue(any(row["source_tool"] == "SumIntegers" for row in connections))
        retriever = GraphRetriever(catalog, demo_embeddings())
        ranked = retriever.retrieve("scale a sum", time.monotonic()+10)
        self.assertTrue(ranked["context_pairs"])
        self.assertEqual({tool["name"] for tool in ranked["tools"]}, {"ScaleInteger", "SumIntegers"})

    def test_serial_and_static_ablations(self):
        with TemporaryDirectory() as path:
            for variant in ("wo-parallel", "wo-all"):
                with self.subTest(variant=variant):
                    report = run("scimeld", QUESTION, catalog=sample_catalog(),
                                 client=DemoClient("scimeld"), trace_dir=path, inputs=VALUES,
                                 answer_schema=ANSWER, embedding=demo_embeddings(),
                                 scimeld_ablation=variant)
                    self.assertEqual(report["status"], "completed", report["failure_reason"])
                    self.assertFalse(report["ablation"]["parallel"])
                    if variant == "wo-all":
                        self.assertFalse(report["ablation"]["scientific_review"])
                        self.assertFalse(any(s.get("role") == "reviewer" for s in report["steps"]))

    def test_contract_failures_and_explicit_model_endpoint(self):
        catalog = sample_catalog()
        result = catalog.invoke("ScaleInteger", {"value": "six", "factor": 3})
        self.assertEqual(result["status"], "error")
        self.assertIn("integer", result["error"])
        with self.assertRaises(ValueError):
            ToolCatalog({"Test": {"description": "test", "input_schema": {"type": "object"},
                                  "output_schema": {"$ref": "https://invalid.test/schema"}}})

        def server(request):
            self.assertEqual(request.headers["authorization"], "Bearer demo-only")
            if request.url.path == "/v1/embeddings":
                return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1, 2]}]})
            self.assertEqual(request.url.path, "/v1/chat/completions")
            return httpx.Response(200, json={"choices": [{"message": {"content": "{}"},
                                                         "finish_reason": "stop"}]})

        with OpenAICompatible("https://example.test/v1", "demo", api_key="demo-only",
                              embedding_model="demo-embed", transport=httpx.MockTransport(server)) as client:
            self.assertEqual(client.request([], max_tokens=9, timeout=2)["text"], "{}")
            self.assertEqual(client.embed(["query"], timeout=2), [[1, 2]])


if __name__ == "__main__":
    unittest.main()
