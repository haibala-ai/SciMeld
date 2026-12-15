"""Semantic seeds, typed graph expansion and contextual reranking.

Adapted from HICAI-ZJU/SciToolAgent/scripts/custom_kg_retrievers.py,
commit ac1cf19fcef84e69f149db6da424afe4e9b2f11f (MIT, Jing Yu 2024).
"""

from collections import defaultdict, deque
from pathlib import Path
import json
import time

from scimeld.models.embeddings import RetrievalError, dot, unit


def build_adjacency(catalog):
    """Create upstream relation types from supplied input and output concepts."""
    graph = defaultdict(list)
    for name, spec in sorted(catalog.indexed_tools("embedding").items()):
        dataflow = spec.get("dataflow", {})
        for direction, relation, inverse in (
            ("inputs", "inputs", "is the input of"),
            ("outputs", "outputs", "is the output of"),
        ):
            for port in dataflow.get(direction, []):
                for concept in port.get("concepts", [port["concept"]]):
                    key = "concept:" + concept
                    graph[name].append((relation, key))
                    graph[key].append((inverse, name))
    return {key: list(dict.fromkeys(edges)) for key, edges in graph.items()}


class GraphRetriever:
    RELATIONS = {
        "inputs",
        "outputs",
        "is the input of",
        "is the output of",
        "has the functionality that",
    }
    INVALID_PAIRS = {("inputs", "is the input of"), ("outputs", "is the output of")}

    def __init__(self, catalog, embedding, *, graph=None, allowed=None, timeout=120):
        self.catalog = catalog
        self.config = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
        self.graph = build_adjacency(catalog) if graph is None else graph
        self.embedding = embedding
        self.dimension = embedding.identity["dimension"]
        allowed = allowed or (lambda name: name in catalog.tools)
        self.texts = {
            name: repr((name, "has the functionality that", spec["description"]))
            for name, spec in sorted(catalog.indexed_tools("embedding").items()) if allowed(name)
        }
        if not self.texts:
            raise RetrievalError("No indexed tools in the selected catalogue")
        encoded = embedding.encode(list(self.texts.values()), time.monotonic() + timeout)
        self.vectors = {name: unit(v, self.dimension)
                        for name, v in zip(self.texts, encoded, strict=True)}

    def neighbors(self, seed):
        queue = deque([(seed, (), 0)])
        seen = set()
        found = set()
        edges = 0
        while queue and edges < self.config["graph_edge_limit"]:
            node, history, depth = queue.popleft()
            if depth >= self.config["graph_depth"]:
                continue
            for relation, target in self.graph.get(node, []):
                if relation not in self.RELATIONS:
                    continue
                edges += 1
                if edges > self.config["graph_edge_limit"]:
                    break
                if history and (history[-1], relation) in self.INVALID_PAIRS:
                    continue
                state = (target, relation, depth + 1)
                if state in seen:
                    continue
                seen.add(state)
                if target in self.vectors and target != seed:
                    found.add(target)
                queue.append((target, history + (relation,), depth + 1))
        return found

    def retrieve(self, question, deadline):
        started = time.monotonic()
        q = unit(self.embedding.encode([question], deadline)[0], self.dimension)
        scores = {n: dot(q, v) for n, v in self.vectors.items()}
        seeds = sorted(scores, key=lambda n: (-scores[n], n))[
            : self.config["similarity_top_k"]
        ]
        weights = {n: scores[n] for n in seeds}
        contexts = []
        pairs = []
        for seed in seeds:
            related = sorted(self.neighbors(seed), key=lambda n: (-scores[n], n))[
                : self.config["context_candidates_per_seed"]
            ]
            for name in related:
                contexts.append(
                    self.texts[name] + " There is an existing tool: " + self.texts[seed]
                )
                pairs.append((seed, name))
        if contexts:
            vectors = self.embedding.encode(contexts, deadline)
            by_seed = {seed: [] for seed in seeds}
            for (seed, name), vector in zip(pairs, vectors):
                by_seed[seed].append((dot(q, unit(vector, self.dimension)), name))
            for seed, candidates in by_seed.items():
                for similarity, name in sorted(candidates, key=lambda x: (-x[0], x[1]))[
                    : self.config["similarity_top_k"]
                ]:
                    weights[name] = weights.get(name, 0) + scores[seed] * similarity
        names = sorted(weights, key=lambda n: (-weights[n], n))[
            : self.config["max_tools"]
        ]
        tools = []
        for name in names:
            spec = self.catalog.tools[name]
            triples = [
                [name, r, t] for r, t in self.graph.get(name, []) if r in self.RELATIONS
            ]
            tools.append(
                {
                    "name": name,
                    "description": spec["description"],
                    "graph_triples": triples,
                    "retrieval_score": weights[name],
                }
            )
        return {
            "tools": tools,
            "seed_tools": seeds,
            "context_pairs": len(contexts),
            "seconds": time.monotonic() - started,
            "algorithm": "semantic seeds + typed graph expansion + contextual embedding rerank + weighted accumulation",
            "embedding_usage": dict(self.embedding.stats),
        }
