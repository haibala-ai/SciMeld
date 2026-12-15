"""Validated vector operations and an adapter for caller-supplied encoders."""

import math
import time


class RetrievalError(RuntimeError):
    pass


def unit(vector, dimensions):
    if len(vector) != dimensions or any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
        for v in vector
    ):
        raise RetrievalError("Invalid embedding dimensions or values")
    norm = math.hypot(*vector)
    if not norm:
        raise RetrievalError("Zero embedding")
    return [v / norm for v in vector]


def dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b, strict=True))


class Embeddings:
    """Wrap embed(texts, *, timeout) and normalize returned vectors."""

    def __init__(self, embed, *, dimension, model="caller-supplied"):
        if type(dimension) is not int or dimension <= 0:
            raise ValueError("Embedding dimension must be positive")
        self.embed = embed
        self.identity = {"model": model, "dimension": dimension}
        self.stats = {"requests": 0, "texts": 0}

    def encode(self, texts, deadline):
        if not texts:
            return []
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Embedding deadline exceeded")
        self.stats["requests"] += 1
        self.stats["texts"] += len(texts)
        vectors = list(self.embed(texts, timeout=remaining))
        if len(vectors) != len(texts):
            raise RetrievalError("Encoder returned the wrong number of embeddings")
        if time.monotonic() > deadline:
            raise TimeoutError("Embedding deadline exceeded")
        return [unit(vector, self.identity["dimension"]) for vector in vectors]
