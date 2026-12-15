"""OpenAI-compatible generation and embedding endpoints."""

import time
from urllib.parse import urlsplit

import httpx

from .communication import CommunicationError


class OpenAICompatible:
    """A client for an explicit /v1 endpoint, including a local model server."""

    backend = "openai-compatible"

    def __init__(self, base_url, model, *, api_key=None, embedding_model=None,
                 json_mode=False, structured_outputs=False, transport=None):
        url = urlsplit(base_url)
        if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password:
            raise ValueError("Supply an HTTP(S) endpoint and pass credentials separately")
        if url.query or url.fragment or not model:
            raise ValueError("Supply a model and a base URL without a query or fragment")
        self.model = model
        self.embedding_model = embedding_model
        self.supports_response_schema = bool(structured_outputs)
        self.json_mode = bool(json_mode)
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(base_url=base_url.rstrip("/")+"/", headers=headers,
                                    transport=transport, trust_env=False)

    def _post(self, route, payload, timeout):
        try:
            response = self._client.post(route, json=payload, timeout=timeout)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            raise CommunicationError(f"Model endpoint returned HTTP {status}", service=route,
                                     category="http_error", http_status=status,
                                     retryable=status == 429 or 500 <= status < 600) from None
        except httpx.RequestError as exc:
            raise CommunicationError(f"Model request failed ({type(exc).__name__})",
                                     service=route, category="transport_error") from None
        try:
            data = response.json()
        except ValueError:
            raise ValueError("The model endpoint returned invalid JSON") from None
        if not isinstance(data, dict):
            raise ValueError("The model endpoint returned an invalid response object")
        return data

    def request(self, messages, *, max_tokens, timeout, response_schema=None):
        request = {"model": self.model, "messages": messages, "max_tokens": max_tokens}
        if response_schema is not None and self.supports_response_schema:
            request["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "decision", "schema": response_schema},
            }
        elif self.json_mode:
            request["response_format"] = {"type": "json_object"}
        started = time.monotonic()
        data = self._post("chat/completions", request, timeout)
        try:
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise ValueError("The model endpoint returned no chat choice") from None
        finish = choice.get("finish_reason")
        if not isinstance(content, str) or finish == "content_filter":
            raise ValueError("The model response does not contain a usable text decision")
        result = {
            "text": content,
            "model": data.get("model", self.model),
            "response_id": data.get("id"),
            "usage": data.get("usage"),
            "finish_reason": finish,
            "duration_seconds": time.monotonic() - started,
            "truncated": finish == "length",
        }
        if result["truncated"]:
            error = RuntimeError("Model decision was truncated")
            error.generation_response = result
            error.generation_usage = result["usage"]
            raise error
        return result

    def embed(self, texts, *, timeout):
        if not self.embedding_model:
            raise ValueError("Configure an embedding model for retrieval")
        data = self._post("embeddings", {"model": self.embedding_model, "input": texts}, timeout)
        rows = sorted(data["data"], key=lambda row: row["index"])
        if [row["index"] for row in rows] != list(range(len(texts))):
            raise ValueError("Embedding response indices do not match the request")
        return [row["embedding"] for row in rows]

    def close(self):
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
