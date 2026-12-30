"""JSON generation adapters. Callables using the same messages contract work too."""

import base64
import json
import os
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

import requests


class ProviderError(RuntimeError):
    pass


@dataclass(frozen=True)
class Provider:
    model: str
    url: str = "http://127.0.0.1:11434"
    protocol: str = "ollama"
    key: str | None = field(default=None, repr=False)

    def __post_init__(self):
        if self.protocol not in ("ollama", "compatible") or not self.model:
            raise ValueError("Set a model and supported protocol.")
        parsed = urlparse(self.url)
        if not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Supply a base URL without credentials, query or fragment.")
        if parsed.scheme != "https" and not (
            parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        ):
            raise ValueError("Use HTTPS or a loopback endpoint.")

    def __call__(self, messages, *, image=None):
        headers = {"Authorization": "Bearer " + self.key} if self.key else {}
        body = {"model": self.model, "messages": messages, "stream": False}
        local = self.protocol == "ollama"
        if local:
            path = "/api/chat"
            body.update(
                format="json",
                think=False,
                options={
                    "temperature": 0,
                    "num_predict": 384,
                    "num_ctx": 4096 if image is not None else 8192,
                },
            )
        else:
            path = "/chat/completions"
            body.update(temperature=0, max_tokens=384, response_format={"type": "json_object"})
        if image is not None:
            data = base64.b64encode(image).decode("ascii")
            last = messages[-1].copy()
            if local:
                last["images"] = [data]
            else:
                last["content"] = [
                    {"type": "text", "text": last["content"]},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}},
                ]
            body["messages"] = [*messages[:-1], last]
        for attempt in range(3):
            try:
                response = requests.post(
                    self.url.rstrip("/") + path,
                    json=body,
                    headers=headers,
                    timeout=(5, 180 if image is not None else 120),
                    allow_redirects=False,
                )
                if response.status_code in {429, 502, 503, 504} and attempt < 2:
                    time.sleep(0.5 * 2**attempt)
                    continue
                if response.status_code != 200:
                    raise ProviderError(f"Model HTTP {response.status_code}")
                payload = response.json()
                msg = payload["message"] if local else payload["choices"][0]["message"]
                return json.loads(msg["content"])
            except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
                raise ProviderError("Model unavailable or invalid JSON") from exc


def configured(role="answer"):
    prefix = {"answer": "RAG_", "vision": "VISION_", "judge": "JUDGE_"}[role]
    protocol = os.getenv(prefix + "PROTOCOL", "ollama")
    if protocol == "ollama":
        fallback = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b") if role == "answer" else ""
        return Provider(
            os.getenv(prefix + "MODEL", fallback),
            os.getenv(prefix + "URL", os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")),
        )
    return Provider(
        os.getenv(prefix + "MODEL", ""),
        os.getenv(prefix + "URL", ""),
        protocol,
        os.getenv(prefix + "API_KEY"),
    )


def ollama_chat(messages):
    """Backward compatible entry point for the original service."""
    return configured()(messages)
