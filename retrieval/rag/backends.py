"""Pluggable LLM backends.

The pipeline treats the generator as a black box (REPLUG's framing): any
backend implementing `generate` works. An offline "echo" backend is included
so the retrieval machinery is fully testable without an API key.
"""
from __future__ import annotations

import json
import re
import urllib.request
from abc import ABC, abstractmethod


class LLMBackend(ABC):
    @abstractmethod
    def generate(self, prompt: str, system: str | None = None) -> str:
        ...


class EchoBackend(LLMBackend):
    """Offline backend: extracts a JSON payload if present, else echoes a
    short deterministic completion. Used for tests and the demo."""

    def generate(self, prompt: str, system: str | None = None) -> str:
        m = re.search(r"\{.*\}", prompt, re.DOTALL)
        if m:
            return json.dumps({
                "relevant": True,
                "answer": "offline-echo-answer",
                "supported": True,
                "useful": 4,
                "hypothetical": prompt[-200:],
            })
        return "offline-echo: " + prompt.strip().splitlines()[-1][:120]


class OpenAIBackend(LLMBackend):
    def __init__(self, model: str, api_key: str, base_url: str | None = None):
        self.model, self.api_key, self.base_url = model, api_key, base_url

    def generate(self, prompt: str, system: str | None = None) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        body = json.dumps({"model": self.model, "messages": messages, "temperature": 0}).encode()
        url = (self.base_url or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        req = urllib.request.Request(
            url, data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]


class OllamaBackend(LLMBackend):
    def __init__(self, model: str):
        self.model = model

    def generate(self, prompt: str, system: str | None = None) -> str:
        body = json.dumps({
            "model": self.model, "prompt": prompt, "stream": False,
            **({"system": system} if system else {}),
        }).encode()
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=body, headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["response"]


def make_llm(cfg) -> LLMBackend:
    if cfg.llm_backend == "openai":
        return OpenAIBackend(cfg.openai_model, cfg.openai_api_key, cfg.openai_base_url)
    if cfg.llm_backend == "ollama":
        return OllamaBackend(cfg.ollama_model)
    return EchoBackend()
