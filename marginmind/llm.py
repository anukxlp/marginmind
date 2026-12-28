"""One small client for Gemini, Groq and Ollama.

All three offer an OpenAI-style chat endpoint, so only the address, key and
model name differ.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field

import requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
PROVIDERS = {
    "Gemini": {
        "url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "model": "gemini-3.5-flash", "env": "GEMINI_API_KEY",
        "key_page": "https://aistudio.google.com/apikey"},
    "Groq": {
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "model": "openai/gpt-oss-120b", "env": "GROQ_API_KEY",
        "key_page": "https://console.groq.com/keys"},
    "Ollama (local)": {
        "url": f"{OLLAMA_URL}/v1/chat/completions",
        "model": "gemma4:12b", "env": None, "key_page": None},
}


class LLMError(RuntimeError):
    """A model call failed. The message never contains the API key."""


@dataclass
class LLM:
    provider: str
    model: str
    key: str = field(default="", repr=False)  # never printed
    calls: int = 0

    def chat(self, system: str, user: str) -> str:
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        body = {"model": self.model, "temperature": 0.2,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}]}
        for attempt in range(2):
            self.calls += 1
            try:
                r = requests.post(PROVIDERS[self.provider]["url"], headers=headers, json=body,
                                  timeout=180 if "Ollama" in self.provider else 60)
            except requests.RequestException as err:
                raise LLMError(f"Could not reach {self.provider} ({type(err).__name__}).") from None
            if r.status_code in (429, 503) and attempt == 0:
                try:
                    wait = float(r.headers.get("retry-after", 5))
                except ValueError:
                    wait = 5.0
                if wait <= 30:
                    time.sleep(wait)
                    continue
            break
        if r.status_code != 200:
            hint = {400: "check the key and model name", 401: "the API key was rejected",
                    403: "the API key was rejected", 404: "model not found",
                    429: "rate limit reached, try again shortly"}.get(r.status_code, "")
            raise LLMError(f"{self.provider} returned an error {r.status_code}"
                           + (f": {hint}." if hint else "."))
        try:
            text = r.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise LLMError(f"{self.provider} sent a reply that could not be read.") from None
        if not text:
            raise LLMError(f"{self.provider} sent an empty reply.")
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()

    def chat_json(self, system: str, user: str) -> dict:
        text = self.chat(system + "\nReply with one JSON object and nothing else.", user)
        start = text.find("{")
        try:
            value, _ = json.JSONDecoder().raw_decode(text[start:]) if start >= 0 else (None, 0)
        except ValueError:
            value = None
        if not isinstance(value, dict):
            raise LLMError("The model did not return valid JSON.")
        return value
