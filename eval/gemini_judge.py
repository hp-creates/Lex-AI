"""Lightweight Gemini REST judge client (zero extra dependencies, uses httpx)."""

import os
import time
from dataclasses import dataclass

import httpx
from dotenv import dotenv_values

from eval.config import BACKEND_DIR


@dataclass
class _SimpleResp:
    content: str


def _get_gemini_key() -> str:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    if not key:
        env_vals = dotenv_values(BACKEND_DIR / ".env")
        key = env_vals.get("GEMINI_API_KEY") or env_vals.get("GOOGLE_API_KEY") or ""
    if not key:
        raise RuntimeError("GEMINI_API_KEY not found in environment or backend/.env")
    return key


class GeminiJudge:
    """Drop-in invoke(prompt) wrapper for Google Gemini models via REST."""

    def __init__(self, model: str = "gemini-3.5-flash-lite", max_tokens: int = 512):
        self.model = model
        self.max_tokens = max_tokens
        self.api_key = _get_gemini_key()

    def invoke(self, prompt: str) -> _SimpleResp:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": self.max_tokens,
            },
        }
        last_err = None
        for attempt in range(5):
            try:
                r = httpx.post(url, json=payload, timeout=30.0)
                if r.status_code == 200:
                    data = r.json()
                    parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                    text = "".join(p.get("text", "") for p in parts)
                    return _SimpleResp(content=text)
                if r.status_code in (429, 503):
                    wait = 5 * (attempt + 1)
                    time.sleep(wait)
                    last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                    continue
                raise RuntimeError(f"Gemini API HTTP {r.status_code}: {r.text[:200]}")
            except Exception as e:
                last_err = str(e)
                time.sleep(3)
        raise RuntimeError(f"GeminiJudge failed after retries: {last_err}")
