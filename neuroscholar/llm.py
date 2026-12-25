"""Thin wrapper around a LangChain chat model.

Why a wrapper: every agent node needs the same three things - call the model, get plain
text back, and (for planner/grader/critic) parse JSON robustly - plus token accounting
for the UI. Providers are chosen in config.PROVIDERS; this is the only file that builds chat models.
"""
from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage


class LLMError(RuntimeError):
    """The model call itself failed (bad key, network, rate limit...)."""


class LLMParseError(LLMError):
    """The model answered, but not with usable JSON. Nodes fall back gracefully on this."""


def message_text(content: Any) -> str:
    """Normalise LangChain message content (str or list of blocks) to plain text."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type", "text") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts)


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (tolerates ``` fences and chatter)."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    for candidate in (cleaned, _outer_braces(cleaned)):
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    raise LLMParseError(f"Model did not return a JSON object: {text[:200]!r}")


def _outer_braces(text: str) -> str:
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start != -1 and end > start else ""


class LLMClient:
    def __init__(self, api_key: str = "", model: str = "claude-sonnet-5-5",
                 chat: Any = None, max_tokens: int = 2000,
                 provider: str = "anthropic", base_url: str = ""):
        from .config import PROVIDERS

        self.model, self.provider = model, provider
        info = PROVIDERS.get(provider, PROVIDERS["anthropic"])
        self.label = info["label"]
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
        if chat is not None:  # injected (tests / other providers)
            self.chat = chat
            return
        if not api_key:
            raise LLMError(
                f"No {self.label} API key configured. Add {info['key_env']} to your .env file "
                "(or hosting secrets), or paste a key in the sidebar."
            )
        if provider == "anthropic":
            from langchain_anthropic import ChatAnthropic

            self.chat = ChatAnthropic(
                model=model, api_key=api_key, max_tokens=max_tokens, timeout=90, max_retries=2
            )
        else:
            from langchain_openai import ChatOpenAI

            # Reasoning-capable models spend part of the budget on hidden thinking, so allow more room.
            self.chat = ChatOpenAI(
                model=model, api_key=api_key, base_url=base_url or info["base_url"] or None,
                max_tokens=max(max_tokens, 4096), timeout=90, max_retries=2,
            )

    def invoke(self, system: str, user: str) -> str:
        try:
            response = self.chat.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        except Exception as exc:  # network, auth, rate limit, ...
            raise LLMError(_friendly_error(exc, self.label)) from exc
        meta = getattr(response, "usage_metadata", None) or {}
        self.usage["calls"] += 1
        self.usage["input_tokens"] += int(meta.get("input_tokens", 0) or 0)
        self.usage["output_tokens"] += int(meta.get("output_tokens", 0) or 0)
        return message_text(response.content).strip()

    def json(self, system: str, user: str) -> dict:
        return extract_json(self.invoke(system, user))


def _friendly_error(exc: Exception, label: str = "Anthropic") -> str:
    text = str(exc)
    low = text.lower()
    status = getattr(exc, "status_code", None)
    if status is None:   # SDK messages look like "Error code: 401 - {...}"; match only that shape
        m = re.search(r"(?:error code|status(?: code)?|http)[:\s]+(\d{3})\b|^(\d{3})\s", low)
        status = int(m.group(1) or m.group(2)) if m else None
    if status in (401, 403) or "authentication" in low or "invalid x-api-key" in low or "api key not valid" in low:
        return f"The {label} API rejected the key (authentication failed). Check the API key in .env."
    if status == 429 or re.search(r"\brate[ _-]?limit|\bquota\b", low):
        return f"The {label} API rate limit or quota was hit. Wait a moment (free tiers are limited) and try again."
    if status == 404 or "not_found" in low:
        return (f"The model name was not found by the {label} API. Set LLM_MODEL to a model your account can use. "
                f"Details: {text[:200]}")
    return f"The language-model call failed: {text[:300]}"
