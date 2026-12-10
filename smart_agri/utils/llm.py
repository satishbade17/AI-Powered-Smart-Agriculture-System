"""Generative-AI layer: works with Anthropic Claude or Google Gemini (REST), or fully offline.

No SDK needed - plain `requests`. If no API key is configured (or a call fails) the app
falls back to an offline answer built from the retrieved knowledge-base passages, so the
project always runs during a demo / viva.
"""
from __future__ import annotations

import os

import requests

SYSTEM = (
    "You are KrishiMitra, a practical and friendly agriculture advisor for small and medium farmers "
    "in India. Give clear, safe, step-by-step advice in simple words. Use the knowledge-base excerpts "
    "when they are relevant and say so if you are unsure. For pesticide or fertilizer questions, always "
    "tell the farmer to follow the product label and to confirm doses with the local agriculture "
    "officer or Krishi Vigyan Kendra (KVK). Never invent government scheme amounts. "
    "Reply in {language}. Keep answers short (under 250 words) unless asked for detail."
)


def _secret(name: str) -> str:
    try:
        import streamlit as st

        return str(st.secrets.get(name, "") or "")
    except Exception:
        return ""


def get_cfg(state) -> dict:
    """Build the LLM configuration from Streamlit session state, env vars or secrets."""
    label = state.get("provider_label", "Offline (no API key)")
    key = (state.get("api_key") or "").strip()
    model = (state.get("llm_model") or "").strip()
    provider = "offline"
    if label.startswith("Anthropic"):
        provider = "anthropic"
        key = key or os.getenv("ANTHROPIC_API_KEY", "") or _secret("ANTHROPIC_API_KEY")
        model = model or os.getenv("LLM_MODEL", "") or "claude-sonnet-5-5"
    elif label.startswith("Google"):
        provider = "gemini"
        key = key or os.getenv("GEMINI_API_KEY", "") or _secret("GEMINI_API_KEY")
        model = model or os.getenv("LLM_MODEL", "") or "gemini-2.0-flash"
    if provider != "offline" and not key:
        provider = "offline"
    return {"provider": provider, "key": key, "model": model, "language": state.get("language", "English")}


def _first_user(messages: list[dict]) -> list[dict]:
    """APIs require the conversation to start with a user turn."""
    msgs = list(messages)
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    return msgs


def chat(messages: list[dict], system: str, cfg: dict, max_tokens: int = 900) -> str:
    messages = _first_user(messages)
    if cfg["provider"] == "anthropic":
        r = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": cfg["key"],
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={"model": cfg["model"], "max_tokens": max_tokens, "system": system, "messages": messages},
            timeout=60,
        )
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"])
    if cfg["provider"] == "gemini":
        contents = [
            {"role": "user" if m["role"] == "user" else "model", "parts": [{"text": m["content"]}]} for m in messages
        ]
        r = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{cfg['model']}:generateContent",
            headers={"x-goog-api-key": cfg["key"], "content-type": "application/json"},
            json={
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": contents,
                "generationConfig": {"maxOutputTokens": max_tokens},
            },
            timeout=60,
        )
        r.raise_for_status()
        parts = r.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts)
    raise RuntimeError("offline")


def offline_answer(chunks: list[dict]) -> str:
    if not chunks:
        return (
            "**Offline mode** - no AI key is configured and I found nothing relevant in the "
            "knowledge base. Add an API key in the sidebar (Generative AI settings) for full answers."
        )
    out = ["**Offline mode** (no AI key set) - most relevant notes from the built-in knowledge base:\n"]
    for c in chunks[:3]:
        text = c["text"].strip().replace("\n", " ")
        out.append(f"- {text[:450]}{'...' if len(text) > 450 else ''}  \n  *(source: {c['source']})*")
    out.append("\nAdd an API key in the sidebar to get a complete, translated answer.")
    return "\n".join(out)


def answer(question: str, history: list[dict], chunks: list[dict], cfg: dict) -> tuple[str, str]:
    """RAG answer: retrieved chunks go into the system prompt. Returns (text, mode)."""
    context = "\n\n".join(f"[{i + 1}] ({c['source']}) {c['text']}" for i, c in enumerate(chunks))
    system = SYSTEM.format(language=cfg["language"])
    if context:
        system += "\n\nKnowledge-base excerpts:\n" + context
    msgs = history[-8:] + [{"role": "user", "content": question}]
    try:
        return chat(msgs, system, cfg), cfg["provider"]
    except Exception as exc:
        text = offline_answer(chunks)
        if cfg["provider"] != "offline":
            text = f"_AI call failed ({type(exc).__name__}). Showing offline answer instead._\n\n" + text
        return text, "offline"


def explain(prompt: str, cfg: dict) -> tuple[str | None, str]:
    """One-shot explanation (crop / disease advice). Returns (text or None, mode)."""
    if cfg["provider"] == "offline":
        return None, "offline"
    try:
        text = chat([{"role": "user", "content": prompt}], SYSTEM.format(language=cfg["language"]), cfg)
        return text, cfg["provider"]
    except Exception as exc:
        return f"AI call failed ({type(exc).__name__}: {exc})", "error"
