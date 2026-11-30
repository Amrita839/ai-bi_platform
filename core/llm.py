"""Single place that talks to Gemini.

Key lookup order:
  1. Key typed into the sidebar for this session (never saved)
  2. Streamlit secrets  (.streamlit/secrets.toml or the Streamlit Cloud "Secrets" box)
  3. Environment / .env file

Model is configurable with GEMINI_MODEL. If that model is unavailable we try the
fallbacks below, so the app keeps working when Google retires a model name.
"""
from __future__ import annotations

import os
import re

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODELS = ["gemini-flash-latest", "gemini-2.5-flash", "gemini-2.5-flash-lite"]


class LLMNotConfigured(RuntimeError):
    pass


def _from_secrets(name: str) -> str:
    try:
        import streamlit as st
        return str(st.secrets.get(name, "") or "")
    except Exception:
        return ""


def get_api_key() -> str:
    try:
        import streamlit as st
        session_key = st.session_state.get("session_api_key", "")
        if session_key:
            return session_key.strip()
    except Exception:
        pass
    return (_from_secrets("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY", "")).strip()


def is_configured() -> bool:
    return bool(get_api_key())


def _models() -> list[str]:
    preferred = _from_secrets("GEMINI_MODEL") or os.getenv("GEMINI_MODEL", "")
    models = [preferred] if preferred else []
    return models + [m for m in DEFAULT_MODELS if m not in models]


def generate(prompt: str, *, temperature: float = 0.1) -> str:
    """Send a prompt, return plain text. Raises LLMNotConfigured if no key."""
    key = get_api_key()
    if not key:
        raise LLMNotConfigured("No Gemini API key found. Add GEMINI_API_KEY to your secrets or .env file.")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key)
    last_err: Exception | None = None
    for model in _models():
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=temperature),
            )
            return (resp.text or "").strip()
        except Exception as e:  # model missing / retired -> try next
            last_err = e
            msg = str(e).lower()
            if "not found" in msg or "404" in msg or "not supported" in msg:
                continue
            raise
    raise RuntimeError(f"No available Gemini model responded. Last error: {last_err}")


def friendly_error(err: Exception) -> str:
    msg = str(err)
    low = msg.lower()
    if isinstance(err, LLMNotConfigured):
        return msg
    if "api key not valid" in low or "api_key_invalid" in low or "permission" in low:
        return "Your Gemini API key was rejected. Check that it is correct and enabled at aistudio.google.com."
    if "429" in low or "quota" in low or "resource_exhausted" in low:
        return "Gemini rate limit reached. Wait a minute and try again."
    return re.sub(r"\s+", " ", msg)[:400]
