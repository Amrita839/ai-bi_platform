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
import time

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODELS = ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-flash-latest",
                  "gemini-3-flash-preview", "gemini-2.5-flash"]
_SKIP = ("tts", "image", "live", "audio", "embedding", "transcribe", "translate", "omni", "robotics")
_working_model: str | None = None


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

    global _working_model
    client = genai.Client(api_key=key)
    cfg = types.GenerateContentConfig(temperature=temperature)

    def busy(e: Exception) -> bool:
        msg = str(e).lower()
        return any(k in msg for k in ("503", "unavailable", "overloaded", "high demand", "429", "resource_exhausted"))

    def call(model: str) -> str:
        for attempt in range(2):  # one quick retry when Google is busy
            try:
                resp = client.models.generate_content(model=model, contents=prompt, config=cfg)
                return (resp.text or "").strip()
            except Exception as e:
                if attempt == 0 and busy(e):
                    time.sleep(1.5)
                    continue
                raise

    def unavailable(e: Exception) -> bool:
        msg = str(e).lower()
        moved = "not found" in msg or "404" in msg or "not supported" in msg or "no longer available" in msg
        return moved or busy(e)  # either way, try the next model

    tried: list[str] = []
    candidates = ([_working_model] if _working_model else []) + _models()
    last_err: Exception | None = None
    for model in candidates:
        if model in tried:
            continue
        tried.append(model)
        try:
            out = call(model)
            _working_model = model
            return out
        except Exception as e:
            last_err = e
            if unavailable(e):
                continue
            raise

    # none of the known names work for this key: ask Google which models it can use
    for m in _discover_flash_models(client):
        if m in tried:
            continue
        tried.append(m)
        try:
            out = call(m)
            _working_model = m
            return out
        except Exception as e:
            last_err = e
            if unavailable(e):
                continue
            raise
    raise RuntimeError(f"No available Gemini model responded. Last error: {last_err}")


def _discover_flash_models(client) -> list[str]:
    """Text 'flash' models this key can call, newest first."""
    names = []
    try:
        for m in client.models.list():
            name = (m.name or "").replace("models/", "")
            actions = [a.lower() for a in (getattr(m, "supported_actions", None) or [])]
            if "flash" not in name or any(k in name for k in _SKIP):
                continue
            if actions and "generatecontent" not in actions:
                continue
            names.append(name)
    except Exception:
        return []

    def version(n: str):
        import re as _re
        v = _re.search(r"(\d+(?:\.\d+)?)", n)
        return (float(v.group(1)) if v else 0.0, "lite" not in n, "preview" not in n)

    return sorted(set(names), key=version, reverse=True)


def friendly_error(err: Exception) -> str:
    msg = str(err)
    low = msg.lower()
    if isinstance(err, LLMNotConfigured):
        return msg
    if "api key not valid" in low or "api_key_invalid" in low or "permission" in low:
        return "Your Gemini API key was rejected. Check that it is correct and enabled at aistudio.google.com."
    if "429" in low or "quota" in low or "resource_exhausted" in low:
        return "Gemini rate limit reached. Wait a minute and try again."
    if "503" in low or "unavailable" in low or "high demand" in low or "overloaded" in low:
        return "Gemini is very busy right now (Google-side). Please try again in a few seconds."
    return re.sub(r"\s+", " ", msg)[:400]
