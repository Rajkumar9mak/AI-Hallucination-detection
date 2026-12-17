"""
Shared Google Gemini SDK wrapper for ClaimGuard AI.

Supports the modern ``google-genai`` SDK (``from google import genai``) as primary,
with fallback support for legacy ``google-generativeai`` if present.
Explicitly classifies missing keys, invalid credentials, rate limits, and
network/timeout errors while redacting sensitive key material from logs and UI strings.
"""

import hashlib
import logging
import os
import re
from typing import Any, Optional, Protocol

logger = logging.getLogger(__name__)


class _GenAIClientProtocol(Protocol):
    @property
    def models(self) -> Any: ...


class _LegacyGenerativeModelProtocol(Protocol):
    def generate_content(self, *args: Any, **kwargs: Any) -> Any: ...


_client_cache: dict[str, _GenAIClientProtocol] = {}
_legacy_model_cache: dict[tuple[str, str], _LegacyGenerativeModelProtocol] = {}


def sanitize_error_message(message: object, secret: Optional[str] = None) -> str:
    """Redact API keys and tokens from error strings before logging or UI display."""
    text = str(message or "")
    if secret and len(secret) > 6:
        text = text.replace(secret, "[REDACTED_API_KEY]")
    for env_name in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY"):
        env_key = os.getenv(env_name, "")
        if env_key and len(env_key) > 6 and env_key != "your_google_api_key_here":
            text = text.replace(env_key, "[REDACTED_API_KEY]")
    # Redact standard Google (AIza...) and Groq (gsk_...) API key patterns
    text = re.sub(r"AIza[0-9A-Za-z\-_]{20,}", "[REDACTED_API_KEY]", text)
    text = re.sub(r"gsk_[0-9A-Za-z\-_]{16,}", "[REDACTED_API_KEY]", text)
    text = re.sub(r"(?i)(api[_-]?key\s*[=:]\s*)[^\s,;'\"]+", r"\1[REDACTED]", text)
    return text


def has_gemini_sdk() -> tuple[bool, Optional[str]]:
    """Return (available, sdk_name) for installed Gemini SDKs."""
    try:
        from google import genai  # noqa: F401
        return True, "google-genai"
    except ImportError:
        pass
    try:
        import google.generativeai  # noqa: F401
        return True, "google-generativeai"
    except ImportError:
        return False, None


def is_valid_api_key(api_key: Optional[str]) -> bool:
    """Return True only if an API key is present and non-placeholder."""
    if not api_key:
        return False
    cleaned = api_key.strip()
    if not cleaned or cleaned == "your_google_api_key_here":
        return False
    return len(cleaned) >= 10


def _classify_gemini_exception(exc: Exception, api_key: Optional[str] = None, model_name: Optional[str] = None) -> tuple[str, str]:
    """Map SDK/network exceptions into clear, sanitized error categories."""
    raw = sanitize_error_message(f"{type(exc).__name__}: {exc}", secret=api_key)
    lower = raw.lower()
    if any(k in lower for k in ("404", "not_found", "not found", "no longer available", "is not supported for generatecontent", "deprecated")):
        model_hint = f" '{model_name}'" if model_name else ""
        return (
            "model_not_found",
            f"Gemini model{model_hint} returned 404 NOT_FOUND / unavailable. Use a supported model such as 'gemini-3.8-flash' ({raw}).",
        )
    if any(k in lower for k in ("api_key_invalid", "invalid api key", "permission_denied", "401", "403", "unauthorized")):
        return "invalid_api_key", f"Invalid or unauthorized Gemini API key ({raw})."
    if any(k in lower for k in ("429", "resource_exhausted", "rate limit", "quota")):
        return "rate_limited", f"Gemini API rate limit or quota exceeded ({raw})."
    if any(k in lower for k in ("timeout", "timed out", "connection", "network", "dns", "ssl", "503", "502")):
        return "network_error", f"Gemini API network/timeout error ({raw})."
    return "api_error", raw


def reset_gemini_cache() -> None:
    """Clear cached SDK clients (useful in tests)."""
    _client_cache.clear()
    _legacy_model_cache.clear()


GROQ_MODELS: tuple[str, ...] = (
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
)


def is_groq_model(model_name: Optional[str]) -> bool:
    """Return True if the model identifier targets Groq Cloud inference."""
    m = (model_name or "").strip().lower()
    return bool(
        m in GROQ_MODELS
        or m.startswith("groq:")
        or m.startswith("llama-")
        or m.startswith("mixtral-")
        or m.startswith("gemma2-")
        or m.startswith("qwen-")
        or m.startswith("deepseek-")
    )


def _get_streamlit_secret_key(
    key_names: tuple[str, ...] = ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
) -> Optional[str]:
    """Read provider API keys from st.secrets if Streamlit is active."""
    try:
        import sys
        st = sys.modules.get("streamlit")
        if st is None:
            return None
        secrets = getattr(st, "secrets", None)
        if secrets is None:
            return None
        for k in key_names:
            val = secrets.get(k)
            if isinstance(val, str) and val.strip():
                return val.strip()
    except Exception:
        return None
    return None


def call_groq_text(
    prompt: str,
    model_name: str = "llama-3.3-70b-versatile",
    api_key: Optional[str] = None,
    temperature: float = 0.1,
    max_tokens: int = 1024,
    timeout_seconds: float = 30.0,
) -> dict:
    """
    Generate text from Groq Cloud's OpenAI-compatible Chat Completions endpoint
    without fabricating responses on failure.
    """
    clean_model = model_name.split(":", 1)[1].strip() if model_name.startswith("groq:") else model_name
    if api_key is not None:
        resolved_key: Optional[str] = api_key
    else:
        resolved_key = (
            os.getenv("GROQ_API_KEY")
            or _get_streamlit_secret_key(("GROQ_API_KEY",))
            or (
                os.getenv("GOOGLE_API_KEY")
                if (os.getenv("GOOGLE_API_KEY") or "").strip().startswith("gsk_")
                else None
            )
        )

    if not is_valid_api_key(resolved_key):
        return {
            "ok": False,
            "text": None,
            "sdk": None,
            "error_type": "missing_api_key",
            "error": "GROQ_API_KEY is not configured or contains a placeholder value.",
            "token_count": None,
        }

    key_str = str(resolved_key).strip()
    try:
        import httpx
    except ImportError:
        return {
            "ok": False,
            "text": None,
            "sdk": None,
            "error_type": "sdk_missing",
            "error": "httpx is required for Groq API calls.",
            "token_count": None,
        }

    try:
        resp = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {key_str}",
                "Content-Type": "application/json",
            },
            json={
                "model": clean_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=timeout_seconds,
        )
        if resp.status_code >= 400:
            err_body = sanitize_error_message(resp.text[:300], secret=key_str)
            if resp.status_code in (401, 403):
                err_type = "invalid_api_key"
            elif resp.status_code == 404:
                err_type = "model_not_found"
            elif resp.status_code == 429:
                err_type = "rate_limited"
            else:
                err_type = "api_error"
            return {
                "ok": False,
                "text": None,
                "sdk": "groq-httpx",
                "error_type": err_type,
                "error": f"Groq API error ({resp.status_code}): {err_body}",
                "token_count": None,
            }

        payload = resp.json()
        choices = payload.get("choices") or []
        text = (((choices[0] if choices else {}).get("message") or {}).get("content") or "").strip()
        if not text:
            return {
                "ok": False,
                "text": None,
                "sdk": "groq-httpx",
                "error_type": "empty_response",
                "error": "Groq returned an empty response.",
                "token_count": None,
            }

        usage = payload.get("usage") or {}
        token_count = {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
        } if usage else None

        return {
            "ok": True,
            "text": text,
            "sdk": "groq-httpx",
            "error_type": None,
            "error": None,
            "token_count": token_count,
        }
    except Exception as e:
        err_type, err_msg = _classify_gemini_exception(e, api_key=key_str, model_name=clean_model)
        logger.warning("Groq API call failed [%s]: %s", err_type, err_msg)
        return {
            "ok": False,
            "text": None,
            "sdk": "groq-httpx",
            "error_type": err_type,
            "error": err_msg,
            "token_count": None,
        }


def call_llm_text(
    prompt: str,
    model_name: str = "gemini-3.8-flash",
    api_key: Optional[str] = None,
    temperature: float = 0.1,
    max_tokens: int = 1024,
    timeout_seconds: float = 30.0,
) -> dict:
    """Unified dispatcher routing Groq models to call_groq_text and Gemini models to call_gemini_text."""
    if is_groq_model(model_name):
        return call_groq_text(
            prompt=prompt,
            model_name=model_name,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
        )
    return call_gemini_text(
        prompt=prompt,
        model_name=model_name,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
    )


def call_gemini_text(
    prompt: str,
    model_name: str = "gemini-3.8-flash",
    api_key: Optional[str] = None,
    temperature: float = 0.1,
    max_tokens: int = 1024,
    timeout_seconds: float = 30.0,
) -> dict:
    """
    Generate text from Gemini without inventing responses on failure.

    Returns:
        Dict with keys:
            ok (bool), text (Optional[str]), sdk (Optional[str]),
            error_type (Optional[str]), error (Optional[str]),
            token_count (Optional[dict]).
    """
    resolved_key = (
        api_key
        if api_key is not None
        else (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or _get_streamlit_secret_key())
    )
    if not is_valid_api_key(resolved_key):
        return {
            "ok": False,
            "text": None,
            "sdk": None,
            "error_type": "missing_api_key",
            "error": "GOOGLE_API_KEY is not configured or contains a placeholder value.",
            "token_count": None,
        }
    if str(resolved_key).strip().startswith("gsk_"):
        return {
            "ok": False,
            "text": None,
            "sdk": None,
            "error_type": "invalid_api_key",
            "error": "Key starts with 'gsk_' (Groq API key). Select a Groq model (e.g. llama-3.3-70b-versatile) or set a Google Gemini key.",
            "token_count": None,
        }

    available, sdk_name = has_gemini_sdk()
    if not available:
        return {
            "ok": False,
            "text": None,
            "sdk": None,
            "error_type": "sdk_missing",
            "error": "Neither google-genai nor google-generativeai SDK is installed.",
            "token_count": None,
        }

    key_str = str(resolved_key).strip()
    key_hash = hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:16]

    if sdk_name == "google-genai":
        try:
            from google import genai
            from google.genai import types

            if key_hash not in _client_cache:
                _client_cache[key_hash] = genai.Client(
                    api_key=key_str,
                    http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
                )
            client = _client_cache[key_hash]
            config = types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
            )
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
            text = (getattr(response, "text", None) or "").strip()
            if not text:
                return {
                    "ok": False,
                    "text": None,
                    "sdk": sdk_name,
                    "error_type": "empty_response",
                    "error": "Gemini returned an empty response.",
                    "token_count": None,
                }

            token_count = None
            usage = getattr(response, "usage_metadata", None)
            if usage is not None:
                token_count = {
                    "prompt_tokens": getattr(usage, "prompt_token_count", None),
                    "completion_tokens": getattr(usage, "candidates_token_count", None),
                    "total_tokens": getattr(usage, "total_token_count", None),
                }

            return {
                "ok": True,
                "text": text,
                "sdk": sdk_name,
                "error_type": None,
                "error": None,
                "token_count": token_count,
            }
        except Exception as e:
            err_type, err_msg = _classify_gemini_exception(e, api_key=key_str, model_name=model_name)
            logger.warning("Gemini (%s) call failed [%s]: %s", sdk_name, err_type, err_msg)
            return {
                "ok": False,
                "text": None,
                "sdk": sdk_name,
                "error_type": err_type,
                "error": err_msg,
                "token_count": None,
            }

    # Legacy google-generativeai fallback if only old SDK is installed
    try:
        import google.generativeai as legacy_genai  # type: ignore

        cache_k = (key_hash, model_name)
        if cache_k not in _legacy_model_cache:
            legacy_genai.configure(api_key=key_str)
            _legacy_model_cache[cache_k] = legacy_genai.GenerativeModel(model_name)
        model = _legacy_model_cache[cache_k]
        response = model.generate_content(
            prompt,
            generation_config={
                "temperature": temperature,
                "max_output_tokens": max_tokens,
            },
        )
        text = (getattr(response, "text", None) or "").strip()
        if not text:
            return {
                "ok": False,
                "text": None,
                "sdk": sdk_name,
                "error_type": "empty_response",
                "error": "Gemini returned an empty response.",
                "token_count": None,
            }
        token_count = None
        usage = getattr(response, "usage_metadata", None)
        if usage is not None:
            token_count = {
                "prompt_tokens": getattr(usage, "prompt_token_count", None),
                "completion_tokens": getattr(usage, "candidates_token_count", None),
                "total_tokens": getattr(usage, "total_token_count", None),
            }
        return {
            "ok": True,
            "text": text,
            "sdk": sdk_name,
            "error_type": None,
            "error": None,
            "token_count": token_count,
        }
    except Exception as e:
        err_type, err_msg = _classify_gemini_exception(e, api_key=key_str, model_name=model_name)
        logger.warning("Gemini (%s) call failed [%s]: %s", sdk_name, err_type, err_msg)
        return {
            "ok": False,
            "text": None,
            "sdk": sdk_name,
            "error_type": err_type,
            "error": err_msg,
            "token_count": None,
        }
