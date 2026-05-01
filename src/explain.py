from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

try:  # pragma: no cover - optional dependency
    from google import genai
except Exception as exc:  # pragma: no cover - optional dependency
    genai = None
    _GENAI_IMPORT_ERROR = exc
else:  # pragma: no cover - optional dependency
    _GENAI_IMPORT_ERROR = None


@dataclass(frozen=True)
class GeminiStatus:
    available: bool
    configured: bool
    success: bool
    rewritten_text: str | None = None
    message: str = ""
    error_detail: str | None = None


def get_gemini_status(api_key: str | None) -> GeminiStatus:
    if genai is None:
        detail = str(_GENAI_IMPORT_ERROR) if _GENAI_IMPORT_ERROR else "google-generativeai import failed."
        return GeminiStatus(
            available=False,
            configured=bool(api_key),
            success=False,
            message="Gemini SDK is not available in this environment.",
            error_detail=detail,
        )
    if not api_key:
        return GeminiStatus(
            available=True,
            configured=False,
            success=False,
            message="Gemini API key not configured in Streamlit secrets.",
        )
    return GeminiStatus(
        available=True,
        configured=True,
        success=False,
        message="Gemini is configured and ready for optional explanation rewrites.",
    )


@lru_cache(maxsize=32)
def rewrite_with_gemini(question: str, answer: str, explanation: str, api_key: str | None) -> GeminiStatus:
    status = get_gemini_status(api_key)
    if not status.available or not status.configured:
        return status

    try:
        client = genai.Client(api_key=api_key)
        prompt = (
            "Rewrite the following analytics result in one concise, business-friendly paragraph. "
            "Keep it under 70 words, avoid jargon, and do not add new facts.\n\n"
            f"Question: {question}\n"
            f"Answer: {answer}\n"
            f"Explanation: {explanation}"
        )
        response = client.models.generate_content(
            model="gemini-3.1-flash-lite",
            contents=prompt,
        )
        text = (getattr(response, "text", "") or "").strip()
        if not text:
            return GeminiStatus(
                available=True,
                configured=True,
                success=False,
                message="Gemini returned an empty rewrite. Using the local explanation instead.",
            )
        return GeminiStatus(
            available=True,
            configured=True,
            success=True,
            rewritten_text=text,
            message="Gemini rewrite applied.",
        )
    except Exception as exc:
        return GeminiStatus(
            available=True,
            configured=True,
            success=False,
            message="Gemini rewrite failed. Using the local explanation instead.",
            error_detail=str(exc),
        )
