from src.explain import get_gemini_status, rewrite_with_gemini


def test_gemini_status_without_key_is_not_configured():
    status = get_gemini_status(None)
    assert status.configured is False
    assert status.success is False
    assert status.message


def test_rewrite_with_gemini_without_key_returns_structured_status():
    status = rewrite_with_gemini("question", "answer", "explanation", None)
    assert status.rewritten_text is None
    assert status.success is False
    assert status.message
