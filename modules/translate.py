"""
Lightweight page/report translation.

Uses `deep-translator`'s free Google Translate wrapper so the language
selector works even when no OpenAI/Anthropic key is configured — it only
needs internet, not an LLM subscription. Every call is wrapped so a
translation failure (offline, service hiccup, package missing) never
breaks the app: it silently falls back to the original English text.
"""
from __future__ import annotations

from config import LANGUAGES


def _chunk_text(text: str, max_len: int = 4500) -> list[str]:
    """Google's free endpoint caps request length; split on blank lines
    so long report text still translates in one shot per chunk."""
    if len(text) <= max_len:
        return [text]
    paras = text.split("\n")
    chunks, current = [], ""
    for p in paras:
        candidate = f"{current}\n{p}" if current else p
        if len(candidate) > max_len and current:
            chunks.append(current)
            current = p
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def translate_text(text: str, target_language: str) -> dict:
    """Returns {"text": str, "translated": bool, "note": str}."""
    if target_language == "English" or not text or not text.strip():
        return {"text": text, "translated": False, "note": ""}

    target_code = LANGUAGES.get(target_language)
    if not target_code:
        return {"text": text, "translated": False, "note": f"Unknown language '{target_language}'."}

    try:
        from deep_translator import GoogleTranslator
    except ImportError:
        return {
            "text": text,
            "translated": False,
            "note": "Translation package not installed — run `pip install -r requirements.txt` to enable it.",
        }

    try:
        translator = GoogleTranslator(source="en", target=target_code)
        translated_chunks = [translator.translate(c) for c in _chunk_text(text)]
        return {"text": "\n".join(translated_chunks), "translated": True, "note": ""}
    except Exception as exc:  # noqa: BLE001 - network/service issues must degrade gracefully
        return {
            "text": text,
            "translated": False,
            "note": f"Translation service unavailable ({exc.__class__.__name__}) — showing English.",
        }
