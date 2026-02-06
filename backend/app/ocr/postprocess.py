from __future__ import annotations

import re


def normalize_text(text: str) -> str:
    """Lightweight OCR cleanup without aggressive rewrites."""
    cleaned = text.replace("ſ", "s")
    cleaned = re.sub(r"[ \t\r\f\v]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"([.!?])\1{1,}", r"\1", cleaned)
    cleaned = re.sub(r",\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"([,.;:!?])([^\s])", r"\1 \2", cleaned)
    cleaned = re.sub(r"\b0f\b", "of", cleaned)
    cleaned = re.sub(r"\b0n\b", "on", cleaned)
    cleaned = re.sub(r"\b1\b", "I", cleaned)
    cleaned = re.sub(r"\b5\b", "S", cleaned)
    cleaned = cleaned.strip()
    return cleaned


def llm_correct_text(text: str) -> str:
    """Stub for LLM correction.

    Replace the body of this function with a call to your LLM provider.
    Example (pseudo-code):
      - OpenAI: client.responses.create(model="gpt-4.1-mini", input=prompt)
      - Gemini: genai.GenerativeModel("gemini-1.5-pro").generate_content(prompt)
    Return the corrected text as a plain string.
    """
    return text


def postprocess_pipeline(text: str, use_llm: bool = False) -> str:
    normalized = normalize_text(text)
    if use_llm:
        return llm_correct_text(normalized)
    return normalized
