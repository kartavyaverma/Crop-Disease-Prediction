from __future__ import annotations

import os
import importlib

genai = importlib.util.find_spec("google.generativeai")


def generate_answer(query: str, context: str, disease: str, intent: str) -> str:
    if genai is None:
        raise RuntimeError("google-generativeai is not installed.")

    generativeai = importlib.import_module("google.generativeai")

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    generativeai.configure(api_key=api_key)

    prompt = f"""
You are an expert agricultural advisor.

Crop disease detected: {disease}

User question: {query}
User intent: {intent}

Relevant context:
{context}

Instructions:
- Give a clear, practical, non-repetitive answer.
- Focus primarily on {intent}.
- Use concise bullet points when useful.
- Be specific and actionable.
"""

    model_candidates = [
        "gemini-2.0-flash",
        "gemini-1.5-flash-latest",
        "gemini-1.5-flash",
    ]
    last_error: Exception | None = None
    for model_name in model_candidates:
        try:
            model = generativeai.GenerativeModel(model_name)
            response = model.generate_content(prompt)
            text = (response.text or "").strip()
            if text:
                return text
        except Exception as exc:  # pragma: no cover - runtime API dependent
            last_error = exc

    if last_error:
        raise RuntimeError(f"Gemini generation failed for all candidate models: {last_error}")
    raise RuntimeError("Gemini generation returned empty response.")