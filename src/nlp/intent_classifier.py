from __future__ import annotations


def get_intent(query: str) -> str:
    q = (query or "").lower()

    if "prevent" in q or "prevention" in q:
        return "prevention"
    if "treat" in q or "cure" in q:
        return "treatment"
    if "manage" in q or "management" in q:
        return "management"
    if "why" in q or "cause" in q or "happen" in q:
        return "cause"
    return "general"
