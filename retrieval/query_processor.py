"""
Domain-neutral query processing module for RAG retrieval.

Provides optional, toggleable query rewriting (filler removal) and conservative
query expansion while preserving the original query and full transformation trace.
"""

import re
from typing import Optional

# Strictly domain-neutral English/formatting abbreviations
_GENERIC_EXPANSIONS: dict[str, str] = {
    "vs": "versus",
    "info": "information",
    "doc": "document",
    "docs": "documents",
    "avg": "average",
    "max": "maximum",
    "min": "minimum",
    "config": "configuration",
    "cfg": "configuration",
    "eq": "equals",
    "diff": "difference",
}

_FILLER_PREFIXES = (
    r"^(?:please\s+)?(?:can|could|would)\s+you\s+(?:please\s+)?(?:tell\s+me|explain|describe|summarize|find|show\s+me)\s+",
    r"^(?:please\s+)?(?:tell\s+me|explain|describe|summarize|find)\s+",
    r"^what\s+does\s+the\s+(?:document|pdf|file|text|source)\s+say\s+about\s+",
    r"^according\s+to\s+the\s+(?:document|pdf|file|text|source)[,:]?\s+",
)


def rewrite_query(query: str) -> tuple[str, bool]:
    """
    Conservatively remove conversational wrapper phrases without inventing terms.

    Returns:
        (rewritten_query, rewriting_applied)
    """
    cleaned = " ".join((query or "").strip().split())
    if not cleaned:
        return "", False

    rewritten = cleaned
    for pat in _FILLER_PREFIXES:
        candidate = re.sub(pat, "", rewritten, flags=re.IGNORECASE).strip(" ?.,:")
        # Only accept rewrite if substantial core content remains
        if len(candidate.split()) >= 2:
            rewritten = candidate
            break

    changed = rewritten.lower() != cleaned.lower()
    return (rewritten if changed else cleaned), changed


def expand_query(query: str) -> tuple[str, bool, list[str]]:
    """
    Conservatively expand generic abbreviations cleanly without domain assumptions.

    Returns:
        (expanded_query, expansion_applied, added_terms)
    """
    cleaned = " ".join((query or "").strip().split())
    if not cleaned:
        return "", False, []

    tokens = re.findall(r"[A-Za-z0-9_]+", cleaned.lower())
    added: list[str] = []
    seen = set(tokens)

    for tok in tokens:
        exp = _GENERIC_EXPANSIONS.get(tok)
        if exp and exp not in seen:
            added.append(exp)
            seen.add(exp)

    if not added:
        return cleaned, False, []
    return f"{cleaned} {' '.join(added)}", True, added


def process_query(
    query: str,
    enable_expansion: bool = True,
    enable_rewriting: bool = False,
) -> dict:
    """
    Apply optional query rewriting and expansion while preserving full traceability.
    """
    original = (query or "").strip()
    if not original:
        return {
            "original_query": "",
            "rewritten_query": "",
            "expanded_query": "",
            "effective_query": "",
            "rewriting_enabled": bool(enable_rewriting),
            "expansion_enabled": bool(enable_expansion),
            "rewriting_applied": False,
            "expansion_applied": False,
            "added_terms": [],
        }

    current = " ".join(original.split())
    rewritten = current
    rewriting_applied = False

    if enable_rewriting:
        rewritten, rewriting_applied = rewrite_query(current)
        current = rewritten

    expanded = current
    expansion_applied = False
    added_terms: list[str] = []

    if enable_expansion:
        expanded, expansion_applied, added_terms = expand_query(current)
        current = expanded

    return {
        "original_query": original,
        "rewritten_query": rewritten,
        "expanded_query": expanded,
        "effective_query": current,
        "rewriting_enabled": bool(enable_rewriting),
        "expansion_enabled": bool(enable_expansion),
        "rewriting_applied": rewriting_applied,
        "expansion_applied": expansion_applied,
        "added_terms": added_terms,
    }
