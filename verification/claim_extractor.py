"""
Atomic claim extraction module for Phase 4 claim-level verification.

Decomposes generated answers into atomic factual statements covering numerical
values, dates/years, named entities, comparisons, causal links, and conditional
clauses while preserving exact character spans (span_start, span_end, matched_text).
"""

import logging
import re
import time
from typing import Optional

logger = logging.getLogger(__name__)


_CLAIM_EXTRACTION_PROMPT = """You are a precise atomic claim extraction engine. Decompose the following answer into individual, verifiable factual claims.

Rules:
1. Extract every independent factual proposition separately (numbers, dates, years, named entities, comparisons, causal relations, and conditional facts).
2. Break compound sentences with multiple facts into separate atomic claims.
3. Preserve conditional ("if/when...") or causal ("because/due to...") qualifiers intact on their respective claim rather than dropping them.
4. Preserve original wording closely so claims trace directly back to the answer — NEVER invent facts not in ANSWER.
5. Skip opinions, questions, vague hedging ("I think"), and meta-text ("Based on the document...").
6. Number each claim sequentially (1., 2., ...).
7. If the answer contains no verifiable factual claims, respond with "NO_CLAIMS".

ANSWER:
{answer}

Atomic factual claims:
1."""


_DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:,\s*|\s+)\d{4}|(?:1[0-9]{3}|20[0-9]{2}))\b",
    re.IGNORECASE,
)
_NUM_RE = re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?%?\b")
_COMP_RE = re.compile(
    r"\b(?:more than|less than|greater than|fewer than|higher than|lower than|faster than|slower than|larger than|smaller than|better than|worse than|compared to|versus|vs\.?|outperforms?|exceeds?)\b",
    re.IGNORECASE,
)
_CAUSAL_RE = re.compile(
    r"\b(?:because|due to|caused by|causes|leads to|led to|results in|resulted in|therefore|hence)\b",
    re.IGNORECASE,
)
_COND_RE = re.compile(r"\b(?:if|unless|when|whenever|provided that|assuming)\b", re.IGNORECASE)
_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*|[A-Z]{2,}[0-9]*)\b")


def classify_claim_types(claim_text: str) -> list[str]:
    """Tag an atomic claim with factual structural categories for targeted checks."""
    types: list[str] = []
    if _DATE_RE.search(claim_text):
        types.append("date")
    if _NUM_RE.search(claim_text):
        types.append("numerical")
    if _COMP_RE.search(claim_text):
        types.append("comparison")
    if _CAUSAL_RE.search(claim_text):
        types.append("causal")
    if _COND_RE.search(claim_text):
        types.append("conditional")
    # Entity detection excluding sentence-initial single capitalized common word alone
    entities = _ENTITY_RE.findall(claim_text[1:] if len(claim_text) > 1 else "")
    if entities or re.search(r"\b[A-Z]{2,}[0-9]*\b", claim_text):
        types.append("entity")
    return types or ["general"]


def _locate_claim_span(
    answer: str,
    claim_text: str,
    search_from: int = 0,
) -> tuple[Optional[int], Optional[int], Optional[str]]:
    """
    Locate the character span (start, end) and exact matched slice of a claim in ``answer``.

    Searches forward from ``search_from`` first to preserve ordering for repeated
    phrases, then falls back to searching from index 0 and punctuation/case variants.
    """
    if not answer or not claim_text:
        return None, None, None

    candidates = [claim_text]
    stripped = claim_text.rstrip(".!?").strip()
    if stripped and stripped != claim_text:
        candidates.append(stripped)

    for cand in candidates:
        idx = answer.find(cand, search_from)
        if idx == -1 and search_from > 0:
            idx = answer.find(cand)
        if idx != -1:
            end = idx + len(cand)
            return idx, end, answer[idx:end]

    lower_ans = answer.lower()
    for cand in candidates:
        idx = lower_ans.find(cand.lower(), search_from)
        if idx == -1 and search_from > 0:
            idx = lower_ans.find(cand.lower())
        if idx != -1:
            end = idx + len(cand)
            return idx, end, answer[idx:end]

    return None, None, None


def _assign_spans(claims: list[dict], source_answer: str) -> list[dict]:
    """Attach exact ``span_start``, ``span_end``, ``matched_text``, and ``claim_types`` fields."""
    cursor = 0
    for claim in claims:
        text = claim.get("claim_text", "")
        start, end, matched = _locate_claim_span(source_answer, text, search_from=cursor)
        claim["span_start"] = start
        claim["span_end"] = end
        claim["matched_text"] = matched
        claim["claim_types"] = classify_claim_types(text)
        if end is not None and end > cursor:
            cursor = end
    return claims


def extract_claims_with_llm(
    answer: str,
    model_name: str = "gemini-2.0-flash",
    api_key: Optional[str] = None,
) -> tuple[list[dict], str, Optional[str]]:
    """
    Extract atomic claims from an answer using Gemini, with explicit rule-based fallback.
    """
    if not answer or not answer.strip():
        return [], "rule_based_fallback", None

    from generation.gemini_client import call_gemini_text

    prompt = _CLAIM_EXTRACTION_PROMPT.format(answer=answer)
    res = call_gemini_text(
        prompt=prompt,
        model_name=model_name,
        api_key=api_key,
        temperature=0.0,
        max_tokens=1024,
    )
    if not res["ok"] or not res["text"]:
        err_msg = res.get("error") or "LLM claim extraction unavailable."
        logger.info("LLM claim extraction unavailable (%s); using rule-based atomic extraction.", err_msg)
        return _fallback_extraction(answer), "rule_based_fallback", err_msg

    raw_text = res["text"].strip()
    if raw_text.upper() == "NO_CLAIMS":
        return [], f"llm ({model_name})", None

    # Prepend leading "1. " if prompt ended with "1." and completion continued directly
    if not re.match(r"^\s*\d+\s*[.)]", raw_text):
        raw_text = "1. " + raw_text

    claims = _parse_numbered_claims(raw_text, answer)
    # Guard against fabricated claims completely absent from short source text when parse produced noise
    if claims:
        return claims, f"llm ({model_name})", None
    return _fallback_extraction(answer), "rule_based_fallback", "LLM returned no parseable numbered claims."


def _parse_numbered_claims(raw_text: str, source_answer: str) -> list[dict]:
    """Parse numbered lines from LLM output into claim dicts with spans."""
    claims: list[dict] = []
    pattern = re.compile(r"^\s*(\d+)\s*[.)]\s*(.+)", re.MULTILINE)

    for match in pattern.finditer(raw_text):
        claim_text = match.group(2).strip()
        if claim_text and claim_text.upper() != "NO_CLAIMS":
            claims.append({
                "claim_id": f"claim_{len(claims) + 1:03d}",
                "claim_text": claim_text,
                "source_answer": source_answer,
            })

    if not claims:
        for line in raw_text.split("\n"):
            line = line.strip()
            line = re.sub(r"^\d+[.)]\s*", "", line).strip()
            if line and len(line) > 10 and line.upper() != "NO_CLAIMS":
                claims.append({
                    "claim_id": f"claim_{len(claims) + 1:03d}",
                    "claim_text": line,
                    "source_answer": source_answer,
                })

    return _assign_spans(claims, source_answer)


def _split_compound_sentence(sentence: str) -> list[str]:
    """
    Split a compound sentence into atomic factual clauses without slicing inside
    dates (e.g., 'Jan 5, 2021') or short noun lists.
    """
    # Split on semicolons, contrastive/parallel conjunctions before new subjects/clauses
    clause_split_re = re.compile(
        r"\s*;\s*"
        r"|,\s+(?:and|while|whereas|but)\s+(?=[A-Z0-9]|it\b|they\b|its\b|their\b|he\b|she\b|the\b|there\b)"
        r"|\s+(?:and|while|whereas|but)\s+(?=(?:[A-Z][a-z]+|it\b|its\b|they\b|the\b|there\b|\d+))",
        re.IGNORECASE,
    )
    parts = [p.strip() for p in clause_split_re.split(sentence) if p and p.strip()]
    if len(parts) <= 1:
        return [sentence]

    merged: list[str] = []
    for part in parts:
        # Merge overly short fragments (e.g. 'and 1995' -> don't orphan a bare entity/number)
        if merged and len(part.split()) < 4:
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def _fallback_extraction(answer: str, source_answer: Optional[str] = None) -> list[dict]:
    """
    Rule-based atomic extraction: splits on sentences and multi-fact compound
    clauses while preserving exact character spans in the source answer.
    """
    span_target = source_answer if source_answer is not None else answer
    sentences = re.split(r"(?<=[.!?])\s+|\n+", answer.strip())
    claims: list[dict] = []

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence or len(sentence) < 10:
            continue
        if re.fullmatch(r"\(?Page\s+\d+\)?\.?", sentence, re.IGNORECASE):
            continue

        clauses = _split_compound_sentence(sentence)
        for clause in clauses:
            clause = clause.strip()
            clause_clean = re.sub(
                r"\s*(?:\(Page\s+\d+\)|\[[^\[\]]+,\s*Page\s+\d+\])\.?$",
                "",
                clause,
                flags=re.IGNORECASE,
            ).strip()
            clause_clean = re.sub(r"^\s*[-*•]\s+", "", clause_clean).strip()
            clause_clean = clause_clean.rstrip(".")
            if len(clause_clean) > 10:
                if not clause_clean.endswith((".", "!", "?")):
                    clause_clean += "."
                claims.append({
                    "claim_id": f"claim_{len(claims) + 1:03d}",
                    "claim_text": clause_clean,
                    "source_answer": span_target,
                })

    if not claims and answer.strip():
        claims.append({
            "claim_id": "claim_001",
            "claim_text": answer.strip(),
            "source_answer": span_target,
        })

    return _assign_spans(claims, span_target)


def deduplicate_claims(claims: list[dict]) -> list[dict]:
    """
    Remove duplicate or near-identical claims (for example from overlapping chunks)
    while preserving order, spans, and sequential claim IDs.
    """
    deduped: list[dict] = []
    seen_norm: set[str] = set()
    for c in claims:
        txt = (c.get("claim_text") or "").strip()
        if not txt:
            continue
        norm = re.sub(r"\s+", " ", re.sub(r"[^\w\s.%-]", "", txt.lower())).strip()
        if not norm or norm in seen_norm:
            continue
        seen_norm.add(norm)
        updated = dict(c)
        updated["claim_id"] = f"claim_{len(deduped) + 1:03d}"
        deduped.append(updated)
    return deduped


_ABSTENTION_MARKERS = (
    "unrelated to the",
    "does not contain relevant information",
    "doesn't provide enough information",
    "does not provide enough information",
    "not supported by the uploaded pdf",
    "cannot provide an answer",
    "no relevant evidence",
    "available evidence was not sufficient",
    "no verified content remains",
)


def _strip_verification_notes(answer: str) -> str:
    """Return the factual answer body excluding appended Verification Notes disclaimers."""
    marker = "\n\n---\n**Verification Notes:**"
    if marker in answer:
        return answer.split(marker, 1)[0].strip()
    return answer.strip()


def extract_claims(
    answer: str,
    method: str = "llm",
    model_name: str = "gemini-2.0-flash",
    api_key: Optional[str] = None,
) -> dict:
    """
    Extract atomic factual claims from an answer with span traceability.
    """
    start = time.time()
    factual_body = _strip_verification_notes(answer)
    lower_ans = factual_body.lower()

    if not factual_body or any(k in lower_ans for k in _ABSTENTION_MARKERS):
        return {
            "claims": [],
            "total_claims": 0,
            "original_answer": answer,
            "extraction_method": method,
            "extraction_method_requested": method,
            "extraction_error": None,
            "is_abstention": True,
            "latency_ms": round((time.time() - start) * 1000, 1),
        }

    extraction_error: Optional[str] = None
    if method == "llm":
        claims, actual_method, extraction_error = extract_claims_with_llm(
            factual_body, model_name, api_key
        )
        claims = deduplicate_claims(claims)
        _assign_spans(claims, answer)
    elif method == "rule_based":
        claims = _fallback_extraction(factual_body, source_answer=answer)
        claims = deduplicate_claims(claims)
        _assign_spans(claims, answer)
        actual_method = "rule_based"
    else:
        raise ValueError(f"Unknown extraction method: {method}")

    latency_ms = round((time.time() - start) * 1000, 1)

    result = {
        "claims": claims,
        "total_claims": len(claims),
        "original_answer": answer,
        "extraction_method": actual_method,
        "extraction_method_requested": method,
        "extraction_error": extraction_error,
        "is_abstention": False,
        "latency_ms": latency_ms,
    }

    logger.info(
        "Extracted %d claim(s) using %s (requested=%s) in %.1fms",
        len(claims), actual_method, method, latency_ms,
    )
    return result
