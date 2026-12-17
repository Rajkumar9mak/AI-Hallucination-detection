"""
LLM answer generation module for the RAG system.

Generates evidence-grounded answers by constructing prompts that
include retrieved document chunks as context.
Uses Google Gemini (via ``generation.gemini_client``) when configured,
and provides a domain-independent extractive synthesis fallback when
the SDK is absent, unconfigured, or encounters an API/network error.
"""

import logging
import re
import time
from typing import Optional

from generation.gemini_client import (
    call_gemini_text,
    call_groq_text,
    has_gemini_sdk,
    is_groq_model,
    is_valid_api_key,
)

logger = logging.getLogger(__name__)


def _build_context(evidence_chunks: list[dict]) -> str:
    """Format retrieved evidence chunks into a context string with full traceability."""
    if not evidence_chunks:
        return "No evidence was retrieved."

    parts: list[str] = []
    for i, chunk in enumerate(evidence_chunks, 1):
        source = chunk.get("source_name", "Unknown")
        page = chunk.get("page_number", "?")
        section = chunk.get("section") or (chunk.get("metadata") or {}).get("section") or "General"
        chunk_id = chunk.get("chunk_id", "?")
        text = chunk.get("text", "")
        parts.append(
            f"[Evidence {i}] (Source: {source}, Page: {page}, Section: {section}, Chunk: {chunk_id})\n{text}"
        )
    return "\n\n".join(parts)


# Generic domain-neutral synonym/abbreviation expansions for extractive scoring
_SYNONYM_MAP: dict[str, set[str]] = {
    "number": {"no", "num", "numbers"},
    "no": {"number", "num"},
    "num": {"number", "no"},
    "id": {"identifier", "code"},
    "identifier": {"id", "code"},
    "cost": {"amount", "total", "price", "fee"},
    "price": {"cost", "amount", "fee"},
    "amount": {"total", "cost", "price"},
    "date": {"day", "year", "month", "time"},
    "time": {"date", "duration", "period", "schedule"},
    "doc": {"document", "file", "report"},
    "document": {"doc", "file", "report"},
    "info": {"information", "details"},
    "information": {"info", "details"},
    "min": {"minimum", "lowest"},
    "max": {"maximum", "highest"},
    "author": {"citation", "correspondence", "by", "university"},
    "authors": {"citation", "correspondence", "by", "university"},
    "phase": {"phases", "stage", "stages", "step", "steps"},
    "phases": {"phase", "stage", "stages", "step", "steps"},
    "stage": {"stages", "phase", "phases", "step", "steps"},
    "stages": {"stage", "phase", "phases", "step", "steps"},
}

_STOP_WORDS = {
    "what", "is", "the", "for", "are", "and", "or", "to", "in", "of", "a", "an",
    "how", "why", "when", "where", "my", "your", "this", "that", "these", "those",
    "can", "you", "tell", "me", "show", "give", "who", "which", "do", "does", "did",
    "please", "about", "with", "from", "by", "on", "at", "as", "it", "its", "was", "were",
}


def _unwrap_pdf_prose(text: str) -> str:
    """
    Rejoin soft line-wraps and hyphenations from PDF chunks into fluent prose
    while preserving paragraph breaks, table blocks, and bullet lines.
    """
    if not text:
        return ""
    cleaned = re.sub(r"-\s*\n\s*", "", text)
    paragraphs = re.split(r"\n\s*\n", cleaned)
    unwrapped_paras: list[str] = []
    for para in paragraphs:
        p = para.strip()
        if not p:
            continue
        lines = [ln.strip() for ln in p.splitlines() if ln.strip()]
        if not lines:
            continue
        # Keep tables and bulleted/numbered lists line-delimited
        if p.startswith("[Table") or any("|" in ln for ln in lines[:2]):
            unwrapped_paras.append("\n".join(lines))
            continue
        joined_lines: list[str] = []
        for ln in lines:
            if re.match(r"^(?:[-*•]|\d+[.)])\s+", ln):
                joined_lines.append(ln)
            elif joined_lines and not re.match(r"^(?:[-*•]|\d+[.)])\s+", joined_lines[-1]):
                joined_lines[-1] = f"{joined_lines[-1]} {ln}"
            else:
                joined_lines.append(ln)
        unwrapped_paras.append("\n".join(joined_lines))
    return "\n\n".join(unwrapped_paras)


def _extract_candidates(text: str, page_number: int = 1, source_name: str = "Document") -> list[tuple[str, int, str]]:
    """Extract clean, complete domain-independent factual sentences and structured lines."""
    candidates: list[tuple[str, int, str]] = []
    unwrapped = _unwrap_pdf_prose(text)
    lines = [line.strip() for line in unwrapped.splitlines() if line.strip()]

    for i, line in enumerate(lines):
        if len(line) < 4:
            continue
        # Pair short label-like header lines with an immediately following value line
        if ":" in line and line.endswith(":") and i + 1 < len(lines) and len(line) <= 60:
            next_line = lines[i + 1]
            if len(next_line) >= 2 and not next_line.endswith(":"):
                candidates.append((f"{line} {next_line}", page_number, source_name))
        if "|" in line and len(line) > 15:
            candidates.append((line, page_number, source_name))

    # Extract complete sentences from unwrapped paragraphs (filtering cut-off leading fragments)
    for para in lines:
        if "|" in para:
            continue
        sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"•-])", para)
        for s in sents:
            s_clean = re.sub(r"\s+", " ", s).strip()
            if len(s_clean) < 22:
                continue
            # Discard obvious mid-sentence cutoffs that start lowercase unless numeric/parenthetical
            if s_clean[0].islower():
                continue
            if not any(s_clean == c[0] for c in candidates):
                candidates.append((s_clean, page_number, source_name))

    return candidates


def _extractive_answer_fallback(query: str, evidence_chunks: list[dict]) -> str:
    """
    Synthesize a domain-independent extractive grounded answer directly from
    retrieved evidence chunks using lexical/bigram overlap.
    """
    if not evidence_chunks:
        return "The retrieved evidence does not contain enough information to answer this question."

    if not query or not query.strip():
        return "Please provide a non-empty question."

    query_tokens = [w.lower() for w in re.findall(r"\w+", query)]
    query_words = [w for w in query_tokens if w not in _STOP_WORDS and len(w) > 1]
    if not query_words:
        query_words = [w for w in query_tokens if len(w) > 0]

    expanded_terms = set(query_words)
    for qw in query_words:
        expanded_terms.update(_SYNONYM_MAP.get(qw, set()))

    query_bigrams = {
        (query_words[i], query_words[i + 1])
        for i in range(len(query_words) - 1)
    }

    all_evidence_text = " ".join(c.get("text", "") for c in evidence_chunks).lower()
    doc_words = set(re.findall(r"\w+", all_evidence_text))

    matched_words = [
        w for w in query_words
        if w in doc_words or any(syn in doc_words for syn in _SYNONYM_MAP.get(w, set()))
    ]
    if not matched_words:
        return "The retrieved evidence does not contain relevant information to answer this question."

    scored_candidates: list[tuple[float, str, int, str]] = []

    for chunk_idx, chunk in enumerate(evidence_chunks):
        text = chunk.get("text", "")
        page = chunk.get("page_number", 1)
        source = chunk.get("source_name", "Document")
        # Slight prior preference for higher-ranked retrieved chunks
        rank_bonus = max(0.0, 1.5 - chunk_idx * 0.25)

        for cand, p_num, src_name in _extract_candidates(text, page_number=page, source_name=source):
            cand_lower = cand.lower()
            cand_tokens = re.findall(r"\w+", cand_lower)
            cand_word_set = set(cand_tokens)
            cand_bigrams = {
                (cand_tokens[i], cand_tokens[i + 1])
                for i in range(len(cand_tokens) - 1)
            }

            exact_matches = sum(1 for qw in query_words if qw in cand_word_set)
            synonym_matches = sum(
                1 for et in expanded_terms if et in cand_word_set and et not in query_words
            )
            bigram_matches = len(query_bigrams & cand_bigrams)

            if exact_matches == 0 and synonym_matches == 0:
                continue

            coverage = exact_matches / max(len(query_words), 1)
            score = (
                (exact_matches ** 1.5) * 5.0
                + coverage * 6.0
                + bigram_matches * 4.0
                + synonym_matches * 2.0
                + rank_bonus
            )

            # Bonus for structured key: value lines or numeric statements when query implies factual lookup
            if ":" in cand and re.search(r"\d+", cand):
                score += 1.5
            if any(term in query_words for term in ("when", "year", "date", "how", "many", "much", "number", "count", "rate", "percent")):
                if re.search(r"\d+", cand):
                    score += 2.0

            scored_candidates.append((score, cand, p_num, src_name))

    scored_candidates.sort(key=lambda x: x[0], reverse=True)

    if not scored_candidates or scored_candidates[0][0] < 4.0:
        return "The retrieved evidence does not contain enough information to answer this question."

    max_sentences = 4 if len(evidence_chunks) >= 8 else 2
    top_score = scored_candidates[0][0]
    chosen: list[tuple[str, int, str]] = []
    seen_norm: set[str] = set()
    seen_token_sets: list[set[str]] = []

    for score, cand, p_num, src_name in scored_candidates:
        if len(chosen) >= max_sentences:
            break
        if chosen and score < top_score * (0.45 if max_sentences > 2 else 0.7):
            break
        norm = cand.lower().strip(" .")
        tok_set = set(re.findall(r"\w+", norm))
        if norm in seen_norm or any(norm in prev or prev in norm for prev in seen_norm):
            continue
        if any(
            (len(tok_set & prev_t) / max(1, len(tok_set | prev_t))) >= 0.85
            for prev_t in seen_token_sets
        ):
            continue
        seen_norm.add(norm)
        seen_token_sets.append(tok_set)
        chosen.append((cand.strip(), p_num, src_name))

    parts: list[str] = []
    for text_part, p_num, src_name in chosen:
        clean_part = text_part.strip()
        if clean_part.endswith((".", "!", "?")):
            stem = clean_part[:-1].rstrip()
            punct = clean_part[-1]
            parts.append(f"{stem} [{src_name}, Page {p_num}]{punct}")
        else:
            parts.append(f"{clean_part} [{src_name}, Page {p_num}].")

    return " ".join(parts)


_GENERATION_PROMPT = """You are a clear, helpful ChatGPT-style assistant that answers questions strictly and exclusively from the provided PDF evidence excerpts. Follow ALL rules below:

1. Write a natural, well-structured, direct answer (using clear prose or bullet points when listing phases, steps, or items) grounded ONLY in facts explicitly present in EVIDENCE. Do NOT use prior training memory or external knowledge.
2. Never output broken sentence fragments. Synthesize full, readable sentences cleanly.
3. Distinguish between separate Source documents: never blend facts from two different PDFs into one claim without identifying each source.
4. If the user asks specifically about one PDF, prioritize and answer strictly from that document's excerpts.
5. If the evidence is partial, ambiguous, or missing required details, explicitly state what is missing instead of guessing or fabricating numbers, dates, names, or citations.
6. If the question is outside the uploaded PDFs, reply: "This question is not supported by the uploaded PDF documents."
7. Cite exact source and page references (e.g., [filename, Page X]) for factual claims. Never invent page numbers, section titles, chunk IDs, or URLs.

EVIDENCE:
{context}

QUESTION:
{query}

ANSWER (clear, fluent, and based strictly on the evidence above):"""


def format_grounded_response(
    answer: str,
    evidence_chunks: list[dict],
    evidence_status: str = "UNSUPPORTED",
    is_unrelated: bool = False,
) -> dict:
    """
    Build structured presentation fields (Answer, Evidence, Sources, Evidence Status)
    for display and audit without polluting raw claim-extraction prose.
    """
    sources: list[dict] = []
    seen_keys: set[tuple] = set()
    ev_snippets: list[dict] = []
    for ch in evidence_chunks or []:
        src = ch.get("source_name", "Unknown")
        pg = ch.get("page_number")
        sec = ch.get("section") or (ch.get("metadata") or {}).get("section")
        cid = ch.get("chunk_id")
        txt = (ch.get("text") or "").strip()
        key = (src, pg, cid)
        if key not in seen_keys:
            seen_keys.add(key)
            sources.append({
                "source_name": src,
                "page_number": pg,
                "section": sec,
                "chunk_id": cid,
            })
            ev_snippets.append({
                "source_name": src,
                "page_number": pg,
                "section": sec,
                "chunk_id": cid,
                "excerpt": txt[:320] + ("..." if len(txt) > 320 else ""),
            })

    status_label = "NOT FOUND IN UPLOADED PDFS" if is_unrelated else evidence_status
    md_lines = [f"### Answer\n{answer.strip()}"]
    if ev_snippets:
        md_lines.append("### Evidence")
        for s in ev_snippets[:5]:
            sec_part = f", Section `{s['section']}`" if s.get("section") else ""
            md_lines.append(
                f"- **{s['source_name']}** (Page {s['page_number']}{sec_part}, Chunk `{s['chunk_id']}`): \"{s['excerpt']}\""
            )
    if sources:
        md_lines.append("### Sources")
        for s in sources:
            sec_part = f" | Section: {s['section']}" if s.get("section") else ""
            md_lines.append(f"- `{s['source_name']}` — Page {s['page_number']}{sec_part} (`{s['chunk_id']}`)")
    md_lines.append(f"### Evidence Status\n**{status_label}**")

    return {
        "answer": answer.strip(),
        "evidence": ev_snippets,
        "sources": sources,
        "evidence_status": status_label,
        "formatted_markdown": "\n\n".join(md_lines),
    }


def generate_answer(
    query: str,
    evidence_chunks: list[dict],
    model_name: str = "gemini-3.8-flash",
    api_key: Optional[str] = None,
    temperature: float = 0.1,
    max_tokens: int = 1024,
) -> dict:
    """
    Generate an evidence-grounded answer using a configured LLM (or explicit extractive synthesizer).

    Never fabricates Gemini responses when the SDK is missing, the key is invalid,
    or the API call fails; cleanly records the error and uses extractive synthesis fallback.
    """
    start = time.time()
    model_requested = model_name
    model_used = model_name
    is_fallback = False
    generation_error: Optional[str] = None
    error_type: Optional[str] = None
    token_count = None

    if not query or not query.strip():
        return {
            "answer": "Cannot generate an answer for an empty query.",
            "query": query,
            "evidence_chunks": evidence_chunks,
            "model": model_used,
            "model_requested": model_requested,
            "model_used": model_used,
            "is_fallback": False,
            "generation_error": "Empty query provided.",
            "error_type": "invalid_input",
            "latency_ms": round((time.time() - start) * 1000, 1),
            "token_count": None,
            "prompt": "",
        }

    context = _build_context(evidence_chunks)
    prompt = _GENERATION_PROMPT.format(context=context, query=query)

    if not evidence_chunks:
        answer = (
            "I cannot provide an answer because no relevant evidence "
            "was retrieved from the document collection for this query."
        )
        return {
            "answer": answer,
            "query": query,
            "evidence_chunks": evidence_chunks,
            "model": model_used,
            "model_requested": model_requested,
            "model_used": model_used,
            "is_fallback": False,
            "generation_error": None,
            "error_type": None,
            "latency_ms": round((time.time() - start) * 1000, 1),
            "token_count": None,
            "prompt": prompt,
        }

    if model_name in ("extractive-evidence-synthesizer", "Extractive Synthesizer"):
        model_used = "extractive-evidence-synthesizer"
        answer = _extractive_answer_fallback(query, evidence_chunks)
    else:
        if is_groq_model(model_name):
            gemini_res = call_groq_text(
                prompt=prompt,
                model_name=model_name,
                api_key=api_key,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        else:
            gemini_res = call_gemini_text(
                prompt=prompt,
                model_name=model_name,
                api_key=api_key,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        if gemini_res["ok"] and gemini_res["text"]:
            answer = gemini_res["text"]
            model_used = model_name
            token_count = gemini_res.get("token_count")
        else:
            error_type = gemini_res.get("error_type")
            generation_error = gemini_res.get("error")
            logger.info(
                "Gemini unavailable [%s: %s]; using domain-independent extractive synthesizer fallback.",
                error_type, generation_error,
            )
            answer = _extractive_answer_fallback(query, evidence_chunks)
            model_used = "extractive-evidence-synthesizer"
            is_fallback = True

    latency_ms = round((time.time() - start) * 1000, 1)

    result = {
        "answer": answer,
        "query": query,
        "evidence_chunks": evidence_chunks,
        "model": model_used,
        "model_requested": model_requested,
        "model_used": model_used,
        "is_fallback": is_fallback,
        "generation_error": generation_error,
        "error_type": error_type,
        "latency_ms": latency_ms,
        "token_count": token_count,
        "prompt": prompt,
        "structured_response": format_grounded_response(
            answer=answer,
            evidence_chunks=evidence_chunks,
            evidence_status="PENDING_VERIFICATION",
        ),
    }

    logger.info(
        "Answer generated in %.1fms (requested=%s, used=%s, fallback=%s, evidence=%d chunks)",
        latency_ms, model_requested, model_used, is_fallback, len(evidence_chunks),
    )
    return result
