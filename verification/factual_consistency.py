"""
Numerical, unit, date/year, and entity factual consistency analyzer for Phase 4.

Normalizes numeric scales, percentages, physical units, and date formats before
comparing claim values against topic-aligned evidence passages so harmless
formatting variations never trigger false contradictions.
"""

import re
from datetime import datetime
from typing import Optional

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "he", "her",
    "his", "how", "i", "in", "is", "it", "its", "may", "might", "of", "on",
    "or", "our", "she", "that", "the", "their", "them", "there", "these",
    "they", "this", "to", "was", "we", "were", "what", "when", "where",
    "which", "who", "will", "with", "would",
}

_SCALE_MULTIPLIERS = {
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "million": 1e6,
    "b": 1e9,
    "bn": 1e9,
    "billion": 1e9,
    "t": 1e12,
    "trillion": 1e12,
}

# Unit canonicalization: unit_token -> (dimension, multiplier_to_base)
_UNIT_MAP: dict[str, tuple[str, float]] = {
    "%": ("percent", 1.0),
    "percent": ("percent", 1.0),
    "percentage": ("percent", 1.0),
    "mm": ("length_m", 0.001),
    "millimeter": ("length_m", 0.001),
    "millimeters": ("length_m", 0.001),
    "cm": ("length_m", 0.01),
    "centimeter": ("length_m", 0.01),
    "centimeters": ("length_m", 0.01),
    "m": ("length_m", 1.0),
    "meter": ("length_m", 1.0),
    "meters": ("length_m", 1.0),
    "metre": ("length_m", 1.0),
    "metres": ("length_m", 1.0),
    "km": ("length_m", 1000.0),
    "kilometer": ("length_m", 1000.0),
    "kilometers": ("length_m", 1000.0),
    "kilometre": ("length_m", 1000.0),
    "kilometres": ("length_m", 1000.0),
    "mg": ("mass_g", 0.001),
    "g": ("mass_g", 1.0),
    "gram": ("mass_g", 1.0),
    "grams": ("mass_g", 1.0),
    "kg": ("mass_g", 1000.0),
    "kilogram": ("mass_g", 1000.0),
    "kilograms": ("mass_g", 1000.0),
    "ms": ("time_s", 0.001),
    "millisecond": ("time_s", 0.001),
    "milliseconds": ("time_s", 0.001),
    "s": ("time_s", 1.0),
    "sec": ("time_s", 1.0),
    "second": ("time_s", 1.0),
    "seconds": ("time_s", 1.0),
    "min": ("time_s", 60.0),
    "minute": ("time_s", 60.0),
    "minutes": ("time_s", 60.0),
    "hr": ("time_s", 3600.0),
    "hrs": ("time_s", 3600.0),
    "hour": ("time_s", 3600.0),
    "hours": ("time_s", 3600.0),
    "day": ("time_s", 86400.0),
    "days": ("time_s", 86400.0),
    "kb": ("bytes", 1024.0),
    "mb": ("bytes", 1024.0 ** 2),
    "gb": ("bytes", 1024.0 ** 3),
    "tb": ("bytes", 1024.0 ** 4),
    "usd": ("currency_usd", 1.0),
    "dollar": ("currency_usd", 1.0),
    "dollars": ("currency_usd", 1.0),
    "$": ("currency_usd", 1.0),
}

_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

_DATE_PATTERNS = (
    # YYYY-MM-DD
    re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"),
    # Month DD, YYYY
    re.compile(
        r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
        r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(\d{1,2})(?:st|nd|rd|th)?(?:,\s*|\s+)(\d{4})\b",
        re.IGNORECASE,
    ),
    # DD Month YYYY
    re.compile(
        r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
        r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)(?:,\s*|\s+)(\d{4})\b",
        re.IGNORECASE,
    ),
)

_NUM_UNIT_RE = re.compile(
    r"(?P<prefix>\$)?(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)"
    r"(?:"
    r"\s*(?P<unit_direct>%|percent|percentage|millimeters?|centimeters?|meters?|metres?|kilometers?|kilometres?|"
    r"mm|cm|km|mg|kg|grams?|kilograms?|milliseconds?|seconds?|minutes?|hours?|days?|ms|sec|min|hrs?|"
    r"kb|mb|gb|tb|usd|dollars?)"
    r"|\s*(?P<scale>thousand|million|billion|trillion|bn|(?<![a-z])[kmb](?![a-z]))(?:\s*(?P<unit_after>usd|dollars?|meters?|metres?|grams?|seconds?|%))?"
    r")?",
    re.IGNORECASE,
)


def _content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {w for w in words if w not in _STOPWORDS and not w.isdigit() and len(w) >= 2}


def extract_normalized_dates(text: str) -> list[dict]:
    """Extract normalized full dates (YYYY-MM-DD) and standalone 4-digit years."""
    found: list[dict] = []
    seen_spans: list[tuple[int, int]] = []

    # 1. YYYY-MM-DD
    for m in _DATE_PATTERNS[0].finditer(text or ""):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            iso = datetime(y, mo, d).strftime("%Y-%m-%d")
            found.append({"raw": m.group(0), "normalized": iso, "kind": "full_date", "year": y, "span": m.span()})
            seen_spans.append(m.span())
        except ValueError:
            continue

    # 2. Month DD, YYYY
    for m in _DATE_PATTERNS[1].finditer(text or ""):
        mo = _MONTH_MAP.get(m.group(1).lower()[:3] if len(m.group(1)) > 3 else m.group(1).lower(), 0)
        if not mo:
            mo = _MONTH_MAP.get(m.group(1).lower(), 0)
        d, y = int(m.group(2)), int(m.group(3))
        try:
            iso = datetime(y, mo, d).strftime("%Y-%m-%d")
            found.append({"raw": m.group(0), "normalized": iso, "kind": "full_date", "year": y, "span": m.span()})
            seen_spans.append(m.span())
        except ValueError:
            continue

    # 3. DD Month YYYY
    for m in _DATE_PATTERNS[2].finditer(text or ""):
        d = int(m.group(1))
        mo = _MONTH_MAP.get(m.group(2).lower(), 0)
        y = int(m.group(3))
        try:
            iso = datetime(y, mo, d).strftime("%Y-%m-%d")
            found.append({"raw": m.group(0), "normalized": iso, "kind": "full_date", "year": y, "span": m.span()})
            seen_spans.append(m.span())
        except ValueError:
            continue

    # 4. Standalone realistic years (1800-2099) not inside full dates and not followed by physical/count units
    trailing_unit_re = re.compile(
        r"^\s*(?:characters?|chars?|tokens?|bytes?|kb|mb|gb|tb|meters?|metres?|m\b|km|"
        r"kilometers?|grams?|kg|ms|sec|seconds?|min|minutes?|hours?|hrs?|days?|"
        r"dollars?|usd|%|percent|million|billion|thousand|residents?|people|ops)",
        re.IGNORECASE,
    )
    for m in re.finditer(r"\b(1[89][0-9]{2}|20[0-9]{2})\b", text or ""):
        s, e = m.span()
        if any(ss <= s and e <= se for ss, se in seen_spans):
            continue
        if trailing_unit_re.match((text or "")[e:]):
            continue
        found.append({"raw": m.group(0), "normalized": m.group(1), "kind": "year", "year": int(m.group(1)), "span": m.span()})

    return found


def extract_normalized_numbers(text: str) -> list[dict]:
    """Extract numbers with normalized scale and canonical physical unit dimensions."""
    results: list[dict] = []
    # Exclude date and year spans so date components (day/month/year) aren't parsed as counts
    date_spans = [d["span"] for d in extract_normalized_dates(text) if "span" in d]

    for m in _NUM_UNIT_RE.finditer(text or ""):
        num_str = m.group("num")
        if not num_str:
            continue
        s, e = m.span("num")
        if any(ds <= s and e <= de for ds, de in date_spans):
            continue

        # Skip alphanumeric/hyphenated identifiers (e.g. RAGHalu-1, GPT-3.5, v3) and structural refs (Page 3, Table 3)
        full_text = text or ""
        if s > 0 and (full_text[s - 1].isalpha() or full_text[s - 1] == "-"):
            continue
        if e < len(full_text) and full_text[e] == "-" and e + 1 < len(full_text) and full_text[e + 1].isalpha():
            continue
        ctx_before = full_text[max(0, s - 16):s].lower()
        if re.search(r"\b(?:page|table|figure|section|chapter|part|tier|step|p\.?)\s*$", ctx_before):
            continue

        # Skip section numbering like "1." at start of line unless unit/scale present
        scale_raw = (m.group("scale") or "").lower().strip()
        unit_raw = (m.group("unit_direct") or m.group("unit_after") or "").lower().strip()
        prefix = (m.group("prefix") or "").strip()

        # Check standalone single-letter unit immediately following number if missed above (e.g. '10 m')
        if not scale_raw and not unit_raw:
            after_m = re.match(r"^\s*([mgs])\b", (text or "")[e:], re.IGNORECASE)
            if after_m:
                unit_raw = after_m.group(1).lower()

        try:
            val = float(num_str.replace(",", ""))
        except ValueError:
            continue

        if scale_raw in _SCALE_MULTIPLIERS:
            val *= _SCALE_MULTIPLIERS[scale_raw]

        dimension = "scalar"
        if prefix == "$":
            dimension = "currency_usd"
        if unit_raw and unit_raw in _UNIT_MAP:
            dimension, u_mult = _UNIT_MAP[unit_raw]
            val *= u_mult

        results.append({
            "raw": m.group(0).strip(),
            "value": val,
            "dimension": dimension,
        })

    return results


def _values_match(v1: float, v2: float, rel_tol: float = 0.02) -> bool:
    denom = max(abs(v1), abs(v2), 1e-9)
    return abs(v1 - v2) / denom <= rel_tol


def verify_numerical_and_dates(claim_text: str, evidence_chunks: list[dict]) -> list[dict]:
    """
    Verify numerical quantities, units, percentages, full dates, and years
    against topic-aligned sentences in retrieved evidence chunks.
    """
    checks: list[dict] = []
    if not claim_text or not evidence_chunks:
        return checks

    claim_dates = extract_normalized_dates(claim_text)
    claim_nums = extract_normalized_numbers(claim_text)
    claim_words = _content_words(claim_text)

    if not claim_dates and not claim_nums:
        return checks

    # Collect aligned evidence sentences
    aligned_sentences: list[tuple[str, dict]] = []
    for chunk in evidence_chunks:
        for sent in re.split(r"[.!?\n]+", chunk.get("text", "")):
            sent = sent.strip()
            if not sent:
                continue
            shared = claim_words & _content_words(sent)
            if len(shared) >= 2 or len(claim_words) <= 2 and len(shared) >= 1:
                aligned_sentences.append((sent, chunk))

    # 1. Check dates & years
    for cd in claim_dates:
        matched_chunk = None
        conflict_hit = None
        for sent, chunk in aligned_sentences:
            ev_dates = extract_normalized_dates(sent)
            if not ev_dates:
                continue
            for ed in ev_dates:
                if cd["normalized"] == ed["normalized"] or (
                    cd["kind"] == "full_date" and ed["kind"] == "year" and str(cd["year"]) == ed["normalized"]
                ):
                    matched_chunk = chunk
                    break
                # Same kind conflict (year vs year, or full_date vs full_date on same topic sentence)
                if cd["kind"] == ed["kind"]:
                    conflict_hit = (ed["raw"], chunk)
                elif cd["kind"] == "full_date" and ed["kind"] == "year" and str(cd["year"]) != ed["normalized"]:
                    conflict_hit = (ed["raw"], chunk)
            if matched_chunk:
                break

        if matched_chunk:
            checks.append({
                "type": cd["kind"],
                "claim_value": cd["raw"],
                "normalized_claim_value": cd["normalized"],
                "evidence_value": cd["normalized"],
                "status": "consistent",
                "source_name": matched_chunk.get("source_name"),
                "page_number": matched_chunk.get("page_number"),
                "chunk_id": matched_chunk.get("chunk_id"),
            })
        elif conflict_hit:
            ev_val, ch = conflict_hit
            checks.append({
                "type": cd["kind"],
                "claim_value": cd["raw"],
                "normalized_claim_value": cd["normalized"],
                "evidence_value": ev_val,
                "status": "contradicted",
                "source_name": ch.get("source_name"),
                "page_number": ch.get("page_number"),
                "chunk_id": ch.get("chunk_id"),
            })
        else:
            checks.append({
                "type": cd["kind"],
                "claim_value": cd["raw"],
                "normalized_claim_value": cd["normalized"],
                "evidence_value": None,
                "status": "unverified",
                "source_name": None,
                "page_number": None,
                "chunk_id": None,
            })

    # 2. Check numbers / percentages / units
    for cn in claim_nums:
        matched_chunk = None
        conflict_hit = None
        for sent, chunk in aligned_sentences:
            ev_nums = extract_normalized_numbers(sent)
            if not ev_nums:
                continue
            for en in ev_nums:
                same_dim = (
                    cn["dimension"] == en["dimension"]
                    or cn["dimension"] == "scalar"
                    or en["dimension"] == "scalar"
                )
                if not same_dim:
                    continue
                if _values_match(cn["value"], en["value"]):
                    matched_chunk = chunk
                    break
                # Only report contradiction when both share explicit matching dimension or high sentence overlap
                if cn["dimension"] == en["dimension"]:
                    shared = claim_words & _content_words(sent)
                    if len(shared) >= 2:
                        conflict_hit = (en["raw"], chunk)
            if matched_chunk:
                break

        if matched_chunk:
            checks.append({
                "type": "numerical" if cn["dimension"] == "scalar" else cn["dimension"],
                "claim_value": cn["raw"],
                "normalized_claim_value": cn["value"],
                "evidence_value": cn["value"],
                "status": "consistent",
                "source_name": matched_chunk.get("source_name"),
                "page_number": matched_chunk.get("page_number"),
                "chunk_id": matched_chunk.get("chunk_id"),
            })
        elif conflict_hit:
            ev_raw, ch = conflict_hit
            checks.append({
                "type": "numerical" if cn["dimension"] == "scalar" else cn["dimension"],
                "claim_value": cn["raw"],
                "normalized_claim_value": cn["value"],
                "evidence_value": ev_raw,
                "status": "contradicted",
                "source_name": ch.get("source_name"),
                "page_number": ch.get("page_number"),
                "chunk_id": ch.get("chunk_id"),
            })
        else:
            checks.append({
                "type": "numerical" if cn["dimension"] == "scalar" else cn["dimension"],
                "claim_value": cn["raw"],
                "normalized_claim_value": cn["value"],
                "evidence_value": None,
                "status": "unverified",
                "source_name": None,
                "page_number": None,
                "chunk_id": None,
            })

    return checks


_NON_ENTITY_STARTERS = {
    "The", "This", "That", "These", "Those", "It", "Its", "They", "Their",
    "However", "Although", "Because", "Since", "While", "When", "Where",
    "Therefore", "Moreover", "Additionally", "Furthermore", "According",
    "Based", "In", "On", "At", "For", "By", "From", "With", "No", "Yes",
    "True", "False", "Page", "Table", "Section", "Chapter", "Method",
    "Keywords", "Abstract", "Introduction", "Conclusion", "References",
    "Acknowledgements", "Appendix", "Review", "Mathematics", "Figure",
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
    "Jan", "Feb", "Mar", "Apr", "Jun", "Jul", "Aug", "Sep", "Sept", "Oct", "Nov", "Dec",
}


def extract_entities(text: str, include_sentence_start: bool = False) -> list[str]:
    """Extract normalized multi-word proper nouns and acronyms cleanly."""
    if not text:
        return []
    entities: list[str] = []
    seen: set[str] = set()
    # Acronyms (e.g. FAISS, BM25, NASA, US) and Title-Case entities
    pattern = re.compile(r"\b(?:[A-Z]{2,}[0-9]*|[A-Z][a-z]+(?:\s+(?:of|the|and|&)?\s*[A-Z][a-z]+)*)\b")
    for m in pattern.finditer(text):
        ent = m.group(0).strip()
        if not include_sentence_start and m.start() == 0 and " " not in ent and not ent.isupper():
            if ent in _NON_ENTITY_STARTERS:
                continue
        if ent in _NON_ENTITY_STARTERS:
            continue
        norm = re.sub(r"\.", "", ent).lower()
        if len(norm) >= 2 and norm not in seen:
            seen.add(norm)
            entities.append(ent)
    return entities


def verify_entities(claim_text: str, evidence_chunks: list[dict]) -> list[dict]:
    """
    Verify named entities and acronyms mentioned in a claim against evidence.

    Normalizes minor punctuation (e.g. 'U.S.' vs 'US') and checks topic-aligned
    evidence sentences for conflicting substitute entities.
    """
    checks: list[dict] = []
    if not claim_text or not evidence_chunks:
        return checks

    claim_entities = extract_entities(claim_text)
    if not claim_entities:
        return checks

    claim_entity_norms = {re.sub(r"\.", "", e).lower() for e in claim_entities}
    claim_topic = _content_words(claim_text) - claim_entity_norms

    for ent in claim_entities:
        ent_norm = re.sub(r"\.", "", ent).lower()
        found_chunk = None
        conflict_hit = None

        for chunk in evidence_chunks:
            chunk_text = chunk.get("text", "")
            chunk_norm = re.sub(r"\s+", " ", re.sub(r"\.", "", chunk_text)).lower()
            parts = [p.strip() for p in re.split(r"\s+and\s+", ent_norm) if len(p.strip()) >= 2]
            if re.search(rf"\b{re.escape(ent_norm)}\b", chunk_norm) or (
                len(parts) > 1 and all(re.search(rf"\b{re.escape(pt)}\b", chunk_norm) for pt in parts)
            ):
                found_chunk = chunk
                break

            # Look for competing entity in a sentence with matching topic predicate (>=2 non-entity words)
            for sent in re.split(r"[.!?\n]+", chunk_text):
                sent_entities = extract_entities(sent, include_sentence_start=True)
                sent_ent_norms = {re.sub(r"\.", "", se).lower() for se in sent_entities}
                sent_topic = _content_words(sent) - sent_ent_norms
                shared_topic = claim_topic & sent_topic
                if len(shared_topic) >= 2 and sent_entities:
                    foreign_entities = [se for se in sent_entities if re.sub(r"\.", "", se).lower() not in claim_entity_norms]
                    if foreign_entities:
                        conflict_hit = (foreign_entities[0], chunk)

        if found_chunk:
            checks.append({
                "type": "entity",
                "claim_entity": ent,
                "evidence_entity": ent,
                "status": "consistent",
                "source_name": found_chunk.get("source_name"),
                "page_number": found_chunk.get("page_number"),
                "chunk_id": found_chunk.get("chunk_id"),
            })
        elif conflict_hit:
            ev_ent, ch = conflict_hit
            checks.append({
                "type": "entity",
                "claim_entity": ent,
                "evidence_entity": ev_ent,
                "status": "contradicted",
                "source_name": ch.get("source_name"),
                "page_number": ch.get("page_number"),
                "chunk_id": ch.get("chunk_id"),
            })
        else:
            checks.append({
                "type": "entity",
                "claim_entity": ent,
                "evidence_entity": None,
                "status": "unverified",
                "source_name": None,
                "page_number": None,
                "chunk_id": None,
            })

    return checks


def analyze_factual_consistency(claim_text: str, evidence_chunks: list[dict]) -> dict:
    """
    Run both numerical/date verification and entity consistency checks cleanly.
    """
    numerical_checks = verify_numerical_and_dates(claim_text, evidence_chunks)
    entity_checks = verify_entities(claim_text, evidence_chunks)
    all_checks = numerical_checks + entity_checks

    if not all_checks:
        status = "not_applicable"
    elif any(c["status"] == "contradicted" for c in all_checks):
        status = "contradicted"
    elif all(c["status"] == "consistent" for c in all_checks):
        status = "consistent"
    elif any(c["status"] == "consistent" for c in all_checks):
        status = "partial"
    else:
        status = "unverified"

    return {
        "numerical_checks": numerical_checks,
        "entity_checks": entity_checks,
        "status": status,
    }
