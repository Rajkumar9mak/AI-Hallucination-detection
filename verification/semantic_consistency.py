"""
Semantic consistency analyzer for claims within the same generated response.

Detects intra-response factual contradictions (conflicting numbers, dates,
entities, or polarities for the same subject) while distinguishing statements
that explicitly refer to different time periods or qualifying contexts.
"""

import re
from verification.factual_consistency import (
    _content_words,
    _values_match,
    extract_entities,
    extract_normalized_dates,
    extract_normalized_numbers,
)

_NEGATION_TOKENS = {
    "not", "no", "never", "neither", "nor", "cannot", "cant", "dont",
    "doesnt", "didnt", "isnt", "arent", "wasnt", "werent", "without", "false",
}

_TIME_SCOPE_PREPS = re.compile(
    r"\b(?:in|during|for|as\s+of|by|before|after)\s+(?:1[0-9]{3}|20[0-9]{2}|q[1-4]\s*\d{4})\b",
    re.IGNORECASE,
)

_EVENT_DATE_VERBS = {
    "created", "founded", "released", "launched", "established", "born",
    "died", "started", "ended", "occurred", "happened", "published", "built",
}


def _extract_time_scopes(text: str) -> set[str]:
    """Extract explicit temporal scope qualifiers (e.g. 'in 2010', 'during 2020')."""
    years: set[str] = set()
    for m in _TIME_SCOPE_PREPS.finditer(text or ""):
        found_y = re.findall(r"(?:1[0-9]{3}|20[0-9]{2})", m.group(0))
        years.update(found_y)
    return years


def analyze_semantic_consistency(claims: list[dict]) -> dict:
    """
    Analyze extracted claims pairwise to detect internal self-contradictions.

    Returns:
        Dict with ``is_consistent`` (bool), ``conflicts`` (list[dict]),
        and ``per_claim_flags`` (dict[claim_id, list[dict]]).
    """
    conflicts: list[dict] = []
    per_claim_flags: dict[str, list[dict]] = {}

    if len(claims) < 2:
        return {
            "is_consistent": True,
            "conflicts": [],
            "per_claim_flags": {},
        }

    for i in range(len(claims)):
        c1 = claims[i]
        t1 = c1.get("claim_text", "")
        id1 = c1.get("claim_id", f"claim_{i+1:03d}")
        w1 = _content_words(t1)
        all_w1 = set(re.findall(r"[a-z0-9]+", t1.lower()))
        ents1 = {re.sub(r"\.", "", e).lower() for e in extract_entities(t1, include_sentence_start=True)}
        nums1 = extract_normalized_numbers(t1)
        dates1 = extract_normalized_dates(t1)
        scopes1 = _extract_time_scopes(t1)

        for j in range(i + 1, len(claims)):
            c2 = claims[j]
            t2 = c2.get("claim_text", "")
            id2 = c2.get("claim_id", f"claim_{j+1:03d}")
            w2 = _content_words(t2)
            all_w2 = set(re.findall(r"[a-z0-9]+", t2.lower()))
            ents2 = {re.sub(r"\.", "", e).lower() for e in extract_entities(t2, include_sentence_start=True)}
            nums2 = extract_normalized_numbers(t2)
            dates2 = extract_normalized_dates(t2)
            scopes2 = _extract_time_scopes(t2)

            shared_topic = (w1 & w2) - _NEGATION_TOKENS
            if len(shared_topic) < 2:
                continue

            # Distinguish statements referring explicitly to DIFFERENT time periods
            # (e.g., 'Population in 2010 was 1.2B' vs 'Population in 2020 was 1.4B')
            # unless the shared predicate itself is an origin/event-date verb.
            is_event_date_claim = bool(shared_topic & _EVENT_DATE_VERBS)
            distinct_time_periods = bool(scopes1 and scopes2 and scopes1 != scopes2 and not is_event_date_claim)
            if distinct_time_periods:
                continue

            conflict_entry = None

            # 1. Conflicting event dates/years on the same subject & event
            if is_event_date_claim and dates1 and dates2 and (ents1 & ents2 or len(shared_topic) >= 2):
                dnorm1 = {d["normalized"] for d in dates1}
                dnorm2 = {d["normalized"] for d in dates2}
                if dnorm1 != dnorm2 and not dnorm1.issubset(dnorm2) and not dnorm2.issubset(dnorm1):
                    conflict_entry = {
                        "claim_ids": [id1, id2],
                        "claim_texts": [t1, t2],
                        "conflict_type": "conflicting_dates",
                        "explanation": (
                            f"Claims assign conflicting dates/years ({sorted(dnorm1)} vs {sorted(dnorm2)}) "
                            f"to the same topic ({', '.join(sorted(shared_topic)[:4])})."
                        ),
                    }

            # 2. Inconsistent numerical/unit values for matching topic/entity & period
            if conflict_entry is None and nums1 and nums2 and len(shared_topic) >= 2:
                for n1 in nums1:
                    for n2 in nums2:
                        same_dim = (
                            n1["dimension"] == n2["dimension"]
                            or n1["dimension"] == "scalar"
                            or n2["dimension"] == "scalar"
                        )
                        if same_dim and not _values_match(n1["value"], n2["value"]):
                            conflict_entry = {
                                "claim_ids": [id1, id2],
                                "claim_texts": [t1, t2],
                                "conflict_type": "conflicting_numerical_values",
                                "explanation": (
                                    f"Claims report conflicting quantities ({n1['raw']} vs {n2['raw']}) "
                                    f"for overlapping context ({', '.join(sorted(shared_topic)[:4])})."
                                ),
                            }
                            break
                    if conflict_entry:
                        break

            # 3. Direct negation polarity flip on very high content overlap
            if conflict_entry is None:
                neg1 = bool(all_w1 & _NEGATION_TOKENS)
                neg2 = bool(all_w2 & _NEGATION_TOKENS)
                overlap_ratio = len(shared_topic) / max(1, min(len(w1), len(w2)))
                if neg1 != neg2 and (len(shared_topic) >= 3 or overlap_ratio >= 0.6):
                    conflict_entry = {
                        "claim_ids": [id1, id2],
                        "claim_texts": [t1, t2],
                        "conflict_type": "polarity_contradiction",
                        "explanation": (
                            f"Claims express opposite polarity on overlapping context "
                            f"({', '.join(sorted(shared_topic)[:4])})."
                        ),
                    }

            if conflict_entry is not None:
                conflicts.append(conflict_entry)
                per_claim_flags.setdefault(id1, []).append(conflict_entry)
                per_claim_flags.setdefault(id2, []).append(conflict_entry)

    return {
        "is_consistent": len(conflicts) == 0,
        "conflicts": conflicts,
        "per_claim_flags": per_claim_flags,
    }
