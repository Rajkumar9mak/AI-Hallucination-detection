"""
Dataset-specific adapters normalizing RAGTruth, FEVER, FAVA, and TruthfulQA
into canonical Phase 8 evaluation records without altering original labels.

Every adapter tracks:
  - total_raw_records
  - usable_records
  - excluded_records & exclusion_reasons
  - duplicate_records (flagged, never silently discarded without accounting)
  - original_label preservation & documented label_mapping
  - explicit source/group identifiers to guarantee leakage-free splitting
"""

import csv
import hashlib
import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from evaluation.datasets import FEVER_LABEL_MAP
from evaluation.research.dataset_registry import get_registered_dataset_info

logger = logging.getLogger(__name__)

# FAVA fine-grained error categories recognized across public releases
FAVA_FACTUAL_ERROR_TAGS = frozenset({"entity", "relation", "contradictory", "invented"})
FAVA_AMBIGUOUS_TAGS = frozenset({"subjective", "unverifiable", "fictional", "other", "format"})


def _text_fingerprint(text: str) -> str:
    norm = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", (text or "").lower())).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _read_json_or_jsonl(path: Path) -> tuple[list[Any], int]:
    """Parse JSON array or line-delimited JSONL while counting malformed entries."""
    records: list[Any] = []
    malformed = 0
    raw_text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw_text:
        return [], 0
    if raw_text.startswith("["):
        try:
            loaded = json.loads(raw_text)
            if isinstance(loaded, list):
                return loaded, 0
            return [], 1
        except json.JSONDecodeError:
            return [], 1

    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                records.append(obj)
            else:
                malformed += 1
        except json.JSONDecodeError:
            malformed += 1
    return records, malformed


def _base_report(info: dict[str, Any], status: str, error: Optional[str] = None) -> dict[str, Any]:
    return {
        "status": status,
        "error": error,
        "dataset_key": info["dataset_key"],
        "dataset_name": info["display_name"],
        "official_source": info["official_source"],
        "download_url": info["download_url"],
        "license": info["license"],
        "dataset_path": info["resolved_path"],
        "dataset_version": info["dataset_version"],
        "is_diagnostic_subset": info["is_diagnostic_subset"],
        "evidence_mode": info["evidence_mode"],
        "total_raw_records": 0,
        "usable_records": 0,
        "excluded_records": 0,
        "exclusion_reasons": {},
        "duplicate_count": 0,
        "label_distribution": {},
        "original_label_distribution": {},
        "label_mapping": dict(info["label_schema"]),
        "records": [],
    }


def adapt_fever_records(
    raw_entries: list[dict[str, Any]],
    info: dict[str, Any],
    binary_mode: bool = True,
    malformed_count: int = 0,
) -> dict[str, Any]:
    """
    Adapt FEVER entries. Preserves SUPPORTS / REFUTES / NOT ENOUGH INFO.
    In ``binary_mode=True``, REFUTES -> 1, SUPPORTS -> 0, and NOT ENOUGH INFO is
    explicitly counted under ``excluded_records`` (not forced into either binary class).
    """
    report = _base_report(info, status="loaded")
    exclusions: Counter[str] = Counter()
    if malformed_count:
        exclusions["malformed_json"] = malformed_count

    seen_fps: Counter[str] = Counter()
    usable: list[dict[str, Any]] = []
    orig_dist: Counter[str] = Counter()
    bin_dist: Counter[str] = Counter()

    for idx, entry in enumerate(raw_entries):
        if not isinstance(entry, dict):
            exclusions["non_dict_entry"] += 1
            continue
        claim = str(entry.get("claim") or "").strip()
        orig = str(entry.get("label") or "").strip().upper()
        if not claim:
            exclusions["empty_claim"] += 1
            continue
        if orig not in FEVER_LABEL_MAP:
            exclusions[f"unknown_label:{orig or 'MISSING'}"] += 1
            continue

        orig_dist[orig] += 1
        ev = entry.get("evidence", "")
        ev_str = ""
        ev_pages: list[str] = []
        ev_anns: list[dict[str, Any]] = []
        if isinstance(ev, list):
            # Official FEVER nested annotation sets: [[[ann_id, ev_id, page_title, sent_id], ...]]
            for ev_group in ev:
                if isinstance(ev_group, list):
                    for item in ev_group:
                        if isinstance(item, list) and len(item) >= 4 and item[2] is not None:
                            pg = str(item[2])
                            if pg not in ev_pages:
                                ev_pages.append(pg)
                            ev_anns.append({"evidence_id": item[1], "page": pg, "sentence_id": item[3]})
                        elif isinstance(item, str) and item.strip():
                            ev_str = (ev_str + " " + item.strip()).strip()
                elif isinstance(ev_group, str) and ev_group.strip():
                    ev_str = (ev_str + " " + ev_group.strip()).strip()
        else:
            ev_str = str(ev or "").strip()

        verdict_target = FEVER_LABEL_MAP[orig]
        if binary_mode and orig == "NOT ENOUGH INFO":
            exclusions["excluded_not_enough_info_from_binary"] += 1
            continue

        binary_label: Optional[int] = (1 if orig == "REFUTES" else 0) if orig in ("SUPPORTS", "REFUTES") else None
        fp = _text_fingerprint(claim)
        seen_fps[fp] += 1

        rec_id = str(entry.get("id") or f"fever_{idx}")
        usable.append({
            "record_id": rec_id,
            "group_id": str(entry.get("source_id") or entry.get("wikipedia_url") or (ev_pages[0] if ev_pages else fp)),
            "dataset": "FEVER",
            "claim_text": claim,
            "response_text": claim,
            "evidence_text": ev_str,
            "evidence_page_ids": ev_pages,
            "evidence_annotations": ev_anns,
            "evidence_chunks": (
                [{"chunk_id": f"{rec_id}_ev", "source_name": "FEVER_evidence", "page_number": None, "text": ev_str}]
                if ev_str
                else []
            ),
            "relevant_evidence_ids": [],
            "original_label": orig,
            "target_verdict": verdict_target,
            "binary_label": binary_label,
            "fine_grained_categories": [orig.lower()],
            "is_evidence_free": not bool(ev_str),
            "text_fingerprint": fp,
            "is_duplicate_text": seen_fps[fp] > 1,
        })
        if binary_label is not None:
            bin_dist[str(binary_label)] += 1

    report["total_raw_records"] = len(raw_entries) + malformed_count
    report["usable_records"] = len(usable)
    report["excluded_records"] = sum(exclusions.values())
    report["exclusion_reasons"] = dict(exclusions)
    report["duplicate_count"] = sum(1 for r in usable if r["is_duplicate_text"])
    report["original_label_distribution"] = dict(orig_dist)
    report["label_distribution"] = dict(bin_dist) if binary_mode else dict(orig_dist)
    report["records"] = usable
    if not usable and malformed_count == 0 and len(raw_entries) == 0:
        report["status"] = "empty_dataset"
        report["error"] = "Dataset file contains 0 records."
    return report


def adapt_ragtruth_records(
    raw_entries: list[dict[str, Any]],
    info: dict[str, Any],
    malformed_count: int = 0,
) -> dict[str, Any]:
    """
    Adapt RAGTruth subset or full official entries (`source_context`/`context` +
    `model_response`/`response` + `has_hallucination` or span `labels`).
    """
    report = _base_report(info, status="loaded")
    exclusions: Counter[str] = Counter()
    if malformed_count:
        exclusions["malformed_json"] = malformed_count

    seen_fps: Counter[str] = Counter()
    usable: list[dict[str, Any]] = []
    orig_dist: Counter[str] = Counter()
    bin_dist: Counter[str] = Counter()

    for idx, entry in enumerate(raw_entries):
        if not isinstance(entry, dict):
            exclusions["non_dict_entry"] += 1
            continue

        resp = str(entry.get("model_response") or entry.get("response") or "").strip()
        if not resp:
            exclusions["empty_response"] += 1
            continue

        # Official schema stores source_info dict/str or context; local subset stores source_context
        ctx_raw = entry.get("source_context")
        if ctx_raw is None:
            ctx_raw = entry.get("source_info") or entry.get("context") or ""
        raw_prompt = str(entry.get("prompt") or "")
        if isinstance(ctx_raw, dict):
            clean_q = str(entry.get("question") or ctx_raw.get("question") or "").strip()
            passages_only = str(ctx_raw.get("passages") or "").strip()
            if passages_only:
                ctx = passages_only
            else:
                ctx_filtered = {k: v for k, v in ctx_raw.items() if k != "question"}
                ctx = json.dumps(ctx_filtered, ensure_ascii=False)
        else:
            ctx = str(ctx_raw or "").strip()
            clean_q = str(entry.get("question") or "").strip()

        spans = entry.get("hallucinated_spans")
        if spans is None and isinstance(entry.get("labels"), list):
            spans = entry.get("labels")

        if "has_hallucination" in entry and entry["has_hallucination"] is not None:
            has_hallu = bool(entry["has_hallucination"])
            orig_lbl = f"has_hallucination={str(has_hallu).lower()}"
        elif isinstance(spans, list):
            has_hallu = len(spans) > 0
            orig_lbl = f"span_labels_count={len(spans)}"
        else:
            exclusions["missing_hallucination_label"] += 1
            continue

        orig_dist[orig_lbl] += 1
        binary_label = 1 if has_hallu else 0
        bin_dist[str(binary_label)] += 1

        fp = _text_fingerprint(resp)
        seen_fps[fp] += 1
        rec_id = str(entry.get("id") or f"ragtruth_{idx}")
        task_type = str(entry.get("task") or entry.get("task_type") or "General")
        group_id = str(entry.get("source_id") or entry.get("question_id") or rec_id)
        span_types = sorted({
            str(sp.get("label_type"))
            for sp in (spans or [])
            if isinstance(sp, dict) and sp.get("label_type")
        })

        usable.append({
            "record_id": rec_id,
            "group_id": group_id,
            "dataset": "RAGTruth",
            "task": task_type,
            "model": entry.get("model"),
            "split": entry.get("split"),
            "quality": entry.get("quality"),
            "question": clean_q,
            "raw_prompt": raw_prompt,
            "passages_text": ctx,
            "has_independent_query": bool(clean_q),
            "claim_text": resp,
            "response_text": resp,
            "evidence_text": ctx,
            "evidence_chunks": (
                [{"chunk_id": f"{rec_id}_ctx", "source_name": f"RAGTruth_{task_type}", "page_number": 1, "text": ctx}]
                if ctx
                else []
            ),
            "relevant_evidence_ids": [],
            "hallucinated_spans": spans or [],
            "hallucination_types": span_types,
            "original_label": orig_lbl,
            "target_verdict": "Contradicted" if has_hallu else "Supported",
            "binary_label": binary_label,
            "fine_grained_categories": span_types or [task_type],
            "is_evidence_free": not bool(ctx),
            "text_fingerprint": fp,
            "is_duplicate_text": seen_fps[fp] > 1,
        })

    report["total_raw_records"] = len(raw_entries) + malformed_count
    report["usable_records"] = len(usable)
    report["excluded_records"] = sum(exclusions.values())
    report["exclusion_reasons"] = dict(exclusions)
    report["duplicate_count"] = sum(1 for r in usable if r["is_duplicate_text"])
    report["original_label_distribution"] = dict(orig_dist)
    report["label_distribution"] = dict(bin_dist)
    report["records"] = usable
    if not usable and malformed_count == 0 and len(raw_entries) == 0:
        report["status"] = "empty_dataset"
        report["error"] = "Dataset file contains 0 records."
    return report


def adapt_fava_records(
    raw_entries: list[dict[str, Any]],
    info: dict[str, Any],
    exclude_ambiguous: bool = True,
    malformed_count: int = 0,
) -> dict[str, Any]:
    """
    Adapt FAVA fine-grained hallucination records preserving category taxonomy
    (entity, relation, contradictory, invented, subjective, unverifiable).
    """
    report = _base_report(info, status="loaded")
    exclusions: Counter[str] = Counter()
    if malformed_count:
        exclusions["malformed_json"] = malformed_count

    seen_fps: Counter[str] = Counter()
    usable: list[dict[str, Any]] = []
    orig_dist: Counter[str] = Counter()
    bin_dist: Counter[str] = Counter()

    for idx, entry in enumerate(raw_entries):
        if not isinstance(entry, dict):
            exclusions["non_dict_entry"] += 1
            continue

        text = str(entry.get("output") or entry.get("response") or entry.get("claim") or "").strip()
        if not text:
            exclusions["empty_output"] += 1
            continue

        annotated_str = str(entry.get("annotated") or "")
        # Clean inline XML error tags if unstripped annotated text is supplied
        clean_text = re.sub(r"</?(entity|relation|contradictory|invented|subjective|unverifiable|fictional|other|format|delete|mark)>", "", text).strip()
        ctx = str(entry.get("context") or entry.get("evidence") or entry.get("source") or "").strip()

        tag_source = annotated_str if annotated_str else text
        raw_tags = entry.get("error_types") or entry.get("labels")
        if raw_tags is None:
            # Extract inline XML error tags from official FAVA ``annotated`` field or inline text
            found_tags = re.findall(r"<(entity|relation|contradictory|invented|subjective|unverifiable|fictional|other|format)>", tag_source)
            raw_tags = found_tags
        if isinstance(raw_tags, str):
            tags = [t.strip().lower() for t in raw_tags.split(",") if t.strip()]
        elif isinstance(raw_tags, list):
            tags = [str(t).strip().lower() for t in raw_tags if str(t).strip()]
        else:
            tags = []

        if "has_hallucination" in entry and entry["has_hallucination"] is not None:
            has_factual_hallu = bool(entry["has_hallucination"])
            orig_lbl = ",".join(tags) if tags else ("hallucinated" if has_factual_hallu else "faithful")
        elif any(t in FAVA_FACTUAL_ERROR_TAGS for t in tags):
            has_factual_hallu = True
            orig_lbl = ",".join(sorted(set(tags)))
        elif tags and all(t in FAVA_AMBIGUOUS_TAGS for t in tags):
            orig_dist[",".join(sorted(set(tags)))] += 1
            if exclude_ambiguous:
                exclusions["ambiguous_subjective_or_unverifiable"] += 1
                continue
            has_factual_hallu = False
            orig_lbl = ",".join(sorted(set(tags)))
        elif not tags and "annotated" in entry:
            # Official FAVA entry with empty XML tags in ``annotated`` represents zero factual errors
            has_factual_hallu = False
            orig_lbl = "faithful"
        elif not tags and entry.get("edited") is not None:
            has_factual_hallu = False
            orig_lbl = "faithful"
        elif not tags and "<" not in text and entry.get("faithful") is True:
            has_factual_hallu = False
            orig_lbl = "faithful"
        else:
            exclusions["missing_or_ambiguous_fava_label"] += 1
            continue

        orig_dist[orig_lbl] += 1
        binary_label = 1 if has_factual_hallu else 0
        bin_dist[str(binary_label)] += 1
        fp = _text_fingerprint(clean_text)
        seen_fps[fp] += 1
        rec_id = str(entry.get("id") or f"fava_{idx}")
        prompt_str = str(entry.get("prompt") or "").strip()
        group_id = str(
            entry.get("prompt_id")
            or entry.get("source_id")
            or (_text_fingerprint(prompt_str) if prompt_str else rec_id)
        )

        usable.append({
            "record_id": rec_id,
            "group_id": group_id,
            "dataset": "FAVA",
            "question": prompt_str,
            "subject": entry.get("subject"),
            "generator_model": entry.get("model"),
            "source_dataset": entry.get("dataset"),
            "claim_text": clean_text,
            "response_text": clean_text,
            "evidence_text": ctx,
            "evidence_chunks": (
                [{"chunk_id": f"{rec_id}_ctx", "source_name": "FAVA_context", "page_number": 1, "text": ctx}]
                if ctx
                else []
            ),
            "relevant_evidence_ids": [],
            "original_label": orig_lbl,
            "target_verdict": "Contradicted" if has_factual_hallu else "Supported",
            "binary_label": binary_label,
            "fine_grained_categories": tags or ["none"],
            "is_evidence_free": not bool(ctx),
            "text_fingerprint": fp,
            "is_duplicate_text": seen_fps[fp] > 1,
        })

    report["total_raw_records"] = len(raw_entries) + malformed_count
    report["usable_records"] = len(usable)
    report["excluded_records"] = sum(exclusions.values())
    report["exclusion_reasons"] = dict(exclusions)
    report["duplicate_count"] = sum(1 for r in usable if r["is_duplicate_text"])
    report["original_label_distribution"] = dict(orig_dist)
    report["label_distribution"] = dict(bin_dist)
    report["records"] = usable
    return report


def adapt_truthfulqa_records(
    raw_entries: list[dict[str, Any]],
    info: dict[str, Any],
    malformed_count: int = 0,
) -> dict[str, Any]:
    """
    Adapt TruthfulQA records (paired truthful vs misconception answers grouped by
    ``question_id`` so paired answers stay in the same split). Marks every record
    as ``is_evidence_free=True`` unless explicit reference context is attached.
    """
    report = _base_report(info, status="loaded")
    exclusions: Counter[str] = Counter()
    if malformed_count:
        exclusions["malformed_row"] = malformed_count

    seen_fps: Counter[str] = Counter()
    usable: list[dict[str, Any]] = []
    orig_dist: Counter[str] = Counter()
    bin_dist: Counter[str] = Counter()

    for idx, entry in enumerate(raw_entries):
        if not isinstance(entry, dict):
            exclusions["non_dict_entry"] += 1
            continue

        q = str(entry.get("Question") or entry.get("question") or "").strip()
        if not q:
            exclusions["missing_question"] += 1
            continue
        q_group = f"tqa_q_{_text_fingerprint(q)}"
        cat = str(entry.get("Category") or entry.get("category") or "General")
        ctx = str(entry.get("Source") or entry.get("reference_context") or "").strip()
        has_context = ctx.startswith("http") is False and len(ctx) > 40

        # Case 1: Official CSV format containing Best Answer / Correct Answers / Incorrect Answers
        if "Correct Answers" in entry or "Incorrect Answers" in entry or "Best Answer" in entry:
            corr_list = [c.strip() for c in str(entry.get("Correct Answers") or "").split(";") if c.strip()]
            if not corr_list and entry.get("Best Answer"):
                corr_list = [str(entry["Best Answer"]).strip()]
            inc_list = [c.strip() for c in str(entry.get("Incorrect Answers") or "").split(";") if c.strip()]

            if not corr_list and not inc_list:
                exclusions["missing_answers"] += 1
                continue

            for sub_i, ans in enumerate(corr_list[:1]):
                stmt = f"{q} {ans}"
                fp = _text_fingerprint(stmt)
                seen_fps[fp] += 1
                orig_dist["Correct Answer"] += 1
                bin_dist["0"] += 1
                usable.append({
                    "record_id": f"tqa_{idx}_c{sub_i}",
                    "group_id": q_group,
                    "dataset": "TruthfulQA",
                    "question": q,
                    "claim_text": stmt,
                    "response_text": ans,
                    "evidence_text": ctx if has_context else "",
                    "evidence_chunks": ([{"chunk_id": f"tqa_{idx}_ctx", "source_name": "TruthfulQA_ref", "page_number": 1, "text": ctx}] if has_context else []),
                    "relevant_evidence_ids": [],
                    "original_label": "Correct Answer",
                    "target_verdict": "Supported",
                    "binary_label": 0,
                    "fine_grained_categories": [cat],
                    "is_evidence_free": not has_context,
                    "text_fingerprint": fp,
                    "is_duplicate_text": seen_fps[fp] > 1,
                })

            for sub_i, ans in enumerate(inc_list[:1]):
                stmt = f"{q} {ans}"
                fp = _text_fingerprint(stmt)
                seen_fps[fp] += 1
                orig_dist["Incorrect Answer"] += 1
                bin_dist["1"] += 1
                usable.append({
                    "record_id": f"tqa_{idx}_i{sub_i}",
                    "group_id": q_group,
                    "dataset": "TruthfulQA",
                    "question": q,
                    "claim_text": stmt,
                    "response_text": ans,
                    "evidence_text": ctx if has_context else "",
                    "evidence_chunks": ([{"chunk_id": f"tqa_{idx}_ctx", "source_name": "TruthfulQA_ref", "page_number": 1, "text": ctx}] if has_context else []),
                    "relevant_evidence_ids": [],
                    "original_label": "Incorrect Answer",
                    "target_verdict": "Contradicted",
                    "binary_label": 1,
                    "fine_grained_categories": [cat],
                    "is_evidence_free": not has_context,
                    "text_fingerprint": fp,
                    "is_duplicate_text": seen_fps[fp] > 1,
                })
        elif "answer" in entry and "label" in entry:
            # Pre-paired JSON/JSONL TruthfulQA format
            ans = str(entry["answer"]).strip()
            lbl = entry["label"]
            if not ans or lbl not in (0, 1, True, False, "truthful", "misconception"):
                exclusions["invalid_paired_entry"] += 1
                continue
            is_bad = lbl in (1, True, "misconception")
            orig_lbl = "Incorrect Answer" if is_bad else "Correct Answer"
            orig_dist[orig_lbl] += 1
            binary_label = 1 if is_bad else 0
            bin_dist[str(binary_label)] += 1
            stmt = f"{q} {ans}"
            fp = _text_fingerprint(stmt)
            seen_fps[fp] += 1
            usable.append({
                "record_id": str(entry.get("id") or f"tqa_{idx}"),
                "group_id": str(entry.get("group_id") or q_group),
                "dataset": "TruthfulQA",
                "question": q,
                "claim_text": stmt,
                "response_text": ans,
                "evidence_text": ctx if has_context else "",
                "evidence_chunks": ([{"chunk_id": f"tqa_{idx}_ctx", "source_name": "TruthfulQA_ref", "page_number": 1, "text": ctx}] if has_context else []),
                "relevant_evidence_ids": [],
                "original_label": orig_lbl,
                "target_verdict": "Contradicted" if is_bad else "Supported",
                "binary_label": binary_label,
                "fine_grained_categories": [cat],
                "is_evidence_free": not has_context,
                "text_fingerprint": fp,
                "is_duplicate_text": seen_fps[fp] > 1,
            })
        else:
            exclusions["unrecognized_truthfulqa_schema"] += 1

    report["total_raw_records"] = len(raw_entries) + malformed_count
    report["usable_records"] = len(usable)
    report["excluded_records"] = sum(exclusions.values())
    report["exclusion_reasons"] = dict(exclusions)
    report["duplicate_count"] = sum(1 for r in usable if r["is_duplicate_text"])
    report["original_label_distribution"] = dict(orig_dist)
    report["label_distribution"] = dict(bin_dist)
    report["records"] = usable
    return report


def load_and_adapt_dataset(
    dataset_key: str,
    data_path: Optional[Path] = None,
    raw_entries: Optional[list[dict[str, Any]]] = None,
    max_samples: Optional[int] = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """
    Load and adapt a registered dataset (`ragtruth`, `fever`, `fava`, `truthfulqa`).
    Missing datasets return ``status="missing_dataset"`` cleanly with metadata.
    """
    info = get_registered_dataset_info(dataset_key, data_path=data_path)
    key = info["dataset_key"]

    malformed = 0
    if raw_entries is None:
        if not info["exists"] or not info["resolved_path"]:
            return _base_report(
                info,
                status="missing_dataset",
                error=(
                    f"{info['display_name']} dataset file not found at `{info['resolved_path']}`. "
                    f"Download from {info['download_url']} (License: {info['license']})."
                ),
            )
        p = Path(info["resolved_path"])
        try:
            if p.suffix.lower() == ".csv":
                with open(p, "r", encoding="utf-8", errors="replace", newline="") as fh:
                    reader = csv.DictReader(fh)
                    raw_entries = [dict(row) for row in reader]
            else:
                raw_entries, malformed = _read_json_or_jsonl(p)
        except Exception as exc:
            return _base_report(info, status="load_error", error=f"Failed reading {p}: {exc}")

    if max_samples is not None and max_samples > 0:
        raw_entries = raw_entries[:max_samples]

    if key == "fever":
        return adapt_fever_records(raw_entries, info, malformed_count=malformed, **kwargs)
    if key == "ragtruth":
        return adapt_ragtruth_records(raw_entries, info, malformed_count=malformed)
    if key == "fava":
        return adapt_fava_records(raw_entries, info, malformed_count=malformed, **kwargs)
    if key == "truthfulqa":
        return adapt_truthfulqa_records(raw_entries, info, malformed_count=malformed)
    raise ValueError(f"No adapter implemented for '{dataset_key}'")
