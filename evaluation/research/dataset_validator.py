"""
Comprehensive dataset quality & schema validator for Phase 8.1.

Audits every acquired or bundled dataset without silently discarding invalid or
ambiguous rows, computing:
  - total_records, valid_records, invalid_records, duplicate_records
  - missing_fields counts
  - label_distribution & original_label_distribution
  - unique_sources, unique_documents, unique_questions, group_counts
  - annotation_completeness ratios
Generates persistent JSON and Markdown validation reports under
``data/datasets/validation_reports/``.
"""

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from config.settings import DATA_DIR
from evaluation.research.dataset_adapters import load_and_adapt_dataset

VALIDATION_REPORTS_DIR = DATA_DIR / "datasets" / "validation_reports"


def validate_dataset_quality(
    dataset_key: str,
    data_path: Optional[Path] = None,
    max_samples: Optional[int] = None,
    save_report: bool = True,
    reports_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Validate dataset integrity, schema completeness, duplicates, and label distributions."""
    ts = datetime.now(timezone.utc).isoformat()
    kwargs = {"binary_mode": False} if dataset_key.lower() == "fever" else {"exclude_ambiguous": False} if dataset_key.lower() == "fava" else {}
    adapted = load_and_adapt_dataset(dataset_key, data_path=data_path, max_samples=max_samples, **kwargs)

    if adapted["status"] != "loaded":
        report = {
            "timestamp": ts,
            "status": adapted["status"],
            "error": adapted.get("error"),
            "dataset_key": dataset_key,
            "dataset_name": adapted.get("dataset_name", dataset_key),
            "dataset_path": adapted.get("dataset_path"),
            "dataset_version": adapted.get("dataset_version"),
            "total_records": 0,
            "valid_records": 0,
            "invalid_records": 0,
            "duplicate_records": 0,
        }
        return report

    recs = adapted["records"]
    total_raw = int(adapted["total_raw_records"])
    valid_cnt = int(adapted["usable_records"])
    invalid_cnt = int(adapted["excluded_records"])
    dup_cnt = int(adapted["duplicate_count"])

    missing_fields: Counter[str] = Counter()
    unique_groups: set[str] = set()
    unique_sources: set[str] = set()
    unique_docs: set[str] = set()
    unique_questions: set[str] = set()
    has_ev_text = 0
    has_ev_ann = 0
    has_spans = 0

    for r in recs:
        if r.get("group_id"):
            unique_groups.add(str(r["group_id"]))
        if r.get("source_id") or r.get("group_id"):
            unique_sources.add(str(r.get("source_id") or r.get("group_id")))
        for evc in r.get("evidence_chunks") or []:
            if isinstance(evc, dict) and evc.get("source_name"):
                unique_docs.add(str(evc["source_name"]))
        for pid in r.get("evidence_page_ids") or []:
            unique_docs.add(str(pid))
        if r.get("question"):
            unique_questions.add(str(r["question"]).strip().lower())
        if (r.get("evidence_text") or "").strip():
            has_ev_text += 1
        else:
            missing_fields["evidence_text"] += 1
        if r.get("evidence_annotations") or r.get("evidence_page_ids") or (r.get("evidence_text") or "").strip():
            has_ev_ann += 1
        if r.get("hallucinated_spans"):
            has_spans += 1
        if not (r.get("claim_text") or "").strip():
            missing_fields["claim_text"] += 1

    completeness = {
        "evidence_text_ratio": round(has_ev_text / valid_cnt, 4) if valid_cnt else 0.0,
        "evidence_annotation_ratio": round(has_ev_ann / valid_cnt, 4) if valid_cnt else 0.0,
        "span_annotation_ratio": round(has_spans / valid_cnt, 4) if valid_cnt else 0.0,
    }

    report: dict[str, Any] = {
        "timestamp": ts,
        "status": "validated",
        "dataset_key": adapted["dataset_key"],
        "dataset_name": adapted["dataset_name"],
        "official_source": adapted["official_source"],
        "download_url": adapted["download_url"],
        "license": adapted["license"],
        "dataset_path": adapted["dataset_path"],
        "dataset_version": adapted["dataset_version"],
        "is_diagnostic_subset": adapted["is_diagnostic_subset"],
        "evidence_mode": adapted["evidence_mode"],
        "total_records": total_raw,
        "valid_records": valid_cnt,
        "invalid_records": invalid_cnt,
        "duplicate_records": dup_cnt,
        "exclusion_reasons": adapted["exclusion_reasons"],
        "missing_fields": dict(missing_fields),
        "label_distribution": adapted["label_distribution"],
        "original_label_distribution": adapted["original_label_distribution"],
        "unique_sources": len(unique_sources),
        "unique_documents": len(unique_docs),
        "unique_questions": len(unique_questions),
        "group_counts": len(unique_groups),
        "annotation_completeness": completeness,
        "label_mapping": adapted["label_mapping"],
    }

    if save_report:
        out_dir = Path(reports_dir) if reports_dir else VALIDATION_REPORTS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        j_path = out_dir / f"{dataset_key.lower()}_validation.json"
        m_path = out_dir / f"{dataset_key.lower()}_validation.md"
        j_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        m_path.write_text(render_validation_markdown(report), encoding="utf-8")
        report["validation_json_path"] = str(j_path)
        report["validation_md_path"] = str(m_path)

    return report


def render_validation_markdown(report: dict[str, Any]) -> str:
    """Format dataset quality report cleanly into Markdown."""
    if report.get("status") != "validated":
        return f"# Dataset Validation — {report.get('dataset_name')}\n\n- **Status:** `{report.get('status')}`\n- **Error:** {report.get('error')}\n"
    comp = report.get("annotation_completeness") or {}
    return "\n".join([
        f"# Dataset Quality Validation — {report['dataset_name']}",
        "",
        f"- **Version / SHA-256:** `{report.get('dataset_version')}`",
        f"- **Path:** `{report.get('dataset_path')}` (`diagnostic_subset={report.get('is_diagnostic_subset')}`)",
        f"- **Source:** {report.get('official_source')} ({report.get('download_url')})",
        f"- **License:** {report.get('license')}",
        f"- **Records:** total={report['total_records']}, valid={report['valid_records']}, invalid={report['invalid_records']}, duplicates={report['duplicate_records']}",
        f"- **Groups / Unique Counts:** groups={report['group_counts']}, unique_sources={report['unique_sources']}, unique_documents={report['unique_documents']}, unique_questions={report['unique_questions']}",
        f"- **Exclusion Reasons:** `{report.get('exclusion_reasons')}`",
        f"- **Missing Fields:** `{report.get('missing_fields')}`",
        f"- **Original Label Distribution:** `{report.get('original_label_distribution')}`",
        f"- **Annotation Completeness:** evidence_text={comp.get('evidence_text_ratio')}, evidence_annotation={comp.get('evidence_annotation_ratio')}, span_annotation={comp.get('span_annotation_ratio')}",
    ])
