"""
Signal preprocessing, CPU timing/memory instrumentation, and leakage-free
split persistence for Phase 8 research evaluations.
"""

import gc
import json
from pathlib import Path
import random
import time
import tracemalloc
from typing import Any, Optional

from config.settings import get_config
from evaluation.claim_metrics import grounding_rate
from verification.claim_extractor import extract_claims
from verification.internal_signals.analyzer import analyze_internal_signals
from verification.internal_signals.model_manager import get_model_manager
from verification.nli_verifier import reset_nli_cache
from verification.risk.aggregator import calculate_heuristic_risk
from verification.risk.feature_extractor import FEATURE_NAMES, extract_risk_features
from verification.risk.splits import leakage_free_split
from verification.verdict_mapper import verify_all_claims


def select_grouped_balanced_subset(
    records: list[dict[str, Any]],
    max_records: int,
    group_key: str = "group_id",
    label_key: str = "binary_label",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Sample up to ``max_records`` records by selecting WHOLE source groups
    (preserving zero cross-split/cross-sample group fragmentation) while
    maintaining natural class representation across tasks.
    """
    if max_records <= 0 or len(records) <= max_records:
        return list(records)

    by_group: dict[str, list[dict[str, Any]]] = {}
    for idx, r in enumerate(records):
        gid = str(r.get(group_key) or r.get("record_id") or idx)
        by_group.setdefault(gid, []).append(r)

    groups = list(by_group.items())
    # Prefer balanced mix of groups containing positives & negatives
    rng = random.Random(seed)
    pos_groups = [g for g in groups if any(int(x.get(label_key) or 0) == 1 for x in g[1])]
    neg_only_groups = [g for g in groups if not any(int(x.get(label_key) or 0) == 1 for x in g[1])]
    rng.shuffle(pos_groups)
    rng.shuffle(neg_only_groups)

    interleaved: list[tuple[str, list[dict[str, Any]]]] = []
    pi = ni = 0
    while pi < len(pos_groups) or ni < len(neg_only_groups):
        if pi < len(pos_groups):
            interleaved.append(pos_groups[pi])
            pi += 1
        if ni < len(neg_only_groups):
            interleaved.append(neg_only_groups[ni])
            ni += 1

    selected: list[dict[str, Any]] = []
    for _, items in interleaved:
        if len(selected) + len(items) > max_records and selected:
            continue
        selected.extend(items)
        if len(selected) >= max_records:
            break
    if not selected:
        return interleaved[0][1][:max_records] if interleaved else []
    return selected


def prepare_records_with_signals(
    records: list[dict[str, Any]],
    nli_model_name: Optional[str] = None,
    nli_device: str = "cpu",
    allow_nli_fallback: bool = False,
    enable_internal_signals: bool = False,
    internal_signal_model: Optional[str] = None,
    enable_five_level: bool = True,
    enable_factual_checks: bool = True,
    max_records: Optional[int] = None,
    checkpoint_path: Optional[Path] = None,
    checkpoint_interval: int = 50,
    unload_between_passes: bool = True,
) -> dict[str, Any]:
    """
    Execute claim extraction, Phase 4 NLI/consistency verification, optional offline-safe
    Phase 5 internal-signal extraction, and Phase 6 feature extraction on normalized
    dataset records while capturing latency and tracemalloc memory telemetry.
    """
    cfg = get_config()
    model_nli = nli_model_name or cfg.verification.nli_model
    model_int = internal_signal_model or cfg.internal_signals.model_name

    subset = records[:max_records] if (max_records and max_records > 0) else list(records)
    enriched: list[dict[str, Any]] = []

    claim_ms = 0.0
    nli_ms = 0.0
    int_ms = 0.0
    feat_ms = 0.0
    cold_first_ms: Optional[float] = None
    warm_latencies_ms: list[float] = []

    verifier_used = model_nli
    is_fallback_verifier = False
    internal_status = "disabled"
    errors: list[str] = []

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    overall_t0 = time.perf_counter()

    # Pass 1: Claim Extraction + NLI Verification (keeps NLI model warm in memory across records)
    pass1_cached: dict[str, tuple[list[dict], dict[str, Any]]] = {}
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as cfh:
                for line in cfh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    rid = str(row.get("record_id") or "")
                    if rid:
                        pass1_cached[rid] = (row["claims"], row["verif"])
        except Exception:
            pass1_cached = {}

    if checkpoint_path is not None:
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

    pass1_items: list[tuple[dict[str, Any], str, list[dict], dict[str, Any]]] = []
    pending_ckpts: list[dict[str, Any]] = []
    for idx, rec in enumerate(subset):
        item_t0 = time.perf_counter()
        text = str(rec.get("response_text") or rec.get("claim_text") or "").strip()
        ev_chunks = list(rec.get("evidence_chunks") or [])
        rid = str(rec.get("record_id") or f"rec_{idx}")

        if rid in pass1_cached:
            claims, verif = pass1_cached[rid]
        else:
            t0 = time.perf_counter()
            if rec.get("dataset") == "FEVER":
                claims = [{"claim_id": f"{rid}_c1", "claim_text": text, "span_start": 0, "span_end": len(text)}]
            else:
                claims = extract_claims(text, method="rule_based").get("claims", [])
                if not claims and text:
                    claims = [{"claim_id": f"{rid}_c1", "claim_text": text, "span_start": 0, "span_end": len(text)}]
            claim_ms += (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            verif = verify_all_claims(
                claims=claims,
                evidence_chunks=ev_chunks,
                nli_model_name=model_nli,
                nli_device=nli_device,
                allow_fallback=allow_nli_fallback,
                match_evidence=bool(ev_chunks and len(ev_chunks) > 1),
                enable_factual_checks=enable_factual_checks,
                enable_semantic_consistency=len(claims) > 1,
                enable_five_level=enable_five_level,
            )
            nli_ms += (time.perf_counter() - t1) * 1000.0
            if checkpoint_path is not None:
                pending_ckpts.append({"record_id": rid, "claims": claims, "verif": verif})
                if len(pending_ckpts) >= max(1, checkpoint_interval):
                    with open(checkpoint_path, "a", encoding="utf-8") as cfh:
                        for item in pending_ckpts:
                            cfh.write(json.dumps(item, ensure_ascii=False) + "\n")
                    pending_ckpts.clear()

        verifier_used = verif.get("verifier_used") or model_nli
        is_fallback_verifier = is_fallback_verifier or bool(verif.get("is_fallback", False))
        for err in verif.get("errors") or []:
            if err not in errors:
                errors.append(err)

        pass1_items.append((rec, text, claims, verif))
        p1_ms = (time.perf_counter() - item_t0) * 1000.0
        if idx == 0:
            cold_first_ms = round(p1_ms, 2)
        else:
            warm_latencies_ms.append(p1_ms)

    if checkpoint_path is not None and pending_ckpts:
        with open(checkpoint_path, "a", encoding="utf-8") as cfh:
            for item in pending_ckpts:
                cfh.write(json.dumps(item, ensure_ascii=False) + "\n")
        pending_ckpts.clear()

    # Release NLI weights before loading DistilGPT2 on 16GB CPU hosts
    if unload_between_passes and enable_internal_signals:
        reset_nli_cache()
        gc.collect()

    # Pass 2: Optional Internal Signals (after NLI pass finishes so NLI does not reload per record)
    # Note: Check local cache once; if offline and model missing, avoid redundant unload calls.
    int_model_cached_check = None
    for idx, (rec, text, claims, verif) in enumerate(pass1_items):
        int_report: Optional[dict[str, Any]] = None
        if enable_internal_signals and text and int_model_cached_check != "offline_missing":
            t2 = time.perf_counter()
            int_report = analyze_internal_signals(
                text=text,
                claims=claims,
                enabled=True,
                enable_perplexity=True,
                enable_entropy=True,
                enable_hidden_states=True,
                enable_attention=False,
                model_name=model_int,
                device="cpu",
                allow_download=False,
            )
            int_ms += (time.perf_counter() - t2) * 1000.0
            internal_status = int_report.get("status", "unavailable")
            err_l = str(int_report.get("error") or "").lower()
            if internal_status == "unavailable" and ("not cached" in err_l or "offline" in err_l):
                int_model_cached_check = "offline_missing"

        # Feature Extraction & Heuristic Risk Aggregation
        t3 = time.perf_counter()
        verdicts = verif.get("verdicts") or []
        per_claim_feats = []
        per_claim_heur = []
        for v in verdicts:
            c_sig = None
            if int_report and int_report.get("claim_level_signals"):
                for cs in int_report["claim_level_signals"]:
                    if cs.get("claim_id") == v.get("claim_id"):
                        c_sig = cs
                        break
            f = extract_risk_features(
                v,
                retrieval_report={"classification": "MISSING" if rec.get("is_evidence_free") else "RELEVANT"},
                internal_signal_entry=c_sig,
                internal_signals_report=int_report,
            )
            h = calculate_heuristic_risk(f)
            per_claim_feats.append(f)
            per_claim_heur.append(h)

        # Response/record-level rollup picks highest-risk claim feature dictionary for binary response detection
        rep_feat: dict[str, Any]
        if per_claim_feats:
            worst_idx = max(range(len(per_claim_heur)), key=lambda j: per_claim_heur[j]["raw_risk_score"])
            rep_feat = dict(per_claim_feats[worst_idx])
            rep_heur = per_claim_heur[worst_idx]
            rep_verdict = verdicts[worst_idx]
        else:
            rep_feat = {k: (1.0 if k.endswith("_missing") else 0.0) for k in FEATURE_NAMES}
            rep_heur = {"raw_risk_score": 0.5, "risk_category": "INSUFFICIENT DATA"}
            rep_verdict = {"verdict": "Insufficient Evidence", "evidence_coverage": 0.0}

        # Preserve answer-level raw surrogate metrics cleanly for distributional analysis
        if int_report and isinstance(int_report.get("signals"), dict):
            sigs = int_report["signals"]
            ppl_sig = sigs.get("perplexity") or {}
            ent_sig = sigs.get("entropy") or {}
            hs_sig = sigs.get("hidden_states") or {}
            if ppl_sig.get("status") == "success":
                rep_feat["raw_sequence_perplexity"] = ppl_sig.get("sequence_perplexity")
                rep_feat["raw_mean_token_perplexity"] = ppl_sig.get("mean_token_perplexity")
            if ent_sig.get("status") == "success":
                rep_feat["raw_mean_entropy"] = ent_sig.get("mean_entropy")
                rep_feat["raw_max_entropy"] = ent_sig.get("max_entropy")
            if hs_sig.get("status") == "success":
                rep_feat["raw_hidden_state_max_abs_z"] = hs_sig.get("max_abs_z_score")
                rep_feat["raw_hidden_state_cosine"] = hs_sig.get("final_two_layers_cosine_mean")
                rep_feat["raw_hidden_state_anomaly_count"] = hs_sig.get("anomaly_count")

        rep_feat["label"] = rec.get("binary_label")
        rep_feat["record_id"] = rec.get("record_id")
        rep_feat["group_id"] = rec.get("group_id")
        rep_feat["claim_text"] = rec.get("claim_text", text)
        rep_feat["dataset"] = rec.get("dataset")
        rep_feat["original_label"] = rec.get("original_label")
        rep_feat["target_verdict"] = rec.get("target_verdict")
        rep_feat["evidence_text"] = rec.get("evidence_text", "")
        rep_feat["heuristic_raw_score"] = rep_heur["raw_risk_score"]
        rep_feat["heuristic_risk_category"] = rep_heur["risk_category"]
        rep_feat["predicted_verdict"] = rep_verdict.get("verdict")
        rep_feat["claim_count"] = len(claims)
        rep_feat["all_claim_verdicts"] = verdicts
        rep_feat["grounding_rate"] = grounding_rate(verdicts)
        rep_feat["is_evidence_free"] = bool(rec.get("is_evidence_free", False))
        rep_feat["fine_grained_categories"] = rec.get("fine_grained_categories", [])
        rep_feat["hallucination_types"] = rec.get("hallucination_types", [])
        rep_feat["task"] = rec.get("task")
        rep_feat["verification_status"] = verif.get("verification_status", "verified")
        enriched.append(rep_feat)
        feat_ms += (time.perf_counter() - t3) * 1000.0

    if unload_between_passes and enable_internal_signals:
        get_model_manager().unload()
        gc.collect()

    total_ms = (time.perf_counter() - overall_t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    if not was_tracing:
        tracemalloc.stop()

    return {
        "records": enriched,
        "telemetry": {
            "total_records_processed": len(enriched),
            "verifier_requested": model_nli,
            "verifier_used": verifier_used,
            "is_fallback_verifier": is_fallback_verifier,
            "internal_signals_enabled": enable_internal_signals,
            "internal_signals_status": internal_status,
            "claim_extraction_ms": round(claim_ms, 2),
            "nli_inference_ms": round(nli_ms, 2),
            "internal_signals_ms": round(int_ms, 2),
            "feature_extraction_ms": round(feat_ms, 2),
            "total_elapsed_ms": round(total_ms, 2),
            "throughput_records_per_sec": round(len(enriched) / (total_ms / 1000.0), 3) if total_ms > 0 else None,
            "cold_first_record_ms": cold_first_ms,
            "warm_mean_record_ms": round(sum(warm_latencies_ms) / len(warm_latencies_ms), 2) if warm_latencies_ms else None,
            "peak_tracemalloc_mb": round(peak_bytes / (1024.0 * 1024.0), 3),
            "errors": errors,
        },
    }


def assign_leakage_free_splits(
    records: list[dict[str, Any]],
    label_key: str = "label",
    group_key: str = "group_id",
    text_key: str = "claim_text",
    train_ratio: float = 0.5,
    val_ratio: float = 0.25,
    test_ratio: float = 0.25,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Partition records into strictly disjoint ``train``, ``val``, and ``test`` lists
    with explicit ID assignments and verified zero-overlap invariants.
    """
    # Filter to valid labeled records when training binary tasks, preserving exact count
    labeled = [r for r in records if r.get(label_key) is not None]
    distinct_all = {r.get(label_key) for r in labeled}
    split = leakage_free_split(
        labeled,
        label_key=label_key,
        group_key=group_key,
        text_key=text_key,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_state=random_state,
    )
    if len(distinct_all) >= 2 and len(labeled) >= 12:
        for offset in range(1, 25):
            tr_c = len({r.get(label_key) for r in split["train"]}) >= 2
            va_c = (len({r.get(label_key) for r in split["val"]}) >= 2) if val_ratio > 0 else True
            te_c = len({r.get(label_key) for r in split["test"]}) >= 2
            if tr_c and va_c and te_c:
                break
            cand = leakage_free_split(
                labeled,
                label_key=label_key,
                group_key=group_key,
                text_key=text_key,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                random_state=random_state + offset,
            )
            c_tr = len({r.get(label_key) for r in cand["train"]}) >= 2
            c_va = (len({r.get(label_key) for r in cand["val"]}) >= 2) if val_ratio > 0 else True
            c_te = len({r.get(label_key) for r in cand["test"]}) >= 2
            if c_tr and c_va and c_te:
                split = cand
                break

    train_ids = [str(r.get("record_id", i)) for i, r in enumerate(split["train"])]
    val_ids = [str(r.get("record_id", i)) for i, r in enumerate(split["val"])]
    test_ids = [str(r.get("record_id", i)) for i, r in enumerate(split["test"])]

    train_groups = {r.get(group_key) for r in split["train"] if r.get(group_key) is not None}
    val_groups = {r.get(group_key) for r in split["val"] if r.get(group_key) is not None}
    test_groups = {r.get(group_key) for r in split["test"] if r.get(group_key) is not None}

    group_overlap = len((train_groups & val_groups) | (train_groups & test_groups) | (val_groups & test_groups))
    id_overlap = len((set(train_ids) & set(val_ids)) | (set(train_ids) & set(test_ids)) | (set(val_ids) & set(test_ids)))

    meta = dict(split.get("metadata") or {})
    meta.update({
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "group_overlap_count": group_overlap,
        "record_id_overlap_count": id_overlap,
        "zero_leakage_verified": (group_overlap == 0 and id_overlap == 0),
    })

    return {
        "train": split["train"],
        "val": split["val"],
        "test": split["test"],
        "metadata": meta,
    }
