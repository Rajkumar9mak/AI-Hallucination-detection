"""
Model Settings Page (Phase 7) — unified validated configuration for Gemini,
Retrieval (FAISS/BM25/RRF/Reranker), NLI Verification, Model-Internal Signals,
and Phase 6 Risk Assessment artifacts. Never exposes raw API keys.
"""

from pathlib import Path

import streamlit as st  # type: ignore

from config.settings import DEPRECATED_GEMINI_MODELS, DOCUMENTS_DIR, INDEXES_DIR, get_config
from generation.gemini_client import is_valid_api_key, sanitize_error_message
from pipeline import RAGPipeline
from ui.state import check_hf_model_cached
from verification.risk.feature_extractor import FEATURE_SCHEMA_VERSION


def _validate_risk_artifact_path(path_str: str, kind: str) -> tuple[bool, str]:
    """Safely check a saved classifier or calibrator path without mutating config."""
    clean = (path_str or "").strip()
    if not clean:
        return True, f"Not configured (will use heuristic baseline)" if kind == "model" else "Not configured (uncalibrated)"
    p = Path(clean)
    if not p.exists():
        return False, f"File/directory not found: {clean}"
    try:
        if kind == "model":
            from verification.risk.meta_classifier import RiskMetaClassifier
            clf = RiskMetaClassifier.load(p)
            return True, f"Valid (`{clf.model_type}`, schema `{clf.schema_version}`)"
        else:
            from verification.risk.calibration import load_calibrator
            cal = load_calibrator(p)
            return True, f"Valid (`{cal.get('method')}`, n_val={cal.get('val_samples')})"
    except Exception as e:
        return False, f"Invalid artifact: {e}"


def render_model_settings() -> None:
    """Render the dedicated Model Settings page."""
    config = get_config()
    pipeline = st.session_state.get("pipeline")

    st.header("⚙️ Model & Pipeline Settings")
    st.caption("Configure and validate Gemini generation, retrieval, NLI verification, internal signals, and risk artifacts.")

    tab_gem, tab_ret, tab_nli, tab_int, tab_risk, tab_health = st.tabs([
        "✨ Gemini LLM",
        "🔍 Retrieval & Chunking",
        "🛡️ NLI Verification",
        "🧠 Internal Signals",
        "⚠️ Risk & Layer C (Exp.)",
        "🩺 System Health",
    ])

    # 1. LLM Provider Settings — Gemini & Groq (NEVER display raw API keys)
    with tab_gem:
        has_gem_key = is_valid_api_key(config.llm.api_key) and not str(config.llm.api_key or "").strip().startswith("gsk_")
        has_groq_key = is_valid_api_key(getattr(config.llm, "groq_api_key", None))
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Groq Key (GROQ_API_KEY)", "Configured" if has_groq_key else "Not Set")
        with c2:
            st.metric("Gemini Key (GOOGLE_API_KEY)", "Configured" if has_gem_key else "Not Set")

        if not has_groq_key and not has_gem_key:
            st.warning("Neither `GROQ_API_KEY` nor `GOOGLE_API_KEY` is configured. Queries default cleanly to the extractive synthesizer.")

        supported_llms = [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "gemini-3.8-flash",
            "extractive-evidence-synthesizer",
        ]
        curr_llm = st.session_state.get("cfg_llm_model", config.llm.model_name)
        if curr_llm in DEPRECATED_GEMINI_MODELS:
            curr_llm = config.llm.model_name
            st.session_state["cfg_llm_model"] = curr_llm
        if curr_llm not in supported_llms:
            supported_llms.insert(0, curr_llm)

        llm_model = st.selectbox("Default Generator Model", supported_llms, index=supported_llms.index(curr_llm), key="ms_llm_model")
        temperature = st.slider("Generation Temperature", 0.0, 1.0, float(st.session_state.get("cfg_temperature", config.llm.temperature)), 0.05, key="ms_temp")
        max_tokens = st.slider("Max Response Tokens", 128, 4096, int(st.session_state.get("cfg_max_tokens", config.llm.max_tokens)), 128, key="ms_max_tok")

        st.session_state["cfg_llm_model"] = llm_model
        st.session_state["cfg_temperature"] = temperature
        st.session_state["cfg_max_tokens"] = max_tokens

    # 2. Retrieval & Chunking Settings
    with tab_ret:
        ret_methods = ["dense", "hybrid", "bm25"]
        curr_method = st.session_state.get("cfg_retrieval_method", config.retrieval.method)
        if curr_method not in ret_methods:
            curr_method = "dense"
        method = st.selectbox("Default Retrieval Method", ret_methods, index=ret_methods.index(curr_method), key="ms_ret_method")
        top_k = st.slider("Retrieval Top-K", 1, 20, int(st.session_state.get("cfg_top_k", config.retrieval.top_k)), key="ms_top_k")
        alpha = st.slider("Hybrid Alpha (Dense vs BM25 Weight)", 0.0, 1.0, float(st.session_state.get("cfg_alpha", config.retrieval.hybrid_alpha)), 0.05, key="ms_alpha")
        rrf_k = st.number_input("RRF Constant (k)", min_value=1, max_value=200, value=int(st.session_state.get("cfg_rrf_k", config.retrieval.rrf_k)), key="ms_rrf_k")
        use_reranker = st.checkbox(
            f"Enable Optional Cross-Encoder Reranker (`{config.retrieval.reranker_model}`)",
            value=bool(st.session_state.get("cfg_enable_reranker", config.retrieval.enable_reranker)),
            key="ms_reranker",
        )

        st.session_state["cfg_retrieval_method"] = method
        st.session_state["cfg_top_k"] = top_k
        st.session_state["cfg_alpha"] = alpha
        st.session_state["cfg_rrf_k"] = rrf_k
        st.session_state["cfg_enable_reranker"] = use_reranker

        st.markdown("---")
        st.markdown("**Chunking Hyperparameters (Requires Re-Indexing)**")
        chunk_size = st.slider("Chunk Size (chars)", 100, 2000, int(st.session_state.get("cfg_chunk_size", config.retrieval.chunk_size)), 50, key="ms_chunk_size")
        max_ov = max(0, min(400, chunk_size - 10))
        default_ov = min(int(st.session_state.get("cfg_chunk_overlap", config.retrieval.chunk_overlap)), max_ov)
        chunk_overlap = st.slider("Chunk Overlap (chars)", 0, max_ov, default_ov, 10, key="ms_chunk_overlap")

        st.session_state["cfg_chunk_size"] = chunk_size
        st.session_state["cfg_chunk_overlap"] = chunk_overlap

        p_status = pipeline.status if pipeline else {}
        ret_stat = p_status.get("retriever_status") or {}
        st.caption(
            f"Vector Backend: `{ret_stat.get('vector_backend', 'FAISS / NumPy')}` | "
            f"Embedding: `{ret_stat.get('embedding_model', config.embedding.model_name)}` | "
            f"Lexical: `BM25Okapi`"
        )

        if st.button("🔄 Re-index Documents with Updated Chunking", key="ms_reindex_btn"):
            pipe = pipeline or RAGPipeline(config=config)
            with st.spinner("Rebuilding FAISS and BM25 indexes..."):
                try:
                    stats = pipe.ingest_documents(
                        DOCUMENTS_DIR,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        index_dir=INDEXES_DIR,
                        persist_index=True,
                    )
                    st.session_state.ingestion_stats = stats
                    if stats.get("status") == "error":
                        st.error(stats.get("message", "Re-indexing failed."))
                    else:
                        st.session_state.pipeline = pipe
                        st.success(f"Re-indexed {stats.get('total_chunks', 0)} chunks cleanly.")
                except Exception as e:
                    st.error(sanitize_error_message(e))

    # 3. NLI Verification Settings
    with tab_nli:
        nli_cache = check_hf_model_cached(config.verification.nli_model)
        n1, n2, n3 = st.columns(3)
        with n1:
            st.metric("NLI Model", config.verification.nli_model.split("/")[-1])
        with n2:
            st.metric("Local Cache Status", "Cached" if nli_cache["cached"] else "Not Cached")
        with n3:
            st.metric("Device / Batch", f"{config.verification.device.upper()} / {config.verification.batch_size}")
        st.caption(f"Full model identifier: `{config.verification.nli_model}` — {nli_cache['detail']}")

        ent_thresh = st.slider("Entailment Threshold", 0.3, 0.95, float(st.session_state.get("cfg_entailment_threshold", config.verification.entailment_threshold)), 0.05, key="ms_ent_th")
        con_thresh = st.slider("Contradiction Threshold", 0.3, 0.95, float(st.session_state.get("cfg_contradiction_threshold", config.verification.contradiction_threshold)), 0.05, key="ms_con_th")
        allow_fb = st.checkbox(
            "Allow Heuristic Verification Fallback when NLI unavailable (explicitly tagged, NOT NLI)",
            value=bool(st.session_state.get("cfg_allow_nli_fallback", config.verification.allow_nli_fallback)),
            key="ms_allow_fb",
        )
        strategies = ["hybrid", "removal", "abstention", "regeneration", "re_retrieval"]
        curr_strat = st.session_state.get("cfg_strategy", config.correction.strategy)
        strategy = st.selectbox("Default Correction Strategy", strategies, index=strategies.index(curr_strat), key="ms_strategy")

        st.session_state["cfg_entailment_threshold"] = ent_thresh
        st.session_state["cfg_contradiction_threshold"] = con_thresh
        st.session_state["cfg_allow_nli_fallback"] = allow_fb
        st.session_state["cfg_strategy"] = strategy

    # 4. Internal Signals Settings (Phase 5)
    with tab_int:
        int_model = st.text_input(
            "Local Causal LM Model Identifier",
            value=st.session_state.get("cfg_internal_model", config.internal_signals.model_name),
            key="ms_int_model",
        )
        int_cache = check_hf_model_cached(int_model.strip())
        ic1, ic2, ic3 = st.columns(3)
        with ic1:
            st.metric("Local LM Cache Status", "Cached" if int_cache["cached"] else "Not Cached Offline")
        with ic2:
            st.metric("Device", config.internal_signals.device.upper())
        with ic3:
            st.metric("Max Sequence Length", config.internal_signals.max_length)
        st.caption(int_cache["detail"])

        int_en = st.checkbox("Enable Internal Signals During Queries", value=bool(st.session_state.get("cfg_enable_internal_signals", config.internal_signals.enabled)), key="ms_int_en")
        int_ppl = st.checkbox("Enable Perplexity Analysis", value=bool(st.session_state.get("cfg_enable_perplexity", config.internal_signals.enable_perplexity)), key="ms_int_ppl")
        int_ent = st.checkbox("Enable Token Entropy Analysis", value=bool(st.session_state.get("cfg_enable_entropy", config.internal_signals.enable_token_entropy)), key="ms_int_ent")
        int_hs = st.checkbox("Enable Hidden-State Analysis", value=bool(st.session_state.get("cfg_enable_hidden_states", config.internal_signals.enable_hidden_states)), key="ms_int_hs")
        int_attn = st.checkbox("Enable Attention Analysis (Exploratory, Disabled by Default)", value=bool(st.session_state.get("cfg_enable_attention", config.internal_signals.enable_attention_analysis)), key="ms_int_attn")

        st.session_state["cfg_internal_model"] = int_model.strip() or config.internal_signals.model_name
        st.session_state["cfg_enable_internal_signals"] = int_en
        st.session_state["cfg_enable_perplexity"] = int_ppl
        st.session_state["cfg_enable_entropy"] = int_ent
        st.session_state["cfg_enable_hidden_states"] = int_hs
        st.session_state["cfg_enable_attention"] = int_attn

    # 5. Risk Assessment & Experimental Layer C Settings
    with tab_risk:
        risk_en = st.checkbox(
            "Enable Supplementary Layer B Risk Assessment (Heuristic Aggregator)",
            value=bool(st.session_state.get("cfg_enable_risk", config.risk.enabled)),
            key="ms_risk_en",
        )
        st.session_state["cfg_enable_risk"] = risk_en
        exp_ml_en = st.checkbox(
            "Enable Experimental Layer C ML Classifier & Calibration (Disabled by Default in Production)",
            value=bool(st.session_state.get("cfg_enable_experimental_ml", config.risk.experimental_ml_enabled)),
            key="ms_exp_ml_en",
        )
        st.session_state["cfg_enable_experimental_ml"] = exp_ml_en
        st.caption(f"**Feature Schema Version:** `{FEATURE_SCHEMA_VERSION}`")

        model_path_in = st.text_input(
            "Saved Meta-Classifier Path (optional `.pkl` or artifact dir)",
            value=str(st.session_state.get("cfg_risk_model_path") or config.risk.model_path or ""),
            placeholder="Leave empty for transparent heuristic baseline",
            key="ms_risk_model_path",
        ) or ""
        cal_path_in = st.text_input(
            "Saved Calibrator Path (optional `.pkl` or artifact dir)",
            value=str(st.session_state.get("cfg_risk_calibrator_path") or config.risk.calibrator_path or ""),
            placeholder="Leave empty when calibration is not fitted",
            key="ms_risk_cal_path",
        ) or ""

        ok_m, msg_m = _validate_risk_artifact_path(model_path_in, "model")
        ok_c, msg_c = _validate_risk_artifact_path(cal_path_in, "calibrator")

        if ok_m:
            st.session_state["cfg_risk_model_path"] = model_path_in.strip() or None
            st.info(f"Meta-Classifier Status: {msg_m}")
        else:
            st.error(f"Meta-Classifier Validation Failed: {msg_m}")

        if ok_c:
            st.session_state["cfg_risk_calibrator_path"] = cal_path_in.strip() or None
            st.info(f"Calibrator Status: {msg_c}")
        else:
            st.error(f"Calibrator Validation Failed: {msg_c}")

    # 6. Production System Health & Diagnostics
    with tab_health:
        from config.health import check_system_health
        health = check_system_health(pipeline=pipeline)
        st.metric("Overall Platform Status", str(health.get("overall_status", "unknown")).upper())
        h1, h2, h3 = st.columns(3)
        with h1:
            st.metric("Database Status", str((health.get("database") or {}).get("status", "unknown")).upper())
        with h2:
            st.metric("Indexed Chunks", (health.get("retrieval") or {}).get("indexed_chunks", 0))
        with h3:
            ram_val = (health.get("resources") or {}).get("available_ram_gb")
            st.metric("Available RAM", f"{ram_val} GB" if ram_val is not None else "N/A")
        st.json(health)
