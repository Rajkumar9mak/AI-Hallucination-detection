"""Mission Control (Dashboard) — project overview, live metrics, breathing loader, workflow topology, quick actions, and integrated benchmarks."""

import streamlit as st  # type: ignore
import pandas as pd
import plotly.express as px  # type: ignore
from config.settings import get_config, DOCUMENTS_DIR
from ui.components import render_breathing_loader
from ui.conversation_store import ConversationStore
from ui.styles import clean_html
from evaluation.benchmark_runner import run_fever_benchmark, run_ragtruth_benchmark


def render():
    pipeline = st.session_state.get("pipeline")
    stats = st.session_state.get("ingestion_stats")
    store = ConversationStore()

    if st.session_state.get("startup_ingestion_error"):
        st.error(f"Startup document indexing error: {st.session_state['startup_ingestion_error']}")
    for warn in st.session_state.get("startup_ingestion_warnings", []):
        st.warning(warn)

    # -------------------------------------------------------------------------
    # Hero Banner with 3D Breathing Particle Sphere
    # -------------------------------------------------------------------------
    hero_col_text, hero_col_anim = st.columns([1.8, 1.1])

    with hero_col_text:
        st.markdown(clean_html("""
        <div class="brand-hero" style="height: 100%; display: flex; flex-direction: column; justify-content: center; margin-bottom: 0;">
            <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 8px;">
                <span class="status-badge status-online">
                    <span class="pulse-dot"></span> Live Pipeline Active
                </span>
                <span style="font-size: 11.5px; font-weight: 700; color: #E63932; background: rgba(230, 57, 50, 0.15); border: 1px solid rgba(230, 57, 50, 0.35); padding: 3px 8px; border-radius: 6px;">
                    CLAIM-LEVEL VERIFICATION
                </span>
            </div>
            <div class="brand-title">ClaimGuard AI</div>
            <div class="brand-subtitle" style="margin-bottom: 14px;">
                Autonomous framework for detecting and reducing hallucinations in Retrieval-Augmented Generation through atomic claim decomposition, natural language inference, and evidence-constrained mitigation.
            </div>
            <div style="display: flex; gap: 14px; flex-wrap: wrap;">
                <div style="font-size: 12.5px; color: #A1A1AA;">
                    ⚡ <b style="color: #FFFFFF;">Retrieval:</b> BM25 + FAISS (RRF)
                </div>
                <div style="font-size: 12.5px; color: #A1A1AA;">
                    🛡️ <b style="color: #FFFFFF;">Verifier:</b> NLI Cross-Encoder
                </div>
                <div style="font-size: 12.5px; color: #A1A1AA;">
                    🎯 <b style="color: #FFFFFF;">Correction:</b> Self-Healing Loop
                </div>
            </div>
        </div>
        """), unsafe_allow_html=True)

    with hero_col_anim:
        render_breathing_loader(
            width=280,
            height=230,
            sphere_size=82.0,
            breathing_speed=1.25,
            rotation_speed=0.30,
            dot_size=4.5,
            primary_color="#E63932",
            secondary_color="#FFFFFF",
        )

    st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # Key Metrics (Real data only)
    # -------------------------------------------------------------------------
    col1, col2, col3, col4 = st.columns(4)

    doc_files = [f for f in DOCUMENTS_DIR.iterdir() if f.is_file()] if DOCUMENTS_DIR.exists() else []
    total_docs = len(doc_files)
    total_chunks = len(pipeline.chunks) if pipeline and pipeline.is_ready else 0

    total_convs = store.count_conversations()
    claim_stats = store.aggregate_claim_stats()
    total_verified = claim_stats["total_claims_verified"]
    supp = claim_stats["supported"]
    contra = claim_stats["contradicted"]
    insuf = claim_stats["insufficient"]

    with col1:
        st.markdown(clean_html(f"""
        <div class="metric-card">
            <div class="metric-label">Knowledge Base</div>
            <div class="metric-value">{total_chunks} <span style="font-size: 15px; color: #A1A1AA; font-weight: 500;">chunks</span></div>
            <div class="metric-sub" style="color: #55C991;">{total_docs} document(s) indexed</div>
        </div>
        """), unsafe_allow_html=True)

    with col2:
        st.markdown(clean_html(f"""
        <div class="metric-card">
            <div class="metric-label">Conversations</div>
            <div class="metric-value">{total_convs} <span style="font-size: 15px; color: #A1A1AA; font-weight: 500;">chats</span></div>
            <div class="metric-sub" style="color: #A1A1AA;">SQLite persistent history</div>
        </div>
        """), unsafe_allow_html=True)

    with col3:
        st.markdown(clean_html(f"""
        <div class="metric-card">
            <div class="metric-label">Claims Verified</div>
            <div class="metric-value">{total_verified} <span style="font-size: 15px; color: #A1A1AA; font-weight: 500;">claims</span></div>
            <div class="metric-sub" style="color: #A1A1AA;">✅ {supp} | ❌ {contra} | ⚠️ {insuf}</div>
        </div>
        """), unsafe_allow_html=True)

    with col4:
        last_res = st.session_state.get("last_result")
        lat_val = f"{last_res.get('pipeline_latency_ms', 0):.0f}ms" if last_res else "N/A"
        st.markdown(clean_html(f"""
        <div class="metric-card">
            <div class="metric-label">Last Query Latency</div>
            <div class="metric-value" style="color: #FF554D;">{lat_val}</div>
            <div class="metric-sub" style="color: #A1A1AA;">End-to-end execution</div>
        </div>
        """), unsafe_allow_html=True)

    st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # Visual Workflow & Operational Labels
    # -------------------------------------------------------------------------
    st.subheader("⚡ End-to-End Claim-Level Workflow")
    col_flow, col_legend = st.columns([2.2, 1])

    with col_flow:
        st.markdown(clean_html("""
        <div style="background: #111114; border: 1px solid #303035; border-radius: 16px; padding: 20px; box-shadow: 0 4px 20px rgba(0,0,0,0.35);">
            <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; text-align: center;">
                <div class="workflow-card" style="border: 1px solid rgba(99, 102, 241, 0.45);">
                    <div style="font-size: 22px;">📚</div>
                    <div style="font-weight: 700; color: #FFFFFF; font-size: 13.5px; margin-top: 6px;">1. Ingestion</div>
                    <div style="font-size: 11px; color: #A1A1AA; margin-top: 4px;">PDF/DOCX Cleaning & Metadata Chunking</div>
                </div>
                <div class="workflow-card" style="border: 1px solid rgba(85, 201, 145, 0.45);">
                    <div style="font-size: 22px;">🔍</div>
                    <div style="font-weight: 700; color: #FFFFFF; font-size: 13.5px; margin-top: 6px;">2. Hybrid Search</div>
                    <div style="font-size: 11px; color: #A1A1AA; margin-top: 4px;">BM25 Lexical + FAISS Dense (RRF)</div>
                </div>
                <div class="workflow-card" style="border: 1px solid rgba(242, 185, 75, 0.45);">
                    <div style="font-size: 22px;">✂️</div>
                    <div style="font-weight: 700; color: #FFFFFF; font-size: 13.5px; margin-top: 6px;">3. Decomposition</div>
                    <div style="font-size: 11px; color: #A1A1AA; margin-top: 4px;">Atomic Claim Extraction & Normalization</div>
                </div>
                <div class="workflow-card" style="border: 1px solid rgba(230, 57, 50, 0.45);">
                    <div style="font-size: 22px;">🛡️</div>
                    <div style="font-weight: 700; color: #FFFFFF; font-size: 13.5px; margin-top: 6px;">4. Verification</div>
                    <div style="font-size: 11px; color: #A1A1AA; margin-top: 4px;">NLI Cross-Encoder & Mitigation Loop</div>
                </div>
            </div>
            <div style="margin-top: 14px; font-size: 13px; color: #A1A1AA; background: #171215; border: 1px solid #303035; padding: 12px 16px; border-radius: 10px;">
                💡 <b style="color: #FFFFFF;">Self-Healing Mitigation:</b> When claims are flagged as <i style="color: #F16B6B;">Contradicted</i> or <i style="color: #F2B94B;">Insufficient Evidence</i>, ClaimGuard triggers evidence-constrained regeneration or targeted re-retrieval to guarantee post-correction grounding.
            </div>
        </div>
        """), unsafe_allow_html=True)

    with col_legend:
        st.markdown(clean_html("""
        <div style="background: #111114; border: 1px solid #303035; border-radius: 16px; padding: 20px; box-shadow: 0 4px 20px rgba(0,0,0,0.35);">
            <div style="font-weight: 700; font-size: 14px; color: #FFFFFF; margin-bottom: 12px;">Operational Verdict Definitions</div>
            <div style="background: rgba(85, 201, 145, 0.08); border: 1px solid rgba(85, 201, 145, 0.35); border-radius: 10px; padding: 10px 12px; margin-bottom: 8px;">
                <span class="verdict-badge verdict-supported">✅ Supported</span>
                <div style="font-size: 12px; color: #A1A1AA; margin-top: 4px;">Evidence logically entails or adequately supports the claim.</div>
            </div>
            <div style="background: rgba(230, 57, 50, 0.08); border: 1px solid rgba(230, 57, 50, 0.35); border-radius: 10px; padding: 10px 12px; margin-bottom: 8px;">
                <span class="verdict-badge verdict-contradicted">❌ Contradicted</span>
                <div style="font-size: 12px; color: #A1A1AA; margin-top: 4px;">Evidence directly conflicts with the generated statement.</div>
            </div>
            <div style="background: rgba(242, 185, 75, 0.08); border: 1px solid rgba(242, 185, 75, 0.35); border-radius: 10px; padding: 10px 12px;">
                <span class="verdict-badge verdict-insufficient">⚠️ Insufficient Evidence</span>
                <div style="font-size: 12px; color: #A1A1AA; margin-top: 4px;">Evidence does not verify or refute. <b style="color: #FFFFFF;">Does not mean false.</b></div>
            </div>
        </div>
        """), unsafe_allow_html=True)

    st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # Quick Action Cards
    # -------------------------------------------------------------------------
    st.subheader("🚀 Quick Actions")
    qa1, qa2, qa3 = st.columns(3)

    with qa1:
        st.markdown(clean_html("""
        <div class="quick-action-card">
            <div>
                <div style="font-size: 26px; margin-bottom: 8px;">📁</div>
                <div style="font-weight: 700; font-size: 16px; color: #FFFFFF; margin-bottom: 6px;">Knowledge Hub</div>
                <div style="font-size: 13px; color: #A1A1AA; line-height: 1.5; margin-bottom: 14px;">
                    Upload PDF, DOCX, or text files, configure chunking parameters, and inspect indexed metadata chunks.
                </div>
            </div>
        </div>
        """), unsafe_allow_html=True)
        if st.button("Manage Documents", key="btn_qa_docs", use_container_width=True):
            st.session_state.current_page = "document_management"
            st.rerun()

    with qa2:
        st.markdown(clean_html("""
        <div class="quick-action-card">
            <div>
                <div style="font-size: 26px; margin-bottom: 8px;">❓</div>
                <div style="font-weight: 700; font-size: 16px; color: #FFFFFF; margin-bottom: 6px;">Query Studio</div>
                <div style="font-size: 13px; color: #A1A1AA; line-height: 1.5; margin-bottom: 14px;">
                    Execute conversational queries with BM25, Dense, or Hybrid retrieval and real-time claim verification.
                </div>
            </div>
        </div>
        """), unsafe_allow_html=True)
        if st.button("Start New Query", key="btn_qa_query", use_container_width=True, type="primary"):
            st.session_state.current_page = "chat"
            st.rerun()

    with qa3:
        st.markdown(clean_html("""
        <div class="quick-action-card">
            <div>
                <div style="font-size: 26px; margin-bottom: 8px;">📈</div>
                <div style="font-weight: 700; font-size: 16px; color: #FFFFFF; margin-bottom: 6px;">Benchmark Analytics</div>
                <div style="font-size: 13px; color: #A1A1AA; line-height: 1.5; margin-bottom: 14px;">
                    Empirically evaluate grounding rates across FEVER and RAGTruth standard hallucination benchmarks.
                </div>
            </div>
        </div>
        """), unsafe_allow_html=True)
        if st.button("View Benchmarks", key="btn_qa_bench", use_container_width=True):
            st.session_state.current_page = "research_dashboard"
            st.rerun()

    st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # Integrated Benchmark Analytics Lab
    # -------------------------------------------------------------------------
    st.subheader("📊 Empirical Benchmark Analytics")
    st.caption("Comparative evaluation across retrieval paradigms (BM25, Dense, Hybrid) and standard benchmarks (FEVER, RAGTruth).")

    tab_retrieval, tab_fever, tab_ragtruth = st.tabs([
        "⚡ Retrieval Paradigms",
        "🧪 FEVER Benchmark (Claim Verification)",
        "🔍 RAGTruth Benchmark (Hallucination Detection)",
    ])

    with tab_retrieval:
        _render_retrieval_benchmark()

    with tab_fever:
        _render_fever_benchmark()

    with tab_ragtruth:
        _render_ragtruth_benchmark()


def _render_retrieval_benchmark():
    history = st.session_state.get("experiment_history", [])
    if not history:
        st.info(
            "No live query runs have been recorded in this session yet. "
            "Ask questions in AI Chat across BM25, Dense, and Hybrid retrieval to compare real runs here."
        )
        return

    rows = []
    for i, res in enumerate(history):
        cfg = res.get("pipeline_config", {})
        init_verif = res.get("verification", {}).get("summary", {})
        final_verif = (res.get("final_verification") or {}).get("summary", {})
        comp = res.get("correction_comparison") or {}
        gr = init_verif.get("grounding_rate", 0.0) * 100
        f_gr = final_verif.get("grounding_rate", 0.0) * 100 if final_verif else gr
        rows.append({
            "Run #": i + 1,
            "Query": res.get("query", "")[:45] + ("..." if len(res.get("query", "")) > 45 else ""),
            "Method": cfg.get("retrieval_method", "hybrid"),
            "Top-K": cfg.get("top_k", 5),
            "Chunking": f"{cfg.get('chunk_size', '?')}/{cfg.get('chunk_overlap', '?')}",
            "Generator": cfg.get("llm_model", "?"),
            "Verifier": cfg.get("nli_model", "?"),
            "Claims": init_verif.get("total_claims", 0),
            "Supported": init_verif.get("supported", 0),
            "Contradicted": init_verif.get("contradicted", 0),
            "Insufficient": init_verif.get("insufficient", 0),
            "Error": init_verif.get("unverified_error", 0),
            "Init Grounding (%)": round(gr, 1),
            "Final Grounding (%)": round(f_gr, 1),
            "Correction Outcome": comp.get("outcome", "n/a"),
            "Latency (ms)": round(res.get("pipeline_latency_ms", 0), 1),
        })

    df = pd.DataFrame(rows)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Total Recorded Runs", len(df))
    with c2:
        st.metric("Avg Initial Grounding", f"{df['Init Grounding (%)'].mean():.1f}%")
    with c3:
        st.metric("Average Latency", f"{df['Latency (ms)'].mean():.0f} ms")

    # Plotly Charts with dark theme
    col_ch1, col_ch2 = st.columns(2)
    with col_ch1:
        fig_gr = px.bar(
            df,
            x="Method",
            y="Init Grounding (%)",
            color="Method",
            title="Initial Grounding Rate by Retrieval Paradigm",
            color_discrete_map={"hybrid": "#FF554D", "dense": "#55C991", "bm25": "#F2B94B"},
            text_auto=".1f",
            template="plotly_dark",
        )
        fig_gr.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            yaxis_range=[0, 105],
            showlegend=False,
            font=dict(color="#A1A1AA"),
        )
        st.plotly_chart(fig_gr, use_container_width=True)

    with col_ch2:
        fig_lat = px.bar(
            df,
            x="Method",
            y="Latency (ms)",
            color="Method",
            title="Pipeline Latency by Retrieval Paradigm (ms)",
            color_discrete_map={"hybrid": "#FF554D", "dense": "#55C991", "bm25": "#F2B94B"},
            text_auto=".0f",
            template="plotly_dark",
        )
        fig_lat.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            font=dict(color="#A1A1AA"),
        )
        st.plotly_chart(fig_lat, use_container_width=True)

    st.dataframe(df, use_container_width=True, hide_index=True)


def _render_fever_benchmark():
    config = get_config()
    st.markdown(clean_html("""
    <div style="background: #111114; border: 1px solid #303035; border-radius: 16px; padding: 18px 20px; margin-bottom: 16px;">
        <div style="font-weight: 700; font-size: 15px; color: #FFFFFF;">🧪 FEVER (Fact Extraction and VERification) Benchmark</div>
        <div style="font-size: 13px; color: #A1A1AA; margin-top: 6px; line-height: 1.5;">
            Evaluates the claim verifier on labeled claim-evidence pairs across <b style="color: #55C991;">Supported</b> (SUPPORTS), <b style="color: #F16B6B;">Contradicted</b> (REFUTES), and <b style="color: #F2B94B;">Insufficient Evidence</b> (NOT ENOUGH INFO).
        </div>
    </div>
    """), unsafe_allow_html=True)

    allow_fb_fever = st.checkbox(
        "Allow heuristic lexical fallback if NLI Cross-Encoder is unavailable (labeled explicitly, not NLI)",
        value=bool(st.session_state.get("cfg_allow_nli_fallback", config.verification.allow_nli_fallback)),
        key="fever_allow_fb_chk",
    )

    if st.button("🚀 Run FEVER Benchmark", type="primary", key="btn_fever_mc"):
        with st.spinner("Running FEVER verification benchmark..."):
            st.session_state.fever_results = run_fever_benchmark(
                nli_model_name=config.verification.nli_model,
                nli_device=config.verification.device,
                entailment_threshold=float(st.session_state.get("cfg_entailment_threshold", config.verification.entailment_threshold)),
                contradiction_threshold=float(st.session_state.get("cfg_contradiction_threshold", config.verification.contradiction_threshold)),
                allow_fallback=allow_fb_fever,
            )

    fever_res = st.session_state.get("fever_results")
    if not fever_res:
        st.info("Click 'Run FEVER Benchmark' above to evaluate the verifier against the local FEVER subset.")
        return

    status = fever_res.get("status", "unknown")
    if status != "completed":
        st.error(
            f"FEVER Benchmark status: `{status}` — {fever_res.get('error', 'Benchmark failed.')} "
            f"(Requested verifier: `{fever_res.get('verifier_requested')}`, Used: `{fever_res.get('verifier_used')}`)"
        )
        return

    if fever_res.get("is_fallback"):
        st.warning(
            f"Verifier Notice: `{fever_res.get('verifier_used')}` (Heuristic Fallback) was used instead of "
            f"`{fever_res.get('verifier_requested')}`. Results do NOT measure NLI cross-encoder accuracy."
        )

    st.caption(
        f"Dataset: `{fever_res.get('dataset')}` ({fever_res.get('dataset_version')}) • "
        f"Samples: {fever_res.get('total_samples')} • Verifier: `{fever_res.get('verifier_used')}` • "
        f"Thresholds: {fever_res.get('thresholds')} • Timestamp: {fever_res.get('timestamp')}"
    )

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        st.metric("FEVER Accuracy", f"{fever_res['accuracy']*100:.1f}%")
    with f2:
        st.metric("Macro Precision", f"{fever_res['macro_precision']*100:.1f}%")
    with f3:
        st.metric("Macro Recall", f"{fever_res['macro_recall']*100:.1f}%")
    with f4:
        st.metric("Macro F1 Score", f"{fever_res['macro_f1']*100:.1f}%")

    cm_col, table_col = st.columns([1.5, 2.5])
    with cm_col:
        labels = fever_res["labels_order"]
        cm_data = [[fever_res["confusion_matrix"][actual][pred] for pred in labels] for actual in labels]
        fig_cm = px.imshow(
            cm_data,
            x=labels,
            y=labels,
            color_continuous_scale="Viridis",
            text_auto=True,
            template="plotly_dark",
            labels=dict(x="Predicted Verdict", y="Actual Ground Truth", color="Count"),
        )
        fig_cm.update_layout(
            height=320,
            margin=dict(l=20, r=20, t=30, b=20),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#A1A1AA"),
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with table_col:
        per_class = fever_res["per_class_metrics"]
        pc_rows = []
        for label, m in per_class.items():
            pc_rows.append({
                "Operational Class": label,
                "Precision (%)": round(m["precision"] * 100, 1),
                "Recall (%)": round(m["recall"] * 100, 1),
                "F1 Score (%)": round(m["f1"] * 100, 1),
                "TP": m["tp"],
                "FP": m["fp"],
                "FN": m["fn"],
            })
        st.dataframe(pd.DataFrame(pc_rows), use_container_width=True, hide_index=True)


def _render_ragtruth_benchmark():
    config = get_config()
    st.markdown(clean_html("""
    <div style="background: #111114; border: 1px solid #303035; border-radius: 16px; padding: 18px 20px; margin-bottom: 16px;">
        <div style="font-weight: 700; font-size: 15px; color: #FFFFFF;">🔍 RAGTruth Benchmark (RAG Hallucination Detection)</div>
        <div style="font-size: 13px; color: #A1A1AA; margin-top: 6px; line-height: 1.5;">
            Evaluates claim extraction + verification on RAGTruth responses against <code>source_context</code> while keeping <b>Contradicted</b> and <b>Insufficient Evidence</b> strictly distinct.
        </div>
    </div>
    """), unsafe_allow_html=True)

    c_rule, c_fb = st.columns([1.4, 1.6])
    with c_rule:
        hallu_rule = st.selectbox(
            "Response-Level Aggregation Policy",
            ["contradicted_only", "contradicted_or_insufficient"],
            index=0,
            help=(
                "'contradicted_only': flags hallucination only when a claim conflicts with context. "
                "'contradicted_or_insufficient': treats non-entailed claims as ungrounded relative to RAGTruth's closed source_context."
            ),
            key="ragtruth_rule_select",
        )
    with c_fb:
        allow_fb_rag = st.checkbox(
            "Allow heuristic fallback if NLI Cross-Encoder is unavailable (NOT NLI)",
            value=bool(st.session_state.get("cfg_allow_nli_fallback", config.verification.allow_nli_fallback)),
            key="ragtruth_allow_fb_chk",
        )

    if st.button("🚀 Run RAGTruth Benchmark", type="primary", key="btn_ragtruth_mc"):
        with st.spinner("Extracting claims and verifying against RAGTruth source context..."):
            st.session_state.ragtruth_results = run_ragtruth_benchmark(
                nli_model_name=config.verification.nli_model,
                nli_device=config.verification.device,
                entailment_threshold=float(st.session_state.get("cfg_entailment_threshold", config.verification.entailment_threshold)),
                contradiction_threshold=float(st.session_state.get("cfg_contradiction_threshold", config.verification.contradiction_threshold)),
                allow_fallback=allow_fb_rag,
                hallucination_rule=hallu_rule,
            )

    rag_res = st.session_state.get("ragtruth_results")
    if not rag_res:
        st.info("Click 'Run RAGTruth Benchmark' above to evaluate hallucination detection on the local RAGTruth subset.")
        return

    status = rag_res.get("status", "unknown")
    if status != "completed":
        st.error(
            f"RAGTruth Benchmark status: `{status}` — {rag_res.get('error', 'Benchmark failed.')} "
            f"(Requested verifier: `{rag_res.get('verifier_requested')}`, Used: `{rag_res.get('verifier_used')}`)"
        )
        return

    if rag_res.get("is_fallback"):
        st.warning(
            f"Verifier Notice: `{rag_res.get('verifier_used')}` (Heuristic Fallback) was used instead of "
            f"`{rag_res.get('verifier_requested')}`. Results do NOT measure NLI cross-encoder detection."
        )

    st.caption(
        f"Dataset: `{rag_res.get('dataset')}` ({rag_res.get('dataset_version')}) • "
        f"Samples: {rag_res.get('total_samples')} • Claims: {rag_res.get('total_claims_evaluated')} • "
        f"Verifier: `{rag_res.get('verifier_used')}` • Policy: `{rag_res.get('hallucination_rule')}` • "
        f"Timestamp: {rag_res.get('timestamp')}"
    )
    st.info(f"Aggregation Policy Justification: {rag_res.get('aggregation_justification', '')}")

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        st.metric("Detection Accuracy", f"{rag_res['detection_accuracy']*100:.1f}%")
    with r2:
        st.metric("Detection Precision", f"{rag_res['detection_precision']*100:.1f}%")
    with r3:
        st.metric("Detection Recall", f"{rag_res['detection_recall']*100:.1f}%")
    with r4:
        st.metric("Detection F1 Score", f"{rag_res['detection_f1']*100:.1f}%")

    # Keep Contradicted vs Insufficient Evidence strictly distinct
    st.markdown("**Claim-Level Verdict Breakdown (Contradicted vs Insufficient Evidence Kept Distinct)**")
    b1, b2, b3 = st.columns(3)
    with b1:
        st.metric("Supported Claims Rate", f"{rag_res.get('aggregate_grounding_rate', 0)*100:.1f}%")
    with b2:
        st.metric("Contradicted Claims Rate", f"{rag_res.get('aggregate_contradiction_rate', 0)*100:.1f}%")
    with b3:
        st.metric("Insufficient Evidence Rate", f"{rag_res.get('aggregate_insufficient_rate', 0)*100:.1f}%")

    policies = rag_res.get("policy_comparison", {})
    if policies:
        st.markdown("**Policy Comparison (Contradicted-Only vs Contradicted-or-Insufficient)**")
        p_rows = []
        for pname, pm in policies.items():
            p_rows.append({
                "Aggregation Policy": pname,
                "Accuracy (%)": round(pm["accuracy"] * 100, 1),
                "Precision (%)": round(pm["precision"] * 100, 1),
                "Recall (%)": round(pm["recall"] * 100, 1),
                "F1 (%)": round(pm["f1"] * 100, 1),
            })
        st.dataframe(pd.DataFrame(p_rows), use_container_width=True, hide_index=True)
