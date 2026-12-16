# ClaimGuard AI — Model & Scientific Limitations

1. **Uncertainty Does Not Establish Falsehood (Phase 5 & Phase 8.2 Empirical Finding):**
   - Token perplexity, Shannon entropy, and hidden-state statistics are computed by a lightweight local surrogate LM (`distilgpt2`, 82M params) rather than Gemini's internal logits.
   - In Phase 8.2 ablation studies (`phase8_2_20261216_170716_639179`), adding DistilGPT2 internal signals reduced Logistic Regression Macro-F1 on grounded **RAGTruth (`F - E = -0.0869`)** and **FAVA (`F - E = -0.0749`)**. They remain strictly optional diagnostic signals and never override Layer A evidence verdicts.
2. **Insufficient Evidence Is Not Contradiction:**
   - When NLI neutrality dominates or evidence passages omit a queried fact, claims receive `Insufficient Evidence` (or `Not Verifiable` for subjective statements), never `Contradicted`.
3. **Experimental ML Classifiers (Layer C):**
   - Logistic Regression, Random Forest, and Gradient Boosting meta-classifiers (`verification/risk/meta_classifier.py`) showed inconsistent cross-dataset transfer in Phase 8.2 (`RAGTruth -> FAVA Macro-F1 = 0.2347`, within-RAGTruth LogReg = `0.5379`). Therefore Layer C is **disabled by default** in production (`ENABLE_EXPERIMENTAL_ML=false`).
   - Whenever Platt scaling is trained on a small or noisy validation split, `require_positive_slope=True` rejects negative slopes to avoid inverting probability rankings.
4. **Reranker Offline Availability & Hardware Target:**
   - Designed cleanly for CPU-only execution (`16 GB` RAM). Sequential model unloading keeps NLI (`~440M` params DeBERTa) and DistilGPT2 from occupying RAM concurrently.
   - Cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) is disabled by default and gracefully degrades if weights are uncached offline.
5. **FEVER Wikipedia Corpus Constraint:**
   - Full `9,999`-row FEVER retrieval requires downloading the ~`1.71 GB` compressed (~`5+ GB` uncompressed) Wikipedia dump; on memory-constrained hosts ClaimGuard verifies against uploaded user documents and reports inline FEVER diagnostic checks honestly without fabricating passages.
