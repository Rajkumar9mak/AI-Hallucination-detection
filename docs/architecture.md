# Project Architecture
## Claim-Level Hallucination Detection and Reduction in RAG Systems

## 1. Architecture Summary
The application follows a modular RAG pipeline with an additional claim-level verification and correction loop.

```text
                 ┌──────────────────────┐
                 │   Streamlit UI       │
                 │ Upload / Query /     │
                 │ Results / Experiments│
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
                 │ Application /       │
                 │ Pipeline Controller │
                 └──────────┬───────────┘
                            │
       ┌────────────────────▼────────────────────┐
       │             Document Ingestion          │
       │ Parse → Clean → Chunk → Metadata        │
       └────────────────────┬────────────────────┘
                            │
             ┌──────────────┴──────────────┐
             │                             │
    ┌────────▼────────┐           ┌────────▼────────┐
    │ Embedding Model │           │ BM25 Index      │
    │ Sentence        │           │ Lexical Search  │
    │ Transformers    │           └────────┬────────┘
    └────────┬────────┘                    │
             │                             │
    ┌────────▼────────┐                    │
    │ FAISS Vector    │                    │
    │ Index           │                    │
    └────────┬────────┘                    │
             └──────────────┬──────────────┘
                            │
                 ┌──────────▼───────────┐
                 │ Retrieval Selector   │
                 │ Dense / BM25 / Hybrid│
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
                 │ Context + LLM       │
                 │ Initial Answer      │
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
                 │ Atomic Claim         │
                 │ Extraction           │
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
                 │ Claim Verification   │
                 │ NLI / optional LLM   │
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
                 │ Verdict + Evidence   │
                 │ Supported /          │
                 │ Contradicted /       │
                 │ Insufficient Evidence│
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
                 │ Correction Engine   │
                 │ Re-retrieve /        │
                 │ Regenerate / Remove /│
                 │ Abstain              │
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
                 │ Final Verification   │
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
                 │ Final Answer +       │
                 │ Claim Evidence Report│
                 └──────────────────────┘
```

## 2. Main Components

### 2.1 User Interface
**Technology:** Streamlit  
Responsibilities:
- Document upload/selection.
- Query input and retrieval configuration.
- Display initial and corrected answers.
- Display claim verdicts and evidence.
- Display experiment metrics and comparisons.

### 2.2 Document Ingestion
Responsibilities:
- Read supported document formats.
- Extract text and preserve source/page metadata.
- Clean extracted text without removing meaningful content.
- Split text into chunks.
- Store chunk identifiers and metadata.

Chunk size and overlap must remain configurable because they are experimental variables.

### 2.3 Embedding and Indexing
**Technology:** Sentence Transformers + FAISS  
- Generate dense vectors for each chunk.
- Build a FAISS index for similarity search.
- Maintain a mapping from vector IDs to original chunks and metadata.

### 2.4 Lexical Retrieval
**Technology:** BM25 implementation  
- Tokenize and index document chunks.
- Rank chunks using lexical relevance.
- Return chunk text, source metadata, and scores.

### 2.5 Hybrid Retrieval
Combine lexical and dense retrieval signals. The fusion method and parameters must be recorded in experiment configuration. Use the same query set and evaluation protocol for fair comparison.

### 2.6 Answer Generation
A configurable LLM receives the user query and selected evidence. The prompt must instruct the model to use the supplied evidence and avoid inventing unsupported details.

### 2.7 Claim Extraction
Convert the initial answer into atomic factual claims. Keep extraction behavior documented and consistent across experiments because changing the claim set affects measured faithfulness.

### 2.8 Claim Verification
Input:
- One atomic claim.
- Relevant retrieved evidence.

The NLI model estimates entailment, contradiction, or neutrality. An optional LLM verifier may provide a complementary assessment. The system maps the assessment to:
- Supported
- Contradicted
- Insufficient Evidence

The verifier must be evaluated on labelled data; neither NLI nor an LLM judge should be assumed perfectly reliable.

### 2.9 Correction Engine
For Contradicted or Insufficient Evidence claims, configurable actions include:
1. Targeted re-retrieval (`correction/re_retrieval.py`) — retrieves additional claim-focused chunks and annotates `retrieved_via: "re_retrieval"`.
2. Targeted claim replacement (`correction/regeneration.py`) — replaces individual problematic spans while preserving unaffected Supported claims; falls back to evidence-constrained regeneration only when needed.
3. Removal of unsupported/contradicted claims using exact span/substring splicing.
4. Abstention when adequate evidence remains unavailable.

Correction merges initial and re-retrieved chunks into a deduplicated `evidence_used` pool so final verification sees every piece of evidence used to produce the corrected answer. Correction never fabricates claims without evidence.

### 2.10 Final Verification
Run claim extraction and verification again on the corrected answer against the complete `evidence_used` pool (for all correction strategies, including regeneration and abstention). Compare before/after results via `compare_before_after()` to classify the verified outcome (`improved`, `unchanged`, `regressed`, `abstained`, or `verification_error`) rather than assuming action execution implies improvement.

### 2.11 Evaluation and Experiment Tracking
Record:
- Dataset name, dataset version (`sha256` digest), label mapping, and evaluation timestamp.
- Retrieval strategy, Top-K, hybrid alpha, and corpus hash.
- Actual chunk size and overlap used during ingestion.
- Requested and actual embedding, generator, and verifier model identifiers (plus fallback flags).
- Entailment/contradiction thresholds and RAGTruth aggregation policy (`contradicted_only` vs `contradicted_or_insufficient`).
- Retrieval, grounding, contradiction, insufficient-evidence, error counts, latency, and token/cost metadata.

Persisted indexes (`data/indexes/manifest.json`) store `corpus_hash`, `chunk_size`, `chunk_overlap`, and embedding model/fallback metadata and are reused only when all inputs match.

## 3. Suggested Module Boundaries
```text
project/
├── app.py                       # Streamlit entry point
├── config/
│   └── settings.py              # Model and experiment configuration
├── ingestion/
│   ├── loaders.py               # Document parsing
│   ├── cleaning.py              # Text cleaning
│   └── chunking.py              # Chunk creation + metadata
├── retrieval/
│   ├── embeddings.py             # Sentence Transformer wrapper
│   ├── faiss_store.py            # Dense index
│   ├── bm25_store.py             # BM25 index
│   ├── hybrid.py                 # Fusion/ranking
│   └── search.py                 # Retrieval interface
├── generation/
│   └── answer_generator.py       # Initial answer generation
├── verification/
│   ├── claim_extractor.py        # Atomic claim extraction
│   ├── nli_verifier.py           # NLI inference
│   └── verdict_mapper.py         # Operational verdict mapping
├── correction/
│   ├── re_retrieval.py           # Targeted retrieval
│   ├── regeneration.py           # Evidence-constrained regeneration
│   └── correction_pipeline.py    # Remove / abstain / regenerate
├── evaluation/
│   ├── retrieval_metrics.py
│   ├── claim_metrics.py
│   ├── rag_evaluation.py
│   └── experiment_tracker.py
├── data/
│   ├── documents/
│   ├── indexes/
│   └── results/
├── tests/
└── requirements.txt
```
This is a proposed logical structure; adapt it to the existing repository rather than duplicating existing modules.

## 4. Key Data Contracts

### Document Chunk
```json
{
  "chunk_id": "string",
  "document_id": "string",
  "source_name": "string",
  "page_number": 1,
  "text": "chunk content",
  "metadata": {}
}
```

### Claim Verification Result
```json
{
  "claim_id": "claim_001",
  "claim_text": "atomic factual claim",
  "span_start": 0,
  "span_end": 22,
  "matched_text": "atomic factual claim",
  "verdict": "Supported | Contradicted | Insufficient Evidence",
  "evidence": [
    {
      "chunk_id": "string",
      "source_name": "string",
      "page_number": 1,
      "retrieved_via": "initial | re_retrieval",
      "text": "evidence excerpt"
    }
  ],
  "verifier": "actual verifier used (or nli_load_error)",
  "verifier_requested": "configured verifier identifier",
  "is_fallback": false,
  "verification_status": "verified | fallback | error",
  "unverified": false,
  "error": null,
  "confidence": null
}
```
Confidence is populated only when a real NLI verifier produces a score for a `Supported` or `Contradicted` claim; fallback or error results leave `confidence` as `null`.

### Response-Level Aggregation Rule
`compute_overall_verification_status()` evaluates in priority order:
1. Any verifier error (`verification_status == "error"` or `unverified == true`) → `Verification Incomplete (Error)`.
2. Zero extracted claims → `Abstained (No Verified Claims)` or `No Verifiable Claims`.
3. Any `Contradicted` claim → `Contains Contradicted Claims`.
4. Mixed `Supported` + `Insufficient Evidence` → `Partially Supported (Mixed)`.
5. All `Insufficient Evidence` → `Insufficient Evidence` (explicitly noting this does not mean false).
6. All `Supported` → `All Claims Supported` (or `Supported (Heuristic Fallback — Not NLI)` if fallback was active).

### Experiment Record
```json
{
  "experiment_id": "string",
  "retrieval_method": "bm25 | dense | hybrid",
  "top_k": 5,
  "chunk_size": null,
  "chunk_overlap": null,
  "embedding_model": "string",
  "verifier_model": "string",
  "correction_strategy": "string",
  "metrics": {},
  "latency_ms": null,
  "inference_cost": null
}
```

## 5. Failure Handling
- No documents indexed: request ingestion or corpus selection.
- No relevant chunks: state that evidence was not found; do not fabricate an answer.
- Parsing failure: report the affected file and continue only where safe.
- Model/API failure: show a clear error and do not label an unverified claim as Supported.
- No evidence after re-retrieval: remove the claim or abstain according to configuration.
- Final verification failure: clearly mark the answer as not fully verified.

## 6. Architecture Decisions and Constraints
- FAISS is the dense vector search component specified by the project synopsis.
- BM25 is the lexical baseline.
- Hybrid retrieval combines lexical and semantic signals.
- Streamlit is the demonstration UI.
- Sentence Transformers provides embeddings.
- NLI and optional LLM verification are complementary approaches to evaluate.
- LangChain and LlamaIndex are optional integrations, not mandatory dependencies.
- RAGAs can be used as supplementary evaluation, not as a replacement for claim-level ground truth.

## 7. Final Production Three-Layer Architecture (Phase 9)

```mermaid
flowchart TD
    UI[Streamlit 9-Page UI / FastAPI Health API] --> Pipe[RAGPipeline Orchestrator]
    Pipe --> Ingest[Document Ingestion + Magic-Byte Validation + Structure-Aware Chunking]
    Ingest --> DB[(SQLite WAL Store + Document Metadata)]
    Ingest --> Index[Dense FAISS Default / BM25 / Hybrid RRF Index]

    subgraph Layer_A["Layer A: Evidence-Based Verification Backbone (Authoritative)"]
        Ret["Retrieval Engine (Dense Default / Hybrid / BM25)"]
        Gen["Answer Generation (Gemini / Extractive Fallback)"]
        Ext["Atomic Claim Extraction (with Spans)"]
        NLI["Batched DeBERTa NLI + Numerical/Entity/Semantic Consistency"]
        Agg["5-Level Claim & Response Aggregation (Preserves Contradicted vs Insufficient)"]
        Corr["Targeted Correction + Complete Evidence Final Re-Verification"]
        Ret --> Gen --> Ext --> NLI --> Agg --> Corr
    end

    subgraph Layer_B["Layer B: Supplementary Risk & Uncertainty (Non-Authoritative)"]
        Heur["Transparent Heuristic Risk Score"]
        IntSig["Optional DistilGPT2 Surrogate Signals (Perplexity / Entropy / Hidden States)"]
    end

    subgraph Layer_C["Layer C: Experimental ML Analysis (Disabled by Default)"]
        ML["LogReg / RF / GB Meta-Classifiers (Schema Validated)"]
        Cal["Platt Scaling (require_positive_slope=True) / Isotonic"]
        ML --> Cal
    end

    Index --> Layer_A
    Layer_A --> Layer_B
    Layer_B --> Layer_C
    Layer_A --> Out[Four-Signal Separated Output & Sanitized JSON/CSV/MD/PDF Exports]
    Layer_B -.->|Advisory Only| Out
    Layer_C -.->|Experimental Only| Out
```

- **Strict Layer Separation:** Layer B and Layer C **never** overwrite Layer A operational verdicts (`Supported`, `Contradicted`, `Partially Supported`, `Insufficient Evidence`, `Not Verifiable`). Layer C remains gated behind `ENABLE_EXPERIMENTAL_ML=false` in production unless explicitly enabled with schema-verified artifacts.
