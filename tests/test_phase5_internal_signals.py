"""Comprehensive Phase 5 tests: Model-internal signal analysis
(perplexity, token entropy, hidden states, optional attention, CPU model manager,
independent error isolation, claim-level mapping, and pipeline preservation)."""

import math
from pathlib import Path
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from config.settings import Verdict
from pipeline import RAGPipeline
from verification import nli_verifier
from verification.claim_extractor import extract_claims
from verification.internal_signals import analyzer
from verification.internal_signals.attention_analysis import analyze_attention_statistics
from verification.internal_signals.entropy import (
    compute_entropy_from_logits,
    map_entropy_to_claims,
)
from verification.internal_signals.hidden_states import (
    analyze_hidden_state_anomalies,
    calculate_hidden_state_statistics,
)
from verification.internal_signals.model_manager import InternalSignalModelManager, get_model_manager
from verification.internal_signals.perplexity import (
    compute_perplexity_from_logits,
    map_token_metrics_to_claims,
)


class _DummyFastTokenizer:
    """Deterministic character-offset tokenizer for testing claim mapping & truncation without Hub weights."""

    pad_token = "<pad>"
    eos_token = "<eos>"
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text, add_special_tokens=False):
        return [i + 2 for i, _ in enumerate(text.split())]

    def decode(self, ids):
        tid = ids[0]
        return f"tok_{tid}"

    def __call__(
        self,
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
        return_offsets_mapping=False,
    ):
        if isinstance(texts, str):
            texts = [texts]
        words = texts[0].split()
        # Map whitespace words deterministically onto their exact character spans
        spans = []
        cursor = 0
        raw = texts[0]
        ids = []
        for idx, w in enumerate(words[:max_length]):
            start = raw.find(w, cursor)
            end = start + len(w)
            cursor = end
            spans.append((start, end))
            ids.append(2 + (sum(ord(c) for c in w) % 50))

        input_ids = torch.tensor([ids], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        out = {"input_ids": input_ids, "attention_mask": attention_mask}
        if return_offsets_mapping:
            out["offset_mapping"] = torch.tensor([spans], dtype=torch.long)
        return out


def _build_tiny_gpt2(attn_impl="eager"):
    cfg = GPT2Config(
        vocab_size=64,
        n_positions=128,
        n_embd=32,
        n_layer=2,
        n_head=2,
        bos_token_id=1,
        eos_token_id=1,
    )
    model = GPT2LMHeadModel(cfg)
    model.set_attn_implementation(attn_impl)
    model.eval()
    return model


def test_perplexity_synthetic_logits_and_padding_mask():
    # Two valid transitions on sequence 0:
    # Step 0->1: logit[target=2] = 0 vs all others -> uniform over 4 => p=0.25 => NLL=log(4)
    logits = torch.zeros((1, 4, 4), dtype=torch.float32)
    # Give token id 2 higher logit at t=0 and t=1, leave t=2 as masked PAD token!
    logits[0, 0] = torch.tensor([0.0, 0.0, math.log(4.0), 0.0])  # V=[1,1,4,1] sum=7 => p(2)=4/7
    logits[0, 1] = torch.tensor([0.0, 0.0, 0.0, 0.0])            # uniform p=1/4 => NLL=log(4)
    logits[0, 2] = torch.tensor([100.0, -100.0, -100.0, -100.0])  # PAD step (should be ignored!)

    input_ids = torch.tensor([[1, 2, 3, 0]], dtype=torch.long)
    mask_valid_3 = torch.tensor([[1, 1, 1, 0]], dtype=torch.long)

    res = compute_perplexity_from_logits(logits, input_ids, mask_valid_3)
    assert res["status"] == "success"
    assert res["token_count"] == 2
    expected_nll = 0.5 * (-math.log(4.0 / 7.0) + math.log(4.0))
    assert res["mean_nll"] == pytest.approx(expected_nll, rel=1e-4)
    assert res["sequence_perplexity"] == pytest.approx(math.exp(expected_nll), rel=1e-3)


def test_entropy_synthetic_distributions_and_padding():
    # Uniform over K=4 vs peaked one-hot distribution
    logits = torch.zeros((1, 4, 4), dtype=torch.float32)
    logits[0, 0] = torch.tensor([0.0, 0.0, 0.0, 0.0])          # Uniform -> H = log(4)
    logits[0, 1] = torch.tensor([50.0, -50.0, -50.0, -50.0])   # Peaked  -> H ~= 0.0
    logits[0, 2] = torch.tensor([0.0, 0.0, 0.0, 0.0])          # Masked PAD target

    mask = torch.tensor([[1, 1, 1, 0]], dtype=torch.long)
    res = compute_entropy_from_logits(logits, attention_mask=mask)
    assert res["status"] == "success"
    assert res["token_count"] == 2
    expected_uniform = math.log(4.0)
    assert res["max_entropy"] == pytest.approx(expected_uniform, rel=1e-4)
    assert res["min_entropy"] == pytest.approx(0.0, abs=1e-5)
    assert res["mean_entropy"] == pytest.approx(0.5 * expected_uniform, rel=1e-4)


def test_empty_and_single_token_and_long_truncation(monkeypatch):
    # Empty text returns unavailable safely
    empty_res = analyzer.analyze_internal_signals("", enabled=True)
    assert empty_res["status"] == "unavailable"

    # Single token logits -> unavailable cleanly (no NaN / ZeroDivision)
    short_logits = torch.zeros((1, 1, 16))
    short_ids = torch.tensor([[2]])
    assert compute_perplexity_from_logits(short_logits, short_ids)["status"] == "unavailable"
    assert compute_entropy_from_logits(short_logits)["status"] == "unavailable"

    # Long text truncation
    tok = _DummyFastTokenizer()
    model = _build_tiny_gpt2("eager")
    mgr = InternalSignalModelManager()
    monkeypatch.setattr(
        mgr,
        "get_model_and_tokenizer",
        lambda **kw: (model, tok, {"status": "success", "device": "cpu", "model_name": "tiny-gpt2"}),
    )
    monkeypatch.setattr(analyzer, "get_model_manager", lambda: mgr)

    long_text = " ".join(["token"] * 120)
    long_res = analyzer.analyze_internal_signals(
        text=long_text,
        enabled=True,
        enable_perplexity=True,
        enable_entropy=True,
        max_length=32,
    )
    assert long_res["status"] == "success"
    assert long_res["truncated"] is True
    assert long_res["signals"]["perplexity"]["token_count"] == 31  # 32 tokens -> 31 transitions


def test_cpu_device_and_offline_unavailable_and_load_failure(monkeypatch):
    mgr = InternalSignalModelManager()
    # Force CPU fallback even if cuda requested on CPU host
    assert mgr._normalize_device("cuda:0") in ("cpu", "cuda:0")

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    model, tok, meta = mgr.get_model_and_tokenizer(model_name="nonexistent/uncached-tiny-model")
    assert model is None
    assert tok is None
    assert meta["status"] == "unavailable"
    assert "not cached locally" in meta["error"]

    # Explicit download error returns status='error' without crashing
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    import transformers
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("Simulated Hub failure")),
    )
    m2, t2, meta2 = mgr.get_model_and_tokenizer(
        model_name="broken/model",
        allow_download=True,
    )
    assert m2 is None and t2 is None
    assert meta2["status"] == "error"
    assert "Simulated Hub failure" in meta2["error"]


def test_hidden_states_and_attention_disabled_and_unsupported():
    model_sdpa = _build_tiny_gpt2("sdpa")
    model_eager = _build_tiny_gpt2("eager")
    x = torch.tensor([[1, 5, 6, 7, 8, 9]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 1, 1, 1]], dtype=torch.long)

    with torch.inference_mode():
        out_sdpa = model_sdpa(x, attention_mask=mask, output_hidden_states=True, output_attentions=True)
        out_eager = model_eager(x, attention_mask=mask, output_hidden_states=True, output_attentions=True)

    # Hidden states work on CPU
    hs_stats = calculate_hidden_state_statistics(out_sdpa.hidden_states, mask, layers=(-2, -1))
    assert hs_stats["status"] == "success"
    assert hs_stats["experimental"] is True
    assert len(hs_stats["layer_statistics"]) == 2
    hs_anom = analyze_hidden_state_anomalies(hs_stats, z_threshold=1.5)
    assert hs_anom["experimental"] is True
    assert hs_anom["max_abs_z_score"] is not None

    # Attention under SDPA returns explicit unsupported rather than crashing
    attn_sdpa = analyze_attention_statistics(out_sdpa.attentions, mask)
    assert attn_sdpa["status"] == "unsupported"
    assert attn_sdpa["statistics"] is None

    # Attention under Eager succeeds cleanly with statistical summaries
    attn_eager = analyze_attention_statistics(out_eager.attentions, mask)
    assert attn_eager["status"] == "success"
    assert attn_eager["num_layers"] == 2
    assert attn_eager["statistics"]["overall_mean_entropy"] >= 0.0

    # Default disabled analyzer leaves attention disabled
    disabled_res = analyzer.analyze_internal_signals("Some sentence here.", enabled=False)
    assert disabled_res["status"] == "disabled"
    assert disabled_res["signals"]["attention"]["status"] == "disabled"


def test_independent_signal_failure_and_claim_mapping_and_fallback(monkeypatch):
    tok = _DummyFastTokenizer()
    model = _build_tiny_gpt2("eager")
    mgr = InternalSignalModelManager()
    monkeypatch.setattr(
        mgr,
        "get_model_and_tokenizer",
        lambda **kw: (model, tok, {"status": "success", "device": "cpu", "model_name": "tiny-gpt2"}),
    )
    monkeypatch.setattr(analyzer, "get_model_manager", lambda: mgr)

    # Inject failure into hidden-state analysis only; perplexity + entropy must still succeed!
    monkeypatch.setattr(
        analyzer,
        "calculate_hidden_state_statistics",
        lambda **kw: (_ for _ in ()).throw(RuntimeError("Hidden state boom")),
    )

    answer = "Python was released in 1991. FAISS performs dense vector similarity search."
    extracted = extract_claims(answer, method="rule_based")
    res = analyzer.analyze_internal_signals(
        text=answer,
        claims=extracted["claims"],
        enabled=True,
        enable_perplexity=True,
        enable_entropy=True,
        enable_hidden_states=True,
        enable_attention=False,
    )
    assert res["status"] == "success"
    assert res["signals"]["perplexity"]["status"] == "success"
    assert res["signals"]["entropy"]["status"] == "success"
    assert res["signals"]["hidden_states"]["status"] == "error"
    assert res["signals"]["attention"]["status"] == "disabled"

    # Claim mapping preserved claim IDs, spans, and distinct metrics
    assert len(res["claim_level_signals"]) == len(extracted["claims"])
    for c_orig, c_sig in zip(extracted["claims"], res["claim_level_signals"]):
        assert c_sig["claim_id"] == c_orig["claim_id"]
        assert c_sig["span_start"] == c_orig["span_start"]
        assert c_sig["span_end"] == c_orig["span_end"]
        assert c_sig["mapping_status"] == "mapped"
        assert c_sig["perplexity"] is not None
        assert c_sig["mean_entropy"] is not None

    # Fallback when claim spans cannot be mapped (None spans / no char offsets)
    unmapped = map_token_metrics_to_claims(
        [{"claim_id": "c_unmapped", "span_start": None, "span_end": None}],
        res["signals"]["perplexity"]["per_token"],
    )
    assert unmapped[0]["mapping_status"] == "unmapped_answer_level_only"
    assert unmapped[0]["claim_perplexity"] is None
    ent_unmapped = map_entropy_to_claims(
        [{"claim_id": "c_unmapped", "span_start": None, "span_end": None}],
        res["signals"]["entropy"]["per_token"],
    )
    assert ent_unmapped[0]["mean_entropy"] is None


def test_pipeline_preserves_phase4_verdicts_with_internal_signals(tmp_path: Path, monkeypatch):
    doc_dir = tmp_path / "docs"
    doc_dir.mkdir()
    (doc_dir / "facts.txt").write_text(
        "Python was created by Guido van Rossum in 1991.",
        encoding="utf-8",
    )
    pipeline = RAGPipeline()
    pipeline.ingest_documents(doc_dir, chunk_size=200, chunk_overlap=20)

    class _MockNLI:
        def predict(self, pairs, batch_size=16):
            return [[0.02, 0.95, 0.03] for _ in pairs]

    monkeypatch.setattr(
        nli_verifier,
        "_get_nli_model",
        lambda model_name="cross-encoder/nli-deberta-v3-base", device="cpu", allow_fallback=False: (
            _MockNLI(), "mock-nli", False, None
        ),
    )

    import generation.answer_generator as ag
    monkeypatch.setattr(
        ag,
        "generate_answer",
        lambda **kwargs: {
            "answer": "Python was created in 1991.",
            "query": kwargs["query"],
            "evidence_chunks": kwargs["evidence_chunks"],
            "model": "extractive-evidence-synthesizer",
            "model_requested": "extractive-evidence-synthesizer",
            "model_used": "extractive-evidence-synthesizer",
            "is_fallback": False,
            "generation_error": None,
            "latency_ms": 1.0,
            "token_count": None,
            "prompt": "",
        },
    )

    tok = _DummyFastTokenizer()
    model = _build_tiny_gpt2("eager")
    mgr = InternalSignalModelManager()
    monkeypatch.setattr(
        mgr,
        "get_model_and_tokenizer",
        lambda **kw: (model, tok, {"status": "success", "device": "cpu", "model_name": "tiny-gpt2"}),
    )
    monkeypatch.setattr(analyzer, "get_model_manager", lambda: mgr)

    res_disabled = pipeline.run_query(
        query="When was Python created?",
        run_correction=False,
        enable_internal_signals=False,
    )
    res_enabled = pipeline.run_query(
        query="When was Python created?",
        run_correction=False,
        enable_internal_signals=True,
        enable_hidden_states=True,
        enable_attention=False,
    )

    # Phase 4 verdicts remain strictly unchanged regardless of internal signal outputs
    assert res_disabled["verification"]["verdicts"][0]["verdict"] == Verdict.SUPPORTED
    assert res_enabled["verification"]["verdicts"][0]["verdict"] == Verdict.SUPPORTED
    assert res_disabled["internal_signals"]["status"] == "disabled"
    assert res_enabled["internal_signals"]["status"] == "success"
    assert res_enabled["internal_signals"]["signals"]["perplexity"]["status"] == "success"
    assert res_enabled["internal_signals"]["signals"]["hidden_states"]["status"] == "success"


def test_optional_cached_real_causal_lm_integration():
    """Run real Hugging Face forward pass ONLY if distilgpt2 is already cached locally."""
    import os
    from transformers import AutoTokenizer

    old_offline = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        AutoTokenizer.from_pretrained("distilgpt2", local_files_only=True)
    except Exception:
        pytest.skip("distilgpt2 weights are not cached locally; skipping optional live model check.")
    finally:
        if old_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = old_offline

    get_model_manager().unload()
    out = analyzer.analyze_internal_signals(
        text="Retrieval-Augmented Generation grounds language model answers.",
        enabled=True,
        enable_perplexity=True,
        enable_entropy=True,
        enable_hidden_states=True,
        model_name="distilgpt2",
        device="cpu",
    )
    assert out["status"] == "success"
    assert out["signals"]["perplexity"]["sequence_perplexity"] > 1.0

