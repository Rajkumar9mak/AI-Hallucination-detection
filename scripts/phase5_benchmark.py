"""
Phase 5 CPU-only performance benchmark for Model-Internal Signal Analysis.

Clearly separates:
  1. Synthetic-logit tensor math timings (perplexity & Shannon entropy).
  2. In-memory tiny GPT2 forward-pass CPU latency & memory measurements.
  3. Real local cached causal-LM (`distilgpt2`) measurements ONLY when weights
     already exist in the local Hugging Face cache (never auto-downloading).

Usage (Windows PowerShell):
    $env:HF_HUB_OFFLINE="1"
    python scripts/phase5_benchmark.py
"""

import ctypes
import ctypes.wintypes
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from verification.internal_signals import analyzer
from verification.internal_signals.attention_analysis import analyze_attention_statistics
from verification.internal_signals.entropy import compute_entropy_from_logits
from verification.internal_signals.hidden_states import (
    analyze_hidden_state_anomalies,
    calculate_hidden_state_statistics,
)
from verification.internal_signals.perplexity import compute_perplexity_from_logits


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD),
        ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _get_process_ram_mb() -> tuple[float, float]:
    if os.name != "nt":
        return 0.0, 0.0
    pmc = _PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        ctypes.wintypes.DWORD,
    ]
    ctypes.windll.psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
    h = ctypes.windll.kernel32.GetCurrentProcess()
    ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb)
    return (
        round(pmc.WorkingSetSize / (1024 * 1024), 1),
        round(pmc.PeakWorkingSetSize / (1024 * 1024), 1),
    )


def benchmark_synthetic_logits() -> list[dict]:
    """Measure pure perplexity & entropy math latency on synthetic logits."""
    rows = []
    vocab = 50257  # GPT-2 vocabulary size
    for seq_len in (32, 128, 256):
        logits = torch.randn((1, seq_len, vocab), dtype=torch.float32)
        input_ids = torch.randint(0, vocab, (1, seq_len), dtype=torch.long)
        mask = torch.ones((1, seq_len), dtype=torch.long)

        t0 = time.perf_counter()
        _ = compute_perplexity_from_logits(logits, input_ids, mask)
        ppl_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        _ = compute_entropy_from_logits(logits, mask)
        ent_ms = (time.perf_counter() - t1) * 1000

        rows.append({
            "kind": "synthetic_logits",
            "seq_len": seq_len,
            "vocab_size": vocab,
            "perplexity_ms": round(ppl_ms, 2),
            "entropy_ms": round(ent_ms, 2),
        })
    return rows


def benchmark_in_memory_gpt2() -> dict:
    """Measure CPU forward pass on a small un-downloaded 4-layer GPT2 architecture."""
    t_load0 = time.perf_counter()
    cfg = GPT2Config(
        vocab_size=50257,
        n_positions=512,
        n_embd=256,
        n_layer=4,
        n_head=4,
    )
    model = GPT2LMHeadModel(cfg)
    model.set_attn_implementation("eager")
    model.eval()
    load_ms = (time.perf_counter() - t_load0) * 1000

    length_rows = []
    for seq_len in (32, 128, 256):
        input_ids = torch.randint(0, 50257, (1, seq_len), dtype=torch.long)
        mask = torch.ones((1, seq_len), dtype=torch.long)

        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model(input_ids, attention_mask=mask, output_hidden_states=True, output_attentions=True)
        fwd_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        _ = compute_perplexity_from_logits(out.logits, input_ids, mask)
        ppl_ms = (time.perf_counter() - t1) * 1000

        t2 = time.perf_counter()
        _ = compute_entropy_from_logits(out.logits, mask)
        ent_ms = (time.perf_counter() - t2) * 1000

        t3 = time.perf_counter()
        hs = calculate_hidden_state_statistics(out.hidden_states, mask, layers=(-2, -1))
        _ = analyze_hidden_state_anomalies(hs)
        hs_ms = (time.perf_counter() - t3) * 1000

        t4 = time.perf_counter()
        _ = analyze_attention_statistics(out.attentions, mask)
        attn_ms = (time.perf_counter() - t4) * 1000

        total_ms = fwd_ms + ppl_ms + ent_ms + hs_ms + attn_ms
        tok_per_sec = seq_len / max(total_ms / 1000.0, 1e-6)
        length_rows.append({
            "kind": "in_memory_gpt2_4L_256d_eager",
            "seq_len": seq_len,
            "forward_ms": round(fwd_ms, 2),
            "perplexity_ms": round(ppl_ms, 2),
            "entropy_ms": round(ent_ms, 2),
            "hidden_states_ms": round(hs_ms, 2),
            "attention_ms": round(attn_ms, 2),
            "throughput_tokens_per_sec": round(tok_per_sec, 1),
        })

    ram_mb, peak_ram_mb = _get_process_ram_mb()
    return {
        "kind": "in_memory_gpt2_4L_256d_eager",
        "model_init_ms": round(load_ms, 2),
        "runs": length_rows,
        "working_set_ram_mb": ram_mb,
        "peak_ram_mb": peak_ram_mb,
    }


def benchmark_cached_real_model(model_name: str = "distilgpt2") -> dict:
    """Measure real cached model if present locally (never triggers download)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    t0 = time.perf_counter()
    res = analyzer.analyze_internal_signals(
        text="Retrieval-Augmented Generation verifies factual claims against external evidence passages.",
        enabled=True,
        enable_perplexity=True,
        enable_entropy=True,
        enable_hidden_states=True,
        enable_attention=False,
        model_name=model_name,
        device="cpu",
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    if res.get("status") != "success":
        return {
            "kind": "real_cached_model",
            "model": model_name,
            "status": res.get("status"),
            "note": res.get("error") or res.get("reason") or "Local weights unavailable.",
        }
    ram_mb, peak_ram_mb = _get_process_ram_mb()
    return {
        "kind": "real_cached_model",
        "model": model_name,
        "status": "success",
        "latency_ms": elapsed_ms,
        "working_set_ram_mb": ram_mb,
        "peak_ram_mb": peak_ram_mb,
        "sequence_perplexity": res["signals"]["perplexity"].get("sequence_perplexity"),
        "mean_entropy": res["signals"]["entropy"].get("mean_entropy"),
    }


def main() -> None:
    report = {
        "device": "cpu",
        "torch_version": torch.__version__,
        "synthetic_logits_benchmarks": benchmark_synthetic_logits(),
        "in_memory_architecture_benchmark": benchmark_in_memory_gpt2(),
        "real_cached_model_benchmark": benchmark_cached_real_model(
            os.getenv("INTERNAL_SIGNAL_MODEL", "distilgpt2")
        ),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

