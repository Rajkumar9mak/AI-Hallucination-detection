"""
Experimental model-internal signal analysis subsystem (Phase 5).

Provides token-level and sequence-level surrogate causal-LM uncertainty
signals (perplexity, token entropy, hidden-state statistics, optional
attention summaries) strictly separated from Phase 4 factual verdicts.
"""

from verification.internal_signals.analyzer import analyze_internal_signals

__all__ = ["analyze_internal_signals"]
