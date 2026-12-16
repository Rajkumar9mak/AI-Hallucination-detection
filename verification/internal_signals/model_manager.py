"""
Centralized CPU-safe model manager for lightweight local causal language models.

Handles lazy loading, cache-first lookup (preventing unwanted automatic large-model
downloads), single-model memory budgeting (optionally unloading idle NLI models),
safe tokenizer padding setup, and clean unloading on CPU-only hardware.
"""

import gc
import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Lightweight CPU candidate profiles documented for 16 GB RAM / CPU-only execution
MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "distilgpt2": {
        "parameters": "~82M",
        "approx_fp32_ram_mb": 330,
        "layers": 6,
        "hidden_size": 768,
        "max_positions": 1024,
        "logits_and_hidden_states": True,
        "eager_attention_supported": True,
        "notes": "Default CPU choice: ~2x faster than gpt2-base with standard GPT-2 BPE tokenizer.",
    },
    "gpt2": {
        "parameters": "~124M",
        "approx_fp32_ram_mb": 500,
        "layers": 12,
        "hidden_size": 768,
        "max_positions": 1024,
        "logits_and_hidden_states": True,
        "eager_attention_supported": True,
        "notes": "More capacity than distilgpt2 at ~2x higher CPU inference cost.",
    },
    "Qwen/Qwen2.5-0.5B": {
        "parameters": "~494M",
        "approx_fp32_ram_mb": 1950,
        "layers": 24,
        "hidden_size": 896,
        "max_positions": 32768,
        "logits_and_hidden_states": True,
        "eager_attention_supported": True,
        "notes": "Higher quality modern small LM, but ~4-6x slower and ~2 GB RAM in FP32 on CPU.",
    },
}


class InternalSignalModelManager:
    """
    Singleton-style lazy loader keeping at most one causal LM resident in CPU RAM.
    """

    def __init__(self):
        self._model: Optional[Any] = None
        self._tokenizer: Optional[Any] = None
        self._loaded_key: Optional[tuple[str, str, bool]] = None
        self._last_error: Optional[str] = None
        self._last_status: str = "uninitialized"

    def unload(self) -> None:
        """Unload any cached model and tokenizer and reclaim CPU memory."""
        if self._model is not None or self._tokenizer is not None:
            logger.info("Unloading internal-signal model (%s).", self._loaded_key)
        self._model = None
        self._tokenizer = None
        self._loaded_key = None
        gc.collect()

    @staticmethod
    def _is_offline_env() -> bool:
        return (
            os.getenv("HF_HUB_OFFLINE", "").strip() == "1"
            or os.getenv("TRANSFORMERS_OFFLINE", "").strip() == "1"
        )

    @staticmethod
    def _normalize_device(device: Optional[str]) -> str:
        """Enforce CPU-compatible device selection when CUDA is absent."""
        req = (device or "cpu").strip().lower()
        if req == "cpu":
            return "cpu"
        try:
            import torch
            if req.startswith("cuda") and not torch.cuda.is_available():
                logger.warning("Requested device '%s' unavailable (CPU-only host); falling back to 'cpu'.", req)
                return "cpu"
        except Exception:
            return "cpu"
        return req

    @staticmethod
    def _ensure_pad_token(tokenizer: Any) -> None:
        if getattr(tokenizer, "pad_token", None) is None:
            eos = getattr(tokenizer, "eos_token", None)
            if eos is not None:
                tokenizer.pad_token = eos
                tokenizer.pad_token_id = getattr(tokenizer, "eos_token_id", None)
            elif hasattr(tokenizer, "add_special_tokens"):
                tokenizer.add_special_tokens({"pad_token": "[PAD]"})

    @staticmethod
    def _unload_idle_nli_models() -> None:
        """Release cached NLI weights before loading a causal LM to conserve RAM."""
        try:
            from verification import nli_verifier
            nli_verifier.reset_nli_cache()
            gc.collect()
        except Exception:
            pass

    def get_model_and_tokenizer(
        self,
        model_name: str = "distilgpt2",
        device: str = "cpu",
        max_length: int = 512,
        batch_size: int = 4,
        require_attentions: bool = False,
        allow_download: bool = False,
        avoid_concurrent_nli: bool = True,
    ) -> tuple[Optional[Any], Optional[Any], dict[str, Any]]:
        """
        Lazily load (cache-first) a causal LM + tokenizer cleanly on CPU.

        Returns:
            ``(model, tokenizer, metadata_dict)`` where ``model`` and ``tokenizer``
            are ``None`` on ``"unavailable"`` or ``"error"``.
        """
        safe_device = self._normalize_device(device)
        cache_key = (model_name, safe_device, require_attentions)

        if (
            self._model is not None
            and self._tokenizer is not None
            and self._loaded_key == cache_key
        ):
            return self._model, self._tokenizer, {
                "status": "success",
                "model_name": model_name,
                "device": safe_device,
                "max_length": max_length,
                "batch_size": batch_size,
                "attn_implementation": getattr(getattr(self._model, "config", None), "_attn_implementation", None),
                "cached": True,
                "error": None,
            }

        # Evict any previous LM (or reload with eager attention if newly requested)
        if self._model is not None:
            self.unload()

        if avoid_concurrent_nli:
            self._unload_idle_nli_models()

        try:
            import torch  # noqa: F401
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except Exception as e:
            err = f"Missing required packages for internal signal analysis ({type(e).__name__}: {e})."
            self._last_error = err
            self._last_status = "unavailable"
            logger.warning(err)
            return None, None, {
                "status": "unavailable",
                "model_name": model_name,
                "device": safe_device,
                "error": err,
            }

        offline = self._is_offline_env()

        # Step 1: Always check local Hugging Face cache first (never auto-download unrequested weights)
        load_kwargs: dict[str, Any] = {"local_files_only": True}
        model_kwargs: dict[str, Any] = {"local_files_only": True}
        if require_attentions:
            model_kwargs["attn_implementation"] = "eager"

        candidate_ids = [model_name]
        if model_name == "distilgpt2":
            candidate_ids.append("distilbert/distilgpt2")

        tokenizer = None
        model = None
        last_local_err: Optional[Exception] = None
        for cand_id in candidate_ids:
            try:
                tokenizer = AutoTokenizer.from_pretrained(cand_id, **load_kwargs)
                self._ensure_pad_token(tokenizer)
                try:
                    model = AutoModelForCausalLM.from_pretrained(cand_id, **model_kwargs)
                except TypeError:
                    # Older/custom classes without attn_implementation kwarg
                    model_kwargs.pop("attn_implementation", None)
                    model = AutoModelForCausalLM.from_pretrained(cand_id, **model_kwargs)
                model.to(safe_device)
                model.eval()
                break
            except Exception as local_err:
                last_local_err = local_err
                tokenizer = None
                model = None

        if model is None or tokenizer is None:
            local_err = last_local_err or RuntimeError("Model not cached locally.")
            if offline or not allow_download:
                reason = (
                    f"Local weights for '{model_name}' are not cached locally"
                    + (" and offline mode is enabled" if offline else " and auto-download is disabled")
                    + f" ({type(local_err).__name__})."
                )
                self._last_error = reason
                self._last_status = "unavailable"
                logger.info(reason)
                return None, None, {
                    "status": "unavailable",
                    "model_name": model_name,
                    "device": safe_device,
                    "error": reason,
                }

            # Explicit download opt-in only when online
            try:
                dl_model_kwargs: dict[str, Any] = {}
                if require_attentions:
                    dl_model_kwargs["attn_implementation"] = "eager"
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                self._ensure_pad_token(tokenizer)
                try:
                    model = AutoModelForCausalLM.from_pretrained(model_name, **dl_model_kwargs)
                except TypeError:
                    dl_model_kwargs.pop("attn_implementation", None)
                    model = AutoModelForCausalLM.from_pretrained(model_name, **dl_model_kwargs)
                model.to(safe_device)
                model.eval()
            except Exception as dl_err:
                err_msg = f"Failed to load internal-signal model '{model_name}': {type(dl_err).__name__}: {dl_err}"
                self._last_error = err_msg
                self._last_status = "error"
                logger.error(err_msg)
                return None, None, {
                    "status": "error",
                    "model_name": model_name,
                    "device": safe_device,
                    "error": err_msg,
                }

        self._model = model
        self._tokenizer = tokenizer
        self._loaded_key = cache_key
        self._last_error = None
        self._last_status = "success"

        attn_impl = getattr(getattr(model, "config", None), "_attn_implementation", None)
        logger.info(
            "Loaded internal-signal causal LM '%s' on device=%s (attn_impl=%s).",
            model_name, safe_device, attn_impl,
        )
        return model, tokenizer, {
            "status": "success",
            "model_name": model_name,
            "device": safe_device,
            "max_length": max_length,
            "batch_size": batch_size,
            "attn_implementation": attn_impl,
            "cached": False,
            "error": None,
        }


_default_manager = InternalSignalModelManager()


def get_model_manager() -> InternalSignalModelManager:
    """Return the shared singleton internal-signal model manager."""
    return _default_manager
