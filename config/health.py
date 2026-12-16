"""
Centralized CPU-safe production health & dependency check for ClaimGuard AI (Phase 9).

Reports real availability of SQLite persistence, Gemini SDK/key configuration,
embedding & retrieval backends, NLI verification cache, optional internal-signal
models, and disk/RAM resources without leaking secrets or downloading weights.
"""

import ctypes
import importlib
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Optional

from config.settings import DATA_DIR, DOCUMENTS_DIR, INDEXES_DIR, get_config


def _get_available_ram_gb() -> Optional[float]:
    """Read free host RAM in GB across Windows and Linux without optional deps."""
    try:
        if os.name == "nt":
            class _MemStat(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStat()
            stat.dwLength = ctypes.sizeof(_MemStat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return round(stat.ullAvailPhys / (1024 ** 3), 2)
        else:
            meminfo = Path("/proc/meminfo")
            if meminfo.exists():
                for line in meminfo.read_text(encoding="utf-8").splitlines():
                    if line.startswith("MemAvailable:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024 ** 2), 2)
    except Exception:
        pass
    return None


def _is_hf_cached(model_name: str) -> bool:
    if not model_name:
        return False
    aliases = [model_name]
    if model_name.strip().lower() == "distilgpt2":
        aliases.append("distilbert/distilgpt2")
    try:
        from huggingface_hub import snapshot_download
        for cand in aliases:
            try:
                snapshot_download(repo_id=cand, local_files_only=True)
                return True
            except Exception:
                continue
        return False
    except Exception:
        return False


def check_system_health(
    pipeline: Optional[Any] = None,
    store: Optional[Any] = None,
) -> dict[str, Any]:
    """Return structured component readiness and health diagnostics (never leaks secrets)."""
    config = get_config()

    # 1. Database health
    if store is None:
        from ui.conversation_store import ConversationStore
        store = ConversationStore()
    db_health = store.health_check() if hasattr(store, "health_check") else {"status": "unknown"}

    # 2. Gemini SDK & credential status (boolean only)
    from generation.gemini_client import has_gemini_sdk, is_valid_api_key
    sdk_ok, sdk_name = has_gemini_sdk()
    key_ok = is_valid_api_key(config.llm.api_key)

    # 3. Dependencies
    deps: dict[str, bool] = {}
    for mod_name in (
        "streamlit",
        "fastapi",
        "faiss",
        "rank_bm25",
        "sentence_transformers",
        "transformers",
        "torch",
        "pypdf",
        "pymupdf",
        "docx",
        "sklearn",
    ):
        try:
            importlib.import_module(mod_name)
            deps[mod_name] = True
        except Exception:
            deps[mod_name] = False

    # 4. Retrieval / Index state
    manifest_exists = (INDEXES_DIR / "manifest.json").exists()
    doc_count = (
        len([f for f in DOCUMENTS_DIR.iterdir() if f.is_file() and f.suffix.lower() in config.supported_formats])
        if DOCUMENTS_DIR.exists()
        else 0
    )
    index_ready = bool(pipeline and getattr(pipeline, "is_ready", False))

    # 5. Model cache statuses (local check only, zero download)
    emb_cached = _is_hf_cached(f"sentence-transformers/{config.embedding.model_name}") or _is_hf_cached(config.embedding.model_name)
    nli_cached = _is_hf_cached(config.verification.nli_model)
    int_cached = _is_hf_cached(config.internal_signals.model_name)

    # 6. Storage & RAM
    disk = shutil.disk_usage(DATA_DIR)
    free_disk_gb = round(disk.free / (1024 ** 3), 2)
    avail_ram_gb = _get_available_ram_gb()

    core_ok = db_health.get("status") == "healthy" and deps.get("sklearn", False)
    return {
        "overall_status": "healthy" if core_ok else "degraded",
        "python_version": sys.version.split()[0],
        "execution_device": "cpu",
        "database": db_health,
        "gemini": {
            "sdk_available": sdk_ok,
            "sdk_name": sdk_name,
            "api_key_configured": key_ok,
            "fallback_mode": not (sdk_ok and key_ok),
        },
        "retrieval": {
            "default_method": config.retrieval.method,
            "documents_on_disk": doc_count,
            "persisted_manifest_exists": manifest_exists,
            "pipeline_indexed": index_ready,
            "indexed_chunks": len(pipeline.chunks) if index_ready else 0,
        },
        "models": {
            "embedding_model": config.embedding.model_name,
            "embedding_cached_locally": emb_cached,
            "nli_model": config.verification.nli_model,
            "nli_cached_locally": nli_cached,
            "internal_signal_model": config.internal_signals.model_name,
            "internal_signals_enabled": config.internal_signals.enabled,
            "internal_signal_cached_locally": int_cached,
            "experimental_ml_enabled": config.risk.experimental_ml_enabled,
        },
        "resources": {
            "free_disk_gb": free_disk_gb,
            "available_ram_gb": avail_ram_gb,
            "low_ram_warning": avail_ram_gb is not None and avail_ram_gb < 1.5,
        },
        "dependencies": deps,
    }
