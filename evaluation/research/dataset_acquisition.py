"""
Authoritative dataset and DistilGPT2 weight acquisition for Phase 8.1.

Supports:
  - Resumable HTTP downloads with HTTP Range headers and `.part` staging
  - Completeness checks against expected Content-Length / non-empty size
  - SHA-256 verification & manifest persistence under data/datasets/<key>/manifest.json
  - Explicit resource checks before downloading Hugging Face weights (`distilgpt2`)
  - Strict separation from existing diagnostic subsets (`*_subset.jsonl`)
"""

import ctypes
import hashlib
import json
import logging
import shutil
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from config.settings import DATA_DIR

logger = logging.getLogger(__name__)

DATASETS_DIR = DATA_DIR / "datasets"

ACQUISITION_SPECS: dict[str, dict[str, Any]] = {
    "truthfulqa": {
        "display_name": "TruthfulQA",
        "release": "main (GitHub sylinrl/TruthfulQA)",
        "license": "Apache-2.0",
        "files": [
            {
                "filename": "TruthfulQA.csv",
                "url": "https://raw.githubusercontent.com/sylinrl/TruthfulQA/main/TruthfulQA.csv",
                "required": True,
            }
        ],
    },
    "fever": {
        "display_name": "FEVER",
        "release": "paper_dev + shared_task_dev (fever.ai)",
        "license": "CC-BY-SA 3.0 / MIT",
        "files": [
            {
                "filename": "paper_dev.jsonl",
                "url": "https://fever.ai/download/fever/paper_dev.jsonl",
                "required": True,
            },
            {
                "filename": "shared_task_dev.jsonl",
                "url": "https://fever.ai/download/fever/shared_task_dev.jsonl",
                "required": False,
            },
        ],
    },
    "ragtruth": {
        "display_name": "RAGTruth",
        "release": "ACL 2024 (ParticleMedia/RAGTruth main)",
        "license": "MIT",
        "files": [
            {
                "filename": "response.jsonl",
                "url": "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/response.jsonl",
                "required": True,
            },
            {
                "filename": "source_info.jsonl",
                "url": "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/source_info.jsonl",
                "required": True,
            },
        ],
    },
    "fava": {
        "display_name": "FAVA",
        "release": "fava-uw/fava-data annotations (Hugging Face Hub)",
        "license": "MIT",
        "files": [
            {
                "filename": "annotations.json",
                "url": "https://huggingface.co/datasets/fava-uw/fava-data/resolve/main/annotations.json",
                "required": True,
            },
        ],
    },
}


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_system_resources(min_free_disk_gb: float = 1.0) -> dict[str, Any]:
    """Check free disk space and physical/available RAM cleanly on Windows/POSIX."""
    usage = shutil.disk_usage(str(DATA_DIR if DATA_DIR.exists() else Path(".")))
    free_gb = round(usage.free / (1024 ** 3), 2)
    ram_total_gb: Optional[float] = None
    ram_avail_gb: Optional[float] = None
    try:
        class _MEM(ctypes.Structure):
            _fields_ = [
                ("len", ctypes.c_ulong),
                ("load", ctypes.c_ulong),
                ("totPhys", ctypes.c_ulonglong),
                ("availPhys", ctypes.c_ulonglong),
                ("totPF", ctypes.c_ulonglong),
                ("availPF", ctypes.c_ulonglong),
                ("totV", ctypes.c_ulonglong),
                ("availV", ctypes.c_ulonglong),
                ("extV", ctypes.c_ulonglong),
            ]

        m = _MEM()
        m.len = ctypes.sizeof(_MEM)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))  # type: ignore[attr-defined]
        ram_total_gb = round(m.totPhys / (1024 ** 3), 2)
        ram_avail_gb = round(m.availPhys / (1024 ** 3), 2)
    except Exception:
        pass
    return {
        "disk_free_gb": free_gb,
        "ram_total_gb": ram_total_gb,
        "ram_avail_gb": ram_avail_gb,
        "sufficient_disk": free_gb >= min_free_disk_gb,
    }


def download_file_resumable(
    url: str,
    dest_path: Path,
    timeout_s: int = 45,
    chunk_bytes: int = 131072,
    expected_sha256: Optional[str] = None,
) -> dict[str, Any]:
    """
    Download ``url`` to ``dest_path`` supporting `.part` resume via HTTP Range headers
    and incomplete/corrupted file detection.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + ".part")

    # Skip re-download if destination already exists cleanly
    if dest_path.exists() and dest_path.stat().st_size > 0:
        sha = compute_file_sha256(dest_path)
        if expected_sha256 and sha != expected_sha256:
            dest_path.unlink(missing_ok=True)
        else:
            return {
                "status": "cached",
                "path": str(dest_path),
                "size_bytes": dest_path.stat().st_size,
                "sha256": sha,
            }

    # Probe remote size cleanly when available
    remote_len: Optional[int] = None
    accept_ranges = False
    try:
        head_req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "ClaimGuard-Research/1.0"})
        with urllib.request.urlopen(head_req, timeout=timeout_s) as hr:
            cl = hr.headers.get("Content-Length")
            if cl and cl.isdigit():
                remote_len = int(cl)
            accept_ranges = (hr.headers.get("Accept-Ranges", "").lower() == "bytes")
    except Exception:
        pass

    existing_bytes = part_path.stat().st_size if part_path.exists() else 0
    if remote_len is not None and existing_bytes > remote_len:
        part_path.unlink(missing_ok=True)
        existing_bytes = 0

    headers = {"User-Agent": "ClaimGuard-Research/1.0"}
    resumed = False
    if existing_bytes > 0 and accept_ranges:
        headers["Range"] = f"bytes={existing_bytes}-"
        resumed = True
    elif existing_bytes > 0:
        part_path.unlink(missing_ok=True)
        existing_bytes = 0

    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status_code = getattr(resp, "status", 200)
            mode = "ab" if (resumed and status_code == 206) else "wb"
            if mode == "wb" and part_path.exists():
                existing_bytes = 0
            if remote_len is None:
                cl2 = resp.headers.get("Content-Length")
                if cl2 and cl2.isdigit() and mode == "wb":
                    remote_len = int(cl2)

            with open(part_path, mode) as out_f:
                while True:
                    buf = resp.read(chunk_bytes)
                    if not buf:
                        break
                    out_f.write(buf)
    except Exception as exc:
        return {
            "status": "download_failed",
            "url": url,
            "error": str(exc),
            "partial_bytes": part_path.stat().st_size if part_path.exists() else 0,
        }

    actual_bytes = part_path.stat().st_size if part_path.exists() else 0
    if actual_bytes == 0 or (remote_len is not None and actual_bytes != remote_len):
        return {
            "status": "incomplete_download",
            "url": url,
            "expected_bytes": remote_len,
            "actual_bytes": actual_bytes,
            "error": f"Incomplete file size ({actual_bytes} vs expected {remote_len}).",
        }

    sha = compute_file_sha256(part_path)
    if expected_sha256 and sha != expected_sha256:
        part_path.unlink(missing_ok=True)
        return {
            "status": "checksum_mismatch",
            "url": url,
            "expected_sha256": expected_sha256,
            "actual_sha256": sha,
            "error": "Downloaded SHA-256 did not match expected checksum.",
        }

    part_path.replace(dest_path)
    return {
        "status": "downloaded",
        "path": str(dest_path),
        "size_bytes": dest_path.stat().st_size,
        "sha256": sha,
        "resumed": bool(resumed and existing_bytes > 0),
    }


def _join_ragtruth_files(resp_path: Path, src_path: Path, out_path: Path) -> Optional[str]:
    """Join official RAGTruth ``response.jsonl`` and ``source_info.jsonl`` by ``source_id`` cleanly."""
    if not resp_path.exists():
        return "Missing response.jsonl"
    sources: dict[str, dict[str, Any]] = {}
    if src_path.exists():
        for line in src_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                sid = str(obj.get("source_id", ""))
                if sid:
                    sources[sid] = obj
            except json.JSONDecodeError:
                continue

    joined_count = 0
    tmp_out = out_path.with_suffix(".jsonl.tmp")
    with open(resp_path, "r", encoding="utf-8", errors="replace") as rf, open(tmp_out, "w", encoding="utf-8") as wf:
        for line in rf:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            sid = str(rec.get("source_id", ""))
            src_obj = sources.get(sid, {})
            if src_obj:
                rec["source_info"] = src_obj.get("source_info", "")
                rec["task_type"] = src_obj.get("task_type") or rec.get("task_type")
                rec["prompt"] = src_obj.get("prompt", "")
            wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            joined_count += 1
    tmp_out.replace(out_path)
    logger.info("Joined %d RAGTruth responses with %d source records -> %s", joined_count, len(sources), out_path)
    return None


def acquire_dataset(
    dataset_key: str,
    datasets_dir: Optional[Path] = None,
    force: bool = False,
) -> dict[str, Any]:
    """Acquire one registered dataset cleanly into ``datasets_dir/<dataset_key>/`` with manifest."""
    key = dataset_key.lower()
    if key not in ACQUISITION_SPECS:
        raise ValueError(f"Unsupported dataset '{dataset_key}'. Choose from: {list(ACQUISITION_SPECS.keys())}")

    spec = ACQUISITION_SPECS[key]
    base_dir = (Path(datasets_dir) if datasets_dir else DATASETS_DIR) / key
    base_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = base_dir / "manifest.json"

    if manifest_path.exists() and not force:
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing.get("status") in ("completed", "partial") and all(Path(f["path"]).exists() for f in existing.get("files", []) if f.get("required", True)):
                return existing
        except Exception:
            pass

    res_check = check_system_resources(min_free_disk_gb=0.5)
    if not res_check["sufficient_disk"]:
        return {
            "status": "insufficient_disk",
            "dataset_key": key,
            "error": f"Only {res_check['disk_free_gb']} GB disk free.",
        }

    file_results: list[dict[str, Any]] = []
    req_ok = True
    any_ok = False
    for fspec in spec["files"]:
        dest = base_dir / fspec["filename"]
        dl = download_file_resumable(fspec["url"], dest)
        dl["filename"] = fspec["filename"]
        dl["url"] = fspec["url"]
        dl["required"] = bool(fspec.get("required", True))
        file_results.append(dl)
        if dl["status"] in ("downloaded", "cached"):
            any_ok = True
        elif fspec.get("required", True):
            req_ok = False

    # Post-download normalization helper for RAGTruth join (keeps originals untouched)
    joined_path: Optional[str] = None
    if key == "ragtruth" and (base_dir / "response.jsonl").exists():
        joined_out = base_dir / "ragtruth_joined.jsonl"
        err = _join_ragtruth_files(base_dir / "response.jsonl", base_dir / "source_info.jsonl", joined_out)
        if err is None and joined_out.exists():
            joined_path = str(joined_out)

    status = "completed" if req_ok else ("partial" if any_ok else "failed")
    manifest = {
        "dataset_key": key,
        "display_name": spec["display_name"],
        "release": spec["release"],
        "license": spec["license"],
        "download_date": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "files": file_results,
        "joined_path": joined_path,
        "resources_snapshot": res_check,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def acquire_distilgpt2(allow_download: bool = True) -> dict[str, Any]:
    """
    Acquire official ``distilgpt2`` weights from Hugging Face Hub cleanly after checking
    disk & RAM resources, then verify local-only loading & tokenizer compatibility.
    """
    res_check = check_system_resources(min_free_disk_gb=1.0)
    if not res_check["sufficient_disk"]:
        return {
            "status": "insufficient_disk",
            "model_name": "distilgpt2",
            "error": f"Need >= 1.0 GB free disk; only {res_check['disk_free_gb']} GB available.",
        }

    try:
        from huggingface_hub import snapshot_download
        repo_id = "distilbert/distilgpt2"
        local_dir = snapshot_download(
            repo_id=repo_id,
            local_files_only=not allow_download,
            allow_patterns=[
                "config.json",
                "generation_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.json",
                "merges.txt",
                "model.safetensors",
            ],
        )
    except Exception as exc:
        return {
            "status": "unavailable",
            "model_name": "distilgpt2",
            "error": str(exc),
            "resources": res_check,
        }

    # Verify strict local-only loading on CPU via Phase 5 model manager
    from verification.internal_signals.model_manager import get_model_manager
    mgr = get_model_manager()
    model, tok, meta = mgr.get_model_and_tokenizer(
        model_name="distilgpt2",
        device="cpu",
        allow_download=False,
        avoid_concurrent_nli=True,
    )
    ok = model is not None and tok is not None and meta.get("status") == "success"
    return {
        "status": "completed" if ok else "load_failed",
        "model_name": "distilgpt2",
        "local_cache_dir": str(local_dir),
        "tokenizer_vocab_size": len(tok) if tok is not None else None,
        "model_load_meta": meta,
        "resources": res_check,
        "scientific_note": (
            "DistilGPT2 internal signals are surrogate causal-LM uncertainty measures, "
            "NOT Gemini API logits, hidden states, or attention maps."
        ),
    }
