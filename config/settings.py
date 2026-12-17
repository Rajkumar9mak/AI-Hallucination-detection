"""
Centralized configuration for the RAG Hallucination Detection system.

Loads settings from environment variables (.env file) with sensible defaults.
All configurable parameters are defined here to ensure reproducibility.
"""

import os
import logging
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv

# Load environment variables from workspace .env file (override stale empty shell vars)
_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
_ENV_MTIME: Optional[float] = _ENV_FILE.stat().st_mtime if _ENV_FILE.exists() else None
load_dotenv(dotenv_path=_ENV_FILE, override=True)


def refresh_env_if_modified() -> bool:
    """Reload .env only when its modification timestamp changes on disk."""
    global _ENV_MTIME
    if not _ENV_FILE.exists():
        return False
    cur_mtime = _ENV_FILE.stat().st_mtime
    if _ENV_MTIME is None or cur_mtime != _ENV_MTIME:
        load_dotenv(dotenv_path=_ENV_FILE, override=True)
        _ENV_MTIME = cur_mtime
        return True
    return False

# ---------------------------------------------------------------------------
# Path constants (portable across Linux/Docker/Windows via env overrides)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("CLAIMGUARD_DATA_DIR") or (PROJECT_ROOT / "data"))
DOCUMENTS_DIR = Path(os.getenv("CLAIMGUARD_DOCUMENTS_DIR") or (DATA_DIR / "documents"))
INDEXES_DIR = Path(os.getenv("CLAIMGUARD_INDEXES_DIR") or (DATA_DIR / "indexes"))
RESULTS_DIR = Path(os.getenv("CLAIMGUARD_RESULTS_DIR") or (DATA_DIR / "results"))
EXPORTS_DIR = Path(os.getenv("CLAIMGUARD_EXPORTS_DIR") or (RESULTS_DIR / "exports"))
DB_FILE_PATH = Path(os.getenv("CLAIMGUARD_DB_PATH") or (DATA_DIR / "conversations.db"))

# Ensure runtime directories exist on import
for _dir in (DOCUMENTS_DIR, INDEXES_DIR, RESULTS_DIR, EXPORTS_DIR, DB_FILE_PATH.parent):
    _dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Logging with secret redaction
# ---------------------------------------------------------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


class _SecretRedactingFilter(logging.Filter):
    """Redact API keys and token-like secrets before writing any log record."""

    _KEY_PATTERN = re.compile(r"(?:AIza[0-9A-Za-z\-_]{20,}|gsk_[0-9A-Za-z\-_]{16,})")
    _ASSIGN_PATTERN = re.compile(r"(?i)(api[_-]?key\s*[=:]\s*)[^\s,;'\"]+")

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
            for env_name in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY"):
                env_key = os.getenv(env_name, "").strip()
                if env_key and len(env_key) > 6 and env_key != "your_google_api_key_here":
                    msg = msg.replace(env_key, "[REDACTED_API_KEY]")
            msg = self._KEY_PATTERN.sub("[REDACTED_API_KEY]", msg)
            msg = self._ASSIGN_PATTERN.sub(r"\1[REDACTED]", msg)
            record.msg = msg
            record.args = ()
        except Exception:
            pass
        return True


def configure_production_logging() -> None:
    """Configure root logging once with secret redaction enabled."""
    logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
    redactor = _SecretRedactingFilter()
    root_logger = logging.getLogger()
    root_logger.addFilter(redactor)
    for handler in root_logger.handlers:
        handler.addFilter(redactor)


configure_production_logging()
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------

@dataclass
class EmbeddingConfig:
    """Configuration for embedding generation."""
    model_name: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    device: str = os.getenv("EMBEDDING_DEVICE", "cpu")
    batch_size: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))


def _parse_optional_float(raw: Optional[str]) -> Optional[float]:
    """Parse an optional float environment string safely."""
    if raw is not None and raw.strip():
        return float(raw.strip())
    return None


@dataclass
class RetrievalConfig:
    """Configuration for document retrieval (Dense FAISS default per Phase 8.2 benchmark)."""
    method: str = os.getenv("RETRIEVAL_METHOD", "dense")  # "dense", "hybrid", "bm25"
    top_k: int = int(os.getenv("DEFAULT_TOP_K", "5"))
    chunk_size: int = int(os.getenv("DEFAULT_CHUNK_SIZE", "512"))
    chunk_overlap: int = int(os.getenv("DEFAULT_CHUNK_OVERLAP", "50"))
    hybrid_alpha: float = float(os.getenv("HYBRID_ALPHA", "0.5"))
    dense_weight: Optional[float] = None
    bm25_weight: Optional[float] = None
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    enable_reranker: bool = os.getenv("ENABLE_RERANKER", "false").lower() == "true"
    reranker_model: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    reranker_threshold: Optional[float] = _parse_optional_float(os.getenv("RERANKER_THRESHOLD"))
    enable_query_expansion: bool = os.getenv("ENABLE_QUERY_EXPANSION", "true").lower() == "true"
    enable_query_rewriting: bool = os.getenv("ENABLE_QUERY_REWRITING", "false").lower() == "true"


def _read_streamlit_secret_api_key(
    key_names: tuple[str, ...] = ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
) -> Optional[str]:
    """Safely check st.secrets when running inside Streamlit (e.g. Streamlit Community Cloud)."""
    try:
        import sys
        st = sys.modules.get("streamlit")
        if st is None:
            return None
        secrets = getattr(st, "secrets", None)
        if secrets is None:
            return None
        for key_name in key_names:
            val = secrets.get(key_name)
            if isinstance(val, str) and val.strip():
                return val.strip()
    except Exception:
        return None
    return None


DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEPRECATED_GEMINI_MODELS = frozenset({
    "gemini-2.0-flash",
    "gemini-2.0-flash-001",
    "gemini-2.0-flash-exp",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
    "gemini-2.5-flash",
})


@dataclass
class LLMConfig:
    """Configuration for LLM answer generation (Gemini & Groq)."""
    provider: str = os.getenv("LLM_PROVIDER", "gemini")
    model_name: str = os.getenv("LLM_MODEL", DEFAULT_GEMINI_MODEL)
    api_key: Optional[str] = field(
        default_factory=lambda: (
            os.getenv("GOOGLE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
            or _read_streamlit_secret_api_key(("GOOGLE_API_KEY", "GEMINI_API_KEY"))
            or None
        )
    )
    groq_api_key: Optional[str] = field(
        default_factory=lambda: (
            os.getenv("GROQ_API_KEY")
            or _read_streamlit_secret_api_key(("GROQ_API_KEY",))
            or None
        )
    )
    temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "1024"))


@dataclass
class VerificationConfig:
    """Configuration for claim verification."""
    nli_model: str = os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-base")
    device: str = os.getenv("NLI_DEVICE", "cpu")
    batch_size: int = int(os.getenv("NLI_BATCH_SIZE", "16"))
    entailment_threshold: float = float(os.getenv("ENTAILMENT_THRESHOLD", "0.7"))
    contradiction_threshold: float = float(os.getenv("CONTRADICTION_THRESHOLD", "0.7"))
    evidence_top_k_per_claim: int = int(os.getenv("EVIDENCE_TOP_K_PER_CLAIM", "4"))
    enable_semantic_consistency: bool = os.getenv("ENABLE_SEMANTIC_CONSISTENCY", "true").lower() == "true"
    use_llm_verifier: bool = os.getenv("USE_LLM_VERIFIER", "false").lower() == "true"
    allow_nli_fallback: bool = os.getenv("ALLOW_NLI_FALLBACK", "false").lower() == "true"


@dataclass
class CorrectionConfig:
    """Configuration for hallucination correction."""
    strategy: str = os.getenv("CORRECTION_STRATEGY", "hybrid")
    max_re_retrieval_attempts: int = int(os.getenv("MAX_RE_RETRIEVAL_ATTEMPTS", "2"))
    re_retrieval_top_k: int = int(os.getenv("RE_RETRIEVAL_TOP_K", "10"))


def _parse_layer_indices(raw: str) -> tuple[int, ...]:
    """Parse comma-separated transformer layer indices cleanly (default (-1,))."""
    items: list[int] = []
    for part in (raw or "-1").split(","):
        s = part.strip()
        if not s:
            continue
        try:
            items.append(int(s))
        except ValueError:
            continue
    return tuple(items) if items else (-1,)


@dataclass
class InternalSignalConfig:
    """Configuration for experimental model-internal uncertainty/signal analysis."""
    enabled: bool = os.getenv("ENABLE_INTERNAL_SIGNALS", "false").lower() == "true"
    enable_perplexity: bool = os.getenv("ENABLE_PERPLEXITY", "true").lower() == "true"
    enable_token_entropy: bool = os.getenv("ENABLE_TOKEN_ENTROPY", "true").lower() == "true"
    enable_hidden_states: bool = os.getenv("ENABLE_HIDDEN_STATES", "false").lower() == "true"
    enable_attention_analysis: bool = os.getenv("ENABLE_ATTENTION_ANALYSIS", "false").lower() == "true"
    model_name: str = os.getenv("INTERNAL_SIGNAL_MODEL", "distilgpt2")
    device: str = os.getenv("INTERNAL_SIGNAL_DEVICE", "cpu")
    batch_size: int = int(os.getenv("INTERNAL_SIGNAL_BATCH_SIZE", "4"))
    max_length: int = int(os.getenv("INTERNAL_SIGNAL_MAX_LENGTH", "512"))
    layers: tuple[int, ...] = field(
        default_factory=lambda: _parse_layer_indices(os.getenv("INTERNAL_SIGNAL_LAYERS", "-1"))
    )


@dataclass
class RiskConfig:
    """
    Configuration for Phase 6 multi-signal risk assessment (Layer B heuristic &
    Layer C experimental ML/calibration disabled by default in production).
    """
    enabled: bool = os.getenv("ENABLE_RISK_ASSESSMENT", "true").lower() == "true"
    experimental_ml_enabled: bool = os.getenv("ENABLE_EXPERIMENTAL_ML", "false").lower() == "true"
    model_path: Optional[str] = os.getenv("RISK_MODEL_PATH") or None
    calibrator_path: Optional[str] = os.getenv("RISK_CALIBRATOR_PATH") or None
    random_state: int = int(os.getenv("RISK_RANDOM_STATE", "42"))
    default_threshold: float = float(os.getenv("RISK_THRESHOLD", "0.5"))


@dataclass
class AppConfig:
    """Main application configuration combining all sub-configs."""
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    correction: CorrectionConfig = field(default_factory=CorrectionConfig)
    internal_signals: InternalSignalConfig = field(default_factory=InternalSignalConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)

    # Supported document formats
    supported_formats: tuple = (".pdf", ".txt", ".docx", ".md", ".csv")

    # Maximum upload size in MB
    max_file_size_mb: int = int(os.getenv("MAX_FILE_SIZE_MB", "50"))


# Singleton-style accessor
_config: Optional[AppConfig] = None


def get_config() -> AppConfig:
    """Return the application configuration, syncing .env or st.secrets updates cleanly."""
    global _config
    reloaded = refresh_env_if_modified()
    if _config is None:
        _config = AppConfig()
    elif reloaded:
        _config.llm.api_key = (
            os.getenv("GOOGLE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
            or _read_streamlit_secret_api_key(("GOOGLE_API_KEY", "GEMINI_API_KEY"))
            or None
        )
        _config.llm.groq_api_key = (
            os.getenv("GROQ_API_KEY")
            or _read_streamlit_secret_api_key(("GROQ_API_KEY",))
            or None
        )
        if os.getenv("LLM_PROVIDER"):
            _config.llm.provider = os.getenv("LLM_PROVIDER", _config.llm.provider)
        if os.getenv("LLM_MODEL"):
            _config.llm.model_name = os.getenv("LLM_MODEL", _config.llm.model_name)
    else:
        if not _config.llm.api_key:
            secret_key = _read_streamlit_secret_api_key(("GOOGLE_API_KEY", "GEMINI_API_KEY"))
            if secret_key:
                _config.llm.api_key = secret_key
        if not _config.llm.groq_api_key:
            groq_secret = _read_streamlit_secret_api_key(("GROQ_API_KEY",))
            if groq_secret:
                _config.llm.groq_api_key = groq_secret
    return _config


# ---------------------------------------------------------------------------
# Verdict definitions — canonical labels used throughout the project
# ---------------------------------------------------------------------------

class Verdict:
    """Operational verdict labels for claim verification."""
    SUPPORTED = "Supported"
    CONTRADICTED = "Contradicted"
    INSUFFICIENT = "Insufficient Evidence"
    PARTIALLY_SUPPORTED = "Partially Supported"
    NOT_VERIFIABLE = "Not Verifiable"

    # Three core operational classes (preserved for 3-class benchmarks like FEVER)
    ALL = (SUPPORTED, CONTRADICTED, INSUFFICIENT)
    FIVE_LEVEL = (SUPPORTED, CONTRADICTED, INSUFFICIENT, PARTIALLY_SUPPORTED, NOT_VERIFIABLE)

    COLORS = {
        SUPPORTED: "#4CAF50",           # Green
        CONTRADICTED: "#F44336",        # Red
        INSUFFICIENT: "#FF9800",        # Amber
        PARTIALLY_SUPPORTED: "#3B82F6", # Blue
        NOT_VERIFIABLE: "#9CA3AF",      # Grey
    }

    ICONS = {
        SUPPORTED: "✅",
        CONTRADICTED: "❌",
        INSUFFICIENT: "⚠️",
        PARTIALLY_SUPPORTED: "🌓",
        NOT_VERIFIABLE: "❔",
    }
