"""
CPU-compatible scikit-learn meta-classifiers for hallucination risk prediction (Phase 6).

Supports:
  - Logistic Regression (interpretable default baseline)
  - Random Forest
  - Gradient Boosting

Preprocessing (median imputation + standard scaling) lives strictly inside an
``sklearn.pipeline.Pipeline`` fitted ONLY on training splits. Saved artifacts store
feature names, schema version, model metadata, and split provenance, and reject
incompatible inference feature schemas explicitly.
"""

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from verification.risk.feature_extractor import FEATURE_NAMES, FEATURE_SCHEMA_VERSION


def _features_to_row(feature_dict: dict[str, Any], feature_names: tuple[str, ...]) -> list[float]:
    row: list[float] = []
    for name in feature_names:
        val = feature_dict.get(name)
        if val is None or isinstance(val, bool):
            row.append(float("nan") if val is None else (1.0 if val else 0.0))
        else:
            try:
                f = float(val)
                row.append(f if np.isfinite(f) else float("nan"))
            except (TypeError, ValueError):
                row.append(float("nan"))
    return row


class RiskMetaClassifier:
    """
    Wrapper around a leakage-free sklearn Pipeline for claim-level risk classification.
    """

    SUPPORTED_MODELS = ("logistic_regression", "random_forest", "gradient_boosting")

    def __init__(
        self,
        model_type: str = "logistic_regression",
        feature_names: Optional[tuple[str, ...] | list[str]] = None,
        random_state: int = 42,
        class_weight: Optional[Literal["balanced"]] = "balanced",
    ):
        if model_type not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported model_type '{model_type}'. Choose from {self.SUPPORTED_MODELS}."
            )
        self.model_type = model_type
        self.feature_names: tuple[str, ...] = tuple(feature_names) if feature_names else FEATURE_NAMES
        self.schema_version: str = FEATURE_SCHEMA_VERSION
        self.random_state = random_state
        self.class_weight = class_weight
        self.is_fitted: bool = False
        self.training_metadata: dict[str, Any] = {}
        self.pipeline: Pipeline = self._build_pipeline()

    def _build_pipeline(self) -> Pipeline:
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        if self.model_type == "logistic_regression":
            clf = LogisticRegression(
                random_state=self.random_state,
                class_weight=self.class_weight,
                max_iter=1000,
                solver="lbfgs",
            )
            return Pipeline([("imputer", imputer), ("scaler", StandardScaler()), ("classifier", clf)])
        elif self.model_type == "random_forest":
            clf = RandomForestClassifier(
                n_estimators=100,
                max_depth=6,
                min_samples_leaf=2,
                random_state=self.random_state,
                class_weight=self.class_weight,
                n_jobs=1,
            )
            return Pipeline([("imputer", imputer), ("classifier", clf)])
        else:
            clf = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.08,
                random_state=self.random_state,
            )
            return Pipeline([("imputer", imputer), ("classifier", clf)])

    def fit(
        self,
        train_features: list[dict[str, Any]],
        y_train: list[int],
        dataset_name: str = "unspecified",
        dataset_version: str = "unspecified",
    ) -> "RiskMetaClassifier":
        """Fit preprocessing + estimator strictly on training samples."""
        if not train_features or len(train_features) != len(y_train):
            raise ValueError("train_features and y_train must be non-empty and equal length.")

        unique_classes = sorted({int(y) for y in y_train})
        if len(unique_classes) < 2:
            raise ValueError(f"Training data must contain both classes (0 and 1), found {unique_classes}.")

        X = np.array([_features_to_row(f, self.feature_names) for f in train_features], dtype=np.float64)
        y = np.array([int(v) for v in y_train], dtype=np.int64)

        fit_params: dict[str, Any] = {}
        if self.model_type == "gradient_boosting" and self.class_weight == "balanced":
            n_total = len(y)
            n_pos = int((y == 1).sum())
            n_neg = max(1, n_total - n_pos)
            w_pos = n_total / (2.0 * max(1, n_pos))
            w_neg = n_total / (2.0 * n_neg)
            sample_weights = np.where(y == 1, w_pos, w_neg)
            fit_params["classifier__sample_weight"] = sample_weights

        self.pipeline.fit(X, y, **fit_params)
        self.is_fitted = True
        self.training_metadata = {
            "model_type": self.model_type,
            "schema_version": self.schema_version,
            "feature_count": len(self.feature_names),
            "feature_names": list(self.feature_names),
            "train_samples": len(y),
            "positive_samples": int((y == 1).sum()),
            "negative_samples": int((y == 0).sum()),
            "random_state": self.random_state,
            "class_weight": self.class_weight,
            "dataset_name": dataset_name,
            "dataset_version": dataset_version,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "experimental_small_dataset": len(y) < 50,
        }
        return self

    def _validate_features(self, feature_dicts: list[dict[str, Any]]) -> None:
        if not self.is_fitted:
            raise RuntimeError("RiskMetaClassifier must be fitted before inference.")
        for fd in feature_dicts:
            sv = fd.get("schema_version")
            if sv is not None and sv != self.schema_version:
                raise ValueError(
                    f"Incompatible feature schema '{sv}'; expected '{self.schema_version}'."
                )
            missing_keys = [name for name in self.feature_names if name not in fd]
            if missing_keys:
                raise ValueError(
                    f"Feature dictionary missing required schema keys: {missing_keys[:5]}"
                )

    def predict_raw_scores(self, feature_dicts: list[dict[str, Any]]) -> list[float]:
        """Return uncalibrated model positive-class probability scores [0, 1]."""
        if not feature_dicts:
            return []
        self._validate_features(feature_dicts)
        X = np.array([_features_to_row(f, self.feature_names) for f in feature_dicts], dtype=np.float64)
        probs = self.pipeline.predict_proba(X)[:, 1]
        return [float(p) for p in probs]

    def predict_raw_score(self, feature_dict: dict[str, Any]) -> float:
        return self.predict_raw_scores([feature_dict])[0]

    def save(self, artifact_dir: Path) -> Path:
        """Persist trained model artifact and metadata manifest safely."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted RiskMetaClassifier.")
        artifact_dir = Path(artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        model_path = artifact_dir / "risk_meta_classifier.pkl"
        meta_path = artifact_dir / "risk_meta_metadata.json"

        with open(model_path, "wb") as f:
            pickle.dump(
                {
                    "model_type": self.model_type,
                    "feature_names": self.feature_names,
                    "schema_version": self.schema_version,
                    "random_state": self.random_state,
                    "class_weight": self.class_weight,
                    "training_metadata": self.training_metadata,
                    "pipeline": self.pipeline,
                },
                f,
            )
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self.training_metadata, f, indent=2)
        return model_path

    @classmethod
    def load(cls, artifact_dir_or_file: Path) -> "RiskMetaClassifier":
        """Load a previously saved RiskMetaClassifier artifact safely."""
        p = Path(artifact_dir_or_file)
        model_path = p / "risk_meta_classifier.pkl" if p.is_dir() else p
        if not model_path.exists():
            raise FileNotFoundError(f"Risk meta-classifier artifact not found: {model_path}")

        try:
            with open(model_path, "rb") as f:
                payload = pickle.load(f)
        except Exception as e:
            raise ValueError(f"Invalid or unreadable risk meta-classifier artifact ({model_path}): {e}") from e

        if not isinstance(payload, dict):
            raise ValueError(f"Malformed risk meta-classifier artifact ({model_path}): expected dict payload.")

        required_keys = ("model_type", "feature_names", "pipeline")
        missing = [k for k in required_keys if k not in payload]
        if missing:
            raise ValueError(f"Malformed risk meta-classifier artifact ({model_path}): missing keys {missing}")

        schema_ver = payload.get("schema_version")
        if schema_ver != FEATURE_SCHEMA_VERSION:
            raise ValueError(
                f"Saved model schema '{schema_ver}' is incompatible with current '{FEATURE_SCHEMA_VERSION}'."
            )

        feature_names = tuple(payload["feature_names"])
        unknown_feats = [fn for fn in feature_names if fn not in FEATURE_NAMES]
        if not feature_names or unknown_feats:
            raise ValueError(
                f"Saved model feature_names incompatible with current schema '{FEATURE_SCHEMA_VERSION}': {unknown_feats[:5]}"
            )

        pipeline = payload["pipeline"]
        if not hasattr(pipeline, "predict_proba"):
            raise ValueError(f"Malformed risk meta-classifier artifact ({model_path}): pipeline lacks predict_proba.")

        obj = cls(
            model_type=payload["model_type"],
            feature_names=feature_names,
            random_state=payload.get("random_state", 42),
            class_weight=payload.get("class_weight", "balanced"),
        )
        obj.schema_version = schema_ver
        obj.pipeline = pipeline
        obj.training_metadata = payload.get("training_metadata", {})
        obj.is_fitted = True
        return obj

