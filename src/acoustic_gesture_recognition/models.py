"""Classifier construction, group-aware tuning, thresholding, and persistence."""

from __future__ import annotations

import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_classifier(model_type: str = "svm", **params: Any) -> Pipeline:
    """Build a scikit-learn scaling + classifier pipeline for ``svm`` or ``knn``."""
    kind = model_type.strip().lower()
    if kind == "svm":
        svm_params = {"probability": True, "random_state": 42}
        svm_params.update(params)
        clf = SVC(**svm_params)
    elif kind == "knn":
        clf = KNeighborsClassifier(**params)
    else:
        raise ValueError(f"Unsupported model_type '{model_type}'. Expected 'svm' or 'knn'.")
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def _strip_clf_prefix(params: dict[str, Any]) -> dict[str, Any]:
    """Strip the ``clf__`` pipeline prefix from GridSearchCV parameter names."""
    return {k.removeprefix("clf__"): v for k, v in params.items()}


def _build_cv_splits(
    y_train: np.ndarray,
    groups_train: np.ndarray,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], bool]:
    """Create valid inner CV splits using GroupKFold, with StratifiedKFold fallback."""
    n_samples = len(y_train)
    unique_groups = np.unique(groups_train)

    if len(unique_groups) >= 2:
        n_splits = min(5, len(unique_groups))
        gkf = GroupKFold(n_splits=n_splits)
        candidate_splits = list(gkf.split(np.zeros((n_samples, 1)), y_train, groups_train))
        # Ensure every training fold contains at least 2 classes so classifiers can fit.
        valid_group_splits = all(
            len(np.unique(y_train[tr])) >= 2 and len(tr) > 0 and len(va) > 0
            for tr, va in candidate_splits
        )
        if valid_group_splits:
            return candidate_splits, True
        warnings.warn(
            "GroupKFold produced a fold with fewer than 2 classes; "
            "falling back to StratifiedKFold.",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        warnings.warn(
            f"Only {len(unique_groups)} unique group(s) in training data; "
            "falling back to StratifiedKFold.",
            RuntimeWarning,
            stacklevel=2,
        )

    class_counts = Counter(y_train.tolist())
    min_count = min(class_counts.values()) if class_counts else 0
    if min_count < 2:
        return [], False

    n_splits = min(5, min_count)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    return list(skf.split(np.zeros((n_samples, 1)), y_train)), False


def _default_param_grid(model_type: str, min_train_fold_size: int) -> list[dict[str, Any]] | dict[str, Any]:
    """Return the hyperparameter search grid for the requested model type."""
    kind = model_type.strip().lower()
    if kind == "svm":
        return [
            {
                "clf__kernel": ["rbf"],
                "clf__C": [0.1, 1.0, 10.0, 50.0],
                "clf__gamma": ["scale", "auto"],
            },
            {
                "clf__kernel": ["linear"],
                "clf__C": [0.1, 1.0, 10.0, 50.0],
            },
        ]
    if kind == "knn":
        neighbor_choices = [k for k in (1, 3, 5, 7, 9) if k <= max(1, min_train_fold_size)]
        if not neighbor_choices:
            neighbor_choices = [1]
        return {
            "clf__n_neighbors": neighbor_choices,
            "clf__weights": ["uniform", "distance"],
            "clf__metric": ["euclidean", "manhattan"],
        }
    raise ValueError(f"Unsupported model_type '{model_type}'. Expected 'svm' or 'knn'.")


def _compute_oof_probabilities(
    model_type: str,
    best_clf_params: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    classes: list[str],
) -> np.ndarray | None:
    """Compute aligned out-of-fold probability estimates using the selected parameters."""
    if not cv_splits:
        return None

    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    oof_probs = np.zeros((len(y_train), len(classes)), dtype=np.float64)
    covered = np.zeros(len(y_train), dtype=bool)

    for tr_idx, va_idx in cv_splits:
        est = build_classifier(model_type, **best_clf_params)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="The `probability` parameter was deprecated.*",
                category=FutureWarning,
            )
            est.fit(X_train[tr_idx], y_train[tr_idx])
        fold_probs = est.predict_proba(X_train[va_idx])
        fold_classes = list(est.named_steps["clf"].classes_)
        for col_i, cls_name in enumerate(fold_classes):
            if cls_name in class_to_idx:
                oof_probs[va_idx, class_to_idx[cls_name]] = fold_probs[:, col_i]
        covered[va_idx] = True

    if not np.all(covered):
        return None
    return oof_probs


def _select_static_threshold(
    oof_probs: np.ndarray | None,
    y_train: np.ndarray,
    classes: list[str],
    static_label: str = "G0",
) -> float:
    """Select confidence threshold for rejecting low-confidence predictions to ``static_label``."""
    if oof_probs is None or static_label not in classes:
        return 0.5
    if not np.any(y_train == static_label) or not np.any(y_train != static_label):
        return 0.5

    classes_arr = np.asarray(classes, dtype=str)
    best_idx = np.argmax(oof_probs, axis=1)
    confs = oof_probs[np.arange(len(y_train)), best_idx]
    raw_preds = classes_arr[best_idx]
    static_mask = y_train == static_label

    best_threshold = 0.5
    best_score = -np.inf

    for thr in np.linspace(0.30, 0.85, 23):
        preds = raw_preds.copy()
        reject_mask = (preds != static_label) & (confs < thr)
        preds[reject_mask] = static_label

        macro_f1 = float(f1_score(y_train, preds, labels=classes, average="macro", zero_division=0))
        false_trigger = float(np.mean(preds[static_mask] != static_label))
        # Balance overall Macro-F1 against false triggers on static background, with slight tie-break near 0.5.
        score = macro_f1 - 0.15 * false_trigger - 1e-4 * abs(float(thr) - 0.5)
        if score > best_score:
            best_score = score
            best_threshold = float(thr)

    return round(best_threshold, 4)


def tune_and_fit(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    model_type: str = "svm",
    static_label: str = "G0",
    feature_mode: str = "handcrafted",
    use_bg_sub: bool = True,
) -> dict[str, Any]:
    """Tune hyperparameters via inner GroupKFold CV and fit on the training set only."""
    X_arr = np.asarray(X_train, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=str)
    groups_arr = np.asarray(groups_train, dtype=str)

    if X_arr.ndim != 2 or len(X_arr) == 0:
        raise ValueError("X_train must be a non-empty 2D feature array.")
    if len(X_arr) != len(y_arr) or len(X_arr) != len(groups_arr):
        raise ValueError("X_train, y_train, and groups_train must have matching lengths.")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X_train contains non-finite (NaN/Inf) values.")
    if len(np.unique(y_arr)) < 2:
        raise ValueError("Training set must contain at least 2 distinct classes.")

    cv_splits, used_group_cv = _build_cv_splits(y_arr, groups_arr)
    kind = model_type.strip().lower()

    if cv_splits:
        min_fold_train = min(len(tr) for tr, _ in cv_splits)
        param_grid = _default_param_grid(kind, min_fold_train)
        search = GridSearchCV(
            estimator=build_classifier(kind),
            param_grid=param_grid,
            cv=cv_splits,
            scoring="f1_macro",
            refit=True,
            n_jobs=1,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="The `probability` parameter was deprecated.*",
                category=FutureWarning,
            )
            search.fit(X_arr, y_arr)
        best_pipeline = search.best_estimator_
        best_params = _strip_clf_prefix(search.best_params_)
        cv_best_score = float(search.best_score_)
    else:
        warnings.warn(
            "Insufficient per-class samples for cross-validation; fitting default hyperparameters.",
            RuntimeWarning,
            stacklevel=2,
        )
        best_params = {"kernel": "rbf", "C": 1.0, "gamma": "scale"} if kind == "svm" else {"n_neighbors": 1}
        best_pipeline = build_classifier(kind, **best_params)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="The `probability` parameter was deprecated.*",
                category=FutureWarning,
            )
            best_pipeline.fit(X_arr, y_arr)
        cv_best_score = float("nan")

    classes = [str(c) for c in best_pipeline.named_steps["clf"].classes_]
    oof_probs = _compute_oof_probabilities(kind, best_params, X_arr, y_arr, cv_splits, classes)
    static_threshold = _select_static_threshold(oof_probs, y_arr, classes, static_label=static_label)

    return {
        "pipeline": best_pipeline,
        "model_type": kind,
        "best_params": best_params,
        "static_threshold": float(static_threshold),
        "static_label": static_label,
        "classes": classes,
        "feature_mode": feature_mode,
        "use_bg_sub": bool(use_bg_sub),
        "used_group_cv": used_group_cv,
        "cv_best_score": cv_best_score if np.isfinite(cv_best_score) else None,
    }


def predict_with_threshold(
    bundle: dict[str, Any],
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Predict gesture classes with static-rejection thresholding and measure latency (ms/sample)."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[None, :]
    if X_arr.ndim != 2 or len(X_arr) == 0:
        raise ValueError("X must be a non-empty 1D or 2D array.")

    pipeline: Pipeline = bundle["pipeline"]
    classes = np.asarray(bundle.get("classes", pipeline.named_steps["clf"].classes_), dtype=str)
    static_label = str(bundle.get("static_label", "G0"))
    threshold = float(bundle.get("static_threshold", 0.5))

    t0 = time.perf_counter()
    prob_matrix = pipeline.predict_proba(X_arr)
    best_idx = np.argmax(prob_matrix, axis=1)
    confidences = prob_matrix[np.arange(len(X_arr)), best_idx]
    pred_labels = classes[best_idx].copy()

    if static_label in set(classes.tolist()):
        reject_mask = (pred_labels != static_label) & (confidences < threshold)
        pred_labels[reject_mask] = static_label

    elapsed_ms_per_sample = ((time.perf_counter() - t0) * 1000.0) / float(len(X_arr))
    return pred_labels, confidences, prob_matrix, float(elapsed_ms_per_sample)


def save_model_bundle(bundle: dict[str, Any], path: str | Path) -> Path:
    """Persist a trained model bundle to disk using joblib."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    return out_path


def load_model_bundle(path: str | Path) -> dict[str, Any]:
    """Load a persisted model bundle from disk using joblib."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Model bundle not found: {in_path}")
    return joblib.load(in_path)
