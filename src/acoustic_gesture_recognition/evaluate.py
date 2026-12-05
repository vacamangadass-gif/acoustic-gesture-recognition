"""Leak-free dataset splitting, classification metrics, and evaluation figures."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold


def _get_field(record: Any, *names: str) -> str:
    """Read the first matching attribute or dict key from a record object."""
    for name in names:
        if isinstance(record, dict) and name in record and record[name] is not None:
            return str(record[name])
        if hasattr(record, name):
            val = getattr(record, name)
            if val is not None:
                return str(val)
    raise KeyError(f"Record is missing expected fields {names}: {record!r}")


def _resolve_group_attr(split_mode: str) -> tuple[str, ...]:
    """Map split_mode to record field names."""
    mode = split_mode.strip().lower()
    if mode in {"participant", "participant_id"}:
        return ("participant", "participant_id")
    if mode in {"round", "round_id"}:
        return ("round_id", "round")
    raise ValueError(f"Unsupported split_mode '{split_mode}'. Expected 'participant' or 'round'.")


def iter_loor_splits(
    records: Sequence[Any],
    n_splits: int | None = None,
    random_state: int = 42,
) -> list[tuple[list[Any], list[Any]]]:
    """Generate stratified Leave-One-Round-Out / Stratified K-Fold splits over real captures."""
    if not records:
        raise ValueError("Cannot split an empty record collection.")

    record_ids = [_get_field(rec, "sample_id") for rec in records]
    if len(set(record_ids)) != len(record_ids):
        raise ValueError("Duplicate sample_id detected in LOOR input records.")

    labels = [_get_field(rec, "gesture", "gesture_class") for rec in records]
    class_counts = Counter(labels)
    if len(class_counts) < 2:
        raise ValueError(
            f"Need at least 2 distinct gesture classes for LOOR split, got {dict(class_counts)}."
        )
    min_count = min(class_counts.values())
    if min_count < 2:
        raise ValueError(
            f"Need at least 2 samples per class for stratified LOOR split, got {dict(class_counts)}."
        )

    k = min(5, min_count) if n_splits is None else int(n_splits)
    if k < 2 or k > min_count:
        raise ValueError(
            f"Requested n_splits={k} is invalid for smallest class count {min_count}."
        )

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
    folds: list[tuple[list[Any], list[Any]]] = []
    seen_test_ids: set[str] = set()

    for tr_idx, te_idx in skf.split(np.zeros((len(records), 1)), labels):
        train_recs = [records[int(i)] for i in tr_idx]
        test_recs = [records[int(i)] for i in te_idx]
        train_ids = {record_ids[int(i)] for i in tr_idx}
        test_ids = {record_ids[int(i)] for i in te_idx}

        assert train_recs and test_recs, "Each LOOR fold must have non-empty train and test."
        assert train_ids.isdisjoint(test_ids), "Sample ID leakage detected in LOOR fold!"
        seen_test_ids.update(test_ids)
        folds.append((train_recs, test_recs))

    assert seen_test_ids == set(record_ids), "LOOR folds must cover all real records once."
    return folds


def split_by_group(
    records: Sequence[Any],
    split_mode: str = "participant",
    test_groups: Sequence[str] | None = None,
) -> tuple[list[Any], list[Any]]:
    """Split records into leak-free train/test subsets by participant, round_id, or loor."""
    if not records:
        raise ValueError("Cannot split an empty record collection.")

    if split_mode.strip().lower() == "loor":
        if test_groups is not None:
            selected_test = {str(g) for g in test_groups}
            train_recs = [r for r in records if _get_field(r, "sample_id") not in selected_test]
            test_recs = [r for r in records if _get_field(r, "sample_id") in selected_test]
            assert train_recs and test_recs, "Both train and test splits must be non-empty."
            train_ids = {_get_field(r, "sample_id") for r in train_recs}
            test_ids = {_get_field(r, "sample_id") for r in test_recs}
            assert train_ids.isdisjoint(test_ids), "Sample ID leakage detected in loor split!"
            return train_recs, test_recs
        return iter_loor_splits(records)[0]

    group_fields = _resolve_group_attr(split_mode)
    record_groups = [_get_field(rec, *group_fields) for rec in records]
    record_ids = [_get_field(rec, "sample_id") for rec in records]
    record_labels = [_get_field(rec, "gesture", "gesture_class") for rec in records]

    unique_groups = sorted(set(record_groups))
    if len(unique_groups) < 2:
        raise ValueError(
            f"Need at least 2 distinct '{split_mode}' groups for a leak-free split, "
            f"but found {len(unique_groups)}: {unique_groups}"
        )

    if test_groups is not None:
        selected_test = {str(g) for g in test_groups}
        unknown = selected_test - set(unique_groups)
        if unknown:
            raise ValueError(f"Requested test_groups {sorted(unknown)} not found in {unique_groups}.")
        if not selected_test or selected_test == set(unique_groups):
            raise ValueError("test_groups must be a proper non-empty subset of available groups.")
    else:
        all_labels = set(record_labels)
        target_test_count = min(max(1, round(len(unique_groups) * 0.3)), len(unique_groups) - 1)
        group_to_labels: dict[str, set[str]] = {g: set() for g in unique_groups}
        for grp, lbl in zip(record_groups, record_labels):
            group_to_labels[grp].add(lbl)

        # Prefer combinations (from the back, e.g. latest round/participant) that keep all classes in both splits.
        candidates = list(combinations(reversed(unique_groups), target_test_count))
        chosen: set[str] | None = None
        for comb in candidates:
            test_set = set(comb)
            train_set = set(unique_groups) - test_set
            test_lbls = set().union(*(group_to_labels[g] for g in test_set))
            train_lbls = set().union(*(group_to_labels[g] for g in train_set))
            if test_lbls == all_labels and train_lbls == all_labels:
                chosen = test_set
                break

        if chosen is None:
            # Fallback: maximize class coverage in both train and test.
            best_score = (-1, -1)
            for comb in candidates:
                test_set = set(comb)
                train_set = set(unique_groups) - test_set
                test_lbls = set().union(*(group_to_labels[g] for g in test_set))
                train_lbls = set().union(*(group_to_labels[g] for g in train_set))
                score = (len(train_lbls & test_lbls), len(train_lbls) + len(test_lbls))
                if score > best_score:
                    best_score = score
                    chosen = test_set
        assert chosen is not None
        selected_test = chosen

    train_records: list[Any] = []
    test_records: list[Any] = []
    train_ids: set[str] = set()
    test_ids: set[str] = set()
    train_groups_seen: set[str] = set()
    test_groups_seen: set[str] = set()

    for rec, sid, grp in zip(records, record_ids, record_groups):
        if grp in selected_test:
            test_records.append(rec)
            test_ids.add(sid)
            test_groups_seen.add(grp)
        else:
            train_records.append(rec)
            train_ids.add(sid)
            train_groups_seen.add(grp)

    assert train_records and test_records, "Both train and test splits must be non-empty."
    assert train_ids.isdisjoint(test_ids), "Sample ID leakage detected between train and test!"
    assert train_groups_seen.isdisjoint(test_groups_seen), (
        f"Group ID leakage detected for split_mode={split_mode}!"
    )
    return train_records, test_records


def compute_classification_metrics(
    y_true: Sequence[str] | np.ndarray,
    y_pred: Sequence[str] | np.ndarray,
    labels: Sequence[str],
    static_label: str = "G0",
    latencies_ms: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute overall, per-class, false-trigger, confusion matrix, and latency metrics."""
    y_t = np.asarray(y_true, dtype=str)
    y_p = np.asarray(y_pred, dtype=str)
    label_list = [str(lbl) for lbl in labels]

    if len(y_t) == 0 or len(y_t) != len(y_p):
        raise ValueError("y_true and y_pred must be non-empty sequences of equal length.")

    acc = float(accuracy_score(y_t, y_p))
    macro_f1 = float(f1_score(y_t, y_p, labels=label_list, average="macro", zero_division=0))
    prec, rec, f1_arr, sup = precision_recall_fscore_support(
        y_t, y_p, labels=label_list, zero_division=0
    )

    per_class = {
        lbl: {
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
            "support": int(s),
        }
        for lbl, p, r, f, s in zip(label_list, prec, rec, f1_arr, sup)
    }

    cm = confusion_matrix(y_t, y_p, labels=label_list).tolist()

    static_mask = y_t == static_label
    if np.any(static_mask):
        g0_false_trigger_rate: float | None = float(np.mean(y_p[static_mask] != static_label))
    else:
        g0_false_trigger_rate = None

    if latencies_ms is not None and len(latencies_ms) > 0:
        lat_arr = np.asarray(latencies_ms, dtype=np.float64)
        mean_latency_ms: float | None = float(np.mean(lat_arr))
        p95_latency_ms: float | None = float(np.percentile(lat_arr, 95))
    else:
        mean_latency_ms = None
        p95_latency_ms = None

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "labels": label_list,
        "per_class": per_class,
        "confusion_matrix": cm,
        "g0_false_trigger_rate": g0_false_trigger_rate,
        "mean_latency_ms": mean_latency_ms,
        "p95_latency_ms": p95_latency_ms,
        "n_samples": int(len(y_t)),
    }


def plot_confusion_matrix(
    cm: np.ndarray | Sequence[Sequence[int]],
    labels: Sequence[str],
    out_path: str | Path,
    title: str = "Held-Out Test Confusion Matrix",
) -> Path:
    """Save a crisp 160-DPI confusion matrix heatmap with counts and row percentages."""
    cm_arr = np.asarray(cm, dtype=np.float64)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_arr, np.where(row_sums > 0, row_sums, 1.0))

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Recall", fontsize=9)

    tick_idx = np.arange(len(labels))
    ax.set_xticks(tick_idx)
    ax.set_yticks(tick_idx)
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_yticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=11, labelpad=8)
    ax.set_ylabel("True Label", fontsize=11, labelpad=8)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)

    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            count = int(cm_arr[i, j])
            pct = cm_norm[i, j] * 100.0
            color = "white" if cm_norm[i, j] > 0.55 else "#1a1a1a"
            ax.text(
                j,
                i,
                f"{count}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=9.5,
                fontweight="bold" if i == j else "normal",
            )

    fig.tight_layout()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_ablation_comparison(
    ablation_results: dict[str, dict[str, Any]] | Sequence[dict[str, Any]],
    out_path: str | Path,
    title: str = "Ablation Study Comparison (Held-Out Test)",
) -> Path:
    """Plot Accuracy, Macro-F1, and G0 False Trigger Rate across model/feature/bg-sub ablations."""
    if isinstance(ablation_results, dict):
        entries = [{"name": k, **v} for k, v in ablation_results.items()]
    else:
        entries = list(ablation_results)

    if not entries:
        raise ValueError("ablation_results must be non-empty.")

    names = [str(e.get("label", e.get("name", f"Config {i}"))) for i, e in enumerate(entries)]
    accs = [float(e.get("accuracy", 0.0)) for e in entries]
    f1s = [float(e.get("macro_f1", 0.0)) for e in entries]
    ftrs = [
        float(e["g0_false_trigger_rate"]) if e.get("g0_false_trigger_rate") is not None else 0.0
        for e in entries
    ]
    has_ftr = any(e.get("g0_false_trigger_rate") is not None for e in entries)

    x = np.arange(len(names))
    width = 0.25 if has_ftr else 0.34

    fig, ax = plt.subplots(figsize=(max(8.5, 1.85 * len(names)), 5.4))
    if has_ftr:
        b1 = ax.bar(x - width, accs, width, label="Accuracy", color="#2b6cb0")
        b2 = ax.bar(x, f1s, width, label="Macro-F1", color="#2f855a")
        b3 = ax.bar(x + width, ftrs, width, label="G0 False Trigger Rate", color="#c53030")
        bars = [b1, b2, b3]
    else:
        b1 = ax.bar(x - width / 2, accs, width, label="Accuracy", color="#2b6cb0")
        b2 = ax.bar(x + width / 2, f1s, width, label="Macro-F1", color="#2f855a")
        bars = [b1, b2]

    for group in bars:
        for rect in group:
            h = rect.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(rect.get_x() + rect.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=16, ha="right", fontsize=9.0)
    ax.set_ylim(0.0, 1.22)
    ax.set_ylabel("Score / Rate", fontsize=10.5)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", ncol=3 if has_ftr else 2, frameon=True, fontsize=9)

    fig.tight_layout()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_failure_cases(
    failure_cases: Sequence[dict[str, Any]],
    out_path: str | Path,
    title: str = "Misclassified Held-Out Test Cases",
    max_cases: int = 4,
) -> Path:
    """Plot STFT spectrogram and background-subtracted echo map for misclassified test samples."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    cases = list(failure_cases)[:max_cases]
    if not cases:
        fig, ax = plt.subplots(figsize=(7.5, 3.0))
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            "No misclassified samples on the held-out test split (100% accuracy).",
            ha="center",
            va="center",
            fontsize=11.5,
            fontweight="bold",
            color="#2f855a",
            bbox={"boxstyle": "round,pad=0.6", "facecolor": "#f0fff4", "edgecolor": "#9ae6b4"},
        )
        ax.set_title(title, fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(target, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return target

    n_rows = len(cases)
    fig, axes = plt.subplots(n_rows, 2, figsize=(11.5, 3.2 * n_rows), squeeze=False)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)

    for row_idx, case in enumerate(cases):
        ax_stft = axes[row_idx, 0]
        ax_echo = axes[row_idx, 1]

        sid = case.get("sample_id", f"case_{row_idx}")
        t_lbl = case.get("true_label", "?")
        p_lbl = case.get("pred_label", "?")
        conf = float(case.get("confidence", 0.0))
        tag = "Misclassified" if str(t_lbl) != str(p_lbl) else "Boundary"

        stft_f = np.asarray(case.get("stft_freqs", []))
        stft_t = np.asarray(case.get("stft_times", []))
        stft_db = np.asarray(case.get("stft_mag_db", []))
        if stft_db.ndim == 2 and stft_db.size > 0 and len(stft_f) == stft_db.shape[0]:
            vmax = float(np.percentile(stft_db, 99.0))
            vmin = vmax - 45.0
            ax_stft.pcolormesh(
                stft_t,
                stft_f / 1000.0,
                stft_db,
                shading="auto",
                cmap="inferno",
                vmin=vmin,
                vmax=vmax,
            )
            ax_stft.set_xlabel("Time (s)", fontsize=9)
            ax_stft.set_ylabel("Freq (kHz)", fontsize=9)
        else:
            resized = np.asarray(case.get("resized_stft", np.zeros((32, 32))))
            ax_stft.imshow(resized, origin="lower", aspect="auto", cmap="inferno")
            ax_stft.set_xlabel("Time Bin", fontsize=9)
            ax_stft.set_ylabel("Freq Bin", fontsize=9)
        ax_stft.set_title(
            f"{sid} | {tag} | True: {t_lbl} -> Pred: {p_lbl} (conf={conf:.2f}) | STFT",
            fontsize=9.5,
            fontweight="bold",
        )

        echo_map = np.asarray(case.get("echo_diff_map", []))
        echo_d = np.asarray(case.get("echo_dists_m", []))
        frame_t = np.asarray(case.get("frame_times_s", []))
        if echo_map.ndim == 2 and echo_map.size > 0 and len(echo_d) > 0:
            if len(frame_t) != echo_map.shape[0]:
                frame_t = np.arange(echo_map.shape[0], dtype=np.float64) * 0.1
            ax_echo.pcolormesh(
                frame_t,
                echo_d,
                echo_map.T,
                shading="auto",
                cmap="viridis",
            )
            ax_echo.set_xlabel("Frame Time (s)", fontsize=9)
            ax_echo.set_ylabel("Range (m)", fontsize=9)
        else:
            ax_echo.text(0.5, 0.5, "No echo map available", ha="center", va="center", fontsize=9.5)
        ax_echo.set_title(f"{sid} | Echo Diff Map (m vs s)", fontsize=10, fontweight="bold")

    fig.tight_layout()
    fig.savefig(target, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return target
