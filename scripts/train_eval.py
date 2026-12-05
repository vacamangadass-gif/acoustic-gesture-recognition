"""Train, tune, ablate, and evaluate acoustic gesture classifiers with leak-free splits."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from acoustic_gesture_recognition.augment import augment_training_sample
from acoustic_gesture_recognition.evaluate import (
    compute_classification_metrics,
    iter_loor_splits,
    plot_ablation_comparison,
    plot_confusion_matrix,
    plot_failure_cases,
    split_by_group,
)
from acoustic_gesture_recognition.features import extract_features
from acoustic_gesture_recognition.io_utils import SampleRecord, load_phyphox_zip
from acoustic_gesture_recognition.models import (
    predict_with_threshold,
    save_model_bundle,
    tune_and_fit,
)
from acoustic_gesture_recognition.preprocess import PreprocessConfig, preprocess_sample


def _discover_zips(dataset_dir: Path) -> list[Path]:
    """Find all .zip recordings under dataset_dir in deterministic order."""
    if not dataset_dir.exists():
        return []
    return sorted(p for p in dataset_dir.rglob("*.zip") if p.is_file())


def _group_id_for_mode(rec: SampleRecord, split_mode: str) -> str:
    if split_mode == "participant":
        return rec.participant
    if split_mode == "round":
        return rec.round_id
    return rec.sample_id


def _is_augmented(rec: SampleRecord) -> bool:
    return bool(rec.metadata.get("is_augmented", False))


def _prepare_augmented_training_records(
    train_real: list[SampleRecord],
    test_real_ids: set[str],
    n_aug: int,
    seed: int,
    group_by_mode: str,
    prep_feat_cache: dict[tuple[str, bool], tuple[Any, Any]],
) -> tuple[list[SampleRecord], np.ndarray]:
    """Augment train_real ONLY while strictly guarding against test leakage."""
    train_real_ids = {r.sample_id for r in train_real}
    assert train_real_ids.isdisjoint(test_real_ids), (
        "Leakage detected: train_real and test_real share sample IDs!"
    )

    train_all: list[SampleRecord] = []
    groups: list[str] = []

    distinct_split_groups = {_group_id_for_mode(r, group_by_mode) for r in train_real}
    use_parent_capture_group = (group_by_mode == "loor") or (len(distinct_split_groups) < 2)

    for rec in train_real:
        assert not _is_augmented(rec), f"Unexpected augmented record in train_real: {rec.sample_id}"
        parent_grp = rec.sample_id if use_parent_capture_group else _group_id_for_mode(rec, group_by_mode)
        train_all.append(rec)
        groups.append(parent_grp)

        if n_aug > 0:
            rec_seed = (seed + zlib.crc32(rec.sample_id.encode("utf-8"))) % (2**31 - 1)
            rng = np.random.default_rng(rec_seed)
            aug_records = augment_training_sample(rec, rng, n_aug=n_aug)
            qc_cfg = PreprocessConfig(use_bg_sub=True)
            for aug in aug_records:
                assert aug.sample_id not in test_real_ids, (
                    f"Augmented ID {aug.sample_id} collides with held-out test set!"
                )
                assert aug.sample_id not in train_real_ids, (
                    f"Augmented ID {aug.sample_id} collides with real sample ID!"
                )
                cache_key = (aug.sample_id, True)
                if cache_key in prep_feat_cache:
                    prep_ok = prep_feat_cache[cache_key][0].quality_ok
                else:
                    prep_aug = preprocess_sample(aug, qc_cfg)
                    prep_ok = prep_aug.quality_ok
                    if prep_ok:
                        prep_feat_cache[cache_key] = (prep_aug, extract_features(prep_aug, qc_cfg))
                if prep_ok:
                    train_all.append(aug)
                    groups.append(parent_grp)

    train_all_ids = {r.sample_id for r in train_all}
    assert train_all_ids.isdisjoint(test_real_ids), (
        "Leakage detected: training set (including augmentations) overlaps test_real!"
    )
    if use_parent_capture_group:
        assert set(groups).isdisjoint(test_real_ids), (
            "Leakage detected: training parent groups overlap test_real!"
        )
    return train_all, np.asarray(groups, dtype=str)


def _extract_feature_matrices(
    records: list[SampleRecord],
    use_bg_sub: bool,
    cache: dict[tuple[str, bool], tuple[Any, Any]] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[Any], list[str]]:
    """Preprocess records and extract both handcrafted and stft_flat feature matrices."""
    cfg = PreprocessConfig(use_bg_sub=use_bg_sub)
    hc_rows: list[np.ndarray] = []
    stft_rows: list[np.ndarray] = []
    preps: list[Any] = []
    feature_names: list[str] = []

    for rec in records:
        cache_key = (rec.sample_id, bool(use_bg_sub))
        if cache is not None and cache_key in cache:
            prep, feat = cache[cache_key]
        else:
            prep = preprocess_sample(rec, cfg)
            feat = extract_features(prep, cfg)
            if cache is not None:
                cache[cache_key] = (prep, feat)
        hc_rows.append(np.asarray(feat.handcrafted_vector, dtype=np.float64))
        stft_rows.append(np.asarray(feat.stft_flat_vector, dtype=np.float64))
        preps.append(prep)
        if not feature_names:
            feature_names = list(feat.feature_names)

    return np.vstack(hc_rows), np.vstack(stft_rows), preps, feature_names


def _config_specs(n_aug: int) -> list[tuple[str, str, str, str, bool, int, str]]:
    """Return main + ablation 1 (bg_sub) + ablation 2 (clf/feat) + ablation 3 (aug) specs."""
    aug_tag = f"Aug{n_aug}" if n_aug > 0 else "RealOnly"
    specs = [
        (
            "svm_handcrafted_bg_on",
            f"SVM + HC + BG-Sub ({aug_tag})",
            "svm",
            "handcrafted",
            True,
            n_aug,
            "main",
        ),
        (
            "svm_handcrafted_bg_off",
            f"SVM + HC + No-BG ({aug_tag})",
            "svm",
            "handcrafted",
            False,
            n_aug,
            "ablation1_bg_sub",
        ),
        (
            "knn_handcrafted_bg_on",
            f"k-NN + HC + BG-Sub ({aug_tag})",
            "knn",
            "handcrafted",
            True,
            n_aug,
            "ablation2_clf_feat",
        ),
        (
            "svm_stft_flat_bg_on",
            f"SVM + STFT + BG-Sub ({aug_tag})",
            "svm",
            "stft_flat",
            True,
            n_aug,
            "ablation2_clf_feat",
        ),
        (
            "knn_stft_flat_bg_on",
            f"k-NN + STFT + BG-Sub ({aug_tag})",
            "knn",
            "stft_flat",
            True,
            n_aug,
            "ablation2_clf_feat",
        ),
        (
            "svm_handcrafted_bg_on_aug0",
            "SVM + HC + BG-Sub (Real-Only)",
            "svm",
            "handcrafted",
            True,
            0,
            "ablation3_augment",
        ),
    ]
    return specs


def _select_failure_or_boundary_cases(
    test_recs: list[SampleRecord],
    test_preps: list[Any],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confs: np.ndarray,
    max_cases: int = 4,
) -> list[dict[str, Any]]:
    """Collect misclassified samples, or lowest-confidence real boundary samples if 100% accurate."""
    misclassified: list[tuple[float, dict[str, Any]]] = []
    boundary: list[tuple[float, dict[str, Any]]] = []

    for rec, prep, t_lbl, p_lbl, conf in zip(test_recs, test_preps, y_true, y_pred, confs):
        case = {
            "sample_id": rec.sample_id,
            "true_label": str(t_lbl),
            "pred_label": str(p_lbl),
            "confidence": float(conf),
            "stft_freqs": prep.stft_freqs,
            "stft_times": prep.stft_times,
            "stft_mag_db": prep.stft_mag_db,
            "resized_stft": prep.resized_stft,
            "echo_dists_m": prep.echo_dists_m,
            "echo_diff_map": prep.echo_diff_map,
            "frame_times_s": prep.frame_times_s,
        }
        if str(t_lbl) != str(p_lbl):
            misclassified.append((float(conf), case))
        else:
            boundary.append((float(conf), case))

    if misclassified:
        misclassified.sort(key=lambda item: item[0])
        return [c for _, c in misclassified[:max_cases]]

    boundary.sort(key=lambda item: item[0])
    return [c for _, c in boundary[:max_cases]]


def _run_loor_mode(
    valid_records: list[SampleRecord],
    rejected_info: list[dict[str, Any]],
    out_dir: Path,
    model_out: Path | None,
    static_label: str,
    n_aug: int,
    seed: int,
) -> dict[str, Any]:
    """Run stratified LOOR out-of-fold evaluation across all real captures + final fit."""
    out_dir.mkdir(parents=True, exist_ok=True)
    folds = iter_loor_splits(valid_records, random_state=seed)
    all_labels = sorted({r.gesture for r in valid_records})
    prep_feat_cache: dict[tuple[str, bool], tuple[Any, Any]] = {}

    # Pre-cache real records under bg_on=True and bg_on=False
    _, _, _, feature_names = _extract_feature_matrices(valid_records, use_bg_sub=True, cache=prep_feat_cache)
    _extract_feature_matrices(valid_records, use_bg_sub=False, cache=prep_feat_cache)

    fold_records_meta: list[dict[str, Any]] = []
    fold_augmented_data: dict[tuple[int, int], tuple[list[SampleRecord], np.ndarray]] = {}

    for fold_idx, (train_real, test_real) in enumerate(folds):
        test_real_ids = {r.sample_id for r in test_real}
        train_real_ids = {r.sample_id for r in train_real}
        assert train_real_ids.isdisjoint(test_real_ids)
        for tr in test_real:
            assert not _is_augmented(tr)

        aug_train_n, aug_groups_n = _prepare_augmented_training_records(
            train_real=train_real,
            test_real_ids=test_real_ids,
            n_aug=n_aug,
            seed=seed,
            group_by_mode="loor",
            prep_feat_cache=prep_feat_cache,
        )
        fold_augmented_data[(fold_idx, n_aug)] = (aug_train_n, aug_groups_n)

        if n_aug != 0:
            aug_train_0, aug_groups_0 = _prepare_augmented_training_records(
                train_real=train_real,
                test_real_ids=test_real_ids,
                n_aug=0,
                seed=seed,
                group_by_mode="loor",
                prep_feat_cache=prep_feat_cache,
            )
            fold_augmented_data[(fold_idx, 0)] = (aug_train_0, aug_groups_0)

        fold_records_meta.append(
            {
                "fold": fold_idx + 1,
                "train_real_count": len(train_real),
                "train_total_count": len(aug_train_n),
                "test_real_count": len(test_real),
                "train_real_ids": sorted(train_real_ids),
                "test_real_ids": sorted(test_real_ids),
                "zero_sample_overlap": True,
                "zero_parent_overlap": True,
            }
        )

    ablations: dict[str, dict[str, Any]] = {}
    main_oof_recs: list[SampleRecord] = []
    main_oof_preps: list[Any] = []
    main_oof_true: list[str] = []
    main_oof_pred: list[str] = []
    main_oof_conf: list[float] = []
    main_oof_details: list[dict[str, Any]] = []

    for key, label, model_type, feat_mode, bg_flag, cfg_n_aug, abl_group in _config_specs(n_aug):
        if cfg_n_aug == 0 and n_aug == 0 and "svm_handcrafted_bg_on" in ablations:
            base = dict(ablations["svm_handcrafted_bg_on"])
            base["name"] = key
            base["label"] = label
            base["ablation_group"] = abl_group
            ablations[key] = base
            continue

        oof_true: list[str] = []
        oof_pred: list[str] = []
        oof_confs: list[float] = []
        oof_latencies: list[float] = []
        fold_cv_scores: list[float] = []

        for fold_idx, (_, test_real) in enumerate(folds):
            train_recs_fold, groups_train_fold = fold_augmented_data[(fold_idx, cfg_n_aug)]
            X_tr_hc, X_tr_stft, _, _ = _extract_feature_matrices(
                train_recs_fold, use_bg_sub=bg_flag, cache=prep_feat_cache
            )
            X_te_hc, X_te_stft, test_preps_fold, _ = _extract_feature_matrices(
                test_real, use_bg_sub=bg_flag, cache=prep_feat_cache
            )
            X_tr = X_tr_hc if feat_mode == "handcrafted" else X_tr_stft
            X_te = X_te_hc if feat_mode == "handcrafted" else X_te_stft
            y_tr = np.asarray([r.gesture for r in train_recs_fold], dtype=str)
            y_te = np.asarray([r.gesture for r in test_real], dtype=str)

            bundle = tune_and_fit(
                X_train=X_tr,
                y_train=y_tr,
                groups_train=groups_train_fold,
                model_type=model_type,
                static_label=static_label,
                feature_mode=feat_mode,
                use_bg_sub=bg_flag,
            )
            if bundle.get("cv_best_score") is not None:
                fold_cv_scores.append(float(bundle["cv_best_score"]))

            y_pred_fold, confs_fold, _, _ = predict_with_threshold(bundle, X_te)
            for i in range(len(test_real)):
                _, _, _, single_ms = predict_with_threshold(bundle, X_te[i : i + 1])
                oof_latencies.append(float(single_ms))

                t_lbl = str(y_te[i])
                p_lbl = str(y_pred_fold[i])
                c_val = float(confs_fold[i])
                oof_true.append(t_lbl)
                oof_pred.append(p_lbl)
                oof_confs.append(c_val)

                if key == "svm_handcrafted_bg_on":
                    main_oof_recs.append(test_real[i])
                    main_oof_preps.append(test_preps_fold[i])
                    main_oof_true.append(t_lbl)
                    main_oof_pred.append(p_lbl)
                    main_oof_conf.append(c_val)
                    main_oof_details.append(
                        {
                            "sample_id": test_real[i].sample_id,
                            "fold": fold_idx + 1,
                            "true_label": t_lbl,
                            "pred_label": p_lbl,
                            "confidence": round(c_val, 4),
                            "latency_ms": round(float(single_ms), 4),
                            "correct": bool(t_lbl == p_lbl),
                        }
                    )

        assert len(oof_true) == len(valid_records), "OOF predictions must cover all real records."
        metrics = compute_classification_metrics(
            y_true=oof_true,
            y_pred=oof_pred,
            labels=all_labels,
            static_label=static_label,
            latencies_ms=oof_latencies,
        )
        ablations[key] = {
            "name": key,
            "label": label,
            "ablation_group": abl_group,
            "model_type": model_type,
            "feature_mode": feat_mode,
            "use_bg_sub": bool(bg_flag),
            "n_aug": int(cfg_n_aug),
            "cv_mean_score": float(np.mean(fold_cv_scores)) if fold_cv_scores else None,
            **metrics,
        }

    # Train final deployment model on all valid real captures + train-only augmentation.
    all_train_recs, all_parent_groups = _prepare_augmented_training_records(
        train_real=valid_records,
        test_real_ids=set(),
        n_aug=n_aug,
        seed=seed,
        group_by_mode="loor",
        prep_feat_cache=prep_feat_cache,
    )
    X_full_hc, _, _, _ = _extract_feature_matrices(
        all_train_recs, use_bg_sub=True, cache=prep_feat_cache
    )
    y_full = np.asarray([r.gesture for r in all_train_recs], dtype=str)
    final_bundle = tune_and_fit(
        X_train=X_full_hc,
        y_train=y_full,
        groups_train=all_parent_groups,
        model_type="svm",
        static_label=static_label,
        feature_mode="handcrafted",
        use_bg_sub=True,
    )
    final_bundle["feature_names"] = feature_names
    final_bundle["n_aug"] = int(n_aug)
    final_bundle["train_real_count"] = len(valid_records)
    final_bundle["train_total_count"] = len(all_train_recs)

    saved_model_path: str | None = None
    if model_out is not None:
        save_model_bundle(final_bundle, model_out)
        saved_model_path = str(model_out)

    main_metrics = dict(ablations["svm_handcrafted_bg_on"])
    main_metrics["best_params"] = final_bundle["best_params"]
    main_metrics["static_threshold"] = final_bundle["static_threshold"]
    main_metrics["final_model_train_real_count"] = len(valid_records)
    main_metrics["final_model_train_total_count"] = len(all_train_recs)
    ablations["svm_handcrafted_bg_on"] = main_metrics

    failure_cases = _select_failure_or_boundary_cases(
        test_recs=main_oof_recs,
        test_preps=main_oof_preps,
        y_true=np.asarray(main_oof_true, dtype=str),
        y_pred=np.asarray(main_oof_pred, dtype=str),
        confs=np.asarray(main_oof_conf, dtype=np.float64),
    )
    has_errors = any(c["true_label"] != c["pred_label"] for c in failure_cases)
    failure_title = (
        f"Misclassified Real Captures (LOOR OOF, N={len(valid_records)})"
        if has_errors
        else f"Lowest-Confidence Real Boundary Captures (LOOR OOF, 100% Accuracy)"
    )

    cm_path = plot_confusion_matrix(
        main_metrics["confusion_matrix"],
        all_labels,
        out_dir / "confusion_matrix.png",
        title=f"Confusion Matrix (LOOR Out-of-Fold, N={len(valid_records)}, n_aug={n_aug})",
    )
    ablation_path = plot_ablation_comparison(
        list(ablations.values()),
        out_dir / "ablation_comparison.png",
        title=f"Ablation Study (LOOR Real Test, N={len(valid_records)})",
    )
    failures_path = plot_failure_cases(
        failure_cases,
        out_dir / "failure_cases.png",
        title=failure_title,
    )

    summary = {
        "split_mode": "loor",
        "n_aug": int(n_aug),
        "dataset": {
            "total_zips": len(valid_records) + len(rejected_info),
            "quality_ok_count": len(valid_records),
            "rejected_count": len(rejected_info),
            "rejected_samples": rejected_info,
            "class_counts": dict(sorted(Counter(r.gesture for r in valid_records).items())),
        },
        "split": {
            "n_folds": len(folds),
            "folds": fold_records_meta,
            "total_oof_test_count": len(valid_records),
            "train_count": len(valid_records),
            "test_count": len(valid_records),
            "train_groups": sorted(r.sample_id for r in valid_records),
            "test_groups": sorted(r.sample_id for r in valid_records),
            "zero_sample_overlap": True,
            "zero_group_overlap": True,
        },
        "main_model": main_metrics,
        "ablations": ablations,
        "per_sample_predictions": main_oof_details,
        "artifacts": {
            "confusion_matrix": str(cm_path),
            "ablation_comparison": str(ablation_path),
            "failure_cases": str(failures_path),
            "model_path": saved_model_path,
        },
    }
    (out_dir / "eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def _run_single_split_mode(
    valid_records: list[SampleRecord],
    rejected_info: list[dict[str, Any]],
    split_mode: str,
    out_dir: Path,
    model_out: Path | None,
    static_label: str,
    n_aug: int,
    seed: int,
    prep_feat_cache: dict[tuple[str, bool], tuple[Any, Any]] | None = None,
) -> dict[str, Any]:
    """Run main model + ablations for one leak-free group split mode (participant/round)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if prep_feat_cache is None:
        prep_feat_cache = {}

    train_real, test_real = split_by_group(valid_records, split_mode=split_mode)
    train_ids = {r.sample_id for r in train_real}
    test_ids = {r.sample_id for r in test_real}
    train_groups_set = {_group_id_for_mode(r, split_mode) for r in train_real}
    test_groups_set = {_group_id_for_mode(r, split_mode) for r in test_real}
    assert train_ids.isdisjoint(test_ids)
    assert train_groups_set.isdisjoint(test_groups_set)

    aug_train_n, aug_groups_n = _prepare_augmented_training_records(
        train_real=train_real,
        test_real_ids=test_ids,
        n_aug=n_aug,
        seed=seed,
        group_by_mode=split_mode,
        prep_feat_cache=prep_feat_cache,
    )
    aug_train_0, aug_groups_0 = (
        (aug_train_n, aug_groups_n)
        if n_aug == 0
        else _prepare_augmented_training_records(
            train_real=train_real,
            test_real_ids=test_ids,
            n_aug=0,
            seed=seed,
            group_by_mode=split_mode,
            prep_feat_cache=prep_feat_cache,
        )
    )

    _, _, _, feature_names = _extract_feature_matrices(
        train_real, use_bg_sub=True, cache=prep_feat_cache
    )
    y_test = np.asarray([r.gesture for r in test_real], dtype=str)
    all_labels = sorted({r.gesture for r in valid_records})

    ablations: dict[str, dict[str, Any]] = {}
    main_bundle: dict[str, Any] | None = None
    main_preds = np.array([], dtype=str)
    main_confs = np.array([], dtype=np.float64)
    test_preps_on: list[Any] = []

    for key, label, model_type, feat_mode, bg_flag, cfg_n_aug, abl_group in _config_specs(n_aug):
        if cfg_n_aug == 0 and n_aug == 0 and "svm_handcrafted_bg_on" in ablations:
            base = dict(ablations["svm_handcrafted_bg_on"])
            base["name"] = key
            base["label"] = label
            base["ablation_group"] = abl_group
            ablations[key] = base
            continue

        train_recs_cfg = aug_train_n if cfg_n_aug == n_aug else aug_train_0
        groups_cfg = aug_groups_n if cfg_n_aug == n_aug else aug_groups_0

        X_tr_hc, X_tr_stft, _, _ = _extract_feature_matrices(
            train_recs_cfg, use_bg_sub=bg_flag, cache=prep_feat_cache
        )
        X_te_hc, X_te_stft, test_preps_cfg, _ = _extract_feature_matrices(
            test_real, use_bg_sub=bg_flag, cache=prep_feat_cache
        )
        X_tr = X_tr_hc if feat_mode == "handcrafted" else X_tr_stft
        X_te = X_te_hc if feat_mode == "handcrafted" else X_te_stft
        y_tr = np.asarray([r.gesture for r in train_recs_cfg], dtype=str)

        bundle = tune_and_fit(
            X_train=X_tr,
            y_train=y_tr,
            groups_train=groups_cfg,
            model_type=model_type,
            static_label=static_label,
            feature_mode=feat_mode,
            use_bg_sub=bg_flag,
        )
        y_pred, confs, _, _ = predict_with_threshold(bundle, X_te)
        per_sample_latencies = [
            predict_with_threshold(bundle, X_te[i : i + 1])[3] for i in range(len(X_te))
        ]
        metrics = compute_classification_metrics(
            y_true=y_test,
            y_pred=y_pred,
            labels=all_labels,
            static_label=static_label,
            latencies_ms=per_sample_latencies,
        )
        ablations[key] = {
            "name": key,
            "label": label,
            "ablation_group": abl_group,
            "model_type": model_type,
            "feature_mode": feat_mode,
            "use_bg_sub": bool(bg_flag),
            "n_aug": int(cfg_n_aug),
            "best_params": bundle["best_params"],
            "static_threshold": bundle["static_threshold"],
            "cv_best_score": bundle.get("cv_best_score"),
            **metrics,
        }
        if key == "svm_handcrafted_bg_on":
            bundle["feature_names"] = feature_names
            bundle["n_aug"] = int(n_aug)
            main_bundle = bundle
            main_preds = y_pred
            main_confs = confs
            test_preps_on = test_preps_cfg

    assert main_bundle is not None
    main_metrics = ablations["svm_handcrafted_bg_on"]
    failure_cases = _select_failure_or_boundary_cases(
        test_recs=test_real,
        test_preps=test_preps_on,
        y_true=y_test,
        y_pred=main_preds,
        confs=main_confs,
    )

    cm_path = plot_confusion_matrix(
        main_metrics["confusion_matrix"],
        all_labels,
        out_dir / "confusion_matrix.png",
        title=f"Confusion Matrix ({split_mode}-level held-out test)",
    )
    ablation_path = plot_ablation_comparison(
        list(ablations.values()),
        out_dir / "ablation_comparison.png",
        title=f"Ablation Comparison ({split_mode}-level held-out test)",
    )
    failures_path = plot_failure_cases(
        failure_cases,
        out_dir / "failure_cases.png",
        title=f"Misclassified / Boundary Cases ({split_mode}-level held-out test)",
    )

    saved_model_path: str | None = None
    if model_out is not None:
        save_model_bundle(main_bundle, model_out)
        saved_model_path = str(model_out)

    summary = {
        "split_mode": split_mode,
        "n_aug": int(n_aug),
        "dataset": {
            "total_zips": len(valid_records) + len(rejected_info),
            "quality_ok_count": len(valid_records),
            "rejected_count": len(rejected_info),
            "rejected_samples": rejected_info,
            "class_counts": dict(sorted(Counter(r.gesture for r in valid_records).items())),
        },
        "split": {
            "train_count": len(train_real),
            "train_total_count": len(aug_train_n),
            "test_count": len(test_real),
            "train_groups": sorted(train_groups_set),
            "test_groups": sorted(test_groups_set),
            "train_class_counts": dict(sorted(Counter(r.gesture for r in train_real).items())),
            "test_class_counts": dict(sorted(Counter(y_test.tolist()).items())),
            "zero_sample_overlap": True,
            "zero_group_overlap": True,
        },
        "main_model": main_metrics,
        "ablations": ablations,
        "artifacts": {
            "confusion_matrix": str(cm_path),
            "ablation_comparison": str(ablation_path),
            "failure_cases": str(failures_path),
            "model_path": saved_model_path,
        },
    }
    (out_dir / "eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def _check_mode_feasibility(
    valid_records: list[SampleRecord],
    split_mode: str,
) -> tuple[bool, str]:
    """Verify whether records support a non-trivial leak-free train/test classification split."""
    if not valid_records:
        return False, "No quality_ok recordings found."

    class_counts = Counter(r.gesture for r in valid_records)
    if len(class_counts) < 2:
        return (
            False,
            f"Need at least 2 distinct gesture classes among quality_ok samples; "
            f"currently have {len(class_counts)}: {dict(class_counts)}.",
        )

    if split_mode == "loor":
        try:
            iter_loor_splits(valid_records)
            return True, ""
        except ValueError as exc:
            return False, str(exc)

    groups = {_group_id_for_mode(r, split_mode) for r in valid_records}
    if len(groups) < 2:
        return (
            False,
            f"Need at least 2 distinct '{split_mode}' groups for a leak-free split; "
            f"currently have {len(groups)}: {sorted(groups)}.",
        )

    try:
        train_recs, test_recs = split_by_group(valid_records, split_mode=split_mode)
    except ValueError as exc:
        return False, str(exc)

    train_classes = {r.gesture for r in train_recs}
    if len(train_classes) < 2:
        return (
            False,
            f"Training split under '{split_mode}' has fewer than 2 classes ({sorted(train_classes)}).",
        )
    if len(test_recs) == 0:
        return False, f"Test split under '{split_mode}' is empty."
    return True, ""


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train and evaluate acoustic gesture recognition models with leak-free splits."
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--model-out", type=Path, default=Path("models/gesture_model.joblib"))
    parser.add_argument(
        "--split-mode",
        choices=["participant", "round", "both", "loor", "auto"],
        default="participant",
    )
    parser.add_argument("--n-aug", type=int, default=8, help="Train-only augmentations per real capture.")
    parser.add_argument("--static-label", type=str, default="G0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    zip_paths = _discover_zips(args.dataset_dir)
    if not zip_paths:
        print(f"[train_eval] No .zip files found under '{args.dataset_dir}'. Collect data first.")
        return 0

    qc_cfg = PreprocessConfig(use_bg_sub=True)
    valid_records: list[SampleRecord] = []
    rejected_info: list[dict[str, Any]] = []
    prep_feat_cache: dict[tuple[str, bool], tuple[Any, Any]] = {}

    for zp in zip_paths:
        rec = load_phyphox_zip(zp)
        prep = preprocess_sample(rec, qc_cfg)
        if prep.quality_ok:
            valid_records.append(rec)
            prep_feat_cache[(rec.sample_id, True)] = (prep, extract_features(prep, qc_cfg))
        else:
            rejected_info.append(
                {
                    "sample_id": rec.sample_id,
                    "gesture": rec.gesture,
                    "participant": rec.participant,
                    "round_id": rec.round_id,
                    "zip_path": str(zp),
                    "quality_issues": list(prep.quality_issues),
                }
            )

    class_counts = dict(sorted(Counter(r.gesture for r in valid_records).items()))
    participants = sorted({r.participant for r in valid_records})
    rounds = sorted({r.round_id for r in valid_records})
    print(
        f"[train_eval] Scanned {len(zip_paths)} ZIP(s): "
        f"{len(valid_records)} quality_ok, {len(rejected_info)} rejected."
    )
    print(
        f"[train_eval] quality_ok class counts: {class_counts} | "
        f"participants={participants} | rounds={rounds} | n_aug={args.n_aug}"
    )

    requested_mode = args.split_mode
    if requested_mode == "auto":
        requested_mode = "participant" if len(participants) >= 2 else "loor"
        print(f"[train_eval] split_mode='auto' resolved to '{requested_mode}'.")

    modes = ["participant", "round"] if requested_mode == "both" else [requested_mode]
    feasible_modes: list[str] = []
    for mode in modes:
        ok, reason = _check_mode_feasibility(valid_records, mode)
        if ok:
            feasible_modes.append(mode)
        else:
            print(f"[train_eval] Skipping split_mode='{mode}': {reason}")

    if not feasible_modes:
        print(
            "[train_eval] Insufficient multi-class / multi-group data for leak-free training & evaluation. "
            "Exiting cleanly without generating synthetic or fabricated metrics."
        )
        return 0

    if requested_mode == "loor":
        summary = _run_loor_mode(
            valid_records=valid_records,
            rejected_info=rejected_info,
            out_dir=args.out_dir,
            model_out=args.model_out,
            static_label=args.static_label,
            n_aug=args.n_aug,
            seed=args.seed,
        )
        m = summary["main_model"]
        print(
            f"[train_eval] (loor, n_aug={args.n_aug}) Main SVM+HC+BG-Sub: "
            f"Accuracy={m['accuracy']:.3f}, Macro-F1={m['macro_f1']:.3f}, "
            f"G0-FTR={m['g0_false_trigger_rate']}, "
            f"Latency={m['mean_latency_ms']:.3f} ms"
        )
        return 0

    if requested_mode != "both":
        mode = feasible_modes[0]
        summary = _run_single_split_mode(
            valid_records=valid_records,
            rejected_info=rejected_info,
            split_mode=mode,
            out_dir=args.out_dir,
            model_out=args.model_out,
            static_label=args.static_label,
            n_aug=args.n_aug,
            seed=args.seed,
            prep_feat_cache=prep_feat_cache,
        )
        m = summary["main_model"]
        print(
            f"[train_eval] ({mode}, n_aug={args.n_aug}) Main SVM+HC+BG-Sub: "
            f"Accuracy={m['accuracy']:.3f}, Macro-F1={m['macro_f1']:.3f}, "
            f"G0-FTR={m['g0_false_trigger_rate']}, "
            f"Latency={m['mean_latency_ms']:.3f} ms"
        )
        return 0

    # --split-mode both: run each feasible mode in its own subdirectory and mirror primary to out_dir.
    split_summaries: dict[str, Any] = {}
    primary_mode = "participant" if "participant" in feasible_modes else feasible_modes[0]
    for mode in feasible_modes:
        sub_out = args.out_dir / mode
        sub_model = args.model_out if mode == primary_mode else None
        split_summaries[mode] = _run_single_split_mode(
            valid_records=valid_records,
            rejected_info=rejected_info,
            split_mode=mode,
            out_dir=sub_out,
            model_out=sub_model,
            static_label=args.static_label,
            n_aug=args.n_aug,
            seed=args.seed,
            prep_feat_cache=prep_feat_cache,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sub_primary = args.out_dir / primary_mode
    for fn in ("confusion_matrix.png", "ablation_comparison.png", "failure_cases.png"):
        src_fig = sub_primary / fn
        if src_fig.exists():
            shutil.copy2(src_fig, args.out_dir / fn)

    primary_summary = dict(split_summaries[primary_mode])
    primary_summary["artifacts"] = {
        "confusion_matrix": str(args.out_dir / "confusion_matrix.png"),
        "ablation_comparison": str(args.out_dir / "ablation_comparison.png"),
        "failure_cases": str(args.out_dir / "failure_cases.png"),
        "model_path": str(args.model_out),
    }
    primary_summary["splits"] = split_summaries
    (args.out_dir / "eval_summary.json").write_text(
        json.dumps(primary_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    for mode, s in split_summaries.items():
        m = s["main_model"]
        print(
            f"[train_eval] ({mode}) Main SVM+HC+BG-Sub: "
            f"Accuracy={m['accuracy']:.3f}, Macro-F1={m['macro_f1']:.3f}, "
            f"G0-FTR={m['g0_false_trigger_rate']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
