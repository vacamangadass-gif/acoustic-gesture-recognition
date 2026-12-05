"""Real-data, augmentation, synthetic end-to-end, and Phase 2 integrity audit tests."""

from __future__ import annotations

import csv
import io
import json
import re
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from acoustic_gesture_recognition.augment import augment_training_sample
from acoustic_gesture_recognition.features import extract_features
from acoustic_gesture_recognition.io_utils import (
    GESTURE_FOLDER_MAP,
    generate_default_probe_template,
    load_phyphox_zip,
)
from acoustic_gesture_recognition.preprocess import PreprocessConfig, preprocess_sample


def _run_python(args: list[str]) -> subprocess.CompletedProcess[str]:
    """Run a Python command inside the active uv/venv environment from REPO_ROOT."""
    return subprocess.run(
        [sys.executable, *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _shifted_chirp(
    fs: int,
    f0: float,
    f1: float,
    duration_s: float = 0.03,
    amp: float = 0.15,
) -> np.ndarray:
    """Generate a Hann-windowed linear chirp with optional frequency offset."""
    n_chirp = int(round(duration_s * fs))
    n = np.arange(n_chirp, dtype=np.float64)
    t = n / float(fs)
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / float(max(n_chirp - 1, 1)))
    phase = 2.0 * np.pi * (f0 * t + 0.5 * ((f1 - f0) / duration_s) * (t ** 2))
    return (amp * window * np.sin(phase)).astype(np.float64)


def _synthesize_gesture_audio(
    gesture: str,
    participant: str,
    round_id: str,
    repeat_idx: int,
    fs: int = 48000,
    n_frames: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a physically distinct 4-class acoustic echo recording."""
    seed = (
        sum(ord(c) for c in f"{gesture}_{participant}_{round_id}") * 100
        + repeat_idx * 17
    )
    rng = np.random.default_rng(seed)

    probe = generate_default_probe_template(fs=fs)
    n_pre = int(round(0.02 * fs))
    n_chirp = int(round(0.03 * fs))
    frame_len = len(probe)
    direct_chirp = probe[n_pre : n_pre + n_chirp]

    p_amp = 1.0 if participant == "P01" else 0.94
    r_time_shift = 0.0 if round_id == "R01" else 0.015
    rep_amp = 1.0 + float(rng.uniform(-0.08, 0.08))
    rep_time_shift = float(rng.uniform(-0.04, 0.04)) + r_time_shift
    rep_dist_offset = float(rng.uniform(-0.015, 0.015))

    total_samples = n_frames * frame_len
    raw = rng.normal(0.0, 0.004, size=total_samples)

    speed_of_sound = 343.0
    for k in range(n_frames):
        base = k * frame_len + n_pre
        raw[base : base + n_chirp] += 0.65 * direct_chirp
        raw[base + 40 : base + 40 + n_chirp] += 0.08 * direct_chirp
        raw[base + 95 : base + 95 + n_chirp] += 0.04 * direct_chirp

        if gesture == "G0":
            continue

        u = (k / float(max(n_frames - 1, 1))) - rep_time_shift
        if gesture == "G1":
            if 0.08 <= u <= 0.92:
                if u < 0.50:
                    bell = float(np.exp(-0.5 * ((u - 0.30) / 0.11) ** 2))
                    dist_m = 0.16 + 0.06 * (u / 0.50) + rep_dist_offset
                    doppler_hz = 360.0
                    echo_amp = 0.24 * bell * p_amp * rep_amp
                else:
                    bell = float(np.exp(-0.5 * ((u - 0.70) / 0.11) ** 2))
                    dist_m = 0.36 + 0.10 * ((u - 0.50) / 0.50) + rep_dist_offset
                    doppler_hz = -320.0
                    echo_amp = 0.14 * bell * p_amp * rep_amp
                delay = max(20, int(round((2.0 * dist_m / speed_of_sound) * fs)))
                echo_wave = _shifted_chirp(
                    fs, 5000.0 + doppler_hz, 10000.0 + doppler_hz, amp=echo_amp
                )
                raw[base + delay : base + delay + n_chirp] += echo_wave
        elif gesture == "G2":
            if 0.08 <= u <= 0.92:
                if u < 0.50:
                    bell = float(np.exp(-0.5 * ((u - 0.30) / 0.11) ** 2))
                    dist_m = 0.46 - 0.10 * (u / 0.50) + rep_dist_offset
                    doppler_hz = -320.0
                    echo_amp = 0.14 * bell * p_amp * rep_amp
                else:
                    bell = float(np.exp(-0.5 * ((u - 0.70) / 0.11) ** 2))
                    dist_m = 0.22 - 0.06 * ((u - 0.50) / 0.50) + rep_dist_offset
                    doppler_hz = 360.0
                    echo_amp = 0.24 * bell * p_amp * rep_amp
                delay = max(20, int(round((2.0 * dist_m / speed_of_sound) * fs)))
                echo_wave = _shifted_chirp(
                    fs, 5000.0 + doppler_hz, 10000.0 + doppler_hz, amp=echo_amp
                )
                raw[base + delay : base + delay + n_chirp] += echo_wave
        elif gesture == "G3":
            if 0.14 <= u <= 0.86:
                bell = float(np.exp(-0.5 * ((u - 0.50) / 0.14) ** 2))
                dist_m = 0.11 + 0.42 * abs(u - 0.50) / 0.32 + rep_dist_offset
                doppler_hz = 440.0 if u < 0.50 else -440.0
                echo_amp = 0.30 * bell * p_amp * rep_amp
                delay = max(20, int(round((2.0 * dist_m / speed_of_sound) * fs)))
                echo_wave = _shifted_chirp(
                    fs, 5000.0 + doppler_hz, 10000.0 + doppler_hz, amp=echo_amp
                )
                raw[base + delay : base + delay + n_chirp] += echo_wave
        else:
            raise ValueError(f"Unexpected gesture class: {gesture}")

    return np.clip(raw, -0.95, 0.95), probe


def _write_synthetic_phyphox_zip(
    zip_path: Path,
    raw: np.ndarray,
    probe: np.ndarray,
    fs: int = 48000,
) -> None:
    """Write a phyphox-compatible ZIP archive strictly at zip_path."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    raw_buf = io.StringIO()
    raw_buf.write('"mic_raw"\n')
    np.savetxt(raw_buf, raw, fmt="%.6e")

    probe_buf = io.StringIO()
    probe_buf.write('"frame_index","probe_template"\n')
    probe_mat = np.column_stack([np.arange(len(probe), dtype=np.float64), probe])
    np.savetxt(probe_buf, probe_mat, fmt="%.6e", delimiter=",")

    meta_buf = io.StringIO()
    meta_writer = csv.writer(meta_buf)
    meta_writer.writerow(
        [
            "mic_rate",
            "fs_config",
            "sample_count",
            "tx_enable",
            "f0_hz",
            "f1_hz",
            "chirp_duration_s",
            "frame_period_s",
            "chirp_amp",
        ]
    )
    meta_writer.writerow([fs, fs, len(raw), 1.0, 5000.0, 10000.0, 0.03, 0.10, 0.15])

    dev_buf = io.StringIO()
    dev_writer = csv.writer(dev_buf)
    dev_writer.writerow(["property", "value"])
    dev_writer.writerow(["version", "1.3.0"])
    dev_writer.writerow(["deviceModel", "SYNTH-TEST-DEVICE"])

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("Raw Audio.csv", raw_buf.getvalue())
        zf.writestr("Probe Template.csv", probe_buf.getvalue())
        zf.writestr("Metadata.csv", meta_buf.getvalue())
        zf.writestr("meta/device.csv", dev_buf.getvalue())


def _build_synthetic_dataset(root_dir: Path, repeats: int = 4) -> list[Path]:
    """Create synthetic phyphox ZIPs (4 classes x 2 participants x 2 rounds x repeats)."""
    created: list[Path] = []
    for gesture, folder in GESTURE_FOLDER_MAP.items():
        for participant in ("P01", "P02"):
            for round_id in ("R01", "R02"):
                for rep in range(1, repeats + 1):
                    raw, probe = _synthesize_gesture_audio(
                        gesture=gesture,
                        participant=participant,
                        round_id=round_id,
                        repeat_idx=rep,
                    )
                    zp = (
                        root_dir
                        / folder
                        / f"{gesture}_{participant}_{round_id}_{rep:02d}.zip"
                    )
                    _write_synthetic_phyphox_zip(zp, raw, probe)
                    created.append(zp)
    return created


# ---------------------------------------------------------------------------
# 1. Real-data verification tests (all 15 captures + demo + report figures)
# ---------------------------------------------------------------------------


def test_real_dataset_qc_features_and_figures(tmp_path: Path) -> None:
    """Verify all 14 real TX-on captures pass QC (0.65<=max_ncc<=1.001) and TX-off fails QC."""
    dataset_dir = REPO_ROOT / "dataset"
    zips = sorted(dataset_dir.rglob("*.zip"))
    assert len(zips) == 15, f"Expected 15 real ZIPs in dataset/, found {len(zips)}"

    cfg = PreprocessConfig(use_bg_sub=True)
    ok_counts: Counter[str] = Counter()
    rejected_ids: list[str] = []

    for zp in zips:
        rec = load_phyphox_zip(zp)
        assert rec.fs == 48000
        prep = preprocess_sample(rec, cfg)
        if rec.sample_id == "G2_P01_R01":
            assert prep.quality_ok is False, "TX-off control G2_P01_R01 must fail QC"
            assert len(prep.quality_issues) > 0
            rejected_ids.append(rec.sample_id)
            continue

        assert prep.quality_ok is True, f"{rec.sample_id} failed QC: {prep.quality_issues}"
        assert len(prep.peak_indices) >= 20, f"{rec.sample_id} had <20 chirps"
        assert 0.65 <= prep.max_ncc <= 1.001, f"{rec.sample_id} max_ncc={prep.max_ncc}"
        assert prep.resized_stft.shape == (32, 32)
        assert np.all(np.isfinite(prep.resized_stft))

        feat = extract_features(prep, cfg)
        assert feat.handcrafted_vector.shape == (80,)
        assert np.all(np.isfinite(feat.handcrafted_vector))
        assert feat.stft_flat_vector.shape == (1024,)
        assert np.all(np.isfinite(feat.stft_flat_vector))
        ok_counts[rec.gesture] += 1

    assert rejected_ids == ["G2_P01_R01"]
    assert dict(sorted(ok_counts.items())) == {"G0": 4, "G1": 4, "G2": 3, "G3": 3}

    # Verify fig1..fig4 report figures exist and are non-empty
    fig_dir = REPO_ROOT / "outputs" / "report_figures"
    for fig_name in (
        "fig1_raw_and_matched_filter.png",
        "fig2_stft_and_bg_sub.png",
        "fig3_handcrafted_features.png",
        "fig4_four_class_comparison.png",
    ):
        fig_path = fig_dir / fig_name
        assert fig_path.exists(), f"Missing report figure: {fig_path}"
        assert fig_path.stat().st_size > 0, f"Empty report figure: {fig_path}"

    # Verify demo_predict.py runs cleanly in signal-inspection mode on G2_P01_R02.zip
    real_g2 = dataset_dir / "G2_right_to_left" / "G2_P01_R02.zip"
    insp_png = tmp_path / "demo_inspection.png"
    proc_insp = _run_python(
        [
            str(REPO_ROOT / "scripts" / "demo_predict.py"),
            str(real_g2),
            "--model",
            str(tmp_path / "missing_model.joblib"),
            "--out-png",
            str(insp_png),
        ]
    )
    assert proc_insp.returncode == 0, f"Inspection demo failed:\n{proc_insp.stderr}"
    assert "MODE=signal-inspection" in proc_insp.stdout
    assert insp_png.exists() and insp_png.stat().st_size > 0

    # Verify demo_predict.py runs cleanly in real prediction mode with models/gesture_model.joblib
    real_model = REPO_ROOT / "models" / "gesture_model.joblib"
    assert real_model.exists(), f"Missing trained real model: {real_model}"
    pred_png = tmp_path / "demo_real_prediction.png"
    proc_pred = _run_python(
        [
            str(REPO_ROOT / "scripts" / "demo_predict.py"),
            str(real_g2),
            "--model",
            str(real_model),
            "--out-png",
            str(pred_png),
        ]
    )
    assert proc_pred.returncode == 0, f"Prediction demo failed:\n{proc_pred.stderr}"
    assert "MODE=prediction" in proc_pred.stdout
    assert re.search(r"PREDICTED_GESTURE=G[0-3]\s+CONFIDENCE=\d+\.\d+", proc_pred.stdout)
    assert "LATENCY_MS=" in proc_pred.stdout
    assert pred_png.exists() and pred_png.stat().st_size > 0


# ---------------------------------------------------------------------------
# 2. Physical augmentation unit tests
# ---------------------------------------------------------------------------


def test_augment_training_sample_quality_and_isolation() -> None:
    """Verify augment_training_sample produces finite, non-clipped, QC-passing distinct copies."""
    cfg = PreprocessConfig(use_bg_sub=True)
    for rel in (
        "G0_static/G0_P01_R01.zip",
        "G2_right_to_left/G2_P01_R02.zip",
        "G3_approach_recede/G3_P01_R01.zip",
    ):
        rec = load_phyphox_zip(REPO_ROOT / "dataset" / rel)
        rng = np.random.default_rng(12345)
        aug_list = augment_training_sample(rec, rng, n_aug=8)
        assert len(aug_list) == 8

        aug_ids = [a.sample_id for a in aug_list]
        assert len(set(aug_ids)) == 8
        assert rec.sample_id not in aug_ids

        for aug in aug_list:
            assert aug.fs == rec.fs
            assert aug.gesture == rec.gesture
            assert aug.participant == rec.participant
            assert aug.round_id == rec.round_id
            assert aug.metadata.get("is_augmented") is True
            assert aug.clip_count == 0
            assert np.all(np.isfinite(aug.raw))
            assert float(np.max(np.abs(aug.raw))) <= 0.985

            prep = preprocess_sample(aug, cfg)
            assert prep.quality_ok is True, f"{aug.sample_id} failed QC: {prep.quality_issues}"
            assert 0.65 <= prep.max_ncc <= 1.001
            assert len(prep.peak_indices) >= 16

            feat = extract_features(prep, cfg)
            assert feat.handcrafted_vector.shape == (80,)
            assert np.all(np.isfinite(feat.handcrafted_vector))


# ---------------------------------------------------------------------------
# 3. Real LOOR outputs & report/guide/dataset integrity audit
# ---------------------------------------------------------------------------


def test_real_eval_outputs_and_report_consistency() -> None:
    """Verify Phase 2 eval_summary.json, plots, demo PNG, and report/midterm_report.md match exactly."""
    eval_dir = REPO_ROOT / "outputs" / "eval"
    summary_path = eval_dir / "eval_summary.json"
    assert summary_path.exists(), f"Missing {summary_path}"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert summary["split_mode"] == "loor"
    assert summary["n_aug"] == 8
    assert summary["dataset"]["quality_ok_count"] == 14
    assert summary["dataset"]["rejected_count"] == 1
    assert summary["dataset"]["class_counts"] == {"G0": 4, "G1": 4, "G2": 3, "G3": 3}

    # Verify zero sample/parent overlap in every LOOR fold
    split_info = summary["split"]
    assert split_info["zero_sample_overlap"] is True
    assert split_info["zero_group_overlap"] is True
    assert split_info["total_oof_test_count"] == 14
    seen_test_ids: list[str] = []
    for fold in split_info["folds"]:
        assert fold["zero_sample_overlap"] is True
        assert fold["zero_parent_overlap"] is True
        tr_ids = set(fold["train_real_ids"])
        te_ids = set(fold["test_real_ids"])
        assert tr_ids.isdisjoint(te_ids)
        assert fold["train_total_count"] == fold["train_real_count"] * (1 + summary["n_aug"])
        seen_test_ids.extend(fold["test_real_ids"])
    assert len(seen_test_ids) == 14 and len(set(seen_test_ids)) == 14

    # Verify eval plots, demo output, and model artifact exist & are non-empty
    required_artifacts = [
        REPO_ROOT / "models" / "gesture_model.joblib",
        eval_dir / "confusion_matrix.png",
        eval_dir / "ablation_comparison.png",
        eval_dir / "failure_cases.png",
        REPO_ROOT / "outputs" / "demo" / "demo_prediction_G2.png",
        REPO_ROOT / "report" / "midterm_report.md",
        REPO_ROOT / "report" / "midterm_report_template.md",
        REPO_ROOT / "PROJECT_GUIDE.md",
    ]
    for path in required_artifacts:
        assert path.exists(), f"Missing required artifact: {path}"
        assert path.stat().st_size > 0, f"Empty required artifact: {path}"

    # Verify final submission report has zero placeholders and exact matching metrics
    report_text = (REPO_ROOT / "report" / "midterm_report.md").read_text(encoding="utf-8")
    template_text = (REPO_ROOT / "report" / "midterm_report_template.md").read_text(encoding="utf-8")
    for text, label in ((report_text, "midterm_report.md"), (template_text, "midterm_report_template.md")):
        for forbidden in ("[待补充]", "[待填入]", "[待完成"):
            assert forbidden not in text, f"Found unresolved placeholder '{forbidden}' in {label}"

    for rubric_token in (
        "系统与数据帧",
        "20%",
        "处理与特征",
        "25%",
        "分类与评估",
        "30%",
        "复现性与表达",
        "fig1_raw_and_matched_filter.png",
        "fig2_stft_and_bg_sub.png",
        "fig3_handcrafted_features.png",
        "fig4_four_class_comparison.png",
        "confusion_matrix.png",
        "ablation_comparison.png",
        "failure_cases.png",
        "demo_prediction_G2.png",
    ):
        assert rubric_token in report_text, f"midterm_report.md missing '{rubric_token}'"

    main_m = summary["main_model"]
    assert f"{main_m['accuracy']:.4f}" in report_text
    assert f"{main_m['macro_f1']:.4f}" in report_text
    assert f"{main_m['g0_false_trigger_rate']:.4f}" in report_text
    assert f"{main_m['mean_latency_ms']:.3f}" in report_text
    assert f"{main_m['p95_latency_ms']:.3f}" in report_text
    assert str(main_m["static_threshold"]) in report_text

    expected_ablation_keys = {
        "svm_handcrafted_bg_on",
        "svm_handcrafted_bg_off",
        "knn_handcrafted_bg_on",
        "svm_stft_flat_bg_on",
        "knn_stft_flat_bg_on",
        "svm_handcrafted_bg_on_aug0",
    }
    assert expected_ablation_keys.issubset(summary["ablations"].keys())
    for key in expected_ablation_keys:
        entry = summary["ablations"][key]
        assert key in report_text
        assert f"{entry['accuracy']:.4f}" in report_text
        assert f"{entry['macro_f1']:.4f}" in report_text


def test_dataset_contains_only_real_user_data() -> None:
    """Audit dataset/ to ensure only genuine AMM-AN00 user captures are stored."""
    dataset_dir = REPO_ROOT / "dataset"
    zips = sorted(dataset_dir.rglob("*.zip"))
    assert len(zips) == 15

    forbidden_markers = ("synth", "mock", "fake", "dummy", "tmp", "_aug")
    for zp in zips:
        name_lower = zp.name.lower()
        assert not any(m in name_lower for m in forbidden_markers), f"Unexpected ZIP in dataset/: {zp}"
        rec = load_phyphox_zip(zp)
        assert rec.device_model == "AMM-AN00", f"Unexpected device_model in dataset/: {zp} ({rec.device_model})"

    manifest_path = dataset_dir / "manifest.csv"
    assert manifest_path.exists()
    manifest_text = manifest_path.read_text(encoding="utf-8").lower()
    assert not any(m in manifest_text for m in forbidden_markers), "Unexpected entry in dataset/manifest.csv"


# ---------------------------------------------------------------------------
# 4. Synthetic end-to-end smoke test (loor + participant + round in tmp_path)
# ---------------------------------------------------------------------------


def test_synthetic_end_to_end_train_eval_and_demo(tmp_path: Path) -> None:
    """End-to-end smoke test on synthetic phyphox ZIPs inside tmp_path across loor, participant, and round."""
    real_dataset_dir = REPO_ROOT / "dataset"
    real_zips_before = sorted(p.relative_to(real_dataset_dir).as_posix() for p in real_dataset_dir.rglob("*.zip"))

    synth_dataset = tmp_path / "synth_dataset"
    created = _build_synthetic_dataset(synth_dataset, repeats=4)
    assert len(created) == 64

    required_ablations = {
        "svm_handcrafted_bg_on",
        "svm_handcrafted_bg_off",
        "knn_handcrafted_bg_on",
        "svm_stft_flat_bg_on",
        "knn_stft_flat_bg_on",
        "svm_handcrafted_bg_on_aug0",
    }

    mode_models: dict[str, Path] = {}
    for split_mode in ("participant", "round", "loor"):
        out_dir = tmp_path / f"eval_{split_mode}"
        model_out = tmp_path / f"model_{split_mode}" / "gesture_model.joblib"
        proc = _run_python(
            [
                str(REPO_ROOT / "scripts" / "train_eval.py"),
                "--dataset-dir",
                str(synth_dataset),
                "--out-dir",
                str(out_dir),
                "--model-out",
                str(model_out),
                "--split-mode",
                split_mode,
                "--n-aug",
                "2",
            ]
        )
        assert proc.returncode == 0, (
            f"train_eval.py ({split_mode}) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

        summary_path = out_dir / "eval_summary.json"
        assert summary_path.exists()
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

        # Zero leakage assertions
        split_info = summary["split"]
        assert split_info["zero_sample_overlap"] is True
        assert split_info["zero_group_overlap"] is True
        if split_mode == "loor":
            seen: list[str] = []
            for fold in split_info["folds"]:
                assert fold["zero_sample_overlap"] is True
                assert fold["zero_parent_overlap"] is True
                assert set(fold["train_real_ids"]).isdisjoint(set(fold["test_real_ids"]))
                seen.extend(fold["test_real_ids"])
            assert len(seen) == 64 and len(set(seen)) == 64
        else:
            assert set(split_info["train_groups"]).isdisjoint(set(split_info["test_groups"]))
            assert split_info["train_count"] + split_info["test_count"] == 64

        main_m = summary["main_model"]
        assert 0.0 <= main_m["macro_f1"] <= 1.0
        assert main_m["macro_f1"] >= 0.75, f"Expected separable synthetic classes in {split_mode}, got {main_m['macro_f1']}"
        assert set(main_m["per_class"].keys()) == {"G0", "G1", "G2", "G3"}
        assert main_m["g0_false_trigger_rate"] is not None
        assert 0.0 <= main_m["g0_false_trigger_rate"] <= 1.0
        assert main_m["mean_latency_ms"] > 0.0
        assert main_m["p95_latency_ms"] >= main_m["mean_latency_ms"]

        ablations = summary["ablations"]
        assert required_ablations.issubset(ablations.keys())
        assert ablations["svm_handcrafted_bg_on"]["use_bg_sub"] is True
        assert ablations["svm_handcrafted_bg_off"]["use_bg_sub"] is False
        assert ablations["knn_handcrafted_bg_on"]["model_type"] == "knn"
        assert ablations["svm_handcrafted_bg_on"]["model_type"] == "svm"
        assert ablations["svm_stft_flat_bg_on"]["feature_mode"] == "stft_flat"
        assert ablations["knn_stft_flat_bg_on"]["model_type"] == "knn"
        assert ablations["knn_stft_flat_bg_on"]["feature_mode"] == "stft_flat"
        assert ablations["svm_handcrafted_bg_on_aug0"]["n_aug"] == 0

        for fig_name in ("confusion_matrix.png", "ablation_comparison.png", "failure_cases.png"):
            fig_path = out_dir / fig_name
            assert fig_path.exists() and fig_path.stat().st_size > 0
        assert model_out.exists() and model_out.stat().st_size > 0
        mode_models[split_mode] = model_out

    # Run demo_predict.py with the synthetic model on a held-out P02 test sample
    test_zip = synth_dataset / "G3_approach_recede" / "G3_P02_R02_01.zip"
    demo_pred_png = tmp_path / "demo_prediction.png"
    demo_proc = _run_python(
        [
            str(REPO_ROOT / "scripts" / "demo_predict.py"),
            str(test_zip),
            "--model",
            str(mode_models["participant"]),
            "--out-png",
            str(demo_pred_png),
        ]
    )
    assert demo_proc.returncode == 0, f"demo_predict failed:\n{demo_proc.stderr}"
    assert "MODE=prediction" in demo_proc.stdout
    assert re.search(r"PREDICTED_GESTURE=G[0-3]\s+CONFIDENCE=\d+\.\d+", demo_proc.stdout)
    assert demo_pred_png.exists() and demo_pred_png.stat().st_size > 0

    real_zips_end = sorted(p.relative_to(real_dataset_dir).as_posix() for p in real_dataset_dir.rglob("*.zip"))
    assert real_zips_before == real_zips_end
