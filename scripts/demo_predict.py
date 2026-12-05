"""Classroom demo prediction script for acoustic gesture recognition.

Supports both phyphox exported `.zip` archives and reconstructed `.wav` files.
Runs B1-B5 preprocessing and feature extraction, times inference latency, and
either predicts gesture class + confidence with a trained model bundle or runs
cleanly in signal-inspection mode when no trained model exists yet.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np


def _configure_matplotlib_backend(show: bool) -> None:
    if not show:
        matplotlib.use("Agg")


def _load_input_sample(input_path: Path):
    from acoustic_gesture_recognition.io_utils import (
        load_phyphox_zip,
        load_wav_with_template,
    )

    suffix = input_path.suffix.lower()
    if suffix == ".zip":
        return load_phyphox_zip(input_path)
    if suffix == ".wav":
        return load_wav_with_template(input_path)
    raise ValueError(
        f"Unsupported input format '{input_path.suffix}'. Expected a phyphox .zip or .wav file."
    )


def _select_feature_vector(feat, feature_mode: str) -> np.ndarray:
    if feature_mode == "stft_flat":
        return np.asarray(feat.stft_flat_vector, dtype=np.float64).reshape(1, -1)
    return np.asarray(feat.handcrafted_vector, dtype=np.float64).reshape(1, -1)


def _format_top_features(feat, limit: int = 6) -> list[tuple[str, float]]:
    pairs = [
        (name, float(val))
        for name, val in zip(feat.feature_names, feat.handcrafted_vector)
        if np.isfinite(val)
    ]
    # Prefer core physical summary stats first if available
    priority_prefixes = (
        "frame_energy",
        "spectral_centroid_hz",
        "peak_freq_shift_hz",
        "band_delta_energy",
        "pos_neg_shift_ratio",
        "hand_echo_rms",
        "hand_echo_range_m",
    )
    ordered: list[tuple[str, float]] = []
    seen: set[str] = set()
    for prefix in priority_prefixes:
        for name, val in pairs:
            if name.startswith(prefix) and ("mean" in name or "max" in name or "asym" in name):
                ordered.append((name, val))
                seen.add(name)
                break
    for name, val in pairs:
        if len(ordered) >= limit:
            break
        if name not in seen:
            ordered.append((name, val))
            seen.add(name)
    return ordered[:limit]


def _render_demo_figure(
    out_png: Path,
    rec,
    prep,
    feat,
    mode: str,
    banner_title: str,
    banner_subtitle: str,
    show: bool,
) -> None:
    import matplotlib.pyplot as plt

    fs = prep.fs
    raw = np.asarray(rec.raw, dtype=np.float64)
    t_raw = np.arange(len(raw)) / fs
    corr_env = np.asarray(prep.corr_env, dtype=np.float64)
    t_env = np.arange(len(corr_env)) / fs
    peaks = np.asarray(prep.peak_indices, dtype=np.int64)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5), constrained_layout=True)
    banner_color = "#0b5394" if mode == "prediction" else "#37474f"
    fig.suptitle(
        f"{banner_title}\n{banner_subtitle}",
        fontsize=12.5,
        fontweight="bold",
        color=banner_color,
    )

    # Panel 1: Raw Waveform
    ax_wav = axes[0, 0]
    ax_wav.plot(t_raw, raw, color="#1f77b4", linewidth=0.55)
    if len(peaks) > 0:
        ax_wav.axvspan(
            float(peaks[0] / fs),
            float(peaks[-1] / fs),
            color="#ff7f0e",
            alpha=0.14,
            label="Detected TX Span",
        )
        ax_wav.legend(loc="upper right", fontsize=8.5)
    ax_wav.set_title("1. Raw Microphone Waveform", loc="left", fontsize=10.5, fontweight="bold")
    ax_wav.set_xlabel("Time (s)")
    ax_wav.set_ylabel("Amplitude")
    ax_wav.grid(True, alpha=0.3)

    # Panel 2: Matched Filter Envelope & Chirp Peaks
    ax_mf = axes[0, 1]
    ax_mf.plot(t_env, corr_env, color="#2ca02c", linewidth=0.85, label="|Matched Filter Env|")
    if len(peaks) > 0:
        ax_mf.plot(
            t_env[peaks],
            corr_env[peaks],
            "ro",
            markersize=4,
            label=f"Synced Chirps (n={len(peaks)}, NCC={prep.max_ncc:.3f})",
        )
    if corr_env.size > 0:
        ax_mf.set_ylim(0.0, float(np.max(corr_env)) * 1.24)
    ax_mf.set_title(
        f"2. Chirp Frame Synchronization (SNR={prep.snr_db:.1f} dB)",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_mf.set_xlabel("Time (s)")
    ax_mf.set_ylabel("Correlation Env.")
    ax_mf.legend(loc="upper right", fontsize=8.5)
    ax_mf.grid(True, alpha=0.3)

    # Panel 3: Bandpass STFT Spectrogram (4.5-10.5 kHz)
    ax_stft = axes[1, 0]
    stft_f = np.asarray(prep.stft_freqs, dtype=np.float64)
    stft_t = np.asarray(prep.stft_times, dtype=np.float64)
    stft_db = np.asarray(prep.stft_mag_db, dtype=np.float64)
    f_mask = (stft_f >= 4500.0) & (stft_f <= 10500.0)
    if stft_db.size > 0 and np.any(f_mask):
        z_band = stft_db[f_mask, :]
        vmax = float(np.percentile(z_band, 99.5))
        vmin = vmax - 50.0
        pcm = ax_stft.pcolormesh(
            stft_t,
            stft_f[f_mask] / 1000.0,
            z_band,
            shading="auto",
            cmap="inferno",
            vmin=vmin,
            vmax=vmax,
        )
        fig.colorbar(pcm, ax=ax_stft, label="Mag (dB)")
    else:
        ax_stft.text(0.5, 0.5, "No STFT frames available", ha="center", va="center")
    ax_stft.set_title("3. Bandpass STFT (4.5-10.5 kHz)", loc="left", fontsize=10.5, fontweight="bold")
    ax_stft.set_xlabel("Time (s)")
    ax_stft.set_ylabel("Frequency (kHz)")

    # Panel 4: Background-Subtracted Echo Range-Time Map + Key Feature Summary
    ax_echo = axes[1, 1]
    echo_map = np.asarray(prep.echo_diff_map, dtype=np.float64)
    f_times = np.asarray(prep.frame_times_s, dtype=np.float64)
    dists = np.asarray(prep.echo_dists_m, dtype=np.float64)

    if echo_map.size > 0 and len(f_times) >= 2 and len(dists) >= 2:
        if echo_map.shape == (len(f_times), len(dists)):
            echo_plot = echo_map.T
        elif echo_map.shape == (len(dists), len(f_times)):
            echo_plot = echo_map
        else:
            echo_plot = echo_map.T
        echo_db = 20.0 * np.log10(np.maximum(echo_plot, 1e-6))
        e_vmax = float(np.percentile(echo_db, 99.0))
        e_vmin = e_vmax - 28.0
        pcm2 = ax_echo.pcolormesh(
            f_times,
            dists,
            echo_db,
            shading="auto",
            cmap="viridis",
            vmin=e_vmin,
            vmax=e_vmax,
        )
        fig.colorbar(pcm2, ax=ax_echo, label="|Delta Echo| (dB)")
        ax_echo.set_xlabel("Frame Time (s)")
        ax_echo.set_ylabel("Excess Range (m)")
    else:
        ax_echo.text(
            0.5,
            0.55,
            "Insufficient chirp frames (<2) for echo map",
            ha="center",
            va="center",
            fontsize=10,
        )

    top_feats = _format_top_features(feat, limit=4)
    feat_box = "\n".join(f"{k}: {v:.3g}" for k, v in top_feats)
    if feat_box:
        ax_echo.text(
            0.02,
            0.97,
            feat_box,
            transform=ax_echo.transAxes,
            va="top",
            ha="left",
            fontsize=7.8,
            family="monospace",
            color="white",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "black", "alpha": 0.58},
        )
    ax_echo.set_title(
        "4. Background-Subtracted Echo Map & Top Features",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    if show:
        plt.show()
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Classroom demo: preprocess acoustic gesture capture and predict class."
    )
    parser.add_argument("input_path", type=Path, help="Path to phyphox .zip or .wav file")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/gesture_model.joblib"),
        help="Path to trained model bundle (.joblib). Falls back to signal-inspection mode if missing.",
    )
    parser.add_argument(
        "--out-png",
        type=Path,
        default=Path("outputs/demo/demo_result.png"),
        help="Path to save the 4-panel classroom demo PNG.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the interactive matplotlib figure window after saving.",
    )
    args = parser.parse_args()

    if not args.input_path.exists():
        print(f"[error] Input file not found: {args.input_path}", file=sys.stderr)
        return 1

    _configure_matplotlib_backend(args.show)

    from acoustic_gesture_recognition.features import extract_features
    from acoustic_gesture_recognition.preprocess import PreprocessConfig, preprocess_sample

    bundle = None
    if args.model.exists():
        from acoustic_gesture_recognition.models import load_model_bundle, predict_with_threshold

        bundle = load_model_bundle(args.model)
        use_bg_sub = bool(bundle.get("use_bg_sub", True))
        feature_mode = str(bundle.get("feature_mode", "handcrafted"))
    else:
        use_bg_sub = True
        feature_mode = "handcrafted"

    rec = _load_input_sample(args.input_path)

    t0 = time.perf_counter()
    cfg = PreprocessConfig(use_bg_sub=use_bg_sub)
    prep = preprocess_sample(rec, cfg)
    feat = extract_features(prep, cfg)
    prep_feat_ms = (time.perf_counter() - t0) * 1000.0

    sample_label = rec.sample_id or args.input_path.stem

    if bundle is not None:
        X = _select_feature_vector(feat, feature_mode)
        pred_labels, confidences, prob_matrix, clf_ms = predict_with_threshold(bundle, X)
        pred_label = str(pred_labels[0])
        confidence = float(confidences[0])
        probs = np.asarray(prob_matrix[0], dtype=np.float64)
        classes = [str(c) for c in bundle.get("classes", [])]
        total_ms = prep_feat_ms + float(clf_ms)

        prob_str = ", ".join(f"{cls}={p:.3f}" for cls, p in zip(classes, probs))
        banner_title = (
            f"Prediction: {pred_label}  |  Confidence: {confidence:.1%}  |  "
            f"Latency: {total_ms:.1f} ms (clf {float(clf_ms):.2f} ms)"
        )
        banner_subtitle = (
            f"Sample: {sample_label}  |  fs={prep.fs} Hz  |  Chirps={len(prep.peak_indices)}  |  "
            f"QC={'OK' if prep.quality_ok else 'WARN'}  |  Probs: [{prob_str}]"
        )
        _render_demo_figure(
            out_png=args.out_png,
            rec=rec,
            prep=prep,
            feat=feat,
            mode="prediction",
            banner_title=banner_title,
            banner_subtitle=banner_subtitle,
            show=args.show,
        )

        print(f"MODE=prediction")
        print(f"SAMPLE={sample_label} FILE={args.input_path}")
        print(f"PREDICTED_GESTURE={pred_label} CONFIDENCE={confidence:.4f}")
        print(f"CLASS_PROBABILITIES={{{prob_str}}}")
        print(
            f"LATENCY_MS=total:{total_ms:.2f} (preprocess_feat:{prep_feat_ms:.2f}, model:{float(clf_ms):.3f})"
        )
        print(
            f"SIGNAL_QC=ok:{prep.quality_ok} chirps:{len(prep.peak_indices)} "
            f"max_ncc:{prep.max_ncc:.4f} snr_db:{prep.snr_db:.2f}"
        )
        print(f"OUT_PNG={args.out_png}")
        return 0

    # Signal-inspection mode when no trained model exists yet
    top_feats = _format_top_features(feat, limit=6)
    qc_text = "PASS" if prep.quality_ok else f"FAIL ({'; '.join(prep.quality_issues)})"
    banner_title = (
        f"SIGNAL-INSPECTION MODE (no model at {args.model})  |  "
        f"Sample: {sample_label}  |  QC: {qc_text}"
    )
    banner_subtitle = (
        f"fs={prep.fs} Hz  |  Chirps={len(prep.peak_indices)}  |  "
        f"|NCC|={prep.max_ncc:.3f}  |  SNR={prep.snr_db:.2f} dB  |  "
        f"Preprocess+Feature={prep_feat_ms:.1f} ms"
    )
    _render_demo_figure(
        out_png=args.out_png,
        rec=rec,
        prep=prep,
        feat=feat,
        mode="inspection",
        banner_title=banner_title,
        banner_subtitle=banner_subtitle,
        show=args.show,
    )

    print("MODE=signal-inspection")
    print(f"NOTICE=No model found at '{args.model}'; running in signal-inspection mode.")
    print(f"SAMPLE={sample_label} FILE={args.input_path}")
    print(
        f"SIGNAL_QC=ok:{prep.quality_ok} chirps:{len(prep.peak_indices)} "
        f"max_ncc:{prep.max_ncc:.4f} snr_db:{prep.snr_db:.2f} issues:{prep.quality_issues}"
    )
    print(f"LATENCY_MS=preprocess_feat:{prep_feat_ms:.2f}")
    print("TOP_FEATURES:")
    for name, val in top_feats:
        print(f"  - {name}: {val:.6g}")
    print(f"OUT_PNG={args.out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
