"""Generate explainability figures (PDF p.11) from phyphox acoustic capture ZIPs.

Outputs up to four 160 DPI PNG figures to `--out-dir`:
  1. fig1_raw_and_matched_filter.png
  2. fig2_stft_and_bg_sub.png
  3. fig3_handcrafted_features.png
  4. fig4_four_class_comparison.png (when 4-class dataset samples exist)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save_fig1_raw_and_matched_filter(out_path: Path, rec, prep) -> None:
    fs = prep.fs
    raw = np.asarray(rec.raw, dtype=np.float64)
    t_raw = np.arange(len(raw)) / fs
    corr_env = np.asarray(prep.corr_env, dtype=np.float64)
    t_env = np.arange(len(corr_env)) / fs
    peaks = np.asarray(prep.peak_indices, dtype=np.int64)

    fig, axes = plt.subplots(3, 1, figsize=(12, 9.5), constrained_layout=True)
    fig.suptitle(
        f"Fig 1. Raw Waveform & Matched-Filter Synchronization | "
        f"{rec.sample_id or 'Sample'} ({rec.gesture or 'unknown'}) | "
        f"Device={rec.device_model}, fs={fs} Hz",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel 1: Raw waveform
    ax0 = axes[0]
    ax0.plot(t_raw, raw, color="#1f77b4", linewidth=0.55)
    if len(peaks) > 0:
        ax0.axvspan(
            float(peaks[0] / fs),
            float(peaks[-1] / fs),
            color="#ff7f0e",
            alpha=0.14,
            label=f"TX Active Span ({peaks[0]/fs:.2f}s - {peaks[-1]/fs:.2f}s)",
        )
        ax0.legend(loc="upper right", fontsize=9)
    ax0.set_title(
        f"1.1 Raw Microphone Waveform (N={len(raw)}, dur={len(raw)/fs:.2f} s, clip={rec.clip_count})",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
    )
    ax0.set_xlabel("Time (s)")
    ax0.set_ylabel("Amplitude")
    ax0.grid(True, alpha=0.3)

    # Panel 2: Full matched-filter envelope
    ax1 = axes[1]
    ax1.plot(t_env, corr_env, color="#2ca02c", linewidth=0.85, label="Matched-Filter Envelope (4.5-10.5 kHz)")
    if len(peaks) > 0:
        ax1.plot(
            t_env[peaks],
            corr_env[peaks],
            "ro",
            markersize=4.5,
            label=f"Detected Chirp Peaks (n={len(peaks)}, |NCC|={prep.max_ncc:.3f}, SNR={prep.snr_db:.1f} dB)",
        )
    if corr_env.size > 0:
        ax1.set_ylim(0.0, float(np.max(corr_env)) * 1.24)
    ax1.set_title(
        "1.2 Chirp Matched-Filter Correlation Envelope & Frame Synchronization",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
    )
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Correlation Env.")
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Panel 3: Zoomed single chirp correlation peak example
    ax2 = axes[2]
    if len(peaks) > 0:
        mid_idx = len(peaks) // 2
        p_ref = int(peaks[mid_idx])
        win_pre = int(0.010 * fs)   # -10 ms
        win_post = int(0.025 * fs)  # +25 ms
        i_start = max(0, p_ref - win_pre)
        i_end = min(len(corr_env), p_ref + win_post)
        rel_ms = (np.arange(i_start, i_end) - p_ref) * (1000.0 / fs)
        seg = corr_env[i_start:i_end]
        ax2.plot(rel_ms, seg, color="#9467bd", linewidth=1.3, label="Zoomed Correlation Peak")
        ax2.axvline(0.0, color="#d62728", linestyle="--", linewidth=1.1, label="Direct-Path Peak (0 ms)")
        ax2.axvspan(0.5, 4.0, color="#17becf", alpha=0.12, label="Near-Field Hand Echo Window (~0.08-0.68 m)")
        ax2.legend(loc="upper right", fontsize=9)
        ax2.set_title(
            f"1.3 Zoomed Single Chirp Correlation Peak Example (Frame #{mid_idx + 1} at t={p_ref/fs:.3f} s)",
            loc="left",
            fontsize=10.5,
            fontweight="bold",
        )
    else:
        ax2.text(0.5, 0.5, "No chirp correlation peaks detected", ha="center", va="center")
        ax2.set_title("1.3 Zoomed Single Chirp Correlation Peak Example", loc="left", fontsize=10.5)
    ax2.set_xlabel("Relative Lag to Direct-Path Peak (ms)")
    ax2.set_ylabel("Correlation Env.")
    ax2.grid(True, alpha=0.3)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _save_fig2_stft_and_bg_sub(out_path: Path, rec, prep) -> None:
    stft_f = np.asarray(prep.stft_freqs, dtype=np.float64)
    stft_t = np.asarray(prep.stft_times, dtype=np.float64)
    stft_db = np.asarray(prep.stft_mag_db, dtype=np.float64)
    f_times = np.asarray(prep.frame_times_s, dtype=np.float64)

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), constrained_layout=True)
    fig.suptitle(
        f"Fig 2. STFT Chirp Sweep & Background-Subtracted Motion Signature | "
        f"{rec.sample_id or 'Sample'} ({rec.gesture or 'unknown'})",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel 1: 4.5-10.5 kHz STFT sweep
    ax0 = axes[0]
    f_mask = (stft_f >= 4500.0) & (stft_f <= 10500.0)
    if stft_db.size > 0 and np.any(f_mask):
        z_band = stft_db[f_mask, :]
        vmax = float(np.percentile(z_band, 99.5))
        vmin = vmax - 50.0
        pcm0 = ax0.pcolormesh(
            stft_t,
            stft_f[f_mask] / 1000.0,
            z_band,
            shading="auto",
            cmap="inferno",
            vmin=vmin,
            vmax=vmax,
        )
        fig.colorbar(pcm0, ax=ax0, label="Mag (dB)")
    else:
        ax0.text(0.5, 0.5, "No STFT data available", ha="center", va="center")
    ax0.set_title("2.1 Bandpass STFT Spectrogram (4.5-10.5 kHz Periodic Chirp Sweeps)", loc="left", fontsize=10.5, fontweight="bold")
    ax0.set_xlabel("Time (s)")
    ax0.set_ylabel("Frequency (kHz)")

    # Panel 2: Background-subtracted delta-STFT across frames
    ax1 = axes[1]
    frame_diff = np.asarray(prep.frame_stft_diff, dtype=np.float64)
    if frame_diff.size > 0 and len(f_times) >= 2:
        if frame_diff.ndim == 3:
            # (n_frames, n_freqs, n_t) -> mean absolute change per frame & freq
            delta_tf = np.mean(np.abs(frame_diff), axis=2)
        elif frame_diff.ndim == 2:
            delta_tf = np.abs(frame_diff)
        else:
            delta_tf = np.zeros((0, 0))

        if delta_tf.size > 0 and delta_tf.shape[0] == len(f_times):
            n_f = delta_tf.shape[1]
            if np.sum(f_mask) == n_f:
                f_axis_khz = stft_f[f_mask] / 1000.0
            elif len(stft_f) == n_f:
                f_axis_khz = stft_f / 1000.0
            else:
                f_axis_khz = np.linspace(4.5, 10.5, n_f)
            d_vmax = float(np.percentile(delta_tf, 99.0))
            pcm1 = ax1.pcolormesh(
                f_times,
                f_axis_khz,
                delta_tf.T,
                shading="auto",
                cmap="magma",
                vmin=0.0,
                vmax=max(d_vmax, 1e-6),
            )
            fig.colorbar(pcm1, ax=ax1, label="|Delta STFT|")
        else:
            ax1.text(0.5, 0.5, "Delta-STFT dimensions unavailable", ha="center", va="center")
    else:
        ax1.text(0.5, 0.5, "Insufficient frames for delta-STFT", ha="center", va="center")
    ax1.set_title("2.2 Background-Subtracted Delta-STFT Across Synced Frames", loc="left", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Frame Time (s)")
    ax1.set_ylabel("Frequency (kHz)")

    # Panel 3: Background-subtracted echo range-time map
    ax2 = axes[2]
    echo_map = np.asarray(prep.echo_diff_map, dtype=np.float64)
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
        pcm2 = ax2.pcolormesh(
            f_times,
            dists,
            echo_db,
            shading="auto",
            cmap="viridis",
            vmin=e_vmin,
            vmax=e_vmax,
        )
        fig.colorbar(pcm2, ax=ax2, label="|Delta Echo| (dB)")
    else:
        ax2.text(0.5, 0.5, "Insufficient frames for echo range-time map", ha="center", va="center")
    ax2.set_title("2.3 Background-Subtracted Echo Range-Time Map (0.03-1.00 m)", loc="left", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Frame Time (s)")
    ax2.set_ylabel("Excess Range (m)")

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _save_fig3_handcrafted_features(out_path: Path, rec, prep, feat) -> None:
    summary = feat.per_frame_summary
    f_times = np.asarray(prep.frame_times_s, dtype=np.float64)

    spec = [
        ("frame_energy", "Frame Energy (dB / RMS)", "#1f77b4"),
        ("spectral_centroid_hz", "Spectral Centroid (Hz)", "#ff7f0e"),
        ("peak_freq_shift_hz", "Peak Frequency Shift (Hz)", "#2ca02c"),
        ("band_delta_energy", "Band Delta Energy", "#d62728"),
        ("pos_neg_shift_ratio", "Pos / Neg Shift Ratio", "#9467bd"),
    ]

    fig, axes = plt.subplots(5, 1, figsize=(11.5, 11.5), sharex=True, constrained_layout=True)
    fig.suptitle(
        f"Fig 3. Handcrafted Frame-Level Acoustic Features (PDF Page 8) | "
        f"{rec.sample_id or 'Sample'} ({rec.gesture or 'unknown'})",
        fontsize=12.5,
        fontweight="bold",
    )

    for ax, (key, ylabel, color) in zip(axes, spec):
        vals = np.asarray(summary.get(key, []), dtype=np.float64)
        if len(vals) > 0 and len(f_times) == len(vals):
            ax.plot(f_times, vals, marker="o", markersize=3.5, linewidth=1.4, color=color)
            if len(f_times) >= 3:
                t0, t3 = float(f_times[0]), float(f_times[-1])
                t1 = t0 + (t3 - t0) / 3.0
                t2 = t0 + 2.0 * (t3 - t0) / 3.0
                ax.axvline(t1, color="gray", linestyle=":", linewidth=0.9, alpha=0.7)
                ax.axvline(t2, color="gray", linestyle=":", linewidth=0.9, alpha=0.7)
        elif len(vals) > 0:
            ax.plot(np.arange(len(vals)), vals, marker="o", markersize=3.5, linewidth=1.4, color=color)
        else:
            ax.text(0.5, 0.5, f"Feature '{key}' unavailable", ha="center", va="center")
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(key, loc="left", fontsize=9.8, fontweight="bold")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Frame Time (s)  [dotted lines mark Early / Mid / Late 3-segment boundaries]")
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _save_fig4_four_class_comparison(
    out_path: Path,
    samples: list[tuple[str, object, object, object]],
) -> None:
    """Plot side-by-side 4-class echo range-time maps and key handcrafted features."""
    n_cls = len(samples)
    fig, axes = plt.subplots(3, n_cls, figsize=(15.5, 9.8), constrained_layout=True)
    fig.suptitle(
        "Fig 4. Four-Class Real Acoustic Signature Comparison (G0 Static vs G1/G2/G3)",
        fontsize=13,
        fontweight="bold",
    )

    # Compute shared colorbar / y-axis ranges across all 4 classes for fair visual comparison
    echo_dbs: list[np.ndarray] = []
    echo_rms_all: list[np.ndarray] = []
    range_all: list[np.ndarray] = []
    for _, _, prep, feat in samples:
        echo_map = np.asarray(prep.echo_diff_map, dtype=np.float64)
        f_times = np.asarray(prep.frame_times_s, dtype=np.float64)
        dists = np.asarray(prep.echo_dists_m, dtype=np.float64)
        if echo_map.size > 0 and len(f_times) >= 2 and len(dists) >= 2:
            echo_plot = echo_map.T if echo_map.shape == (len(f_times), len(dists)) else echo_map
            echo_dbs.append(20.0 * np.log10(np.maximum(echo_plot, 1e-6)))
        else:
            echo_dbs.append(np.zeros((0, 0)))

        rms_vals = np.asarray(feat.per_frame_summary.get("hand_echo_rms", []), dtype=np.float64)
        rng_vals = np.asarray(feat.per_frame_summary.get("hand_echo_range_m", []), dtype=np.float64)
        echo_rms_all.append(rms_vals)
        range_all.append(rng_vals)

    valid_dbs = [arr for arr in echo_dbs if arr.size > 0]
    if valid_dbs:
        e_vmax = float(max(np.percentile(arr, 99.0) for arr in valid_dbs))
        e_vmin = e_vmax - 28.0
    else:
        e_vmin, e_vmax = -40.0, 0.0

    valid_rms = [arr for arr in echo_rms_all if arr.size > 0]
    rms_ymax = float(max(np.max(arr) for arr in valid_rms)) * 1.15 if valid_rms else 1.0

    valid_rng = [arr for arr in range_all if arr.size > 0]
    rng_ymax = float(max(np.max(arr) for arr in valid_rng)) * 1.15 if valid_rng else 0.7

    pcm_ref = None
    for col, (title_label, rec, prep, feat) in enumerate(samples):
        f_times = np.asarray(prep.frame_times_s, dtype=np.float64)
        dists = np.asarray(prep.echo_dists_m, dtype=np.float64)

        # Row 0: Echo Range-Time Map (shared dB scale)
        ax_map = axes[0, col]
        echo_db = echo_dbs[col]
        if echo_db.size > 0:
            pcm_ref = ax_map.pcolormesh(
                f_times,
                dists,
                echo_db,
                shading="auto",
                cmap="viridis",
                vmin=e_vmin,
                vmax=e_vmax,
            )
        ax_map.set_title(
            f"{title_label}\n({rec.sample_id}, |NCC|={prep.max_ncc:.3f})",
            fontsize=10,
            fontweight="bold",
        )
        if col == 0:
            ax_map.set_ylabel("Excess Range (m)")
        ax_map.set_ylim(0.03, 0.85)

        # Row 1: Hand Echo RMS over frame time (shared y scale)
        ax_rms = axes[1, col]
        rms_vals = echo_rms_all[col]
        if len(rms_vals) > 0 and len(f_times) == len(rms_vals):
            ax_rms.plot(f_times, rms_vals, marker="o", markersize=3, linewidth=1.4, color="#1f77b4")
            ax_rms.fill_between(f_times, 0.0, rms_vals, color="#1f77b4", alpha=0.15)
        ax_rms.set_ylim(0.0, max(rms_ymax, 1e-3))
        ax_rms.grid(True, alpha=0.3)
        if col == 0:
            ax_rms.set_ylabel("Hand Echo RMS")
        if len(rms_vals) > 0:
            trim = rms_vals[2:-2] if len(rms_vals) > 6 else rms_vals
            rms_title = f"Trimmed Med={float(np.median(trim)):.3f} | Peak={float(np.max(rms_vals)):.3f}"
        else:
            rms_title = "Hand Echo RMS"
        ax_rms.set_title(rms_title, fontsize=9.2, loc="left")

        # Row 2: Hand Echo Peak Range (m) & Peak Freq Shift annotation
        ax_rng = axes[2, col]
        rng_vals = range_all[col]
        shift_vals = np.asarray(feat.per_frame_summary.get("peak_freq_shift_hz", []), dtype=np.float64)
        if len(rng_vals) > 0 and len(f_times) == len(rng_vals):
            ax_rng.plot(f_times, rng_vals, marker="s", markersize=3, linewidth=1.3, color="#d62728", label="Echo Range (m)")
        ax_rng.set_ylim(0.0, max(rng_ymax, 0.7))
        ax_rng.grid(True, alpha=0.3)
        ax_rng.set_xlabel("Frame Time (s)")
        if col == 0:
            ax_rng.set_ylabel("Peak Echo Range (m)")
        shift_std = float(np.std(shift_vals)) if len(shift_vals) else 0.0
        ax_rng.set_title(f"Peak Shift Std={shift_std:.1f} Hz", fontsize=9.2, loc="left")

    if pcm_ref is not None:
        fig.colorbar(pcm_ref, ax=axes[0, :], location="right", shrink=0.85, label="|Delta Echo| (dB)")

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate explainability figures (160 DPI PNG) from phyphox capture ZIPs."
    )
    parser.add_argument(
        "--zip",
        type=Path,
        default=Path("dataset/G2_right_to_left/G2_P01_R02.zip"),
        help="Path to primary input phyphox .zip file for fig1-fig3",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("dataset"),
        help="Dataset root directory used to build fig4 4-class comparison when available",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/report_figures"),
        help="Output directory for report PNG figures",
    )
    args = parser.parse_args()

    if not args.zip.exists():
        print(f"[error] ZIP file not found: {args.zip}", file=sys.stderr)
        return 1

    from acoustic_gesture_recognition.features import extract_features
    from acoustic_gesture_recognition.io_utils import load_phyphox_zip
    from acoustic_gesture_recognition.preprocess import PreprocessConfig, preprocess_sample

    rec = load_phyphox_zip(args.zip)
    cfg = PreprocessConfig(use_bg_sub=True)
    prep = preprocess_sample(rec, cfg)
    feat = extract_features(prep, cfg)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig1_path = args.out_dir / "fig1_raw_and_matched_filter.png"
    fig2_path = args.out_dir / "fig2_stft_and_bg_sub.png"
    fig3_path = args.out_dir / "fig3_handcrafted_features.png"

    _save_fig1_raw_and_matched_filter(fig1_path, rec, prep)
    _save_fig2_stft_and_bg_sub(fig2_path, rec, prep)
    _save_fig3_handcrafted_features(fig3_path, rec, prep, feat)

    generated_paths = [fig1_path, fig2_path, fig3_path]

    four_class_specs = [
        ("G0: Static", args.dataset_dir / "G0_static" / "G0_P01_R01.zip"),
        ("G1: Left -> Right", args.dataset_dir / "G1_left_to_right" / "G1_P01_R01.zip"),
        ("G2: Right -> Left", args.dataset_dir / "G2_right_to_left" / "G2_P01_R02.zip"),
        ("G3: Approach / Recede", args.dataset_dir / "G3_approach_recede" / "G3_P01_R01.zip"),
    ]
    if all(p.exists() for _, p in four_class_specs):
        four_samples = []
        for label, zip_p in four_class_specs:
            s_rec = load_phyphox_zip(zip_p)
            s_prep = preprocess_sample(s_rec, cfg)
            s_feat = extract_features(s_prep, cfg)
            four_samples.append((label, s_rec, s_prep, s_feat))
        fig4_path = args.out_dir / "fig4_four_class_comparison.png"
        _save_fig4_four_class_comparison(fig4_path, four_samples)
        generated_paths.append(fig4_path)

    print(
        f"GENERATED_FIGURES sample={rec.sample_id} fs={prep.fs} chirps={len(prep.peak_indices)} "
        f"max_ncc={prep.max_ncc:.4f} snr_db={prep.snr_db:.2f} quality_ok={prep.quality_ok}"
    )
    for path in generated_paths:
        print(f"  - {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
