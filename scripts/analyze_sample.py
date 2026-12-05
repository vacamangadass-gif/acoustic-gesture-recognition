"""Analyze a phyphox Acoustic Gesture Capture V1 ZIP export.

Performs:
1. CSV & metadata validation (checks invalid/NaN rows, clipping, probe template).
2. Standard 16-bit PCM mono WAV reconstruction at actual mic_rate.
3. 4.5-10.5 kHz bandpass filtering & matched-filter chirp synchronization.
4. Detection of 10 Hz probe frames and check for 20 ms restart artifacts.
5. STFT spectrogram and phase-aligned coherent background-subtracted echo map.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import struct
import wave
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal


SPEED_OF_SOUND_MPS = 343.0


def _read_csv_from_zip(zf: zipfile.ZipFile, match_sub: str) -> list[list[str]]:
    target = next(
        (n for n in zf.namelist() if match_sub in n.lower() and n.lower().endswith(".csv")),
        None,
    )
    if target is None:
        raise FileNotFoundError(f"Could not find CSV matching '{match_sub}' in {zf.filename}")
    with zf.open(target) as fp:
        return list(csv.reader(io.TextIOWrapper(fp, encoding="utf-8-sig")))


def load_phyphox_zip(zip_path: Path) -> dict:
    with zipfile.ZipFile(zip_path, "r") as zf:
        raw_rows = _read_csv_from_zip(zf, "raw audio")
        probe_rows = _read_csv_from_zip(zf, "probe template")
        meta_rows = _read_csv_from_zip(zf, "metadata")

        device_info = {}
        try:
            dev_rows = _read_csv_from_zip(zf, "meta/device")
            for r in dev_rows[1:]:
                if len(r) >= 2:
                    device_info[r[0].strip()] = r[1].strip()
        except FileNotFoundError:
            pass

        time_events = []
        try:
            t_rows = _read_csv_from_zip(zf, "meta/time")
            for r in t_rows[1:]:
                if len(r) >= 4:
                    time_events.append(
                        {
                            "event": r[0].strip(),
                            "experiment_time_s": float(r[1]),
                            "system_time_text": r[3].strip(),
                        }
                    )
        except FileNotFoundError:
            pass

    meta_header = [h.strip() for h in meta_rows[0]]
    meta_vals = [float(v) for v in meta_rows[1]]
    metadata = dict(zip(meta_header, meta_vals))

    samples: list[float] = []
    skipped_invalid = 0
    for row in raw_rows[1:]:
        text = row[0].strip() if row else ""
        if not text:
            skipped_invalid += 1
            continue
        try:
            val = float(text)
        except ValueError:
            skipped_invalid += 1
            continue
        if not math.isfinite(val):
            skipped_invalid += 1
            continue
        samples.append(val)

    probe_idx: list[float] = []
    probe_val: list[float] = []
    for row in probe_rows[1:]:
        if len(row) >= 2 and row[0].strip() and row[1].strip():
            probe_idx.append(float(row[0]))
            probe_val.append(float(row[1]))

    return {
        "raw": np.asarray(samples, dtype=np.float64),
        "skipped_invalid": skipped_invalid,
        "probe_index": np.asarray(probe_idx, dtype=np.float64),
        "probe_template": np.asarray(probe_val, dtype=np.float64),
        "metadata": metadata,
        "device_info": device_info,
        "time_events": time_events,
    }


def write_wav_pcm16(wav_path: Path, samples: np.ndarray, sample_rate: int) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = np.rint(clipped * 32767.0).astype("<i2")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def analyze_recording(data: dict) -> dict:
    raw = data["raw"]
    probe = data["probe_template"]
    meta = data["metadata"]
    fs = int(round(meta.get("mic_rate", 48000.0)))

    # Validate probe template structure (960 zeros, 1440 chirp, 2400 zeros for 48 kHz)
    n_pre = int(round(0.02 * fs))
    n_chirp = int(round(0.03 * fs))
    n_post = int(round(0.05 * fs))
    chirp_wave = probe[n_pre : n_pre + n_chirp]
    probe_checks = {
        "probe_len": int(len(probe)),
        "pre_zero_max": float(np.max(np.abs(probe[:n_pre]))) if len(probe) >= n_pre else None,
        "chirp_max": float(np.max(np.abs(chirp_wave))) if len(chirp_wave) > 0 else None,
        "post_zero_max": float(np.max(np.abs(probe[n_pre + n_chirp :]))) if len(probe) > n_pre + n_chirp else None,
    }

    # Basic raw stats
    clip_count = int(np.sum(np.abs(raw) >= 0.999))
    max_abs = float(np.max(np.abs(raw)))
    rms = float(np.sqrt(np.mean(raw**2)))

    # Zero-phase 4th-order Butterworth bandpass around 4.5-10.5 kHz
    nyq = 0.5 * fs
    sos = signal.butter(4, [4500.0 / nyq, 10500.0 / nyq], btype="bandpass", output="sos")
    bp_audio = signal.sosfiltfilt(sos, raw)
    bp_rms = float(np.sqrt(np.mean(bp_audio**2)))

    # Matched filter correlation + analytic complex envelope
    corr_raw = signal.correlate(bp_audio, chirp_wave, mode="valid")
    analytic_corr = signal.hilbert(corr_raw)
    env = np.abs(analytic_corr)

    # Noise floor estimation using MAD on envelope
    env_median = float(np.median(env))
    env_mad = float(np.median(np.abs(env - env_median))) * 1.4826
    noise_floor = max(env_median, env_mad, 1e-9)

    # Primary chirp peak detection (~10 Hz -> 4800 samples, min spacing 60 ms = 2880 samples)
    peak_height = max(noise_floor * 5.0, float(np.max(env)) * 0.12)
    peaks, _ = signal.find_peaks(
        env,
        distance=int(0.060 * fs),
        height=peak_height,
        prominence=peak_height * 0.5,
    )

    # Secondary check for 20 ms restart artifacts (min spacing 12 ms = 576 samples)
    fine_peaks, _ = signal.find_peaks(
        env,
        distance=int(0.012 * fs),
        height=peak_height,
        prominence=peak_height * 0.4,
    )

    intervals_samples = np.diff(peaks) if len(peaks) >= 2 else np.array([], dtype=np.int64)
    intervals_ms = intervals_samples * (1000.0 / fs)
    fine_intervals_ms = np.diff(fine_peaks) * (1000.0 / fs) if len(fine_peaks) >= 2 else np.array([])
    short_restart_count = int(np.sum((fine_intervals_ms >= 15.0) & (fine_intervals_ms <= 30.0)))

    snr_db = float(20.0 * math.log10(float(np.median(env[peaks])) / noise_floor)) if len(peaks) > 0 else 0.0

    # STFT spectrogram (4-11 kHz)
    stft_f, stft_t, stft_z = signal.stft(bp_audio, fs=fs, window="hann", nperseg=1024, noverlap=768)
    stft_mag_db = 20.0 * np.log10(np.abs(stft_z) + 1e-9)

    # Coherent background-subtracted echo map around each detected direct-path peak
    lag_pre = int(0.005 * fs)   # -5 ms before direct peak
    lag_post = int(0.025 * fs)  # +25 ms after direct peak (~4.3 m one-way, slice 0-1.0 m for plot)
    frame_times_s = np.array([])
    echo_dist_m = np.array([])
    echo_diff_map = np.zeros((0, 0))
    motion_metrics = {}

    if len(peaks) >= 3:
        valid_peaks = [p for p in peaks if p - lag_pre >= 0 and p + lag_post < len(analytic_corr)]
        if len(valid_peaks) >= 3:
            frames_c = np.stack([analytic_corr[p - lag_pre : p + lag_post] for p in valid_peaks], axis=0)
            # Phase-align each frame to its direct-path peak phase before coherent subtraction
            peak_phases = np.angle(frames_c[:, lag_pre])[:, None]
            frames_aligned = frames_c * np.exp(-1j * peak_phases)
            bg_template = np.median(np.real(frames_aligned), axis=0) + 1j * np.median(np.imag(frames_aligned), axis=0)
            diff_mag = np.abs(frames_aligned - bg_template[None, :])

            # Also compute envelope difference for robustness against small timing jitter
            frames_env = np.abs(frames_c)
            bg_env = np.median(frames_env, axis=0)
            env_diff = np.abs(frames_env - bg_env[None, :])

            # Map positive lags (0..1.0 m)
            lags_samples = np.arange(-lag_pre, lag_post)
            dists_m = lags_samples * (SPEED_OF_SOUND_MPS / (2.0 * fs))
            mask_roi = (dists_m >= 0.03) & (dists_m <= 1.00)

            frame_times_s = np.asarray(valid_peaks, dtype=np.float64) / fs
            echo_dist_m = dists_m[mask_roi]
            echo_diff_map = env_diff[:, mask_roi]
            coh_diff_roi = diff_mag[:, mask_roi]

            # Per-frame dynamic motion energy in 0.08-0.65 m target zone
            mask_hand = (echo_dist_m >= 0.08) & (echo_dist_m <= 0.65)
            frame_motion_env = np.sqrt(np.mean(echo_diff_map[:, mask_hand] ** 2, axis=1))
            frame_motion_coh = np.sqrt(np.mean(coh_diff_roi[:, mask_hand] ** 2, axis=1))
            baseline_motion = float(np.percentile(frame_motion_env, 20))
            peak_motion = float(np.max(frame_motion_env))
            motion_peak_idx = int(np.argmax(frame_motion_env))
            motion_metrics = {
                "aligned_frames": int(len(valid_peaks)),
                "hand_zone_m": [0.08, 0.65],
                "baseline_env_diff_rms": baseline_motion,
                "peak_env_diff_rms": peak_motion,
                "motion_contrast_ratio": float(peak_motion / max(baseline_motion, 1e-9)),
                "peak_motion_time_s": float(frame_times_s[motion_peak_idx]),
                "peak_coherent_diff_rms": float(np.max(frame_motion_coh)),
                "per_frame_motion_rms": [round(float(x), 4) for x in frame_motion_env],
            }

    return {
        "fs_hz": fs,
        "sample_count": int(len(raw)),
        "duration_s": float(len(raw) / fs),
        "skipped_invalid": data["skipped_invalid"],
        "clip_count": clip_count,
        "max_abs": max_abs,
        "rms": rms,
        "bp_rms": bp_rms,
        "probe_checks": probe_checks,
        "device_model": data["device_info"].get("deviceModel", "unknown"),
        "phyphox_version": data["device_info"].get("version", "unknown"),
        "time_events": data["time_events"],
        "tx_detection": {
            "chirp_count": int(len(peaks)),
            "tx_start_s": float(peaks[0] / fs) if len(peaks) > 0 else None,
            "tx_end_s": float(peaks[-1] / fs) if len(peaks) > 0 else None,
            "interval_median_samples": float(np.median(intervals_samples)) if len(intervals_samples) > 0 else None,
            "interval_mean_samples": float(np.mean(intervals_samples)) if len(intervals_samples) > 0 else None,
            "interval_std_samples": float(np.std(intervals_samples)) if len(intervals_samples) > 0 else None,
            "interval_median_ms": float(np.median(intervals_ms)) if len(intervals_ms) > 0 else None,
            "interval_min_ms": float(np.min(intervals_ms)) if len(intervals_ms) > 0 else None,
            "interval_max_ms": float(np.max(intervals_ms)) if len(intervals_ms) > 0 else None,
            "rep_freq_median_hz": float(1000.0 / np.median(intervals_ms)) if len(intervals_ms) > 0 else None,
            "short_20ms_restart_intervals": short_restart_count,
            "direct_path_snr_db": snr_db,
        },
        "motion_metrics": motion_metrics,
        "_arrays": {
            "raw": raw,
            "env": env,
            "peaks": peaks,
            "stft_f": stft_f,
            "stft_t": stft_t,
            "stft_mag_db": stft_mag_db,
            "frame_times_s": frame_times_s,
            "echo_dist_m": echo_dist_m,
            "echo_diff_map": echo_diff_map,
        },
    }


def save_diagnostic_plot(
    out_png: Path,
    sample_id: str,
    gesture: str,
    report: dict,
) -> None:
    arr = report["_arrays"]
    fs = report["fs_hz"]
    raw = arr["raw"]
    env = arr["env"]
    peaks = arr["peaks"]
    t_raw = np.arange(len(raw)) / fs
    t_env = np.arange(len(env)) / fs

    fig, axes = plt.subplots(4, 1, figsize=(12, 11), constrained_layout=True)
    fig.suptitle(
        f"Acoustic Gesture Diagnostic | {sample_id} ({gesture}) | "
        f"fs={fs} Hz, N={report['sample_count']} ({report['duration_s']:.2f} s), "
        f"Chirps={report['tx_detection']['chirp_count']}",
        fontsize=12,
        fontweight="bold",
    )

    # Panel 1: Raw Audio
    ax0 = axes[0]
    ax0.plot(t_raw, raw, color="#1f77b4", linewidth=0.5)
    if report["tx_detection"]["tx_start_s"] is not None:
        ax0.axvspan(
            report["tx_detection"]["tx_start_s"],
            report["tx_detection"]["tx_end_s"],
            color="#ff7f0e",
            alpha=0.14,
            label="Detected TX Active Span",
        )
        ax0.legend(loc="upper right", fontsize=9)
    ax0.set_title("1. Raw Microphone Waveform (Normalized [-1, +1])", loc="left", fontsize=10)
    ax0.set_xlabel("Time (s)")
    ax0.set_ylabel("Amplitude")
    ax0.grid(True, alpha=0.3)

    # Panel 2: Matched Filter Envelope
    ax1 = axes[1]
    ax1.plot(t_env, env, color="#2ca02c", linewidth=0.8, label="Matched Filter Envelope (4.5-10.5 kHz)")
    if len(peaks) > 0:
        ax1.plot(t_env[peaks], env[peaks], "ro", markersize=4, label=f"Detected Chirp Peaks (n={len(peaks)})")
    ax1.set_title("2. Chirp Matched-Filter Synchronization (Target: 10 Hz / 100 ms)", loc="left", fontsize=10)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Corr. Mag.")
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Panel 3: STFT Spectrogram (4-11 kHz)
    ax2 = axes[2]
    stft_f = arr["stft_f"]
    f_mask = (stft_f >= 4000.0) & (stft_f <= 11000.0)
    z_band = arr["stft_mag_db"][f_mask, :]
    vmax = float(np.percentile(z_band, 99.5))
    vmin = vmax - 50.0
    pcm = ax2.pcolormesh(
        arr["stft_t"],
        stft_f[f_mask] / 1000.0,
        z_band,
        shading="auto",
        cmap="inferno",
        vmin=vmin,
        vmax=vmax,
    )
    fig.colorbar(pcm, ax=ax2, label="Mag (dB)")
    ax2.set_title("3. Bandpass STFT Spectrogram (4-11 kHz)", loc="left", fontsize=10)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Freq (kHz)")

    # Panel 4: Background-Subtracted Echo Map
    ax3 = axes[3]
    echo_map = arr["echo_diff_map"]
    if echo_map.size > 0:
        f_times = arr["frame_times_s"]
        dists = arr["echo_dist_m"]
        echo_db = 20.0 * np.log10(echo_map.T + 1e-6)
        e_vmax = float(np.percentile(echo_db, 99.0))
        e_vmin = e_vmax - 28.0
        pcm2 = ax3.pcolormesh(
            f_times,
            dists,
            echo_db,
            shading="auto",
            cmap="viridis",
            vmin=e_vmin,
            vmax=e_vmax,
        )
        fig.colorbar(pcm2, ax=ax3, label="|Diff| (dB)")
        ax3.set_title("4. Background-Subtracted Echo Envelope (0.03-1.00 m Excess Range vs Time)", loc="left", fontsize=10)
        ax3.set_xlabel("Frame Time (s)")
        ax3.set_ylabel("Excess Range (m)")
    else:
        ax3.text(0.5, 0.5, "Insufficient chirp frames (<3) for range-time echo map", ha="center", va="center")
        ax3.set_title("4. Background-Subtracted Echo Envelope", loc="left", fontsize=10)

    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze phyphox Acoustic Gesture Capture V1 export ZIP.")
    parser.add_argument("zip_path", type=Path, help="Path to exported phyphox .zip file")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to save WAV, PNG, and JSON report")
    parser.add_argument("--gesture", default="unknown", help="Gesture label (e.g., G0, G1, G2, G3)")
    parser.add_argument("--sample-id", default="", help="Sample identifier (defaults to ZIP stem)")
    args = parser.parse_args()

    sample_id = args.sample_id or args.zip_path.stem
    args.out_dir.mkdir(parents=True, exist_ok=True)

    data = load_phyphox_zip(args.zip_path)
    report = analyze_recording(data)

    wav_path = args.out_dir / f"{sample_id}.wav"
    png_path = args.out_dir / "diagnostic_overview.png"
    json_path = args.out_dir / "analysis_report.json"

    write_wav_pcm16(wav_path, data["raw"], report["fs_hz"])
    save_diagnostic_plot(png_path, sample_id, args.gesture, report)

    serializable = {k: v for k, v in report.items() if k != "_arrays"}
    serializable["sample_id"] = sample_id
    serializable["gesture"] = args.gesture
    serializable["wav_path"] = str(wav_path)
    serializable["diagnostic_png"] = str(png_path)
    json_path.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")

    tx = report["tx_detection"]
    mm = report["motion_metrics"]
    print(f"SAMPLE={sample_id} GESTURE={args.gesture} DEVICE={report['device_model']}")
    print(f"RAW: fs={report['fs_hz']}Hz N={report['sample_count']} dur={report['duration_s']:.3f}s "
          f"invalid={report['skipped_invalid']} clip={report['clip_count']} max={report['max_abs']:.5f} rms={report['rms']:.5f}")
    print(f"TX: chirps={tx['chirp_count']} span=[{tx['tx_start_s']}, {tx['tx_end_s']}] "
          f"median_ms={tx['interval_median_ms']} rep_hz={tx['rep_freq_median_hz']} "
          f"short_20ms={tx['short_20ms_restart_intervals']} snr_db={tx['direct_path_snr_db']:.2f}")
    if mm:
        print(f"MOTION: frames={mm['aligned_frames']} contrast={mm['motion_contrast_ratio']:.2f}x "
              f"peak_time={mm['peak_motion_time_s']:.2f}s")


if __name__ == "__main__":
    main()
