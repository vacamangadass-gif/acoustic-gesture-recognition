"""Signal preprocessing pipeline (B1-B5) and sample quality control (A5)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage, signal

from .io_utils import SampleRecord, generate_default_probe_template

SPEED_OF_SOUND_MPS = 343.0


@dataclass
class PreprocessConfig:
    """Configuration for bandpass filtering, chirp sync, STFT, background subtraction, and QC."""

    f_low: float = 4500.0
    f_high: float = 10500.0
    stft_nperseg: int = 256
    stft_noverlap: int = 192
    stft_fmin: float = 4500.0
    stft_fmax: float = 10500.0
    lag_pre_s: float = 0.005
    lag_post_s: float = 0.025
    use_bg_sub: bool = True
    min_chirp_peaks: int = 3
    min_ncc: float = 0.45
    max_clip_ratio: float = 0.01
    resized_shape: tuple[int, int] = (32, 32)


@dataclass
class PreprocessResult:
    """Intermediate signals, spectrograms, echo maps, and QC flags from preprocessing."""

    fs: int
    dc_removed: np.ndarray
    bandpass: np.ndarray
    corr_env: np.ndarray
    peak_indices: np.ndarray
    frame_times_s: np.ndarray
    intervals_ms: np.ndarray
    snr_db: float
    max_ncc: float
    stft_freqs: np.ndarray
    stft_times: np.ndarray
    stft_mag_db: np.ndarray
    frame_stft_cube: np.ndarray
    frame_stft_diff: np.ndarray
    echo_dists_m: np.ndarray
    echo_diff_map: np.ndarray
    resized_stft: np.ndarray
    quality_ok: bool
    quality_issues: list[str] = field(default_factory=list)


def _extract_padded_slice(arr: np.ndarray, start: int, end: int) -> np.ndarray:
    """Slice arr[start:end] with zero padding if boundaries extend beyond arr."""
    length = end - start
    out = np.zeros(length, dtype=arr.dtype)
    src_start = max(0, start)
    src_end = min(len(arr), end)
    if src_end > src_start:
        dst_start = src_start - start
        out[dst_start : dst_start + (src_end - src_start)] = arr[src_start:src_end]
    return out


def _extract_chirp_template(rec: SampleRecord, fs: int) -> np.ndarray:
    n_pre = int(round(0.02 * fs))
    n_chirp = int(round(0.03 * fs))
    probe = np.asarray(rec.probe_template, dtype=np.float64)
    if probe.size >= n_pre + n_chirp:
        chirp = probe[n_pre : n_pre + n_chirp]
        if np.max(np.abs(chirp)) > 1e-12:
            return chirp
    default_probe = generate_default_probe_template(fs)
    return default_probe[n_pre : n_pre + n_chirp]


def _empty_result(fs: int, cfg: PreprocessConfig, issues: list[str]) -> PreprocessResult:
    empty_1d = np.zeros(0, dtype=np.float64)
    empty_2d = np.zeros((0, 0), dtype=np.float64)
    empty_3d = np.zeros((0, 0, 0), dtype=np.float64)
    return PreprocessResult(
        fs=fs,
        dc_removed=empty_1d,
        bandpass=empty_1d,
        corr_env=empty_1d,
        peak_indices=np.zeros(0, dtype=np.int64),
        frame_times_s=empty_1d,
        intervals_ms=empty_1d,
        snr_db=0.0,
        max_ncc=0.0,
        stft_freqs=empty_1d,
        stft_times=empty_1d,
        stft_mag_db=empty_2d,
        frame_stft_cube=empty_3d,
        frame_stft_diff=empty_3d,
        echo_dists_m=empty_1d,
        echo_diff_map=empty_2d,
        resized_stft=np.zeros(cfg.resized_shape, dtype=np.float32),
        quality_ok=False,
        quality_issues=issues,
    )


def preprocess_sample(
    rec: SampleRecord, cfg: PreprocessConfig | None = None
) -> PreprocessResult:
    """Run B1-B5 signal preprocessing and A5 quality checks on a SampleRecord."""
    if cfg is None:
        cfg = PreprocessConfig()

    fs = int(rec.fs) if rec.fs > 0 else 48000
    raw = np.asarray(rec.raw, dtype=np.float64)
    issues: list[str] = []

    if raw.size == 0:
        issues.append("empty_audio")
        return _empty_result(fs, cfg, issues)

    clip_ratio = float(rec.clip_count) / float(max(raw.size, 1))
    if clip_ratio > cfg.max_clip_ratio:
        issues.append(f"excessive_clipping ({clip_ratio:.2%})")

    chirp_wave = _extract_chirp_template(rec, fs)
    min_len = max(len(chirp_wave) + 32, 64)
    if raw.size < min_len:
        issues.append(f"audio_too_short ({raw.size} < {min_len})")
        return _empty_result(fs, cfg, issues)

    # B1: DC removal + zero-phase 4th-order Butterworth bandpass (4.5-10.5 kHz)
    dc_removed = raw - float(np.mean(raw))
    nyq = 0.5 * float(fs)
    low_norm = max(1e-4, min(cfg.f_low / nyq, 0.98))
    high_norm = max(low_norm + 1e-4, min(cfg.f_high / nyq, 0.99))
    sos = signal.butter(4, [low_norm, high_norm], btype="bandpass", output="sos")
    bandpass = signal.sosfiltfilt(sos, dc_removed)

    # B2: Matched filter + analytic envelope + peak synchronization
    corr_raw = signal.correlate(bandpass, chirp_wave, mode="valid")
    analytic_corr = signal.hilbert(corr_raw)
    corr_env = np.abs(analytic_corr)

    chirp_norm = float(np.linalg.norm(chirp_wave))
    win_energy_raw = np.sqrt(
        np.maximum(
            signal.correlate(bandpass ** 2, np.ones(len(chirp_wave), dtype=np.float64), mode="valid"),
            0.0,
        )
    )
    max_win_energy = float(np.max(win_energy_raw)) if win_energy_raw.size > 0 else 0.0
    win_energy_safe = np.maximum(win_energy_raw, 0.05 * max_win_energy + 1e-9)
    ncc_env = np.clip(corr_env / (win_energy_safe * chirp_norm + 1e-18), 0.0, 1.0)
    max_ncc = float(np.clip(np.max(ncc_env), 0.0, 1.0)) if ncc_env.size > 0 else 0.0

    env_median = float(np.median(corr_env))
    env_mad = float(np.median(np.abs(corr_env - env_median))) * 1.4826
    noise_floor = max(env_median, env_mad, 1e-9)

    peak_height = max(noise_floor * 5.0, float(np.max(corr_env)) * 0.12)
    min_peak_dist = max(1, int(round(0.060 * fs)))  # 60 ms -> compatible with 4096 (85ms), 4800 (100ms), 6144 (128ms)
    peak_indices, _ = signal.find_peaks(
        corr_env,
        distance=min_peak_dist,
        height=peak_height,
        prominence=peak_height * 0.5,
    )
    peak_indices = np.asarray(peak_indices, dtype=np.int64)

    frame_times_s = peak_indices.astype(np.float64) / float(fs)
    intervals_ms = (
        np.diff(peak_indices).astype(np.float64) * (1000.0 / float(fs))
        if peak_indices.size >= 2
        else np.zeros(0, dtype=np.float64)
    )
    snr_db = (
        float(20.0 * math.log10(float(np.median(corr_env[peak_indices])) / noise_floor))
        if peak_indices.size > 0
        else 0.0
    )

    # B3: Full STFT in [stft_fmin, stft_fmax]
    nperseg = min(cfg.stft_nperseg, bandpass.size)
    noverlap = min(cfg.stft_noverlap, max(0, nperseg - 1))
    f_all, t_all, z_all = signal.stft(
        bandpass,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
    )
    f_mask = (f_all >= cfg.stft_fmin) & (f_all <= cfg.stft_fmax)
    if not np.any(f_mask):
        f_mask = np.ones_like(f_all, dtype=bool)
    stft_freqs = f_all[f_mask].astype(np.float64)
    stft_times = t_all.astype(np.float64)
    stft_mag_db = (20.0 * np.log10(np.abs(z_all[f_mask, :]) + 1e-9)).astype(np.float64)

    # Per-frame STFT slices and echo range-time map around detected peaks
    lag_pre = max(1, int(round(cfg.lag_pre_s * fs)))
    lag_post = max(1, int(round(cfg.lag_post_s * fs)))
    lags_samples = np.arange(-lag_pre, lag_post, dtype=np.int64)
    dists_m = lags_samples.astype(np.float64) * (SPEED_OF_SOUND_MPS / (2.0 * float(fs)))
    mask_roi = (dists_m >= 0.03) & (dists_m <= 1.00)
    if not np.any(mask_roi):
        mask_roi = dists_m >= 0.0
    echo_dists_m = dists_m[mask_roi].astype(np.float64)

    n_chirp = len(chirp_wave)
    if peak_indices.size > 0:
        frame_stft_list: list[np.ndarray] = []
        frame_env_list: list[np.ndarray] = []

        for p in peak_indices:
            p_int = int(p)
            bp_slice = _extract_padded_slice(bandpass, p_int - lag_pre, p_int + n_chirp + lag_post)
            seg_len = min(nperseg, bp_slice.size)
            seg_ov = min(noverlap, max(0, seg_len - 1))
            _, _, z_frame = signal.stft(
                bp_slice,
                fs=fs,
                window="hann",
                nperseg=seg_len,
                noverlap=seg_ov,
            )
            frame_mag_db = 20.0 * np.log10(np.abs(z_frame[f_mask, :]) + 1e-9)
            frame_stft_list.append(frame_mag_db)

            corr_slice = _extract_padded_slice(analytic_corr, p_int - lag_pre, p_int + lag_post)
            frame_env_list.append(np.abs(corr_slice)[mask_roi])

        frame_stft_cube = np.stack(frame_stft_list, axis=0).astype(np.float64)
        echo_env_frames = np.stack(frame_env_list, axis=0).astype(np.float64)

        # B4: Static background subtraction across frames (median frame baseline)
        if cfg.use_bg_sub:
            bg_stft = np.median(frame_stft_cube, axis=0, keepdims=True)
            frame_stft_diff = (frame_stft_cube - bg_stft).astype(np.float64)

            bg_echo = np.median(echo_env_frames, axis=0, keepdims=True)
            echo_diff_map = np.abs(echo_env_frames - bg_echo).astype(np.float64)
        else:
            frame_stft_diff = frame_stft_cube.copy()
            echo_diff_map = echo_env_frames.copy()

        # B5: Fixed (32, 32) float32 resized_stft via scipy.ndimage.zoom
        if cfg.use_bg_sub:
            tf_map = np.mean(frame_stft_diff, axis=2).T  # (n_freqs, n_frames)
        else:
            tf_map = np.mean(frame_stft_cube, axis=2).T  # (n_freqs, n_frames)

        if tf_map.shape[1] == 1:
            tf_map = np.repeat(tf_map, 2, axis=1)
        if tf_map.shape[0] == 1:
            tf_map = np.repeat(tf_map, 2, axis=0)

        zoom_factors = (
            float(cfg.resized_shape[0]) / float(tf_map.shape[0]),
            float(cfg.resized_shape[1]) / float(tf_map.shape[1]),
        )
        resized = ndimage.zoom(tf_map, zoom_factors, order=1)
        resized_stft = np.nan_to_num(resized, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    else:
        frame_stft_cube = np.zeros((0, stft_freqs.size, 0), dtype=np.float64)
        frame_stft_diff = np.zeros_like(frame_stft_cube)
        echo_diff_map = np.zeros((0, echo_dists_m.size), dtype=np.float64)
        resized_stft = np.zeros(cfg.resized_shape, dtype=np.float32)

    # A5 Quality Control checks
    if peak_indices.size < cfg.min_chirp_peaks:
        issues.append(f"too_few_chirps ({peak_indices.size} < {cfg.min_chirp_peaks})")
    if max_ncc < cfg.min_ncc:
        issues.append(f"low_ncc ({max_ncc:.3f} < {cfg.min_ncc:.2f})")

    quality_ok = len(issues) == 0

    return PreprocessResult(
        fs=fs,
        dc_removed=dc_removed,
        bandpass=bandpass,
        corr_env=corr_env,
        peak_indices=peak_indices,
        frame_times_s=frame_times_s,
        intervals_ms=intervals_ms,
        snr_db=snr_db,
        max_ncc=max_ncc,
        stft_freqs=stft_freqs,
        stft_times=stft_times,
        stft_mag_db=stft_mag_db,
        frame_stft_cube=frame_stft_cube,
        frame_stft_diff=frame_stft_diff,
        echo_dists_m=echo_dists_m,
        echo_diff_map=echo_diff_map,
        resized_stft=resized_stft,
        quality_ok=quality_ok,
        quality_issues=issues,
    )
