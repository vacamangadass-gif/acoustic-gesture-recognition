"""Feature extraction from preprocessed acoustic frames (handcrafted + flattened STFT)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .preprocess import PreprocessConfig, PreprocessResult


PER_FRAME_KEYS: tuple[str, ...] = (
    "frame_energy",
    "spectral_centroid_hz",
    "peak_freq_shift_hz",
    "band_delta_energy",
    "pos_neg_shift_ratio",
    "hand_echo_rms",
    "hand_echo_range_m",
)

STAT_SUFFIXES: tuple[str, ...] = (
    "mean",
    "std",
    "max",
    "min",
    "slope",
    "early_mean",
    "mid_mean",
    "late_mean",
    "early_minus_late",
)

SUBBAND_DEFS: tuple[tuple[str, float, float], ...] = (
    ("subband_45_65", 4500.0, 6500.0),
    ("subband_65_85", 6500.0, 8500.0),
    ("subband_85_105", 8500.0, 10500.0),
)

EXTRA_FEATURE_NAMES: tuple[str, ...] = (
    "echo_energy_median",
    "echo_energy_p90",
    "com_range_mean_m",
    "com_range_excursion_m",
    "far_near_echo_ratio",
    "active_motion_fraction",
    "early_late_echo_log_ratio",
    "motion_com_time_norm",
    "subband_45_65_energy",
    "subband_45_65_early_minus_late",
    "subband_65_85_energy",
    "subband_65_85_early_minus_late",
    "subband_85_105_energy",
    "subband_85_105_early_minus_late",
)


@dataclass
class FeatureResult:
    """Extracted handcrafted feature vector, flattened STFT vector, and per-frame curves."""

    handcrafted_vector: np.ndarray
    feature_names: list[str]
    stft_flat_vector: np.ndarray
    per_frame_summary: dict[str, np.ndarray]


def _build_feature_names() -> list[str]:
    names = [f"{key}_{suffix}" for key in PER_FRAME_KEYS for suffix in STAT_SUFFIXES]
    names.extend(["global_max_ncc", "global_snr_db", "global_echo_contrast"])
    names.extend(EXTRA_FEATURE_NAMES)
    return names


def _linear_slope(values: np.ndarray) -> float:
    n = values.size
    if n < 2:
        return 0.0
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    t_centered = t - np.mean(t)
    denom = float(np.sum(t_centered ** 2))
    if denom <= 1e-12:
        return 0.0
    v_centered = values - np.mean(values)
    return float(np.sum(t_centered * v_centered) / denom)


def _segment_means(values: np.ndarray) -> tuple[float, float, float]:
    n = values.size
    if n == 0:
        return 0.0, 0.0, 0.0
    if n == 1:
        val = float(values[0])
        return val, val, val
    if n == 2:
        v0, v1 = float(values[0]), float(values[1])
        return v0, 0.5 * (v0 + v1), v1
    i1 = n // 3
    i2 = (2 * n) // 3
    early = float(np.mean(values[:i1]))
    mid = float(np.mean(values[i1:i2]))
    late = float(np.mean(values[i2:]))
    return early, mid, late


def _summarize_series(values: np.ndarray) -> list[float]:
    if values.size == 0:
        return [0.0] * len(STAT_SUFFIXES)
    mean_v = float(np.mean(values))
    std_v = float(np.std(values))
    max_v = float(np.max(values))
    min_v = float(np.min(values))
    slope_v = _linear_slope(values)
    early_v, mid_v, late_v = _segment_means(values)
    asym_v = early_v - late_v
    return [mean_v, std_v, max_v, min_v, slope_v, early_v, mid_v, late_v, asym_v]


def _compute_echo_distribution_features(
    echo_map: np.ndarray,
    echo_dists: np.ndarray,
    n_frames: int,
) -> list[float]:
    """Compute radial echo distribution and temporal asymmetry features (0.06-0.70 m trimmed mid frames)."""
    if echo_map.ndim != 2 or echo_map.shape[0] != n_frames or echo_dists.size == 0 or n_frames == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]

    mid_slice = slice(2, n_frames - 2) if n_frames > 6 else slice(0, n_frames)
    echo_mid = echo_map[mid_slice]
    n_trim = echo_mid.shape[0]
    if n_trim == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]

    m_zone = (echo_dists >= 0.06) & (echo_dists <= 0.70)
    if not np.any(m_zone):
        m_zone = np.ones_like(echo_dists, dtype=bool)
    emap_zone = echo_mid[:, m_zone]
    d_zone = echo_dists[m_zone]

    e_trim = np.sqrt(np.mean(emap_zone ** 2, axis=1))
    echo_energy_median = float(np.median(e_trim))
    echo_energy_p90 = float(np.percentile(e_trim, 90))

    pow_zone = emap_zone ** 2
    pow_sum = np.sum(pow_zone, axis=1)
    default_r = float(np.mean(d_zone))
    com_r = np.where(
        pow_sum > 1e-12,
        np.sum(pow_zone * d_zone[None, :], axis=1) / np.maximum(pow_sum, 1e-12),
        default_r,
    )
    com_range_mean_m = float(np.mean(com_r))
    com_range_excursion_m = float(np.percentile(com_r, 90) - np.percentile(com_r, 10))

    m_near = (echo_dists >= 0.06) & (echo_dists < 0.18)
    m_far = (echo_dists >= 0.18) & (echo_dists <= 0.55)
    e_near = float(np.mean(echo_mid[:, m_near] ** 2)) if np.any(m_near) else 0.0
    e_far = float(np.mean(echo_mid[:, m_far] ** 2)) if np.any(m_far) else 0.0
    far_near_echo_ratio = e_far / (e_near + 1e-9)

    active_thresh = max(float(np.percentile(e_trim, 20)) * 1.5, 0.15)
    active_motion_fraction = float(np.mean(e_trim > active_thresh))

    early_e, _, late_e = _segment_means(e_trim)
    early_late_echo_log_ratio = float(np.log((early_e + 1e-6) / (late_e + 1e-6)))

    w_t = e_trim ** 2
    w_t_sum = float(np.sum(w_t))
    if w_t_sum > 1e-12:
        t_norm = np.linspace(0.0, 1.0, n_trim, dtype=np.float64)
        motion_com_time_norm = float(np.sum(t_norm * w_t) / w_t_sum)
    else:
        motion_com_time_norm = 0.5

    return [
        echo_energy_median,
        echo_energy_p90,
        com_range_mean_m,
        com_range_excursion_m,
        far_near_echo_ratio,
        active_motion_fraction,
        early_late_echo_log_ratio,
        motion_com_time_norm,
    ]


def _compute_subband_features(diff_db: np.ndarray, freqs: np.ndarray, n_frames: int) -> list[float]:
    """Compute 3-subband delta-STFT energy and early-minus-late asymmetry."""
    if n_frames == 0 or freqs.size == 0 or diff_db.ndim != 3:
        return [0.0] * (len(SUBBAND_DEFS) * 2)

    mid_slice = slice(2, n_frames - 2) if n_frames > 6 else slice(0, n_frames)
    diff_trim = diff_db[mid_slice]
    out: list[float] = []
    for idx, (_, f_lo, f_hi) in enumerate(SUBBAND_DEFS):
        if idx < len(SUBBAND_DEFS) - 1:
            sb_mask = (freqs >= f_lo) & (freqs < f_hi)
        else:
            sb_mask = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(sb_mask):
            out.extend([0.0, 0.0])
            continue
        sb_series = np.sqrt(np.mean(diff_trim[:, sb_mask, :] ** 2, axis=(1, 2)))
        sb_energy = float(np.mean(sb_series))
        early_v, _, late_v = _segment_means(sb_series)
        out.extend([sb_energy, early_v - late_v])
    return out


def extract_features(
    prep: PreprocessResult, cfg: PreprocessConfig | None = None
) -> FeatureResult:
    """Compute per-frame acoustic/echo features and aggregate into fixed-length vectors."""
    if cfg is None:
        cfg = PreprocessConfig()

    feature_names = _build_feature_names()
    stft_flat = np.nan_to_num(
        np.asarray(prep.resized_stft, dtype=np.float32).ravel(),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    cube_db = np.asarray(prep.frame_stft_cube, dtype=np.float64)
    diff_db = np.asarray(prep.frame_stft_diff, dtype=np.float64)
    freqs = np.asarray(prep.stft_freqs, dtype=np.float64)
    echo_map = np.asarray(prep.echo_diff_map, dtype=np.float64)
    echo_dists = np.asarray(prep.echo_dists_m, dtype=np.float64)

    n_frames = cube_db.shape[0] if cube_db.ndim == 3 else 0
    if n_frames == 0 or freqs.size == 0:
        empty_summary = {key: np.zeros(0, dtype=np.float64) for key in PER_FRAME_KEYS}
        return FeatureResult(
            handcrafted_vector=np.zeros(len(feature_names), dtype=np.float64),
            feature_names=feature_names,
            stft_flat_vector=stft_flat,
            per_frame_summary=empty_summary,
        )

    lin_power_ft = np.power(10.0, np.clip(cube_db, -120.0, 60.0) / 10.0)
    power_f = np.mean(lin_power_ft, axis=2)  # (n_frames, n_freqs)
    frame_energy = 10.0 * np.log10(np.sum(power_f, axis=1) + 1e-12)
    band_delta_energy = np.sqrt(np.mean(diff_db ** 2, axis=(1, 2)))

    # Instantaneous chirp frequency trajectory estimated from median frame STFT
    bg_stft = np.median(cube_db, axis=0)  # (n_freqs, n_t)
    f_inst = freqs[np.argmax(bg_stft, axis=0)]  # (n_t,)
    df_mat = freqs[:, None] - f_inst[None, :]  # (n_freqs, n_t)
    doppler_mask = np.abs(df_mat) <= 1200.0
    pos_mask = (df_mat > 0.0) & (df_mat <= 1200.0)
    neg_mask = (df_mat < 0.0) & (df_mat >= -1200.0)

    spectral_centroid_hz = np.zeros(n_frames, dtype=np.float64)
    peak_freq_shift_hz = np.zeros(n_frames, dtype=np.float64)
    pos_neg_shift_ratio = np.zeros(n_frames, dtype=np.float64)

    for i in range(n_frames):
        if cfg.use_bg_sub:
            w_freq = np.mean(np.abs(diff_db[i]), axis=1)
            w_doppler = np.maximum(diff_db[i], 0.0)
        else:
            w_freq = power_f[i]
            w_doppler = lin_power_ft[i]

        w_freq_sum = float(np.sum(w_freq))
        if w_freq_sum > 1e-12:
            spectral_centroid_hz[i] = float(np.sum(freqs * w_freq) / w_freq_sum)
        else:
            p_sum = float(np.sum(power_f[i]))
            spectral_centroid_hz[i] = (
                float(np.sum(freqs * power_f[i]) / p_sum) if p_sum > 1e-12 else float(np.mean(freqs))
            )

        w_d = w_doppler * doppler_mask
        w_d_sum = float(np.sum(w_d))
        if w_d_sum > 1e-12:
            peak_freq_shift_hz[i] = float(np.sum(df_mat * w_d) / w_d_sum)

        pos_e = float(np.sum(w_doppler * pos_mask))
        neg_e = float(np.sum(w_doppler * neg_mask))
        pos_neg_shift_ratio[i] = (pos_e - neg_e) / (pos_e + neg_e + 1e-9)

    # Hand echo features from echo_diff_map in 0.08-0.65 m zone
    if echo_map.ndim == 2 and echo_map.shape[0] == n_frames and echo_dists.size > 0:
        hand_mask = (echo_dists >= 0.08) & (echo_dists <= 0.65)
        if not np.any(hand_mask):
            hand_mask = np.ones_like(echo_dists, dtype=bool)
        echo_roi = echo_map[:, hand_mask]
        dists_roi = echo_dists[hand_mask]
        hand_echo_rms = np.sqrt(np.mean(echo_roi ** 2, axis=1))
        echo_pow = echo_roi ** 2
        pow_sum = np.sum(echo_pow, axis=1)
        default_range = float(np.mean(dists_roi))
        hand_echo_range_m = np.where(
            pow_sum > 1e-12,
            np.sum(echo_pow * dists_roi[None, :], axis=1) / np.maximum(pow_sum, 1e-12),
            default_range,
        )
    else:
        hand_echo_rms = np.zeros(n_frames, dtype=np.float64)
        hand_echo_range_m = np.zeros(n_frames, dtype=np.float64)

    per_frame_summary: dict[str, np.ndarray] = {
        "frame_energy": frame_energy,
        "spectral_centroid_hz": spectral_centroid_hz,
        "peak_freq_shift_hz": peak_freq_shift_hz,
        "band_delta_energy": band_delta_energy,
        "pos_neg_shift_ratio": pos_neg_shift_ratio,
        "hand_echo_rms": hand_echo_rms,
        "hand_echo_range_m": hand_echo_range_m,
    }

    aggregated: list[float] = []
    for key in PER_FRAME_KEYS:
        aggregated.extend(_summarize_series(per_frame_summary[key]))

    baseline_echo = float(np.percentile(hand_echo_rms, 20)) if hand_echo_rms.size > 0 else 0.0
    peak_echo = float(np.max(hand_echo_rms)) if hand_echo_rms.size > 0 else 0.0
    echo_contrast = peak_echo / max(baseline_echo, 1e-9)

    aggregated.extend([float(prep.max_ncc), float(prep.snr_db), float(echo_contrast)])
    aggregated.extend(_compute_echo_distribution_features(echo_map, echo_dists, n_frames))
    aggregated.extend(_compute_subband_features(diff_db, freqs, n_frames))

    handcrafted_vector = np.nan_to_num(
        np.asarray(aggregated, dtype=np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    return FeatureResult(
        handcrafted_vector=handcrafted_vector,
        feature_names=feature_names,
        stft_flat_vector=stft_flat,
        per_frame_summary=per_frame_summary,
    )
