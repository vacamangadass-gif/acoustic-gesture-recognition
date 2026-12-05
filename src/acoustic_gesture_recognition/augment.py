"""Frame-preserving physical waveform augmentation for training samples."""

from __future__ import annotations

import numpy as np
from scipy import signal

from .io_utils import SampleRecord


def _apply_spectral_tilt(
    x: np.ndarray, fs: int, tilt_db: float, f_low: float = 4500.0, f_high: float = 10500.0
) -> np.ndarray:
    """Apply a zero-phase linear spectral tilt (in dB) across [f_low, f_high]."""
    if x.size < 8 or abs(tilt_db) < 1e-6:
        return x
    freqs = np.fft.rfftfreq(x.size, d=1.0 / float(fs))
    u = np.clip((freqs - f_low) / max(f_high - f_low, 1.0), 0.0, 1.0) - 0.5
    gain_db = tilt_db * 2.0 * u
    eq_curve = np.power(10.0, gain_db / 20.0)
    spec = np.fft.rfft(x) * eq_curve
    return np.fft.irfft(spec, n=x.size)


def augment_training_sample(
    rec: SampleRecord,
    rng: np.random.Generator,
    n_aug: int = 8,
) -> list[SampleRecord]:
    """Generate n_aug physically perturbed training copies without shifting chirp carrier frequency.

    Applies:
    - Temporal crop jitter (2%-6% total trim while preserving >= ~16 chirps)
    - Mild 5-10 kHz spectral tilt (+/-2.5 dB)
    - Mild bandpass residual amplitude jitter (+/-10%)
    - Random gain scaling (0.85x-1.15x)
    - Additive Gaussian room noise (26-42 dB SNR)
    """
    if n_aug <= 0:
        return []

    fs = int(rec.fs) if rec.fs > 0 else 48000
    raw = np.asarray(rec.raw, dtype=np.float64)
    if raw.size == 0:
        return []

    nyq = 0.5 * float(fs)
    low_norm = max(1e-4, min(4500.0 / nyq, 0.98))
    high_norm = max(low_norm + 1e-4, min(10500.0 / nyq, 0.99))
    sos = signal.butter(4, [low_norm, high_norm], btype="bandpass", output="sos")

    # Ensure crop jitter never drops recording below ~2.1s (preserving >= 16 chirps)
    min_keep_samples = min(raw.size, int(round(2.1 * fs)))

    augmented: list[SampleRecord] = []
    for k in range(n_aug):
        x = raw.copy()

        # 1. Small start/end temporal crop jitter (2%-6% total trim)
        max_trim = max(0, x.size - min_keep_samples)
        if max_trim > int(0.02 * x.size):
            total_frac = float(rng.uniform(0.02, 0.06))
            total_trim = min(max_trim, int(round(total_frac * x.size)))
            if total_trim > 1:
                split_ratio = float(rng.uniform(0.2, 0.8))
                trim_start = int(round(total_trim * split_ratio))
                trim_end = total_trim - trim_start
                end_idx = x.size - trim_end if trim_end > 0 else x.size
                if end_idx > trim_start:
                    x = x[trim_start:end_idx]

        # 2. Mild 5-10 kHz spectral tilt (+/-2.5 dB)
        tilt_db = float(rng.uniform(-2.5, 2.5))
        x = _apply_spectral_tilt(x, fs, tilt_db=tilt_db)

        # 3. Mild echo residual amplitude jitter (+/-10% on bandpass residual)
        if x.size > 32:
            bp = signal.sosfiltfilt(sos, x - float(np.mean(x)))
            residual_jitter = float(rng.uniform(-0.10, 0.10))
            x = x + residual_jitter * bp

        # 4. Random gain scaling (0.85x-1.15x)
        gain = float(rng.uniform(0.85, 1.15))
        x = x * gain

        # 5. Additive room noise (SNR 26-42 dB relative to signal RMS)
        sig_rms = float(np.sqrt(np.mean(x ** 2)))
        if sig_rms > 1e-12:
            snr_db = float(rng.uniform(26.0, 42.0))
            noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
            noise = rng.normal(0.0, noise_rms, size=x.size)
            x = x + noise

        x = np.clip(x, -0.98, 0.98).astype(np.float64)

        meta = dict(rec.metadata)
        meta["is_augmented"] = True

        augmented.append(
            SampleRecord(
                sample_id=f"{rec.sample_id}_aug{k:02d}",
                gesture=rec.gesture,
                participant=rec.participant,
                round_id=rec.round_id,
                fs=fs,
                raw=x,
                probe_template=rec.probe_template.copy(),
                metadata=meta,
                device_model=rec.device_model,
                phyphox_version=rec.phyphox_version,
                skipped_invalid=0,
                clip_count=int(np.sum(np.abs(x) >= 0.999)),
            )
        )

    return augmented
