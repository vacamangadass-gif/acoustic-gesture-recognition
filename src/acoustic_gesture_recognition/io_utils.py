"""I/O utilities for phyphox acoustic gesture ZIP exports, WAV files, and manifests."""

from __future__ import annotations

import csv
import io
import math
import re
import wave
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import wavfile


GESTURE_CLASSES: tuple[str, ...] = ("G0", "G1", "G2", "G3")

GESTURE_FOLDER_MAP: dict[str, str] = {
    "G0": "G0_static",
    "G1": "G1_left_to_right",
    "G2": "G2_right_to_left",
    "G3": "G3_approach_recede",
}

FOLDER_TO_GESTURE: dict[str, str] = {
    "g0_static": "G0",
    "g1_left_to_right": "G1",
    "g2_right_to_left": "G2",
    "g3_approach_recede": "G3",
    "g0": "G0",
    "g1": "G1",
    "g2": "G2",
    "g3": "G3",
}

GESTURE_DESC_MAP: dict[str, str] = {
    "G0": "static",
    "G1": "left_to_right",
    "G2": "right_to_left",
    "G3": "approach_recede",
}

_FILENAME_RE = re.compile(r"(G[0-3])_(P\d+)_(R\d+)", re.IGNORECASE)
_GESTURE_RE = re.compile(r"\b(G[0-3])(?:[_\-\s]|$)", re.IGNORECASE)
_PARTICIPANT_RE = re.compile(r"(?:^|[_\-\s])(P\d+)(?:[_\-\s]|$)", re.IGNORECASE)
_ROUND_RE = re.compile(r"(?:^|[_\-\s])(R\d+)(?:[_\-\s]|$)", re.IGNORECASE)


@dataclass
class SampleRecord:
    """Normalized representation of an acoustic gesture recording."""

    sample_id: str
    gesture: str
    participant: str
    round_id: str
    fs: int
    raw: np.ndarray
    probe_template: np.ndarray
    metadata: dict[str, float] = field(default_factory=dict)
    device_model: str = "unknown"
    phyphox_version: str = "unknown"
    skipped_invalid: int = 0
    clip_count: int = 0


def generate_default_probe_template(fs: int = 48000) -> np.ndarray:
    """Generate the default 100 ms probe frame (20 ms zeros + 30 ms Hann 5-10 kHz chirp + 50 ms zeros)."""
    if fs <= 0:
        raise ValueError(f"Sample rate must be positive, got {fs}")

    n_pre = int(round(0.02 * fs))
    n_chirp = int(round(0.03 * fs))
    n_post = int(round(0.05 * fs))

    n = np.arange(n_chirp, dtype=np.float64)
    t = n / float(fs)
    denom = max(n_chirp - 1, 1)
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / float(denom))

    f0 = 5000.0
    f1 = 10000.0
    chirp_dur = 0.03
    amp = 0.15
    phase = 2.0 * np.pi * (f0 * t + 0.5 * ((f1 - f0) / chirp_dur) * (t ** 2))
    chirp = amp * window * np.sin(phase)

    return np.concatenate(
        [
            np.zeros(n_pre, dtype=np.float64),
            chirp.astype(np.float64),
            np.zeros(n_post, dtype=np.float64),
        ]
    )


def parse_sample_filename(path: str | Path) -> dict[str, str]:
    """Parse sample_id, gesture, participant, and round_id from filename and parent folders."""
    p = Path(path)
    stem = p.stem
    sample_id = stem

    gesture = ""
    participant = ""
    round_id = ""

    match = _FILENAME_RE.search(stem)
    if match:
        gesture = match.group(1).upper()
        participant = match.group(2).upper()
        round_id = match.group(3).upper()
    else:
        g_match = _GESTURE_RE.search(stem)
        if g_match:
            gesture = g_match.group(1).upper()
        p_match = _PARTICIPANT_RE.search(stem)
        if p_match:
            participant = p_match.group(1).upper()
        r_match = _ROUND_RE.search(stem)
        if r_match:
            round_id = r_match.group(1).upper()

    # Folder fallback for gesture (and participant/round if present in parent path)
    if not gesture:
        for parent in p.parents:
            key = parent.name.strip().lower()
            if key in FOLDER_TO_GESTURE:
                gesture = FOLDER_TO_GESTURE[key]
                break
            prefix = key.split("_", 1)[0]
            if prefix in FOLDER_TO_GESTURE:
                gesture = FOLDER_TO_GESTURE[prefix]
                break

    if not participant:
        for parent in p.parents:
            pm = _PARTICIPANT_RE.search(parent.name)
            if pm:
                participant = pm.group(1).upper()
                break

    if not round_id:
        for parent in p.parents:
            rm = _ROUND_RE.search(parent.name)
            if rm:
                round_id = rm.group(1).upper()
                break

    return {
        "sample_id": sample_id,
        "gesture": gesture or "unknown",
        "participant": participant or "unknown",
        "round_id": round_id or "unknown",
    }


def _read_csv_from_zip(zf: zipfile.ZipFile, match_sub: str) -> list[list[str]]:
    target = next(
        (n for n in zf.namelist() if match_sub in n.lower() and n.lower().endswith(".csv")),
        None,
    )
    if target is None:
        raise FileNotFoundError(f"Could not find CSV matching '{match_sub}' in {zf.filename}")
    with zf.open(target) as fp:
        return list(csv.reader(io.TextIOWrapper(fp, encoding="utf-8-sig")))


def _parse_float_series(rows: list[list[str]], col_idx: int = 0) -> tuple[np.ndarray, int]:
    values: list[float] = []
    skipped_invalid = 0
    for row in rows[1:]:
        if len(row) <= col_idx:
            skipped_invalid += 1
            continue
        text = row[col_idx].strip()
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
        values.append(val)
    return np.asarray(values, dtype=np.float64), skipped_invalid


def load_phyphox_zip(
    zip_path: str | Path,
    sample_id: str = "",
    gesture: str = "",
    participant: str = "",
    round_id: str = "",
) -> SampleRecord:
    """Load a phyphox Acoustic Gesture Capture ZIP export into a SampleRecord."""
    zpath = Path(zip_path)
    parsed = parse_sample_filename(zpath)
    eff_sample_id = sample_id or parsed["sample_id"]
    eff_gesture = gesture or parsed["gesture"]
    eff_participant = participant or parsed["participant"]
    eff_round_id = round_id or parsed["round_id"]

    device_info: dict[str, str] = {}
    metadata: dict[str, float] = {}

    with zipfile.ZipFile(zpath, "r") as zf:
        raw_rows = _read_csv_from_zip(zf, "raw audio")

        try:
            probe_rows = _read_csv_from_zip(zf, "probe template")
        except FileNotFoundError:
            probe_rows = []

        try:
            meta_rows = _read_csv_from_zip(zf, "metadata")
            if len(meta_rows) >= 2:
                headers = [h.strip() for h in meta_rows[0]]
                for header, val_str in zip(headers, meta_rows[1]):
                    try:
                        val = float(val_str)
                        if math.isfinite(val):
                            metadata[header] = val
                    except ValueError:
                        continue
        except FileNotFoundError:
            pass

        try:
            dev_rows = _read_csv_from_zip(zf, "meta/device")
            for r in dev_rows[1:]:
                if len(r) >= 2:
                    device_info[r[0].strip()] = r[1].strip()
        except FileNotFoundError:
            pass

    raw, skipped_invalid = _parse_float_series(raw_rows, col_idx=0)

    fs_raw = metadata.get("mic_rate", metadata.get("fs_config", 48000.0))
    fs = int(round(fs_raw)) if math.isfinite(fs_raw) and fs_raw > 0 else 48000

    probe_vals: list[float] = []
    if probe_rows:
        for row in probe_rows[1:]:
            col = 1 if len(row) >= 2 else 0
            text = row[col].strip() if len(row) > col else ""
            if not text:
                continue
            try:
                val = float(text)
                if math.isfinite(val):
                    probe_vals.append(val)
            except ValueError:
                continue

    probe_template = (
        np.asarray(probe_vals, dtype=np.float64)
        if probe_vals
        else generate_default_probe_template(fs)
    )

    clip_count = int(np.sum(np.abs(raw) >= 0.999)) if raw.size > 0 else 0

    return SampleRecord(
        sample_id=eff_sample_id,
        gesture=eff_gesture,
        participant=eff_participant,
        round_id=eff_round_id,
        fs=fs,
        raw=raw,
        probe_template=probe_template,
        metadata=metadata,
        device_model=device_info.get("deviceModel", "unknown"),
        phyphox_version=device_info.get("version", "unknown"),
        skipped_invalid=skipped_invalid,
        clip_count=clip_count,
    )


def load_wav_with_template(
    wav_path: str | Path,
    probe_template: np.ndarray | None = None,
    sample_id: str = "",
    gesture: str = "",
    participant: str = "",
    round_id: str = "",
) -> SampleRecord:
    """Load a WAV file and attach a probe template into a SampleRecord."""
    wpath = Path(wav_path)
    parsed = parse_sample_filename(wpath)
    eff_sample_id = sample_id or parsed["sample_id"]
    eff_gesture = gesture or parsed["gesture"]
    eff_participant = participant or parsed["participant"]
    eff_round_id = round_id or parsed["round_id"]

    fs, data = wavfile.read(str(wpath))
    arr = np.asarray(data)
    if arr.ndim == 2:
        arr = arr.astype(np.float64).mean(axis=1)

    if np.issubdtype(arr.dtype, np.integer):
        if arr.dtype == np.int16:
            raw = arr.astype(np.float64) / 32768.0
        elif arr.dtype == np.int32:
            raw = arr.astype(np.float64) / 2147483648.0
        elif arr.dtype == np.uint8:
            raw = (arr.astype(np.float64) - 128.0) / 128.0
        else:
            info = np.iinfo(arr.dtype)
            scale = float(max(abs(info.min), info.max))
            raw = arr.astype(np.float64) / scale
    else:
        raw = arr.astype(np.float64)

    finite_mask = np.isfinite(raw)
    skipped_invalid = int(np.sum(~finite_mask))
    if skipped_invalid > 0:
        raw = raw[finite_mask]

    tpl = (
        np.asarray(probe_template, dtype=np.float64)
        if probe_template is not None
        else generate_default_probe_template(int(fs))
    )
    clip_count = int(np.sum(np.abs(raw) >= 0.999)) if raw.size > 0 else 0

    return SampleRecord(
        sample_id=eff_sample_id,
        gesture=eff_gesture,
        participant=eff_participant,
        round_id=eff_round_id,
        fs=int(fs),
        raw=raw,
        probe_template=tpl,
        metadata={"mic_rate": float(fs)},
        device_model="wav",
        phyphox_version="wav",
        skipped_invalid=skipped_invalid,
        clip_count=clip_count,
    )


def write_wav_pcm16(wav_path: str | Path, samples: np.ndarray, sample_rate: int) -> Path:
    """Write normalized float audio samples [-1, 1] as a mono 16-bit PCM WAV file."""
    out_path = Path(wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float64)
    clipped = np.clip(arr, -1.0, 1.0)
    pcm = np.rint(clipped * 32767.0).astype("<i2")
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return out_path


def load_dataset_manifest(dataset_dir: str | Path) -> list[dict[str, Any]]:
    """Scan a dataset directory for gesture ZIPs and merge metadata from manifest.csv if present."""
    root = Path(dataset_dir)
    manifest_csv = root / "manifest.csv"

    csv_by_id: dict[str, dict[str, Any]] = {}
    csv_rows: list[dict[str, Any]] = []
    if manifest_csv.exists():
        with manifest_csv.open("r", encoding="utf-8-sig", newline="") as fp:
            reader = csv.DictReader(fp)
            for row in reader:
                cleaned = {k: v for k, v in row.items() if k is not None}
                sid = (cleaned.get("sample_id") or "").strip()
                if sid:
                    csv_by_id[sid] = cleaned
                csv_rows.append(cleaned)

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    # Scan canonical gesture directories first, then any top-level/nested ZIPs
    for gesture, folder_name in GESTURE_FOLDER_MAP.items():
        folder = root / folder_name
        if not folder.is_dir():
            continue
        for zip_file in sorted(folder.glob("*.zip")):
            parsed = parse_sample_filename(zip_file)
            sid = parsed["sample_id"]
            eff_gesture = parsed["gesture"] if parsed["gesture"] != "unknown" else gesture
            entry: dict[str, Any] = dict(csv_by_id.get(sid, {}))
            entry.update(
                {
                    "sample_id": sid,
                    "gesture": eff_gesture,
                    "gesture_class": eff_gesture,
                    "gesture_desc": GESTURE_DESC_MAP.get(eff_gesture, "unknown"),
                    "participant": parsed["participant"],
                    "participant_id": parsed["participant"],
                    "round_id": parsed["round_id"],
                    "zip_path": str(zip_file),
                }
            )
            records.append(entry)
            seen_ids.add(sid)

    # Fallback if dataset_dir contains ZIPs directly or manifest.csv points to ZIPs elsewhere
    if not records and root.is_dir():
        for zip_file in sorted(root.rglob("*.zip")):
            parsed = parse_sample_filename(zip_file)
            sid = parsed["sample_id"]
            if sid in seen_ids:
                continue
            eff_gesture = parsed["gesture"]
            entry = dict(csv_by_id.get(sid, {}))
            entry.update(
                {
                    "sample_id": sid,
                    "gesture": eff_gesture,
                    "gesture_class": eff_gesture,
                    "gesture_desc": GESTURE_DESC_MAP.get(eff_gesture, "unknown"),
                    "participant": parsed["participant"],
                    "participant_id": parsed["participant"],
                    "round_id": parsed["round_id"],
                    "zip_path": str(zip_file),
                }
            )
            records.append(entry)
            seen_ids.add(sid)

    return records
