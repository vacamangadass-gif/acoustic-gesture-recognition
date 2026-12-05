"""Dataset ingestion CLI: scan phyphox ZIPs, run A5 QC, export PCM16 WAVs, update manifest.csv."""

from __future__ import annotations

import argparse
import csv
import io
import zipfile
from pathlib import Path
from typing import Any

from acoustic_gesture_recognition.io_utils import (
    GESTURE_DESC_MAP,
    GESTURE_FOLDER_MAP,
    load_dataset_manifest,
    load_phyphox_zip,
    write_wav_pcm16,
)
from acoustic_gesture_recognition.preprocess import PreprocessConfig, preprocess_sample

MANIFEST_COLUMNS: list[str] = [
    "sample_id",
    "gesture_class",
    "gesture_desc",
    "participant_id",
    "round_id",
    "device_model",
    "phyphox_version",
    "actual_sample_rate_hz",
    "sample_count",
    "duration_s",
    "capture_time",
    "source_file",
    "zip_path",
    "wav_path",
    "quality_ok",
    "chirp_count",
    "max_ncc",
    "snr_db",
    "clip_count",
    "skipped_invalid",
    "quality_issues",
    "notes",
]


def _format_rel_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _extract_start_time_from_zip(zip_path: Path) -> str:
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            target = next(
                (n for n in zf.namelist() if "meta/time" in n.lower() and n.lower().endswith(".csv")),
                None,
            )
            if target is None:
                return ""
            with zf.open(target) as fp:
                rows = list(csv.reader(io.TextIOWrapper(fp, encoding="utf-8-sig")))
                for row in rows[1:]:
                    if len(row) >= 4 and row[0].strip().upper() == "START":
                        return row[3].strip()
    except Exception:
        return ""
    return ""


def ingest_dataset(
    dataset_dir: Path = Path("dataset"),
    wav_dir: Path = Path("dataset_wav"),
    cfg: PreprocessConfig | None = None,
) -> list[dict[str, Any]]:
    """Scan gesture ZIPs in dataset_dir, export WAVs to wav_dir, and update manifest.csv."""
    if cfg is None:
        cfg = PreprocessConfig()

    entries = load_dataset_manifest(dataset_dir)
    rows_out: list[dict[str, Any]] = []

    for entry in entries:
        zpath = Path(entry["zip_path"])
        rec = load_phyphox_zip(
            zpath,
            sample_id=entry.get("sample_id", ""),
            gesture=entry.get("gesture", ""),
            participant=entry.get("participant", ""),
            round_id=entry.get("round_id", ""),
        )
        prep = preprocess_sample(rec, cfg=cfg)

        folder_name = GESTURE_FOLDER_MAP.get(rec.gesture, rec.gesture)
        wav_out = wav_dir / folder_name / f"{rec.sample_id}.wav"
        write_wav_pcm16(wav_out, rec.raw, rec.fs)

        duration_s = float(rec.raw.size) / float(rec.fs) if rec.fs > 0 else 0.0
        issues_str = "; ".join(prep.quality_issues) if prep.quality_issues else ""

        row: dict[str, Any] = {
            "sample_id": rec.sample_id,
            "gesture_class": rec.gesture,
            "gesture_desc": GESTURE_DESC_MAP.get(rec.gesture, entry.get("gesture_desc", "unknown")),
            "participant_id": rec.participant,
            "round_id": rec.round_id,
            "device_model": rec.device_model,
            "phyphox_version": rec.phyphox_version,
            "actual_sample_rate_hz": rec.fs,
            "sample_count": int(rec.raw.size),
            "duration_s": f"{duration_s:.3f}",
            "capture_time": entry.get("capture_time", "") or _extract_start_time_from_zip(zpath),
            "source_file": entry.get("source_file", "") or zpath.name,
            "zip_path": _format_rel_path(zpath),
            "wav_path": _format_rel_path(wav_out),
            "quality_ok": str(bool(prep.quality_ok)),
            "chirp_count": int(prep.peak_indices.size),
            "max_ncc": f"{prep.max_ncc:.4f}",
            "snr_db": f"{prep.snr_db:.2f}",
            "clip_count": int(rec.clip_count),
            "skipped_invalid": int(rec.skipped_invalid),
            "quality_issues": issues_str,
            "notes": entry.get("notes", ""),
        }
        rows_out.append(row)

    manifest_path = dataset_dir / "manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows_out)

    return rows_out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest phyphox gesture ZIPs, run A5 QC, export WAVs, and update manifest.csv."
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"), help="Root dataset directory")
    parser.add_argument("--wav-dir", type=Path, default=Path("dataset_wav"), help="Output directory for PCM16 WAVs")
    args = parser.parse_args()

    rows = ingest_dataset(dataset_dir=args.dataset_dir, wav_dir=args.wav_dir)
    n_ok = sum(1 for r in rows if r["quality_ok"] == "True")
    print(f"Ingested {len(rows)} sample(s) from {args.dataset_dir}; quality_ok={n_ok}/{len(rows)}")
    for r in rows:
        print(
            f"  {r['sample_id']} [{r['gesture_class']}] "
            f"fs={r['actual_sample_rate_hz']}Hz chirps={r['chirp_count']} "
            f"max_ncc={r['max_ncc']} snr={r['snr_db']}dB "
            f"quality_ok={r['quality_ok']} issues='{r['quality_issues']}'"
        )


if __name__ == "__main__":
    main()
