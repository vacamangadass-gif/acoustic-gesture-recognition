"""One-command pipeline orchestrator: ingest_dataset -> generate_figures -> train_eval."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _run_step(name: str, cmd: list[str]) -> int:
    print(f"\n[run_pipeline] === Step: {name} ===")
    print(f"[run_pipeline] CMD: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    if proc.returncode != 0:
        print(f"[run_pipeline] Step '{name}' failed with exit code {proc.returncode}.")
    return proc.returncode


def _find_default_figure_zip(dataset_dir: Path) -> Path | None:
    preferred = dataset_dir / "G2_right_to_left" / "G2_P01_R02.zip"
    if preferred.exists():
        return preferred
    zips = sorted(p for p in dataset_dir.rglob("*.zip") if p.is_file())
    return zips[0] if zips else None


def _resolve_auto_split_mode(dataset_dir: Path) -> str:
    """Pick 'participant' when >=2 quality_ok participants exist, otherwise 'loor'."""
    from acoustic_gesture_recognition.io_utils import load_phyphox_zip
    from acoustic_gesture_recognition.preprocess import PreprocessConfig, preprocess_sample

    cfg = PreprocessConfig(use_bg_sub=True)
    participants: set[str] = set()
    for zp in sorted(p for p in dataset_dir.rglob("*.zip") if p.is_file()):
        rec = load_phyphox_zip(zp)
        if preprocess_sample(rec, cfg).quality_ok:
            participants.add(rec.participant)
    resolved = "participant" if len(participants) >= 2 else "loor"
    print(
        f"[run_pipeline] Auto split-mode: found {len(participants)} quality_ok participant(s) "
        f"{sorted(participants)} -> '{resolved}'."
    )
    return resolved


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run full acoustic gesture pipeline: ingest -> explainability figures -> train & eval."
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--wav-dir", type=Path, default=Path("dataset_wav"))
    parser.add_argument("--figures-dir", type=Path, default=Path("outputs/report_figures"))
    parser.add_argument("--eval-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--model-out", type=Path, default=Path("models/gesture_model.joblib"))
    parser.add_argument(
        "--split-mode",
        choices=["auto", "participant", "round", "both", "loor"],
        default="auto",
    )
    parser.add_argument("--n-aug", type=int, default=8)
    parser.add_argument("--zip", type=Path, default=None, help="Optional ZIP path for generate_figures.py.")
    args = parser.parse_args()

    py = sys.executable

    rc = _run_step(
        "ingest_dataset",
        [
            py,
            str(REPO_ROOT / "scripts" / "ingest_dataset.py"),
            "--dataset-dir",
            str(args.dataset_dir),
            "--wav-dir",
            str(args.wav_dir),
        ],
    )
    if rc != 0:
        return rc

    fig_script = REPO_ROOT / "scripts" / "generate_figures.py"
    fig_zip = args.zip if args.zip is not None else _find_default_figure_zip(args.dataset_dir)
    if fig_script.exists() and fig_zip is not None and fig_zip.exists():
        rc = _run_step(
            "generate_figures",
            [
                py,
                str(fig_script),
                "--zip",
                str(fig_zip),
                "--out-dir",
                str(args.figures_dir),
            ],
        )
        if rc != 0:
            return rc
    else:
        print(
            "[run_pipeline] Skipping generate_figures "
            f"(script_exists={fig_script.exists()}, fig_zip={fig_zip})."
        )

    effective_split_mode = (
        _resolve_auto_split_mode(args.dataset_dir)
        if args.split_mode == "auto"
        else args.split_mode
    )

    rc = _run_step(
        "train_eval",
        [
            py,
            str(REPO_ROOT / "scripts" / "train_eval.py"),
            "--dataset-dir",
            str(args.dataset_dir),
            "--out-dir",
            str(args.eval_dir),
            "--model-out",
            str(args.model_out),
            "--split-mode",
            effective_split_mode,
            "--n-aug",
            str(args.n_aug),
        ],
    )
    if rc != 0:
        return rc

    print("\n[run_pipeline] Pipeline completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
