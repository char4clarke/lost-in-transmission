"""Run the five experiment stages in separate Python processes."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from download_samples import CLEAN_DIR, covost_references, eligible_samples
from make_dropout import BASE_SEED, DEFAULT_GAPS_MS, DEFAULT_LOSS_RATES, resolve_audio_path

ROOT = Path(__file__).resolve().parent
MODELS = "Zero-Ping (Lucabr01/Zero-Ping), Whisper Base (CPU INT8), NLLB-200 distilled 600M"
STAGES = [
    ("Preparing CoVoST recordings", "download_samples.py"),
    ("Generating dropouts", "make_dropout.py"),
    ("Reconstructing with Zero-Ping", "reconstruct.py"),
    ("Transcribing with Whisper", "run_whisper.py"),
    ("Translating and scoring with NLLB", "evaluate_mt.py"),
]


def digest(path):
    """Hash a source WAV for resume checks."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_csv(path):
    """Read the rows of a stage's CSV output."""
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def run_stage(number, arguments, skip=False):
    """Run a stage with the current Python in a separate process."""
    label, script = STAGES[number - 1]
    print(f"\n[{number}/{len(STAGES)}] {label}", flush=True)
    if skip:
        print("Complete and verified. Skipping.", flush=True)
        return
    start = perf_counter()
    # Separate processes keep the codec and Whisper native runtimes apart.
    subprocess.run([sys.executable, script, *map(str, arguments)], check=True)
    print(f"Elapsed: {perf_counter() - start:.1f}s", flush=True)


def check_outputs(stage, paths):
    """Check that each required file exists and has data."""
    for path in sorted(paths):
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Stage {stage} has a missing or empty output: {path}")


def save_state(path, state):
    """Record a completed stage by atomically replacing its metadata."""
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(state, indent=2), encoding="utf-8")
    pending.replace(path)


def main():
    """Run the study or resume after checking saved inputs and outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--count", type=int, default=5)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")

    run_dir = args.run_dir.resolve()
    os.chdir(ROOT)
    metadata_path = run_dir / "experiment.json"
    settings = {
        "count": args.count, "loss_rates": DEFAULT_LOSS_RATES, "gaps": DEFAULT_GAPS_MS,
        "seed": BASE_SEED,
    }
    total = args.count * len(DEFAULT_LOSS_RATES) * len(DEFAULT_GAPS_MS)
    print(f"Experiment: {run_dir}\nRecordings: {args.count} | Cases: {total} | Seed: {BASE_SEED}"
          f"\nLoss rates (%): {DEFAULT_LOSS_RATES} | Burst durations (ms): {DEFAULT_GAPS_MS}\nModels: {MODELS}",
          flush=True)
    started = perf_counter()

    resuming = run_dir.exists()
    if resuming:
        if not metadata_path.is_file():
            raise ValueError("Existing directory has no runner metadata. Choose a new experiment directory.")
        state = json.loads(metadata_path.read_text())
        if any(state["settings"].get(key) != value for key, value in settings.items()):
            raise ValueError("Experiment settings differ. Choose a new experiment directory.")
        selected = list(state["samples"])
        if len(selected) != args.count or state["completed"] not in (2, 3, 4, 5):
            raise ValueError("Experiment metadata has an invalid sample count or stage")
    else:
        print("Cached CoVoST recordings may be reused in this run.", flush=True)
        run_stage(1, ["--count", args.count])
        selected = eligible_samples()[:args.count]
        if len(selected) != args.count:
            raise ValueError("Could not select the requested number of distinct recordings")

    references = covost_references()
    # Check the recordings and references before reusing a previous run.
    samples = {name: {**references[name], "wav_sha256": digest(CLEAN_DIR / f"{name}.wav")}
               for name in selected}
    if resuming:
        if samples != state["samples"]:
            raise ValueError("Source WAVs or references changed. Choose a new experiment directory.")
    else:
        run_stage(2, [run_dir, "--samples", *selected])
        state = {
            "settings": settings, "samples": samples, "completed": 2,
            "python": sys.version.split()[0], "models": MODELS,
        }

    cases = read_csv(run_dir / "manifest.csv")
    case_ids = {row["case_id"] for row in cases}
    if len(cases) != total or len(case_ids) != total or any(not case_id for case_id in case_ids):
        raise ValueError(f"Manifest must contain {total} unique case IDs")
    check_outputs(2, {resolve_audio_path(run_dir, row, "damaged_path") for row in cases})
    if resuming:
        run_stage(1, [], skip=True)
        run_stage(2, [], skip=True)
    else:
        save_state(metadata_path, state)

    outputs = {
        3: {resolve_audio_path(run_dir, row, field) for row in cases
            for field in ("codec_clean_path", "repaired_path")},
        4: {run_dir / name for name in ("case_results.csv", "summary.csv")},
        5: {run_dir / name for name in ("mt_results.csv", "mt_summary.csv", "mt_by_setting.csv")},
    }
    # Check for leftovers from any unfinished stage before starting work.
    for stage, paths in outputs.items():
        if stage > state["completed"] and any(path.exists() or path.is_symlink() for path in paths):
            raise ValueError(f"Stage {stage} has unconfirmed outputs. Preserve the directory and see README.md.")

    for stage, paths in outputs.items():
        complete = stage <= state["completed"]
        if not complete:
            run_stage(stage, [run_dir])

        check_outputs(stage, paths)
        if stage in (4, 5):
            name = "case_results.csv" if stage == 4 else "mt_results.csv"
            rows = read_csv(run_dir / name)
            if len(rows) != total or {row["case_id"] for row in rows} != case_ids:
                raise ValueError(f"{name} must cover each manifest case once")

        if complete:
            run_stage(stage, [], skip=True)
        else:
            state["completed"] = stage
            save_state(metadata_path, state)

    print(f"\nFinished in {perf_counter() - started:.1f}s. Results in {run_dir}")
    print("ASR: summary.csv, case_results.csv")
    print("MT: mt_summary.csv, mt_by_setting.csv, mt_results.csv")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Pipeline stopped: {exc}")
