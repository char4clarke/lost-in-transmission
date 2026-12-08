"""Simulate codec-aligned loss and record the exact intervals for repair."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from download_samples import CLEAN_DIR, covost_references

SAMPLE_RATE = 16000
HOP = 240
BASE_SEED = 20261122
DEFAULT_LOSS_RATES = [5, 10, 15, 20, 25]
DEFAULT_GAPS_MS = [30, 45, 60, 90, 120]


def choose_frame_losses(audio, n_frames, hop, target_frames, burst_frames, seed):
    """Pick lost frames, favoring louder parts of the recording.

    Use the requested burst size when it fits, with shorter losses as needed.
    """
    rng = np.random.default_rng(seed)
    lost = np.zeros(n_frames, dtype=bool)
    # Measure frame loudness to favor gaps that interrupt speech.
    energy = np.zeros(n_frames, dtype=np.float64)
    for i in range(n_frames):
        segment = audio[i * hop : min((i + 1) * hop, len(audio))]
        if len(segment):
            energy[i] = np.sqrt(np.mean(segment.astype(np.float64) ** 2))

    # Avoid start/end recording boundaries when possible.
    edge = min(round(0.20 * SAMPLE_RATE / hop), max(0, n_frames // 8))
    remaining = target_frames
    max_energy = max(float(energy.max()), 1e-10)

    while remaining > 0:
        size = min(burst_frames, remaining)
        chosen = None
        # Try with a small gap between losses, then relax for dense cases.
        for guard in (1, 0):
            starts = np.arange(edge, n_frames - edge - size + 1)
            if not len(starts):
                starts = np.arange(0, n_frames - size + 1)
            if not len(starts):
                break

            occupied = np.pad(lost, (guard, guard), constant_values=False)
            candidates = []
            strengths = []
            for start in starts:
                start = int(start)
                if occupied[start : start + size + 2 * guard].any():
                    continue
                candidates.append(start)
                strengths.append(float(np.mean(energy[start : start + size])))
            if not candidates:
                continue

            candidates = np.asarray(candidates)
            strengths = np.asarray(strengths)
            # Prefer active speech, but still diversify positions among it.
            active = strengths >= 0.12 * max_energy
            if active.any():
                candidates = candidates[active]
                strengths = strengths[active]
            weights = strengths + 0.01 * max_energy
            weights = weights / weights.sum()
            chosen = int(rng.choice(candidates, p=weights))
            break

        if chosen is None:
            # Use one free frame when no candidate of the requested size fits.
            available = np.where(~lost)[0]
            if not len(available):
                break
            chosen = int(rng.choice(available))
            size = 1

        lost[chosen : chosen + size] = True
        remaining -= size

    # Store contiguous losses as half-open intervals for Python slices.
    intervals = []
    i = 0
    while i < n_frames:
        if not lost[i]:
            i += 1
            continue
        j = i + 1
        while j < n_frames and lost[j]:
            j += 1
        intervals.append((i, j))
        i = j
    return intervals


def case_seed(base_seed, sample_id, loss_pct, gap_ms):
    """Give each source and setting a stable seed independent of loop order."""
    # Keep the original first-pattern seed for reproducibility.
    return int(np.random.SeedSequence(
        [base_seed, sample_id, loss_pct, gap_ms, 1]
    ).generate_state(1, dtype=np.uint64)[0])


def make_dropouts(run_dir, samples):
    """Write paired case metadata and the waveform-zeroed baseline."""
    if run_dir.exists():
        raise FileExistsError(f"Choose a fresh output directory: {run_dir}")

    refs = covost_references()
    run_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for sample in samples:
        sample_id = int(sample.removeprefix("covost_"))
        wav_path = CLEAN_DIR / f"{sample}.wav"
        clean, sample_rate = sf.read(wav_path, dtype="float32")
        if sample_rate != SAMPLE_RATE or clean.ndim != 1 or not len(clean):
            raise ValueError(f"Expected nonempty 16 kHz mono audio: {wav_path}")
        # The codec pads a partial final frame. Reconstruction checks this count.
        n_frames = (len(clean) + HOP - 1) // HOP
        folder = run_dir / "audio" / sample
        folder.mkdir(parents=True, exist_ok=True)

        for loss_pct in DEFAULT_LOSS_RATES:
            for gap_ms in DEFAULT_GAPS_MS:
                seed = case_seed(BASE_SEED, sample_id, loss_pct, gap_ms)
                target_frames = max(1, round(n_frames * loss_pct / 100))
                burst_frames = max(1, round(gap_ms * sample_rate / 1000 / HOP))
                frame_intervals = choose_frame_losses(
                    clean, n_frames, HOP, target_frames, burst_frames, seed
                )
                damaged = clean.copy()
                intervals = []
                missing_samples = 0
                # Convert the mask to sample ranges so both conditions lose the same speech.
                for first, last in frame_intervals:
                    start = first * HOP
                    end = min(len(clean), last * HOP)
                    damaged[start:end] = 0
                    intervals.append([start / sample_rate, end / sample_rate])
                    missing_samples += end - start

                tag = f"loss{loss_pct:02d}_gap{gap_ms:03d}_r1"
                damaged_path = folder / f"{tag}_damaged.wav"
                sf.write(damaged_path, damaged, sample_rate)
                rows.append({
                    "case_id": f"{sample}_{tag}",
                    "sample": sample,
                    "target_loss_pct": loss_pct,
                    "target_gap_ms": gap_ms,
                    "effective_gap_ms": 1000 * burst_frames * HOP / sample_rate,
                    "replicate": 1,
                    "seed": seed,
                    "actual_loss_pct": round(100 * missing_samples / len(clean), 3),
                    "missing_ms": round(1000 * missing_samples / sample_rate, 1),
                    "num_gap_bursts": len(intervals),
                    "gap_intervals_seconds": json.dumps(intervals),
                    "gap_durations_ms": json.dumps([
                        round(1000 * (end - start), 6) for start, end in intervals
                    ]),
                    "gap_intervals_frames": json.dumps(frame_intervals),
                    "frame_count": n_frames,
                    "clean_path": str(wav_path),
                    "reference": refs[sample]["transcript"],
                    "reference_german": refs[sample]["german_translation"],
                    "source_id": refs[sample]["source_id"],
                    "codec_clean_path": str(folder / "codec_clean.wav"),
                    "damaged_path": str(damaged_path),
                    "repaired_path": str(folder / f"{tag}_repaired.wav"),
                })
    with (run_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Generated {len(rows)} damaged WAVs and {run_dir / 'manifest.csv'}")


def resolve_audio_path(run_dir, row, field):
    """Resolve an audio path, including archived runs moved to another machine."""
    path = Path(row[field])
    if field == "clean_path" and not path.is_absolute():
        return Path(__file__).resolve().parent / path
    if field != "clean_path" and path.is_absolute() and path.parent.parent.name == "audio":
        # The saved absolute prefix can change, but the run's audio layout stays the same.
        return run_dir / "audio" / path.parent.name / path.name
    return path


def main():
    """Select recordings and settings for a fresh run."""
    parser = argparse.ArgumentParser(description="Generate codec-aligned waveform dropouts.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--samples", nargs="+", help="Sample names. Defaults to all downloaded CoVoST samples.")
    args = parser.parse_args()
    refs = covost_references()
    available = [sample for sample in refs if (CLEAN_DIR / f"{sample}.wav").is_file()]
    samples = args.samples or available
    if not samples or any(sample not in available for sample in samples):
        parser.error("Select downloaded CoVoST samples with valid references")
    if len(set(samples)) != len(samples):
        parser.error("Sample names must be unique")
    make_dropouts(args.run_dir, samples)


if __name__ == "__main__":
    main()
