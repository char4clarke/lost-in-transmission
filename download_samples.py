"""Download CoVoST 2 English-to-German test recordings."""

import argparse
import csv
import io
from pathlib import Path
from contextlib import closing

import numpy as np
import soundfile as sf

MIN_SECONDS = 5
MAX_SECONDS = 20
CLEAN_DIR = Path("data/clean")
REFERENCES = CLEAN_DIR / "references.csv"
FIELDS = ["sample", "transcript", "german_translation", "dataset", "source_id"]


def read_references():
    """Index saved references by local sample name."""
    if not REFERENCES.exists():
        return {}
    with REFERENCES.open(newline="", encoding="utf-8") as file:
        return {row["sample"]: row for row in csv.DictReader(file)}


def covost_references():
    """Select CoVoST entries with both references and a source ID."""
    return {
        name: row for name, row in read_references().items()
        if name.startswith("covost_") and name.removeprefix("covost_").isdecimal()
        and row.get("dataset") == "covost"
        and all((row.get(field) or "").strip()
                for field in ("transcript", "german_translation", "source_id"))
    }


def save_references(records):
    """Replace the reference CSV after the new copy is complete."""
    pending = REFERENCES.with_suffix(".csv.tmp")
    with pending.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records.values())
    pending.replace(REFERENCES)


def to_wav(data, output):
    """Decode a source recording and save a mono 16 kHz WAV."""
    try:
        audio, rate = sf.read(io.BytesIO(data), dtype="float32")
    except RuntimeError as exc:
        raise RuntimeError(
            "Cannot decode this audio format with soundfile. "
            "Check that SoundFile and its libsndfile build support the source format."
        ) from exc
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    # Resample before checking the duration of the WAV we will save.
    if rate != 16000:
        from scipy.signal import resample_poly
        from math import gcd
        divisor = gcd(rate, 16000)
        audio = resample_poly(audio, 16000 // divisor, rate // divisor)
    if not MIN_SECONDS <= len(audio) / 16000 <= MAX_SECONDS:
        return False
    sf.write(output, np.asarray(audio, dtype=np.float32), 16000, subtype="PCM_16")
    return True


def covost_items():
    """Stream audio and references in test-shard order."""
    from huggingface_hub import HfApi, HfFileSystem
    from pyarrow.parquet import ParquetFile

    repo = "ymoslem/CoVoST2-EN-DE"

    api = HfApi()
    files = api.list_repo_files(repo_id=repo, repo_type="dataset")

    shards = sorted(
        file for file in files
        if file.startswith("data/test-") and file.endswith(".parquet")
    )

    if not shards:
        raise RuntimeError("Could not find CoVoST test Parquet files")

    fs = HfFileSystem()

    for shard in shards:
        path = f"datasets/{repo}/{shard}"

        with fs.open(path, "rb") as stream:
            parquet = ParquetFile(stream)

            for batch in parquet.iter_batches(
                batch_size=16,
                columns=["audio", "sentence", "translation"],
                use_threads=False,
            ):
                for row in batch.to_pylist():
                    audio = row["audio"] or {}

                    yield (
                        audio.get("bytes"),
                        row["sentence"],
                        row["translation"],
                        audio.get("path") or "",
                    )


def eligible_samples():
    """List distinct, usable cached recordings in reference-file order."""
    samples = []
    seen = set()
    for name, row in covost_references().items():
        if row["source_id"] in seen:
            continue
        try:
            info = sf.info(CLEAN_DIR / f"{name}.wav")
        except RuntimeError:
            continue
        if (info.samplerate == 16000 and info.channels == 1
                and info.subtype == "PCM_16" and info.frames > 0
                and MIN_SECONDS <= info.duration <= MAX_SECONDS):
            samples.append(name)
            seen.add(row["source_id"])
    return samples


def restore_saved_audio(samples):
    """Download missing saved recordings under their original sample names."""
    missing = {
        row["source_id"]: name for name, row in samples
        if not (CLEAN_DIR / f"{name}.wav").exists()
    }
    if not missing:
        return

    with closing(covost_items()) as source:
        for data, _, _, source_id in source:
            if source_id in missing and data:
                output = CLEAN_DIR / f"{missing[source_id]}.wav"
                if to_wav(data, output):
                    print(f"Restored {output.name} from {source_id}")
                    del missing[source_id]
                    if not missing:
                        return
    raise RuntimeError(f"Could not restore saved recordings: {', '.join(missing)}")


def main():
    """Reuse eligible recordings and download any still needed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=5)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    records = read_references()
    cached = covost_references()
    count = len(eligible_samples())
    if count >= args.count:
        print(f"Already have {count} CoVoST samples in the requested duration range")
        return

    # Keep the archived sample names and references when a checkout has no WAVs.
    restore_saved_audio(list(cached.items())[:args.count])
    count = len(eligible_samples())
    if count >= args.count:
        return

    # Reserve IDs found in either the CSV or on disk, including orphaned WAVs.
    used_names = set(records) | {wav.stem for wav in CLEAN_DIR.glob("*.wav")}
    seen_sources = {row["source_id"] for row in cached.values()
                    if (CLEAN_DIR / f'{row["sample"]}.wav').is_file()}
    next_id = 0
    with closing(covost_items()) as source:
        for data, en, de, source_id in source:
            # Use distinct test clips with enough English words and a German reference.
            if not data or not en or len(en.split()) < 8 or not (de or "").strip():
                continue
            if not source_id.strip() or source_id in seen_sources:
                continue
            duration = sf.info(io.BytesIO(data)).duration
            if not (MIN_SECONDS <= duration <= MAX_SECONDS):
                continue

            while f"covost_{next_id}" in used_names:
                next_id += 1
            name = f"covost_{next_id}"
            output = CLEAN_DIR / f"{name}.wav"
            if not to_wav(data, output):
                continue
            records[name] = {
                "sample": name, "transcript": en.strip(),
                "german_translation": de.strip(), "dataset": "covost",
                "source_id": source_id,
            }
            save_references(records)
            used_names.add(name)
            seen_sources.add(source_id)
            count += 1
            print(f"{output.name} ({duration:.1f}s) | {count}/{args.count}")
            if count == args.count:
                break
    print(f"Have {count} CoVoST samples in the requested duration range in {CLEAN_DIR}")
    if count < args.count:
        parser.exit(1, f"Requested {args.count} matching samples\n")


if __name__ == "__main__":
    main()
