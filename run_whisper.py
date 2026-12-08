"""Transcribe the study audio with Whisper and score WER and CER."""

import argparse
import csv
from pathlib import Path
import re

from make_dropout import resolve_audio_path


def write_csv(path, rows):
    """Write ASR rows using their field order."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def normalize(text):
    """Use the same lowercase ASCII letters and digits for both texts."""
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", text.lower()).split())


def evaluate(run_dir):
    """Transcribe the four conditions and write case and setting scores."""
    # Never import torch/zpcodec here: avoids Intel Mac OpenMP conflict.
    from faster_whisper import WhisperModel
    from faster_whisper.utils import download_model
    from jiwer import wer, cer

    manifest = run_dir / "manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"No manifest at {manifest}. Run make_dropout.py and reconstruct.py first.")
    with manifest.open(newline="", encoding="utf-8") as f:
        cases = list(csv.DictReader(f))
    if not cases:
        raise ValueError("Manifest is empty")
    if any(not item["sample"].startswith("covost_") for item in cases):
        raise ValueError("Generate a CoVoST-only manifest with make_dropout.py first")

    print("Loading Whisper base on CPU", flush=True)
    model_path = download_model("base", revision="ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66")
    whisper = WhisperModel(model_path, device="cpu", compute_type="int8")
    # Each source's clean and codec-only WAVs recur across settings.
    cache = {}

    def recognize(path):
        """Reuse the hypothesis when a path appears in several settings."""
        path = str(path)
        if path not in cache:
            segments, _ = whisper.transcribe(path, language="en", beam_size=5)
            cache[path] = " ".join(segment.text.strip() for segment in segments).strip()
        return cache[path]

    rows = []
    print(f"Evaluating {len(cases)} cases, with clean/codec baselines cached...", flush=True)
    for idx, item in enumerate(cases, 1):
        out = dict(item)
        # Normalize the reference and hypotheses the same way before scoring.
        reference = normalize(out["reference"])
        for condition, field in (
            ("clean", "clean_path"),
            ("codec_clean", "codec_clean_path"),
            ("damaged", "damaged_path"),
            ("repaired", "repaired_path"),
        ):
            path = resolve_audio_path(run_dir, item, field)
            if not path.is_file():
                raise FileNotFoundError(f"Expected WAV is missing: {path}")
            hypothesis = recognize(path)
            out[f"{condition}_transcript"] = hypothesis
            out[f"{condition}_wer"] = round(wer(reference, normalize(hypothesis)), 6)
            out[f"{condition}_cer"] = round(cer(reference, normalize(hypothesis)), 6)
        out["repair_minus_damaged_wer_pp"] = round(
            100 * (out["repaired_wer"] - out["damaged_wer"]), 3
        )
        out["repair_minus_codec_wer_pp"] = round(
            100 * (out["repaired_wer"] - out["codec_clean_wer"]), 3
        )
        for metric in ("wer", "cer"):
            out[f"{metric}_improvement_pp"] = round(
                100 * (out[f"damaged_{metric}"] - out[f"repaired_{metric}"]), 3
            )
        rows.append(out)
        if idx % 100 == 0 or idx == len(cases):
            print(f"Transcribed and scored {idx}/{len(cases)} cases", flush=True)

    write_csv(run_dir / "case_results.csv", rows)

    summarize_asr(run_dir, rows)


def summarize_asr(run_dir, rows):
    """Pool ASR errors from saved transcripts and write the setting summaries."""
    from jiwer import wer, cer

    groups = {}
    for row in rows:
        key = (int(row["target_loss_pct"]), int(row["target_gap_ms"]))
        groups.setdefault(key, []).append(row)

    summaries = []
    for (loss_pct, gap_ms), subset in sorted(groups.items()):
        refs = [normalize(r["reference"]) for r in subset]
        nominal_gap = subset[0].get("effective_gap_ms") or max(1, round(gap_ms / 15)) * 15
        summary = {
            "loss_pct": loss_pct,
            "gap_ms": gap_ms,
            "effective_gap_ms": float(nominal_gap),
            "n_cases": len(subset),
            "actual_loss_pct_mean": round(
                sum(float(r["actual_loss_pct"]) for r in subset) / len(subset), 3
            ),
        }
        # Pool edits over reference lengths for the whole setting.
        pooled = {}
        for condition in ("clean", "damaged", "codec_clean", "repaired"):
            hyps = [normalize(r[f"{condition}_transcript"]) for r in subset]
            for metric, score in (("wer", wer(refs, hyps)), ("cer", cer(refs, hyps))):
                pooled[condition, metric] = 100 * score
                summary[f"{condition}_{metric}_pct"] = round(100 * score, 3)
        summary["repair_minus_damaged_pp"] = round(
            summary["repaired_wer_pct"] - summary["damaged_wer_pct"], 3
        )
        summary["repair_minus_codec_pp"] = round(
            summary["repaired_wer_pct"] - summary["codec_clean_wer_pct"], 3
        )
        damaged_and_repaired = [
            (float(row["damaged_wer"]), float(row["repaired_wer"])) for row in subset
        ]
        summary["wins"] = sum(repaired < damaged for damaged, repaired in damaged_and_repaired)
        summary["ties"] = sum(repaired == damaged for damaged, repaired in damaged_and_repaired)
        summary["losses"] = sum(repaired > damaged for damaged, repaired in damaged_and_repaired)
        for metric in ("wer", "cer"):
            summary[f"{metric}_improvement_pp"] = round(
                pooled["damaged", metric] - pooled["repaired", metric], 3
            )
        summaries.append(summary)
    write_csv(run_dir / "summary.csv", summaries)

    print(f"Saved ASR summary in {run_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transcribe and score the four audio conditions.")
    parser.add_argument("run_dir", type=Path)
    evaluate(parser.parse_args().run_dir)
