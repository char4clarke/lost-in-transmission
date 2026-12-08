"""Translate Whisper transcripts and score them against CoVoST German references."""

import argparse
import csv
from pathlib import Path

import sacrebleu


MODEL_NAME = "facebook/nllb-200-distilled-600M"
MODEL_REVISION = "a3e77be725cf30383f1faeb8d2f0b0ea98ac554e"

CONDITIONS = ("clean", "damaged", "codec_clean", "repaired")


def read_csv(path):
    """Read saved case or summary rows."""
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    """Write result rows in field order."""
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def load_translator():
    """Load CPU NLLB and return a cached English-to-German translator."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    print("Loading NLLB...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, src_lang="eng_Latn"
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        use_safetensors=True,
        low_cpu_mem_usage=False,
    )
    model.eval()

    if any(p.device.type == "meta" for p in model.parameters()):
        raise RuntimeError("NLLB has unloaded model weights")

    # Force German as the first generated language token.
    german_id = tokenizer.convert_tokens_to_ids("deu_Latn")

    # Cache translations to avoid retranslating identical transcripts.
    translation_cache = {}

    def translate(english):
        """Translate one transcript, reusing earlier translations."""
        english = english.strip()
        if not english:
            return ""

        if english not in translation_cache:
            inputs = tokenizer(
                english, return_tensors="pt", truncation=True
            )

            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    forced_bos_token_id=german_id,
                    max_new_tokens=128,
                    num_beams=5,
                )

            translation_cache[english] = tokenizer.decode(
                output[0], skip_special_tokens=True
            )

        return translation_cache[english]

    return translate


def corpus_scores(rows, condition):
    """Score all German hypotheses together against their references."""
    predictions = [row[f"{condition}_german"] for row in rows]
    references = [[row["reference_german"] for row in rows]]
    return {
        "bleu": sacrebleu.corpus_bleu(predictions, references).score,
        "chrf": sacrebleu.corpus_chrf(predictions, references).score,
    }


def report_by_setting(results, asr_rows):
    """Check case coverage and compute corpus scores for each setting."""
    groups = {}
    for row in results:
        key = (int(row["target_loss_pct"]), int(row["target_gap_ms"]))
        groups.setdefault(key, []).append(row)

    # Join by case ID so row order cannot mix ASR and MT results.
    cases = {row["case_id"]: row for row in asr_rows}
    mt_ids = {row["case_id"] for row in results}
    if len(cases) != len(asr_rows) or len(mt_ids) != len(results) or cases.keys() != mt_ids:
        raise ValueError("ASR and MT results must cover the same unique case IDs")
    for row in results:
        case = cases[row["case_id"]]
        for field in ("sample", "source_id", "target_loss_pct", "target_gap_ms"):
            if case.get(field) and str(case[field]) != str(row[field]):
                raise ValueError(f"ASR and MT {field} differ for {row['case_id']}")

    settings = []
    for (loss, gap), group in sorted(groups.items()):
        row = {
            "loss_pct": loss, "gap_ms": gap, "cases": len(group),
            "sources": len({case["source_id"] for case in group}),
        }
        for condition in CONDITIONS:
            for metric, score in corpus_scores(group, condition).items():
                row[f"{condition}_corpus_{metric}"] = score
        for metric in ("bleu", "chrf"):
            row[f"corpus_{metric}_improvement_points"] = (
                row[f"repaired_corpus_{metric}"] - row[f"damaged_corpus_{metric}"]
            )
        settings.append(row)

    return settings


def print_settings(settings):
    """Show the main paired scores. The CSV includes the full breakdown."""
    print("Loss / Burst | Corpus chrF (damaged → repaired) | Change")
    for row in settings:
        print(
            f"{row['loss_pct']:>3}% / {row['gap_ms']:>3} ms | "
            f"{row['damaged_corpus_chrf']:>6.2f} → {row['repaired_corpus_chrf']:>6.2f} | "
            f"{row['corpus_chrf_improvement_points']:+.2f} pt"
        )


def main():
    """Translate Whisper output or rebuild summaries from saved results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--report-only", action="store_true", help="Report from saved CSVs without inference")
    parser.add_argument("--replay-dir", type=Path, help="Write all summaries to a new directory")
    args = parser.parse_args()
    if args.replay_dir and not args.report_only:
        parser.error("--replay-dir requires --report-only")

    input_path = args.run_dir / "case_results.csv"
    if not input_path.exists():
        raise FileNotFoundError(f"Whisper results not found: {input_path}")

    rows = read_csv(input_path)
    if not rows:
        raise RuntimeError("Whisper results CSV is empty")

    if args.report_only:
        # Use the saved translations and transcripts to score without loading models.
        results = read_csv(args.run_dir / "mt_results.csv")
        if not results:
            raise ValueError("Saved MT results CSV is empty")
        settings = report_by_setting(results, rows)
        if args.replay_dir is None:
            print_settings(settings)
        else:
            from run_whisper import summarize_asr

            args.replay_dir.mkdir()
            summarize_asr(args.replay_dir, rows)
            write_mt_summaries(args.replay_dir, results, settings)
        return

    results = translate_cases(args.run_dir, rows)
    settings = report_by_setting(results, rows)
    write_csv(args.run_dir / "mt_results.csv", results)
    write_mt_summaries(args.run_dir, results, settings)


def translate_cases(run_dir, rows):
    """Match Whisper results to their references, then translate and score each case."""
    columns = {condition: f"{condition}_transcript" for condition in CONDITIONS}
    missing = [column for column in columns.values() if column not in rows[0]]
    if missing:
        raise ValueError(f"Whisper results are missing transcript columns: {', '.join(missing)}")

    manifest_rows = read_csv(run_dir / "manifest.csv")
    # Make sure every transcript can be matched to its original reference.
    manifest = {case["case_id"]: case for case in manifest_rows}
    result_ids = {row["case_id"] for row in rows}
    if len(manifest) != len(manifest_rows):
        raise ValueError("Manifest case IDs must be unique")
    if len(result_ids) != len(rows) or result_ids != manifest.keys():
        raise ValueError("Whisper results must cover each manifest case once")

    for row in rows:
        case_id = row["case_id"]
        case = manifest[case_id]
        if row["sample"] != case["sample"]:
            raise ValueError(f"Whisper sample differs from manifest for {case_id}")
        if row["reference"] != case["reference"]:
            raise ValueError(f"Whisper reference differs from manifest for {case_id}")
        if not case["reference_german"] or not case["source_id"]:
            raise ValueError(f"Manifest is missing a German reference or source ID for {case_id}")

    translate = load_translator()
    results = []

    for i, row in enumerate(rows, 1):
        case_id = row["case_id"]
        case = manifest[case_id]
        reference = case["reference_german"]
        result = {
            "case_id": case_id,
            "sample": case["sample"],
            "source_id": case["source_id"],
            "target_loss_pct": case["target_loss_pct"],
            "target_gap_ms": case["target_gap_ms"],
            "reference_german": reference,
        }

        for condition, column in columns.items():
            english = row[column] or ""
            german = translate(english)

            result[f"{condition}_english"] = english
            result[f"{condition}_german"] = german
            result[f"{condition}_bleu"] = sacrebleu.sentence_bleu(
                german, [reference]
            ).score
            result[f"{condition}_chrf"] = sacrebleu.sentence_chrf(
                german, [reference]
            ).score

        results.append(result)
        if i % 100 == 0 or i == len(rows):
            print(f"Translated and scored {i}/{len(rows)} cases", flush=True)
    return results


def write_mt_summaries(run_dir, results, settings):
    """Write overall and per-setting MT summaries."""
    source_count = len({row["source_id"] for row in results})
    summary = [
        {"condition": condition, **corpus_scores(results, condition),
         "cases": len(results), "sources": source_count}
        for condition in CONDITIONS
    ]
    write_csv(run_dir / "mt_summary.csv", summary)
    write_csv(run_dir / "mt_by_setting.csv", settings)

    print(f"Saved MT summaries in {run_dir}")


if __name__ == "__main__":
    main()
