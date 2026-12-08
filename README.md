# Lost in Transmission

This CS 479 project tests whether Zero-Ping speech reconstruction improves English-to-German translation when portions of speech audio are lost. It compares damaged and repaired speech alongside clean and codec-only controls.

## Code and scripts

`run_pipeline.py` is the easiest way to run the experiment. It calls the five stages below in order, each in a separate Python process. The scripts include docstrings and comments explaining the main steps.

| Stage | Script | What it does |
| --- | --- | --- |
| 1 | `download_samples.py` | Downloads or selects cached CoVoST 2 recordings and saves the references. |
| 2 | `make_dropout.py` | Simulates burst loss and records the exact loss masks. |
| 3 | `reconstruct.py` | Uses Zero-Ping to generate repaired and codec-only WAVs. |
| 4 | `run_whisper.py` | Transcribes all four audio conditions in English and scores WER and CER. |
| 5 | `evaluate_mt.py` | Translates the transcripts into German and scores BLEU and chrF. |

## Datasets

The study uses 200 recordings from the English-to-German CoVoST 2 test split. Each clip is 5–20 seconds long and contains at least eight English words. Audio is converted to mono, 16 kHz, 16-bit PCM WAV. Each recording is evaluated at five loss rates (5%, 10%, 15%, 20%, 25%) and five target burst durations (30, 45, 60, 90, 120 ms), for 5,000 paired damaged/reconstructed comparisons. The loss seed is `20261122`, and each 15 ms codec frame covers 240 samples.

I used the test split to evaluate pretrained models. I did not create training or validation splits because I did not train or fine-tune any models.

`download_samples.py` reads the English-to-German test Parquet shards from the
[CoVoST 2 mirror](https://huggingface.co/datasets/ymoslem/CoVoST2-EN-DE) in
filename order. For a new sample, it takes the first eligible distinct clips
with English and German references. It averages stereo channels and resamples
to 16 kHz before writing 16-bit PCM WAVs to `data/clean/`.

### Data in Git

Git includes `data/clean/references.csv` and the archived manifest, metadata, and result CSVs in `data/final_study/`. WAVs, model weights, and temporary runs are excluded. The runner downloads missing clean audio and generates the damaged, codec-only, and repaired WAVs automatically.

With the saved references and no WAVs, the downloader looks up the saved source IDs and restores their original sample names. This recovers the same recordings if the IDs are still available. In testing, all 200 restored WAVs matched the hashes in `experiment.json`. The mirror revision is unpinned, so check those hashes if reproducing the exact study later. Without saved references, the downloader selects a sample from the mirror's current test shards.

The saved CSVs are enough to reproduce the reported metrics. Rerunning model inference requires the source audio and model weights. Resuming the completed archive or listening to its original audio also requires its original generated WAVs.

## Models used

All three models were used as pretrained checkpoints, without training or fine-tuning.

| Model | Revision | Inference settings |
| --- | --- | --- |
| Zero-Ping (`Lucabr01/Zero-Ping`) | `70760c208c902fce209a2d1ef57c2d4ebd84103c` | CPU; repairs masked codec frames. |
| Whisper Base through Faster Whisper (`Systran/faster-whisper-base`) | `ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66` | CPU INT8, English (`en`), beam size 5. |
| NLLB-200 distilled 600M (`facebook/nllb-200-distilled-600M`) | `a3e77be725cf30383f1faeb8d2f0b0ea98ac554e` | CPU, English (`eng_Latn`), forced German (`deu_Latn`), input truncation, beam size 5, up to 128 new tokens. |

`requirements.txt` installs the included `external/Zero-Ping/` package. Its source contains the relative import fix and the scalar RVQ checkpoint fix needed to load the weights. NLLB uses the tokenizer at the model repository’s default revision. The tested cache used tokenizer revision `f8d333a098d19b4fd9a8b18f94170487ad3f821d`.

## Human evaluation and individual rater judgments

I used a Google Sheets A/B evaluation instead of MTEval. Three German-proficient evaluators independently compared 100 damaged/reconstructed translation pairs and selected A, B, Tie, or Unsure for each pair. I decoded the A/B assignments and combined the responses by majority vote. The individual responses, A/B mappings, and combined results are in my separate human-evaluation submission.

## Rerun the experiment and evaluation

All five stages ran with real inference on one recording in a fresh Python 3.11.16 environment on Intel macOS. From the project root, use [uv](https://docs.astral.sh/uv/) to create the environment and install the dependencies and local Zero-Ping package:

```sh
uv venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt
```

Pretrained weights load from cache or download on first use. Downloads of weights or missing source recordings require internet access. The project uses jiwer 4.0.0 for WER/CER and SacreBLEU 2.6.0 for BLEU and chrF.

Choose a new output directory for each of these runs. The first processes one recording in all 25 settings. The second reruns the full 200-recording study.

```sh
.venv/bin/python run_pipeline.py data/one_recording --count 1
.venv/bin/python run_pipeline.py data/final_study_rerun --count 200
```

| Output in the run directory | Contents |
| --- | --- |
| `audio/<sample>/` | Damaged, codec-only, and repaired WAVs. |
| `experiment.json` | Run settings, selected sources, clean WAV hashes, and stage progress. |
| `manifest.csv` | Case IDs, random seeds, frame masks, references, and audio paths. |
| `case_results.csv` | Per-case English hypotheses and WER/CER. |
| `summary.csv` | Pooled WER/CER by loss setting. |
| `mt_results.csv` | Per-case German predictions and sentence BLEU/chrF. |
| `mt_summary.csv` | Overall corpus BLEU/chrF by audio condition. |
| `mt_by_setting.csv` | Corpus BLEU/chrF and repaired-minus-damaged changes by setting. |

To reproduce the archived metrics without inference, write the three summary CSVs to a new directory:

```sh
.venv/bin/python evaluate_mt.py data/final_study --report-only --replay-dir replayed_summaries
```

The saved predictions reproduce the reported scores. Some newly generated transcriptions and translations can differ between runs, even with the same saved clean recordings and loss settings.
