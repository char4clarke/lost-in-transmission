"""Reconstruct missing codec frames with Zero-Ping."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from zpcodec import ZPCodec

from make_dropout import HOP, SAMPLE_RATE, resolve_audio_path

MODEL_ID = "Lucabr01/Zero-Ping"
MODEL_REVISION = "70760c208c902fce209a2d1ef57c2d4ebd84103c"


def fit_length(waveform, length):
    """Convert decoded audio to a flat array and match the source length."""
    audio = waveform.cpu().numpy().astype(np.float32).reshape(-1)
    if len(audio) < length:
        audio = np.pad(audio, (0, length - len(audio)))
    return audio[:length]


def reconstruct(run_dir):
    """Decode each source with and without its saved loss masks."""
    with (run_dir / "manifest.csv").open(newline="", encoding="utf-8") as file:
        cases = list(csv.DictReader(file))
    if not cases:
        raise ValueError("Manifest is empty")

    by_source = {}
    for case in cases:
        clean_path = resolve_audio_path(run_dir, case, "clean_path")
        by_source.setdefault(clean_path, []).append(case)

    model = ZPCodec.from_pretrained(MODEL_ID, revision=MODEL_REVISION, device="cpu")
    model.eval()
    if model.hop_length != HOP or model.sample_rate != SAMPLE_RATE or model.repair is None:
        raise ValueError("Expected the 16 kHz Zero-Ping model with 240-sample frames and repair")

    completed = 0
    with torch.inference_mode():
        for clean_path, group in by_source.items():
            clean, sample_rate = sf.read(clean_path, dtype="float32")
            if sample_rate != SAMPLE_RATE or clean.ndim != 1:
                raise ValueError(f"Expected 16 kHz mono audio: {clean_path}")
            # Encode each recording once so we can reuse it for all loss settings.
            latents, _ = model.encode(torch.from_numpy(clean.copy())[None, None, :])
            frame_count = latents.shape[-1]
            codec_clean = fit_length(model.decode(latents), len(clean))
            sf.write(resolve_audio_path(run_dir, group[0], "codec_clean_path"),
                     codec_clean, sample_rate)

            for case in group:
                if int(case["frame_count"]) != frame_count:
                    raise ValueError(f"Codec frame count differs from manifest for {case['case_id']}")
                # True keeps a frame. Hide the same intervals used for waveform zeros.
                mask = torch.ones((1, frame_count), dtype=torch.bool, device=latents.device)
                for first, last in json.loads(case["gap_intervals_frames"]):
                    if not 0 <= first < last <= frame_count:
                        raise ValueError(f"Invalid frame interval for {case['case_id']}")
                    mask[0, first:last] = False
                repaired = model.decode(latents, frame_mask=mask)
                repaired_path = resolve_audio_path(run_dir, case, "repaired_path")
                sf.write(repaired_path, fit_length(repaired, len(clean)), sample_rate)
            completed += len(group)
            print(f"Reconstructing: {completed} / {len(cases)} cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Repair masked Zero-Ping codec frames.")
    parser.add_argument("run_dir", type=Path)
    reconstruct(parser.parse_args().run_dir)
