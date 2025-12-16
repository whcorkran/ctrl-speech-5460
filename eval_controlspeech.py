"""
Evaluation script for ControlSpeech + Mamba TTS.

Pipeline:
1) Load prompts CSV with columns: text, style, voice_wav[, ref_wav]
2) Run ControlSpeechInference to generate codec tokens + audio
3) Save audio and tokens to output_dir
4) Compute metrics (optional):
   - WER via Whisper (openai/whisper-large-v3)
   - Speaker similarity via ECAPA-TDNN cosine
   - Prosody (F0 RMSE + speaking-rate diff) if ref_wav provided

Notes:
- Requires GPU for reasonable speed on Whisper and synthesis; CPU will work but be slow.
- Style similarity (e.g., CLAP) is omitted by default to avoid heavy downloads; can be added later.
"""

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf
import torch
import torchaudio

from inference import ControlSpeechInference


# --------- Utility helpers --------- #
def load_wav(path: str, target_sr: int = 16000) -> np.ndarray:
    audio, sr = torchaudio.load(path)
    audio = audio.mean(dim=0)  # mono
    if sr != target_sr:
        audio = torchaudio.functional.resample(audio.unsqueeze(0), sr, target_sr).squeeze(0)
    return audio.numpy()


def word_error_rate(ref: str, hyp: str) -> float:
    """Simple WER implementation (word-level Levenshtein)."""
    ref_words = ref.strip().lower().split()
    hyp_words = hyp.strip().lower().split()
    n, m = len(ref_words), len(hyp_words)
    if n == 0:
        return 0.0 if m == 0 else 1.0
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,       # deletion
                dp[i][j - 1] + 1,       # insertion
                dp[i - 1][j - 1] + cost # substitution
            )
    return dp[n][m] / n


def f0_contour(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    import librosa
    f0, _, _ = librosa.pyin(audio, fmin=50, fmax=600, sr=sr)
    f0 = np.nan_to_num(f0)
    return f0


# --------- Metric loaders (lazy) --------- #
class WhisperASR:
    def __init__(self, device: str):
        import whisper
        self.model = whisper.load_model("large-v3", device=device)

    def transcribe(self, wav_path: str) -> str:
        result = self.model.transcribe(wav_path, language="en")
        return result.get("text", "").strip()


class ECAPASpeaker:
    def __init__(self, device: str):
        from speechbrain.pretrained import SpeakerRecognition
        self.recog = SpeakerRecognition.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": device},
        )

    def embedding(self, wav_path: str) -> torch.Tensor:
        return self.recog.encode_batch(wav_path).squeeze(0).squeeze(0)

    def cosine(self, wav_a: str, wav_b: str) -> float:
        emb_a = self.embedding(wav_a)
        emb_b = self.embedding(wav_b)
        return torch.nn.functional.cosine_similarity(emb_a, emb_b, dim=0).item()


# --------- Evaluation loop --------- #
def run_eval(
    checkpoint: str,
    prompts_csv: str,
    output_dir: str,
    config: Optional[str],
    device: str,
    max_length: int,
    temperature: float,
    top_k: Optional[int],
    top_p: Optional[float],
    enable_wer: bool,
    enable_spk: bool,
    enable_prosody: bool,
) -> Dict[str, float]:
    os.makedirs(output_dir, exist_ok=True)

    # Load inference model
    infer = ControlSpeechInference(
        checkpoint_path=checkpoint,
        config_path=config,
        device=device,
        max_seq_len=max_length,
    )

    # Lazy metric models
    asr = WhisperASR(device) if enable_wer else None
    spk = ECAPASpeaker(device) if enable_spk else None

    per_utts: List[Dict] = []

    with open(prompts_csv, "r", newline="") as f:
        reader = csv.DictReader(f)
        required_cols = {"text", "style", "voice_wav"}
        if not required_cols.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"CSV must have columns: {required_cols}")
        for row in reader:
            text = row["text"].strip()
            style = row["style"].strip()
            voice_wav = row["voice_wav"].strip()
            ref_wav = row.get("ref_wav", "").strip() or None
            utt_id = row.get("utt_id", None) or Path(voice_wav).stem

            out_wav = Path(output_dir) / f"{utt_id}.wav"

            # Synthesize (saves tokens if output_path provided)
            audio, sr = infer.synthesize(
                text=text,
                style_text=style,
                voice_audio_path=voice_wav,
                output_path=str(out_wav),
                max_length=max_length,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                save_tokens=True,
            )

            metrics: Dict[str, float] = {}

            # WER
            if enable_wer and asr:
                hyp = asr.transcribe(str(out_wav))
                metrics["wer"] = word_error_rate(text, hyp)

            # Speaker similarity
            if enable_spk and spk:
                metrics["spk_cosine"] = spk.cosine(str(out_wav), voice_wav)

            # Prosody (needs ref_wav)
            if enable_prosody and ref_wav:
                ref_audio = load_wav(ref_wav, target_sr=sr)
                hyp_f0 = f0_contour(audio, sr=sr)
                ref_f0 = f0_contour(ref_audio, sr=sr)
                min_len = min(len(hyp_f0), len(ref_f0))
                if min_len > 0:
                    metrics["f0_rmse"] = float(np.sqrt(np.mean((hyp_f0[:min_len] - ref_f0[:min_len]) ** 2)))
                # Speaking rate proxy: words per second
                hyp_secs = len(audio) / sr
                ref_secs = len(ref_audio) / sr
                metrics["wps_hyp"] = len(text.split()) / max(hyp_secs, 1e-6)
                metrics["wps_ref"] = len(text.split()) / max(ref_secs, 1e-6)

            per_utts.append({
                "utt_id": utt_id,
                "text": text,
                "style": style,
                "voice_wav": voice_wav,
                "ref_wav": ref_wav or "",
                **metrics,
            })

    # Aggregate
    agg: Dict[str, float] = {}
    if per_utts:
        keys = [k for k in per_utts[0].keys() if k not in {"utt_id", "text", "style", "voice_wav", "ref_wav"}]
        for k in keys:
            vals = [u[k] for u in per_utts if k in u]
            if vals:
                agg[f"{k}_mean"] = float(np.mean(vals))
                agg[f"{k}_std"] = float(np.std(vals))

    # Save results
    with open(Path(output_dir) / "per_utterance.json", "w") as f:
        json.dump(per_utts, f, indent=2)
    with open(Path(output_dir) / "aggregate.json", "w") as f:
        json.dump(agg, f, indent=2)

    return agg


def parse_args():
    p = argparse.ArgumentParser(description="ControlSpeech evaluation")
    p.add_argument("--checkpoint", required=True, type=str)
    p.add_argument("--config", default=None, type=str)
    p.add_argument("--prompts_csv", required=True, type=str)
    p.add_argument("--output_dir", required=True, type=str)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", type=str)
    p.add_argument("--max_length", default=2048, type=int)
    p.add_argument("--temperature", default=1.0, type=float)
    p.add_argument("--top_k", default=None, type=int)
    p.add_argument("--top_p", default=None, type=float)
    p.add_argument("--no_wer", action="store_true", help="Disable WER metric")
    p.add_argument("--no_spk", action="store_true", help="Disable speaker similarity metric")
    p.add_argument("--no_prosody", action="store_true", help="Disable prosody metrics")
    return p.parse_args()


def main():
    args = parse_args()
    agg = run_eval(
        checkpoint=args.checkpoint,
        prompts_csv=args.prompts_csv,
        output_dir=args.output_dir,
        config=args.config,
        device=args.device,
        max_length=args.max_length,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        enable_wer=not args.no_wer,
        enable_spk=not args.no_spk,
        enable_prosody=not args.no_prosody,
    )
    print("Aggregate metrics:", agg)


if __name__ == "__main__":
    main()

