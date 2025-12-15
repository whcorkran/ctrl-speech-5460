# mamba-TTS-project

## Project Setup
```bash
bash setup.sh
```

## Mamba-based Decoder (mamba_decoder.py)

What it does
- Autoregressive audio-token decoder built from stacked Mamba SSM blocks.
- After each Mamba block the layer performs cross-attention to conditioning features (text and optional reference tokens), then applies optional FiLM (feature-wise linear modulation) and an FFN.

Simple inputs
- audio_tokens: LongTensor (B, T_audio) — teacher-forcing token ids for forward.
- last_token: LongTensor (B, 1) — single-step input for `decode_step`.
- text_hidden: FloatTensor (B, T_text, d_model) — text encoder outputs (keys/values for cross-attn).
- z_style: FloatTensor (B, d_style) — global style/timbre vector used by FiLM (optional if we only use ref tokens).
- text_mask: BoolTensor (B, T_text) — padding mask for `text_hidden` (True = padding).
- ref_hidden (optional): FloatTensor (B, T_ref, d_model) — reference token embeddings prepended to `text_hidden`.
- ref_mask (optional): BoolTensor (B, T_ref) — mask for `ref_hidden`.

Outputs
- forward(...) -> logits: FloatTensor (B, T_audio, vocab_size_audio).
- decode_step(...) -> (logits: FloatTensor (B, 1, vocab_size_audio), new_states: list) where `new_states` are per-layer Mamba states for incremental decoding.

Notes
- Passing `ref_hidden` implements MAVE-style reference-token conditioning (cross-attn sees `[ref || text]`).
- Mamba runs on GPU with the package mamba-ssm

## Inference

The `inference.py` script provides a complete inference pipeline for the trained ControlSpeech + Mamba TTS model.

### Usage

```bash
python inference.py \
    --checkpoint checkpoints/best_model.pt \
    --text "Hello, this is a test of the text to speech system." \
    --style "speak in a fast and energetic voice" \
    --voice path/to/reference_audio.wav \
    --output output.wav
```

### Arguments

- `--checkpoint`: Path to trained model checkpoint (.pt file)
- `--text`: Text content to synthesize
- `--style`: Style description (e.g., "speak in a slow and calm voice")
- `--voice`: **REQUIRED** - Path to reference audio file for voice cloning
- `--output`: Output audio file path (default: output.wav)
- `--config`: (Optional) Path to config.yaml (will try to load from checkpoint if not provided)
- `--device`: Device to use ('cuda' or 'cpu', default: auto-detect)
- `--max-length`: Maximum number of tokens to generate (default: 2048)
- `--temperature`: Sampling temperature (default: 1.0)
- `--top-k`: Top-k sampling (default: disabled)
- `--top-p`: Nucleus (top-p) sampling (default: disabled)

### Example

```bash
# Basic synthesis (voice prompt is required)
python inference.py \
    --checkpoint checkpoints/best_model.pt \
    --text "The quick brown fox jumps over the lazy dog." \
    --style "speak in a cheerful and happy voice" \
    --voice reference_speaker.wav \
    --output cheerful_output.wav

# Voice cloning example
python inference.py \
    --checkpoint checkpoints/best_model.pt \
    --text "This is a test of voice cloning." \
    --style "speak in a professional and clear voice" \
    --voice reference_speaker.wav \
    --output cloned_voice.wav
```

### Notes

- **Voice prompt is REQUIRED**: ControlSpeech requires a voice prompt for inference. The model was trained with voice_codec always present, so voice cloning is a core feature of the architecture.
- The inference script generates codec tokens autoregressively using the Mamba decoder
- Codec tokens are saved alongside the audio file (as `*_tokens.npy`) for later processing
- Full FACodec audio decoding requires codebook lookup implementation (see `decode_codec_to_audio()` method)
- The script handles text-to-phoneme conversion automatically using the TxtProcessor
- The voice prompt should be a clean audio sample (WAV format, 16kHz recommended) of the target speaker


