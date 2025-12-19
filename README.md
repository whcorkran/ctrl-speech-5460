# ControlSpeech TTS Implementation

A PyTorch implementation of ControlSpeech (arXiv:2406.01205), a zero-shot text-to-speech system with independent control over style (prosody/emotion) and timbre (speaker identity). This implementation uses a Non-Autoregressive (NAR) MaskGIT/SoundStorm-style decoder for parallel codec generation.

## Architecture Overview

The model accepts three inputs:
- **Text prompt**: Content to synthesize (converted to phonemes)
- **Style prompt**: Natural language description of desired prosody/emotion
- **Voice prompt**: Reference audio for speaker timbre cloning

The pipeline processes these through:
1. Text Encoder (FastSpeech2-style FFT blocks) encodes phonemes
2. SMSD (Style Mixture Semantic Density) maps style text to style embeddings via Gaussian MDN
3. Style Conditioning Pipeline fuses style with text via cross-attention
4. Duration Predictor estimates phoneme durations; Length Regulator upsamples to frame-level
5. Timbre Extractor processes voice prompt codec tokens to global timbre embedding
6. NAR Codec Generator produces FACodec tokens via iterative parallel decoding
7. FACodec Decoder synthesizes final audio waveform

Total parameters: 208M (97M trainable, 110M frozen BERT)

## Project Structure

```
mamba-TTS-project/
├── train.py                    # Main training script
├── inference.py                # Inference/synthesis script
├── config.yaml                 # Training and model configuration
├── dataset.py                  # PyTorch dataset for preprocessed data
│
├── text_encoder.py             # Text encoder with FFT blocks, duration predictor
├── smsd.py                     # Style Mixture Semantic Density module
├── style_extractor.py          # Conv+LSTM style vector extraction from codec tokens
├── style_cross_attention.py    # Style conditioning pipeline with cross-attention
├── timbre_extractor.py         # Conformer-based timbre extraction
├── nar_decoder.py              # Non-autoregressive codec generator
├── flash_attention.py          # Flash Attention wrapper for PyTorch 2.0+
│
├── data_utils/
│   ├── preprocess_parallel.py  # Parallel preprocessing pipeline (main)
│   ├── preprocess.py           # Sequential preprocessing (legacy)
│   ├── audio_encoder.py        # FACodec encoding utilities
│   ├── text_processor.py       # Text normalization and BERT encoding
│   └── phonemes.py             # Phoneme vocabulary utilities
│
├── diagnose_codec.py           # Diagnostic tool for FACodec verification
├── setup.sh                    # Full environment and data setup script
├── environment.yml             # Conda environment specification
│
├── lib/                        # External dependencies
│   ├── naturalspeech3_facodec/ # FACodec encoder/decoder
│   ├── FastSpeech2/            # FFT blocks and variance predictor
│   └── ControlSpeech/          # Reference implementation
│
├── VccmDataset/                # Dataset directory
│   ├── audio_extracted/        # Extracted audio files
│   ├── mfa_outputs/            # Montreal Forced Aligner outputs
│   └── controlspeech_train.csv # Training metadata
│
├── processed_data*/            # Preprocessed tensor directories
├── checkpoints/                # Model checkpoints
└── outputs/                    # Generated audio outputs
```

## Module Descriptions

### Core Model Components

| Module | Description |
|--------|-------------|
| `text_encoder.py` | FastSpeech2-style text encoder with 4 FFT blocks (self-attention + position-wise FFN), phoneme embeddings, sinusoidal positional encoding. Includes DurationPredictor for phoneme duration estimation. |
| `smsd.py` | Style Mixture Semantic Density module. Uses frozen BERT to encode style text, then a Mixture Density Network (K=5 Gaussians) to model many-to-many style mapping. Training target is the StyleExtractor output. |
| `style_extractor.py` | Extracts 512-dim global style vectors from FACodec style tokens (Qp, Qd). Architecture: embedding layers, 3 residual conv blocks, 2-layer BiLSTM, mean pooling, linear projection. |
| `style_cross_attention.py` | Two-stage style conditioning: (1) cross-attention between encoded phonemes and style, (2) length regulation via duration predictor, (3) cross-attention between frame features and style. |
| `timbre_extractor.py` | Conformer-based network that processes voice prompt codec tokens to produce a 512-dim global timbre embedding for speaker identity. |
| `nar_decoder.py` | Non-autoregressive codec generator with 6 Conformer layers. Uses MaskGIT/SoundStorm-style training (mask prediction) and inference (iterative parallel unmasking). Timbre conditioning via FiLM. |
| `flash_attention.py` | Wrapper for PyTorch 2.0+ scaled_dot_product_attention, enabling Flash Attention or Memory-Efficient Attention automatically. |

### Training and Inference

| Script | Description |
|--------|-------------|
| `train.py` | Main training loop with frame-based batching, channel-by-channel masking, AdamW optimizer, warmup schedule, gradient clipping, BFloat16 mixed precision, and checkpoint management. |
| `inference.py` | Synthesis pipeline: loads checkpoint, processes inputs through full model, generates codec tokens via iterative refinement, decodes to audio via FACodec. |
| `config.yaml` | YAML configuration for all hyperparameters: learning rate, batch size, loss weights, model dimensions, data paths, etc. |
| `dataset.py` | PyTorch Dataset wrapper for preprocessed tensors. Supports RAM caching, frame-based batching, and MFA duration loading. |

### Preprocessing

| Script | Description |
|--------|-------------|
| `preprocess_parallel.py` | Main preprocessing pipeline with multiprocessing for CPU tasks and batched GPU inference. Extracts: phonemes and durations from MFA TextGrids, FACodec tokens, style embeddings via StyleExtractor, BERT embeddings for style text. |
| `audio_encoder.py` | FACodec encoding utilities for batched audio processing. |
| `text_processor.py` | Text normalization, G2P conversion (for inference), BERT tokenization and encoding. |

### Utilities

| Script | Description |
|--------|-------------|
| `diagnose_codec.py` | Diagnostic tool to verify FACodec is working correctly. Decodes ground-truth codec tokens to audio for quality verification. |
| `setup.sh` | Full setup script: clones dependencies, downloads datasets (TextrolSpeech, CREMA-D, LibriTTS), extracts audio, creates transcripts. |

## Installation

### Prerequisites

- CUDA-capable GPU (tested on NVIDIA A100)
- Conda package manager
- Montreal Forced Aligner (for phoneme/duration extraction)

### Environment Setup

```bash
# Create conda environment
conda env create -f environment.yml
conda activate mambatts

# Clone dependencies
bash setup.sh

# Install MFA
conda install -c conda-forge montreal-forced-aligner

# Download MFA models
mfa model download acoustic english_mfa
mfa model download dictionary english_mfa
```

## Usage

### Data Preparation

1. Run MFA alignment on extracted audio:
```bash
mfa align VccmDataset/audio_extracted english_mfa english_mfa VccmDataset/mfa_outputs
```

2. Run preprocessing:
```bash
python -m data_utils.preprocess_parallel \
    --csv_path VccmDataset/controlspeech_train.csv \
    --output_dir processed_data/ \
    --audio_dir VccmDataset/audio_extracted \
    --mfa_root VccmDataset/mfa_outputs \
    --phoneme_vocab_path phoneme_vocab_mfa.json \
    --gpu_batch_size 32 \
    --io_workers 8
```

### Training

```bash
python train.py --config config.yaml
```

To resume from checkpoint:
```bash
python train.py --config config.yaml --resume checkpoints/last_checkpoint.pt
```

### Inference

```bash
python inference.py \
    --checkpoint checkpoints/best_model.pt \
    --text "Hello, this is a test." \
    --style "Speak in a calm and friendly voice." \
    --voice reference_audio.wav \
    --output output.wav
```

## Configuration

Key configuration options in `config.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `training.max_frames_per_batch` | 3500 | Frames per batch (per ControlSpeech paper) |
| `training.lr` | 5e-4 | Peak learning rate |
| `training.warmup_steps` | 800 | Learning rate warmup steps |
| `training.w_codec` | 1.0 | Codec loss weight |
| `training.w_dur` | 1.0 | Duration loss weight |
| `training.w_smsd` | 1.0 | SMSD loss weight |
| `model.smsd.num_mixtures` | 5 | Number of Gaussian components in MDN |
| `data.skip_nan_emotion` | true | Use only samples with emotion labels |

## Loss Functions

- **Codec Loss**: Cross-entropy over masked positions (NAR training)
- **Duration Loss**: Log-space MSE between predicted and MFA ground-truth durations
- **SMSD Loss**: Negative log-likelihood of Gaussian mixture for style prediction

## References

- ControlSpeech: Ji et al., "ControlSpeech: Simultaneous and Independent Zero-Shot TTS with Disentangled Style and Timbre Control" (arXiv:2406.01205)
- FACodec: Ju et al., "NaturalSpeech 3: Zero-Shot Speech Synthesis with Factorized Codec and Diffusion Models"
- MaskGIT: Chang et al., "MaskGIT: Masked Generative Image Transformer" (2022)
- SoundStorm: Borsos et al., "SoundStorm: Efficient Parallel Audio Generation" (2023)
- FastSpeech2: Ren et al., "FastSpeech 2: Fast and High-Quality End-to-End Text to Speech"

## License

This implementation is for research purposes. Please refer to the original ControlSpeech paper and associated codebases for licensing information.
