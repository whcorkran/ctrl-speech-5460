#!/usr/bin/env bash
set -e  # Exit on error

echo "=========================================="
echo "ControlSpeech - Emotional Data Only Setup"
echo "(Skipping LibriTTS ~75GB download)"
echo "=========================================="

# Create lib directory
mkdir -p lib
touch lib/__init__.py

cd lib

# Clone required repositories
echo "[1/6] Cloning repositories..."
git clone https://github.com/lifeiteng/naturalspeech3_facodec.git 2>/dev/null || echo "  naturalspeech3_facodec already exists"
git clone https://github.com/ming024/FastSpeech2 2>/dev/null || echo "  FastSpeech2 already exists"
git clone https://github.com/jishengpeng/ControlSpeech 2>/dev/null || echo "  ControlSpeech already exists"

cd ..  # Back to project root

# Move VccmDataset to project root (if not already done)
if [ ! -d "VccmDataset" ] && [ -d "lib/ControlSpeech/VccmDataset" ]; then
    mv lib/ControlSpeech/VccmDataset ./VccmDataset
fi

# Install gdown
pip install gdown

cd VccmDataset

# Download emotional datasets from Google Drive
echo "[2/6] Downloading emotional datasets from Google Drive..."
if [ ! -f "TextrolSpeech_data.tar.gz" ]; then
    echo "  Downloading TextrolSpeech..."
    gdown --fuzzy https://drive.google.com/file/d/1kNjYBqv_DohG8N3wF-J7kCSBmLxvs77N/view?usp=sharing
fi

# ESD (Emotional Speech Dataset) - this is included in TextrolSpeech_data.tar.gz
# CREMA-D is optional - smaller dataset
if [ ! -f "CREMA-D.zip" ] && [ ! -f "CREMA-D.tar.gz" ]; then
    echo "  Downloading CREMA-D (optional emotional dataset)..."
    gdown --fuzzy https://drive.google.com/file/d/1W9DuRsQuP3tfWwxFo0Dx8-Rg-XbGCIzH/view?usp=sharing || true
    if [ -f "CREMA-D.zip" ]; then
        unzip CREMA-D.zip -d temp
        tar -czf CREMA-D.tar.gz -C temp/CREMA-D . && rm -rf temp CREMA-D.zip
    fi
fi

# SKIP LibriTTS - saves ~75GB and ~30 min download time
echo "[3/6] SKIPPING LibriTTS download (using emotional data only)"

# Extract emotional datasets
echo "[4/6] Extracting emotional audio files..."
mkdir -p audio_extracted

echo "  Extracting TextrolSpeech (ESD + other emotional)..."
tar -xzf TextrolSpeech_data.tar.gz -C audio_extracted/

if [ -f "CREMA-D.tar.gz" ]; then
    echo "  Extracting CREMA-D..."
    mkdir -p audio_extracted/CREMA
    tar -xzf CREMA-D.tar.gz -C audio_extracted/CREMA/
fi

# Create transcripts and pair with audio
echo "[5/6] Creating and pairing transcripts with audio files..."
cd ..  # Back to project root

python3 << 'PYTHON_SCRIPT'
import csv
from pathlib import Path
from tqdm import tqdm

audio_root = Path("VccmDataset/audio_extracted")
csv_path = Path("VccmDataset/controlspeech_train.csv")

print("Building wav file index...")
wav_index = {}
for wav_path in tqdm(list(audio_root.rglob("*.wav")), desc="Indexing wavs"):
    wav_index[wav_path.stem] = wav_path

print(f"Indexed {len(wav_index)} wav files")

print("Creating and placing transcripts...")
with open(csv_path, 'r', encoding='utf-8') as f:
    rows = list(csv.DictReader(f))

# Count emotional vs neutral samples
emotional_count = 0
neutral_count = 0
matched = 0
unmatched = 0

for row in tqdm(rows, desc="Processing"):
    item_name = row['item_name']
    text = row['txt']
    emotion = row.get('emotion', 'nan')
    
    # Count by emotion
    if emotion == 'nan' or emotion == '':
        neutral_count += 1
        continue  # Skip neutral (LibriTTS) samples
    else:
        emotional_count += 1
    
    # Try direct match first
    if item_name in wav_index:
        txt_path = wav_index[item_name].with_suffix(".txt")
        if not txt_path.exists():
            txt_path.write_text(text)
        matched += 1
        continue
    
    # Try extracting last part after dash (emotional datasets)
    parts = item_name.rsplit("-", 1)
    if len(parts) == 2:
        wav_basename = parts[1]
        if wav_basename in wav_index:
            txt_path = wav_index[wav_basename].with_suffix(".txt")
            if not txt_path.exists():
                txt_path.write_text(text)
            matched += 1
            continue
    
    unmatched += 1

print(f"\n=== Summary ===")
print(f"Emotional samples in CSV: {emotional_count}")
print(f"Neutral samples in CSV (skipped): {neutral_count}")
print(f"Matched audio files: {matched}")
print(f"Unmatched: {unmatched}")
PYTHON_SCRIPT

cd VccmDataset

echo "[6/6] Creating directories for MFA outputs..."
mkdir -p mfa_outputs

echo ""
echo "=========================================="
echo "Setup Complete! (Emotional Data Only)"
echo "=========================================="
echo ""
echo "Samples available: ~42K emotional (ESD, TextrolSpeech, CREMA-D)"
echo "Skipped: ~247K neutral LibriTTS samples"
echo ""
echo "Next steps:"
echo "1. Run MFA alignment (if not done):"
echo "   mfa align VccmDataset/audio_extracted english_mfa english_mfa VccmDataset/mfa_outputs"
echo ""
echo "2. Run preprocessing with FIXED style extraction:"
echo "   python -m data_utils.preprocess_parallel --config config.yaml"
echo ""
echo "3. Train:"
echo "   python train.py --config config.yaml"
echo "=========================================="




