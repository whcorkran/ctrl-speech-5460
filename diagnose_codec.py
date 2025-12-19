"""
Diagnostic: Decode ground truth codec tokens to verify FACodec is working.
If this produces bad audio, there's a codec/decoding bug.
If this produces good audio, the model just needs more training.
"""
import torch
import numpy as np
import soundfile as sf
from pathlib import Path

# FACodec imports  
from lib.naturalspeech3_facodec.ns3_codec import FACodecEncoderV2, FACodecDecoderV2
from huggingface_hub import hf_hub_download

SAMPLE_RATE = 16000

def load_facodec(device="cuda"):
    """Load FACodec encoder and decoder"""
    print("Loading FACodec...")
    
    # Download weights
    enc_path = hf_hub_download(
        repo_id="amphion/naturalspeech3_facodec",
        filename="ns3_facodec_encoder.bin"
    )
    dec_path = hf_hub_download(
        repo_id="amphion/naturalspeech3_facodec",
        filename="ns3_facodec_decoder.bin"
    )
    
    encoder = FACodecEncoderV2(
        ngf=32,
        up_ratios=[2, 4, 5, 5],
        out_channels=256,
    )
    decoder = FACodecDecoderV2(
        in_channels=256,
        upsample_initial_channel=1024,
        up_ratios=[5, 4, 4, 2],
        num_quantizers=6,
        codebook_size=1024,
        codebook_dim=256,
    )
    
    encoder.load_state_dict(torch.load(enc_path, map_location="cpu", weights_only=True))
    decoder.load_state_dict(torch.load(dec_path, map_location="cpu", weights_only=True))
    
    encoder = encoder.to(device).eval()
    decoder = decoder.to(device).eval()
    print("✓ FACodec loaded")
    return encoder, decoder


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Find a codec file
    tensor_dir = Path("processed_data/tensors")
    codec_files = list(tensor_dir.glob("*_codec.pt"))
    print(f"Found {len(codec_files)} codec files")
    
    # Load first sample
    codec_path = codec_files[0]
    sample_id = codec_path.stem.replace("_codec", "")
    print(f"\nSample: {sample_id}")
    
    # Load codec tokens - shape is (T, Q)
    codec_tokens = torch.load(codec_path, map_location="cpu", weights_only=True)
    print(f"Codec shape: {codec_tokens.shape} (T, Q)")
    print(f"Token range: {codec_tokens.min().item()} - {codec_tokens.max().item()}")
    
    # Transpose to (Q, T) for FACodec
    codec_tokens = codec_tokens.T  # Now (Q, T) = (6, T)
    Q, T = codec_tokens.shape
    print(f"After transpose: ({Q}, {T})")
    
    # Load FACodec
    encoder, decoder = load_facodec(device)
    
    # Decode ground truth tokens
    print("\nDecoding ground truth tokens...")
    codec_tokens = codec_tokens.to(device)
    
    with torch.no_grad():
        # FACodec decoder expects list of (B, 1, T) tensors per quantizer
        vq_emb_list = []
        for q in range(Q):
            indices = codec_tokens[q:q+1, :].unsqueeze(0)  # (1, 1, T)
            # Get embeddings from codebook
            emb = decoder.quantizer.vq_layers[q].codebook.dequantize(indices.squeeze(0))  # (1, T, D)
            emb = emb.permute(0, 2, 1)  # (1, D, T)
            vq_emb_list.append(emb)
        
        # Sum embeddings from all quantizers
        vq_emb = torch.cat(vq_emb_list, dim=0).sum(dim=0, keepdim=True)  # (1, D, T)
        
        # Decode to audio
        audio = decoder.decoder(vq_emb)  # (1, 1, samples)
        audio = audio.squeeze().cpu().numpy()
    
    # Save reconstructed audio
    output_path = "outputs2/diagnostic_ground_truth_decoded.wav"
    sf.write(output_path, audio, SAMPLE_RATE)
    print(f"✓ Saved reconstructed ground truth to: {output_path}")
    print(f"  Duration: {len(audio)/SAMPLE_RATE:.2f}s")
    
    # Now let's also do a round-trip test with a real audio file
    print("\n" + "="*60)
    print("Round-trip test: audio → encode → decode → audio")
    print("="*60)
    
    # Use a reference audio
    ref_audio_path = "lib/naturalspeech3_facodec/audio/1.wav"
    import torchaudio
    waveform, sr = torchaudio.load(ref_audio_path)
    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
    
    # Make mono if needed
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    
    waveform = waveform.unsqueeze(0).to(device)  # (1, 1, samples)
    print(f"Input audio shape: {waveform.shape}")
    
    with torch.no_grad():
        # Encode
        enc_out = encoder(waveform)
        print(f"Encoder output: {enc_out.shape}")
        
        # Quantize
        vq_out, _, _, _, spk_emb = decoder.quantizer(enc_out, waveform.shape[2])
        
        # Get token indices for each quantizer
        tokens_list = []
        for q, vq_layer in enumerate(decoder.quantizer.vq_layers):
            # Get indices from the quantizer
            idx = vq_layer.codebook.quantize(vq_out)
            tokens_list.append(idx)
        
        # Decode from vq_out (not tokens, to avoid double quantization)
        recon = decoder.decoder(vq_out)
        recon_audio = recon.squeeze().cpu().numpy()
    
    output_path2 = "outputs2/diagnostic_roundtrip.wav"
    sf.write(output_path2, recon_audio, SAMPLE_RATE)
    print(f"✓ Saved round-trip audio to: {output_path2}")
    print(f"  Duration: {len(recon_audio)/SAMPLE_RATE:.2f}s")
    
    print("\n" + "="*60)
    print("DIAGNOSTIC SUMMARY")
    print("="*60)
    print("1. diagnostic_ground_truth_decoded.wav - Decoded from preprocessed tokens")
    print("2. diagnostic_roundtrip.wav - Fresh encode→decode of reference audio")
    print("\nIf #2 sounds good but #1 sounds bad → Preprocessing issue")
    print("If both sound bad → FACodec decoding issue")
    print("If both sound good → Model just needs more training")


if __name__ == "__main__":
    main()
