#!/usr/bin/env python3
"""
Run one audio file through the codec: compress it, reconstruct it, measure it.

  python scripts/infer_offline.py --input speech.wav
  python scripts/infer_offline.py                      # a LibriSpeech test-clean file

Results go to inference_runs/<timestamp>/ (or --output):
  source.wav           the input as the codec sees it, 16 kHz mono
  compressed.nacodec   the compressed file
  reconstructed.wav    decoded from compressed.nacodec
  metrics.json         bitrate, PESQ-WB, STOI
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import soundfile as sf
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.bitstream import SAMPLE_RATE, Bitstream, decode, encode, load_audio
from src.codec_utils import (compute_metrics, find_checkpoint, load_model,
                             use_blockwise_attention)
from src.paths import get_dataset_paths


def default_input() -> Path:
    test_clean = get_dataset_paths()['test_clean']
    found = min(test_clean.rglob('*.flac'), default=None)
    if found is None:
        raise FileNotFoundError(f'no audio in {test_clean}; pass a file with --input')
    return found


def measure(audio, reconstructed):
    """(PESQ-WB, STOI), or None where a score cannot be computed."""
    try:
        return compute_metrics(audio, reconstructed, SAMPLE_RATE)
    except Exception as e:      # the metrics reject silent or very short audio
        print(f'quality not measured: {e}', file=sys.stderr)
        return None, None


def run(args):
    source = args.input or default_input()
    checkpoint = args.checkpoint or find_checkpoint(PROJECT_ROOT)
    audio = load_audio(source)
    model, meta = load_model(checkpoint, args.device)
    use_blockwise_attention(model)
    stream = encode(model, audio, args.device, args.chunk_sec)

    out = args.output or (PROJECT_ROOT / 'inference_runs'
                          / datetime.now().strftime('%Y-%m-%d_%H-%M-%S'))
    out.mkdir(parents=True, exist_ok=True)
    compressed = out / 'compressed.nacodec'

    stream.write(compressed)
    stream = Bitstream.read(compressed)     # decode from the file, not from memory
    reconstructed = decode(model, stream, args.device)

    sf.write(out / 'source.wav', audio, SAMPLE_RATE)
    sf.write(out / 'reconstructed.wav', reconstructed, SAMPLE_RATE)

    pesq, stoi = measure(audio, reconstructed)
    size, pcm_size = compressed.stat().st_size, 2 * len(audio)
    metrics = {
        'input': str(source),
        'checkpoint': str(checkpoint),
        'phase': meta.get('phase'),
        'duration_s': round(stream.duration, 3),
        'chunk_sec': args.chunk_sec,
        'bitrate_kbps': round(stream.kbps, 3),
        'pesq_wb': None if pesq is None else round(pesq, 4),
        'stoi': None if stoi is None else round(stoi, 4),
        'compressed_bytes': size,
        'pcm_bytes': pcm_size,
    }
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n', encoding='utf-8')

    def score(value):
        return 'n/a' if value is None else f'{value:.3f}'

    print(f'input        {source}  ({stream.duration:.2f} s)')
    print(f'checkpoint   {checkpoint}  (phase {meta.get("phase", "unknown")})')
    print(f'bitrate      {stream.kbps:.2f} kbps')
    print(f'file size    {size / 1024:.1f} KB  ({pcm_size / size:.0f}x smaller than 16-bit PCM)')
    print(f'PESQ-WB      {score(pesq)}')
    print(f'STOI         {score(stoi)}')
    print(f'output       {out}')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input', type=Path, help='audio file (default: a test-clean file)')
    p.add_argument('--checkpoint', type=Path, help='checkpoint file (default: Phase G)')
    p.add_argument('--output', type=Path, help='output folder')
    p.add_argument('--chunk-sec', type=float, default=5.0,
                   help='seconds coded at a time (default: 5, as in the evaluation)')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    try:
        run(args)
    except (OSError, ValueError, sf.LibsndfileError) as e:
        p.exit(1, f'error: {e}\n')


if __name__ == '__main__':
    main()
