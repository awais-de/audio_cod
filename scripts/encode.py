#!/usr/bin/env python3
"""
Encoder: audio file -> compressed .nacodec file (format: src/bitstream.py).

  python scripts/encode.py input.wav compressed.nacodec
  python scripts/encode.py input.flac compressed.nacodec --chunk-sec 5
"""

import argparse
import sys
from pathlib import Path

import soundfile as sf
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.bitstream import encode, load_audio
from src.codec_utils import find_checkpoint, load_model, use_blockwise_attention


def run(args):
    audio = load_audio(args.input)
    checkpoint = args.checkpoint or find_checkpoint(PROJECT_ROOT)
    model, meta = load_model(checkpoint, args.device)
    use_blockwise_attention(model)

    stream = encode(model, audio, args.device, args.chunk_sec)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stream.write(args.output)

    size, pcm_size = args.output.stat().st_size, 2 * len(audio)
    print(f'checkpoint   {checkpoint}  (phase {meta.get("phase", "unknown")})')
    print(f'input        {args.input}  ({stream.duration:.2f} s, {len(stream.chunks)} chunks)')
    print(f'bitrate      {stream.kbps:.2f} kbps')
    print(f'file size    {size / 1024:.1f} KB  ({pcm_size / size:.0f}x smaller than 16-bit PCM)')
    print(f'output       {args.output}')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('input', type=Path, help='audio file')
    p.add_argument('output', type=Path, help='compressed file to write (.nacodec)')
    p.add_argument('--checkpoint', type=Path, help='checkpoint file (default: Phase G)')
    p.add_argument('--chunk-sec', type=float, default=1.0,
                   help='seconds coded at a time (default: 1)')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    try:
        run(args)
    except (OSError, ValueError, sf.LibsndfileError) as e:
        p.exit(1, f'error: {e}\n')


if __name__ == '__main__':
    main()
