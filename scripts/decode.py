#!/usr/bin/env python3
"""
Decoder: compressed .nacodec file -> audio file. Needs only the compressed file.

  python scripts/decode.py compressed.nacodec reconstructed.wav

Use the same checkpoint for encoding and decoding.
"""

import argparse
import sys
from pathlib import Path

import soundfile as sf
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.bitstream import Bitstream, decode
from src.codec_utils import find_checkpoint, load_model, use_blockwise_attention


def run(args):
    stream = Bitstream.read(args.input)
    checkpoint = args.checkpoint or find_checkpoint(PROJECT_ROOT)
    model, meta = load_model(checkpoint, args.device)
    use_blockwise_attention(model)

    audio = decode(model, stream, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, audio, stream.sample_rate)

    print(f'checkpoint   {checkpoint}  (phase {meta.get("phase", "unknown")})')
    print(f'input        {args.input}  ({stream.duration:.2f} s, {len(stream.chunks)} chunks)')
    print(f'bitrate      {stream.kbps:.2f} kbps')
    print(f'output       {args.output}')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('input', type=Path, help='compressed file (.nacodec)')
    p.add_argument('output', type=Path, help='audio file to write (.wav)')
    p.add_argument('--checkpoint', type=Path, help='checkpoint file (default: Phase G)')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    try:
        run(args)
    except (OSError, ValueError, sf.LibsndfileError) as e:
        p.exit(1, f'error: {e}\n')


if __name__ == '__main__':
    main()
