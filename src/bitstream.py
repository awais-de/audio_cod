"""
The .nacodec bitstream: encode audio to it, decode audio from it.

Shared by scripts/infer_offline.py, scripts/encode.py and scripts/decode.py.

File layout (big-endian):
  Header, 28 bytes
    magic          8 bytes  "NACODEC1"
    sample_rate    uint32
    n_samples      uint32   original length
    chunk_samples  uint32   samples per chunk
    n_chunks       uint32
  Per chunk
    z_min, z_max   float32  range used to scale the quantiser
    n_dims         uint8    number of latent dimensions that follow
    shape          uint32 x n_dims  (frames, latent width)
    length         uint32
    data           zlib-compressed 3-bit symbols
"""

import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000
NUM_LEVELS = 8          # 3 bits
FRAME_SAMPLES = 160     # audio covered by one latent frame (10 ms)

_MAGIC = b'NACODEC1'
_HEADER = struct.Struct('!8sIIII')
_CHUNK = struct.Struct('!ffB')
_UINT = struct.Struct('!I')


@dataclass
class Chunk:
    z_min: float
    z_max: float
    shape: tuple
    data: bytes


@dataclass
class Bitstream:
    sample_rate: int
    n_samples: int
    chunk_samples: int
    chunks: list = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.n_samples / self.sample_rate

    @property
    def kbps(self) -> float:
        """Bitrate of the compressed latents, without headers."""
        return sum(len(c.data) for c in self.chunks) * 8 / self.duration / 1000

    def write(self, path: Path):
        with open(path, 'wb') as f:
            f.write(_HEADER.pack(_MAGIC, self.sample_rate, self.n_samples,
                                 self.chunk_samples, len(self.chunks)))
            for c in self.chunks:
                f.write(_CHUNK.pack(c.z_min, c.z_max, len(c.shape)))
                for size in c.shape:
                    f.write(_UINT.pack(size))
                f.write(_UINT.pack(len(c.data)))
                f.write(c.data)

    @classmethod
    def read(cls, path: Path) -> 'Bitstream':
        with open(path, 'rb') as f:
            def take(n):
                data = f.read(n)
                if len(data) != n:
                    raise ValueError(f'{path} is incomplete')
                return data

            header = f.read(_HEADER.size)
            if len(header) != _HEADER.size or not header.startswith(_MAGIC):
                raise ValueError(f'{path} is not a .nacodec file')
            _, sample_rate, n_samples, chunk_samples, n_chunks = _HEADER.unpack(header)
            stream = cls(sample_rate, n_samples, chunk_samples)
            for _ in range(n_chunks):
                z_min, z_max, n_dims = _CHUNK.unpack(take(_CHUNK.size))
                shape = tuple(_UINT.unpack(take(4))[0] for _ in range(n_dims))
                data = take(_UINT.unpack(take(4))[0])
                stream.chunks.append(Chunk(z_min, z_max, shape, data))
        return stream


def load_audio(path: Path) -> np.ndarray:
    """Read an audio file as 16 kHz mono float32 in [-1, 1]."""
    if not Path(path).is_file():
        raise FileNotFoundError(f'{path} not found')
    audio, rate = sf.read(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        audio = resample_poly(audio, SAMPLE_RATE, rate)
    if len(audio) == 0:
        raise ValueError(f'{path} contains no audio')
    return np.clip(audio, -1.0, 1.0).astype(np.float32)


def _scale(z_min: float, z_max: float) -> float:
    return (z_max - z_min) / (NUM_LEVELS - 1) + 1e-8


@torch.no_grad()
def encode(model, audio: np.ndarray, device, chunk_sec: float) -> Bitstream:
    chunk_samples = int(chunk_sec * SAMPLE_RATE)
    if chunk_samples < FRAME_SAMPLES:
        raise ValueError(f'chunks must be at least {FRAME_SAMPLES / SAMPLE_RATE} s long')
    stream = Bitstream(SAMPLE_RATE, len(audio), chunk_samples)
    # The model returns one frame less than it is given. Each chunk is therefore
    # rounded up to whole frames and read one frame (10 ms) into the next chunk;
    # otherwise every chunk would come back 10 ms short and the output would
    # drift out of sync with the input.
    padded = np.pad(audio, (0, 2 * FRAME_SAMPLES))
    for start in range(0, len(audio), chunk_samples):
        length = min(chunk_samples, len(audio) - start)
        frames = -(-length // FRAME_SAMPLES) + 1
        x = torch.from_numpy(padded[start:start + frames * FRAME_SAMPLES])
        z = model.encode(x[None, None].to(device))[0].cpu().numpy()
        z_min, z_max = float(z.min()), float(z.max())
        q = np.round((z - z_min) / _scale(z_min, z_max))
        q = np.clip(q, 0, NUM_LEVELS - 1).astype(np.uint8)
        stream.chunks.append(Chunk(z_min, z_max, q.shape, zlib.compress(q.tobytes(), level=9)))
    return stream


@torch.no_grad()
def decode(model, stream: Bitstream, device) -> np.ndarray:
    audio = np.zeros(stream.n_samples, dtype=np.float32)
    for i, c in enumerate(stream.chunks):
        q = np.frombuffer(zlib.decompress(c.data), dtype=np.uint8).reshape(c.shape)
        z = q.astype(np.float32) * _scale(c.z_min, c.z_max) + np.float32(c.z_min)
        y = model.decode(torch.from_numpy(z.astype(np.float32))[None].to(device))
        # Every chunk goes to its own position, so chunks can never shift each other.
        start = i * stream.chunk_samples
        target = audio[start:start + stream.chunk_samples]
        y = y.flatten().cpu().numpy()[:len(target)]
        target[:len(y)] = y
    return audio
