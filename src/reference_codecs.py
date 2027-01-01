"""
AAC and EnCodec, for comparison with EntroCodec.

Both take and return 16 kHz mono audio of unchanged length.

  AAC      FFmpeg's AAC-LC encoder, through PyAV
  EnCodec  Meta's 24 kHz model with residual vector quantization (pip install encodec)
"""

import tempfile
from pathlib import Path

import av
import numpy as np
import torch
import torchaudio

ENCODEC_RATE = 24_000


def _match_length(decoded, n):
    decoded = decoded[:n]
    return np.pad(decoded, (0, n - len(decoded))).astype(np.float32)


def aac(audio, sr, target_kbps=10):
    """
    Returns (decoded, kbps of the .m4a file, kbps of the audio data in it).

    AAC-LC cannot go as low as 10 kbps at 16 kHz mono, so the achieved bitrate
    is higher than the requested one.
    """
    duration = len(audio) / sr
    with tempfile.NamedTemporaryFile(suffix='.m4a', delete=False) as tmp:
        path = Path(tmp.name)
    try:
        payload = 0
        with av.open(str(path), 'w') as container:
            stream = container.add_stream('aac', rate=sr)
            stream.bit_rate = target_kbps * 1000

            def write(frame):
                nonlocal payload
                for packet in stream.encode(frame):
                    payload += packet.size
                    container.mux(packet)

            for start in range(0, len(audio), 1024):
                chunk = audio[start:start + 1024].astype(np.float32)
                chunk = np.pad(chunk, (0, 1024 - len(chunk)))
                frame = av.AudioFrame.from_ndarray(chunk[np.newaxis, :], format='fltp',
                                                   layout='mono')
                frame.sample_rate = sr
                frame.pts = start
                write(frame)
            write(None)
        with av.open(str(path)) as container:
            # Channel 0: the decoder may return stereo for mono input
            frames = [f.to_ndarray()[0] for f in container.decode(audio=0)]
        file_bytes = path.stat().st_size
    finally:
        path.unlink(missing_ok=True)
    decoded = np.concatenate(frames) if frames else np.zeros(0, np.float32)
    return (_match_length(decoded, len(audio)), file_bytes * 8 / duration / 1000,
            payload * 8 / duration / 1000)


def aac_encode_decode(audio, sr, target_kbps=10):
    """Returns (decoded, kbps of the .m4a file)."""
    decoded, file_kbps, _ = aac(audio, sr, target_kbps)
    return decoded, file_kbps


class Encodec:
    """EnCodec 24 kHz. Weights are downloaded on first use and cached by PyTorch."""

    def __init__(self, device='cpu'):
        try:
            from encodec import EncodecModel
        except ImportError:
            raise ValueError('EnCodec is not installed; run: pip install encodec') from None
        from src.certificates import ensure_certificates
        ensure_certificates()
        self.device = torch.device(device)
        self.model = EncodecModel.encodec_model_24khz().to(self.device).eval()

    def __call__(self, audio, sr, kbps):
        """Returns (decoded, achieved kbps)."""
        self.model.set_target_bandwidth(kbps)
        x = torch.from_numpy(np.asarray(audio, np.float32))[None]
        x = torchaudio.functional.resample(x, sr, ENCODEC_RATE)[None].to(self.device)
        # PyTorch's oneDNN backend can fail on EnCodec's LSTM on CPU
        with torch.no_grad(), torch.backends.mkldnn.flags(enabled=False):
            frames = self.model.encode(x)
            y = self.model.decode(frames)
        bits = (sum(codes.numel() for codes, _ in frames)
                * float(np.log2(self.model.quantizer.bins)))
        y = torchaudio.functional.resample(y[0].cpu(), ENCODEC_RATE, sr)[0].numpy()
        return _match_length(y, len(audio)), bits / (len(audio) / sr) / 1000
