"""
Shared engine for the evaluation commands:

  scripts/evaluate.py                 main results
  scripts/eval_dimension_ablation.py  latent width (16 / 32 / 64 dims)
  scripts/eval_nc_ablation.py         causal vs non-causal

Each command declares a Suite (its models, defaults and paired comparisons) and
calls run_suite(). Everything requested is verified before any evaluation starts,
so a missing file is reported immediately instead of being skipped.
"""

import argparse
import csv
import re
import sys
import types
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from src.codec_utils import (PESQ_OK, STOI_OK, compute_metrics, encode_decode,
                             load_model)
from src.model import CausalAttention
from src.model_noncausal import NonCausalAttention
from src.paths import get_checkpoint_paths, get_dataset_paths

try:
    from scipy.stats import wilcoxon as _wilcoxon
    SCIPY_OK = True
except ImportError:
    SCIPY_OK = False

SAMPLE_RATE = 16_000
FULL_SPEAKERS = 40
QUICK_SPEAKERS = 5


# ── suite definition ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Model:
    """One evaluable checkpoint, with the properties its file must have."""
    name: str
    folder: str
    description: str
    dim: int = 32
    fixed_window: bool = False
    non_causal: bool = False


@dataclass(frozen=True)
class Suite:
    title: str
    slug: str
    models: tuple
    default: tuple      # model names evaluated when --checkpoints is omitted
    contrasts: tuple    # (name_a, name_b, what the comparison shows)
    download: str = 'main'  # --set of download_checkpoints.py holding these models
    elsewhere: tuple = ()   # (regex on the normalised name, script to use instead)


def _normalise(name: str) -> str:
    return re.sub(r'[\s_-]', '', name).upper()


def select_models(suite: Suite, requested):
    """Resolve a comma-separated string (or None for the default) to Models."""
    by_key = {_normalise(m.name): m for m in suite.models}
    names = requested.split(',') if requested is not None else suite.default
    selected, errors = [], []
    for raw in names:
        key = _normalise(raw)
        if not key:
            continue
        model = by_key.get(key)
        if model is None:
            hint = next((f' (use {script})' for pattern, script in suite.elsewhere
                         if re.fullmatch(pattern, key)), '')
            errors.append(f"unknown checkpoint '{raw.strip()}'{hint}")
        elif model not in selected:
            selected.append(model)
    if not selected and not errors:
        errors.append('no checkpoints given')
    if errors:
        errors.append('available: ' + ', '.join(m.name for m in suite.models))
    return selected, errors


# ── statistics and data ───────────────────────────────────────────────────────

def bootstrap_ci(values, n_boot=10_000, ci=95, rng=None):
    """Bootstrap CI on the mean. Returns (mean, lo, hi). Skips None entries."""
    if rng is None:
        rng = np.random.default_rng(42)
    vals = np.array([v for v in values if v is not None], dtype=float)
    if len(vals) == 0:
        return float('nan'), float('nan'), float('nan')
    boots = rng.choice(vals, size=(n_boot, len(vals)), replace=True).mean(axis=1)
    alpha = (100.0 - ci) / 2.0
    lo, hi = np.percentile(boots, [alpha, 100.0 - alpha])
    return float(vals.mean()), float(lo), float(hi)


def wilcoxon_test(a_vals, b_vals):
    """
    Paired Wilcoxon signed-rank test on matched lists. Returns (stat, p).
    Skips pairs where either value is None.
    """
    if not SCIPY_OK:
        return None, None
    pairs = [(a, b) for a, b in zip(a_vals, b_vals)
             if a is not None and b is not None]
    if len(pairs) < 5:
        return None, None
    a_arr = np.array([p[0] for p in pairs])
    b_arr = np.array([p[1] for p in pairs])
    if np.all(a_arr == b_arr):
        return 0.0, 1.0
    stat, p = _wilcoxon(a_arr, b_arr, alternative='two-sided')
    return float(stat), float(p)


def sig_stars(p):
    if p is None:
        return 'n/a'
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'


def collect_speakers(test_clean_path: Path, n: int, clip_sec: int, sr: int):
    """
    Return list of (speaker_id, audio_array) for the first `n` speakers
    found under test_clean_path, sorted numerically by speaker ID.
    One utterance per speaker (first .flac file found).
    """
    by_speaker = {}
    for f in sorted(test_clean_path.rglob('*.flac')):
        spk = f.parts[-3]
        if spk not in by_speaker:
            by_speaker[spk] = f
    # Sort numerically where possible, else lexicographically
    def spk_key(s):
        try:
            return (0, int(s))
        except ValueError:
            return (1, s)
    sorted_ids = sorted(by_speaker, key=spk_key)[:n]
    speakers = []
    for spk in sorted_ids:
        audio, file_sr = sf.read(by_speaker[spk])
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if file_sr != sr:
            n_samples = int(len(audio) * sr / file_sr)
            audio = np.interp(
                np.linspace(0, len(audio), n_samples),
                np.arange(len(audio)), audio
            )
        audio = np.clip(audio[:clip_sec * sr], -1.0, 1.0).astype(np.float32)
        speakers.append((spk, audio))
    return speakers


# ── verification ──────────────────────────────────────────────────────────────

def check_checkpoint(path: Path, model: Model):
    """Return a problem description, or None if the file is the expected model."""
    if not path.is_file():
        return 'not found'
    try:
        ckpt = torch.load(path, map_location='cpu')
    except Exception as e:
        return f'cannot be read ({type(e).__name__}) - incomplete download?'
    if not isinstance(ckpt, dict) or 'model_state_dict' not in ckpt:
        return 'is not a checkpoint of this project'
    found = {
        'latent width': ckpt.get('bottleneck_dim', 32),
        'non-causal': bool(ckpt.get('non_causal', False)),
    }
    expected = {'latent width': model.dim, 'non-causal': model.non_causal}
    # The attention-window flag has no meaning for the bidirectional model.
    if not model.non_causal:
        found['corrected attention window'] = bool(ckpt.get('fixed_window_mask', False))
        expected['corrected attention window'] = model.fixed_window
    wrong = [f'{k} is {found[k]}, expected {expected[k]}'
             for k in expected if found[k] != expected[k]]
    return 'is the wrong model: ' + '; '.join(wrong) if wrong else None


def verify(suite: Suite, models, ckpt_root: Path, test_clean: Path, n_speakers: int,
           clip_sec: int, use_pesq: bool):
    """Check every prerequisite, print the outcome, return (speakers, all_ok)."""
    print('Checking requirements')
    ok = True

    def line(passed, label, note=''):
        nonlocal ok
        ok = ok and passed
        print(f"  {'ok     ' if passed else 'PROBLEM'}  {label:<12} {note}")

    bad_checkpoint = False
    for m in models:
        path = ckpt_root / m.folder / 'best.pt'
        problem = check_checkpoint(path, m)
        bad_checkpoint = bad_checkpoint or problem is not None
        line(problem is None, m.name, f'{path}' + (f'  <- {problem}' if problem else ''))

    speakers = []
    if test_clean.is_dir():
        speakers = collect_speakers(test_clean, n_speakers, clip_sec, SAMPLE_RATE)
    enough = len(speakers) == n_speakers
    line(enough, 'test-clean', f'{test_clean}  ({len(speakers)} of {n_speakers} speakers)')

    line(STOI_OK, 'pystoi')
    line(SCIPY_OK, 'scipy')
    if use_pesq:
        line(PESQ_OK, 'pesq')

    if not ok:
        print('\nNothing was evaluated. To fix:')
        if bad_checkpoint:
            print(f'  - python scripts/download_checkpoints.py --set {suite.download}\n'
                  '    or pass --checkpoint-dir with the folder that holds the checkpoints.')
        if not enough:
            print('  - Get LibriSpeech test-clean (see "Dataset" in README.md), or pass\n'
                  '    --librispeech /path/to/LibriSpeech/test-clean')
        if not (STOI_OK and SCIPY_OK and (PESQ_OK or not use_pesq)):
            print('  - pip install -r requirements.txt')
        if use_pesq and not PESQ_OK:
            print('  - If pesq cannot be built on this machine, pass --no-pesq.')
    return speakers, ok


# ── evaluation and report ─────────────────────────────────────────────────────

def _blockwise_attention(self, x, block=256):
    """
    Inference-only equivalent of CausalAttention / NonCausalAttention.forward.

    A 5 s clip is 10,000 latent steps, so the full attention matrix needs over
    3 GB per layer. Computing it a block of rows at a time gives the same result
    in a small fraction of the memory.
    """
    batch, steps, _ = x.shape
    qkv = self.qkv(x).reshape(batch, steps, 3, self.n_heads, self.d_k)
    q, k, v = qkv.permute(2, 0, 3, 1, 4)
    causal = isinstance(self, CausalAttention)
    # Without fixed_window_mask the window has no effect (see CausalAttention).
    window = self.window_size if causal and self.fixed_window_mask else None
    pos = torch.arange(steps, device=x.device)
    out = []
    for start in range(0, steps, block):
        end = min(start + block, steps)
        first = max(0, start - window) if window is not None else 0
        last = end if causal else steps
        attn = torch.matmul(q[:, :, start:end],
                            k[:, :, first:last].transpose(-2, -1)).float() * self.scale
        if causal:
            age = pos[start:end, None] - pos[None, first:last]
            hidden = age < 0
            if window is not None:
                hidden = hidden | (age > window)
            attn = attn.masked_fill(hidden, -1e4)
        out.append(torch.matmul(torch.softmax(attn, dim=-1), v[:, :, first:last]))
    out = torch.cat(out, dim=2).transpose(1, 2).reshape(batch, steps, self.d_model)
    return self.out_proj(out)


def use_blockwise_attention(model):
    for module in model.modules():
        if isinstance(module, (CausalAttention, NonCausalAttention)):
            module.forward = types.MethodType(_blockwise_attention, module)
    return model


def evaluate_model(path: Path, speakers, device: str, clip_sec: int, use_pesq: bool):
    model, _ = load_model(path, device)
    use_blockwise_attention(model)
    rows = []
    for spk, audio in speakers:
        recon, kbps = encode_decode(model, audio, SAMPLE_RATE, device,
                                    chunk_sec=float(clip_sec))
        pesq_wb, stoi = compute_metrics(audio, recon, SAMPLE_RATE)
        rows.append({'speaker': spk, 'kbps': kbps,
                     'pesq_wb': pesq_wb if use_pesq else None, 'stoi': stoi})
    return rows


def _fmt_ci(triple):
    mean, lo, hi = triple
    return 'n/a' if np.isnan(mean) else f'{mean:.3f} [{lo:.3f}, {hi:.3f}]'


def _fmt_p(p):
    if p is None:
        return 'n/a'
    return f'{p:.4f}' if p >= 0.0001 else '<0.0001'


def build_report(suite: Suite, models, results, args, n_speakers: int) -> str:
    rule = '-' * 78
    lines = [
        suite.title,
        f"{datetime.now():%Y-%m-%d %H:%M}  |  {n_speakers} LibriSpeech test-clean speakers, "
        f"{args.clip_sec} s clips, 16 kHz mono  |  {args.device}",
        f'Mean [95% bootstrap CI], {args.n_boot:,} resamples, seed {args.seed}',
    ]
    if n_speakers != FULL_SPEAKERS or args.clip_sec != 5:
        lines.append('NOTE: reduced or altered protocol. The published results use '
                     f'{FULL_SPEAKERS} speakers and 5 s clips.')
    lines += ['', f"{'Model':<11}{'kbps':>6}   {'PESQ-WB':<24}{'STOI':<24}", rule]
    for m in models:
        rows = results[m.name]
        # A fresh generator per metric keeps a model's interval identical
        # whichever other models are evaluated alongside it.
        pesq, stoi = (bootstrap_ci([r[k] for r in rows], n_boot=args.n_boot,
                                   rng=np.random.default_rng(args.seed))
                      for k in ('pesq_wb', 'stoi'))
        kbps = np.mean([r['kbps'] for r in rows])
        lines.append(f'{m.name:<11}{kbps:>6.2f}   {_fmt_ci(pesq):<24}{_fmt_ci(stoi):<24}'.rstrip())

    pairs = [c for c in suite.contrasts if c[0] in results and c[1] in results]
    if pairs:
        lines += ['', 'Paired comparisons (Wilcoxon signed-rank, two-sided; '
                      'difference = first - second)',
                  '', f"{'Pair':<22}{'Metric':<10}{'Difference':>10}{'p':>10}  {'':<5}Tests", rule]
        for a, b, meaning in pairs:
            for key, label in (('pesq_wb', 'PESQ-WB'), ('stoi', 'STOI')):
                av = [r[key] for r in results[a]]
                bv = [r[key] for r in results[b]]
                diffs = [x - y for x, y in zip(av, bv) if x is not None and y is not None]
                if not diffs:
                    continue
                _, p = wilcoxon_test(av, bv)
                lines.append(f"{a + ' vs ' + b:<22}{label:<10}{np.mean(diffs):>+10.3f}"
                             f'{_fmt_p(p):>10}  {sig_stars(p):<5}{meaning}')
        lines += ['', '*** p<0.001   ** p<0.01   * p<0.05   ns not significant']

    lines += ['', 'Checkpoints evaluated']
    lines += [f'  {m.name:<11}{m.folder}/best.pt  ({m.description})' for m in models]
    return '\n'.join(lines) + '\n'


# ── command line ──────────────────────────────────────────────────────────────

def _positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError('must be at least 1')
    return value


def run_suite(suite: Suite, doc: str) -> int:
    p = argparse.ArgumentParser(description=doc,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoints', metavar='NAMES',
                   help='comma-separated names; case, "-" and "_" are ignored '
                        f"(default: {','.join(suite.default)})")
    p.add_argument('--list', action='store_true', help='list available names and exit')
    p.add_argument('--check', action='store_true',
                   help='only verify that everything needed is present')
    p.add_argument('--quick', action='store_true',
                   help=f'use {QUICK_SPEAKERS} speakers instead of {FULL_SPEAKERS}')
    p.add_argument('--n-speakers', type=_positive_int, default=None,
                   help=f'number of speakers (default: {FULL_SPEAKERS})')
    p.add_argument('--clip-sec', type=_positive_int, default=5,
                   help='seconds of audio per speaker (default: 5)')
    p.add_argument('--checkpoint-dir', type=Path, default=None,
                   help='folder holding <name>/best.pt (default: checkpoints_active/)')
    p.add_argument('--librispeech', type=Path, default=None,
                   help='LibriSpeech test-clean folder (default: from config/paths.yaml)')
    p.add_argument('--no-pesq', action='store_true', help='report STOI and bitrate only')
    p.add_argument('--device', default='cpu', help='torch device (default: cpu)')
    p.add_argument('--n-boot', type=_positive_int, default=10_000,
                   help='bootstrap resamples (default: 10000)')
    p.add_argument('--seed', type=int, default=42, help='bootstrap seed (default: 42)')
    p.add_argument('--output', type=Path, default=None,
                   help='output folder (default: comparisons/<timestamp>_<name>/)')
    args = p.parse_args()

    if args.list:
        for m in suite.models:
            mark = '*' if m.name in suite.default else ' '
            print(f'{mark} {m.name:<11}{m.folder:<30}{m.description}')
        print('\n* evaluated by default')
        return 0

    models, errors = select_models(suite, args.checkpoints)
    if errors:
        p.error('\n  '.join(errors))

    ckpt_root = args.checkpoint_dir or get_checkpoint_paths()['root']
    test_clean = args.librispeech or get_dataset_paths()['test_clean']
    n_speakers = args.n_speakers or (QUICK_SPEAKERS if args.quick else FULL_SPEAKERS)
    use_pesq = not args.no_pesq

    speakers, ok = verify(suite, models, ckpt_root, test_clean, n_speakers,
                          args.clip_sec, use_pesq)
    if not ok:
        return 1
    if args.check:
        print('\nEverything needed is present.')
        return 0

    print()
    results = {}
    for i, m in enumerate(models, 1):
        print(f'[{i}/{len(models)}] evaluating {m.name} ...', flush=True)
        results[m.name] = evaluate_model(ckpt_root / m.folder / 'best.pt', speakers,
                                         args.device, args.clip_sec, use_pesq)

    report = build_report(suite, models, results, args, len(speakers))
    print('\n' + report)

    root = Path(__file__).resolve().parents[1]
    out = args.output or root / 'comparisons' / f'{datetime.now():%Y-%m-%d_%H%M%S}_{suite.slug}'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'report.txt').write_text(report, encoding='utf-8')
    with open(out / 'metrics.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['model', 'speaker', 'kbps', 'pesq_wb', 'stoi'])
        w.writeheader()
        for name, rows in results.items():
            w.writerows({'model': name, **r} for r in rows)
    print(f'Saved report.txt and metrics.csv (per speaker) to {out}')
    return 0


def main(suite: Suite, doc: str):
    sys.exit(run_suite(suite, doc))
