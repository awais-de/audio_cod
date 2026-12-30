#!/usr/bin/env python3
"""
Evaluate the main EntroCodec models: bitrate, PESQ-WB and STOI with 95% CIs.

Verifies that the requested checkpoints, the dataset and the metric packages are
present, then evaluates. Nothing runs if anything is missing.

  python scripts/evaluate.py                          # all main results
  python scripts/evaluate.py --checkpoints G          # one model
  python scripts/evaluate.py --checkpoints D,D-VAE    # adds the paired test
  python scripts/evaluate.py --check                  # verify only
  python scripts/evaluate.py --list                   # available names

Ablations: scripts/eval_dimension_ablation.py, scripts/eval_nc_ablation.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation import Model, Suite, main


def _phase(name, folder, description):
    return Model(name, folder, description, fixed_window=True)


SUITE = Suite(
    title='ENTROCODEC - MAIN RESULTS',
    slug='main_results',
    models=(
        _phase('A', 'temporal_phaseA_fixed', 'float32 baseline, trained without quantization'),
        _phase('B', 'temporal_phaseB_fixed', '3-bit quantization-aware training'),
        _phase('C', 'temporal_phaseC_fixed', 'baseline: MSE + noise augmentation'),
        _phase('D', 'temporal_phaseD_fixed', 'alternative quantization proxy'),
        _phase('D-VAE', 'temporal_phaseD_vae_fixed', 'KL regularization'),
        _phase('D-Entropy', 'temporal_phaseEntropy_fixed', 'soft entropy penalty'),
        _phase('E', 'temporal_phaseE_fixed', 'log-magnitude spectral loss'),
        _phase('F', 'temporal_phaseF_fixed', 'combined triple spectral loss'),
        _phase('G', 'temporal_phaseG_fixed', 'fine-polish, default model'),
    ),
    default=('C', 'D', 'D-VAE', 'D-Entropy', 'E', 'F', 'G'),
    contrasts=(
        ('D-VAE', 'D', 'effect of the KL penalty'),
        ('D-Entropy', 'D', 'effect of the soft entropy penalty'),
    ),
    elsewhere=(
        (r'.*(16|32|64)', 'scripts/eval_dimension_ablation.py'),
        (r'G?NC', 'scripts/eval_nc_ablation.py'),
    ),
)

if __name__ == '__main__':
    main(SUITE, __doc__)
