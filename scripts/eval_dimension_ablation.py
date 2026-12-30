#!/usr/bin/env python3
"""
Dimension ablation: the same curriculum with a 16-, 32- or 64-dim latent.

All widths here, including 32, use the original attention window, because the
16- and 64-dim models were only trained with it. The 32-dim numbers therefore
differ from scripts/evaluate.py, which uses the corrected window.

  python scripts/eval_dimension_ablation.py                              # default set
  python scripts/eval_dimension_ablation.py --checkpoints G-16,G-32,G-64
  python scripts/eval_dimension_ablation.py --list                       # available names
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation import Model, Suite, main

PHASES = (
    ('A', 'temporal_phaseA'),
    ('B', 'temporal_phaseB'),
    ('C', 'temporal_phaseC'),
    ('D', 'temporal_phaseD'),
    ('D-VAE', 'temporal_phaseD_vae'),
    ('E', 'temporal_phaseE'),
    ('F', 'temporal_phaseF'),
    ('G', 'temporal_phaseG'),
)
WIDTHS = (16, 32, 64)

SUITE = Suite(
    title='ENTROCODEC - DIMENSION ABLATION (original attention window)',
    slug='dimension_ablation',
    download='dimension',
    models=tuple(
        Model(f'{phase}-{dim}', folder if dim == 32 else f'{folder}_{dim}',
              f'phase {phase}, {dim}-dim latent', dim=dim)
        for dim in WIDTHS for phase, folder in PHASES
    ),
    default=tuple(f'{phase}-{dim}' for phase in ('G', 'D', 'D-VAE') for dim in WIDTHS),
    contrasts=(
        ('G-16', 'G-32', 'narrower latent'),
        ('G-64', 'G-32', 'wider latent'),
        ('D-VAE-16', 'D-16', 'KL penalty at 16 dims'),
        ('D-VAE-32', 'D-32', 'KL penalty at 32 dims'),
        ('D-VAE-64', 'D-64', 'KL penalty at 64 dims'),
    ),
    elsewhere=(
        (r'G?NC', 'scripts/eval_nc_ablation.py'),
        (r'[A-G]|DVAE|DENTROPY', 'scripts/evaluate.py, or add a width such as G-32'),
    ),
)

if __name__ == '__main__':
    main(SUITE, __doc__)
