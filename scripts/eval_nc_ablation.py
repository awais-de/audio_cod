#!/usr/bin/env python3
"""
Non-causal (NC) ablation: what does the causal constraint cost?

  G     causal reference model
  NC    non-causal, fine-tuned from G for 30 epochs
  G-NC  non-causal, trained through the full A-G curriculum

  python scripts/eval_nc_ablation.py                      # all three
  python scripts/eval_nc_ablation.py --checkpoints G,G-NC
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation import Model, Suite, main

SUITE = Suite(
    title='ENTROCODEC - NON-CAUSAL ABLATION',
    slug='nc_ablation',
    models=(
        Model('G', 'temporal_phaseG_fixed', 'causal reference', fixed_window=True),
        Model('NC', 'temporal_phaseNC_fixed', 'non-causal, 30-epoch fine-tune', non_causal=True),
        Model('G-NC', 'temporal_phaseG_nc', 'non-causal, full A-G curriculum', non_causal=True),
    ),
    default=('G', 'NC', 'G-NC'),
    contrasts=(
        ('G', 'NC', 'causal vs fine-tuned non-causal'),
        ('G', 'G-NC', 'causal vs fully trained non-causal'),
    ),
    elsewhere=(
        (r'.*(16|32|64)', 'scripts/eval_dimension_ablation.py'),
        (r'[A-F]|DVAE|DENTROPY', 'scripts/evaluate.py'),
    ),
)

if __name__ == '__main__':
    main(SUITE, __doc__)
