#!/usr/bin/env python3
"""
Phase D-Entropy: Soft Symbol Entropy Penalty
=============================================
Second causal mechanism for the entropy-quality coupling claim (MS Thesis).

Adds a direct soft entropy penalty on the latent representation — mechanistically
distinct from Phase D-VAE in every relevant way:

  D-VAE   : forces z toward N(0,1) via KL(q(z|x) || N(0,1))
             — needs a prior, reparameterisation trick, extra module
  D-Entropy: estimates per-dimension symbol entropy from soft histogram over
             quantization levels and penalises it directly
             — no prior, no VAE, no KL, no extra parameters

Both produce the same predicted outcome (H(Ẑ) ↓ → quality ↓), but via
independent mechanisms. If the coupling holds here too, it is not specific
to VAE training.

Penalty (soft_entropy_penalty):
  1. Normalize z to [0, num_levels-1] per dimension (normalization params detached).
  2. Assign each value to levels via Gaussian kernels (differentiable soft histograms).
  3. Compute Shannon H(d) = -Σ p·log₂(p) per dimension from the mean assignment.
  4. Penalize H̄ = mean(H(d)) — the same quantity measured at eval time.

Penalty weight follows the same linear warmup schedule as D-VAE's KL weight.

Loads: checkpoints_active/temporal_phaseC/best.pt  (same base as D-VAE)
Output: checkpoints_active/temporal_phaseEntropy/

β sweep: start with --entropy-max 0.01 (default). If entropy barely moves after
5 epochs try 0.05 or 0.1; if reconstruction collapses immediately try 0.001.
"""

import math
import sys
import json
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import build_codec
from src.paths import get_dataset_paths
from src.losses import multi_scale_stft_loss, NoisyAudioDataset, measure_real_bitrate


# ── entropy penalty ───────────────────────────────────────────────────────────

def soft_entropy_penalty(z: torch.Tensor,
                         num_levels: int = 8,
                         sigma: float = 0.5) -> torch.Tensor:
    """
    Differentiable per-dimension symbol entropy estimate (bits).

    Assigns latent values to quantization levels via Gaussian kernels, computes
    the mean probability per level per dimension, then returns the mean Shannon
    entropy across all dimensions.

    Normalization parameters (min/max) are detached so gradients flow only
    through the latent values themselves — avoids instability from batch-varying
    scale factors entering the gradient.

    Args:
        z:          (B, T, D) continuous latent — output of model.encode()
        num_levels: number of quantization levels (matches eval: 8)
        sigma:      kernel bandwidth in normalized level units (default 0.5)

    Returns:
        scalar entropy in bits, mean across D dimensions
    """
    B, T, D = z.shape
    z_flat = z.reshape(-1, D)                                          # (N, D)

    z_min = z_flat.min(dim=0)[0].detach()
    z_max = z_flat.max(dim=0)[0].detach()
    z_norm = (z_flat - z_min) / (z_max - z_min + 1e-8) * (num_levels - 1)

    levels     = torch.arange(num_levels, dtype=z.dtype, device=z.device)   # (L,)
    log_w      = -0.5 * ((z_norm.unsqueeze(-1) - levels) / sigma) ** 2      # (N, D, L)
    soft_probs = torch.softmax(log_w, dim=-1).mean(dim=0)                   # (D, L)

    H = -(soft_probs * (soft_probs + 1e-10).log()).sum(dim=-1) / math.log(2)  # (D,) bits
    return H.mean()


# ── training ──────────────────────────────────────────────────────────────────

def train(args):
    print(f"\n{'='*68}")
    print("PHASE D-ENTROPY: SOFT SYMBOL ENTROPY PENALTY")
    print(f"{'='*68}")
    print(f"Base checkpoint  : {args.base_checkpoint}")
    print(f"Output           : {args.output}")
    print(f"Epochs           : {args.epochs}  |  LR: {args.lr}  |  Cosine annealing")
    print(f"Entropy weight   : 0 → {args.entropy_max} over {args.entropy_warmup} epochs")
    print(f"Kernel sigma     : {args.sigma}  |  Levels: {args.num_levels}")
    print(f"Noise prob       : {args.noise_prob}  |  SNR: {args.snr_min}-{args.snr_max} dB")
    print(f"{'='*68}\n")

    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.base_checkpoint, map_location='cpu', weights_only=True)
    state           = ckpt.get('model_state_dict', ckpt)
    d_model         = ckpt.get('d_model', 384)
    n_layers        = ckpt.get('n_layers', 6)
    n_heads         = ckpt.get('n_heads', 8)
    window_size     = ckpt.get('window_size', 200)
    bottleneck_dim  = ckpt.get('bottleneck_dim', 32)
    temporal_stride = ckpt.get('temporal_stride', 20)

    model = build_codec(
        non_causal=args.non_causal,
        fixed_window_mask=args.fixed_window_mask,
        d_model=d_model, n_layers=n_layers, n_heads=n_heads,
        window_size=window_size, dropout=0.0,
        bottleneck_dim=bottleneck_dim, temporal_stride=temporal_stride,
    ).to(device)
    model.load_state_dict(state)
    print(f"Loaded Phase C: d_model={d_model}, bottleneck_dim={bottleneck_dim}, "
          f"temporal_stride={temporal_stride}")
    print(f"No extra parameters — entropy penalty is parameter-free.\n")

    dataset = NoisyAudioDataset(
        args.data_root, chunk_seconds=args.chunk_sec,
        epoch_size=args.samples_per_epoch,
        noise_prob=args.noise_prob,
        snr_range=(args.snr_min, args.snr_max),
    )
    dataloader = DataLoader(dataset, batch_size=args.batch_size, num_workers=0)
    val_files  = dataset.files[:20]

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-8)

    history = {
        'epoch': [], 'train_loss': [], 'recon_loss': [], 'entropy_loss': [],
        'real_bitrate_kbps': [], 'entropy_weight': [], 'learning_rate': [],
    }
    best_loss = float('inf')

    for epoch in range(args.epochs):
        model.train()

        # Linear warmup: 0 → entropy_max over first entropy_warmup epochs
        ent_weight = min(
            args.entropy_max,
            args.entropy_max * (epoch + 1) / max(args.entropy_warmup, 1)
        )

        epoch_loss, epoch_recon, epoch_ent, n_batches = 0.0, 0.0, 0.0, 0
        optimizer.zero_grad()

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.epochs}",
                    total=args.samples_per_epoch // args.batch_size)

        for batch_idx, x in enumerate(pbar):
            if x.shape[0] == 0:
                continue
            x = x.to(device)

            mu      = model.encode(x)                          # (B, T, D)
            x_recon = model.decode(mu)                         # decode directly — no sampling

            recon_loss = multi_scale_stft_loss(x_recon, x)
            ent_loss   = soft_entropy_penalty(mu, args.num_levels, args.sigma)
            loss       = (recon_loss + ent_weight * ent_loss) / args.grad_accum_steps
            loss.backward()

            if (batch_idx + 1) % args.grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()

            epoch_loss  += (recon_loss.item() + ent_weight * ent_loss.item())
            epoch_recon += recon_loss.item()
            epoch_ent   += ent_loss.item()
            n_batches   += 1
            pbar.set_postfix({
                'recon':   f'{recon_loss.item():.4f}',
                'H(bits)': f'{ent_loss.item():.3f}',
                'β':       f'{ent_weight:.4f}',
            })

            if batch_idx * args.batch_size >= args.samples_per_epoch:
                break

        avg_loss  = epoch_loss  / max(n_batches, 1)
        avg_recon = epoch_recon / max(n_batches, 1)
        avg_ent   = epoch_ent   / max(n_batches, 1)
        scheduler.step()
        real_kbps = measure_real_bitrate(model, val_files, device, n_files=5)
        lr = scheduler.get_last_lr()[0]

        history['epoch'].append(epoch + 1)
        history['train_loss'].append(avg_loss)
        history['recon_loss'].append(avg_recon)
        history['entropy_loss'].append(avg_ent)
        history['real_bitrate_kbps'].append(real_kbps)
        history['entropy_weight'].append(ent_weight)
        history['learning_rate'].append(lr)

        print(f"\nEpoch {epoch+1}/{args.epochs}: "
              f"total={avg_loss:.5f}  recon={avg_recon:.5f}  "
              f"H̄={avg_ent:.4f}bits  β={ent_weight:.4f}  "
              f"bitrate={real_kbps:.1f} kbps  lr={lr:.2e}")

        if avg_recon < best_loss:
            best_loss = avg_recon
            torch.save({
                'epoch':            epoch + 1,
                'model_state_dict': model.state_dict(),
                'd_model':          d_model,
                'n_layers':         n_layers,
                'n_heads':          n_heads,
                'window_size':      window_size,
                'bottleneck_dim':   bottleneck_dim,
                'temporal_stride':  temporal_stride,
                'train_loss':       avg_recon,
                'entropy_loss':     avg_ent,
                'entropy_weight':   ent_weight,
                'real_bitrate_kbps': real_kbps,
                'fixed_window_mask': args.fixed_window_mask,
                'non_causal': args.non_causal,
                'phase':            'D-Entropy',
            }, args.output / 'best.pt')
            print(f"  Saved best checkpoint (recon={avg_recon:.5f})")

        if (epoch + 1) % 5 == 0:
            torch.save({
                'epoch':            epoch + 1,
                'model_state_dict': model.state_dict(),
                'd_model':          d_model,
                'n_layers':         n_layers,
                'n_heads':          n_heads,
                'window_size':      window_size,
                'bottleneck_dim':   bottleneck_dim,
                'temporal_stride':  temporal_stride,
                'fixed_window_mask': args.fixed_window_mask,
                'non_causal': args.non_causal,
                'phase':            'D-Entropy',
            }, args.output / f'epoch_{epoch+1:02d}.pt')

    with open(args.output / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=2)

    runs_dir = PROJECT_ROOT / 'runs' / 'temporal_phaseEntropy'
    runs_dir.mkdir(parents=True, exist_ok=True)
    with open(runs_dir / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\nPhase D-Entropy done. Best recon loss: {best_loss:.6f}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    import argparse
    paths = get_dataset_paths()

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--base-checkpoint', type=Path,
                        default=PROJECT_ROOT / 'checkpoints_active/temporal_phaseC/best.pt',
                        help='Starting checkpoint (default: Phase C)')
    parser.add_argument('--data-root',        type=Path, default=paths['train_clean_100'])
    parser.add_argument('--output',           type=Path,
                        default=PROJECT_ROOT / 'checkpoints_active/temporal_phaseEntropy')
    parser.add_argument('--fixed-window-mask', action='store_true',
                        help='Use the corrected attention window mask (README Known Limitations / #27)')
    parser.add_argument('--non-causal', action='store_true',
                        help='Use the non-causal (bidirectional) architecture -- full curriculum ablation, #27')
    parser.add_argument('--epochs',           type=int,   default=20)
    parser.add_argument('--lr',               type=float, default=1e-5)
    parser.add_argument('--entropy-max',      type=float, default=0.01,
                        help='Max entropy penalty weight β after warmup. '
                             'Sweep: 0.001 (weak) → 0.01 (default) → 0.05 → 0.1 (strong). '
                             'If H barely drops after 5 epochs, increase. '
                             'If recon collapses in epoch 1-2, decrease.')
    parser.add_argument('--entropy-warmup',   type=int,   default=5,
                        help='Epochs to ramp β from 0 to entropy-max (default: 5)')
    parser.add_argument('--num-levels',       type=int,   default=8,
                        help='Quantization levels for soft histogram (default: 8, matches eval)')
    parser.add_argument('--sigma',            type=float, default=0.5,
                        help='Gaussian kernel bandwidth in normalized level units (default: 0.5)')
    parser.add_argument('--batch-size',       type=int,   default=1)
    parser.add_argument('--grad-accum-steps', type=int,   default=4)
    parser.add_argument('--chunk-sec',        type=float, default=1.0)
    parser.add_argument('--samples-per-epoch',type=int,   default=1000)
    parser.add_argument('--noise-prob',       type=float, default=0.6)
    parser.add_argument('--snr-min',          type=float, default=5.0)
    parser.add_argument('--snr-max',          type=float, default=20.0)
    parser.add_argument('--device',           type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    train(args)


if __name__ == '__main__':
    main()
