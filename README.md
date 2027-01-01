# EntroCodec

EntroCodec is a causal neural speech codec for 16 kHz mono audio. It combines a convolutional and transformer autoencoder with 3-bit scalar quantization and zlib entropy coding, and runs at about 6 kbps. This repository contains the model, the training scripts for every phase, pre-trained checkpoints and the evaluation code.

It is a research codec, built to study what limits the quality of scalar-quantized speech codecs. It does not aim to compete with production codecs.

Developed by Muhammad Awais at TU Ilmenau, Faculty of Electrical Engineering and Information Technology, under the supervision of Prof. Gerald Schuller.

## Contents

- [Quick start](#quick-start)
- [Run it on your own audio](#run-it-on-your-own-audio)
- [Pre-trained checkpoints](#pre-trained-checkpoints)
- [Dataset](#dataset)
- [Reproduce the results](#reproduce-the-results)
- [Train from scratch](#train-from-scratch)
- [Architecture](#architecture)
- [Limitations](#limitations)
- [Project structure](#project-structure)
- [Requirements](#requirements)
- [References](#references)
- [License](#license)

## Quick start

```
git clone https://github.com/awais-de/audio_cod.git
cd audio_cod

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

python bootstrap.py
python scripts/infer_offline.py
```

`bootstrap.py` installs the Python packages, downloads the default checkpoint (87 MB) and LibriSpeech `test-clean` (346 MB) if they are missing, and checks that everything works. If `pesq` fails to install, see [Requirements](#requirements).

`infer_offline.py` then compresses and reconstructs one LibriSpeech recording.

## Run it on your own audio

```
python scripts/infer_offline.py --input /path/to/speech.wav
```

The input can be WAV or FLAC, at any sample rate, mono or stereo. It is converted to 16 kHz mono. Results are written to `inference_runs/<timestamp>/`:

| File | Content |
|---|---|
| `source.wav` | The input as the codec sees it |
| `compressed.nacodec` | The compressed file |
| `reconstructed.wav` | Audio decoded from `compressed.nacodec` |
| `metrics.json` | Bitrate, PESQ-WB and STOI |

Options: `--output` sets the folder, `--checkpoint` selects another model, `--device cpu` or `--device cuda` selects the hardware. Scores vary between recordings, so a single file will not match the averages below.

### Compare with EnCodec and AAC

```
pip install encodec
python scripts/infer_offline.py --input /path/to/speech.wav --compare
```

This also runs the same audio through EnCodec and AAC, prints the three results side by side, and saves `reconstructed_encodec_6kbps.wav` and `reconstructed_aac.wav` next to the other files.

| Codec | Method |
|---|---|
| EntroCodec | 3-bit scalar quantization and zlib |
| EnCodec (24 kHz model) | Residual vector quantization (RVQ) |
| AAC (AAC-LC from FFmpeg) | Frequency transform (MDCT) and Huffman coding |

`--encodec-kbps 1.5 6` tests several EnCodec bitrates; 1.5, 3, 6, 12 and 24 are available. AAC runs at the lowest bitrate its encoder reaches, which is above that of EntroCodec. Bitrates count the coded audio without file headers.

### Encode and decode separately

To encode and decode separately, as a sender and a receiver would:

```
python scripts/encode.py input.wav compressed.nacodec
python scripts/decode.py compressed.nacodec reconstructed.wav
python scripts/inspect_nacodec.py compressed.nacodec    # show what the file contains
```

Use the same checkpoint for both steps. `encode.py` codes 1 second at a time by default and `infer_offline.py` 5 seconds, as in the evaluation. Longer chunks compress slightly better.

## Pre-trained checkpoints

The weights are archived on Zenodo: [10.5281/zenodo.25792563](https://doi.org/10.5281/zenodo.25792563).

| Command | Downloads | Needed for |
|---|---|---|
| `python scripts/download_checkpoints.py` | Phase G, 87 MB | Inference |
| `python scripts/download_checkpoints.py --set main` | 11 files, 0.96 GB | Main results, non-causal ablation |
| `python scripts/download_checkpoints.py --set dimension` | 24 files, 2.1 GB | Dimension ablation |
| `python scripts/download_checkpoints.py --set all` | 38 files, 3.3 GB | Everything, including the base model for training |

Each file is verified by SHA-256 and stored as `checkpoints_active/<name>/best.pt`. Files already present are skipped, and `--list` shows what you have.

**Two model families.** The main models use a 100 ms attention window; their folders end in `_fixed`. Earlier models were trained while the window mask had no effect, so they attend to the whole past. The dimension ablation uses these earlier models at every width, including 32. Compare models only within a family.

## Dataset

Evaluation uses LibriSpeech `test-clean`, and training uses `train-clean-100` (about 6 GB). Both are expected next to the project folder:

```
parent/
├── audio_cod/
└── datasets/LibriSpeech/
    ├── test-clean/
    └── train-clean-100/
```

`bootstrap.py` downloads `test-clean`. To get either by hand:

```
mkdir -p ../datasets
curl -L https://www.openslr.org/resources/12/test-clean.tar.gz | tar -xz -C ../datasets
curl -L https://www.openslr.org/resources/12/train-clean-100.tar.gz | tar -xz -C ../datasets
```

For another location, edit `config/paths.yaml`, or pass `--librispeech` to the three evaluation commands below.

## Reproduce the results

| Command | Checkpoints | Evaluates |
|---|---|---|
| `python scripts/evaluate.py` | `--set main` | Main results |
| `python scripts/eval_nc_ablation.py` | `--set main` | Causal vs non-causal |
| `python scripts/eval_dimension_ablation.py` | `--set dimension` | Latent width 16, 32 and 64 |

Each command first verifies that the checkpoints, the dataset and the metric packages are present, and stops with instructions if something is missing. It then prints bitrate, PESQ-WB and STOI with 95% bootstrap confidence intervals and paired Wilcoxon tests, and saves `report.txt` and per-speaker `metrics.csv` under `comparisons/`.

All three accept the same options:

```
python scripts/evaluate.py --checkpoints D,D-VAE    # only these models
python scripts/evaluate.py --list                   # available names
python scripts/evaluate.py --check                  # verify the setup only
python scripts/evaluate.py --quick                  # 5 speakers instead of 40, as a smoke test
python scripts/evaluate.py --device cuda            # use a GPU (default: cpu)
```

On a laptop CPU, a main model takes roughly 2 minutes. The non-causal and dimension models take several times longer, because they attend to the whole clip.

### Expected results

Means over the first 40 speakers of `test-clean`, one 5-second clip each. Differences of about 0.002 in PESQ-WB or STOI and 0.02 kbps between machines are normal.

**Main results**

| Name | Training objective | kbps | PESQ-WB | STOI |
|---|---|---|---|---|
| C | Baseline: MSE and noise augmentation | 5.83 | 1.223 | 0.778 |
| D | Uniform-noise quantization proxy | 5.87 | 1.265 | 0.782 |
| D-VAE | KL regularization of the latent | 4.98 | 1.208 | 0.757 |
| D-Entropy | Soft entropy penalty on the latent | 4.43 | 1.184 | 0.733 |
| E | Log-magnitude spectral loss | 6.12 | 1.278 | 0.793 |
| F | Combined triple spectral loss | 6.03 | 1.239 | 0.802 |
| **G** | **Fine-polish of F (default model)** | **6.04** | **1.243** | **0.802** |

The intermediate stages A and B are available by name: `--checkpoints A,B`.

**Non-causal ablation**

| Name | Model | kbps | PESQ-WB | STOI |
|---|---|---|---|---|
| G | Causal | 6.04 | 1.243 | 0.802 |
| NC | Non-causal, fine-tuned from G for 30 epochs | 5.80 | 1.222 | 0.791 |
| G-NC | Non-causal, trained through the full curriculum | 5.55 | 1.173 | 0.772 |

**Dimension ablation**

| Name | Latent width | kbps | PESQ-WB | STOI |
|---|---|---|---|---|
| G-16 | 16 | 3.05 | 1.136 | 0.739 |
| G-32 | 32 | 5.89 | 1.258 | 0.793 |
| G-64 | 64 | 10.33 | 1.273 | 0.809 |

Bitrate grows with latent width, so these scores are not at a matched bitrate.

### Further experiments

These scripts also write to `comparisons/`. "Default" means the phase G checkpoint alone is enough.

| Script | Measures | Checkpoints |
|---|---|---|
| `analyze_compression.py` | Latent entropy per dimension | `main` |
| `13_rd_sweep.py` | Phase G at 1 to 6 bits per value; the plot needs `pip install matplotlib` | default |
| `10_speaker_probe.py` | Speaker identity in the latent; needs `pip install scikit-learn` | default |
| `11_corruption_test.py` | Decoding after bit errors | default |
| `12_ood_eval.py` | Tones, noise and other non-speech signals | default |
| `eval_width_rd_sweep.py --checkpoint <file> --label <name>` | Bit-depth sweep for one latent width | `dimension` |
| `eval_second_dataset.py --dataset <folder>` | VCTK speech (earlier model family) | `dimension` |
| `eval_music.py --dataset <folder>` | MUSDB18-HQ music (earlier model family) | `dimension` |
| `eval_baselines.py` | AAC and EnCodec reference scores; needs `pip install encodec` | none |

## Train from scratch

Phase C is the common starting point. D, D-VAE, D-Entropy, E and F each change one part of its training objective.

```
base → A → B → C ─┬→ D
                  ├→ D-VAE
                  ├→ D-Entropy
                  ├→ E
                  └→ F → G
```

Phase A starts from the base model, which is part of `download_checkpoints.py --set all`. The commands below write to a separate folder, so the downloaded checkpoints stay untouched:

```
OUT=checkpoints_trained

python scripts/01_phaseA_train.py        --fixed-window-mask --output $OUT/A
python scripts/02_phaseB_train.py        --fixed-window-mask --base-checkpoint $OUT/A/best.pt --output $OUT/B
python scripts/03a_phaseC_train.py       --fixed-window-mask --base-checkpoint $OUT/B/best.pt --output $OUT/C

python scripts/04a_phaseD_train.py       --fixed-window-mask --base-checkpoint $OUT/C/best.pt --output $OUT/D
python scripts/05a_phaseDvae_train.py    --fixed-window-mask --base-checkpoint $OUT/C/best.pt --output $OUT/D-VAE
python scripts/06a_phaseEntropy_train.py --fixed-window-mask --base-checkpoint $OUT/C/best.pt --output $OUT/D-Entropy
python scripts/06a_phaseE_train.py       --fixed-window-mask --base-checkpoint $OUT/C/best.pt --output $OUT/E
python scripts/07a_phaseF_train.py       --fixed-window-mask --epochs 40 --base-checkpoint $OUT/C/best.pt --output $OUT/F
python scripts/08a_phaseG_train.py       --fixed-window-mask --base-checkpoint $OUT/F/best.pt --output $OUT/G
```

`--fixed-window-mask` is required to train models like the published main ones. Without it, the scripts reproduce the earlier family.

- **Dimension ablation:** leave out `--fixed-window-mask` and pass `--bottleneck-dim 16` or `64` to phase A. Later phases take the width from their base checkpoint. Use the default 30 epochs for phase F.
- **Earlier 32-dim models:** leave out `--fixed-window-mask` and use `--epochs 20 --lr 5e-6` for phase E, `--epochs 40 --lr 5e-6` for phase F and `--lr 1e-6` for phase G.
- **Non-causal, full curriculum:** pass `--non-causal` instead of `--fixed-window-mask` in every phase.
- **Non-causal, fine-tuned:** `python scripts/09a_phaseNC_train.py --base-checkpoint $OUT/G/best.pt --output $OUT/NC`

All phases use Adam, batch size 1 with 4 gradient-accumulation steps, 1000 samples per epoch, a cosine-annealed learning rate and no dropout. Run a script with `--help` for its other settings.

Training samples are drawn at random without a fixed seed, so retraining gives similar models, not identical files. The base model itself cannot be retrained with these scripts.

## Architecture

[![Model architecture](architecture.png)](architecture.png)

```
Waveform (16 kHz)
  → Causal convolutions    4 layers, total stride 8 → 2000 steps per second
  → Transformer            6 layers, width 384, 8 heads, causal, 100 ms window
  → Linear 384 → 32        latent width
  → Conv1d, stride 20      100 frames per second
  ─── 3-bit quantization and zlib ───
  → ConvTranspose1d, stride 20
  → Linear 32 → 384
  → Transformer            same configuration as the encoder
  → Causal convolutions
  → Waveform (16 kHz)
```

| Property | Value |
|---|---|
| Parameters | 21.8 million |
| Quantization | Uniform, 8 levels, scaled to the range of each chunk |
| Entropy coding | zlib, not learned |
| Bitrate before entropy coding | 9.6 kbps (32 values × 3 bits × 100 frames per second) |
| Bitrate after entropy coding | About 6 kbps for phase G |

**The `.nacodec` format.** A 28-byte header holds the sample rate, length and chunk size. Each chunk stores its quantizer range, its shape and the compressed 3-bit values. The full layout is documented in `src/bitstream.py`. Consecutive chunks overlap by 10 ms, so the output has the same length and timing as the input.

## Limitations

- **Speech only.** The models were trained on clean, read English speech. Music and noisy recordings are reconstructed poorly.
- **Quality.** Codecs with residual vector quantization and adversarial training, such as EnCodec, sound much better at the same bitrate.
- **No error correction.** A single flipped bit makes a chunk undecodable, so a lossy channel needs its own protection.
- **No positional encoding.** Temporal order comes only from the causal convolutions and the attention mask.

## Project structure

```
audio_cod/
├── bootstrap.py                    Set up and check the installation
├── checkpoints_manifest.json       Published checkpoints: location, size, SHA-256
├── config/paths.yaml               Dataset and checkpoint locations
├── src/
│   ├── model.py                    Causal model
│   ├── model_noncausal.py          Non-causal variant
│   ├── bitstream.py                The .nacodec format: encode, decode, read, write
│   ├── codec_utils.py              Model loading and metrics
│   ├── evaluation.py               Shared code of the three evaluation commands
│   ├── reference_codecs.py         AAC and EnCodec, for comparison
│   ├── losses.py                   Training losses and noise augmentation
│   └── paths.py                    Resolves the paths in config/paths.yaml
└── scripts/
    ├── infer_offline.py            Run one file through the codec
    ├── encode.py, decode.py        Encoder and decoder as separate steps
    ├── inspect_nacodec.py          Show the contents of a .nacodec file
    ├── download_checkpoints.py     Download and verify checkpoints
    ├── evaluate.py                 Main results
    ├── eval_nc_ablation.py         Non-causal ablation
    ├── eval_dimension_ablation.py  Dimension ablation
    └── 01_… to 09a_…_train.py      Training, one script per phase
```

Created when needed and not tracked by git: `checkpoints_active/`, `comparisons/` and `inference_runs/`.

## Requirements

Python 3.8 or newer, with the packages in `requirements.txt`, which `bootstrap.py` installs. A GPU is optional for inference and evaluation, and recommended for training.

The `pesq` package is compiled during installation and needs a C compiler:

| System | Install first |
|---|---|
| Debian, Ubuntu | `sudo apt install build-essential python3-dev` |
| Fedora, RHEL | `sudo dnf install gcc python3-devel` |
| macOS | `xcode-select --install` |
| Windows | [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/), "Desktop development with C++" |

Then run `pip install pesq`. Without it, inference shows PESQ as `n/a`, and the three evaluation commands need `--no-pesq`.

## References

- V. Panayotov, G. Chen, D. Povey, and S. Khudanpur, "LibriSpeech: An ASR Corpus Based on Public Domain Audio Books," *ICASSP*, 2015.
- A. Défossez, J. Copet, G. Synnaeve, and Y. Adi, "High Fidelity Neural Audio Compression" (EnCodec), *Transactions on Machine Learning Research*, 2023.

## License

The code is released under the [MIT License](LICENSE). The checkpoints are licensed separately; see their [Zenodo record](https://doi.org/10.5281/zenodo.25792563).
