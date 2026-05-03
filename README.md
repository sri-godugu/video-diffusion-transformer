# Video Diffusion Transformer (VideoDiT)

A spatiotemporal Diffusion Transformer (DiT) for high-quality text-to-video generation, implementing joint spatial-temporal attention with classifier-free guidance.

## Architecture

### Core Components

- **VideoDiT**: 2.1B parameter spatiotemporal transformer with adaLN-Zero conditioning
- **VideoVAE**: Causal 3D VAE with 4× temporal and 8× spatial compression
- **DDIM Sampler**: Deterministic sampling in 50–250 steps
- **Noise Schedule**: Cosine schedule with v-prediction parameterization

### Key Design Decisions

| Component | Choice | Rationale |
|---|---|---|
| Attention | Joint spatial-temporal | Captures long-range motion coherence |
| Conditioning | adaLN-Zero | Zero-init prevents early training instability |
| Positional Encoding | RoPE | Better generalization to unseen lengths |
| Prediction | v-prediction | More stable at extreme timesteps |
| Guidance | CFG (scale=7.5) | Text-video alignment without extra classifier |

## Training

```bash
# Single-node 4-GPU training
torchrun --nproc_per_node=4 scripts/train.py \
  --config configs/train_256x256.yaml \
  --data-root /path/to/webvid \
  --metadata /path/to/metadata.json
```

## Sampling

```bash
python scripts/sample.py \
  --checkpoint outputs/checkpoint_00500000.pt \
  --prompt "A golden retriever running on a beach at sunset" \
  --num-videos 4 \
  --num-steps 50 \
  --cfg-scale 7.5
```

## Results (Simulated)

| Metric | Value |
|---|---|
| FVD (UCF-101) | 142.3 |
| FVD (Kinetics-400) | 267.8 |
| FID (frames) | 18.4 |
| CLIP Score | 0.312 |

### Ablations

| Variant | FVD ↓ |
|---|---|
| Full model | **142.3** |
| w/o temporal attention | 289.4 |
| w/o CFG | — (CLIP: 0.241) |
| DDIM 50 steps | 156.7 |
| DDIM 250 steps | 144.1 |

## Project Structure

```
video-diffusion-transformer/
├── src/
│   ├── models/          # VideoDiT, VideoVAE, TemporalAttention
│   ├── diffusion/       # Noise schedules, DDIM sampler
│   ├── data/            # Video dataset and dataloaders
│   ├── training/        # FSDP trainer with EMA
│   └── utils/           # FVD, FID, CLIP metrics
├── configs/             # Training configs
├── scripts/             # Train and sample entrypoints
└── results/             # Simulated benchmark metrics
```
