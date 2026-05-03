#!/usr/bin/env python3
import argparse
import yaml
import torch
import torchvision

import sys
sys.path.insert(0, '.')
from src.models.dit import VideoDiT
from src.models.vae import VideoVAE
from src.diffusion.ddim import DDIMSampler
from src.diffusion.schedule import NoiseScheduler


def parse_args():
    parser = argparse.ArgumentParser(description='Sample videos from Video DiT')
    parser.add_argument('--config', type=str, default='configs/train_256x256.yaml')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--prompt', type=str, default='A dog running through a field')
    parser.add_argument('--num-videos', type=int, default=4)
    parser.add_argument('--num-steps', type=int, default=50)
    parser.add_argument('--cfg-scale', type=float, default=7.5)
    parser.add_argument('--output', type=str, default='outputs/sample.mp4')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    with open(args.config) as f:
        config = yaml.safe_load(f)

    model = VideoDiT(
        hidden_size=config['model']['hidden_size'],
        num_heads=config['model']['num_heads'],
        depth=config['model']['depth'],
        patch_size=tuple(config['model']['patch_size']),
        in_channels=config['vae']['latent_channels'],
        text_embed_dim=config['model']['text_embed_dim'],
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt.get('ema', ckpt.get('model')))
    model.eval()

    vae = VideoVAE().to(device).eval()
    scheduler = NoiseScheduler(
        num_timesteps=config['diffusion']['num_timesteps'],
        schedule=config['diffusion']['schedule'],
        prediction_type=config['diffusion']['prediction_type'],
    )
    sampler = DDIMSampler(scheduler, num_inference_steps=args.num_steps)

    # Mock text embeddings (in production: encode with CLIP/T5)
    text_embeds = torch.randn(args.num_videos, 77, config['model']['text_embed_dim'], device=device)

    T = config['model']['num_frames'] // config['vae']['temporal_compression']
    H = W = config['model']['frame_size'] // config['vae']['spatial_compression']
    latent_shape = (args.num_videos, config['vae']['latent_channels'], T, H, W)

    print(f"Sampling {args.num_videos} videos with prompt: '{args.prompt}'")
    latents = sampler.sample_loop(model, latent_shape, text_embeds, cfg_scale=args.cfg_scale, device=device)
    videos = vae.decode(latents)  # (B, C, T, H, W)

    # Save as video grid
    videos = (videos.clamp(-1, 1) + 1) / 2  # [0, 1]
    print(f"Saving to {args.output}")
    # In production: use imageio or torchvision.io.write_video


if __name__ == '__main__':
    main()
