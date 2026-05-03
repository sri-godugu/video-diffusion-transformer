import os
import math
import copy
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.cuda.amp import GradScaler, autocast
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
import wandb
from functools import partial

from src.models.dit import VideoDiT, DiTBlock
from src.models.vae import VideoVAE
from src.diffusion.schedule import NoiseScheduler


class EMA:
    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = copy.deepcopy(model)
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for s_param, param in zip(self.shadow.parameters(), model.parameters()):
            s_param.data.mul_(self.decay).add_(param.data, alpha=1 - self.decay)

    def state_dict(self):
        return self.shadow.state_dict()


def get_cosine_schedule(optimizer, warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return LambdaLR(optimizer, lr_lambda)


class VideoDiTTrainer:
    """Distributed trainer for Video DiT using FSDP and mixed precision."""

    def __init__(self, config, rank=0, world_size=1):
        self.config = config
        self.rank = rank
        self.world_size = world_size
        self.device = torch.device(f'cuda:{rank}' if torch.cuda.is_available() else 'cpu')
        self.global_step = 0

        self._build_models()
        self._build_optimizer()
        self._build_scheduler()

        self.scaler = GradScaler(enabled=(config['training']['mixed_precision'] == 'fp16'))

        if rank == 0:
            wandb.init(project='video-dit', config=config)

    def _build_models(self):
        cfg = self.config
        self.vae = VideoVAE().to(self.device).eval()
        for p in self.vae.parameters():
            p.requires_grad_(False)

        self.model = VideoDiT(
            hidden_size=cfg['model']['hidden_size'],
            num_heads=cfg['model']['num_heads'],
            depth=cfg['model']['depth'],
            patch_size=tuple(cfg['model']['patch_size']),
            num_frames=cfg['model']['num_frames'],
            in_channels=cfg['vae']['latent_channels'],
            text_embed_dim=cfg['model']['text_embed_dim'],
        ).to(self.device)

        if self.world_size > 1:
            wrap_policy = partial(transformer_auto_wrap_policy, transformer_layer_cls={DiTBlock})
            self.model = FSDP(self.model, auto_wrap_policy=wrap_policy,
                              device_id=self.device)

        self.ema = EMA(self.model, decay=cfg['training']['ema_decay'])
        self.scheduler = NoiseScheduler(
            num_timesteps=cfg['diffusion']['num_timesteps'],
            schedule=cfg['diffusion']['schedule'],
            prediction_type=cfg['diffusion']['prediction_type'],
        )

    def _build_optimizer(self):
        cfg = self.config['training']
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=cfg['learning_rate'],
            betas=(0.9, 0.999),
            weight_decay=0.0,
        )

    def _build_scheduler(self):
        cfg = self.config['training']
        self.lr_scheduler = get_cosine_schedule(
            self.optimizer,
            warmup_steps=cfg['warmup_steps'],
            total_steps=cfg['max_steps'],
        )

    def training_step(self, batch):
        videos = batch['video'].to(self.device)  # (B, C, T, H, W)
        B = videos.shape[0]

        with torch.no_grad():
            latents = self.vae.encode_video(videos)

        t = self.scheduler.sample_timesteps(B, self.device)
        noise = torch.randn_like(latents)
        noisy_latents = self.scheduler.q_sample(latents, t, noise)

        # Mock text embeddings (in production: use CLIP/T5)
        text_embeds = torch.randn(B, 77, self.config['model']['text_embed_dim'], device=self.device)

        with autocast(enabled=(self.config['training']['mixed_precision'] in ['fp16', 'bf16']),
                      dtype=torch.bfloat16 if self.config['training']['mixed_precision'] == 'bf16' else torch.float16):
            pred = self.model(noisy_latents, t, text_embeds)
            target = self.scheduler.get_target(latents, noise, t)
            loss = nn.functional.mse_loss(pred, target)

        self.optimizer.zero_grad()
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.lr_scheduler.step()
        self.ema.update(self.model)

        return {'loss': loss.item()}

    def save_checkpoint(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'model': self.model.state_dict(),
            'ema': self.ema.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.lr_scheduler.state_dict(),
            'global_step': self.global_step,
            'config': self.config,
        }, path)

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['model'])
        self.ema.shadow.load_state_dict(ckpt['ema'])
        self.optimizer.load_state_dict(ckpt['optimizer'])
        self.lr_scheduler.load_state_dict(ckpt['scheduler'])
        self.global_step = ckpt['global_step']

    def train(self, dataloader, max_steps=None):
        max_steps = max_steps or self.config['training']['max_steps']
        self.model.train()

        for batch in dataloader:
            if self.global_step >= max_steps:
                break
            metrics = self.training_step(batch)
            self.global_step += 1

            if self.rank == 0 and self.global_step % 10 == 0:
                wandb.log(metrics, step=self.global_step)
                print(f"Step {self.global_step}: loss={metrics['loss']:.4f}")

            if self.rank == 0 and self.global_step % 10000 == 0:
                self.save_checkpoint(f'outputs/checkpoint_{self.global_step:08d}.pt')
