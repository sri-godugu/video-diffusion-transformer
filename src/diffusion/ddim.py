import torch
import numpy as np
from tqdm import tqdm


class DDIMSampler:
    """Deterministic DDIM sampler for fast video generation."""

    def __init__(self, scheduler, num_inference_steps=50):
        self.scheduler = scheduler
        self.num_inference_steps = num_inference_steps
        self._make_schedule(num_inference_steps)

    def _make_schedule(self, steps):
        T = self.scheduler.num_timesteps
        step_ratio = T // steps
        self.timesteps = (np.arange(0, steps) * step_ratio).round()[::-1].copy().astype(np.int64)
        self.timesteps = torch.from_numpy(self.timesteps)

    def _get_prev_timestep(self, t):
        prev_t = t - self.scheduler.num_timesteps // self.num_inference_steps
        return prev_t

    def step(self, model_output, t, x_t, eta=0.0):
        """Single DDIM denoising step."""
        prev_t = self._get_prev_timestep(t)
        device = x_t.device

        alpha_cumprod_t = self.scheduler.alphas_cumprod[t].to(device)
        alpha_cumprod_prev = (
            self.scheduler.alphas_cumprod[prev_t].to(device)
            if prev_t >= 0
            else torch.ones(1, device=device)
        )

        # Predict x_0
        if self.scheduler.prediction_type == 'v_prediction':
            x_0_pred = (
                alpha_cumprod_t.sqrt() * x_t - (1 - alpha_cumprod_t).sqrt() * model_output
            )
        else:  # epsilon
            x_0_pred = (x_t - (1 - alpha_cumprod_t).sqrt() * model_output) / alpha_cumprod_t.sqrt()

        x_0_pred = x_0_pred.clamp(-1, 1)

        # Direction pointing to x_t
        sigma = eta * ((1 - alpha_cumprod_prev) / (1 - alpha_cumprod_t) * (1 - alpha_cumprod_t / alpha_cumprod_prev)).sqrt()
        noise_pred = (x_t - alpha_cumprod_t.sqrt() * x_0_pred) / (1 - alpha_cumprod_t).sqrt()

        x_prev = (
            alpha_cumprod_prev.sqrt() * x_0_pred
            + (1 - alpha_cumprod_prev - sigma ** 2).sqrt() * noise_pred
        )
        if eta > 0:
            x_prev = x_prev + sigma * torch.randn_like(x_prev)
        return x_prev

    @torch.no_grad()
    def sample_loop(self, model, shape, text_embeds, cfg_scale=7.5, eta=0.0, device='cuda'):
        """Full denoising loop with classifier-free guidance."""
        B = shape[0]
        x = torch.randn(shape, device=device)

        # Unconditional embeddings for CFG (zeros)
        uncond_embeds = torch.zeros_like(text_embeds)
        combined_text = torch.cat([text_embeds, uncond_embeds])

        for i, t in enumerate(tqdm(self.timesteps, desc='DDIM Sampling')):
            t_batch = torch.full((B,), t.item(), device=device, dtype=torch.long)
            x_double = torch.cat([x, x])
            t_double = torch.cat([t_batch, t_batch])

            noise_pred = model(x_double, t_double, combined_text)
            cond_pred, uncond_pred = noise_pred[:B], noise_pred[B:]
            noise_pred = uncond_pred + cfg_scale * (cond_pred - uncond_pred)

            x = self.step(noise_pred, t.item(), x, eta=eta)

        return x

    @torch.no_grad()
    def encode(self, x, model, text_embeds, num_steps=None):
        """DDIM inversion: encode a video to noise space."""
        steps = num_steps or self.num_inference_steps
        timesteps = self.timesteps[:steps].flip(0)

        for t in tqdm(timesteps, desc='DDIM Inversion'):
            t_batch = torch.full((x.shape[0],), t.item(), device=x.device, dtype=torch.long)
            noise_pred = model(x, t_batch, text_embeds)
            # Reverse DDIM step
            alpha_t = self.scheduler.alphas_cumprod[t].to(x.device)
            alpha_next = self.scheduler.alphas_cumprod[min(t + self.scheduler.num_timesteps // steps, 999)].to(x.device)
            x = (alpha_next.sqrt() / alpha_t.sqrt()) * x + (
                (1 - alpha_next).sqrt() - (1 - alpha_t).sqrt() * alpha_next.sqrt() / alpha_t.sqrt()
            ) * noise_pred

        return x
