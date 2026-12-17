"""Single-adapter FlowRatio training utilities for v0.3.1 and later."""
from __future__ import annotations

import math
import os
from pathlib import Path
import tempfile

import torch

from .losses import sample_t_strat


def trajectory_draws(batch, times_rng, rows_rng, t_min, *, balanced=False):
    """Two stratified estimates. v0.3.3 uses each tracked row once, in random order per pair."""
    t = torch.cat([sample_t_strat(batch, 2, times_rng, t_min=t_min) for _ in range(2)])
    if balanced:
        first = torch.rand(batch, generator=rows_rng) < 0.5
        rows = torch.stack((first, ~first))
    else:
        rows = torch.rand(2, batch, generator=rows_rng) < 0.5
    return t.flatten(), rows.repeat_interleave(2, dim=0).flatten()


def learning_rate(step, peak, warmup, hold, end, floor):
    """One-based update number, including both ends of the cosine schedule."""
    if step <= hold:
        return peak * min(1.0, step / max(1, warmup))
    phase = (step - hold) / (end - hold)
    return floor + (peak - floor) * (1 + math.cos(math.pi * phase)) / 2


class WinnerControl:
    """Accumulate the auxiliary derivative separately until the full optimizer batch.

    d = beta * mean(s_w) on the original winner chords. The penalty is relu(d)^2/8
    (the same scale as trajectory matching). Smooth its positive-side derivative
    across updates and bound the actual LoRA gradient before global clipping.
    """
    def __init__(self, params, beta, cap, decay):
        self.params = params
        self.beta, self.cap, self.decay = beta, cap, decay
        self.ema = None
        self.grads = [torch.zeros_like(p) for p in params]
        self.gap = torch.zeros((), device=params[0].device)

    def collect(self, winner_score, accumulation_size):
        gap = self.beta * winner_score.mean() / accumulation_size
        self.gap.add_(gap.detach())
        grads = torch.autograd.grad(gap, self.params, allow_unused=True)
        for buf, g in zip(self.grads, grads):
            if g is not None:
                buf.add_(g)

    @torch.no_grad()
    def combine(self):
        def norm(grads):
            return torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads if g is not None]))

        main, aux = norm([p.grad for p in self.params]), norm(self.grads)
        d, main_norm, aux_norm = torch.stack([self.gap, main, aux]).tolist()
        if not all(math.isfinite(x) for x in (d, main_norm, aux_norm)):
            raise RuntimeError("Non-finite batch winner score or gradient")
        self.ema = d if self.ema is None else self.decay * self.ema + (1 - self.decay) * d
        # Never push on a batch whose mean winner error is already below the reference.
        multiplier = min(max(0.0, min(d, self.ema)) / 4, self.cap * main_norm / max(aux_norm, 1e-20))
        for p, buf in zip(self.params, self.grads):
            if multiplier:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                p.grad.add_(buf, alpha=multiplier)
            buf.zero_()
        self.gap.zero_()
        return dict(winner_gap=d / self.beta, winner_ema=self.ema / self.beta,
                    winner_penalty=max(0.0, d) ** 2 / 8, drm_grad_norm=main_norm,
                    winner_grad_ratio=multiplier * aux_norm / max(main_norm, 1e-20))


def save_checkpoint(root, save_adapter, optimizer, control, step, micro, gen, starts_gen, device):
    """Publish inference weights and training state together, only at update boundaries."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".saving-", dir=root) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        save_adapter(stage)
        state = dict(step=step, micro=micro, optimizer=optimizer.state_dict(),
                     winner_ema=control.ema if control is not None else None,
                     timestep_rng=gen.get_state(), row_rng=starts_gen.get_state(), cpu_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
        torch.save(state, stage / "training_state.pt")
        os.rename(stage, root / f"checkpoint-{step}")


def restore_checkpoint(path, tr, optimizer, control, gen, starts_gen, device, adapter_name="v031"):
    from .sd3 import load_lora_into

    state = torch.load(path / "training_state.pt", map_location="cpu", weights_only=True)
    if path.name != f"checkpoint-{state['step']}":
        raise ValueError(f"Checkpoint name and stored update number differ at {path}")
    load_lora_into(tr, str(path), adapter_name)
    optimizer.load_state_dict(state["optimizer"])
    gen.set_state(state["timestep_rng"])
    starts_gen.set_state(state["row_rng"])
    torch.set_rng_state(state["cpu_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    if control is not None:
        control.ema = state["winner_ema"]
    return state["step"], state["micro"]
