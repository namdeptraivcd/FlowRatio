"""Per-pair winner preservation for FlowRatio v0.3.2."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def winner_confidence(gap, alpha, mean_confidence):
    """Use the KL-calibrated (pre-amplification) target, normalized over the train split."""
    return torch.tanh(gap / (2 * alpha)) / mean_confidence


def _winner_gap(edit, ref, vbar):
    """Difference of squared errors, reduced over features and both time strata."""
    gap = edit.square() - 2 * (vbar - ref) * edit
    return gap.reshape(2, gap.shape[0] // 2, -1).mean((0, 2))


class GuidedWinnerControl:
    """Bound the auxiliary gradient once per optimizer batch, before global clipping.

    CFG 1 uses only the original conditional winner forward. Higher guidance
    optionally adds the empty-prompt branch on the same offline winner states.
    """

    def __init__(self, params, beta, cap, cfg, huber):
        self.params = list(params)
        if not self.params or not all(math.isfinite(x) for x in (beta, cap, cfg, huber)):
            raise ValueError("Expected trainable parameters and finite winner-control settings")
        if beta <= 0 or not 0 <= cap <= 1 or cfg < 1 or huber <= 0:
            raise ValueError("Expected positive beta and Huber threshold, cap in [0, 1] and CFG >= 1")
        self.beta, self.cap, self.cfg, self.huber = beta, cap, cfg, huber
        self.ema = None  # Compatible with the v0.3.1 checkpoint writer.
        self.grads = [torch.zeros_like(p) for p in self.params]
        self.stats = torch.zeros(10, device=self.params[0].device, dtype=torch.float32)

    def collect(self, pred_c, ref_c, pred_u, ref_u, vbar, accumulation_size, confidence=None):
        """Accumulate one equal-size microbatch, ordered [stratum 0, stratum 1]."""
        if (not pred_c.ndim or not pred_c.shape[0] or pred_c.shape[0] % 2
                or any(x.shape != pred_c.shape for x in (ref_c, vbar))):
            raise ValueError("Winner tensors must share shape [2 * batch, ...]")
        if accumulation_size < 1:
            raise ValueError("Expected positive accumulation_size")

        ref_c, vbar = ref_c.detach().float(), vbar.detach().float()
        dc = pred_c.float() - ref_c
        if self.cfg == 1:
            gap = _winner_gap(dc, ref_c, vbar)
        else:
            if any(x is None or x.shape != pred_c.shape for x in (pred_u, ref_u)):
                raise ValueError("Guidance above 1 requires matching empty-prompt predictions")
            ref_u = ref_u.detach().float()
            du = pred_u.float() - ref_u
            guided_ref = self.cfg * ref_c + (1 - self.cfg) * ref_u
            edit = self.cfg * dc + (1 - self.cfg) * du
            gap = _winner_gap(edit, guided_ref, vbar)
        positive = (self.beta * gap).clamp_min(0)
        # d²/8 until the threshold, then a linear tail with slope huber/4.
        penalties = F.huber_loss(positive, torch.zeros_like(positive), delta=self.huber, reduction="none") / 4
        if confidence is None:
            confidence = torch.ones_like(penalties)
        elif confidence.shape != penalties.shape:
            raise ValueError("Expected a single winner confidence for each pair")
        confidence = confidence.detach()
        penalty = (confidence * penalties).mean()
        with torch.no_grad():
            if self.cfg == 1:
                cond_gap = gap
                # No amplification or angle to estimate with one branch.
                c2 = g2 = cg = gap.new_zeros(())
            else:
                cond_gap = _winner_gap(dc, ref_c, vbar)
                c2, g2, cg = dc.square().mean(), edit.square().mean(), (dc * edit).mean()
            self.stats.add_(torch.stack([
                cond_gap.mean(), gap.mean(), (gap > 0).float().mean(), penalty,
                c2, g2, cg,
                (cond_gap > 0).float().mean(), positive.mean(), confidence.mean(),
            ]), alpha=1 / accumulation_size)
        grads = torch.autograd.grad(penalty / accumulation_size, self.params, allow_unused=True)
        for buf, grad in zip(self.grads, grads):
            if grad is not None:
                buf.add_(grad)

    @torch.no_grad()
    def combine(self):
        """Add the capped gradient to .grad, report batch diagnostics and reset."""
        def norm(grads):
            parts = [torch.linalg.vector_norm(g.float()) for g in grads if g is not None]
            return torch.linalg.vector_norm(torch.stack(parts)) if parts else self.stats.new_zeros(())

        main = norm(p.grad for p in self.params)
        aux = norm(self.grads)
        dots = [torch.dot(p.grad.flatten().float(), buf.flatten().float())
                for p, buf in zip(self.params, self.grads) if p.grad is not None]
        dot = torch.stack(dots).sum() if dots else self.stats.new_zeros(())
        values = torch.cat([self.stats, torch.stack([main, aux, dot])]).tolist()
        if not all(math.isfinite(x) for x in values):
            raise RuntimeError("Non-finite v0.3.2 winner statistics or gradient")
        cond, gap, bad, penalty, c2, g2, cg, cond_bad, damage, confidence, main_norm, aux_norm, grad_dot = values
        limit = self.cap * main_norm
        multiplier = min(1.0, limit / aux_norm) if aux_norm else 0.0
        for p, buf in zip(self.params, self.grads):
            if multiplier:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                p.grad.add_(buf, alpha=multiplier)
            buf.zero_()
        self.stats.zero_()

        def cosine(inner, product):
            return max(-1.0, min(1.0, inner / product)) if product else 0.0

        metrics = dict(own_cond_gap=cond, winner_gap=gap, winner_bad_frac=bad, winner_penalty=penalty,
                       own_cond_bad_frac=cond_bad, winner_positive_beta_gap=damage, winner_confidence=confidence,
                       drm_grad_norm=main_norm, winner_cap_hit=float(aux_norm > limit),
                       winner_grad_ratio=min(self.cap, aux_norm / main_norm) if main_norm else 0.0,
                       winner_grad_cos=cosine(grad_dot, main_norm * aux_norm))
        if self.cfg > 1:
            metrics.update(guide_edit_amp=math.sqrt(g2 / c2) if c2 else 0.0,
                           guide_edit_cos=cosine(cg, math.sqrt(c2 * g2)))
        return metrics
