"""PNAPO (Lu et al., ICML 2026) and FlowRatio on noise-tracked pairs.

Notation (per pair, j in {w, l}): stored image latent x0^j, stored prior noise xT^j, time t ~ U(0, 1),
    e^j   = rho xT^j + sqrt(1 - rho^2) xi            (noise bridge; rho = 1 -> PNAPO interpolation, xi shared w/l)
    x_t^j = (1 - t) x0^j + t e^j,      vbar^j = e^j - x0^j           (straight-path target velocity)
    g^j   = vbar^j - v_ref(x_t^j)      (reference residual),      D^j = v_theta(x_t^j) - v_ref(x_t^j)   (edit)
All inner products / norms are MEANS over latent dimensions (Diffusion-DPO / diffusers convention).

PNAPO, Eq. (10)-(11):   s^j = |vbar^j - v_theta|^2 - |vbar^j - v_ref|^2 = |D^j|^2 - 2 <g^j, D^j>
    margin = -beta(dr, n) (s^w - s^l),     loss = -log sigmoid(margin),
    beta(dr, n) = beta f(dr) g(n),   f(dr) = 2 sigmoid(dr) - 1,   g = 1 | 1/2 + 1/2 cos(pi/2 (n-n1)/(n2-n1)) | 1/2.
FlowRatio v0.1 (FlowRatio-A on the noise bridge, kappa = 2 beta):
    M = 2 beta (<g^w, D^w> - <g^l, D^l>)         ( = PNAPO margin without -beta(|D^w|^2 - |D^l|^2) )
    loss = p l(M) + (1 - p) l(-M),   l = logistic (softplus(-M)) or SBA,   p = sigmoid(dr / tau)  (soft label).
At theta = ref both losses have the same gradient (with p = 1 and the same beta); they differ in the
quadratic "free margin" (raising |D^l|^2) that PNAPO / DPO can exploit and v0.1 removes (KL baseline).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def dmean(x: torch.Tensor) -> torch.Tensor:
    """Mean over all non-batch dimensions."""
    return x.flatten(1).mean(1)


def bc(t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return t.view(-1, *([1] * (like.ndim - 1)))


# ----------------------------------------------------------------------------- states
def bridge_noise(xT: torch.Tensor, rho: float, xi: torch.Tensor | None = None) -> torch.Tensor:
    if rho >= 1.0:
        return xT
    assert xi is not None, "rho < 1 needs refresh noise xi (shared between winner and loser)"
    return rho * xT + math.sqrt(max(0.0, 1.0 - rho * rho)) * xi


def interpolate(x0: torch.Tensor, e: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    tt = bc(t, x0)
    return (1 - tt) * x0 + tt * e


def shared_start_noises(xw, xl, t, tsw, start, *, choose_w=None, fresh=None):
    """Return the v0.3 endpoints and masks for shared, crossed-w and crossed-l chords.

    choose_w is sampled once per pair and repeated over the time strata.
    tsw=1 selects the legacy tracked chords, including at t=1.
    """
    shared = (t >= tsw) if tsw < 1.0 else torch.zeros_like(t, dtype=torch.bool)
    if tsw == 1.0:
        return xw, xl, shared, shared, shared
    if start == "row" and choose_w is not None:
        endpoint = torch.where(bc(choose_w, xw), xw, xl)
        cross_w, cross_l = shared & ~choose_w, shared & choose_w
    elif start == "fresh" and fresh is not None:
        endpoint = fresh
        cross_w = cross_l = shared
    else:
        raise ValueError("shared start requires a tracked row choice or a fresh shared noise")
    mask = bc(shared, xw)
    return torch.where(mask, endpoint, xw), torch.where(mask, endpoint, xl), shared, cross_w, cross_l


def sampler_times(grid, t_min: float = 1e-3, t_max: float = 1.0, device="cpu") -> torch.Tensor:
    """Return the recorded sampler times eligible for training in their original order."""
    if grid is None:
        raise ValueError("Grid sampling requires the sampler's t_grid in pair metadata")
    times = torch.as_tensor(grid, dtype=torch.float32, device=device)
    if times.ndim != 1 or not torch.isfinite(times).all():
        raise ValueError("Sampler t_grid must be a finite one-dimensional sequence")
    times = times[(times >= t_min) & (times <= t_max)]
    if not times.numel():
        raise ValueError("Sampler t_grid contains no eligible timesteps")
    return times


def sample_t(n: int, mode: str = "uniform", generator: torch.Generator | None = None, device="cpu",
             grid=None, t_min: float = 1e-3, t_max: float = 1.0, shift: float = 3.0) -> torch.Tensor:
    """uniform: t ~ U(t_min, t_max) (PNAPO).  grid: uniform over the sampler's visited sigmas (deploy MDP).
    logit_normal: SD3 training density with time shift."""
    if mode == "uniform":
        return t_min + (t_max - t_min) * torch.rand(n, generator=generator, device=device)
    if mode == "grid":
        g = sampler_times(grid, t_min, t_max, device)
        return g[torch.randint(0, len(g), (n,), generator=generator, device=device)]
    if mode == "logit_normal":
        u = torch.sigmoid(torch.randn(n, generator=generator, device=device))
        return (shift * u / (1 + (shift - 1) * u)).clamp(t_min, t_max)
    raise ValueError(mode)


def sample_t_strat(n: int, n_t: int, generator: torch.Generator | None = None, device="cpu",
                   t_min: float = 1e-3, *, grid=None) -> torch.Tensor:
    """Draw from equal-mass strata of uniform time or the sampler's step indices."""
    if n < 0 or n_t < 1 or not 0.0 <= t_min < 1.0:
        raise ValueError("Stratified sampling requires n >= 0, n_t >= 1 and 0 <= t_min < 1")
    if n_t == 1:
        mode = "grid" if grid is not None else "uniform"
        return sample_t(n, mode, generator, device, grid, t_min).unsqueeze(0)
    within = torch.rand(n_t, n, generator=generator, device=device)
    strata = torch.arange(n_t, dtype=within.dtype, device=device).unsqueeze(1)
    if grid is not None:
        times = sampler_times(grid, t_min, device=device)
        # Stratify quantiles across step indices, including grids not divisible by n_t.
        indices = ((strata + within) / n_t * len(times)).long().clamp_max(len(times) - 1)
        return times[indices]
    return t_min + (1.0 - t_min) * (strata + within) / n_t


# ----------------------------------------------------------------------------- PNAPO
def pnapo_f(dr: torch.Tensor) -> torch.Tensor:
    return 2 * torch.sigmoid(dr) - 1


def pnapo_g(n: int, n1: int = 1000, n2: int = 2000) -> float:
    if n <= n1:
        return 1.0
    if n >= n2:
        return 0.5
    return 0.5 + 0.5 * math.cos(0.5 * math.pi * (n - n1) / (n2 - n1))


def s_score(v_theta, v_ref, vbar):
    """PNAPO's interpolation score s = |vbar - v_theta|^2 - |vbar - v_ref|^2 (dimension means)."""
    return dmean((vbar - v_theta) ** 2) - dmean((vbar - v_ref) ** 2)


def pnapo_loss(vtw, vrw, vtl, vrl, vbw, vbl, beta_eff: torch.Tensor):
    sw, sl = s_score(vtw, vrw, vbw), s_score(vtl, vrl, vbl)
    margin = -beta_eff * (sw - sl)
    return F.softplus(-margin), dict(margin=margin, s_w=sw, s_l=sl)


# ----------------------------------------------------------------------------- FlowRatio v0.1
def v01_margin(vtw, vrw, vtl, vrl, vbw, vbl, beta: float):
    gw, gl = vbw - vrw, vbl - vrl
    dw, dl = vtw - vrw, vtl - vrl
    return 2.0 * beta * (dmean(gw * dw) - dmean(gl * dl))


def ell(m: torch.Tensor, h: str = "logistic", sba_lambda: float = 1.0, sba_s: float = 1.0) -> torch.Tensor:
    """Bregman ratio-matching loss as a function of the margin (R = exp(-M))."""
    if h == "logistic":
        return F.softplus(-m)
    if h == "sba":
        m = m.clamp(-30.0, 30.0)
        lam, s = sba_lambda, sba_s
        return torch.exp(-(lam + 1) * m) / (s * (lam + 1)) - torch.exp(lam * m) / (s * lam)
    raise ValueError(h)


def v01_loss(vtw, vrw, vtl, vrl, vbw, vbl, beta, p: torch.Tensor, h: str = "logistic"):
    m = v01_margin(vtw, vrw, vtl, vrl, vbw, vbl, beta)
    loss = p * ell(m, h) + (1 - p) * ell(-m, h)
    return loss, dict(margin=m, s_w=s_score(vtw, vrw, vbw), s_l=s_score(vtl, vrl, vbl))


def soft_labels(dr: torch.Tensor, tau: float) -> torch.Tensor:
    return torch.sigmoid(dr / tau)


def auto_tau(dr_values, target_median_p: float = 0.8) -> float:
    """tau such that the median soft label equals target_median_p (dr in scaled units, dr >= 0)."""
    import numpy as np
    med = float(np.median(np.asarray(dr_values, dtype=np.float64)))
    return max(med, 1e-6) / math.log(target_median_p / (1 - target_median_p))


# ----------------------------------------------------------------------------- FlowRatio v0.2
def fr_margin(vtw, vrw, vtl, vrl, vbw, vbl, beta, lam: float = 0.0, weight=1.0):
    """Surrogate margin with either one shared weight or a (winner, loser) weight pair."""
    dw, dl = vtw - vrw, vtl - vrl
    if isinstance(weight, tuple):
        ww, wl = weight
        lin = 2.0 * beta * (ww * dmean((vbw - vrw) * dw) - wl * dmean((vbl - vrl) * dl))
        quad = beta * (wl * dmean(dl.square()) - ww * dmean(dw.square()))
    else:
        scale = beta * weight
        lin = scale * v01_margin(vtw, vrw, vtl, vrl, vbw, vbl, 1.0)
        quad = scale * (dmean(dl.square()) - dmean(dw.square()))
    return lin + lam * quad, {"lin": lin, "quad": quad}


def fr_objective(margins: torch.Tensor, target: torch.Tensor, loss: str = "logistic",
                 agg: str = "per_t", sba_s: float = 4.0) -> torch.Tensor:
    """Return one ratio-matching loss per pair from [time, pair] margins and [pair] targets."""
    if margins.ndim != 2 or margins.shape[0] < 1 or target.shape != margins.shape[1:]:
        raise ValueError("FlowRatio expects margins [n_t, batch] and targets [batch]")
    if agg not in ("per_t", "traj"):
        raise ValueError(f"Unknown FlowRatio aggregation: {agg}")
    margin = margins.mean(dim=0, keepdim=True) if agg == "traj" else margins
    if loss == "sq":
        value = (margin - target).square() / 8.0
    elif loss in ("logistic", "sba"):
        if loss == "sba" and not (math.isfinite(sba_s) and sba_s > 0.0):
            raise ValueError("SBA scale must be positive and finite")
        # Evaluate both probabilities directly to retain small tails for large targets.
        value = (torch.sigmoid(target) * ell(margin, loss, sba_s=sba_s)
                 + torch.sigmoid(-target) * ell(-margin, loss, sba_s=sba_s))
    else:
        raise ValueError(f"Unknown FlowRatio loss: {loss}")
    return value.mean(dim=0)


def _reward_gaps(delta_r) -> torch.Tensor:
    gaps = torch.as_tensor(delta_r, dtype=torch.float64, device="cpu").detach().abs()
    if not gaps.numel() or not torch.isfinite(gaps).all():
        raise ValueError("Pair-KL requires nonempty, finite reward gaps")
    return gaps


def _pair_kl(gaps: torch.Tensor, alpha: float) -> float:
    # Above 80 the omitted entropy is below float64 precision. The expansion
    # near zero avoids cancellation when the tilted distribution is nearly uniform.
    ratio = (gaps / alpha).clamp_max(80.0)
    ratio_sq = ratio.square()
    kl_small = ratio_sq * (0.125 - ratio_sq / 64.0)
    kl = math.log(2.0) - F.softplus(-ratio) - ratio * torch.sigmoid(-ratio)
    return float(torch.where(ratio < 1e-3, kl_small, kl).mean())


def pair_kl(delta_r, alpha: float) -> float:
    """Mean KL in nats of each tilted pair relative to its uniform distribution."""
    if not alpha > 0.0:
        raise ValueError("Pair-KL temperature alpha must be positive")
    return _pair_kl(_reward_gaps(delta_r), alpha)


def alpha_for_pair_kl(delta_r, target_kl: float) -> float:
    """Find the positive finite tilt temperature that attains the requested empirical KL."""
    gaps = _reward_gaps(delta_r)
    max_kl = math.log(2.0) * float(torch.count_nonzero(gaps)) / gaps.numel()
    if not 0.0 < target_kl < max_kl:
        raise ValueError(f"Target pair-KL must be strictly between 0 and {max_kl:.8g} nats for these gaps")

    alpha_min, alpha_max = math.ulp(0.0), torch.finfo(torch.float64).max
    if not _pair_kl(gaps, alpha_min) >= target_kl >= _pair_kl(gaps, alpha_max):
        raise ValueError("Target pair-KL requires a temperature outside the float64 range")
    lo, hi = math.log(alpha_min), math.log(alpha_max)
    for _ in range(64):
        mid = (lo + hi) / 2.0
        alpha = math.exp(mid)
        if _pair_kl(gaps, alpha) > target_kl:
            lo = mid
        else:
            hi = mid
    return math.exp((lo + hi) / 2.0)


# ----------------------------------------------------------------------------- shared diagnostics
@torch.no_grad()
def edit_stats(vtw, vrw, vtl, vrl, vbw, vbl, beta: float):
    dw, dl = vtw - vrw, vtl - vrl
    return dict(dv_rms=torch.sqrt(0.5 * (dmean(dw**2) + dmean(dl**2))),
                free_term=beta * (dmean(dl**2) - dmean(dw**2)),        # what PNAPO adds on top of v0.1's margin
                adv_margin=v01_margin(vtw, vrw, vtl, vrl, vbw, vbl, 1.0),
                dpo_margin=-(s_score(vtw, vrw, vbw) - s_score(vtl, vrl, vbl)))
