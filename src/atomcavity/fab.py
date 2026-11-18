"""Fabrication-constraint penalties on the physical layout (um; mesh-independent, differentiable).

Barrier B(v, s) = softplus(v/s)^2 with s = PENALTY_SCALE_UM: ~0 when the constraint holds (v < 0), quadratic past it.
Hole-existence gate: gate_i = sigmoid((sqrt(sx_i sy_i) - 0.040) / 0.005), ~1 for real holes.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .constants import DEFAULT_PENALTY_CFG, PENALTY_SCALE_UM, PenaltyConfig


# ── shared primitives ─────────────────────────────────────────────────────────

def _barrier(v: torch.Tensor, s: float = PENALTY_SCALE_UM) -> torch.Tensor:
    """Softplus-squared barrier: B(v, s) = softplus(v/s)²."""
    return F.softplus(v / s) ** 2


def _gate(sx: torch.Tensor, sy: torch.Tensor) -> torch.Tensor:
    """Hole-existence gate_i = sigmoid((sqrt(sx*sy) - 0.040) / 0.005)."""
    return torch.sigmoid((torch.sqrt(sx * sy) - 0.040) / 0.005)


# ── penalty functions ──────────────────────────────────────────────────────────

def hole_axis_penalty(sx: torch.Tensor, sy: torch.Tensor,
                      thr: float = 0.120) -> torch.Tensor:
    """Penalise holes with axis < thr µm.

    Returns: scalar ≥ 0.
    """
    gate  = _gate(sx, sy)                                   # (N,)
    loss  = gate * (_barrier(thr - sx) + _barrier(thr - sy))
    return loss.sum()


def xgap_penalty(sx: torch.Tensor, sy: torch.Tensor,
                 positions: torch.Tensor,
                 thr: float = 0.120) -> torch.Tensor:
    """Penalise inter-hole x-gaps < thr µm.

    Gap_i = (p_{i+1} - p_i) - (sx_i + sx_{i+1}) / 2
    Returns: scalar ≥ 0.
    """
    gate  = _gate(sx, sy)                                   # (N,)
    gi    = gate[:-1] * gate[1:]                            # (N-1,)
    gaps  = (positions[1:] - positions[:-1]) - (sx[:-1] + sx[1:]) / 2.0
    loss  = gi * _barrier(thr - gaps)
    return loss.sum()


def rail_penalty(sx: torch.Tensor, sy: torch.Tensor,
                 positions: torch.Tensor,
                 width_profile_fn,
                 thr: float = 0.120) -> torch.Tensor:
    """Penalise rail margin < thr µm.

    Rail_i = softmin_x∈{p_i, p_i±0.35·sx_i}(w_half(x)) - sy_i/2
    softmin uses β=1000 to approximate min differentiably.

    width_profile_fn(xg) → w_half (Nx,)
    Returns: scalar ≥ 0.
    """
    beta = 1000.0
    gate = _gate(sx, sy)                                    # (N,)

    # 3 probe x-locations per cell: [p_i - 0.35*sx_i, p_i, p_i + 0.35*sx_i]
    frac = 0.35
    x_left  = positions - frac * sx                        # (N,)
    x_ctr   = positions                                    # (N,)
    x_right = positions + frac * sx                        # (N,)
    x_probe = torch.stack([x_left, x_ctr, x_right], dim=1)  # (N,3)
    x_flat  = x_probe.reshape(-1)                           # (3N,)

    w_flat  = width_profile_fn(x_flat)                      # (3N,)
    w3      = w_flat.reshape(-1, 3)                         # (N,3)

    # softmin over the 3 probe points per cell
    rail_w  = -torch.logsumexp(-beta * w3, dim=1) / beta   # (N,) ≈ min w_half
    rail    = rail_w - sy / 2.0                             # (N,) margin
    loss    = gate * _barrier(thr - rail)
    return loss.sum()


def smoothness_a(a: torch.Tensor, weight: float = 0.01) -> torch.Tensor:
    """Second-difference smoothness of lattice constants.

    L = weight · Σ(Δ²a)² / mean(a)²
    """
    d2a = a[2:] - 2 * a[1:-1] + a[:-2]
    a0  = a.mean()
    return weight * (d2a ** 2).sum() / (a0 ** 2)


def smoothness_w(w_phys: torch.Tensor, weight: float = 0.01) -> torch.Tensor:
    """Second-difference smoothness of half-width knots.

    L = weight · Σ(Δ²w)² / (0.01)²
    Normaliser 0.01 µm chosen to give O(1) scale for typical knot variations.
    """
    d2w = w_phys[2:] - 2 * w_phys[1:-1] + w_phys[:-2]
    return weight * (d2w ** 2).sum() / (0.01 ** 2)


# ── total penalty ──────────────────────────────────────────────────────────────

def total_penalty(layout_phys: dict, width_profile_fn, cfg: PenaltyConfig = None) -> tuple:
    """Compute weighted total penalty + a breakdown dict.

    Args:
        layout_phys       - dict with keys a, sx, sy, w (physical µm tensors)
                            AND positions (from parametrisation)
        width_profile_fn  - callable(xg: Tensor) → w_half (Nx,)
        cfg               - PenaltyConfig (defaults to DEFAULT_PENALTY_CFG)

    Returns:
        (total_scalar, breakdown_dict)
    """
    if cfg is None:
        cfg = DEFAULT_PENALTY_CFG

    sx  = layout_phys['sx']
    sy  = layout_phys['sy']
    a   = layout_phys['a']
    w   = layout_phys['w']
    pos = layout_phys['positions']

    breakdown = {}
    total = torch.zeros(1, dtype=sx.dtype, device=sx.device).squeeze()

    if cfg.hole_axis.enabled:
        v = cfg.hole_axis.weight * hole_axis_penalty(sx, sy, cfg.hole_axis.threshold_um)
        breakdown['hole_axis'] = v
        total = total + v

    if cfg.x_gap.enabled:
        v = cfg.x_gap.weight * xgap_penalty(sx, sy, pos, cfg.x_gap.threshold_um)
        breakdown['x_gap'] = v
        total = total + v

    if cfg.rail.enabled:
        v = cfg.rail.weight * rail_penalty(sx, sy, pos, width_profile_fn, cfg.rail.threshold_um)
        breakdown['rail'] = v
        total = total + v

    if cfg.smooth_a.enabled:
        v = smoothness_a(a, cfg.smooth_a.weight)
        breakdown['smooth_a'] = v
        total = total + v

    if cfg.smooth_w.enabled:
        v = smoothness_w(w, cfg.smooth_w.weight)
        breakdown['smooth_w'] = v
        total = total + v

    breakdown['total'] = total
    return total, breakdown
