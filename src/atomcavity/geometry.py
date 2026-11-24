"""Design parametrization: unconstrained theta -> physical nanobeam layout.

theta holds one leaf per seed cell for the lattice constant 'a', the hole axes 'sx' (along the beam) and 'sy'
(across it) and the beam half-width knot 'w', plus 'wf', a band of finer half-width knots around the trap. Each leaf
is mapped to its physical range by a sigmoid. A device is a subset of the 86 seed cells (``keep``), translated by
``x_shift_um`` so that the simulation domain can be centred on it.

The beam half-width is a normalised Gaussian-RBF blend of the knot values, held at W0/2 outside the patterned span:

    w(x) = W0/2 + env(x) [sum_i K_e(x - p_i)(w_i - W0/2) + sum_j K_f(x - xf_j)(wf_j - W0/2)]
                        / [sum_i K_e(x - p_i)            + sum_j K_f(x - xf_j)]

Holes are exact ellipses centred on the beam axis.
"""
from __future__ import annotations

import numpy as np
import torch

from .constants import (A_BOUNDS, SIGMA_EDGE_UM, SX_BOUNDS, SY_BOUNDS, W0_UM, W_HALF_BOUNDS, ABSENT_CELLS,
                        OPTIM_MASK_SX, OPTIM_MASK_SY)
from .seed import CENTER_LEFT_IDX, N_CELLS, N_TABLE, load_seed

N_FINE_DEFAULT = 17            # fine knots across +-1 um of the trap (125 nm spacing)
FINE_SIGMA_FRAC = 0.5          # fine-kernel width as a fraction of the fine spacing


def sigmoid_bounded(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return lo + (hi - lo) * torch.sigmoid(x)


def inv_sigmoid_bounded_np(v, lo: float, hi: float, eps: float = 1e-6) -> np.ndarray:
    v = np.clip((np.asarray(v, float) - lo) / (hi - lo), eps, 1 - eps)
    return np.log(v / (1 - v))


def inv_sigmoid_bounded_t(v: torch.Tensor, lo: float, hi: float, eps: float = 1e-6) -> torch.Tensor:
    v = ((v - lo) / (hi - lo)).clamp(eps, 1 - eps)
    return torch.log(v / (1 - v))


def _rbf_kernel(dx: torch.Tensor, sigma: float) -> torch.Tensor:
    return torch.exp(-dx * dx / (2.0 * sigma * sigma))


def _envelope(x: torch.Tensor, x_first: float, x_last: float) -> torch.Tensor:
    """Smooth taper that forces w -> W0/2 outside [x_first - 0.3, x_last + 0.3] um."""
    return torch.sigmoid((x - (x_first - 0.3)) / 0.1) * torch.sigmoid(((x_last + 0.3) - x) / 0.1)


def parse_cells(keep: str) -> list[int]:
    """Cell list from a range spec such as '4-69' or '6-39,41'."""
    out = set()
    for tok in (t.strip() for t in keep.split(',') if t.strip()):
        if '-' in tok:
            a, b = (int(v) for v in tok.split('-'))
            out.update(range(a, b + 1))
        else:
            out.add(int(tok))
    return sorted(out)


class CavityGeometry:
    """theta <-> layout for a device made of the seed cells ``keep``, translated by ``x_shift_um``.

    Args:
        device, dtype: Torch device and dtype.
        keep (list[int]): Seed cells to keep; must contain the defect pair (25, 26). The sub-120-nm cells 0-3 are
            dropped automatically (they are solid feeder).
        x_shift_um (float): Translation of the whole device, um.
        antinode_x_um (float): Trap antinode in the unshifted seed frame, um (centre of the fine-knot band).
        n_fine (int), half_span_um (float): Number of fine knots and the half-width of their band.
    """

    def __init__(self, device='cpu', dtype=torch.float64, keep=None, x_shift_um=0.0, antinode_x_um=-0.288,
                 n_fine=N_FINE_DEFAULT, half_span_um=1.0):
        self.device, self.dtype = device, dtype
        keep = sorted({int(i) for i in (range(N_CELLS) if keep is None else keep)} - set(ABSENT_CELLS))
        if CENTER_LEFT_IDX not in keep or CENTER_LEFT_IDX + 1 not in keep:
            raise ValueError(f'keep must include the defect pair {CENTER_LEFT_IDX}, {CENTER_LEFT_IDX + 1}')
        self.keep = keep
        self._keep_t = torch.tensor(keep, dtype=torch.long, device=device)
        self._jc = keep.index(CENTER_LEFT_IDX)
        self.x_shift_um = float(x_shift_um)
        self.antinode_x_um = float(antinode_x_um) + self.x_shift_um
        self.n_fine, self.half_span_um = int(n_fine), float(half_span_um)
        xf = np.linspace(self.antinode_x_um - self.half_span_um, self.antinode_x_um + self.half_span_um, self.n_fine)
        self.xf = torch.tensor(xf, dtype=dtype, device=device)
        self.sigma_fine = FINE_SIGMA_FRAC * (2.0 * self.half_span_um) / max(self.n_fine - 1, 1)
        self._Rtab = torch.ones(len(keep), N_TABLE, dtype=dtype, device=device)    # exact ellipses
        self.jitter = None     # fabrication disorder: per-hole offsets of the centres and axes (set_jitter)

    # ── theta ────────────────────────────────────────────────────────────────────────────────────────────────────
    def init_theta(self, requires_grad: bool = True) -> dict:
        """theta whose physical values are the seed (all 86 cells), with a flat W0/2 width profile."""
        seed = load_seed()

        def leaf(v, lo, hi):
            return torch.tensor(inv_sigmoid_bounded_np(v, lo, hi), dtype=self.dtype, device=self.device,
                                requires_grad=requires_grad)
        w0_half = W0_UM / 2.0
        return {'a': leaf(seed['a'], *A_BOUNDS), 'sx': leaf(seed['sx'], *SX_BOUNDS),
                'sy': leaf(seed['sy'], *SY_BOUNDS), 'w': leaf(np.full(N_CELLS, w0_half), *W_HALF_BOUNDS),
                'wf': leaf(np.full(self.n_fine, w0_half), *W_HALF_BOUNDS)}

    def to_physical_full(self, theta: dict) -> dict:
        """Physical values of all 86 cells (and the fine knots)."""
        phys = {'a': sigmoid_bounded(theta['a'], *A_BOUNDS), 'sx': sigmoid_bounded(theta['sx'], *SX_BOUNDS),
                'sy': sigmoid_bounded(theta['sy'], *SY_BOUNDS), 'w': sigmoid_bounded(theta['w'], *W_HALF_BOUNDS)}
        if 'wf' in theta:
            phys['wf'] = sigmoid_bounded(theta['wf'], *W_HALF_BOUNDS)
        return phys

    def to_physical(self, theta: dict) -> dict:
        """Physical values of the kept cells (a, sx, sy, w) and the fine knots (wf)."""
        phys = self.to_physical_full(theta)
        for k in ('a', 'sx', 'sy', 'w'):
            phys[k] = phys[k].index_select(0, self._keep_t)
        return phys

    def positions(self, a_phys: torch.Tensor) -> torch.Tensor:
        """Hole centres from the kept periods, centred on the defect pair, then shifted."""
        x = torch.cumsum(a_phys, 0) - a_phys / 2.0
        j = self._jc
        return x - (x[j] + x[j + 1]) / 2.0 + self.x_shift_um

    # ── beam edge ────────────────────────────────────────────────────────────────────────────────────────────────
    def width_profile(self, w_phys, p_phys, xg, wf_phys=None) -> torch.Tensor:
        """Half-width at xg from the per-cell knots (and the fine knots, if given)."""
        W0_half = W0_UM / 2.0
        x_first, x_last = float(p_phys[0].detach()), float(p_phys[-1].detach())
        Ke = _rbf_kernel(xg[:, None] - p_phys[None, :], SIGMA_EDGE_UM)
        if wf_phys is None:
            num = (Ke * (w_phys - W0_half)[None, :]).sum(dim=1)
            den = Ke.sum(dim=1).clamp(min=1e-30)
        else:
            Kf = _rbf_kernel(xg[:, None] - self.xf[None, :], self.sigma_fine)
            num = (Ke * (w_phys - W0_half)[None, :]).sum(dim=1) + (Kf * (wf_phys - W0_half)[None, :]).sum(dim=1)
            den = (Ke.sum(dim=1) + Kf.sum(dim=1)).clamp(min=1e-30)
        return W0_half + _envelope(xg, x_first, x_last) * (num / den)

    def layout(self, theta: dict, xg: torch.Tensor) -> dict:
        """Rasterizer input: hole centres and axes, the radius table (exact ellipses) and w(x) on xg."""
        phys = self.to_physical(theta)
        pos = self.positions(phys['a'])
        pos, sx, sy = self._jittered(pos, phys['sx'], phys['sy'])
        return {'positions': pos, 'a': phys['a'], 'sx': sx, 'sy': sy, 'radius_table': self._Rtab,
                'w_half_x': self.width_profile(phys['w'], pos.detach(), xg, phys.get('wf'))}

    def fab_layout(self, theta: dict):
        """(physical layout, width function) for the fabrication penalties. The rail penalty uses the per-cell
        knots only, as in the optimization runs."""
        phys = self.to_physical(theta)
        pos = self.positions(phys['a'])
        pos, sx, sy = self._jittered(pos, phys['sx'], phys['sy'])
        layout = {'a': phys['a'], 'sx': sx, 'sy': sy, 'w': phys['w'], 'positions': pos}
        return layout, (lambda xg: self.width_profile(phys['w'], pos.detach(), xg))

    # ── fabrication disorder ─────────────────────────────────────────────────────────────────────────────────────
    def set_jitter(self, sigma_um: float, seed: int) -> dict:
        """Independent normal errors of rms sigma_um in each kept hole's centre and in each of its semi-axes (fixed
        for the run; the full axes change by twice the semi-axis error). Returns the offsets (um)."""
        rng = np.random.default_rng(int(seed))
        n = len(self.keep)
        d = {'dx': rng.normal(0.0, sigma_um, n), 'dsx': 2.0 * rng.normal(0.0, sigma_um, n),
             'dsy': 2.0 * rng.normal(0.0, sigma_um, n)}
        self.jitter = {k: torch.tensor(v, dtype=self.dtype, device=self.device) for k, v in d.items()}
        return d

    def _jittered(self, pos, sx, sy):
        if self.jitter is None:
            return pos, sx, sy
        j = self.jitter
        return pos + j['dx'].to(pos), sx + j['dsx'].to(sx), sy + j['dsy'].to(sy)

    # ── utilities ────────────────────────────────────────────────────────────────────────────────────────────────
    def conformal_rescale_(self, theta: dict, s: float) -> None:
        """Scale every lattice constant and hole axis by s in place (the width knots are untouched)."""
        with torch.no_grad():
            full = self.to_physical_full(theta)
            for key, bounds in (('a', A_BOUNDS), ('sx', SX_BOUNDS), ('sy', SY_BOUNDS)):
                theta[key].data.copy_(inv_sigmoid_bounded_t(full[key] * s, *bounds))

    def hole_extent(self, theta: dict) -> tuple[float, float]:
        """(left edge of the first kept hole, right edge of the last), um, shifted frame."""
        with torch.no_grad():
            phys = self.to_physical(theta)
            pos = self.positions(phys['a'])
            return float(pos[0] - 0.5 * phys['sx'][0]), float(pos[-1] + 0.5 * phys['sx'][-1])

    def hole_polys(self, theta: dict, nv: int = 48) -> list[np.ndarray]:
        """Kept holes as polygons (used to build the structure the output-port mode solve sees)."""
        with torch.no_grad():
            phys = self.to_physical(theta)
            pos, sx, sy = self._jittered(self.positions(phys['a']), phys['sx'], phys['sy'])
            pos, sx, sy = pos.cpu().numpy(), sx.cpu().numpy(), sy.cpu().numpy()
        th = np.linspace(0, 2 * np.pi, nv, endpoint=False)
        return [np.column_stack([pos[i] + 0.5 * sx[i] * np.cos(th), 0.5 * sy[i] * np.sin(th)])
                for i in range(len(pos))]

    def grad_masks(self) -> dict:
        """Gradient masks over the 86 leaves: the absent cells' hole axes are frozen."""
        b = lambda m: torch.tensor(m, dtype=torch.bool, device=self.device)
        return {'a': b([True] * N_CELLS), 'sx': b(OPTIM_MASK_SX), 'sy': b(OPTIM_MASK_SY), 'w': b([True] * N_CELLS)}

    @staticmethod
    def apply_grad_masks_(theta: dict, masks: dict) -> None:
        for key, mask in masks.items():
            if theta[key].grad is not None:
                theta[key].grad.data[~mask] = 0.0
