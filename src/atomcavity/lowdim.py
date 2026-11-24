"""A conventional, low-dimensional parametrization of the nanobeam for the same objective (``optimize.py
--lowdim``): which share of a design's gain a handful of global parameters reach, against the full per-cell freedom.

The search moves six global parameters about a starting cavity (its physical layout after the start's re-pin):

    ln_s    conformal scale of every lattice constant and hole axis (the re-pin knob)
    ln_h    size of every hole (both axes)
    eps     hole ellipticity, sx exp(eps/2) and sy exp(-eps/2) at a fixed area
    taper   depth of the lattice-constant taper, a_i = a_ref - (1 + taper)(a_ref - a0_i), with a_ref the outer mirror
            period of each side of the defect
    dw_um   uniform change of the beam half-width over the patterned span (the feeder and the back keep 410 nm)
    ln_e    size of the first kept hole on the waveguide side (a continuous version of removing a mirror period)

theta(phi) = theta0 + [inv_sigmoid(phys(phi)) - inv_sigmoid(phys(0))], so phi = 0 is the start exactly, and the
gradient of the loss in phi is J^T dL/dtheta (autograd through the map).
"""
from __future__ import annotations

import math

import torch

from .constants import A_BOUNDS, ABSENT_CELLS, N_CELLS, SX_BOUNDS, SY_BOUNDS, W_HALF_BOUNDS
from .geometry import inv_sigmoid_bounded_t
from .seed import CENTER_LEFT_IDX

NAMES = ('ln_s', 'ln_h', 'eps', 'taper', 'dw_um', 'ln_e')
SCALE = (1e-3, 0.01, 0.02, 0.02, 0.002, 0.03)       # one unit step of the search (the role of one Adam step)
BOUNDS = {'a': A_BOUNDS, 'sx': SX_BOUNDS, 'sy': SY_BOUNDS, 'w': W_HALF_BOUNDS, 'wf': W_HALF_BOUNDS}


class LowDim:
    """The map phi -> theta about the starting design ``theta0`` of the geometry ``geo``.

    Args:
        geo (CavityGeometry): the run's geometry (its kept cells set the first hole on the waveguide side).
        theta0 (dict): the starting theta (all 86 cells and the fine knots).
        phi (sequence, optional): the current point (zeros: the start).
    """

    def __init__(self, geo, theta0, phi=None):
        self.geo = geo
        self.theta0 = {k: v.detach().clone().to('cpu', torch.float64) for k, v in theta0.items()}
        full = geo.to_physical_full(self.theta0)
        self.p0 = {k: full[k].detach().clone() for k in ('a', 'sx', 'sy', 'w', 'wf')}
        side = torch.arange(N_CELLS) <= CENTER_LEFT_IDX
        a0 = self.p0['a']
        self.a_ref = torch.where(side, a0[ABSENT_CELLS[-1] + 1], a0[N_CELLS - 1])
        self.first = int(geo.keep[0])
        self.frozen = torch.zeros(N_CELLS, dtype=torch.bool)
        self.frozen[ABSENT_CELLS] = True
        self.phi = torch.zeros(len(NAMES), dtype=torch.float64) if phi is None else \
            torch.as_tensor(phi, dtype=torch.float64).clone()
        self._u0 = {k: v.detach() for k, v in self._unconstrained(torch.zeros(len(NAMES), dtype=torch.float64)).items()}

    def _phys(self, phi):
        s, h, eps, t, dw, e = (torch.exp(phi[0]), torch.exp(phi[1]), phi[2], phi[3], phi[4], torch.exp(phi[5]))
        a = s * (self.a_ref - (1.0 + t) * (self.a_ref - self.p0['a']))
        f = torch.ones(N_CELLS, dtype=torch.float64)
        f = torch.where(torch.arange(N_CELLS) == self.first, e * f, f)
        sx = torch.where(self.frozen, self.p0['sx'], s * h * torch.exp(0.5 * eps) * self.p0['sx'] * f)
        sy = torch.where(self.frozen, self.p0['sy'], s * h * torch.exp(-0.5 * eps) * self.p0['sy'] * f)
        return {'a': a, 'sx': sx, 'sy': sy, 'w': self.p0['w'] + dw, 'wf': self.p0['wf'] + dw}

    def _unconstrained(self, phi):
        return {k: inv_sigmoid_bounded_t(v, *BOUNDS[k]) for k, v in self._phys(phi).items()}

    def theta_of(self, phi):
        """theta (float64, on the CPU) at phi; differentiable in phi."""
        u = self._unconstrained(phi)
        return {k: self.theta0[k] + (u[k] - self._u0[k]) for k in u}

    def set_(self, theta, phi=None):
        """theta <- theta(phi) in place (phi: the new point, or the current one)."""
        if phi is not None:
            self.phi = torch.as_tensor(phi, dtype=torch.float64).clone()
        with torch.no_grad():
            th = self.theta_of(self.phi)
            for k in th:
                theta[k].copy_(th[k].to(theta[k].device, theta[k].dtype))

    def rescale_(self, theta, s):
        """The re-pin's conformal rescale by s, as a step of ln_s (theta follows)."""
        self.phi = self.phi.clone()
        self.phi[0] += math.log(float(s))
        self.set_(theta)

    def grad(self, g_theta):
        """dL/dphi = J^T dL/dtheta at the current point."""
        p = self.phi.clone().requires_grad_(True)
        th = self.theta_of(p)
        keys = [k for k in th if g_theta.get(k) is not None]
        gs = torch.autograd.grad([th[k] for k in keys], p,
                                 grad_outputs=[g_theta[k].detach().to('cpu', torch.float64) for k in keys])
        return gs[0].detach()

    def state(self):
        return {'phi': self.phi.tolist(), 'theta0': {k: v.clone() for k, v in self.theta0.items()}, 'names': NAMES}

    @classmethod
    def from_state(cls, geo, st):
        return cls(geo, st['theta0'], st['phi'])

    def describe(self, phi=None):
        p = self.phi if phi is None else phi
        return (f's={math.exp(float(p[0])):.5f} h={math.exp(float(p[1])):.4f} eps={float(p[2]):+.4f} '
                f'taper={float(p[3]):+.4f} dw={1e3 * float(p[4]):+.2f}nm e={math.exp(float(p[5])):.4f}')
