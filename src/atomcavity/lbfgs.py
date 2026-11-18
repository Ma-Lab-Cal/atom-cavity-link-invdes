"""Monotone L-BFGS for the design loop: a step is taken only when it lowers the loss, so the last accepted iterate is
the best one.

Each iteration of the design loop evaluates one point (ring-down, forward and adjoint give the loss and its gradient
together), so the line search is a state machine the loop drives: ``trial()`` is the next point to evaluate and
``report()`` takes its loss and gradient. A trial is accepted on the Armijo condition; otherwise the search backtracks
along the same direction to the minimiser of the cubic through the two ends' values and slopes, kept within [0.1, 0.5]
of the rejected step. The direction is the L-BFGS one (two-loop recursion, H0 = s.y / y.y of the newest pair).

The search runs in scaled coordinates z = theta / scale (the driver uses one Adam learning rate per leaf group as the
scale, so a unit step is the size of one Adam step) with a trust radius on the largest component of the step: it
doubles after a step that hit the radius and whose decrease matched the model (rho >= 0.75), halves after a poor one
(rho < 0.25) and shrinks to the backtracked step after a rejection. The search has converged when no step longer than
``delta_min`` lowers the loss.

The rate objective has two branches: below the visibility target the loss is 20 + 100 (V_target - V_max), above
every feasible loss. Crossing into the feasible set clears the curvature memory and resets the radius; a trial that
leaves it is rejected like any other worse point, and no pair or interpolation ever mixes the branches.

When the atom box moves to another antinode the loss itself changes, so the driver asks for the accepted point to be
scored once more at the new site (``reanchor``) before the next trial: the lower of the two losses is kept, and with it
its site. Pairs whose two ends saw the atom at different sites are skipped.

Every reported loss must belong to the point reported with it. The driver re-pins a trial whose resonance is off D2
and measures the rescaled design again before its forward pass, then reports the rescaled point; version 1 of the
driver rescaled after the ring-down, so its losses mixed two designs and every trial near the accepted point was
compared with a loss no nearby point has. A search resumed from such a state first scores its accepted point again
(``rebase``) and adopts the result, better or worse.
"""
from __future__ import annotations

import math

import torch


def _cubic_min(t, f0, d0, f1, d1):
    """Minimiser on [0, t] of the cubic with values f0, f1 and slopes d0, d1 at 0 and t (None if it has none)."""
    if not t > 0.0:
        return None
    a = d0 + d1 - 3.0 * (f1 - f0) / t
    r = a * a - d0 * d1
    if not math.isfinite(r) or r < 0.0:
        return None
    b = math.sqrt(r)
    den = d1 - d0 + 2.0 * b
    if den == 0.0:
        return None
    x = t - t * (d1 + b - a) / den
    return x if math.isfinite(x) else None


class MonotoneLBFGS:
    """Line-search L-BFGS on a flat float64 vector; see the module docstring.

    Args:
        active (bool tensor): Coordinates the search may move (the others keep the starting point's values).
        m (int): Curvature pairs kept.
        delta0, delta_max, delta_min (float): First, largest and smallest trust radius (max |step component|).
        c1 (float): Armijo constant.
        max_backtracks (int): Rejections along one direction before it is replaced by steepest descent.
    """

    VERSION = 2     # 1: the driver re-pinned trials after their ring-down (the stored loss is not the point's own)

    def __init__(self, active, m=20, delta0=1.0, delta_max=8.0, delta_min=0.02, c1=1e-4, max_backtracks=5):
        self.active = active.to('cpu', torch.float64)
        self.m, self.delta0, self.delta_max, self.delta_min = int(m), float(delta0), float(delta_max), float(delta_min)
        self.c1, self.max_backtracks = float(c1), int(max_backtracks)
        self.x = self.f = self.g = self.branch = self.site = None     # the accepted point
        self.S, self.Y = [], []
        self.delta = self.delta0
        self.d, self.t, self.qn, self.capped, self.n_bt, self.delta_dir = None, 0.0, False, True, 0, self.delta
        self.n_accepted, self.status = 0, 'start'               # start | search | anchor | rebase | converged
        self.t_saved = self.anchor_from = self.declined = None          # reanchor: step, old site, a site found worse
        self.rebase_from = self.rebase_t = None                         # rebase: the status and step it interrupted
        self.version = self.VERSION

    # ── the point to evaluate next ──────────────────────────────────────────────────────────────────────────────
    def trial(self):
        """z of the next evaluation (None before the first one: evaluate the starting point as it is)."""
        return None if self.x is None else self.x + self.t * self.d

    def _direction(self):
        """New search direction and first step from the accepted point; sets status 'converged' on a zero gradient."""
        g = self.g * self.active
        q, al = g.clone(), []
        for s, y in zip(reversed(self.S), reversed(self.Y)):
            a = float(s @ q) / float(y @ s)
            q -= a * y
            al.append(a)
        if self.S:
            q *= float(self.S[-1] @ self.Y[-1]) / float(self.Y[-1] @ self.Y[-1])
        for (s, y), a in zip(zip(self.S, self.Y), reversed(al)):
            q += s * (a - float(y @ q) / float(y @ s))
        d = -q * self.active
        self.qn = bool(self.S)
        if self.qn and not float(g @ d) < -1e-12 * float(g.norm() * d.norm()):     # not a descent direction
            self.S.clear(); self.Y.clear()
            d, self.qn = -g, False
        dinf = float(d.abs().max())
        if not dinf > 0.0:
            self.status = 'converged'
            self.d, self.t = torch.zeros_like(g), 0.0
            return
        self.t = min(1.0, self.delta / dinf) if self.qn else self.delta / dinf
        self.capped = (not self.qn) or self.t < 1.0
        self.d, self.n_bt, self.status, self.delta_dir = d, 0, 'search', self.delta

    def reanchor(self, old_site):
        """Score the accepted point once more before the next trial: its loss has changed (the atom box moved away
        from ``old_site``). The next report keeps the lower loss: the new one, with its gradient and a new direction
        (event 'anchor'), or the old one (event 'anchor_declined': the caller moves the atom back to ``anchor_from``)."""
        self.t_saved, self.t, self.anchor_from, self.status = self.t, 0.0, old_site, 'anchor'

    def rebase(self):
        """Score the accepted point once more and adopt the result, better or worse: its stored loss came from another
        scoring (a resumed version-1 state). The next trial is the accepted point; the next report is event 'rebase'
        (it replaces the accepted point, keeps the curvature memory and gives a new direction) or, if it has no usable
        loss, 'rebase_failed' (the interrupted status and step are restored). A converged search reopens with the
        radius at least delta0; an interrupted reanchor is dropped by a successful rebase."""
        if self.status == 'converged':
            self.delta = max(self.delta, self.delta0)
        self.rebase_from, self.rebase_t, self.t, self.status = self.status, self.t, 0.0, 'rebase'

    # ── the result of an evaluation ─────────────────────────────────────────────────────────────────────────────
    def report(self, z, f, g, branch=None, site=None, ok=True):
        """Take the loss f and gradient g (both in z coordinates) at the evaluated point z (the trial, or after
        ``rebase`` the rescaled accepted point). Returns a dict: event ('start', 'accept', 'restart' on entering a new
        branch, 'reject'; after ``reanchor`` 'anchor' or 'anchor_declined'; after ``rebase`` 'rebase' or
        'rebase_failed'), accepted, step (largest |component| of z - x), rho, delta, pairs, and note (why a pair was
        skipped)."""
        z = z.to('cpu', torch.float64)
        ok = bool(ok) and f is not None and math.isfinite(f) and g is not None and bool(torch.isfinite(g).all())
        g = g.to('cpu', torch.float64) * self.active if ok else None
        if self.x is None:
            if not ok:
                raise ValueError('the starting point has no finite loss and gradient')
            self.x, self.f, self.g, self.branch, self.site = z, float(f), g, branch, site
            self.n_accepted = 1
            self._direction()
            return dict(event='start', accepted=True, step=0.0, rho=None, delta=self.delta, pairs=0, note='')
        s = (z - self.x) * self.active
        step = float(s.abs().max())
        if self.status == 'rebase':
            if ok:
                note = f'loss {float(f) - self.f:+.2e}'
                if branch != self.branch:            # the rescale put the point on the other branch of the loss
                    self.S.clear(); self.Y.clear()
                    self.delta, note = self.delta0, note + '; new branch: memory cleared, radius reset'
                self.x, self.f, self.g, self.branch, self.site = z, float(f), g, branch, site
                self._direction()
                return dict(event='rebase', accepted=True, step=step, rho=None, delta=self.delta, pairs=len(self.S),
                            note=note)
            self.status, self.t = self.rebase_from, self.rebase_t
            return dict(event='rebase_failed', accepted=False, step=step, rho=None, delta=self.delta,
                        pairs=len(self.S), note='no usable loss/gradient: the old point is kept')
        if self.status == 'anchor':
            self.status = 'search'
            if ok and float(f) <= self.f:
                note = ''
                if branch != self.branch:            # the new site puts the point on the other branch of the loss
                    self.S.clear(); self.Y.clear()
                    self.delta, note = self.delta0, 'new branch: memory cleared, radius reset'
                self.x, self.f, self.g, self.branch, self.site = z, float(f), g, branch, site
                self._direction()
                return dict(event='anchor', accepted=True, step=step, rho=None, delta=self.delta, pairs=len(self.S),
                            note=note)
            self.t = self.t_saved
            return dict(event='anchor_declined', accepted=False, step=step, rho=None, delta=self.delta,
                        pairs=len(self.S), note='the old site scores better')
        if self.status != 'search':
            raise RuntimeError(f'report() in state {self.status!r}')
        gd = float(self.g @ self.d)
        dinf = float(self.d.abs().max())
        if ok and float(f) <= self.f + self.c1 * self.t * gd:
            rho, note = None, ''
            if branch != self.branch:                 # a new branch of the loss: forget the old one's curvature
                self.S.clear(); self.Y.clear()
                self.delta, event = self.delta0, 'restart'
            else:
                event = 'accept'
                pred = gd * self.t * ((1.0 - 0.5 * self.t) if self.qn else 1.0)    # quadratic (linear) model
                rho = (float(f) - self.f) / pred if pred < 0.0 else None
                if rho is not None and rho >= 0.75 and self.capped:
                    self.delta = min(2.0 * self.delta, self.delta_max)
                elif rho is not None and rho < 0.25:      # the proposed step, not z - x (a re-pin adds to that)
                    self.delta = max(0.5 * self.t * dinf, self.delta_min)
                y = g - self.g
                sy = float(s @ y)
                if site != self.site:
                    note = 'pair skipped (atom site moved)'
                elif sy > 1e-10 * float(s.norm() * y.norm()):
                    self.S.append(s); self.Y.append(y)
                    del self.S[:len(self.S) - self.m], self.Y[:len(self.Y) - self.m]
                else:
                    note = f'pair skipped (s.y = {sy:.2e})'
            self.x, self.f, self.g, self.branch, self.site = z, float(f), g, branch, site
            self.n_accepted += 1
            self._direction()
            return dict(event=event, accepted=True, step=step, rho=rho, delta=self.delta, pairs=len(self.S), note=note)

        # rejected: backtrack along d (cubic on both ends when the trial is on the same branch), or give up on d
        self.n_bt += 1
        t_new = None
        if ok and branch == self.branch:
            t_new = _cubic_min(self.t, self.f, gd, float(f), float(g @ self.d))
        t_new = 0.25 * self.t if t_new is None else min(max(t_new, 0.1 * self.t), 0.5 * self.t)
        note = '' if ok and branch == self.branch else ('other branch' if ok else 'no usable loss/gradient')
        if self.qn and (self.n_bt > self.max_backtracks or t_new * dinf < self.delta_min):
            # the quasi-Newton direction failed: steepest descent at half the radius this direction started with,
            # before the search may call itself converged
            self.S.clear(); self.Y.clear()
            self.delta = max(0.5 * self.delta_dir, 2.0 * self.delta_min)
            self._direction()
            note = (note + '; ' if note else '') + 'memory cleared, steepest descent'
        elif t_new * dinf < self.delta_min:
            self.status, self.t = 'converged', 0.0
        else:
            self.t = t_new
            self.delta = t_new * dinf
        return dict(event='reject', accepted=False, step=step, rho=None, delta=self.delta, pairs=len(self.S),
                    note=note)

    # ── checkpoints ─────────────────────────────────────────────────────────────────────────────────────────────
    _KEYS = ('m', 'delta0', 'delta_max', 'delta_min', 'c1', 'max_backtracks', 'x', 'f', 'g', 'branch', 'site', 'S',
             'Y', 'delta', 'd', 't', 'qn', 'capped', 'n_bt', 'delta_dir', 'n_accepted', 'status', 'active', 't_saved',
             'anchor_from', 'declined', 'rebase_from', 'rebase_t', 'version')
    _DEFAULTS = {'rebase_from': None, 'rebase_t': None, 'version': 1}       # keys a version-1 state does not have

    def state_dict(self):
        return {'lbfgs': True, **{k: getattr(self, k) for k in self._KEYS}}

    def load_state_dict(self, sd):
        if not sd.get('lbfgs'):
            raise ValueError('not an L-BFGS state (the checkpoint was written by another optimizer)')
        for k in self._KEYS:
            setattr(self, k, sd[k] if k in sd or k not in self._DEFAULTS else self._DEFAULTS[k])
