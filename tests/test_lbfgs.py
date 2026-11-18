"""Monotone L-BFGS of the design loop (lbfgs.py) on analytic functions, driven the way optimize.py drives it: one
evaluation (loss and gradient) per iteration."""
import io
import math

import torch

from atomcavity.lbfgs import MonotoneLBFGS


def _run(fun, x0, n_eval, active=None, branch_of=None, **kw):
    """Drive the search for n_eval evaluations; returns (search, rows of (event, f, accepted))."""
    x0 = torch.as_tensor(x0, dtype=torch.float64)
    lb = MonotoneLBFGS(torch.ones_like(x0, dtype=torch.bool) if active is None else active, **kw)
    z, rows = x0.clone(), []
    for _ in range(n_eval):
        f, g = fun(z)
        ev = lb.report(z, f, g, branch=None if branch_of is None else branch_of(z))
        rows.append((ev['event'], f, ev['accepted']))
        if lb.status == 'converged':
            break
        z = lb.trial()
    return lb, rows


def _accepted_losses(rows):
    return [f for e, f, a in rows if a]


def test_ill_conditioned_quadratic_converges_monotonically():
    n = 40
    h = torch.logspace(0, 4, n, dtype=torch.float64)                 # curvatures 1 ... 1e4
    xs = torch.linspace(-3, 3, n, dtype=torch.float64)

    def fun(z):
        r = z - xs
        return float(0.5 * (h * r * r).sum()), h * r

    lb, rows = _run(fun, torch.zeros(n), 120, delta0=1.0, delta_max=8.0, delta_min=1e-9)
    acc = _accepted_losses(rows)
    assert all(b <= a for a, b in zip(acc, acc[1:]))                  # never accepts a worse point
    assert lb.f < 1e-5 * acc[0]                                       # (Adam on g / (|g| + 1), lr 1: 1.2e-3 at best)


def test_rosenbrock():
    def fun(z):
        x, y = float(z[0]), float(z[1])
        f = (1 - x) ** 2 + 100 * (y - x * x) ** 2
        return f, torch.tensor([-2 * (1 - x) - 400 * x * (y - x * x), 200 * (y - x * x)], dtype=torch.float64)

    lb, rows = _run(fun, [-1.2, 1.0], 200, delta0=0.5, delta_max=4.0, delta_min=1e-10)
    acc = _accepted_losses(rows)
    assert all(b <= a for a, b in zip(acc, acc[1:]))
    assert lb.f < 1e-10 and len(rows) < 120


def test_two_branch_rate_objective():
    """Shaped like the rate objective: infeasible loss 20 + 100 (V_t - V(x)) until V(x) reaches V_t, then -ln R
    with R -> 0 at the boundary (a barrier); the search must enter the feasible set and never leave it."""
    V_t = 0.95
    c = torch.tensor([3.0, -2.0, 1.0, 0.5], dtype=torch.float64)

    def parts(z):
        z = z.detach().clone().requires_grad_(True)
        V = 1.0 - 0.1 * torch.exp(-0.3 * (z * c).sum()) - 0.01 * (z * z).sum()
        if float(V) < V_t:
            L = 20.0 + 100.0 * (V_t - V)
        else:
            R = (V - V_t) * torch.exp(-0.05 * ((z - 2.0) ** 2).sum()) * 1e3
            L = -torch.log(R)
        L.backward()
        return float(L), z.grad.detach(), bool(float(V) >= V_t)

    lb, rows = _run(lambda z: parts(z)[:2], torch.full((4,), -2.0), 150, branch_of=lambda z: parts(z)[2],
                    delta0=0.2, delta_max=2.0, delta_min=1e-9)
    acc = _accepted_losses(rows)
    assert acc[0] > 20.0 and lb.f < 20.0 and lb.branch                # started infeasible, ends feasible
    assert sum(e == 'restart' for e, _, _ in rows) == 1               # one branch change, memory cleared there
    assert all(b <= a for a, b in zip(acc, acc[1:]))
    first_feas = next(i for i, (e, f, a) in enumerate(rows) if a and f < 20.0)
    assert all(f < 20.0 for e, f, a in rows[first_feas:] if a)        # never accepts an infeasible point again


def test_inactive_coordinates_do_not_move():
    def fun(z):
        return float(((z - 1.0) ** 2).sum()), 2 * (z - 1.0)

    active = torch.tensor([True, False, True, False])
    lb, _ = _run(fun, torch.zeros(4), 40, active=active, delta_min=1e-9)
    assert lb.x[1] == 0.0 and lb.x[3] == 0.0 and abs(float(lb.x[0]) - 1.0) < 1e-6


def test_resume_reproduces_the_trajectory():
    n = 12
    h = torch.logspace(0, 2, n, dtype=torch.float64)

    def fun(z):
        return float(0.5 * (h * (z - 1) ** 2).sum() + 0.1 * (z ** 4).sum()), h * (z - 1) + 0.4 * z ** 3

    def drive(lb, z, k):
        out = []
        for _ in range(k):
            f, g = fun(z)
            lb.report(z, f, g)
            z = lb.trial()
            out.append(z.clone())
        return z, out

    a = MonotoneLBFGS(torch.ones(n, dtype=torch.bool))
    z, _ = drive(a, torch.zeros(n, dtype=torch.float64), 8)
    buf = io.BytesIO()
    torch.save({'opt': a.state_dict(), 'theta': z}, buf)
    buf.seek(0)
    ck = torch.load(buf, weights_only=False)
    b = MonotoneLBFGS(torch.ones(n, dtype=torch.bool))
    b.load_state_dict(ck['opt'])
    _, ta = drive(a, z, 10)
    _, tb = drive(b, ck['theta'], 10)
    assert all(torch.equal(p, q) for p, q in zip(ta, tb))


def test_rejected_trial_backtracks_and_does_not_move():
    """A trial that raises the loss is not accepted: the accepted point stays and the next trial is shorter."""
    def fun(z):
        return float(math.cos(3 * float(z[0])) + 0.01 * float(z[0]) ** 2), \
            torch.tensor([-3 * math.sin(3 * float(z[0])) + 0.02 * float(z[0])], dtype=torch.float64)

    lb = MonotoneLBFGS(torch.ones(1, dtype=torch.bool), delta0=4.0)
    x0 = torch.tensor([0.3], dtype=torch.float64)
    lb.report(x0, *fun(x0))
    z1 = lb.trial()
    ev = lb.report(z1, *fun(z1))
    assert not ev['accepted'] and torch.equal(lb.x, x0)
    assert float((lb.trial() - x0).abs()) < float((z1 - x0).abs())


_H = torch.tensor([1.0, 3.0, 10.0, 30.0, 100.0, 300.0], dtype=torch.float64)


def _quadratic(z):
    return float((0.5 * _H * (z - 1.0) ** 2).sum()), _H * (z - 1.0)


def _warm(k=4, **kw):
    """A search that has accepted k points of a quadratic, still far from its minimum (memory not empty)."""
    kw.setdefault('delta0', 0.02)
    kw.setdefault('delta_min', 1e-4)
    n = len(_H)
    lb = MonotoneLBFGS(torch.ones(n, dtype=torch.bool), **kw)
    z = torch.zeros(n, dtype=torch.float64)
    for _ in range(k):
        lb.report(z, *_quadratic(z), site='A')
        z = lb.trial()
    return lb


def test_reanchor_keeps_the_better_site():
    for shift, event in ((0.5, 'anchor_declined'), (-0.5, 'anchor')):
        lb = _warm()
        x, f, nxt = lb.x.clone(), lb.f, lb.trial().clone()
        lb.reanchor('A')
        assert torch.equal(lb.trial(), x)                                  # the accepted point is scored again
        fb, gb = _quadratic(x)
        ev = lb.report(x, fb + shift, gb, site='B')
        assert ev['event'] == event
        if shift > 0:                                                      # worse at B: old loss, old site, old trial
            assert lb.f == f and lb.site == 'A' and torch.equal(lb.trial(), nxt) and lb.anchor_from == 'A'
        else:
            assert lb.f == fb + shift and lb.site == 'B' and lb.status == 'search'


def test_failed_quasi_newton_direction_tries_steepest_descent_before_converging():
    lb = _warm(k=3)
    assert lb.qn
    notes, qn_seen = [], []
    while lb.status != 'converged':                                        # every trial is worse than the accepted point
        z = lb.trial()
        ev = lb.report(z, lb.f + 1.0, _quadratic(z)[1], site='A')
        notes.append(ev['note']); qn_seen.append(lb.qn)
        assert len(notes) < 50
    assert any('steepest descent' in n for n in notes) and not lb.qn


def test_memory_size_zero_keeps_no_pairs():
    lb = _warm(m=0, k=5)
    assert lb.S == [] and lb.Y == []


def test_anchor_on_the_other_branch_clears_the_memory():
    lb = _warm(k=4)
    assert lb.S
    x = lb.x.clone()
    lb.reanchor('A')
    ev = lb.report(x, lb.f - 25.0, _quadratic(x)[1], branch=True, site='B')   # feasible at the new site
    assert ev['event'] == 'anchor' and lb.S == [] and lb.delta == lb.delta0 and not lb.qn


def test_rebase_adopts_the_rescaled_point_even_if_worse():
    lb = _warm(k=4)
    x, pairs = lb.x.clone(), len(lb.S)
    lb.rebase()
    assert torch.equal(lb.trial(), x)                                      # the driver rescales this point
    z = 0.999 * x
    fz, gz = _quadratic(z)
    ev = lb.report(z, fz + 0.5, gz, site='A')                              # worse than the stored loss: kept anyway
    assert ev['event'] == 'rebase' and ev['accepted'] and lb.f == fz + 0.5 and torch.equal(lb.x, z)
    assert len(lb.S) == pairs and lb.status == 'search'


def test_failed_rebase_keeps_the_old_point_and_its_direction():
    lb = _warm(k=4)
    x, f, nxt = lb.x.clone(), lb.f, lb.trial().clone()
    lb.rebase()
    ev = lb.report(0.999 * x, float('nan'), None, site='A')
    assert ev['event'] == 'rebase_failed' and not ev['accepted']
    assert lb.f == f and torch.equal(lb.x, x) and torch.equal(lb.trial(), nxt) and lb.status == 'search'


def test_rebase_reopens_a_converged_search():
    lb = _warm(k=3)
    while lb.status != 'converged':                                        # every trial worse: converges where it is
        z = lb.trial()
        lb.report(z, lb.f + 1.0, _quadratic(z)[1], site='A')
    x = lb.x.clone()
    lb.rebase()
    assert lb.delta >= lb.delta0
    lb.report(x, *_quadratic(x), site='A')
    assert lb.status == 'search' and float(lb.trial().sub(x).abs().max()) > 0.0


def test_pinned_trials_converge_monotonically_within_the_pin_cost():
    """Shaped like the resonance constraint: coordinate 0 is the resonance, and a trial outside the band |z0| <= 1 is
    pinned back (z0 -> 0.1 z0) and scored there; the search reports the pinned point. Without a reward for drifting
    along z0 the search converges to the optimum. With one (linear, no curvature) it parks at the band edge and stops
    where no step gains more than a pin costs: monotone, inside the band, within the pin cost of the optimum."""
    n = len(_H) + 1
    hh = torch.cat([torch.zeros(1, dtype=torch.float64), _H])
    for rew in (0.0, 0.05):
        def fun(z):
            r = z - 1.0
            r[0] = 0.0
            g = hh * r
            g[0] = -rew
            return float((0.5 * hh * r * r).sum() - rew * float(z[0])), g

        lb = MonotoneLBFGS(torch.ones(n, dtype=torch.bool), delta0=0.5, delta_max=8.0, delta_min=1e-6)
        z, acc, n_pinned = torch.zeros(n, dtype=torch.float64), [], 0
        z[0] = 0.3
        for _ in range(400):
            if abs(float(z[0])) > 1.0:
                z = z.clone(); z[0] *= 0.1; n_pinned += 1
            ev = lb.report(z, *fun(z), site='A')
            if ev['accepted']:
                acc.append(lb.f)
            if lb.status == 'converged':
                break
            z = lb.trial()
        assert lb.status == 'converged' and all(b <= a for a, b in zip(acc, acc[1:]))
        assert abs(float(lb.x[0])) <= 1.0
        if rew == 0.0:
            assert float((lb.x[1:] - 1.0).abs().max()) < 1e-4
        else:
            assert n_pinned > 0 and lb.f - (-rew) <= rew * (1.0 - 0.1)    # the optimum: z0 = 1 (edge), others 1


def test_failed_rebase_of_an_interrupted_reanchor_keeps_its_step():
    lb = _warm(k=4)
    x, nxt = lb.x.clone(), lb.trial().clone()
    lb.reanchor('A')
    lb.rebase()                                                            # a version-1 state saved in 'anchor'
    lb.report(x, float('nan'), None, site='B')                            # rebase_failed: back to the reanchor
    assert lb.status == 'anchor' and torch.equal(lb.trial(), x)
    fb, gb = _quadratic(x)
    ev = lb.report(x, lb.f + 1.0, gb, site='B')                           # the new site is worse
    assert ev['event'] == 'anchor_declined' and torch.equal(lb.trial(), nxt)


def test_a_version_1_state_loads_with_the_new_keys_defaulted():
    lb = _warm(k=3)
    sd = lb.state_dict()
    for k in ('version', 'rebase_from', 'rebase_t'):
        del sd[k]
    b = MonotoneLBFGS(torch.ones(len(_H), dtype=torch.bool))
    b.load_state_dict(sd)
    assert b.version == 1 < MonotoneLBFGS.VERSION and b.rebase_from is None and torch.equal(b.x, lb.x)


def test_a_resumed_search_on_the_favoured_band_edge_stops_close_to_the_optimum():
    """The resumed V .99 case: a converged version-1 state, rebased, then pinned trials. The base starts outside the
    band on the side the loss favours (a pin there costs rate), with real progress left in the other coordinates.
    With the band a third of the one that stalled (15 -> 5 GHz) and the gain learnt from each pin, the search stops
    within a small fraction of what a pin across the old band costs."""
    H = torch.logspace(0, 3, 40, dtype=torch.float64)
    rew = 0.05                                                             # the loss favours z0 < 0
    n = len(H) + 1

    def fun(z):
        r = z[1:] - 1.0
        return float((0.5 * H * r * r).sum()) + rew * float(z[0]), torch.cat(
            [torch.tensor([rew], dtype=torch.float64), H * r])

    for gain in (1.0, 1.6):
        lb = MonotoneLBFGS(torch.ones(n, dtype=torch.bool), delta0=0.5, delta_max=8.0, delta_min=1e-4)
        z = torch.full((n,), 0.5, dtype=torch.float64)
        z[0] = -2.47                                                       # -37 GHz with 15 GHz = 1
        f, g = fun(z)
        lb.report(z, f + 1.0, g, site='A')
        while lb.status != 'converged':                                    # the falsely converged version-1 state
            lb.report(lb.trial(), lb.f + 1.0, g, site='A')
        lb.rebase()
        z, acc = lb.trial(), []
        for _ in range(400):
            if abs(float(z[0])) > 1 / 3:                                   # the pin: 60 % of the predicted shift
                d0 = float(z[0]); z = z.clone(); z[0] = d0 * (1 - 0.6 * gain)
                frac = 1 - float(z[0]) / d0
                if abs(d0) >= 2 / 3 and 0.2 <= frac <= 3:
                    gain = min(max(gain / frac, 0.5), 4.0)
            ev = lb.report(z, *fun(z), site='A')
            if ev['accepted'] and ev['event'] != 'rebase':
                acc.append(lb.f)
            if lb.status == 'converged':
                break
            z = lb.trial()
        assert lb.status == 'converged' and all(b <= a for a, b in zip(acc, acc[1:]))
        gap = float((0.5 * H * (lb.x[1:] - 1.0) ** 2).sum())
        assert gap < 0.25 * rew                                            # (the 15-GHz band: up to 9.7 rew)
