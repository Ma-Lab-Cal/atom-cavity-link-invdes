"""Pole extraction on synthetic ring-downs (CPU)."""
import numpy as np

from atomcavity.ringdown import analyze_ring_down, fit_pole_trace, matrix_pencil


def _trace(f, Q, t, amp=1.0, phase=0.3):
    kappa = 2 * np.pi * f / Q                                   # energy decay rate; amplitude decays at kappa/2
    return amp * np.exp(-0.5 * kappa * t) * np.cos(2 * np.pi * f * t + phase)


def test_matrix_pencil_recovers_two_poles():
    dt = 0.05
    t = np.arange(4000) * dt
    y = _trace(1.28, 5000.0, t) + 0.3 * _trace(1.20, 800.0, t, phase=1.1)
    mp = matrix_pencil(y, dt, sv_tol=1e-8)
    f = np.abs(mp['s'].imag) / (2 * np.pi)
    assert np.min(np.abs(f - 1.28)) < 1e-6 and np.min(np.abs(f - 1.20)) < 1e-6
    assert mp['residual'] < 1e-8


def test_fit_pole_trace_prefers_the_high_q_mode():
    dt = 0.05
    t = np.arange(40000) * dt
    y = _trace(1.2817, 5700.0, t) + 2.0 * _trace(1.2900, 900.0, t, phase=0.7)
    r = fit_pole_trace(y, t, t_off=50.0, f_target=1.2817)
    assert r['ok']
    assert abs(r['f_res_sim'] - 1.2817) < 1e-6
    assert abs(r['Q'] / 5700.0 - 1.0) < 1e-3


def test_analyze_ring_down_point_probes_only():
    dt = 0.05
    t = np.arange(40000) * dt
    tr = np.stack([_trace(1.2817, 5700.0, t, phase=p) for p in (0.1, 0.9, 2.0)], axis=1).astype(complex)
    out = analyze_ring_down(tr, t, np.array([]), np.array([]), f_target=1.2817, t_src_off=20.0, T_tot=float(t[-1]),
                            nt=len(t), have_mode=False, npt=0, mode_meta=None)
    assert out['ok'] and out['primary'] == 'point'
    assert abs(out['Q'] / 5700.0 - 1.0) < 1e-3
    assert out['beta'] is None
