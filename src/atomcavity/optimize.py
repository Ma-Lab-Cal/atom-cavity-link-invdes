"""Inverse-design driver: maximise the heralded pair rate at a target HOM visibility (or the visibility at a fixed
pair rate).

    python -m atomcavity.optimize --out results/A --init designs/hand_n8.json --keep_cells 12-69 --V_target 0.99 ...
        # design A: the highest pair rate at Vbar >= 0.99, from the hand-tuned cavity with 8 periods removed
    python -m atomcavity.optimize --out results/D --init designs/hand_n8.json --keep_cells 12-69 --R_floor 1e4 ...
        # design D: the highest visibility at 1e4 pairs/s
    python -m atomcavity.optimize --out results/A_eval --init designs/A.json --keep_cells 12-69 --atom_cx -4.832 \\
        --iters 1 --dump_v5 --edge_bias_nm 2 ...                               # evaluate a design (here at +2 nm bias)

The flags of the paper's runs ("...") are those of the jobs in scripts/modal_app.py; each run's launch commands are
logged in data/runs/<run>/commands.txt.

Each iteration: a forward-only ring-down measures f_res, Q, kappa and beta; if the resonance has drifted more than
``--repin_thresh_ghz`` from D2 the whole lattice is rescaled conformally (f -> f/s) to put it back; the
differentiable forward pass (tweezer + cavity FDTD + pair-rate objective) and its adjoint give the gradient; Adam
takes a step on the per-component normalised gradient g / (|g| + 1); the atom box moves to the strongest sigma+
antinode and the frequency grid to the energy-weighted resonance. Before the first iteration (P0) the starting design
is re-pinned onto D2 and the tweezer intensity scale is anchored on it.

A start that misses the target (V_max < V_target) is first driven by the infeasible branch of the loss, whose
gradients differ in size from the rate gradients; with Adam's beta2 = 0.999 the second moment would remember them for
the whole run and shrink every later step. ``--feasible_restart`` resets the Adam moments at the first feasible
iteration and starts the plateau test ``--plateau_from`` iterations after it.

``--optimizer lbfgs`` replaces Adam with the monotone L-BFGS of ``lbfgs.py``: each iteration evaluates one trial point,
a trial is accepted only if it lowers the loss (Armijo) and otherwise the search backtracks along the same direction,
so the last accepted iterate is the best one. Its unit step is one Adam step (``--lr_*``), its trust radius adapts to
how well the steps match the model, and the run stops once no step longer than ``--lbfgs_delta_min`` lowers the loss.
Adam (the earlier runs) moves every component by about one learning rate per iteration however small the gradient
gets and coasts on its momentum, so near an optimum it overshoots and the schedule, not the loss, decides where it
stops. The atom box only moves after an accepted step. A trial further than ``--lbfgs_pin_ghz`` from D2 is rescaled
onto it and measured again before its forward pass, so its loss belongs to the design that is reported (the Adam loop
scores the rescaled design with the ring-down of the unscaled one); the re-pin gain follows how far each rescale
actually moved the resonance. The band is narrow because the loss at a design's own resonance is not flat across it:
the search can park on one edge, and it then stops once no step gains more than a pin from that edge costs.

``--R_floor R`` reverses the target: maximise the HOM visibility at the fixed pair rate R (pairs/s), with the loss
log(1 - V) at the narrowest window whose rate reaches R (``objective.py``). ``best`` and the stopping rule then follow
the visibility (the plateau test on 1 - V), and each row also reports the rate at ``--V_target`` for comparison.

``--objective v6`` (the objective of the paper) replaces the earlier v5 objective: the exact coincidence model of
``objective_v6`` (closed-form photons plus the master-equation table for the finite pulse, re-excitation and
multi-photon emission; detection rule ``--rule``, detector gate ``--gate``), the Boltzmann cloud of the simulated
three-dimensional trap (``tweezer.TweezerCloud.boltzmann_samples``) and the true positions of the field samples.

Rerunning the same command resumes an interrupted run. Outputs in ``--out``: campaign.log (one row per iteration), checkpoints/{latest,best,it###}.pt and, with
``--dump_v5``, v5_*.pt (the exact objective inputs, for re-scoring at other operating points without a field solve).
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import glob
import hashlib
import json
import math
import os
import shutil
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from .constants import C0_UM, F_D2, N_CELLS
from .geometry import CavityGeometry, parse_cells

TWO_PI_GHZ = 2 * np.pi * 1e9
SCALAR = (int, float, bool)
SEED_THETA = Path(__file__).with_name('data') / 'seed_theta.json'


def load_theta(spec):
    """theta from 'seed' (the packaged, re-pinned seed), a JSON file {'theta': {...}} or a driver checkpoint (.pt)."""
    if spec in (None, 'seed'):
        spec = SEED_THETA
    spec = str(spec)
    if spec.endswith('.json'):
        d = json.loads(Path(spec).read_text())
        return {k: torch.tensor(v, dtype=torch.float64) for k, v in d['theta'].items()}
    return torch.load(spec, map_location='cpu', weights_only=False)['theta']


def copy_theta_(theta, src):
    for k in theta:
        if k in src:
            theta[k].data.copy_(src[k].to(theta[k].device, theta[k].dtype))


def phase_lrs(it, phases, base):
    """(lr_a, lr_sxsy, lr_w, phase) at iteration ``it``: holes only for phases[0] iterations, then everything, then
    a cosine decay to 30 % over phases[2] iterations."""
    n1, n2, n3 = phases
    la, ls, lw = base
    if it < n1:
        return 0.0, ls, 0.0, 'warmup'
    if it < n1 + n2:
        return la, ls, lw, 'main'
    t = (it - n1 - n2) / max(n3, 1)
    dk = 0.3 + 0.7 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))
    return la * dk, ls * dk, lw * dk, 'fine'


def rescore_v5(obj, inputs, **params):
    """(loss, aux) of the objective on its stored inputs (cavity_qed's ``_v5_inputs``) with some parameters
    overridden (e.g. R_floor=None for the rate at V_target): the objective alone, no field solve."""
    old = {k: obj.P.get(k) for k in params}
    obj.P.update(params)
    try:
        opt_t = lambda t: None if t is None else t.to(obj.dev)
        with torch.no_grad():
            if inputs.get('objective') == 'v6':
                loss, _, aux = obj(inputs['C'].to(obj.dev), [c.to(obj.dev) for c in inputs['coords']],
                                   inputs['beta'], inputs['kappa'], inputs['pos'].to(obj.dev), inputs['w'].to(obj.dev))
            else:
                loss, _, aux = obj(inputs['C'].to(obj.dev), [c.to(obj.dev) for c in inputs['coords']],
                                   inputs['beta'], inputs['kappa'], sigma_um=opt_t(inputs['sigma_um']),
                                   center_shift_um=opt_t(inputs['center_shift_um']))
    finally:
        obj.P.update(old)
    return float(loss), aux


_GPU_PEAK = {'MiB': 0}


def _start_gpu_poller(path, period_s=0.5):
    """Background thread: the device memory in use (nvidia-smi) every period_s; the running peak is kept in
    _GPU_PEAK and rewritten to ``path`` every few seconds, so it survives a crash of the process."""
    import subprocess
    import threading

    def loop():
        last = 0.0
        while True:
            try:
                r = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total',
                                    '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
                used, total = (float(v) for v in r.stdout.strip().splitlines()[0].split(','))
                _GPU_PEAK['MiB'] = max(_GPU_PEAK['MiB'], used)
                _GPU_PEAK['total'] = total
                if time.time() - last > 5.0:
                    with open(path, 'a') as f:
                        f.write(f'{time.strftime("%H:%M:%S")} used {used:.0f} MiB  '
                                f'peak {_GPU_PEAK["MiB"]:.0f} / {total:.0f} MiB\n')
                    last = time.time()
            except Exception:                                               # noqa: BLE001
                return
            time.sleep(period_s)

    threading.Thread(target=loop, daemon=True).start()


def _mem():
    """Peak device memory so far (nvidia-smi poller, torch allocator), for the iteration log; best effort."""
    out = [f'gpu_peak={_GPU_PEAK["MiB"] / 1024:.1f}GiB'] if _GPU_PEAK['MiB'] else []
    try:
        if torch.cuda.is_available():
            out.append(f'torch_peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB')
    except Exception:                                                       # noqa: BLE001
        pass
    try:
        import jax
        st = jax.local_devices()[0].memory_stats() or {}
        if 'peak_bytes_in_use' in st:
            out.append(f'jax_peak={st["peak_bytes_in_use"] / 2**30:.1f}GiB')
    except Exception:                                                       # noqa: BLE001
        pass
    return ' '.join(out)


def save_ckpt(path, theta, opt, it, best, extra):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({'theta': {k: v.detach().cpu() for k, v in theta.items()}, 'opt': opt.state_dict(), 'iter': it,
                'best': best, **extra}, path)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group('run')
    g.add_argument('--out', type=str, required=True, help='output directory')
    g.add_argument('--campaign', type=str, default='run', help='label written into the log')
    g.add_argument('--init', type=str, default='seed',
                   help="starting design: 'seed' (the packaged re-pinned seed), a theta JSON or a checkpoint")
    g.add_argument('--iters', type=int, default=80)
    g.add_argument('--phases', type=int, nargs=3, default=[2, 60, 18],
                   help='iterations of warm-up (holes only), main, and cosine-decayed fine phases')
    g.add_argument('--lr_a', type=float, default=1.6667e-3)
    g.add_argument('--lr_sxsy', type=float, default=3.3333e-3)
    g.add_argument('--lr_w', type=float, default=2.6667e-3)
    g.add_argument('--lr_wf', type=float, default=2.6667e-3)
    g.add_argument('--plateau_window', type=int, default=5,
                   help='stop once the best rate (with --R_floor: 1/(1 - V)) improved by less than --plateau_tol over '
                        'this many iterations')
    g.add_argument('--plateau_tol', type=float, default=0.002)
    g.add_argument('--plateau_from', type=int, default=24, help='first iteration the plateau window may start at')
    g.add_argument('--adam_beta2', type=float, default=0.999,
                   help='Adam second-moment decay; 0.9 remembers ~10 iterations, so a steep start (e.g. 1 - V falling '
                        '8x in 10 iterations at R_floor 5k) does not shrink every later step')
    g.add_argument('--feasible_restart', action='store_true',
                   help='at the first feasible iteration reset the Adam moments (the infeasible branch has '
                        'differently sized gradients, which beta2 = 0.999 would remember for the whole run) and '
                        'count --plateau_from from that iteration')
    g.add_argument('--optimizer', choices=('adam', 'lbfgs'), default='adam',
                   help="adam: Adam on g / (|g| + 1) with the --phases schedule (the earlier runs); lbfgs: monotone "
                        "L-BFGS with a backtracking line search and a trust radius (lbfgs.py; hole designs only)")
    g.add_argument('--lbfgs_m', type=int, default=20, help='lbfgs: curvature pairs kept')
    g.add_argument('--lbfgs_delta0', type=float, default=1.0,
                   help='lbfgs: first trust radius, the largest step of any component in units of its --lr_*')
    g.add_argument('--lbfgs_delta_max', type=float, default=64.0,
                   help='lbfgs: largest trust radius (a safety bound: the radius only grows after steps that hit it '
                        'and matched the model; 8, the first runs\' value, moves a hole axis by <= 1.7 nm and capped a '
                        'V .95 run that still gained 0.13 %% per step at rho ~0.9)')
    g.add_argument('--lbfgs_delta_min', type=float, default=0.02,
                   help='lbfgs: converged once no step this long or longer lowers the loss')
    g.add_argument('--lowdim', action='store_true',
                   help='lbfgs: search six global, conventional parameters about the start instead of every cell '
                        '(lowdim.py: conformal scale, hole size, ellipticity, taper depth, beam width, first hole)')
    g.add_argument('--lbfgs_reopen', type=str, default='', metavar='TAG',
                   help='lbfgs: once per TAG, a resumed search scores its accepted point again, reopens with the radius '
                        'at least --lbfgs_delta0 and restarts the plateau test there (for a spurious stop or a radius '
                        'shrunk by spurious rejections, e.g. trials whose ring-down took a neighbouring mode before '
                        '--rd_band_frac was narrowed); the applied tags are kept in the checkpoint')
    g.add_argument('--lbfgs_pin_ghz', type=float, default=5.0,
                   help='lbfgs: a trial further than this from D2 is rescaled onto D2 and measured again (one more '
                        'ring-down); the search can stop up to about what a pin from the band edge costs short of the '
                        'optimum (the rate moved 0.06-0.2 %% per ~30 GHz pin in the MFS80 runs)')
    g.add_argument('--lbfgs_pin_gain', type=float, default=1.6,
                   help='lbfgs: first re-pin gain, then learnt from each pin of 10 GHz or more (a rescale moved the '
                        'ring-down resonance ~60 %% of the predicted shift on the 32/15 grid)')
    g.add_argument('--rd_band_frac', type=float, default=0.05,
                   help='half-width of the ring-down pole band, as a fraction of the carrier (default 0.05); narrow it '
                        'to keep a biased low-Q design on its own mode when a neighbouring mode out-Qs it in the band')
    g.add_argument('--kappa_from', choices=('ringdown', 'dft'), default='ringdown',
                   help="beta and kappa in the score: 'ringdown' (each design's own ring-down, the gradient through "
                        "the field proxies; the earlier runs) or 'dft' (the resonance-bin proxies the adjoint "
                        "differentiates: beta = forward guided power on --port_mode / box flux, kappa = box flux / "
                        "energy at a fixed unit scale; lbfgs only)")
    g.add_argument('--port_mode', default=None,
                   help='--kappa_from dft: the forward feeder mode (port_mode.pt from --wg_calib on the same mesh and '
                        'domain)')
    g.add_argument('--kappa_scale', type=float, default=None,
                   help='--kappa_from dft: this kappa unit scale instead of the starting design\'s (ring-down kappa '
                        '/ box flux per energy), to score the designs of several runs as one function')
    g.add_argument('--kappa_scale_from', default=None,
                   help='--kappa_from dft: the kappa unit scale stored in this checkpoint (kappa_tot_scale, e.g. the '
                        'seed\'s P0 calibration on the same mesh) instead of --kappa_scale')
    g.add_argument('--wg_calib', action='store_true',
                   help='measure the forward feeder mode on a uniform copy of the port cross-section (betacheck.'
                        'dft_port_factor; writes port_mode.pt and port_factor.json) and exit')
    g.add_argument('--score_only', action='store_true',
                   help='evaluate only (ring-down + forward each iteration, no adjoint, no step)')
    g.add_argument('--dump_v5', action='store_true', help='save the objective inputs of every evaluation (v5_*.pt)')
    g.add_argument('--dump_tweezer', action='store_true',
                   help='with --dump_v5 and --objective v6: also save the tweezer intensity and its sample axes')
    g.add_argument('--atom_cx', type=float, default=None,
                   help='start with the atom box at this x (shifted frame, um) without moving the fine width knots '
                        '(--antinode_x places both): to score a checkpoint at the site its run evaluated it')
    g.add_argument('--diag_port', action='store_true',
                   help='with --dump_v5: also save per-bin output-port amplitudes (CavityQED.port_diag)')
    g.add_argument('--dump_fields', action='store_true',
                   help='with --dump_v5 and --objective v6: also save the cavity mode (single-photon |E|, C, the '
                        'permittivity) and the tweezer potential on the planes through the trap (fields_*.npz, '
                        'atomcavity.fieldmap.planes)')
    g.add_argument('--dump_gsig', action='store_true',
                   help='with --dump_v5 and --objective v6: also save the complex sigma+ coupling g_sig and the field '
                        'components E_box on the atom box (phase of the coupling across the cloud)')
    g.add_argument('--fields_half_x', type=float, default=2.0,
                   help='with --dump_fields: half length (um) of the planes along the beam, centred on the atom')
    g.add_argument('--max_wall_s', type=float, default=0.0, help='pause after this many seconds (resume later)')
    g.add_argument('--cpu', action='store_true', help='run torch and JAX on the CPU (small/smoke runs only)')
    g.add_argument('--smoke', action='store_true', help='tiny mesh and short runs: checks the wiring, not physics')

    g = ap.add_argument_group('device and domain')
    g.add_argument('--keep_cells', type=str, default='4-69', help='seed cells forming the device')
    g.add_argument('--min_feature_nm', type=float, default=120.0,
                   help='hole designs: smallest hole axis, gap between holes and hole-to-edge rail, nm '
                        '(the threshold of each fabrication penalty)')
    g.add_argument('--domain', type=str, default=None,
                   help='size the domain from this design instead of --init (default: --init); use the run\'s '
                        'starting design to re-score its iterates on the identical grid')
    g.add_argument('--feeder_um', type=float, default=1.5, help='plain waveguide between port plane and first hole')
    g.add_argument('--back_um', type=float, default=0.5, help='plain waveguide between last hole and the +x absorber')
    g.add_argument('--n_fine', type=int, default=17)
    g.add_argument('--fine_span', type=float, default=1.0)
    g.add_argument('--antinode_x', type=float, default=None,
                   help='starting trap x, seed frame, um (default -0.288, the seed\'s antinode)')
    g.add_argument('--disorder_nm', type=float, default=0.0,
                   help='random fabrication disorder: independent normal errors of this rms in every kept hole centre '
                        'and semi-axis (geometry.set_jitter), fixed by --disorder_seed')
    g.add_argument('--disorder_seed', type=int, default=0)
    g.add_argument('--edge_bias_nm', type=float, default=0.0,
                   help='fabrication edge bias on every rasterization (> 0: over-etch); the tweezer scale stays '
                        'anchored on the unbiased design')

    g = ap.add_argument_group('mesh and solver')
    g.add_argument('--dx', type=float, default=0.032)
    g.add_argument('--dz', type=float, default=0.015)
    g.add_argument('--sy', type=float, default=2.0)
    g.add_argument('--sz', type=float, default=1.8)
    g.add_argument('--nt', type=int, default=150000, help='duration of the differentiable run, reference steps')
    g.add_argument('--ckpt_nt', type=int, default=200000, help='duration of the per-iteration ring-down')
    g.add_argument('--ckpt_ncyc', type=float, default=8.0)
    g.add_argument('--port_gamma0', type=float, default=None,
                   help='ring-down beta = port_gamma0 * beta_mode (the pure-mode port factor of the mesh, from '
                        'betacheck guide) instead of the gamma measured on each design\'s port field')
    g.add_argument('--rd_tau_mult', type=float, default=0.0,
                   help='if > 0, every ring-down after P0 lasts at least this many cavity energy lifetimes Q / omega '
                        '(from the previous ring-down), in steps of ckpt_nt / 2; never shorter than ckpt_nt')
    g.add_argument('--p0_nt', type=int, default=120000)
    g.add_argument('--p0_max', type=int, default=12)
    g.add_argument('--rd_extra_nt', type=int, nargs='*', default=[],
                   help='diagnostic: after P0, repeat the ring-down at these lengths (reference steps) and log beta')
    g.add_argument('--rd_extra_gate', type=float, nargs='*', default=[],
                   help='diagnostic: after P0, repeat the ring-down with the beta gate and energy-fit start at these '
                        'fractions of the run (default 0.25) and log beta')
    g.add_argument('--curl_order', type=int, default=2)
    g.add_argument('--subpixel', action='store_true',
                   help='anisotropic sub-pixel averaging of the permittivity (cavity solve and ring-down)')
    g.add_argument('--n_bins', type=int, default=17,
                   help='frequency bins of the differentiable run (odd; with a ring-down only the centre bin enters)')
    g.add_argument('--fdtdx_checkpoints', type=int, default=64,
                   help='reversible-adjoint checkpoints of the cavity solve (more: less memory per segment, same work)')
    g.add_argument('--tw_checkpoints', type=int, default=32, help='the same for the tweezer solve')
    g.add_argument('--split_tw_adjoint', action='store_true',
                   help='v6: run the tweezer adjoint after the cavity backward pass instead of alongside it (same '
                        'gradient, one extra tweezer forward, the two adjoints never share the device memory)')
    g.add_argument('--check_split_grad', action='store_true',
                   help='at the first iteration also compute the joint gradient and log its difference')
    g.add_argument('--tw_nt', type=int, default=18000)
    g.add_argument('--tw_dz', type=float, default=0.010)
    g.add_argument('--tw_nz', type=int, default=260)
    g.add_argument('--tw_calib', type=str, default=None,
                   help='anchor the tweezer intensity scale on this design (default: the starting design)')

    g = ap.add_argument_group('objective')
    g.add_argument('--objective', choices=('v5', 'v6'), default='v5',
                   help="v5: the earlier objective; v6 (the paper): exact coincidence model, Boltzmann cloud, true "
                        "coordinates")
    g.add_argument('--rule', choices=('pairs', 'first'), default='pairs',
                   help="v6 detection rule: every (c, d) pair (plain HOM correlation) or threshold detectors")
    g.add_argument('--gate', choices=('none', '3sigma', '3sigma_field', '300ps'), default='3sigma',
                   help="v6 detector gate: open 3 standard deviations of the pulse intensity (3sigma, 101.9 ps at 80 "
                        "ps) or of the field envelope (3sigma_field, 144.1 ps) after its peak, or 300 ps after it")
    g.add_argument('--cavity_table', choices=('bad', 'explicit'), default='bad',
                   help="v6 coincidence correction D: 'bad' (bad-cavity master equation) or 'explicit' (explicit atom + "
                        "cavity, tabulated in ln kappa)")
    g.add_argument('--hf_leak', action='store_true',
                   help='v6: include the |F=1,mF=1> leak (only for encodings that use it; plain HOM has none)')
    g.add_argument('--hidden_doubles', action='store_true',
                   help='v6, gated explicit-cavity table: weight each node\'s interference by its clean fraction 1 - q '
                        '(double excitations whose first photon the gate hides; data/q_tp*_gate*.npz)')
    g.add_argument('--dark_nojump', action='store_true',
                   help='v6 with --hidden_doubles: also weight by the dark atom\'s no-jump probability s of the '
                        'Barrett-Kok link (data/bk_tp*_gate*.npz)')
    g.add_argument('--no_doubles', action='store_true',
                   help="v5: leave out the finite pulse's errors, the double excitation (e2) and the hyperfine leak "
                        "(hl): plain HOM of the exact two-pole amplitude (v5 has no detector gate)")
    g.add_argument('--K_C_v6', type=int, default=None,
                   help='v6 ln C bins on [-5.875, 4.875] (default 75, the v5 bin width)')
    g.add_argument('--prop_scale', type=float, default=1.5,
                   help='v6: Boltzmann-cloud proposal widths in units of the curvature widths')

    g = ap.add_argument_group('operating point')
    g.add_argument('--V_target', type=float, default=0.99)
    g.add_argument('--R_floor', type=float, default=None,
                   help='reversed target: maximise the visibility at this pair rate (pairs/s); default: off')
    g.add_argument('--T_uK', type=float, default=100.0)
    g.add_argument('--tw_power_mW', type=float, default=1.0,
                   help='tweezer power: the depth scales with it (1686.9 uK at 1 mW), the trap frequencies with its root')
    g.add_argument('--f_x_kHz', type=float, default=149.96)
    g.add_argument('--f_y_kHz', type=float, default=200.93)
    g.add_argument('--f_z_kHz', type=float, default=600.84)
    g.add_argument('--z0_nm', type=float, default=204.0, help='nominal trap height above the top surface')
    g.add_argument('--T_att_us', type=float, default=5.0)
    g.add_argument('--t_p_ps', type=float, default=80.0)
    g.add_argument('--T_w_max_ns', type=float, default=30.0)
    g.add_argument('--eta_fib', type=float, default=0.99)
    g.add_argument('--K_C', type=int, default=48)
    g.add_argument('--n_sobol_log2', type=int, default=15)
    g.add_argument('--box_half_xy', type=float, default=0.30)
    g.add_argument('--box_half_x', type=float, default=None, help='atom-box half-size in x (default: --box_half_xy)')
    g.add_argument('--box_half_y', type=float, default=None, help='atom-box half-size in y (default: --box_half_xy)')
    g.add_argument('--box_half_z', type=float, default=0.10)

    g = ap.add_argument_group('resonance and trap tracking')
    g.add_argument('--no_track_antinode', dest='track_antinode', action='store_false')
    g.add_argument('--antinode_search', type=float, default=1.5)
    g.add_argument('--repin_thresh_ghz', type=float, default=15.0,
                   help='re-pin when the ring-down resonance is further than this from D2 (1e6: score at own resonance)')
    g.add_argument('--repin_offwindow_ghz', type=float, default=200.0)
    g.add_argument('--repin_clamp', type=float, default=0.02)
    g.add_argument('--repin_gain', type=float, default=1.0)
    return ap


def main(argv=None):
    # JAX and torch share the GPU: JAX must not pre-allocate, and its platform allocator returns memory between the
    # tweezer, field and ring-down solves
    for k, v in (('XLA_PYTHON_CLIENT_PREALLOCATE', 'false'), ('XLA_PYTHON_CLIENT_ALLOCATOR', 'platform'),
                 ('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')):
        os.environ.setdefault(k, v)
    from .objective import ObjectiveV5, sigma_nm
    from .objective_v6 import ObjectiveV6
    from .modes import time_step
    from .problem import AtomCavityProblem
    from .raster import even_extent

    args = build_parser().parse_args(argv)
    if args.kappa_scale_from:
        if args.kappa_scale:
            raise SystemExit('give --kappa_scale or --kappa_scale_from, not both')
        args.kappa_scale = float(torch.load(args.kappa_scale_from, map_location='cpu',
                                            weights_only=False)['kappa_tot_scale'])
    if args.no_doubles and args.objective != 'v5':
        raise SystemExit('--no_doubles is a v5 switch (v6 carries the re-excitation in its tables)')
    if args.hidden_doubles and (args.objective != 'v6' or args.gate == 'none' or args.cavity_table != 'explicit'):
        raise SystemExit('--hidden_doubles needs --objective v6 with a gate and --cavity_table explicit')
    if args.dark_nojump and not args.hidden_doubles:
        raise SystemExit('--dark_nojump needs --hidden_doubles')
    T_START = time.time()
    if args.tw_power_mW != 1.0:
        _sq = math.sqrt(args.tw_power_mW)
        args.f_x_kHz, args.f_y_kHz, args.f_z_kHz = (f * _sq for f in (args.f_x_kHz, args.f_y_kHz, args.f_z_kHz))
    sx, sy_, sz_ = (sigma_nm(args.T_uK, f) * 1e-3 for f in (args.f_x_kHz, args.f_y_kHz, args.f_z_kHz))
    if args.smoke:
        args.iters, args.phases = 3, [1, 1, 1]
        args.nt, args.ckpt_nt, args.p0_nt, args.p0_max = 6000, 8000, 6000, 3
        args.sy, args.sz, args.dx, args.dz = 2.0, 1.8, 0.05, 0.05
        args.n_sobol_log2 = 12
        args.tw_nt, args.tw_nz, args.tw_dz = 3000, 120, 0.020
    # Durations are given in reference steps of the 32 x 32 x 15 nm mesh and the tweezer domain in cells of the 32-nm
    # mesh; on any other mesh they are rescaled so that the physical run lengths and domain sizes stay the same.
    MESH_REF = (0.032, 0.015, 0.010)                    # cavity dx (= dy) and dz, tweezer dz (um)
    r_cav = time_step(MESH_REF[0], MESH_REF[0], MESH_REF[1]) / time_step(args.dx, args.dx, args.dz)
    r_tw = time_step(MESH_REF[0], MESH_REF[0], MESH_REF[2]) / time_step(args.dx, args.dx, args.tw_dz)
    if not args.smoke:
        args.nt, args.ckpt_nt, args.p0_nt = (int(round(n * r_cav)) for n in (args.nt, args.ckpt_nt, args.p0_nt))
        args.tw_nt = int(round(args.tw_nt * r_tw))
        args.tw_nz = int(round(args.tw_nz * MESH_REF[2] / args.tw_dz))
    tw_ny = 2 * int(round(0.5 * (105 * MESH_REF[0] / args.dx - 1))) + 1        # 3.36 um, odd
    # The y and z mirror planes must fall on cell edges: even cell counts
    args.sy, args.sz = even_extent(args.sy, args.dx), even_extent(args.sz, args.dz)
    bh = (args.box_half_xy if args.box_half_x is None else args.box_half_x,
          args.box_half_xy if args.box_half_y is None else args.box_half_y, args.box_half_z)
    if args.cpu:
        os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    dev, dt = ('cpu' if args.cpu else 'cuda'), torch.float32
    backend = 'cpu' if args.cpu else 'gpu'
    OUT = args.out
    os.makedirs(os.path.join(OUT, 'checkpoints'), exist_ok=True)
    logf = open(os.path.join(OUT, 'campaign.log'), 'a')
    if not args.cpu and torch.cuda.is_available():
        _start_gpu_poller(os.path.join(OUT, 'gpu_mem.log'))

    def log(*a):
        m = ' '.join(str(x) for x in a); print(m, flush=True); logf.write(m + '\n'); logf.flush()

    vis_mode = args.R_floor is not None
    FOM, X_target = 'V', args.V_target                  # the figure of merit the rows report (aux 'V_at_Tw')
    goal = (f'V = Vbar(T_r*), T_r* = narrowest window with R_pair >= {args.R_floor:g}/s' if vis_mode else
            f'R = R_pair(T_w*), T_w* = largest window with Vbar >= {args.V_target}')
    log(f'\n===== CAMPAIGN {args.campaign}  {goal}  {time.strftime("%Y-%m-%d %H:%M")}  iters={args.iters} '
        f'phases={args.phases} '
        f'nt={args.nt} ckpt_nt={args.ckpt_nt} mesh dx={args.dx} dz={args.dz}  T_att={args.T_att_us}us  '
        f't_p={args.t_p_ps}ps  T_w_max={args.T_w_max_ns}ns  '
        f'trap: T={args.T_uK}uK z0={args.z0_nm}nm f=({args.f_x_kHz},{args.f_y_kHz},{args.f_z_kHz})kHz -> '
        f'sigma=({sx*1e3:.1f},{sy_*1e3:.1f},{sz_*1e3:.1f})nm  box +-{bh[0]*1e3:.0f}/'
        f'{bh[1]*1e3:.0f}/{bh[2]*1e3:.0f}nm  Sy={args.sy:.4f} Sz={args.sz:.4f}um  objective={args.objective}'
        + (f' rule={args.rule} gate={args.gate} hf_leak={args.hf_leak} hidden_doubles={args.hidden_doubles}'
           f' dark_nojump={args.dark_nojump}'
           if args.objective == 'v6' else '') + ' =====')

    # ── device and domain ──────────────────────────────────────────────────────────────────────────────────────
    # The domain is sized to the starting design's holes, so every resume rebuilds the identical grid. It is kept
    # odd-sized and shifted by whole cells, so the cell centres sit on multiples of dx with the defect midpoint on
    # one of them (an off-grid shift rasterizes every hole at a different sub-cell offset).
    if args.antinode_x is None:
        args.antinode_x = -0.288
    keep = parse_cells(args.keep_cells)
    par0 = CavityGeometry(dev, dt, keep=keep, antinode_x_um=args.antinode_x, n_fine=args.n_fine,
                          half_span_um=args.fine_span)
    theta0 = par0.init_theta(requires_grad=False)
    copy_theta_(theta0, load_theta(args.domain or args.init))
    lo_edge, hi_edge = par0.hole_extent(theta0)
    npml_x = 8
    left = lo_edge - args.feeder_um - (npml_x + 2.5) * args.dx          # output port at ix = npml + 2
    right = hi_edge + args.back_um + npml_x * args.dx
    x_shift = round(-0.5 * (left + right) / args.dx) * args.dx
    half = max(abs(left + x_shift), abs(right + x_shift))
    Sx = (2 * int(math.ceil(half / args.dx - 0.5)) + 1) * args.dx
    antinode_x = float(args.antinode_x) + x_shift
    par = CavityGeometry(dev, dt, keep=keep, x_shift_um=x_shift, antinode_x_um=args.antinode_x,
                         n_fine=args.n_fine, half_span_um=args.fine_span)
    if args.disorder_nm:
        jit = par.set_jitter(args.disorder_nm * 1e-3, args.disorder_seed)
        with open(os.path.join(OUT, 'disorder.json'), 'w') as fh:
            json.dump({'sigma_nm': args.disorder_nm, 'seed': args.disorder_seed, 'cells': par.keep,
                       **{k: (1e3 * v).tolist() for k, v in jit.items()}}, fh)
        log(f'[fab] disorder {args.disorder_nm:g} nm rms in every hole centre and semi-axis (seed '
            f'{args.disorder_seed}): rms dx {1e3 * jit["dx"].std():.2f} dsx {1e3 * jit["dsx"].std():.2f} dsy '
            f'{1e3 * jit["dsy"].std():.2f} nm (full axes)')
    polys = par.hole_polys(theta0)
    dropped = sorted(set(range(N_CELLS)) - set(par.keep) - {0, 1, 2, 3})
    log(f'DEVICE: {len(par.keep)} holes kept (cells {par.keep[0]}-{par.keep[-1]}), dropped {dropped}; '
        f'holes span {lo_edge:+.3f}..{hi_edge:+.3f} um ({hi_edge - lo_edge:.2f} um, seed frame)  '
        f'feeder {args.feeder_um} um  back {args.back_um} um  Sx={Sx:.3f} um  '
        f'x_shift={x_shift:+.4f} um (every x below is in the SHIFTED frame: seed x = x - x_shift)')
    theta = par.init_theta(requires_grad=True)
    copy_theta_(theta, load_theta(args.init))

    prob = AtomCavityProblem(
        par, polys, Sx=Sx, Sy=args.sy, Sz=args.sz, dx=args.dx, dz=args.dz, nt=args.nt, defect_x=x_shift,
        antinode_x_um=antinode_x, trap_height_um=args.z0_nm * 1e-3,
        box_half_um=bh, antinode_search_um=args.antinode_search, n_bins=args.n_bins,
        curl_order=args.curl_order, num_checkpoints=args.fdtdx_checkpoints, tw_checkpoints=args.tw_checkpoints,
        tw_nt=args.tw_nt, tw_dz_um=args.tw_dz,
        tw_nz=args.tw_nz, tw_ny=tw_ny, tw_depth_uK=1686.9 * args.tw_power_mW, tw_T_uK=args.T_uK, device=dev, dtype=dt,
        backend=backend, differentiable=not args.score_only, log=log)
    prob.subpixel = bool(args.subpixel)
    if args.min_feature_nm != 120.0:
        thr = args.min_feature_nm * 1e-3
        cfg = prob.pen_cfg
        prob.pen_cfg = dataclasses.replace(cfg, **{k: dataclasses.replace(getattr(cfg, k), threshold_um=thr)
                                                   for k in ('hole_axis', 'x_gap', 'rail')})
        log(f'[fab] minimum feature {args.min_feature_nm:g} nm: hole axes, gaps between holes and hole-to-edge '
            f'rails (penalty thresholds; default 120 nm)')
    # Tweezer intensity scale: anchored once, on the unbiased starting design (or --tw_calib)
    if args.tw_calib:
        theta_cal = {k: v.detach().clone() for k, v in theta.items()}
        copy_theta_(theta_cal, load_theta(args.tw_calib))
        log(f'tweezer intensity scale anchored on {args.tw_calib}')
        prob.calibrate_tweezer(theta_cal)
    else:
        prob.calibrate_tweezer(theta)
    cz = prob.thickness / 2.0 + args.z0_nm * 1e-3

    def recenter(cx):
        prob.recenter_atom_box(float(cx))
        prob.obj.v5_center = (float(prob._atom_cx), float(cz))

    recenter(prob._atom_cx if args.atom_cx is None else args.atom_cx)
    prob.obj.v5_objective = ObjectiveV5(dict(
        T_uK=args.T_uK, f_x_kHz=args.f_x_kHz, f_y_kHz=args.f_y_kHz, f_z_kHz=args.f_z_kHz, z0_nm=args.z0_nm,
        V_target=args.V_target, T_att_us=args.T_att_us, t_p_ps=args.t_p_ps, T_w_max_ns=args.T_w_max_ns,
        eta_fib=args.eta_fib, K_C=args.K_C, n_sobol_log2=args.n_sobol_log2, R_floor=args.R_floor,
        doubles=not args.no_doubles), device=dev)
    prob.obj.pole_filter = True
    obj5 = prob.obj.v5_objective
    if args.objective == 'v6':
        prob.obj.v6_objective = ObjectiveV6(dict(
            V_target=args.V_target, T_att_us=args.T_att_us, t_p_ps=args.t_p_ps, T_w_max_ns=args.T_w_max_ns,
            eta_fib=args.eta_fib, K_C=75 if args.K_C_v6 is None else args.K_C_v6, R_floor=args.R_floor,
            rule=args.rule, gate=None if args.gate == 'none' else args.gate, leak=bool(args.hf_leak),
            cavity=None if args.cavity_table == 'bad' else args.cavity_table,
            hidden_doubles=bool(args.hidden_doubles), dark_nojump=bool(args.dark_nojump)), device=dev)
        prob.obj.true_coords = True
        prob.set_cloud_samples(n_log2=args.n_sobol_log2, prop_scale=args.prop_scale, z_floor_um=0.100)
        prob.stash_tweezer = bool(args.dump_tweezer and args.dump_v5)
        prob.split_tw_adjoint = bool(args.split_tw_adjoint)
        obj5 = prob.obj.v6_objective
    prob.obj.stash_v5 = bool(args.dump_v5) or vis_mode       # vis_mode re-scores each row's inputs at V_target
    prob.obj.diag_port = bool(args.diag_port and args.dump_v5)
    prob.obj.score_dft = args.kappa_from == 'dft'
    prob.obj.wall_quad = prob.obj.score_dft              # the flux operators' mirror-wall quadrature (cavity_qed)
    if (args.port_mode or args.kappa_scale) and not prob.obj.score_dft:
        raise SystemExit('--port_mode and --kappa_scale need --kappa_from dft')
    if prob.obj.score_dft and not args.port_mode and not args.wg_calib:
        raise SystemExit('--kappa_from dft needs --port_mode (measure it with --wg_calib)')
    if prob.obj.score_dft and not args.subpixel:
        raise SystemExit('--kappa_from dft: the port mode is measured on the sub-pixel permittivity '
                         '(betacheck.dft_port_factor); run with --subpixel')
    if args.dump_fields and not (args.dump_v5 and args.objective == 'v6'):
        raise SystemExit('--dump_fields needs --dump_v5 and --objective v6')
    prob.stash_fields = bool(args.dump_fields)
    if args.dump_gsig and not (args.dump_v5 and args.objective == 'v6'):
        raise SystemExit('--dump_gsig needs --dump_v5 and --objective v6')
    prob.obj.stash_gsig = bool(args.dump_gsig)
    if args.edge_bias_nm:
        prob.edge_bias_um = float(args.edge_bias_nm) * 1e-3
        log(f'[fab] edge bias {args.edge_bias_nm:+.2f} nm on every rasterisation')
    if prob.obj.score_dft and args.optimizer != 'lbfgs' and not (args.wg_calib or args.score_only):
        raise SystemExit('--kappa_from dft needs --optimizer lbfgs (an invalid evaluation is a rejected trial there; '
                         'Adam would re-evaluate the same design) or --score_only')
    port_mode_id = None
    if args.port_mode:
        _pm = torch.load(args.port_mode, map_location='cpu', weights_only=False)
        if abs(float(_pm.get('edge_bias_nm', 0.0)) - float(args.edge_bias_nm)) > 1e-9:
            raise SystemExit(f'--port_mode was measured at {float(_pm.get("edge_bias_nm", 0.0)):+g} nm edge bias, this '
                             f'run has {args.edge_bias_nm:+g} nm (measure it with --wg_calib --edge_bias_nm)')
        prob.obj.set_port_mode(_pm)
        port_mode_id = hashlib.sha1(b''.join(t.numpy().tobytes() for t in _pm['E'] + _pm['H'])).hexdigest()[:12]
        log(f'[dft] forward feeder mode {args.port_mode} ({port_mode_id}): P_m '
            + ' '.join(f'{v:.4e}' for v in _pm['P']) + f', E-only factor {_pm.get("c")}')
        del _pm
    if args.wg_calib:
        from .betacheck import dft_port_factor
        dft_port_factor(prob, theta, log, os.path.join(OUT, 'port_factor.json'))
        logf.close()
        return

    def dump_v5(tag, aux):
        if args.dump_v5 and prob.obj._v5_inputs is not None:
            extra_tw = {'tweezer': prob._tw_dump} if (prob.stash_tweezer and prob._tw_dump is not None) else {}
            if prob.obj.diag_port and prob.obj._diag is not None:
                extra_tw['port_diag'] = prob.obj._diag
            torch.save(dict(prob.obj._v5_inputs, tag=tag, atom_cx=float(prob._atom_cx),
                            aux={k: v for k, v in aux.items() if isinstance(v, SCALAR)},
                            tweezer_aux=aux.get('tweezer'), **extra_tw),
                       os.path.join(OUT, f'v5_{tag}.pt'))
            if prob.stash_fields and prob._fields is not None:
                from .fieldmap import planes
                np.savez(os.path.join(OUT, f'fields_{tag}.npz'), **planes(prob, aux, log, half_x_um=args.fields_half_x))

    log('objective params: ' + ' '.join(f'{k}={v}' for k, v in obj5.P.items()))
    masks = par.grad_masks()
    xb0, xb1, yb0, yb1, zb0, zb1 = prob.box_idx
    log(f'grid {prob.grid.Nx}x{prob.grid.Ny}x{prob.grid.Nz}  Sx={Sx:.2f}  atom_cx0={prob._atom_cx:+.3f}um  '
        f'cz={cz:.3f}um  box {xb1-xb0}x{yb1-yb0}x{zb1-zb0}  '
        f'optimizable hole cells {int(masks["sx"].sum())}/{N_CELLS}')

    opt = torch.optim.Adam([
        {'params': [theta['a']], 'lr': args.lr_a, 'name': 'a'},
        {'params': [theta['sx'], theta['sy']], 'lr': args.lr_sxsy, 'name': 'sxsy'},
        {'params': [theta['w']], 'lr': args.lr_w, 'name': 'w'},
        {'params': [theta['wf']], 'lr': args.lr_wf, 'name': 'wf'}], betas=(0.9, args.adam_beta2))
    lbfgs = args.optimizer == 'lbfgs'
    if lbfgs:
        if args.score_only:
            raise SystemExit('--optimizer lbfgs optimizes; --score_only only evaluates')
        from .lbfgs import MonotoneLBFGS
        LB_KEYS = ('a', 'sx', 'sy', 'w', 'wf')
        lr_of = {'a': args.lr_a, 'sx': args.lr_sxsy, 'sy': args.lr_sxsy, 'w': args.lr_w, 'wf': args.lr_wf}
        kept_cells = torch.zeros(N_CELLS, dtype=torch.bool)
        kept_cells[par.keep] = True
        # the kept cells' leaves (less the frozen hole axes) and every fine knot move, in units of one Adam step of their
        # group; a group with learning rate 0 stays where it is
        lb_scale = torch.cat([torch.full((theta[k].numel(),), lr_of[k], dtype=torch.float64) for k in LB_KEYS])
        lb_active = torch.cat([kept_cells & masks[k].cpu() if k in masks else torch.ones(theta[k].numel(), dtype=torch.bool)
                               for k in LB_KEYS]) & (lb_scale > 0)
        lb_scale = torch.where(lb_active, lb_scale, torch.ones_like(lb_scale))
        if args.lowdim:                 # the six global parameters of lowdim.py, in units of their SCALE steps
            from .lowdim import NAMES as LD_NAMES, SCALE as LD_SCALE
            lb_scale = torch.tensor(LD_SCALE, dtype=torch.float64)
            lb_active = torch.ones(len(LD_NAMES), dtype=torch.bool)
        lb = MonotoneLBFGS(lb_active, m=args.lbfgs_m, delta0=args.lbfgs_delta0, delta_max=args.lbfgs_delta_max,
                           delta_min=args.lbfgs_delta_min)

        def lb_flat(src):
            return torch.cat([src[k].detach().reshape(-1).to('cpu', torch.float64) for k in LB_KEYS])

        def lb_x(src):
            """The search coordinates of theta ``src`` (lowdim: of the current point, which src is)."""
            return ld.phi / lb_scale if args.lowdim else lb_flat(src) / lb_scale

        def lb_g(grads):
            """The gradient in the search coordinates (lowdim: J^T dL/dtheta)."""
            return ld.grad(grads) * lb_scale if args.lowdim else lb_flat(grads) * lb_scale

        def lb_set_(z):
            """theta <- the point z of the search (scaled coordinates)."""
            if args.lowdim:
                ld.set_(theta, z * lb_scale)
                return
            v, i = z * lb_scale, 0
            with torch.no_grad():
                for k in LB_KEYS:
                    n = theta[k].numel()
                    theta[k].copy_(v[i:i + n].view_as(theta[k]).to(theta[k].device, theta[k].dtype))
                    i += n
        if args.lowdim:
            log(f'[lowdim] {len(LD_NAMES)} global parameters ' + ', '.join(f'{n} (step {v:g})' for n, v in
                                                                         zip(LD_NAMES, LD_SCALE)))
        log(f'[lbfgs] {int(lb_active.sum())} active components, {args.lbfgs_m} curvature pairs, trust radius '
            f'{args.lbfgs_delta0:g} Adam steps (max {args.lbfgs_delta_max:g}; converged below {args.lbfgs_delta_min:g})')
    optim = lb if lbfgs else opt
    if args.lowdim and not lbfgs:
        raise SystemExit('--lowdim needs --optimizer lbfgs')
    ld = None                          # lowdim: the map of the six global parameters (made after P0 or on resume)

    def save_ckpt_(path, theta_, opt_, it_, best_, extra_):
        save_ckpt(path, theta_, opt_, it_, best_, dict(extra_, **({'lowdim': ld.state()} if ld is not None else {})))

    def ring_down(nt, ncyc, tag, **kw):
        """Forward-only ring-down of the current theta; failures are reported, not raised."""
        try:
            out = prob.run_ring_down(theta, nt_ckpt=int(nt), ncyc=float(ncyc), tag=tag, band_frac=args.rd_band_frac,
                                     port_gamma0=args.port_gamma0, **kw)
        except Exception as exc:                                            # noqa: BLE001
            msg = f'ring-down {tag} failed: {exc}'
            warnings.warn(msg)
            return dict(ok=False, warning_msg=msg)
        if out.get('ok') and out.get('Q'):
            rd_state['Q'] = float(out['Q'])
        if not out.get('ok'):
            out['warning_msg'] = f"ring-down {tag} failed ({out.get('reason', 'no physical pole')})"
            warnings.warn(out['warning_msg'])
        return out

    rd_state = {'Q': None}

    def rd_usable(p):
        """dft scores beta from the fields: its ring-down sets only the bin and the pin, so needs no ring-down beta."""
        return bool(p.get('ok') and p.get('kappa_tot_2pi_GHz')
                    and (prob.obj.score_dft or p.get('beta') is not None))

    def rd_len():
        """Ring-down length (reference steps): ckpt_nt, or at least rd_tau_mult energy lifetimes of the last Q."""
        Q = rd_state['Q']
        if args.rd_tau_mult <= 0 or not Q:
            return int(args.ckpt_nt)
        tau_s = float(Q) / (2 * math.pi * float(prob.f_target) * C0_UM)
        n = args.rd_tau_mult * tau_s / (float(prob.dt_ref) / C0_UM)
        half = max(1, int(args.ckpt_nt) // 2)
        return max(int(args.ckpt_nt), int(math.ceil(n / half)) * half)

    def repin_(f_res_meas, gain=None):
        """Conformal rescale that puts the resonance back on D2; returns (predicted f_res, log note)."""
        gain = args.repin_gain if gain is None else gain
        s = float(np.clip(1.0 + gain * (f_res_meas / F_D2 - 1.0), 1 - args.repin_clamp, 1 + args.repin_clamp))
        if ld is not None:
            ld.rescale_(theta, s)
        else:
            par.conformal_rescale_(theta, s)
        return f_res_meas / s, f's={s:.5f}'

    def score_of(a):
        """Figure of merit for best and the plateau (larger is better): the rate, or with --R_floor 1 / (1 - V)."""
        if vis_mode:
            return 1.0 / max(1.0 - float(a.get('V_at_Tw', 0.0)), 1e-12) if a.get('feasible') else 0.0
        return float(a.get('R_per_s', 0.0))

    def best_str(b, per_s=False):
        if vis_mode:
            return (f'{FOM}={b.get("V_at_Tw", 0):.8f} (1-{FOM}={1 - b.get("V_at_Tw", 0):.4e}) '
                    f'at R={args.R_floor/1e3:g}k/s')
        return f'R={b.get("R_per_s", -1):.0f}/s' if per_s else f'R={b.get("R_per_s", -1)/1e3:.2f}k/s'

    best = {'R_per_s': -1.0, 'score': -1.0, 'iter': -1}
    start_it, resumed_calib, rescored_from = 0, False, None
    lb_repin = {'gain': float(args.lbfgs_pin_gain)}     # lbfgs: re-pin gain, learnt from the re-measured resonance
    first_feas = None                  # first feasible iteration (--feasible_restart)
    reopened, plateau_restart = [], 0  # lbfgs: --lbfgs_reopen tags applied, and the plateau test's restart iteration
    if os.path.exists(os.path.join(OUT, 'checkpoints', 'latest.pt')):          # an interrupted run resumes
        ck = torch.load(os.path.join(OUT, 'checkpoints', 'latest.pt'), map_location='cpu', weights_only=False)
        first_feas = ck.get('first_feas_it')
        reopened, plateau_restart = list(ck.get('reopened', [])), int(ck.get('plateau_restart', 0))
        rescored_from = ck.get('rescored_from')      # lbfgs: iterations before it were scored the version-1 way
        if ck.get('kappa_from', 'ringdown') != args.kappa_from:
            raise SystemExit(f'latest.pt was scored with --kappa_from {ck.get("kappa_from", "ringdown")}, not '
                             f'{args.kappa_from}: another function (start a new run from its checkpoint with --init)')
        if ck.get('port_mode_id') != port_mode_id or (
                args.kappa_scale and ck.get('kappa_tot_scale') and ck['kappa_tot_scale'] != args.kappa_scale):
            raise SystemExit(f'latest.pt was scored with the port mode {ck.get("port_mode_id")} and the kappa scale '
                             f'{ck.get("kappa_tot_scale")}, not {port_mode_id} and {args.kappa_scale}')
        copy_theta_(theta, ck['theta'])
        if args.lowdim:
            from .lowdim import LowDim
            ld = LowDim.from_state(par, ck['lowdim']) if ck.get('lowdim') else LowDim(par, theta)
            log(f'[lowdim] resumed at {ld.describe()}')
        try:
            optim.load_state_dict(ck['opt'])
        except Exception as exc:                                            # noqa: BLE001
            if lbfgs:
                log(f'[lbfgs] latest.pt holds no search state ({exc}): the search starts afresh at its design')
        if lbfgs and (lb.delta_max, lb.delta_min) != (args.lbfgs_delta_max, args.lbfgs_delta_min):
            # the bounds are settings of the run, not of its state: a resume takes the command line's
            log(f'[lbfgs] trust-radius bounds {lb.delta_min:g}..{lb.delta_max:g} -> '
                f'{args.lbfgs_delta_min:g}..{args.lbfgs_delta_max:g} (radius {lb.delta:g})')
            lb.delta_max, lb.delta_min = float(args.lbfgs_delta_max), float(args.lbfgs_delta_min)
            lb.delta = min(max(lb.delta, lb.delta_min), lb.delta_max)
        start_it = max(ck['iter'] + 1, 0)
        best = ck.get('best', best)
        bp = os.path.join(OUT, 'checkpoints', 'best.pt')
        if os.path.exists(bp):
            bb = torch.load(bp, map_location='cpu', weights_only=False).get('best') or {}
            if bb.get('score', bb.get('R_per_s', -1.0)) > best.get('score', best.get('R_per_s', -1.0)) \
                    and (rescored_from is None or bb.get('iter', -1) >= rescored_from):
                best = bb
        if ck.get('f_res_sim'): prob.set_f_res(ck['f_res_sim'])
        if ck.get('kappa_wg_scale'): prob.kappa_wg_scale = ck['kappa_wg_scale']; resumed_calib = True
        if ck.get('kappa_tot_scale'): prob.kappa_tot_scale = ck['kappa_tot_scale']
        if ck.get('atom_cx') is not None: recenter(ck['atom_cx'])
        if ck.get('rd_Q'): rd_state['Q'] = float(ck['rd_Q'])
        if ck.get('lb_repin'): lb_repin['gain'] = float(ck['lb_repin']['gain'])
        log(f'RESUMED at iter {start_it}  best {best_str(best, per_s=True)} '
            f'(f_res={prob.f_target:.5f}, atom_cx={prob._atom_cx:+.3f}um)')
        if lbfgs and lb.x is not None and lb.version < MonotoneLBFGS.VERSION:
            # the stored losses mixed the ring-down of each unscaled trial with the forward pass of its re-pinned
            # design: score the accepted point again, start best and the plateau test afresh from it
            lb_set_(lb.x)
            lb.rebase()
            rescored_from = start_it
            if os.path.exists(bp):
                shutil.copyfile(bp, os.path.join(OUT, 'checkpoints', 'best_v1.pt'))
            log(f'[lbfgs] the search state predates re-measuring re-pinned trials (version 1): the accepted point is '
                f'scored again before the next trial, and best ({best_str(best)} @ iter {best["iter"]}, copied to '
                f'best_v1.pt) and the plateau test restart from it')
            best = {'R_per_s': -1.0, 'score': -1.0, 'iter': -1}
        elif lbfgs and args.lbfgs_reopen and args.lbfgs_reopen not in reopened and lb.x is not None:
            # the stop or the shrunk radius came from the measurement, not the loss: score the accepted point again and
            # search on from it, the plateau test counting only the iterates from here
            was, r0 = lb.status, lb.delta
            lb_set_(lb.x)
            lb.rebase()
            lb.delta = min(max(lb.delta, lb.delta0), lb.delta_max)
            reopened.append(args.lbfgs_reopen)
            plateau_restart = start_it
            log(f'[lbfgs] --lbfgs_reopen {args.lbfgs_reopen}: the search was {was!r} (radius {r0:.3g}); the accepted point '
                f'is scored again, the search reopens with radius {lb.delta:g} and the plateau test restarts at iter '
                f'{start_it} (best {best_str(best)} @ iter {best["iter"]} kept)')
        if lbfgs:
            lb.version = MonotoneLBFGS.VERSION

    def fmt(a):
        vis = f"{FOM}={a.get('V_at_Tw', 0):.8f}  " if vis_mode else ''    # 8 digits: 1 - V reaches 1e-4 at 5k/s
        return (vis + f"R={a.get('R_per_s', 0)/1e3:7.2f}k/s  T_w*={a.get('T_w_ns', 0):7.3f}ns  "
                f"kept={a.get('kept', 0):.3f}  {FOM}_ceil={a.get('V_ceiling', 0):.4f}  "
                f"{FOM}_inf={a.get('V_inf', 0):.4f}  <eta>={a.get('eta_mean', 0):.3f}  "
                f"<e2>={a.get('e2_mean', 0)*100:.2f}%" + (f"  <q>={a['q_mean']*100:.3f}%" if a.get('q_mean') else '')
                + (f"  <1-s>={a['dark_mean']*100:.3f}%" if a.get('dark_mean') else ''))

    # ── P0: put the starting design on D2, calibrate the fallback kappa scales ─────────────────────────────────
    if start_it == 0 and not resumed_calib:
        log('[P0] re-pin seed onto D2 + fallback kappa-scale calibration ...')
        for rp in range(args.p0_max):
            pole = ring_down(args.p0_nt, 8.0, f'p0_{rp}')
            if not pole.get('ok'):
                log(f'  [P0] checkpoint failed: {pole.get("warning_msg")}'); break
            f_res = pole['f_res_sim']; det = (f_res - F_D2) * C0_UM / 1e9
            log(f'  [P0.{rp}] f_res={f_res:.5f}  det={det:+.0f} GHz  Q={pole.get("Q"):.0f}  beta={pole.get("beta")}')
            if abs(det) <= args.repin_thresh_ghz:
                prob.set_f_res(f_res); break
            _, note = repin_(f_res)
            log(f'    re-pin {note}')
        pole = ring_down(rd_len(), args.ckpt_ncyc, 'p0_calib')
        if pole.get('ok'):
            prob.set_f_res(pole['f_res_sim'])
            prob.kappa_wg_scale = 1.0; prob.kappa_tot_scale = 1.0
            prob.obj.proxies_only = True
            try:
                with torch.no_grad():
                    _, raw = prob.forward(theta)
            finally:
                prob.obj.proxies_only = False
            kt_truth = pole['kappa_tot_2pi_GHz']; beta_t = min(0.9 if pole.get('beta') is None else pole['beta'], 1.0)
            if pole.get('beta') is None and not prob.obj.score_dft:
                log('[P0] the ring-down gave no beta: 0.9 ASSUMED for the fallback calibration')
            prob.kappa_wg_scale = (beta_t * kt_truth) / raw['kappa_wg_2pi_GHz']
            prob.kappa_tot_scale = kt_truth / (raw['kappa_tot_raw'] / TWO_PI_GHZ)
            if prob.obj.score_dft:                  # kappa's unit scale only; beta needs no calibration
                if args.kappa_scale:
                    prob.kappa_tot_scale = float(args.kappa_scale)
                prob.kappa_wg_scale = prob.kappa_tot_scale
            with torch.no_grad():
                _, cal = prob.forward(theta, beta_truth=beta_t, kappa_tot_truth_radps=kt_truth * TWO_PI_GHZ)
            dump_v5('p0', cal)
            log(f'[P0] seed physics: kappa_tot={kt_truth:.2f} GHz  beta={beta_t:.3f}'
                + (f' (dft {cal["beta_raw"]:.5f}, port flux {cal["beta_port_flux"]:.5f}'
                   + ('' if cal.get('beta_overlap_E') is None else f', E-only overlap {cal["beta_overlap_E"]:.5f}')
                   + (', INVALID' if cal.get('beta_over_1') else '') + ')'
                   if prob.obj.score_dft else '')
                + f'  Q={pole.get("Q"):.0f}  C_c={cal.get("C_center"):.3f}  {fmt(cal)}  <C>={cal.get("C_mean"):.2f}')
            log(f'[P0] fallback scales  s_wg={prob.kappa_wg_scale:.4e}  s_kappa={prob.kappa_tot_scale:.4e}')
        elif prob.obj.score_dft and not args.kappa_scale:    # (before the save: a rerun would resume unit scales)
            raise SystemExit('--kappa_from dft: the P0 calibration failed and no --kappa_scale is given')
        elif prob.obj.score_dft:
            prob.kappa_tot_scale = prob.kappa_wg_scale = float(args.kappa_scale)
        save_ckpt_(os.path.join(OUT, 'checkpoints', 'latest.pt'), theta, optim, -1, best,
                  {'f_res_sim': prob.f_target, 'kappa_wg_scale': prob.kappa_wg_scale,
                   'kappa_tot_scale': prob.kappa_tot_scale, 'atom_cx': prob._atom_cx, 'rd_Q': rd_state['Q'],
                   'first_feas_it': first_feas, 'kappa_from': args.kappa_from, 'port_mode': args.port_mode,
                   'port_mode_id': port_mode_id})

    if args.lowdim and ld is None:
        from .lowdim import LowDim
        ld = LowDim(par, theta)
        log('[lowdim] the start (after its re-pin) is phi = 0: ' + ld.describe())

    if prob.obj.score_dft:
        log(f'[dft] beta = forward guided power on the port mode ({port_mode_id}) / box flux, kappa = box flux / '
            f'energy x {prob.kappa_tot_scale:.6e} ('
            + (f'from {args.kappa_scale_from}' if args.kappa_scale_from else '--kappa_scale' if args.kappa_scale
               else 'resumed' if resumed_calib else 'P0 calibration') + ')')

    if args.rd_extra_nt:                # ring-down length study of the beta estimators (no effect on the run)
        rows = []
        for nt_x in args.rd_extra_nt:
            o = ring_down(nt_x, args.ckpt_ncyc, f'rdlen_{nt_x}')
            rows.append({k: o.get(k) for k in ('ok', 'f_res_THz', 'Q', 'beta', 'beta_mode', 'port_gamma',
                                               'port_gamma_windows', 'beta_flux_raw', 'kappa_tot_2pi_GHz',
                                               'U_ripple_pp', 't_off_frac', 'beta_gate_frac', 'nt_fdtdx', 'dt_s')}
                        | {'nt_ckpt': int(nt_x)})
            with open(os.path.join(OUT, 'rd_extra.json'), 'w') as fh:
                json.dump(rows, fh, indent=1)
            log(f'[rdlen] nt_ckpt={nt_x}: Q={o.get("Q")} beta={o.get("beta")} beta_mode={o.get("beta_mode")} '
                f'gamma={o.get("port_gamma")} windows={o.get("port_gamma_windows")} raw={o.get("beta_flux_raw")}')

    if args.rd_extra_gate:              # beta-gate study of the beta estimators (no effect on the run)
        rows = []
        for gf in args.rd_extra_gate:
            o = ring_down(rd_len(), args.ckpt_ncyc, f'rdgate_{gf:g}', beta_gate_frac=float(gf), u_fit_frac=float(gf))
            rows.append({k: o.get(k) for k in ('ok', 'f_res_THz', 'Q', 'beta', 'beta_mode', 'port_gamma',
                                               'port_gamma_windows', 'beta_flux_raw', 'kappa_tot_2pi_GHz',
                                               'kappa_wg_mode_2pi_GHz', 'U_ripple_pp', 't_off_frac', 'beta_gate_frac')}
                        | {'gate_frac': float(gf)})
            with open(os.path.join(OUT, 'rd_gate.json'), 'w') as fh:
                json.dump(rows, fh, indent=1)
            log(f'[rdgate] beta gate {gf:g} T: Q={o.get("Q")} beta={o.get("beta")} beta_mode={o.get("beta_mode")} '
                f'gamma={o.get("port_gamma")} raw={o.get("beta_flux_raw")} ripple={o.get("U_ripple_pp")}')

    R_by_it = {}                       # best-eligible score per iteration, for the plateau test (rebuilt on resume)
    if args.plateau_window > 0:
        for f_ in glob.glob(os.path.join(OUT, 'checkpoints', 'it[0-9][0-9][0-9].pt')):
            c_ = torch.load(f_, map_location='cpu', weights_only=False)
            a_ = c_.get('aux') or {}
            if a_.get('feasible') and not a_.get('edge_bin') and c_.get('iter') is not None \
                    and c_.get('lbfgs_event') in (None, 'start', 'accept', 'restart', 'anchor', 'rebase') \
                    and not a_.get('beta_over_1') \
                    and (rescored_from is None or int(c_['iter']) >= rescored_from):            # lbfgs: accepted
                R_by_it[int(c_['iter'])] = score_of(a_)
        log(f'[plateau] window={args.plateau_window} tol={args.plateau_tol:.2%} from it{args.plateau_from}'
            + (' after the first feasible iteration' if args.feasible_restart else '') +
            f'; {len(R_by_it)} earlier iterations on disk')
    if args.feasible_restart and not lbfgs:
        log('[feasible restart] Adam moments reset at the first feasible iteration '
            + (f'(it{first_feas}, already done)' if first_feas is not None else '(not reached yet)'))

    if lbfgs:
        if lb.status == 'converged':
            log(f'===== DONE (the L-BFGS search had converged)  best {best_str(best)} @ iter {best["iter"]} =====')
            logf.close(); return

        def lb_report(z, f, g, **kw):
            if lb.x is None and not (kw.get('ok', True) and f is not None and math.isfinite(f) and g is not None):
                log('[lbfgs] the starting design has no usable loss and gradient (ring-down failed, off the window, '
                    'not finite or an invalid beta): the search cannot start')
                raise SystemExit(2)
            return lb.report(z, f, g, **kw)

        def apply_scales(a):
            if a.get('kappa_wg_scale_eff'): prob.kappa_wg_scale = float(a['kappa_wg_scale_eff'])
            if a.get('kappa_tot_scale_eff'): prob.kappa_tot_scale = float(a['kappa_tot_scale_eff'])

    for it in range(start_it, args.iters):
        la, ls, lw, phase = phase_lrs(it, args.phases, (args.lr_a, args.lr_sxsy, args.lr_w))
        lwf = lw * (args.lr_wf / max(args.lr_w, 1e-30))
        for grp in opt.param_groups:
            grp['lr'] = {'a': la, 'sxsy': ls, 'w': lw, 'wf': lwf}[grp['name']]
        if lbfgs:
            phase = 'lbfgs'
        t0 = time.time()
        pole = ring_down(rd_len(), args.ckpt_ncyc, f'it{it}')
        if lbfgs and rd_usable(pole):
            # lbfgs: a trial off D2 is rescaled and measured again, so that its loss is the rescaled design's own
            det0 = (float(pole['f_res_sim']) - F_D2) * C0_UM / 1e9
            if abs(det0) > args.lbfgs_pin_ghz:
                _, note = repin_(float(pole['f_res_sim']), gain=lb_repin['gain'])
                pole = ring_down(rd_len(), args.ckpt_ncyc, f'it{it}_pinned')
                if rd_usable(pole):
                    det1 = (float(pole['f_res_sim']) - F_D2) * C0_UM / 1e9
                    frac = 1.0 - det1 / det0                    # the share of the predicted shift the rescale gave
                    g_old = lb_repin['gain']
                    if abs(det0) >= 10.0 and 0.2 <= frac <= 3.0:       # (a short pin measures the share poorly)
                        lb_repin['gain'] = float(np.clip(g_old / frac, 0.5, 4.0))
                    log(f'    [re-pin] {note} at gain {g_old:.2f}: ring-down det {det0:+.0f} -> {det1:+.0f} GHz '
                        f'({frac:.0%} of the way); gain now {lb_repin["gain"]:.2f}')
                else:
                    log(f'    [re-pin] {note}: the rescaled design has no usable ring-down (the trial is rejected)')
        beta_truth = kt_truth_radps = det_rd = None
        if rd_usable(pole):
            f_res_meas = float(pole['f_res_sim'])
            det_meas = det_rd = (f_res_meas - F_D2) * C0_UM / 1e9
            if abs(det_meas) > args.repin_thresh_ghz and not lbfgs:     # (lbfgs: re-pinned and measured above)
                f_new, note = repin_(f_res_meas)
                prob.set_f_res(f_new)
                log(f'    [start re-pin] {note} (ring-down det={det_meas:+.0f} GHz -> ~D2)')
            else:
                prob.set_f_res(f_res_meas)
            beta_truth = None if pole.get('beta') is None else min(float(pole['beta']), 1.0)
            kt_truth_radps = float(pole['kappa_tot_2pi_GHz']) * TWO_PI_GHZ
            Q_truth = pole.get('Q')
        else:
            Q_truth = None
            log(f'    ! ring-down failed @ it{it} ({pole.get("warning_msg", "")}); falling back to last kappa-scales')

        opt.zero_grad(set_to_none=True)
        loss = aux = None              # free the previous iteration's graph before building the next one
        try:
            with (torch.no_grad() if args.score_only else contextlib.nullcontext()):
                loss, aux = prob.forward(theta, beta_truth=beta_truth, kappa_tot_truth_radps=kt_truth_radps)
        except ValueError as exc:      # lbfgs: a trial outside the objective's tables is a rejected trial
            if not lbfgs or lb.x is None or 'table' not in str(exc):
                raise
            import traceback
            loss = aux = None
            lb_ev = lb_report(lb_x(theta), float('nan'), None, ok=False)
            log(f'[{it:3d}|{phase:6s}] the forward pass failed ({exc}; raised at '
                f'{traceback.extract_tb(exc.__traceback__)[-1].filename.split("/")[-1]}:'
                f'{traceback.extract_tb(exc.__traceback__)[-1].lineno})  {lb_ev["event"].upper()} '
                f'radius={lb_ev["delta"]:.3g} pairs={lb_ev["pairs"]}' + (f' ({lb_ev["note"]})' if lb_ev['note'] else '')
                + f'  {time.time()-t0:.0f}s')
            if lb_ev['event'] == 'anchor_declined':
                lb.declined = (float(prob._atom_cx), lb.n_accepted)
                recenter(lb.anchor_from)
            lb_set_(lb.trial())
            save_ckpt_(os.path.join(OUT, 'checkpoints', 'latest.pt'), theta, optim, it, best,
                      {'f_res_sim': prob.f_target, 'kappa_wg_scale': prob.kappa_wg_scale,
                       'kappa_tot_scale': prob.kappa_tot_scale, 'atom_cx': prob._atom_cx, 'rd_Q': rd_state['Q'],
                       'first_feas_it': first_feas, 'lb_repin': dict(lb_repin), 'rescored_from': rescored_from,
                       'kappa_from': args.kappa_from, 'port_mode': args.port_mode, 'port_mode_id': port_mode_id,
                       'reopened': reopened, 'plateau_restart': plateau_restart})
            if lb.status == 'converged':
                log(f'[lbfgs] converged: no step longer than {args.lbfgs_delta_min:g} Adam steps lowers the loss; '
                    f'best {best_str(best)} @ iter {best["iter"]}: stopping')
                break
            if args.max_wall_s > 0 and it < args.iters - 1 and (time.time() - T_START) > args.max_wall_s:
                log(f'===== PAUSED (wall budget {args.max_wall_s:.0f}s spent) after iter {it}; rerun the same command '
                    f'to resume  best {best_str(best)} @ iter {best["iter"]} =====')
                logf.close(); return
            continue
        det = aux['detuning_GHz']
        if vis_mode and prob.obj._v5_inputs is not None:
            a_r = rescore_v5(obj5, prob.obj._v5_inputs, R_floor=None)[1]
            aux['R_at_Vt'] = a_r['R_per_s'] if a_r.get('feasible') else 0.0
        score = score_of(aux)
        onwindow = abs(det) <= args.repin_offwindow_ghz
        dump_v5(f'it{it:03d}', aux)
        finite = bool(torch.isfinite(loss))
        theta_pre = {k: v.detach().clone() for k, v in theta.items()}
        phi_pre = None if ld is None else ld.phi.clone()
        cx_eval = float(prob._atom_cx)
        if not lbfgs:                  # (lbfgs: the fallback scales of accepted points only)
            if aux.get('kappa_wg_scale_eff'): prob.kappa_wg_scale = float(aux['kappa_wg_scale_eff'])
            if aux.get('kappa_tot_scale_eff'): prob.kappa_tot_scale = float(aux['kappa_tot_scale_eff'])

        stepped, lb_ev = False, None
        if lbfgs and not (finite and onwindow):            # a trial without a usable loss: backtrack
            lb_ev = lb_report(lb_x(theta_pre), float('nan'), None, ok=False)
        if finite and onwindow and not args.score_only:
            loss.backward()
            prob.tweezer_backward(theta)
            if args.check_split_grad and it == start_it and prob.split_tw_adjoint:
                g_split = {k: theta[k].grad.detach().clone() for k in theta}
                opt.zero_grad(set_to_none=True)
                prob.split_tw_adjoint = False
                loss_j, _ = prob.forward(theta, beta_truth=beta_truth, kappa_tot_truth_radps=kt_truth_radps)
                loss_j.backward()
                prob.split_tw_adjoint = True
                for k in theta:
                    gj = theta[k].grad.detach()
                    log(f'    [split-adjoint check] {k}: max|g_split - g_joint| / max|g_joint| = '
                        f'{float((g_split[k] - gj).abs().max() / (gj.abs().max() + 1e-300)):.3e}  '
                        f'(loss {float(loss):.8f} vs {float(loss_j):.8f})')
                    theta[k].grad = g_split[k]
                del loss_j
            grads_ok = all(theta[k].grad is not None and bool(torch.isfinite(theta[k].grad).all()) for k in theta)
            if lbfgs:
                if grads_ok:
                    par.apply_grad_masks_(theta, masks)
                # a trial whose ring-down failed is scored with the fallback scales: another function, rejected
                lb_ev = lb_report(lb_x(theta_pre), float(loss),
                                  lb_g({k: theta[k].grad for k in LB_KEYS}) if grads_ok else None,
                                  branch=bool(aux.get('feasible')), site=cx_eval,
                                  ok=grads_ok and kt_truth_radps is not None and not aux.get('beta_over_1'))
                stepped = lb_ev['accepted']
                if stepped and aux.get('feasible') and first_feas is None:
                    first_feas = it
                    log(f'    [lbfgs] it{it} is the first feasible iterate'
                        + (': curvature memory cleared, trust radius reset'
                           if lb_ev['event'] == 'restart' or 'new branch' in lb_ev['note'] else '')
                        + f'; plateau test from it{first_feas + args.plateau_from}')
            elif grads_ok and not aux.get('beta_over_1'):
                par.apply_grad_masks_(theta, masks)
                for k in theta:
                    g = theta[k].grad
                    theta[k].grad = g / (g.abs() + 1.0)
                if args.feasible_restart and first_feas is None and aux.get('feasible'):
                    opt.state.clear()               # fresh moments: this step is Adam's first
                    first_feas = it
                    log(f'    [feasible restart] it{it} is the first feasible iteration: Adam moments reset, '
                        f'plateau test from it{first_feas + args.plateau_from}')
                opt.step(); stepped = True

        log(f'[{it:3d}|{phase:6s}] {fmt(aux)}  <C>={aux.get("C_mean", 0):.2f}  Cmax={aux.get("C_max", 0):.1f}  '
            f'<tau>={aux.get("tau_mean_ns", 0):.2f}ns  beta={aux["beta"]:.3f}'
            + (('(dft; rd ' + ('n/a' if beta_truth is None else f'{beta_truth:.3f}')
                + f', port flux {aux["beta_port_flux"]:.4f})' if kt_truth_radps is not None else '')
               if prob.obj.score_dft else '' if beta_truth is None else '(rd)')
            + f'  Q={aux["Q"]:.0f}' + (f'(rd {Q_truth:.0f})' if prob.obj.score_dft and Q_truth else '')
            + f'  g={aux["g_center_2pi_GHz"]:.3f}GHz  C_c={aux["C_center"]:.2f}  '
            f'4g/k={aux.get("fourg_over_kappa", 0):.3f}  ktot={aux["kappa_tot_2pi_GHz"]:.1f}  det={det:+.0f}GHz  '
            + (f'D2det={det_rd:+.0f}GHz  ' if lbfgs and det_rd is not None else '') +
            f'antinode_x={aux["antinode_x_um"]:+.3f}um  '
            f'tw_sig={aux["tweezer"]["sigma_nm"]}nm tw_z={aux["tweezer"]["z_nm"]:.0f}nm '
            f'tw_U0={aux["tweezer"]["depth_uK"]:.0f}uK  '
            + (f'boltz_sig={aux["tweezer"]["boltz_sigma_nm"]}nm boltz_z={aux["tweezer"]["boltz_z_nm"]:.1f}nm '
               f'boltz_x={aux["tweezer"]["boltz_mean_nm"][0]:.1f}nm ess={aux["tweezer"]["ess"]:.0f}  '
               if 'boltz_sigma_nm' in aux['tweezer'] else '') +
            f'L_fab={aux.get("L_fab", 0):.3f}  loss={float(loss):.4f}  '
            f'{"feas" if aux.get("feasible") else "INFEAS"}{"/sat" if aux.get("saturated") else ""}  '
            + (f'{lb_ev["event"].upper()} |dz|={lb_ev["step"]:.3g}'
               + ('' if lb_ev['rho'] is None else f' rho={lb_ev["rho"]:.2f}')
               + f' radius={lb_ev["delta"]:.3g} pairs={lb_ev["pairs"]}' + (f' ({lb_ev["note"]})' if lb_ev['note'] else '')
               if lb_ev else ('step' if stepped else 'SKIP'))
            + f'  {time.time()-t0:.0f}s  '
            + ('' if lbfgs else f'lr={la:.0e}/{ls:.0e}/{lw:.0e}  ') + f'{_mem()}'
            + (f"  [R@{FOM}{X_target:g}={aux.get('R_at_Vt', 0)/1e3:.2f}k/s]" if vis_mode else ''))

        if phi_pre is not None:
            log(f'    [lowdim] {ld.describe(phi_pre)}')
        if aux.get('beta_over_1'):
            log(f'    ! beta = {aux["beta_raw"]:.5f} above the port-flux bound {aux["beta_port_flux"]:.5f} (or that '
                f'above 1): an invalid evaluation (not stepped from, not eligible for best)')
        if vis_mode and aux.get('V_rises_beyond'):
            log(f'    ! Vbar rises beyond the window (scan max 1-V {1 - aux["V_max_beyond"]:.4e} vs '
                f'{1 - aux["V_at_Tw"]:.4e} at T_w*): the narrowest window is not the best one at this rate')
        moved = not lbfgs or stepped            # lbfgs: the atom box and the frequency grid follow accepted points only
        if lbfgs and moved:
            apply_scales(aux)
        if lbfgs and lb_ev is not None and lb_ev['event'] == 'anchor_declined':
            lb.declined = (cx_eval, lb.n_accepted)
            recenter(lb.anchor_from)
            log(f'    [lbfgs] the antinode at {cx_eval:+.3f} um scores worse than the one at {lb.anchor_from:+.3f} um: '
                f'the atom stays there')
        if args.track_antinode and finite and moved:
            cx_new = float(aux.get('antinode_cell_x_um', aux['antinode_x_um']))
            if not lbfgs:
                recenter(cx_new)
            # another antinode, not the same cell (the starting box is not snapped to the cell centres); after a site
            # scored worse than the current one, no other is tried for 10 accepted points (near-ties of the strongest
            # antinode would otherwise cost an evaluation every few steps)
            elif (abs(cx_new - cx_eval) > 0.75 * args.dx and lb.status == 'search' and lb_ev['event'] != 'anchor'
                  and not (lb.declined and lb.n_accepted - lb.declined[1] < 10)):
                # the loss at the new site is another function: score the accepted design there before the next trial
                recenter(cx_new)
                lb.reanchor(cx_eval)
                log(f'    [lbfgs] the strongest antinode moved to {cx_new:+.3f} um: the design is scored there before '
                    f'the next step and the better site is kept')
        if finite and onwindow and moved:
            prob.set_f_res(float(aux['f_hat_sim']))
        if lbfgs:
            lb_set_(lb.trial())                 # the next trial (the accepted point itself once converged)

        extra = {'f_res_sim': prob.f_target, 'kappa_wg_scale': prob.kappa_wg_scale,
                 'kappa_tot_scale': prob.kappa_tot_scale, 'atom_cx': prob._atom_cx, 'atom_cx_eval': cx_eval,
                 'rd_Q': rd_state['Q'], 'first_feas_it': first_feas, 'lb_repin': dict(lb_repin),
                 'rescored_from': rescored_from, 'kappa_from': args.kappa_from, 'port_mode': args.port_mode,
                 'port_mode_id': port_mode_id, 'reopened': reopened, 'plateau_restart': plateau_restart,
                 'beta_truth': beta_truth, 'Q_truth': Q_truth, 'kappa_truth_2pi_GHz': pole.get('kappa_tot_2pi_GHz'),
                 'aux': {k: v for k, v in aux.items() if isinstance(v, SCALAR)}}
        if finite or lbfgs:
            save_ckpt_(os.path.join(OUT, 'checkpoints', 'latest.pt'), theta, optim, it, best, extra)
        if finite:
            torch.save({'theta': {k: v.detach().cpu() for k, v in theta_pre.items()}, 'iter': it,
                        'aux': extra['aux'], 'atom_cx': cx_eval, 'atom_cx_eval': cx_eval,
                        'beta_truth': beta_truth, 'kappa_truth_2pi_GHz': pole.get('kappa_tot_2pi_GHz'),
                        **({'lbfgs_event': lb_ev['event']} if lbfgs else {}),
                        **({'lowdim_phi': phi_pre.tolist()} if phi_pre is not None else {})},
                       os.path.join(OUT, 'checkpoints', f'it{it:03d}.pt'))
        # Iterations whose window reaches the 30-ns cap (V(inf) >= V_target) are eligible: the rate is continuous
        # across that boundary. lbfgs: accepted iterates only (a rejected trial has the higher loss)
        eligible = (finite and onwindow and (not aux.get('edge_bin')) and aux.get('feasible') and moved
                    and not aux.get('beta_over_1'))
        if eligible and score > best.get('score', best['R_per_s']):
            best = {'R_per_s': float(aux.get('R_per_s', 0.0)), 'score': score, 'V_at_Tw': aux.get('V_at_Tw'),
                    'T_w_ns': aux.get('T_w_ns'), 'kept': aux.get('kept'),
                    'V_ceiling': aux.get('V_ceiling'), 'V_inf': aux.get('V_inf'),
                    'saturated': bool(aux.get('saturated')), 'iter': it}
            save_ckpt_(os.path.join(OUT, 'checkpoints', 'best.pt'), theta_pre, optim, it, best, extra)
            log(f'    *** new best {best_str(best)} (T_w*={aux["T_w_ns"]:.3f}ns, kept={aux["kept"]:.3f}) '
                f'@ iter {it} ***')
        if eligible:
            R_by_it[it] = score
        if lbfgs and lb.status == 'converged':
            log(f'[lbfgs] converged: no step longer than {args.lbfgs_delta_min:g} Adam steps lowers the loss; '
                f'best {best_str(best)} @ iter {best["iter"]}: stopping')
            break
        W = int(args.plateau_window)
        p_from = args.plateau_from + ((first_feas if first_feas is not None else args.iters)
                                      if (args.feasible_restart or lbfgs) else 0)
        # lbfgs: the window counts accepted iterates (the trials in between only look for the step)
        win = sorted(k for k in R_by_it if k <= it)[-W:] if lbfgs else list(range(it - W + 1, it + 1))
        if W > 0 and it >= p_from + W - 1 and it < args.iters - 1 and len(win) == W \
                and win[0] >= max(p_from, plateau_restart) \
                and (eligible or not lbfgs):
            now = max((v for k, v in R_by_it.items() if k <= it), default=0.0)
            then = max((v for k, v in R_by_it.items() if k < win[0]), default=0.0)
            if then > 0 and now / then - 1.0 < args.plateau_tol:
                what = (f'1-{FOM} {1/then:.5f} -> {1/now:.5f}' if vis_mode else
                        f'R {then/1e3:.2f} -> {now/1e3:.2f}k/s')
                log(f'[plateau] best {what} over iterations {win[0]}-{it}' + (f' ({W} accepted)' if lbfgs else '')
                    + f' ({(now/then-1)*100:+.3f}%, below {args.plateau_tol:.2%}): stopping')
                break
        if args.max_wall_s > 0 and it < args.iters - 1 and (time.time() - T_START) > args.max_wall_s:
            log(f'===== PAUSED (wall budget {args.max_wall_s:.0f}s spent) after iter {it}; rerun the same command '
                f'to resume  best {best_str(best)} @ iter {best["iter"]} =====')
            logf.close(); return

    log(f'===== DONE  best {best_str(best)} @ iter {best["iter"]} =====')
    logf.close()


if __name__ == '__main__':
    main()
