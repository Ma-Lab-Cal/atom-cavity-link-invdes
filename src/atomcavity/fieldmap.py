"""Field maps of one design for the figures: the sigma+ cooperativity C and the single-photon field amplitude |E| of
the cavity mode and the tweezer potential on the planes through the trap, with the slab and the simulated thermal cloud
(GPU).

    python -m atomcavity.fieldmap --out results/fieldmap_seed --init seed

The problem is built as ``atomcavity.optimize`` builds it (same defaults and domain; the tweezer intensity scale is
anchored on ``--tw_calib``, default the design itself), a ring-down measures the resonance, Q and beta, and one cavity
solve gives C = 4 g^2 / (kappa gamma) with the objective's energy weights, sigma+ projection and kappa, on the planes
y = 0 (along the beam) and x = trap (across it) instead of the atom box only. The C box of the same solve, which the
objective sees, is stored with it (and must agree with the planes where they overlap). Writes fieldmap.npz:

    x_um, z_um            cavity-grid coordinates: x from the trap, z from the top surface of the slab
    y_um                  cavity-grid y of the quarter domain (y >= 0; the plane y = 0 is its first row)
    C_xz, eps_xz          C and the permittivity on the plane y = 0 (rows x, columns z; quarter domain z >= mid-plane)
    C_yz, eps_yz          the same on the plane x = trap (rows y, columns z)
    E1_xz, E1_yz          single-photon field amplitude |E| (V/m, all three components) on the same planes:
                          |E1|^2 = hbar / (2 eps0) sum_k w_k omega_k / U_k |E_k|^2, the weights of g (g = d |E1_sigma+| / hbar)
    tw_x_um, tw_y_um, tw_z_um, U_xz_uK, U_yz_uK   tweezer potential U = -alpha |E|^2 on its own grid (z from the top
                          surface), planes through the beam axis
    sigma_nm, center_nm   the simulated cloud: widths and trap centre (x, y, z from the top surface)
    C_box, box_x/y/z_um   the objective's C box and its coordinates (relative to the trap centre)
    and scalars: atom_cx_um, f_res_THz, Q, beta, kappa_2pi_GHz, depth_uK, max_rel_dev_plane_vs_box
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np
import torch

from .constants import C0_UM, EPS0_SI, F_D2, GAMMA_RB, HBAR, N_CELLS, THICKNESS_UM


def main(argv=None):
    for k, v in (('XLA_PYTHON_CLIENT_PREALLOCATE', 'false'), ('XLA_PYTHON_CLIENT_ALLOCATOR', 'platform'),
                 ('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')):
        os.environ.setdefault(k, v)
    from .fields import fdtdx_fields_torch
    from .geometry import CavityGeometry, parse_cells
    from .objective import ObjectiveV5
    from .optimize import build_parser, copy_theta_, load_theta
    from .problem import AtomCavityProblem

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--init', default='seed', help="design: 'seed', a theta JSON or a checkpoint")
    ap.add_argument('--domain', default='seed', help='size the domain from this design (as the paper runs: seed)')
    ap.add_argument('--tw_calib', default='seed', help='anchor the tweezer intensity scale on this design')
    ap.add_argument('--atom_cx', type=float, default=None, help='trap x (um, shifted frame); default: the design '
                    "file's atom_cx_eval, else the driver's starting antinode")
    ap.add_argument('--half_x_um', type=float, default=2.0, help='half-width of the stored x window around the trap')
    ap.add_argument('--cpu', action='store_true')
    a = ap.parse_args(argv)
    args = build_parser().parse_args(['--out', a.out] + (['--cpu'] if a.cpu else []))      # the driver's defaults
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, 'fieldmap.log'), 'a')

    def log(*m):
        s = ' '.join(str(x) for x in m); print(s, flush=True); logf.write(s + '\n'); logf.flush()

    if a.cpu:
        os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    dev, dt = ('cpu' if a.cpu else 'cuda'), torch.float32
    log(f'===== FIELDMAP init={a.init} domain={a.domain} tw_calib={a.tw_calib}')

    # ── the driver's domain and problem ─────────────────────────────────────────────────────────────────────────
    keep = parse_cells(args.keep_cells)
    par0 = CavityGeometry(dev, dt, keep=keep, antinode_x_um=args.antinode_x, n_fine=args.n_fine,
                          half_span_um=args.fine_span)
    theta0 = par0.init_theta(requires_grad=False)
    copy_theta_(theta0, load_theta(a.domain))
    lo_edge, hi_edge = par0.hole_extent(theta0)
    npml_x = 8
    left = lo_edge - args.feeder_um - (npml_x + 2.5) * args.dx
    right = hi_edge + args.back_um + npml_x * args.dx
    x_shift = round(-0.5 * (left + right) / args.dx) * args.dx
    half = max(abs(left + x_shift), abs(right + x_shift))
    Sx = (2 * int(math.ceil(half / args.dx - 0.5)) + 1) * args.dx
    antinode_x = float(args.antinode_x) + x_shift
    par = CavityGeometry(dev, dt, keep=keep, x_shift_um=x_shift, antinode_x_um=args.antinode_x, n_fine=args.n_fine,
                         half_span_um=args.fine_span)
    polys = par.hole_polys(theta0)
    theta = par.init_theta(requires_grad=False)
    copy_theta_(theta, load_theta(a.init))
    log(f'domain Sx={Sx:.3f} um  x_shift={x_shift:+.4f} um  ({len(par.keep)} holes, cells {par.keep[0]}-{par.keep[-1]};'
        f' {N_CELLS} in the seed)')
    prob = AtomCavityProblem(
        par, polys, Sx=Sx, Sy=args.sy, Sz=args.sz, dx=args.dx, dz=args.dz, nt=args.nt, defect_x=x_shift,
        antinode_x_um=antinode_x, trap_height_um=args.z0_nm * 1e-3,
        box_half_um=(args.box_half_xy, args.box_half_xy, args.box_half_z), antinode_search_um=args.antinode_search,
        curl_order=args.curl_order, num_checkpoints=args.fdtdx_checkpoints, tw_nt=args.tw_nt, tw_dz_um=args.tw_dz,
        tw_nz=args.tw_nz, tw_depth_uK=1686.9 * args.tw_power_mW, tw_T_uK=args.T_uK, device=dev, dtype=dt,
        backend='cpu' if a.cpu else 'gpu', log=log)
    theta_cal = {k: v.detach().clone() for k, v in theta.items()}
    copy_theta_(theta_cal, load_theta(a.tw_calib))
    prob.calibrate_tweezer(theta_cal)
    cz = prob.thickness / 2.0 + args.z0_nm * 1e-3
    cx = a.atom_cx
    if cx is None and str(a.init).endswith('.json'):
        import json
        cx = json.load(open(a.init)).get('atom_cx_eval')
    if cx is None and str(a.init).endswith('.pt'):
        cx = torch.load(a.init, map_location='cpu', weights_only=False).get('atom_cx_eval')
    cx = prob._atom_cx if cx is None else float(cx)
    prob.recenter_atom_box(cx)
    prob.obj.v5_center = (float(prob._atom_cx), float(cz))
    prob.obj.v5_objective = ObjectiveV5(dict(
        T_uK=args.T_uK, f_x_kHz=args.f_x_kHz, f_y_kHz=args.f_y_kHz, f_z_kHz=args.f_z_kHz, z0_nm=args.z0_nm,
        V_target=args.V_target, T_att_us=args.T_att_us, t_p_ps=args.t_p_ps, T_w_max_ns=args.T_w_max_ns,
        eta_fib=args.eta_fib, K_C=args.K_C, n_sobol_log2=args.n_sobol_log2), device=dev)
    prob.obj.pole_filter = True
    prob.obj.stash_v5 = True

    # ── resonance, then one cavity solve ────────────────────────────────────────────────────────────────────────
    pole = prob.run_ring_down(theta, nt_ckpt=int(args.ckpt_nt), ncyc=float(args.ckpt_ncyc), tag='map', band_frac=0.05)
    if not pole.get('ok'):
        raise SystemExit(f'ring-down failed: {pole}')
    prob.set_f_res(float(pole['f_res_sim']))
    beta_t = min(float(pole['beta']), 1.0)
    kt = float(pole['kappa_tot_2pi_GHz']) * 2 * np.pi * 1e9
    det = (pole['f_res_sim'] - F_D2) * C0_UM / 1e9
    log(f"ring-down: f_res={pole['f_res_sim'] * C0_UM / 1e12:.5f} THz  det={det:+.0f} GHz  Q={pole['Q']:.0f}  "
        f"beta={beta_t:.4f}  trap x={prob._atom_cx:+.3f} um")
    with torch.no_grad():
        _, eps = prob.rasterize(theta)
        eps_tw = prob._eps_tw(eps)
        cen, sig, tw_info = prob._cloud.cloud_params(eps_tw, prob._dx, prob._dx, prob.tw['dz_um'], prob._z_tw)
        prob.obj.v5_sigma_um = torch.stack([s_.reshape(()) for s_ in sig])
        zc = cen[2] if torch.is_tensor(cen[2]) else torch.as_tensor(float(cen[2]), dtype=eps.dtype, device=eps.device)
        zero = torch.zeros((), dtype=zc.dtype, device=zc.device)
        prob.obj.v5_center_shift_um = torch.stack([zero, zero, zc - cz])
        I_tw = prob._cloud.intensity(eps_tw)
        X = fdtdx_fields_torch(eps, prob._solver)
        _, aux = prob.obj(X, prob.S_k, eps, beta_truth=beta_t, kappa_tot_truth_radps=kt)
        C_box = prob.obj._v5_inputs['C'].numpy()

        # C on the planes, with the objective's weights (energy in the physical box, pole filter) and kappa
        o = prob.obj
        E = o.normalize(X, prob.S_k)
        i0, i1, j0, j1, k0, k1 = o.fi
        U_g = o.sym_factor * (eps[i0:i1, j0:j1, k0:k1].unsqueeze(0)
                              * (E[:, :, i0:i1, j0:j1, k0:k1].abs() ** 2).sum(dim=1)).sum(dim=(1, 2, 3)) * o.dV
        kap_sim = kt / (2 * np.pi) / 1e12 / C0_UM
        d_k = o.freqs - o.freqs[o.k_res]
        wf = U_g / (1.0 + (2.0 * d_k / max(kap_sim, 1e-6)) ** 2)
        w = wf / (wf.sum() + 1e-30)
        wom = o.omega_k / (U_g * 1e-18 + 1e-30)
        kappa = float(aux['kappa_tot_2pi_GHz']) * 2 * np.pi * 1e9

        def C_of(sl):
            u = 0.5 * (E[:, 0][sl] - 1j * E[:, 1][sl]).abs() ** 2                   # (Nf, ...)
            g2 = o.pref * (w.reshape(-1, *[1] * (u.dim() - 1)) * wom.reshape(-1, *[1] * (u.dim() - 1)) * u).sum(0)
            return (4.0 * g2 / (kappa * GAMMA_RB)).double().cpu().numpy()

        def E1_of(sl):
            u = sum(E[:, c][sl].abs() ** 2 for c in range(3))                          # (Nf, ...)
            e2 = (HBAR / (2.0 * EPS0_SI)) * (w.reshape(-1, *[1] * (u.dim() - 1))
                                              * wom.reshape(-1, *[1] * (u.dim() - 1)) * u).sum(0)
            return e2.double().sqrt().cpu().numpy()

        xg = prob.grid.xg.double().cpu().numpy(); yg = prob.grid.yg.double().cpu().numpy()
        zg = prob.grid.zg.double().cpu().numpy()
        ix = np.nonzero(np.abs(xg - prob._atom_cx) <= a.half_x_um)[0]
        icx = int(np.argmin(np.abs(xg - prob._atom_cx)))
        C_xz = C_of((slice(None), slice(ix[0], ix[-1] + 1), 0, slice(None)))
        C_yz = C_of((slice(None), icx, slice(None), slice(None)))
        E1_xz = E1_of((slice(None), slice(ix[0], ix[-1] + 1), 0, slice(None)))
        E1_yz = E1_of((slice(None), icx, slice(None), slice(None)))
        # check: C = 4 d^2 |E1_sigma+|^2 / (hbar^2 kappa gamma); on the plane next to the PEC wall E ~ E_y, so
        # |E1| ~ sqrt(2) |E1_sigma+|
        Es = np.sqrt(C_xz * kappa * GAMMA_RB / 4.0) * HBAR / np.sqrt(o.pref * 2.0 * HBAR * EPS0_SI)
        air = eps[ix[0]:ix[-1] + 1, 0, :].double().cpu().numpy() < 1.5
        log(f'|E1| / (sqrt(2) |E1_sigma+|) in air on y = 0: median {np.median(E1_xz[air] / (np.sqrt(2) * Es[air])):.4f}')
        eps_xz = eps[ix[0]:ix[-1] + 1, 0, :].double().cpu().numpy()
        eps_yz = eps[icx, :, :].double().cpu().numpy()
        xb0, xb1, yb0, yb1, zb0, zb1 = o.box
        C_chk = C_of((slice(None), slice(xb0, xb1), yb0, slice(zb0, zb1)))
        dev_rel = float(np.max(np.abs(C_chk - C_box[:, 0, :]) / (np.abs(C_box[:, 0, :]) + 1e-12)))
        log(f'C on the plane vs the objective box (y row 0): max rel. deviation {dev_rel:.2e}')
        I = I_tw.double().cpu().numpy()
        alpha = float(prob._cloud._alpha)
        tnx, tny, tnz = I.shape
        tw_x = xg[prob._ix0:prob._ix1] - prob._atom_cx
        tw_y = (np.arange(tny) - 0.5 * (tny - 1)) * prob._dx
        tw_z = np.asarray(prob._z_tw) - THICKNESS_UM / 2.0
        U_xz = -alpha * I[:, tny // 2, :]
        U_yz = -alpha * I[tnx // 2, :, :]
    out = dict(x_um=xg[ix] - prob._atom_cx, y_um=yg, z_um=zg - THICKNESS_UM / 2.0, C_xz=C_xz, C_yz=C_yz,
               E1_xz=E1_xz, E1_yz=E1_yz,
               eps_xz=eps_xz, eps_yz=eps_yz, tw_x_um=tw_x, tw_y_um=tw_y, tw_z_um=tw_z, U_xz_uK=U_xz, U_yz_uK=U_yz,
               sigma_nm=np.asarray(tw_info['sigma_nm'], float),
               center_nm=1e3 * np.array([0.0, 0.0, float(tw_info['center_um'][2]) - THICKNESS_UM / 2.0]),
               C_box=C_box, **{f'box_{n}_um': c.numpy() for n, c in zip('xyz', prob.obj._v5_inputs['coords'])},
               atom_cx_um=prob._atom_cx, f_res_THz=float(pole['f_res_sim']) * C0_UM / 1e12, Q=float(pole['Q']),
               beta=beta_t, kappa_2pi_GHz=float(aux['kappa_tot_2pi_GHz']), depth_uK=float(tw_info['depth_uK']),
               max_rel_dev_plane_vs_box=dev_rel, C_mean=float(aux.get('C_mean', np.nan)))
    np.savez(os.path.join(a.out, 'fieldmap.npz'), **out)
    log(f"wrote fieldmap.npz: x {out['x_um'][0]:+.2f}..{out['x_um'][-1]:+.2f} um, z {out['z_um'][0]:+.3f}.."
        f"{out['z_um'][-1]:+.3f} um; cloud sigma {tw_info['sigma_nm']} nm at z={out['center_nm'][2]:.0f} nm; "
        f"<C>={out['C_mean']:.2f}; depth {out['depth_uK']:.0f} uK")
    logf.close()


def planes(prob, aux, log=print, half_x_um=2.0):
    """The cavity mode of the last forward pass (``prob.stash_fields``, ``optimize --dump_fields``) and the tweezer
    potential on the planes through the trap (x-z at y = 0, y-z at the trap, x-y at the trap height; eps_xy on the
    slab mid-plane), normalised as the objective normalises them (``cavity_qed``): its bin weights (``aux['weights']``,
    the resonance bin alone under the pole filter), the mode energy over the physical region and its kappa. The arrays of fieldmap.npz (module notes), except that x_um, y_um, z_um are the TRUE
    positions of the co-located field samples (``CavityQED.sample_axes``) and xe_um, ze_um those of the permittivity
    cells; U_* from the forward pass's tweezer intensity (with ``prob.stash_tweezer``) on its true axes; and the
    objective's cloud samples ``cloud_pos_um`` (x from the trap, y, z from the top surface) with weights ``cloud_w``.
    C over the objective's whole box must reproduce its C box (logged)."""
    X, eps = prob._fields
    o, g = prob.obj, prob.grid
    with torch.no_grad():
        E = o.normalize(X, prob.S_k)
        i0, i1, j0, j1, k0, k1 = o.fi
        U_g = (o.sym_factor * (eps[i0:i1, j0:j1, k0:k1].unsqueeze(0) * (E[:, :, i0:i1, j0:j1, k0:k1].abs() ** 2)
                               .sum(dim=1)).sum(dim=(1, 2, 3)) * o.dV).double()
        w = torch.as_tensor(aux['weights'], dtype=torch.float64, device=U_g.device)
        ww = w * torch.as_tensor(o.omega_k, dtype=torch.float64, device=U_g.device) / (U_g * 1e-18)
        kappa = float(aux['kappa_tot_2pi_GHz']) * 2 * np.pi * 1e9

        def C_of(sl):
            u = 0.5 * (E[:, 0][sl] - 1j * E[:, 1][sl]).abs().double() ** 2          # (Nf, ...)
            g2 = o.pref * (ww.reshape(-1, *[1] * (u.dim() - 1)) * u).sum(0)
            return (4.0 * g2 / (kappa * GAMMA_RB)).cpu().numpy()

        def E1_of(sl):
            u = sum(E[:, c][sl].abs().double() ** 2 for c in range(3))
            return np.sqrt((HBAR / (2.0 * EPS0_SI)) * (ww.reshape(-1, *[1] * (u.dim() - 1)) * u).sum(0).cpu().numpy())

        cx = float(prob._atom_cx)
        dx, dy, dz = float(g.dx), float(g.dy), float(g.dz)
        xg = g.xg.double().cpu().numpy(); yg = g.yg.double().cpu().numpy(); zg = g.zg.double().cpu().numpy()
        ix = np.nonzero(np.abs(xg - cx) <= half_x_um)[0]
        icx = int(np.argmin(np.abs(xg - 0.5 * dx - cx)))
        sxz, syz = (slice(None), slice(ix[0], ix[-1] + 1), 0, slice(None)), (slice(None), icx, slice(None), slice(None))
        xb0, xb1, yb0, yb1, zb0, zb1 = o.box
        C_box = o._v5_inputs['C'].numpy()
        C_chk = C_of((slice(None), slice(xb0, xb1), slice(yb0, yb1), slice(zb0, zb1)))
        dev_rel = float(np.max(np.abs(C_chk - C_box) / (np.abs(C_box) + 1e-12)))
        log(f'[fields] C on the objective box from the stored fields vs the objective: max rel. deviation {dev_rel:.2e}')
        out = dict(x_um=xg[ix] - 0.5 * dx - cx, y_um=yg - 0.5 * dy, z_um=zg + 0.5 * dz - THICKNESS_UM / 2.0,
                   xe_um=xg[ix] - cx, ye_um=yg, ze_um=zg - THICKNESS_UM / 2.0, x_yz_um=xg[icx] - 0.5 * dx - cx,
                   C_xz=C_of(sxz), C_yz=C_of(syz), E1_xz=E1_of(sxz), E1_yz=E1_of(syz),
                   eps_xz=eps[ix[0]:ix[-1] + 1, 0, :].double().cpu().numpy(), eps_yz=eps[icx].double().cpu().numpy(),
                   C_box=C_box, atom_cx_um=cx, kappa_2pi_GHz=float(aux['kappa_tot_2pi_GHz']), beta=float(aux['beta']),
                   Q=float(aux['Q']), C_mean=float(aux.get('C_mean', np.nan)),
                   R_per_s=float(aux.get('R_per_s', np.nan)), max_rel_dev_plane_vs_box=dev_rel)
        out['cloud_pos_um'] = o._v5_inputs['pos'].numpy() - np.array([cx, 0.0, THICKNESS_UM / 2.0])
        out['cloud_w'] = o._v5_inputs['w'].numpy()
        tw = prob._tw_last
        out['sigma_nm'] = np.asarray(tw['sigma_nm'], float)                   # curvature widths of the potential
        out['center_nm'] = 1e3 * np.array([0.0, 0.0, float(tw['center_um'][2]) - THICKNESS_UM / 2.0])
        out['depth_uK'] = float(tw['depth_uK'])
        kz = int(np.argmin(np.abs(zg + 0.5 * dz - float(tw['center_um'][2]))))   # the x-y plane through the trap
        kze = int(np.argmin(np.abs(zg - THICKNESS_UM / 2.0)))                       # and the slab mid-plane (outline)
        sxy = (slice(None), slice(ix[0], ix[-1] + 1), slice(None), kz)
        out.update(z_xy_um=zg[kz] + 0.5 * dz - THICKNESS_UM / 2.0, C_xy=C_of(sxy), E1_xy=E1_of(sxy),
                   eps_xy=eps[ix[0]:ix[-1] + 1, :, kze].double().cpu().numpy())
        if 'boltzmann' in tw:
            out['boltz_sigma_nm'] = np.asarray(tw['boltzmann']['sigma_nm'], float)
            out['boltz_mean_nm'] = 1e3 * (np.asarray(tw['boltzmann']['mean_um'], float)
                                          - np.array([cx, 0.0, THICKNESS_UM / 2.0]))
        if prob.stash_tweezer and prob._tw_dump is not None:
            I = prob._tw_dump['I'].double().numpy()
            TX, TY, TZ = prob.tweezer_sample_axes()
            bx, by = prob.tweezer_beam_axis()
            jy, ixb = int(np.argmin(np.abs(TY - by))), int(np.argmin(np.abs(TX - bx)))
            alpha = float(prob._cloud._alpha)
            out.update(tw_x_um=TX - cx, tw_y_um=TY, tw_z_um=TZ - THICKNESS_UM / 2.0, U_xz_uK=-alpha * I[:, jy, :],
                       U_yz_uK=-alpha * I[ixb, :, :], tw_beam_xy_um=np.array([bx - cx, by]),
                       U_xy_uK=-alpha * I[:, :, int(np.argmin(np.abs(TZ - float(tw['center_um'][2]))))])
    return out


if __name__ == '__main__':
    main()
