"""Checks of the ring-down beta and Q_i estimators (GPU, forward only).

    python -m atomcavity.betacheck seed  --out results/betacheck_seed_32_15 --init <re-pinned seed .pt> --dx 0.032 --dz 0.015
    python -m atomcavity.betacheck guide --out results/betacheck_guide_32_15 --dx 0.032 --dz 0.015

``seed``: the design's ring-down on a set of domain configurations (transverse size, transverse absorber thickness,
feeder and back length; ``--configs``). Each configuration runs the production estimator (``ringdown.run_ring_down``)
and a second ring-down that records the exact discrete Poynting flux through the four faces of the box just inside the
absorbers (the port plane x_lo, x_hi, y_hi, z_hi; y = 0 and z = 0 are the mirror walls) over two-period windows late in
the decay, with the field energy U_box inside the box at the window centres. Energy conservation requires
P_box = kappa U_box (kappa from the pole fit), and beta = P_port / P_box needs neither the energy normalisation nor
the mode overlap; P_port is also split into transverse windows around the beam (radiation crossing the port plane
lands outside them).

``guide``: the feeder cross-section as a uniform straight waveguide (the design's port-plane permittivity copied to
every x), driven by the same dipole. Phasors at the D2 frequency on transverse planes at several distances on both
sides of the source give the guided power and its transverse windows versus distance (radiation leaves through the
transverse absorbers, so far planes carry the pure guided mode), the two directions (equal by symmetry), and the
production port factor gamma = exact flux / mode-overlap power of the pure mode.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from types import SimpleNamespace

import numpy as np
import torch

from .constants import C0_UM, EPS_SIN, F_D2, THICKNESS_UM, WIDTH_UM

CONFIGS = {
    # name: (sy, sz, npml_t, feeder_um, back_um, npml_x)
    'base': (2.0, 1.8, 8, 1.5, 0.5, 8),
    'pml16': (2.512, 2.04, 16, 1.5, 0.5, 8),         # same live region, transverse absorber 8 -> 16 cells
    'pmlx16': (2.0, 1.8, 8, 1.5, 0.5, 16),           # x absorber 8 -> 16 cells (guided-mode reflection)
    'wide': (3.0, 2.8, 8, 1.5, 0.5, 8),              # transverse live region x1.5
    'wider': (4.0, 3.8, 8, 1.5, 0.5, 8),             # x2
    'feeder4': (2.0, 1.8, 8, 4.0, 0.5, 8),           # longer feeder (port plane 2.5 um further from the cavity)
    'back2': (2.0, 1.8, 8, 1.5, 2.0, 8),
    'big': (4.0, 3.8, 16, 4.0, 2.0, 16),             # all of them
}


def build(a, sy, sz, npml_t, feeder_um, back_um, npml_x, log, uniform=False):
    """A ring-down problem (the attributes ringdown.run_ring_down reads) for design a.init in the production frame;
    no cavity or tweezer solver is built."""
    from .constants import N_CELLS
    from .geometry import CavityGeometry, parse_cells
    from .modes import output_port_mode, time_step
    from .optimize import build_parser, copy_theta_, load_theta
    from .raster import Grid, cell_centers, even_extent, inv_eps_subpixel
    args = build_parser().parse_args(['--out', a.out])
    dev, dt = ('cpu' if a.cpu else 'cuda'), torch.float32
    dx, dz = float(a.dx), float(a.dz)
    sy, sz = even_extent(sy, dx), even_extent(sz, dz)
    keep = parse_cells(args.keep_cells)
    par0 = CavityGeometry(dev, dt, keep=keep, antinode_x_um=args.antinode_x, n_fine=args.n_fine,
                          half_span_um=args.fine_span)
    theta0 = par0.init_theta(requires_grad=False)
    copy_theta_(theta0, load_theta(a.domain))
    lo_edge, hi_edge = par0.hole_extent(theta0)
    npml_x = int(npml_x)
    left = lo_edge - feeder_um - (npml_x + 2.5) * dx
    right = hi_edge + back_um + npml_x * dx
    x_shift = round(-0.5 * (left + right) / dx) * dx
    half = max(abs(left + x_shift), abs(right + x_shift))
    Sx = (2 * int(math.ceil(half / dx - 0.5)) + 1) * dx
    par = CavityGeometry(dev, dt, keep=keep, x_shift_um=x_shift, antinode_x_um=args.antinode_x, n_fine=args.n_fine,
                         half_span_um=args.fine_span)
    polys = par.hole_polys(theta0)
    theta = par.init_theta(requires_grad=False)
    copy_theta_(theta, load_theta(a.init))
    xg, Nx = cell_centers(Sx, dx)
    yg, Ny = cell_centers(sy, dx)
    zg, Nz = cell_centers(sz, dz)
    assert Ny % 2 == 0 and Nz % 2 == 0
    grid = Grid(xg, yg[Ny // 2:], zg[Nz // 2:], dx, dx, dz, device=dev, dtype=dt)
    p = SimpleNamespace(grid=grid, npml=npml_x, npml_t=int(npml_t), defect_x=float(x_shift), f_target=F_D2,
                        dt_ref=time_step(dx, dx, dz, 0.5), backend=('cpu' if a.cpu else 'gpu'), subpixel=True, edge_bias_um=0.0,
                        w_e_factor=0.7, geometry=par, Sx=Sx, Sy=sy, Sz=sz, feeder_um=feeder_um, back_um=back_um)
    p.ix_out = npml_x + 2
    p.m_out, p.mode_neff = output_port_mode(polys, WIDTH_UM, THICKNESS_UM, EPS_SIN, xg, yg, zg, p.ix_out, dx, dz,
                                            F_D2, ('y', 'z'), dev, dt)

    def inv_eps_yee(th, edge_bias=0.0):
        inv = inv_eps_subpixel(lambda x: par.layout(th, x), grid, WIDTH_UM, THICKNESS_UM, edge_bias_um=edge_bias,
                               w_e_factor=0.7, eps_air=1.0, eps_sin=EPS_SIN)
        if uniform:                                   # the port-plane cross-section at every x
            inv = inv[:, p.ix_out:p.ix_out + 1].expand(-1, inv.shape[1], -1, -1).clone()
        return inv
    p.inv_eps_yee = inv_eps_yee
    # The ring-down needs a re-pinned design near D2: the domain stays the --domain one (as in production)
    log(f'[build] Sx={Sx:.3f} Sy={sy:.3f} Sz={sz:.3f} grid=({Nx},{Ny // 2},{Nz // 2}) npml_x={npml_x} '
        f'npml_t={npml_t} feeder={feeder_um} back={back_um} neff={p.mode_neff:.4f} {len(par.keep)} holes '
        f'(seed {N_CELLS}){" UNIFORM GUIDE" if uniform else ""}')
    return p, theta


def _plane_flux(axis, e, h):
    """Exact discrete Poynting flux density through the plane between Yee planes q and q+1 normal to ``axis``:
    e = (2 components, 2 planes, ...) in the order of the cross product, h = (2 components, ...) at the plane.
    axis 0: (Ey, Ez) x (Hy, Hz): S_x = Ey Hz - Ez Hy; axis 1: (Ez, Ex) x (Hz, Hx): S_y = Ez Hx - Ex Hz;
    axis 2: (Ex, Ey) x (Hx, Hy): S_z = Ex Hy - Ey Hx. Returns S (...) at the plane, H already time-centred."""
    a = 0.5 * (e[0, 0] + e[0, 1])
    b = 0.5 * (e[1, 0] + e[1, 1])
    return a * h[1] - b * h[0]


def box_ring_down(prob, theta, nt_ckpt, n_win=4, ncyc=3.0, log=print):
    """Ring-down with exact Poynting flux through the box faces just inside the absorbers and U inside the box."""
    import jax
    import jax.numpy as jnp
    from fdtdx import (CustomTimeSignalProfile, PointDipoleSource, RectilinearGrid, SimulationConfig,
                       SimulationVolume, WaveCharacter, place_objects, run_fdtd)
    from fdtdx.core.switch import OnOffSwitch
    from fdtdx.objects.detectors.field import FieldDetector

    from .fields import mirror_boundaries

    t0w = time.time()
    g = prob.grid
    nx, ny, nz = int(g.Nx), int(g.Ny), int(g.Nz)
    dx_um, dy_um, dz_um = float(g.dx), float(g.dy), float(g.dz)
    npml, npml_t = int(prob.npml), int(prob.npml_t)
    xg = np.asarray(g.xg.detach().cpu())
    ixd = int(np.argmin(np.abs(xg - float(prob.defect_x))))
    f0_hz = float(prob.f_target) * C0_UM
    t_total_s = float(nt_ckpt) * float(prob.dt_ref) / C0_UM
    sigma_t_s = float(ncyc) / (np.pi * float(prob.f_target)) / C0_UM
    t0_s = 5.0 * sigma_t_s

    def _edges(n, d):
        return (np.arange(n + 1, dtype=np.float64) - 0.5 * n) * d
    grid = RectilinearGrid(x_edges=_edges(nx, dx_um * 1e-6), y_edges=_edges(ny, dy_um * 1e-6),
                           z_edges=_edges(nz, dz_um * 1e-6))
    config = SimulationConfig(time=t_total_s, grid=grid, backend=prob.backend, dtype=jnp.float32, courant_factor=0.99,
                              curl_order=2, gradient_config=None)
    dt = float(config.time_step_duration)
    nt = int(config.time_steps_total)
    ts_s = np.arange(nt, dtype=np.float64) * dt
    wf = np.exp(-0.5 * ((ts_s - t0_s) / sigma_t_s) ** 2) * np.sin(2.0 * np.pi * f0_hz * (ts_s - t0_s))
    volume = SimulationVolume(partial_grid_shape=(nx, ny, nz))
    bounds, cons = mirror_boundaries(volume, npml, npml_t)
    cons = list(cons)
    src = PointDipoleSource(
        temporal_profile=CustomTimeSignalProfile(signal=jnp.asarray(wf, dtype=jnp.float32), time_step_duration=dt),
        wave_character=WaveCharacter(wavelength=1.0 / float(prob.f_target) * 1e-6),
        polarization=1, partial_grid_shape=(1, 1, 1), name="dip0")
    cons.append(src.place_relative_to(volume, axes=(0, 1, 2), own_positions=(-1, -1, -1),
                                      other_positions=(-1, -1, -1), margins=(ixd * dx_um * 1e-6, 0.0, 0.0)))
    objs = [volume, src] + list(bounds.values())

    # box: x planes ix_lo = ix_out (flux between ix_lo and ix_lo+1) and ix_hi = nx - npml - 3; y_hi between jy and jy+1
    # with jy = ny - npml_t - 2; z_hi between kz and kz+1 with kz = nz - npml_t - 2
    ixl, ixh = int(prob.ix_out), nx - npml - 3
    jy, kz = ny - npml_t - 2, nz - npml_t - 2
    per = max(2, int(round(2.0 / (f0_hz * dt))))
    cen = [int(c) for c in np.linspace(0.45 * nt, nt - per - 2, n_win).round()]
    e_steps = sorted({c - per // 2 + q for c in cen for q in range(per)})
    h_steps = sorted(set(e_steps) | {s - 1 for s in e_steps})

    def _det(name, comps, shp, at, on):
        d = FieldDetector(partial_grid_shape=shp, components=comps, reduce_volume=False, exact_interpolation=False,
                          switch=OnOffSwitch(fixed_on_time_steps=on), name=name)
        objs.append(d)
        cons.append(d.place_relative_to(volume, axes=(0, 1, 2), own_positions=(-1, -1, -1),
                                        other_positions=(-1, -1, -1),
                                        margins=(at[0] * dx_um * 1e-6, at[1] * dy_um * 1e-6, at[2] * dz_um * 1e-6)))
    _det('xlE', ('Ey', 'Ez'), (2, ny, nz), (ixl, 0, 0), e_steps)
    _det('xlH', ('Hy', 'Hz'), (1, ny, nz), (ixl, 0, 0), h_steps)
    _det('xhE', ('Ey', 'Ez'), (2, ny, nz), (ixh, 0, 0), e_steps)
    _det('xhH', ('Hy', 'Hz'), (1, ny, nz), (ixh, 0, 0), h_steps)
    # FieldDetector returns its components in the canonical order Ex, Ey, Ez, Hx, Hy, Hz whatever the request order
    _det('yhE', ('Ex', 'Ez'), (nx, 2, nz), (0, jy, 0), e_steps)
    _det('yhH', ('Hx', 'Hz'), (nx, 1, nz), (0, jy, 0), h_steps)
    _det('zhE', ('Ex', 'Ey'), (nx, ny, 2), (0, 0, kz), e_steps)
    _det('zhH', ('Hx', 'Hy'), (nx, ny, 1), (0, 0, kz), h_steps)
    hs = sorted(set(cen) | {c - 1 for c in cen})
    for nm, comps, on in (('U', ('Ex', 'Ey', 'Ez'), cen), ('Uh', ('Hx', 'Hy', 'Hz'), hs)):
        d = FieldDetector(partial_grid_shape=(nx, ny, nz), components=comps, reduce_volume=False,
                          exact_interpolation=False, switch=OnOffSwitch(fixed_on_time_steps=on), name=nm)
        objs.append(d)
        cons.append(d.place_at_center(volume))
    key = jax.random.PRNGKey(0)
    objects, arrays, _p, config, _ = place_objects(object_list=objs, config=config, constraints=cons, key=key)
    with torch.no_grad():
        eps_yee = 1.0 / prob.inv_eps_yee(theta).detach().cpu().numpy().astype(np.float64)
    arrays = arrays.aset("inv_permittivities", jnp.asarray((1.0 / eps_yee).astype(np.float32),
                                                           arrays.inv_permittivities.dtype))
    _, arrays = run_fdtd(arrays=arrays, objects=objects, config=config, key=key, show_progress=False)
    st = arrays.detector_states

    def rows(name, shape):
        return np.asarray(st[name]['fields'], dtype=np.float64).reshape((-1,) + shape)
    erow = {s: i for i, s in enumerate(e_steps)}
    hrow = {s: i for i, s in enumerate(h_steps)}
    xlE, xlH = rows('xlE', (2, 2, ny, nz)), rows('xlH', (2, ny, nz))
    xhE, xhH = rows('xhE', (2, 2, ny, nz)), rows('xhH', (2, ny, nz))
    yhE, yhH = rows('yhE', (2, nx, 2, nz))[:, ::-1], rows('yhH', (2, nx, nz))[:, ::-1]      # -> (Ez, Ex), (Hz, Hx)
    zhE, zhH = rows('zhE', (2, nx, ny, 2)), rows('zhH', (2, nx, ny))
    Ue = rows('U', (3, nx, ny, nz))
    Uh = rows('Uh', (3, nx, ny, nz))
    hr = {s: i for i, s in enumerate(hs)}
    dA_x, dA_y, dA_z = dy_um * dz_um, dx_um * dz_um, dx_um * dy_um            # um^2
    dV = dx_um * dy_um * dz_um
    xs = slice(ixl + 1, ixh + 1); ys = slice(0, jy + 1); zs = slice(0, kz + 1)
    # transverse windows on the port plane (half-widths from the beam axis / slab mid-plane, um)
    yc = np.asarray(g.yg.detach().cpu()); zc = np.asarray(g.zg.detach().cpu())
    wins = [(WIDTH_UM / 2 + m, THICKNESS_UM / 2 + m) for m in (0.15, 0.3, 0.5)]
    out = dict(per=per, centres=cen, nt=nt, dt_s=dt, box=dict(ixl=ixl, ixh=ixh, jy=jy, kz=kz), windows_um=wins,
               rows=[])
    for c in cen:
        acc = dict(xl=0.0, xh=0.0, yh=0.0, zh=0.0, xl_w=np.zeros(len(wins)))
        for q in range(per):
            s = c - per // 2 + q
            i, j0, j1 = erow[s], hrow[s], hrow[s - 1]
            Sxl = _plane_flux(0, xlE[i], 0.5 * (xlH[j0] + xlH[j1]))[ys, zs]
            acc['xl'] += -Sxl.sum() * dA_x
            for w, (hy, hz) in enumerate(wins):
                m = (yc[ys][:, None] <= hy) & (zc[zs][None, :] <= hz)
                acc['xl_w'][w] += -(Sxl * m).sum() * dA_x
            acc['xh'] += _plane_flux(0, xhE[i], 0.5 * (xhH[j0] + xhH[j1]))[ys, zs].sum() * dA_x
            e = yhE[i].transpose(0, 2, 1, 3)                                  # (comp, plane, x, z)
            acc['yh'] += _plane_flux(1, e, 0.5 * (yhH[j0] + yhH[j1]))[xs, zs].sum() * dA_y
            e = zhE[i].transpose(0, 3, 1, 2)                                  # (comp, plane, x, y)
            acc['zh'] += _plane_flux(2, e, 0.5 * (zhH[j0] + zhH[j1]))[xs, ys].sum() * dA_z
        for k in ('xl', 'xh', 'yh', 'zh'):
            acc[k] /= per
        acc['xl_w'] = acc['xl_w'] / per
        k_ = cen.index(c)
        Hc = 0.5 * (Uh[hr[c]] + Uh[hr[c - 1]])
        u = 0.5 * ((eps_yee * Ue[k_] ** 2).sum(0) + (Hc ** 2).sum(0))
        U_box = float(u[xs, ys, zs].sum() * dV)
        P_box = acc['xl'] + acc['xh'] + acc['yh'] + acc['zh']
        out['rows'].append(dict(t_ps=c * dt * 1e12, U_box=U_box, P_xlo=float(acc['xl']), P_xhi=float(acc['xh']),
                                P_yhi=float(acc['yh']), P_zhi=float(acc['zh']), P_box=float(P_box),
                                P_xlo_win=[float(v) for v in acc['xl_w']],
                                kappa_box_2pi_GHz=float(C0_UM * P_box / U_box / (2 * np.pi * 1e9))))
    U = np.array([r['U_box'] for r in out['rows']]); t = np.array([r['t_ps'] for r in out['rows']]) * 1e-12
    out['kappa_energy_2pi_GHz'] = float(-np.polyfit(t, np.log(U), 1)[0] / (2 * np.pi * 1e9))
    out['wall_s'] = time.time() - t0w
    return out


def seed(a, log):
    from .ringdown import run_ring_down
    names = a.configs.split(',')
    res = {}
    path = os.path.join(a.out, 'betacheck_seed.json')
    if os.path.exists(path):
        res = json.load(open(path))
    for name in names:
        if name in res:
            continue
        sy, sz, npml_t, feeder, back, npml_x = CONFIGS[name]
        prob, theta = build(a, sy, sz, npml_t, feeder, back, npml_x, log)
        r = {'config': dict(sy=prob.Sy, sz=prob.Sz, npml_t=npml_t, npml_x=npml_x, feeder_um=feeder, back_um=back,
                            Sx=prob.Sx)}
        nts = [int(v) for v in a.nt_ckpt.split(',')]
        for nt_ in nts:
            nt_s = int(round(nt_ * a.r_cav))
            rd = run_ring_down(prob, theta, nt_ckpt=nt_s, npml=prob.npml, npml_t=prob.npml_t, tag=f'{name}_{nt_}', log=log)
            keep = {k: rd.get(k) for k in ('ok', 'f_res_THz', 'Q', 'beta', 'beta_mode', 'port_gamma', 'beta_flux_raw',
                                           'kappa_tot_2pi_GHz', 'U_ripple_pp', 'U_pml_fraction', 'T_um')}
            log(f'[betacheck] {name} nt={nt_} production: Q={keep["Q"]:.0f} beta={keep["beta"]:.4f} '
                f'(gamma {keep["port_gamma"]:.4f}, mode {keep["beta_mode"]:.4f}, raw {keep["beta_flux_raw"]:.4f}) '
                f'Qi={keep["Q"] / max(1e-12, 1 - keep["beta"]):.0f}')
            box_nts = [int(v) for v in a.box_nts.split(',')] if a.box_nts else [max(nts)]
            if nt_ not in box_nts:
                r[f'nt{nt_}'] = dict(prod=keep)
                continue
            box = box_ring_down(prob, theta, nt_s, log=log)
            kp = float(rd['kappa_tot_2pi_GHz'])
            last = box['rows'][-1]
            summ = dict(
                energy_balance=[r_['kappa_box_2pi_GHz'] / kp for r_ in box['rows']],
                kappa_energy_over_pole=box['kappa_energy_2pi_GHz'] / kp,
                beta_box_full=[r_['P_xlo'] / r_['P_box'] for r_ in box['rows']],
                beta_box_win=[[v / r_['P_box'] for v in r_['P_xlo_win']] for r_ in box['rows']],
                frac_xhi=last['P_xhi'] / last['P_box'], frac_yhi=last['P_yhi'] / last['P_box'],
                frac_zhi=last['P_zhi'] / last['P_box'])
            summ['Qi_prod'] = keep['Q'] / max(1e-12, 1 - keep['beta'])
            summ['Qi_box'] = keep['Q'] / max(1e-12, 1 - summ['beta_box_full'][-1])
            r[f'nt{nt_}'] = dict(prod=keep, box=box, summary=summ)
            log(f'[betacheck] {name} nt={nt_}: Q={keep["Q"]:.0f} beta_prod={keep["beta"]:.4f} '
                f'(gamma {keep["port_gamma"]:.4f}, mode {keep["beta_mode"]:.4f}) | box: P/(kappa U)='
                + ' '.join(f'{v:.4f}' for v in summ['energy_balance'])
                + f' kappa_E/kappa_pole={summ["kappa_energy_over_pole"]:.4f} beta_full='
                + ' '.join(f'{v:.4f}' for v in summ['beta_box_full'])
                + ' beta_win(last)=' + ' '.join(f'{v:.4f}' for v in summ['beta_box_win'][-1])
                + f' x_hi {summ["frac_xhi"]:.4f} y_hi {summ["frac_yhi"]:.4f} z_hi {summ["frac_zhi"]:.4f} '
                f'Qi prod {summ["Qi_prod"]:.0f} box {summ["Qi_box"]:.0f}  ({box["wall_s"]:.0f}s)')
        res[name] = r
        json.dump(res, open(path, 'w'), indent=1, default=float)
        del prob
        torch.cuda.empty_cache()


def guide(a, log):
    """Uniform straight waveguide (the port-plane cross-section at every x), phasors at D2 on transverse planes."""
    allres = {}
    for cname in a.configs.split(','):
        allres[cname] = _guide_one(a, cname, log)
        json.dump(allres, open(os.path.join(a.out, 'betacheck_guide.json'), 'w'), indent=1)
        torch.cuda.empty_cache()


def _guide_one(a, cname, log):
    import jax
    import jax.numpy as jnp
    from fdtdx import (CustomTimeSignalProfile, PhasorDetector, PointDipoleSource, RectilinearGrid,
                       SimulationConfig, SimulationVolume, WaveCharacter, place_objects, run_fdtd)

    from .fields import mirror_boundaries
    from .ringdown import build_mode_port
    sy, sz, npml_t, feeder, back, npml_x = CONFIGS[cname]
    prob, theta = build(a, sy, sz, npml_t, feeder, back, npml_x, log, uniform=True)
    g = prob.grid
    nx, ny, nz = int(g.Nx), int(g.Ny), int(g.Nz)
    dx_um, dy_um, dz_um = float(g.dx), float(g.dy), float(g.dz)
    xg = np.asarray(g.xg.detach().cpu())
    ixd = int(np.argmin(np.abs(xg - float(prob.defect_x))))
    f0 = float(prob.f_target) * C0_UM
    t_total_s = float(a.guide_t_ps) * 1e-12
    ncyc = float(a.guide_ncyc)
    sig = ncyc / (np.pi * float(prob.f_target)) / C0_UM
    t0s = 5.0 * sig

    def _edges(n, d):
        return (np.arange(n + 1, dtype=np.float64) - 0.5 * n) * d
    grid = RectilinearGrid(x_edges=_edges(nx, dx_um * 1e-6), y_edges=_edges(ny, dy_um * 1e-6),
                           z_edges=_edges(nz, dz_um * 1e-6))
    config = SimulationConfig(time=t_total_s, grid=grid, backend=prob.backend, dtype=jnp.float32, courant_factor=0.99,
                              curl_order=2, gradient_config=None)
    dt = float(config.time_step_duration); nt = int(config.time_steps_total)
    ts = np.arange(nt) * dt
    wf = np.exp(-0.5 * ((ts - t0s) / sig) ** 2) * np.sin(2 * np.pi * f0 * (ts - t0s))
    volume = SimulationVolume(partial_grid_shape=(nx, ny, nz))
    bounds, cons = mirror_boundaries(volume, prob.npml, prob.npml_t)
    cons = list(cons)
    src = PointDipoleSource(temporal_profile=CustomTimeSignalProfile(signal=jnp.asarray(wf, dtype=jnp.float32),
                                                                     time_step_duration=dt),
                            wave_character=WaveCharacter(wavelength=1.0 / float(prob.f_target) * 1e-6),
                            polarization=1, partial_grid_shape=(1, 1, 1), name='dip0')
    cons.append(src.place_relative_to(volume, axes=(0, 1, 2), own_positions=(-1, -1, -1), other_positions=(-1, -1, -1),
                                      margins=(ixd * dx_um * 1e-6, 0.0, 0.0)))
    objs = [volume, src] + list(bounds.values())
    wave = [WaveCharacter(frequency=f0)]
    # planes at distances d (um) from the source on both sides, within the live region
    lo_ok, hi_ok = prob.ix_out, nx - prob.npml - 3
    planes = []
    for d in (0.5, 1.0, 2.0, 4.0, 4.064, 4.128, 4.192, 4.256, 6.0, 8.0, 10.0):
        for sgn in (-1, 1):
            ix = ixd + sgn * int(round(d / dx_um))
            if lo_ok <= ix <= hi_ok - 1:
                planes.append((sgn * d, ix))
    for k, (d, ix) in enumerate(planes):
        for nm, comps, shp in ((f'E{k}', ('Ey', 'Ez'), (2, ny, nz)), (f'H{k}', ('Hy', 'Hz'), (1, ny, nz))):
            det = PhasorDetector(partial_grid_shape=shp, wave_characters=wave, components=comps, reduce_volume=False,
                                 scaling_mode='pulse', dtype=jnp.complex64, name=nm)
            objs.append(det)
            cons.append(det.place_relative_to(volume, axes=(0, 1, 2), own_positions=(-1, -1, -1),
                                              other_positions=(-1, -1, -1), margins=(ix * dx_um * 1e-6, 0.0, 0.0)))
    key = jax.random.PRNGKey(0)
    objects, arrays, _p, config, _ = place_objects(object_list=objs, config=config, constraints=cons, key=key)
    with torch.no_grad():
        inv = prob.inv_eps_yee(theta).detach().cpu().numpy().astype(np.float32)
    arrays = arrays.aset('inv_permittivities', jnp.asarray(inv, arrays.inv_permittivities.dtype))
    t0w = time.time()
    _, arrays = run_fdtd(arrays=arrays, objects=objects, config=config, key=key, show_progress=False)
    st = arrays.detector_states
    port, meta = build_mode_port(prob)
    proj = port['proj'].detach().cpu().numpy()
    pm_scale = meta['neff'] * meta['norm'] * meta['dA']
    yc = np.asarray(g.yg.detach().cpu()); zc = np.asarray(g.zg.detach().cpu())
    ly, lz = ny - prob.npml_t, nz - prob.npml_t
    wins = [(WIDTH_UM / 2 + m, THICKNESS_UM / 2 + m) for m in (0.15, 0.3, 0.5)]
    out = dict(planes=[], wall_s=None, t_ps=a.guide_t_ps, ncyc=ncyc, neff_scalar=meta['neff'])

    def _fwd_avg(v, axis):
        hi = np.take(v, np.r_[1:v.shape[axis], v.shape[axis] - 1], axis=axis)
        return 0.5 * (v + hi)
    for k, (d, ix) in enumerate(planes):
        E = np.asarray(st[f'E{k}']['phasor']).reshape(2, 2, ny, nz)       # (Ey|Ez, plane, y, z)
        H = np.asarray(st[f'H{k}']['phasor']).reshape(2, ny, nz)          # (Hy, Hz)
        Ey = 0.5 * (E[0, 0] + E[0, 1]); Ez = 0.5 * (E[1, 0] + E[1, 1])
        S = 0.5 * np.real(Ey * np.conj(H[1]) - Ez * np.conj(H[0]))          # x-flux density, time average
        sgn = 1.0 if d > 0 else -1.0
        P_full = sgn * S[:ly, :lz].sum() * dy_um * dz_um
        P_w = [sgn * (S[:ly, :lz] * ((yc[:ly, None] <= hy) & (zc[None, :lz] <= hz))).sum() * dy_um * dz_um
               for hy, hz in wins]
        # production mode-overlap power (E-only, scalar profile) of the plane's field, same units
        a_ = (_fwd_avg(E[0, 0], -1) * proj[1] + _fwd_avg(E[1, 0], -2) * proj[2]).sum()
        P_m = 0.5 * pm_scale * abs(a_) ** 2
        out['planes'].append(dict(d_um=float(d), ix=int(ix), P_full=float(P_full), P_win=[float(v) for v in P_w],
                                  P_mode_overlap=float(P_m), gamma=float(P_full / P_m)))
        log(f'[guide {cname}] d={d:+5.1f} um: P_full={P_full:.5e}  win/full=' + ' '.join(f'{v / P_full:.4f}' for v in P_w)
            + f'  gamma=P_full/P_overlap={P_full / P_m:.4f}')
    out['wall_s'] = time.time() - t0w
    return out


def dft_port_factor(prob, theta, log, out_path, length_um=24.0, t_ps=1.0, dists_um=(2.0, 4.0, 8.0, 12.0, 16.0, 20.0),
                    mode_span_um=(14.0, 20.0)):
    """Forward feeder mode of the score's output port (``cavity_qed``, ``--kappa_from dft``), forward only.

    A uniform straight copy of the port-plane cross-section (the problem's transverse grid, walls and absorbers),
    ``length_um`` long, driven by the production dipole 2 um from the +x absorber; the production DFT detector with a
    gate that opens at t = 0. On every plane the tangential (E_y, E_z, H_y, H_z) on the box's x_lo window, H by the
    box-flux operator (``curl_H_from_E``, with the quadrature of ``CavityQED.face_weights``). The mode m of each bin is
    their phase-aligned mean over the planes ``mode_span_um`` from the dipole, phases from B(F, m) (the Hermitian flux
    form of ``CavityQED.port_power``): the guided wave adds up while radiation, which leaves through the transverse
    absorbers, and any backward wave dephase.

    Checks, on 10 consecutive planes at each of ``dists_um`` and on the 10 planes next to the -x absorber (the
    production port plane is the box's x_lo face, 2 cells from it): the forward guided power P_g = |B(F, m)|^2 / B(m, m)
    is conserved along the guide (a uniform lossless guide), and P_g <= P_plane, the remainder being radiation still
    crossing the plane. The E-only factor c = P_plane / |<m_out|E>|^2 is kept for comparison.

    Writes the mode (``port_mode.pt`` next to ``out_path``, for ``--port_mode``) and every plane (``out_path``, json);
    returns the path of the mode.
    """
    from .fields import FdtdxFieldSolver, fdtdx_fields_torch
    from .modes import curl_H_from_E
    g, obj = prob.grid, prob.obj
    dx, dy, dz = float(g.dx), float(g.dy), float(g.dz)
    ny, nz, npml = int(g.Ny), int(g.Nz), int(prob.npml)
    nx = 2 * npml + int(round(length_um / dx))
    ixd = nx - npml - int(round(2.0 / dx))
    with torch.no_grad():
        inv = prob.inv_eps_yee(theta)[:, prob.ix_out:prob.ix_out + 1]
        inv = inv.expand(-1, nx, -1, -1).contiguous()
    t_end = float(t_ps) * 1e-12 * C0_UM                     # sim um
    ramp = 0.02 * t_end
    t0 = time.time()
    solver = FdtdxFieldSolver(shape=(nx, ny, nz), dx_um=dx, dy_um=dy, dz_um=dz, t_total_s=float(t_ps) * 1e-12,
                              freqs_sim=list(prob.freqs_sim), gate_sim=(0.0, ramp, t_end, ramp), n_cyc=prob.n_cyc,
                              npml=npml, npml_t=npml, curl_order=prob._fx_curl, defect_ix=ixd, num_checkpoints=8,
                              backend=prob.backend, differentiable=False)
    with torch.no_grad():
        E = obj.normalize(fdtdx_fields_torch(inv, solver), solver.S_k)          # (Nf, 3, nx, ny, nz)
    log(f'[portcal] uniform guide {nx}x{ny}x{nz} ({length_um:g} um), dipole at ix={ixd}, nt={solver.nt}, '
        f'{time.time() - t0:.0f}s')
    _, _, j0, j1, k0, k1 = obj.fi
    dA = dy * dz
    yc = np.asarray(g.yg.detach().cpu())[j0:j1]; zc = np.asarray(g.zg.detach().cpu())[k0:k1]
    wins = [(WIDTH_UM / 2 + m, THICKNESS_UM / 2 + m) for m in (0.15, 0.3, 0.5)]
    win_masks = [torch.as_tensor((yc[:, None] <= hy) & (zc[None, :] <= hz), device=E.device) for hy, hz in wins]

    def plane(k, ix):                   # (E_y, E_z, H_y, H_z) on the window, complex128
        Ek = E[k, :, ix - 1:ix + 2].to(torch.complex128)
        H = curl_H_from_E(Ek, dx, dy, dz, 2.0 * np.pi * float(obj.freqs[k]), walls=obj.wall_quad)
        return tuple(f[j0:j1, k0:k1] for f in (Ek[1, 1], Ek[2, 1], H[1, 1], H[2, 1]))

    wy, wz = obj.face_weights()
    W = (wy[:, None] * wz[None, :]).to(E.device) * dA       # the operator's quadrature (CavityQED.face_weights)

    def form(F, G):                     # B(F, G) = 1/4 sum (E_F x H_G* + E_G* x H_F) . (-x) dA
        return complex(-0.25 * (W * ((F[0] * G[3].conj() - F[1] * G[2].conj())
                                     + (G[0].conj() * F[3] - G[1].conj() * F[2]))).sum())

    span = range(ixd - int(round(mode_span_um[1] / dx)), ixd - int(round(mode_span_um[0] / dx)) + 1)
    modes = []
    with torch.no_grad():
        for k in range(obj.Nf):
            Fs = [plane(k, ix) for ix in span]
            m = Fs[len(Fs) // 2]
            for _ in range(2):          # phase-aligned mean, twice (the second against the first mean)
                ph = [form(F, m) for F in Fs]
                m = tuple(sum(F[c] * (np.conj(p) / abs(p)) for F, p in zip(Fs, ph)) / len(Fs) for c in range(4))
            modes.append((m, form(m, m).real))
            del Fs
        rows = []
        port_planes = [(npml + 2 + q, (ixd - npml - 2 - q) * dx) for q in range(10)]
        sets = [(ixd - int(round(d / dx)) - q, float(d)) for d in dists_um for q in range(10)] + port_planes
        for ix, d in sets:
            for k in range(obj.Nf):
                F = plane(k, ix)
                m, Pm = modes[k]
                P = form(F, F).real
                Pg = abs(form(F, m)) ** 2 / Pm
                S = -(0.5 * (F[0] * F[3].conj() - F[1] * F[2].conj()).real)
                a2 = float(((obj.m_out.conj() * E[k, :, ix]).sum() / obj.mden).abs() ** 2)
                rows.append(dict(d_um=d, ix=int(ix), port=bool(ix < npml + 12), bin=k, P=P, P_g=Pg, a2=a2, c=P / a2,
                                 win=[float((W * S * mk).sum()) / P for mk in win_masks]))
    kc = obj.k_res
    Pg_ref = np.mean([r['P_g'] for r in rows if r['d_um'] in dists_um[-2:] and r['bin'] == kc])
    out = {'k_res': kc, 'freqs_sim': [float(f) for f in obj.freqs], 'nx': nx, 'ixd': ixd, 't_ps': t_ps,
           'length_um': length_um, 'mode_span_um': list(mode_span_um), 'P_m': [float(p) for _, p in modes],
           'rows': rows, 'per_distance': {}}
    for d, tag in [(d, f'{d:g}') for d in dists_um] + [(None, 'port plane')]:
        sel = [r for r in rows if (r['port'] if d is None else (r['d_um'] == d and not r['port']))]
        rk = [r for r in sel if r['bin'] == kc]
        cs = np.array([r['c'] for r in rk]); pg = np.array([r['P_g'] for r in rk]) / Pg_ref
        frac = np.array([r['P_g'] / r['P'] for r in rk])
        pgb = [float(np.mean([r['P_g'] for r in sel if r['bin'] == k])) for k in range(obj.Nf)]
        w = np.mean([r['win'] for r in rk], axis=0)
        out['per_distance'][tag] = dict(c_mean=float(cs.mean()), c_spread=float(cs.max() - cs.min()),
                                        Pg_over_far=[float(v) for v in pg], Pg_over_P=[float(v) for v in frac],
                                        Pg_bins=pgb, win=[float(v) for v in w])
        log(f'[portcal] {tag:>10s}: P_g/P_g(far) {pg.mean():.6f} (planes {pg.min():.6f}-{pg.max():.6f})  '
            f'P_g/P_plane {frac.min():.5f}-{frac.max():.5f}  |  E-only c={cs.mean():.6e} (spread '
            f'{(cs.max() - cs.min()) / cs.mean():.1e})  window/full ' + ' '.join(f'{v:.5f}' for v in w))
    over = [r for r in rows if r['P_g'] > r['P']]
    far = [out['per_distance'][f'{d:g}']['c_mean'] for d in dists_um[-2:]]
    out['c'] = float(np.mean(far))
    log(f'[portcal] P_g > P_plane on {len(over)} of {len(rows)} plane-bins'
        + (f' (worst P_g/P {max(r["P_g"] / r["P"] for r in over):.6f})' if over else '')
        + f'; E-only factor c = {out["c"]:.6e} (the two farthest distances differ by {(far[-1] - far[0]) / out["c"]:+.2e})')
    with open(out_path, 'w') as fh:
        json.dump(out, fh, indent=1)
    mode_path = os.path.join(os.path.dirname(out_path), 'port_mode.pt')
    torch.save({'freqs_sim': [float(f) for f in obj.freqs], 'window': (j0, j1, k0, k1), 'shape': (ny, nz),
                'd_um': (dx, dy, dz), 'npml': npml, 'mode_span_um': list(mode_span_um),
                'E': [torch.stack(m[:2]).cpu() for m, _ in modes], 'H': [torch.stack(m[2:]).cpu() for m, _ in modes],
                'P': [float(p) for _, p in modes], 'c': out['c'], 'wall_quad': bool(obj.wall_quad),
                'edge_bias_nm': 1e3 * float(prob.edge_bias_um)}, mode_path)
    log(f'[portcal] forward feeder mode -> {mode_path}')
    return mode_path


def main(argv=None):
    for k, v in (('XLA_PYTHON_CLIENT_PREALLOCATE', 'false'), ('XLA_PYTHON_CLIENT_ALLOCATOR', 'platform'),
                 ('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')):
        os.environ.setdefault(k, v)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('what', choices=('seed', 'guide'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--init', default='seed', help='design (a re-pinned checkpoint of the mesh, as in production)')
    ap.add_argument('--domain', default='seed', help='design that sizes the domain (as the production --domain)')
    ap.add_argument('--dx', type=float, default=0.032)
    ap.add_argument('--dz', type=float, default=0.015)
    ap.add_argument('--configs', default='base,pml16,wide,wider,feeder4,back2,big')
    ap.add_argument('--nt_ckpt', default='200000', help='ring-down lengths in reference steps of the 32/15 mesh')
    ap.add_argument('--box_nts', default='', help='ring-down lengths that also get the box energy balance '
                    '(default: the longest)')
    ap.add_argument('--guide_t_ps', type=float, default=1.5)
    ap.add_argument('--guide_ncyc', type=float, default=3.0)
    ap.add_argument('--cpu', action='store_true', help='JAX and torch on the CPU (debugging on a coarse mesh)')
    a = ap.parse_args(argv)
    if a.cpu:
        os.environ['JAX_PLATFORMS'] = 'cpu'
    from .modes import time_step
    a.r_cav = time_step(0.032, 0.032, 0.015) / time_step(a.dx, a.dx, a.dz)
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, 'betacheck.log'), 'a')

    def log(*m):
        s = ' '.join(str(x) for x in m); print(s, flush=True); logf.write(s + '\n'); logf.flush()
    {'seed': seed, 'guide': guide}[a.what](a, log)


if __name__ == '__main__':
    main()
