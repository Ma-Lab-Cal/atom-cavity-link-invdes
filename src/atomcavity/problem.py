"""The optimization problem: design parameters -> (loss, diagnostics), with a gradient.

One forward pass:

1. rasterize the layout onto the quarter-domain FDTD grid (y = 0 electric wall, z = 0 magnetic wall);
2. solve the 810-nm tweezer on the same permittivity (refined in z) and fit the atom's thermal cloud to the
   potential's curvature (``tweezer.py``), so the cloud width and the trap height depend on the design;
3. run the differentiable FDTD (fdtdx, reversible adjoint) for windowed-DFT phasors on a 17-bin grid centred on the
   tracked resonance (``fields.py``);
4. reduce to C on the atom box, beta and kappa and evaluate the pair rate at the target visibility
   (``cavity_qed.py``, ``objective.py``);
5. add the fabrication penalties (``fab.py``).

Between iterations the driver measures f_res, Q, kappa and beta with a forward-only ring-down (``ringdown.py``),
re-centres the frequency grid with :meth:`AtomCavityProblem.set_f_res` and the atom box on the strongest sigma+
antinode with :meth:`AtomCavityProblem.recenter_atom_box`.
"""
from __future__ import annotations

import gc
import time

import numpy as np
import torch

from .cavity_qed import CavityQED
from .constants import C0_UM, DEFAULT_PENALTY_CFG, EPS_SIN, F_D2, THICKNESS_UM, WIDTH_UM
from .fab import total_penalty
from .fields import FdtdxFieldSolver, fdtdx_fields_torch
from .modes import default_gate, freq_grid_sim, output_port_mode, time_axis_end, time_step
from .raster import Grid, cell_centers, inv_eps_subpixel, rasterize


class AtomCavityProblem:
    """Rasterizer, tweezer, field solver and objective for one device and one mesh.

    Args:
        geometry (CavityGeometry): Parametrization of the device.
        hole_polys (list[np.ndarray]): Hole polygons of the starting design (structure seen by the output-port mode
            solve; only the feeder cross-section at the port plane matters).
        Sx, Sy, Sz (float): Full domain size, um (y and z are halved by the mirror walls).
        dx, dz (float): Cell sizes, um (dy = dx).
        nt (int): Reference number of time steps of length :func:`modes.time_step` (sets the run duration).
        defect_x (float): x of the defect-pair midpoint (dipole source), um.
        antinode_x_um (float): Initial trap x (the sigma+ antinode the atom sits on), um.
        trap_height_um (float): Nominal trap height above the top surface (the atom box centre), um.
        box_half_um (tuple): Half-sizes of the atom box, um.
        npml (int): Absorber thickness, cells. n_cyc (float): Source pulse width, carrier cycles.
        n_bins, df_GHz: Frequency grid. antinode_search_um: Half-width of the antinode search window, um.
        curl_order, num_checkpoints: fdtdx Yee order and reversible-adjoint checkpoints.
        tw_*: Tweezer domain and beam (see :class:`tweezer.TweezerSolver`); tw_depth_uK anchors the intensity scale.
        device, dtype: Torch device and dtype. backend: JAX backend ('gpu' or 'cpu'). log: Logger.
    """

    def __init__(self, geometry, hole_polys, Sx, Sy=2.0, Sz=1.8, dx=0.032, dz=0.015, nt=150000, defect_x=0.0,
                 antinode_x_um=-0.288, trap_height_um=0.204, box_half_um=(0.30, 0.30, 0.10), npml=8, courant=0.5,
                 n_cyc=4.0, n_bins=17, df_GHz=50.0, antinode_search_um=1.5, curl_order=2, num_checkpoints=64,
                 tw_nt=18000, tw_dz_um=0.010, tw_nz=260, tw_ny=105, tw_npml=10, tw_npml_z=30, tw_half_span_um=1.68,
                 tw_w0_um=0.9, tw_depth_uK=1686.9, tw_T_uK=100.0, tw_dtype='float32', tw_checkpoints=32, device='cuda',
                 dtype=torch.float32, backend='gpu', differentiable=True, log=print):
        self.geometry = geometry
        self.dev, self.dtype, self.backend = device, dtype, backend
        self.differentiable = bool(differentiable)        # False: forward-only solvers (scoring)
        self.log = log
        self.thickness = THICKNESS_UM
        self.defect_x = float(defect_x)
        self.trap_height_um = float(trap_height_um)
        self.box_half_um = tuple(float(v) for v in box_half_um)
        self.w_e_factor = 0.7
        self.pen_cfg = DEFAULT_PENALTY_CFG
        self.edge_bias_um = 0.0            # fabrication edge bias added to every rasterization (set after calibration)
        self.subpixel = False              # anisotropic sub-pixel averaging for the cavity solve and the ring-down

        # Grid: centred cell centres; the mirror axes keep their +half. The full y and z cell counts must be even, so
        # that the mirror planes y = 0 and z = 0 fall on cell edges (an odd count puts a cell centre on the plane and
        # the quarter domain then models a beam one cell wider, or a slab one cell thicker)
        self.sym = ('y', 'z')
        xg, Nx = cell_centers(Sx, dx)
        yg, Ny = cell_centers(Sy, dx)
        zg, Nz = cell_centers(Sz, dz)
        if Ny % 2 or Nz % 2:
            raise ValueError(f'Sy / dy = {Ny} and Sz / dz = {Nz} must both be even (use even_extent)')
        yg_full, zg_full = yg, zg
        yg = yg[Ny // 2:]
        zg = zg[Nz // 2:]
        self.grid = Grid(xg, yg, zg, dx, dx, dz, device=device, dtype=dtype)
        self.npml = int(npml)
        self.sym_factor = 4.0

        # Reference time axis (sets the physical duration of every run) and the DFT gate
        self.nt_ref = int(nt)
        self.dt_ref = time_step(dx, dx, dz, courant)
        self.gate = default_gate(time_axis_end(self.dt_ref, self.nt_ref), n_cyc)
        self.n_cyc = float(n_cyc)

        self.f_target = F_D2                                  # frequency-grid centre = tracked resonance, 1/um
        self.freqs_sim, self.k_res = freq_grid_sim(self.f_target, df_GHz=df_GHz, n_side=(n_bins - 1) // 2)

        # Output-port mode at the clean feeder plane just inside the -x absorber
        self.ix_out = self.npml + 2
        self.m_out, self.mode_neff = output_port_mode(
            hole_polys, WIDTH_UM, self.thickness, EPS_SIN, xg, yg_full, zg_full, self.ix_out, dx, dz, self.f_target,
            self.sym, device, dtype)

        self._atom_cx = self.defect_x
        self.box_idx, self.cix = self._box(self.defect_x)
        self.obj = CavityQED(self.grid, self.npml, self.freqs_sim, self.k_res, self.m_out, self.ix_out, self.box_idx,
                             self.cix, sym_factor=self.sym_factor, sym_axes=(1, 2), f_d2_sim=F_D2,
                             antinode_center_um=self.defect_x, antinode_search_um=antinode_search_um, device=device,
                             dtype=dtype)
        self.kappa_wg_scale = 1.0
        self.kappa_tot_scale = 1.0

        self._fx_curl = int(curl_order)
        self._fx_ckpt = int(num_checkpoints)
        self._solver = None
        self._build_solver()

        self.tw = dict(dtype=str(tw_dtype), half_span_um=float(tw_half_span_um), dz_um=float(tw_dz_um),
                       nz=int(tw_nz), ny=int(tw_ny), npml=int(tw_npml), npml_z=int(tw_npml_z), nt=int(tw_nt),
                       w0_um=float(tw_w0_um), depth_uK=float(tw_depth_uK), T_uK=float(tw_T_uK),
                       checkpoints=int(tw_checkpoints))
        self.antinode_x_um = float(antinode_x_um)
        self._tw_last = {}
        self._build_tweezer()
        # Boltzmann-cloud settings (v6): fixed standard-normal scrambled-Sobol points, proposal width factor and the
        # lowest allowed atom height above the top surface
        self.prop_scale = 1.5
        self.z_floor_um = 0.100
        self.stash_tweezer = False
        self._tw_dump = None
        self.stash_fields = False            # keep the last forward pass's cavity fields (fieldmap.planes)
        self._fields = None
        self._unit = None
        # Split adjoint (v6): the tweezer solve runs forward only inside forward(); dL/dI is collected on a leaf and
        # tweezer_backward() pushes it through the tweezer's own adjoint after the cavity's backward pass, so the two
        # adjoints never hold their memory at the same time (one extra tweezer forward per gradient)
        self.split_tw_adjoint = False
        self._tw_pending = None

    def set_cloud_samples(self, n_log2=15, seed=5, prop_scale=1.5, z_floor_um=0.100):
        """Fix the quasi-random proposal points of the Boltzmann cloud (scrambled Sobol through the normal ppf)."""
        from scipy.stats import norm, qmc
        g = norm.ppf(np.clip(qmc.Sobol(3, scramble=True, seed=seed).random_base2(int(n_log2)), 1e-12, 1 - 1e-12))
        self._unit = torch.as_tensor(g, dtype=torch.float64, device=self.dev)
        self.prop_scale, self.z_floor_um = float(prop_scale), float(z_floor_um)

    # ── grids, solvers ───────────────────────────────────────────────────────────────────────────────────────────
    def _build_solver(self):
        if self._solver is not None:
            self._solver = None          # free the old device buffers before building the new solver
            gc.collect()
        g = self.grid
        nx, ny, nz = int(g.Nx), int(g.Ny), int(g.Nz)
        xg = np.asarray(g.xg.detach().cpu())
        ixd = int(np.argmin(np.abs(xg - float(self.defect_x))))
        t_total_s = float(self.nt_ref) * float(self.dt_ref) / C0_UM
        t0 = time.time()
        self._solver = FdtdxFieldSolver(
            shape=(nx, ny, nz), dx_um=float(g.dx), dy_um=float(g.dy), dz_um=float(g.dz), t_total_s=t_total_s,
            freqs_sim=self.freqs_sim, gate_sim=self.gate, n_cyc=self.n_cyc, npml=self.npml, npml_t=self.npml,
            curl_order=self._fx_curl, defect_ix=ixd, num_checkpoints=self._fx_ckpt, backend=self.backend,
            differentiable=self.differentiable)
        self.S_k = self._solver.S_k
        self.log(f'[fdtdx] solver built in {time.time() - t0:.1f}s  grid={(nx, ny, nz)} curl_order={self._fx_curl} '
                 f'nt={self._solver.nt} dt={self._solver.dt_s:.4e}s (reference nt={self.nt_ref})')

    def _build_tweezer(self):
        """Tweezer solver on a crop of the cavity grid around the trap, and its intensity-to-depth calibration."""
        from .tweezer import TweezerCloud, TweezerSolver
        xg = np.asarray(self.grid.xg.detach().cpu())
        nx = len(xg)
        self._dx = float(xg[1] - xg[0])
        ix_c = int(np.argmin(np.abs(xg - self.antinode_x_um)))
        half_cells = int(round(self.tw['half_span_um'] / self._dx))
        self._ix0 = max(ix_c - half_cells, 0)
        self._ix1 = min(ix_c + half_cells + 1, nx)
        self._z_tw = (np.arange(self.tw['nz']) - 0.5 * (self.tw['nz'] - 1)) * self.tw['dz_um']
        tnx = self._ix1 - self._ix0
        self._tw_solver = TweezerSolver(
            (tnx, self.tw['ny'], self.tw['nz']), self._dx, self._dx, self.tw['dz_um'], npml=self.tw['npml'],
            npml_z=self.tw['npml_z'], nt=self.tw['nt'], w0_um=self.tw['w0_um'], dtype=self.tw['dtype'],
            num_checkpoints=self.tw['checkpoints'], backend=self.backend, differentiable=self.differentiable)
        self.recenter_atom_box(self.antinode_x_um)
        self._cloud = TweezerCloud(self._tw_solver, T_uK=self.tw['T_uK'],
                                   depth_uK=self.tw['depth_uK'])
        self._cloud.set_z(self._z_tw)
        self.log(f"[tweezer] {tnx}x{self.tw['ny']}x{self.tw['nz']} ({tnx * self.tw['ny'] * self.tw['nz'] / 1e6:.2f} M "
                 f"cells) nt={self._tw_solver.nt} dz={self.tw['dz_um']} um")

    def tweezer_sample_axes(self):
        """True positions (X, Y, Z) of the tweezer field samples in the cavity frame (um): the components are
        co-located at the E_z Yee point (x edge, y edge, z centre of each cell); the structure's mirror plane y = 0
        sits on the tweezer grid's edge lo + Ny_quarter (``TweezerCloud.build_eps_fine``)."""
        xg = np.asarray(self.grid.xg.detach().cpu(), dtype=np.float64)
        ny, nyq = int(self.tw['ny']), int(self.grid.Ny)
        lo = (ny - 2 * nyq) // 2
        X = xg[self._ix0:self._ix1] - 0.5 * self._dx
        Y = (np.arange(ny) - lo - nyq) * self._dx
        Z = np.asarray(self._z_tw, dtype=np.float64)
        return X, Y, Z

    def tweezer_beam_axis(self):
        """(x, y) of the tweezer beam axis in the cavity frame. Measured from the free-space field of the solve, the
        x-polarized GaussianPlaneSource is centred on the domain centre in x and half a cell below it in y (E_x's
        row): with the odd ny used here that is the structure's mirror plane, y = 0, to 0.1 nm."""
        xg = np.asarray(self.grid.xg.detach().cpu(), dtype=np.float64)
        tnx = self._ix1 - self._ix0
        ny, nyq = int(self.tw['ny']), int(self.grid.Ny)
        lo = (ny - 2 * nyq) // 2
        return float(xg[self._ix0] + (0.5 * tnx - 0.5) * self._dx), float((0.5 * ny - 0.5 - lo - nyq) * self._dx)

    def _box(self, cx):
        """Atom-box slices around (cx, 0, top surface + trap height) and the index of that centre inside the box."""
        g = self.grid
        xg, yg, zg = (t.detach().cpu().numpy() for t in (g.xg, g.yg, g.zg))
        cy, cz = 0.0, self.thickness / 2.0 + self.trap_height_um
        hx, hy, hz = self.box_half_um

        def rng(gg, c, h):
            i0 = int(np.searchsorted(gg, c - h)); i1 = int(np.searchsorted(gg, c + h)) + 1
            return max(i0, 0), min(i1, len(gg))
        xb0, xb1 = rng(xg, cx, hx); yb0, yb1 = rng(yg, cy, hy); zb0, zb1 = rng(zg, cz, hz)
        Xb, Yb, Zb = xg[xb0:xb1] - cx, yg[yb0:yb1] - cy, zg[zb0:zb1] - cz
        cix = (int(np.argmin(np.abs(Xb))), int(np.argmin(np.abs(Yb))), int(np.argmin(np.abs(Zb))))
        return (xb0, xb1, yb0, yb1, zb0, zb1), cix

    # ── state updates between iterations ──────────────────────────────────────────────────────────────────────
    def recenter_atom_box(self, cx_um):
        """Move the atom box (and with it the trap and the tweezer crop) to x = cx_um."""
        cx = float(cx_um)
        self.box_idx, self.cix = self._box(cx)
        self.obj.box, self.obj.cix = self.box_idx, self.cix
        self._atom_cx = cx
        return self.box_idx

    def set_f_res(self, f_res_sim):
        """Re-centre the frequency grid on a new resonance estimate. fdtdx compiles the detector frequencies in, so
        the solver is rebuilt when the grid moves by more than np.allclose's tolerance (~5 GHz here)."""
        old = list(self.freqs_sim)
        df_GHz = float(np.diff(np.asarray(self.freqs_sim))[0] * C0_UM / 1e9) if len(self.freqs_sim) > 1 else 50.0
        n_side = (len(self.freqs_sim) - 1) // 2
        self.f_target = float(f_res_sim)
        self.freqs_sim, self.k_res = freq_grid_sim(self.f_target, df_GHz=df_GHz, n_side=n_side)
        self.obj.set_freqs(self.freqs_sim, self.k_res)
        if not np.allclose(np.asarray(old), np.asarray(self.freqs_sim)):
            self._build_solver()
        else:
            self.S_k = self._solver.S_k

    # ── geometry ──────────────────────────────────────────────────────────────────────────────────────────────
    def rasterize(self, theta, edge_bias=0.0):
        """(layout, eps) on the cavity grid; ``edge_bias`` (um) is added to the problem's own ``edge_bias_um``."""
        layout = self.geometry.layout(theta, self.grid.xg)
        eps = rasterize(layout, self.grid, WIDTH_UM, THICKNESS_UM, edge_bias_um=edge_bias + self.edge_bias_um,
                        w_e_factor=self.w_e_factor, eps_air=1.0, eps_sin=EPS_SIN)
        return layout, eps

    def inv_eps_yee(self, theta, edge_bias=0.0):
        """(3, Nx, Ny, Nz) Yee-point inverse permittivity of the cavity with anisotropic sub-pixel averaging
        (``raster.inv_eps_subpixel``); ``edge_bias`` (um) is added to the problem's own ``edge_bias_um``."""
        return inv_eps_subpixel(lambda xg: self.geometry.layout(theta, xg), self.grid, WIDTH_UM, THICKNESS_UM,
                                edge_bias_um=edge_bias + self.edge_bias_um, w_e_factor=self.w_e_factor,
                                eps_air=1.0, eps_sin=EPS_SIN)

    def fab_penalty(self, theta):
        layout, width_fn = self.geometry.fab_layout(theta)
        return total_penalty(layout, width_fn, self.pen_cfg)

    # ── tweezer ───────────────────────────────────────────────────────────────────────────────────────────────
    def calibrate_tweezer(self, theta):
        """Fix the intensity-to-depth scale on ``theta`` (normally the starting design), so every later change of
        the trap depth comes from the structure."""
        with torch.no_grad():
            _, eps = self.rasterize(theta)
            a = self._cloud.calibrate(self._eps_tw(eps))
        self.log(f"[tweezer] calibrated: alpha={a:.4g} uK per unit |E|^2")
        return a

    def _sync_crop(self):
        """Keep the tweezer crop (fixed width) centred on the atom box."""
        cx = float(self._atom_cx)
        xg = np.asarray(self.grid.xg.detach().cpu())
        nx, tnx = len(xg), self._ix1 - self._ix0
        ic = int(np.argmin(np.abs(xg - cx)))
        i0 = min(max(ic - tnx // 2, 0), nx - tnx)
        if i0 != self._ix0:
            self._ix0, self._ix1 = i0, i0 + tnx
            self.antinode_x_um = cx

    def _eps_tw(self, eps):
        """Tweezer permittivity: the cavity's, cropped and resampled onto the refined z grid."""
        from .tweezer import TweezerCloud
        self._sync_crop()
        return TweezerCloud.build_eps_fine(eps, self._ix0, self._ix1, self.tw['ny'], self._z_tw, THICKNESS_UM,
                                           self.tw['dz_um'])

    # ── forward ──────────────────────────────────────────────────────────────────────────────────────────────
    def forward(self, theta, beta_truth=None, kappa_tot_truth_radps=None):
        """(loss, aux) for the design ``theta``; differentiable with respect to theta."""
        layout, eps = self.rasterize(theta)
        eps_tw = self._eps_tw(eps)
        self._tw_pending = None
        if self.split_tw_adjoint and torch.is_grad_enabled() and eps_tw.requires_grad:
            with torch.no_grad():
                I_val = self._cloud.intensity(eps_tw.detach())
            I_tw = I_val.detach().requires_grad_(True)
            self._tw_pending = I_tw
        else:
            I_tw = self._cloud.intensity(eps_tw)
        cen, sig, tw_info = self._cloud.cloud_params(eps_tw, self._dx, self._dx, self.tw['dz_um'], self._z_tw, I=I_tw)
        if self.obj.v6_objective is not None:
            # Boltzmann cloud of the simulated potential, in the true-coordinate frame of the C box
            bx, by = self.tweezer_beam_axis()
            c0 = (bx, by, float(cen[2]))
            pos, wc, binfo = self._cloud.boltzmann_samples(
                I_tw, self.tweezer_sample_axes(), c0, [float(v) for v in sig], self._unit,
                z_floor_um=self.thickness / 2.0 + self.z_floor_um, prop_scale=self.prop_scale)
            self.obj.v6_cloud = (pos, wc)
            tw_info['boltzmann'] = binfo
            if self.stash_tweezer:
                self._tw_dump = {'I': I_tw.detach().float().cpu(), 'axes': self.tweezer_sample_axes(),
                                 'alpha_uK': float(self._cloud._alpha), 'T_uK': float(self._cloud.T_uK),
                                 'proposal_center_um': c0, 'curv_sigma_um': [float(v) for v in sig]}
        # The simulated cloud widths and trap height enter the rate objective (and carry its gradient)
        self.obj.v5_sigma_um = torch.stack([s_.reshape(()) for s_ in sig])
        cz_ref = self.thickness / 2.0 + self.trap_height_um
        zc = cen[2] if torch.is_tensor(cen[2]) else torch.as_tensor(float(cen[2]), dtype=eps.dtype, device=eps.device)
        zero = torch.zeros((), dtype=zc.dtype, device=zc.device)
        self.obj.v5_center_shift_um = torch.stack([zero, zero, zc - cz_ref])
        self._tw_last = tw_info

        X = fdtdx_fields_torch(self.inv_eps_yee(theta) if self.subpixel else eps, self._solver)
        if self.stash_fields:
            self._fields = (X.detach(), eps.detach())
        loss_phys, aux = self.obj(X, self.S_k, eps, kappa_wg_scale=self.kappa_wg_scale,
                                  kappa_tot_scale=self.kappa_tot_scale, beta_truth=beta_truth,
                                  kappa_tot_truth_radps=kappa_tot_truth_radps)
        L_fab, breakdown = self.fab_penalty(theta)
        loss = loss_phys + L_fab
        aux['L_fab'] = float(L_fab)
        aux['fab'] = {k: float(v) for k, v in breakdown.items()}
        aux['loss'] = float(loss)
        aux['nt_fdtdx'] = int(self._solver.nt)
        aux['tweezer'] = {'sigma_nm': [round(v, 1) for v in tw_info['sigma_nm']],
                          'f_kHz': [round(v, 1) for v in tw_info['f_kHz']],
                          'z_nm': round(1000.0 * (tw_info['center_um'][2] - THICKNESS_UM / 2.0), 1),
                          'depth_uK': round(tw_info['depth_uK'], 1)}
        if 'boltzmann' in tw_info:
            b = tw_info['boltzmann']
            aux['tweezer']['boltz_sigma_nm'] = [round(v, 1) for v in b['sigma_nm']]
            aux['tweezer']['boltz_mean_nm'] = [round(1000.0 * v, 1) for v in b['mean_um']]
            aux['tweezer']['boltz_z_nm'] = round(1000.0 * (b['mean_um'][2] - THICKNESS_UM / 2.0), 1)
            aux['tweezer']['ess'] = round(b['ess'], 1)
        return loss, aux

    def tweezer_backward(self, theta):
        """Second half of the split adjoint, right after loss.backward(): rebuild the tweezer permittivity from theta
        (same crop, same rasterization) and push the collected dL/dI through the tweezer solve's adjoint into
        theta's gradients. No-op without a pending split forward."""
        I_leaf, self._tw_pending = self._tw_pending, None
        if I_leaf is None or I_leaf.grad is None:
            return False
        g = I_leaf.grad.detach()
        del I_leaf
        gc.collect()                                   # release the cavity adjoint's buffers before the tweezer's
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _, eps = self.rasterize(theta)
        I = self._cloud.intensity(self._eps_tw(eps))
        I.backward(g)
        return True

    def run_ring_down(self, theta, **kw):
        """Forward-only ring-down of ``theta`` on this problem's grid, walls and solver settings (see
        :func:`ringdown.run_ring_down`)."""
        from .ringdown import run_ring_down
        return run_ring_down(self, theta, curl_order=self._fx_curl, npml=self.npml, log=self.log,
                             eps_skip_axes=self._solver.eps_skip_axes, **kw)
