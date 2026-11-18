"""The 810-nm optical tweezer on the cavity's own geometry, and the atom cloud it holds.

``TweezerSolver`` is a differentiable fdtdx solve of a Gaussian beam (flat phase, x-polarized) launched downward onto
the nanobeam on an unfolded domain. The beam is collimated over the domain (Rayleigh range ~3 um against a ~1 um
domain), so the transverse amplitude is what matters and a flat-phase Gaussian aperture is a faithful model. The beam
retro-reflects off the structure and the standing wave above the top surface holds the atom.

``TweezerCloud`` turns that field into the atom's thermal cloud: the potential is U = -alpha |E|^2, with alpha fixed
once (``calibrate``) so that the starting design's trap depth equals the tweezer-power value; every later change in
depth comes from the structure. Two cloud models:

* ``cloud_params``: a Gaussian whose centre and widths come from the curvature of the simulated potential at its
  minimum, sigma_i^2 = kT / (d2U/dr_i^2) (the earlier runs).
* ``boltzmann_samples``: the Boltzmann distribution exp(-U(r)/kT) of the full simulated three-dimensional potential,
  as importance weights on fixed quasi-random samples of a Gaussian proposal (centred on the curvature minimum, widths
  ``prop_scale`` times the curvature widths). The trap is anharmonic at kT/U0 ~ 6%, so the curvature widths are 5-16%
  too small; the weights carry the anharmonicity, the cross-axis coupling and the shift of the minimum, and the
  gradient reaches the trap through them.

Field registration. fdtdx co-locates the field components at the E_z Yee point, (x edge, y edge, z centre) of each
cell, so on the tweezer grid sample (i, j, k) sits half a cell below its cell centre in x and in y and at the cell
centre in z (``sample_axes``).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .fields import eps_at_yee_points, fdtdx_fields_torch, require_fork

C0 = 299792458.0
LAM_T_UM = 0.810                                    # tweezer wavelength, um
K_B = 1.380649e-23
M_RB87 = 86.909180527 * 1.66053906660e-27           # kg


def tweezer_waveform(nt: int, dt_s: float, n_cyc: float = 6.0):
    """Gaussian-modulated 810-nm pulse, narrow-band at the trap wavelength.

    Returns:
        tuple: ``(wf, t_s, sigma_t, t0)``.
    """
    f0 = C0 / (LAM_T_UM * 1e-6)
    sigma_t = n_cyc / (math.pi * f0)
    t0 = 5.0 * sigma_t
    t = np.arange(nt, dtype=np.float64) * dt_s
    wf = np.exp(-0.5 * ((t - t0) / sigma_t) ** 2) * np.sin(2 * np.pi * f0 * (t - t0))
    return wf, t, sigma_t, t0


class TweezerSolver:
    """Gaussian-beam 810-nm solve on an unfolded domain, differentiable in the permittivity.

    Args:
        shape (tuple): ``(nx, ny, nz)`` of the tweezer domain.
        dx_um, dy_um, dz_um (float): Cell sizes, um.
        npml (int): Absorber thickness in cells on the x and y faces. npml_z (int): the same on the z faces
            (default npml).
        nt (int): Number of reference time steps (the run length is nt fdtdx steps).
        num_checkpoints (int): Checkpoints of the reversible adjoint (segmented recording).
        n_cyc (float): Cycles in the pulse envelope.
        dtype (str): ``"float32"`` or ``"float64"``.
        w0_um (float): Beam waist (field 1/e radius), um. gauss_trunc (float): Aperture radius in units of w0.
        backend (str): fdtdx backend, ``"gpu"`` or ``"cpu"``.
    """

    def __init__(self, shape, dx_um, dy_um, dz_um, npml=8, nt=5000, num_checkpoints=32, n_cyc=6.0, dtype="float32",
                 w0_um=0.9, npml_z=None, gauss_trunc=1.5, backend="gpu", differentiable=True):
        import jax
        import jax.numpy as jnp

        self.fdtdx_path = require_fork()
        from fdtdx import (BoundaryConfig, CustomTimeSignalProfile, GaussianPlaneSource, GradientConfig,
                           PhasorDetector, Recorder, RectilinearGrid, SimulationConfig, SimulationVolume,
                           WaveCharacter, boundary_objects_from_config, place_objects)

        self._jax, self._jnp = jax, jnp
        nx, ny, nz = (int(v) for v in shape)
        self.shape = (nx, ny, nz)
        jdtype = jnp.float64 if str(dtype) == "float64" else jnp.float32
        self.eps_skip_axes = ()      # unfolded domain: no mirror plane to preserve

        self.differentiable = bool(differentiable)        # False: forward only, no recorder or checkpoint buffers
        gc = GradientConfig(method="reversible", recorder=Recorder(modules=[]), recording_mode="segmented",
                            num_checkpoints_reversible=int(num_checkpoints)) if differentiable else None

        def edges(n, d):
            return (np.arange(n + 1, dtype=np.float64) - 0.5 * n) * d * 1e-6

        grid = RectilinearGrid(x_edges=edges(nx, dx_um), y_edges=edges(ny, dy_um), z_edges=edges(nz, dz_um))
        cfg = SimulationConfig(time=1.0, grid=grid, backend=str(backend), dtype=jdtype, courant_factor=0.99,
                               curl_order=2, gradient_config=gc)
        dt = float(cfg.time_step_duration)
        cfg = cfg.aset("time", float(nt) * dt)
        self.dt_s, self.nt = dt, int(cfg.time_steps_total)

        wf, t_s, sigma_t, t0 = tweezer_waveform(self.nt, dt, n_cyc=n_cyc)
        self.wf = wf

        volume = SimulationVolume(partial_grid_shape=(nx, ny, nz))
        npml_z = int(npml if npml_z is None else npml_z)
        self.npml_xy, self.npml_z = int(npml), npml_z
        bt = {f"boundary_type_{s}{ax}": "pml" for ax in "xyz" for s in ("min", "max")}
        th = {f"thickness_grid_{s}{ax}": (npml_z if ax == "z" else npml) for ax in "xyz" for s in ("min", "max")}
        bounds, cons = boundary_objects_from_config(BoundaryConfig(**bt, **th), volume)

        # Launched downward onto the beam (upward would put the standing wave below the slab), x-polarized.
        # GaussianPlaneSource's profile is exp(-0.5 (rho/radius)^2 / std^2); a field amplitude exp(-rho^2/w0^2)
        # needs radius * std = w0/sqrt(2), with the aperture truncated at rho = radius = gauss_trunc w0. ``radius``
        # is physical (metres), not cells.
        radius_m = float(gauss_trunc) * float(w0_um) * 1e-6
        std = 1.0 / (float(gauss_trunc) * math.sqrt(2.0))
        src = GaussianPlaneSource(
            radius=radius_m, std=std, partial_grid_shape=(None, None, 1),
            temporal_profile=CustomTimeSignalProfile(signal=jnp.asarray(wf, dtype=jnp.float32),
                                                     time_step_duration=dt),
            wave_character=WaveCharacter(wavelength=LAM_T_UM * 1e-6),
            direction="-", fixed_E_polarization_vector=(1, 0, 0), name="tweezer")
        self.gauss_radius_um, self.gauss_std = radius_m * 1e6, std
        self.z_src_um = float((0.5 * nz - (npml_z + 3)) * dz_um)
        # Source plane: the volume's max-z edge stepped inward past the absorber (a physical margin, since the grid is
        # not uniform across axes).
        cons = list(cons) + [
            src.same_size(volume, axes=(0, 1)), src.place_at_center(volume, axes=(0, 1)),
            src.place_relative_to(volume, axes=(2,), own_positions=(1,), other_positions=(1,),
                                  margins=(-(npml + 3) * dz_um * 1e-6,))]

        det = PhasorDetector(partial_grid_shape=(nx, ny, nz),
                             wave_characters=[WaveCharacter(wavelength=LAM_T_UM * 1e-6)],
                             components=("Ex", "Ey", "Ez"), reduce_volume=False, scaling_mode="pulse",
                             dtype=jnp.complex128 if jdtype is jnp.float64 else jnp.complex64, name="T")
        cons.append(det.place_at_center(volume))
        self._det_name = "T"

        key = jax.random.PRNGKey(0)
        objects, arrays, params, cfg, _ = place_objects(
            object_list=[volume, det, src] + list(bounds.values()), config=cfg, constraints=cons, key=key)
        self._objects, self._arrays, self._config, self._key = objects, arrays, cfg, key

        def _run(inv_perm):
            from fdtdx import run_fdtd
            ar = self._arrays.aset("inv_permittivities", inv_perm)
            _, out = run_fdtd(arrays=ar, objects=self._objects, config=self._config, key=self._key,
                              show_progress=False)
            ph = out.detector_states[self._det_name]["phasor"]
            return ph[0] if ph.ndim == 6 else ph          # (1, 3, nx, ny, nz)

        self._run = _run

    def _to_inv(self, eps_j):
        jnp = self._jnp
        eps_c = jnp.clip(eps_j, 1.0, None).reshape(self.shape)
        return (1.0 / eps_at_yee_points(eps_c, jnp, self.eps_skip_axes)).astype(
            self._arrays.inv_permittivities.dtype)

    def fields_and_vjp_jax(self, eps_j):
        """(phasor (1, 3, nx, ny, nz), VJP closure) for a JAX permittivity array; used by the torch bridge."""
        jax, jnp = self._jax, self._jnp
        eps_c = jnp.clip(eps_j, 1.0, None)
        return jax.vjp(lambda e: self._run(self._to_inv(e)), eps_c)


class TweezerCloud:
    """Differentiable map from the tweezer permittivity to the atom's trap centre and cloud widths.

    Args:
        solver (TweezerSolver): The tweezer solve.
        T_uK (float): Atom temperature, uK.
        depth_uK (float): Trap depth that ``calibrate`` anchors the intensity scale on, uK.
        well_z_um (tuple): z range (um, tweezer grid) of the antinode well the atom sits in.
    """

    def __init__(self, solver, T_uK=100.0, depth_uK=1686.9, well_z_um=(0.10, 0.42)):
        self.solver = solver
        self.T_uK = float(T_uK)
        self.depth_uK = float(depth_uK)
        self.well_z_um = tuple(float(v) for v in well_z_um)
        self._zs_um = None            # tweezer z cell centres, set by set_z()
        self._alpha = None            # uK per unit |E|^2, set by calibrate()

    def set_z(self, zs_um):
        """Record the tweezer-grid z cell centres (um) the well and the calibration refer to."""
        self._zs_um = np.asarray(zs_um, dtype=np.float64)

    @staticmethod
    def slab_fraction(z_um, thickness_um, dz_um):
        """Fraction of each z cell (centres z_um, size dz_um) inside the slab |z| <= thickness/2."""
        half = 0.5 * float(thickness_um)
        lo = np.maximum(z_um - 0.5 * dz_um, -half)
        hi = np.minimum(z_um + 0.5 * dz_um, half)
        return np.clip((hi - lo) / dz_um, 0.0, 1.0)

    @staticmethod
    def build_eps_fine(eps_q: torch.Tensor, ix0: int, ix1: int, ny_target: int, z_um, thickness_um: float,
                       dz_fine: float) -> torch.Tensor:
        """Cavity quarter permittivity -> tweezer permittivity on a finer z grid, differentiably.

        The structure is an extrusion, so the 2-D pattern is read from the cavity permittivity inside the slab (the
        z = 0 plane of the quarter), mirrored across y = 0, padded with air to ``ny_target`` cells and re-extruded
        against the fine z axis with sub-cell slab fill.

        Returns:
            torch.Tensor: ``(ix1 - ix0, ny_target, len(z_um))``.
        """
        e2d = eps_q[ix0:ix1, :, 0]
        e2d = torch.cat([torch.flip(e2d, dims=[1]), e2d], dim=1)
        pad = (int(ny_target) - e2d.shape[1])
        if pad > 0:
            lo, hi = pad // 2, pad - pad // 2
            air_l = torch.ones(e2d.shape[0], lo, dtype=e2d.dtype, device=e2d.device)
            air_h = torch.ones(e2d.shape[0], hi, dtype=e2d.dtype, device=e2d.device)
            e2d = torch.cat([air_l, e2d, air_h], dim=1)
        f = torch.as_tensor(TweezerCloud.slab_fraction(np.asarray(z_um), thickness_um, dz_fine),
                            dtype=e2d.dtype, device=e2d.device)
        return 1.0 + (e2d[:, :, None] - 1.0) * f[None, None, :]

    def intensity(self, eps_tw: torch.Tensor) -> torch.Tensor:
        """|E|^2 of the tweezer field on the tweezer grid, differentiable in ``eps_tw``."""
        X = fdtdx_fields_torch(eps_tw, self.solver)          # (1, 3, nx, ny, nz)
        return (X[0].real ** 2 + X[0].imag ** 2).sum(dim=0)

    def calibrate(self, eps_tw: torch.Tensor) -> float:
        """Fix alpha so that the peak of |E|^2 in the well gives ``depth_uK``; returns alpha (uK per unit |E|^2)."""
        with torch.no_grad():
            I = self.intensity(eps_tw)
            zs = torch.as_tensor(self._zs_um, dtype=I.dtype, device=I.device)
            m = self._well_mask(I, zs)
            self._alpha = self.depth_uK / float(I[m].max())
        return self._alpha

    def cloud_params(self, eps_tw: torch.Tensor, dx_um, dy_um, dz_um, zs_um, I=None):
        """Trap centre and cloud widths from the curvature of the simulated potential at its minimum.

        U = -alpha I, so sigma_i^2 = kT / (d2U/dr_i^2) = T / (alpha (-d2I/dr_i^2)), with five-point second
        derivatives at the trap bottom on the beam axis. The bottom's grid index is chosen without gradient and refined
        to sub-cell by a parabola through three samples, whose values carry the gradient.

        Returns:
            tuple: ``(center, sigma, info)``: ``center`` = (0, 0, z_c) in um (z_c differentiable; x and y on the beam
            axis), ``sigma`` = three differentiable widths in um, ``info`` = dict with depth_uK, sigma_nm, center_um,
            f_kHz (equivalent harmonic frequencies), k0 and the transverse 1/e^2 half-widths and contrasts.
        """
        if self._alpha is None:
            raise RuntimeError("call calibrate() on the starting design before cloud_params()")
        if I is None:
            I = self.intensity(eps_tw)
        nx, ny, nz = I.shape
        icx, icy = nx // 2, ny // 2
        zs = np.asarray(zs_um)
        lo, hi = self.well_z_um
        win = np.where((zs >= lo) & (zs <= hi))[0]
        axis = I[icx, icy, :]
        with torch.no_grad():
            k0 = int(win[int(torch.argmax(axis[win[0]:win[-1] + 1]).item())])
        y0, y1, y2 = axis[k0 - 1], axis[k0], axis[k0 + 1]
        den = (y0 - 2 * y1 + y2)
        frac = torch.where(den.abs() > 1e-30, 0.5 * (y0 - y2) / den, torch.zeros_like(den))
        z_c = torch.as_tensor(float(zs[k0]), dtype=I.dtype, device=I.device) + frac * dz_um

        def d2(vec, h_um):
            """Five-point second derivative at the centre of a 5-sample window, per metre^2."""
            f0, f1, f2, f3, f4 = vec
            return (-f0 + 16 * f1 - 30 * f2 + 16 * f3 - f4) / (12.0 * (h_um * 1e-6) ** 2)

        cur = [d2(I[icx - 2:icx + 3, icy, k0], dx_um),
               d2(I[icx, icy - 2:icy + 3, k0], dy_um),
               d2(I[icx, icy, k0 - 2:k0 + 3], dz_um)]
        sig = []
        for c in cur:
            stiff = (-c).clamp(min=1e-6)              # a flat or inverted direction gives a wide cloud, not a NaN
            sig.append(torch.sqrt(self.T_uK / (self._alpha * stiff)))      # metres
        sig = [v * 1e6 for v in sig]                                       # -> um
        x_c = torch.zeros_like(z_c)
        y_c = torch.zeros_like(z_c)
        with torch.no_grad():
            info = {'depth_uK': float(self._alpha * axis[k0]),
                    'sigma_nm': [float(v) * 1000.0 for v in sig],
                    'center_um': [0.0, 0.0, float(z_c)],
                    'f_kHz': [math.sqrt(self.T_uK * K_B * 1e-6 / (M_RB87 * (float(v) * 1e-6) ** 2)) / (2 * math.pi)
                              / 1e3 for v in sig],
                    'k0': int(k0)}
            for lab, vec, h in (('x', I[:, icy, k0], dx_um), ('y', I[icx, :, k0], dy_um)):
                v = vec.detach().cpu().numpy()
                pk = float(v.max())
                idx = np.where(v >= pk * math.exp(-2.0))[0]               # 1/e^2 half-width at the trap plane
                info[f'trans_w_{lab}_um'] = float(len(idx) * h / 2.0) if len(idx) else float('nan')
                info[f'trans_contrast_{lab}'] = float(pk / max(v.min(), 1e-30))
        return (x_c, y_c, z_c), tuple(sig), info

    def boltzmann_samples(self, I, axes_um, center_um, sigma_um, unit, z_floor_um=None, prop_scale=1.5):
        """Boltzmann cloud of the simulated potential as weighted samples.

        Args:
            I (torch.Tensor): |E|^2 on the tweezer grid (nx, ny, nz), differentiable.
            axes_um (tuple): the samples' coordinates (X, Y, Z) in the frame the cloud is wanted in (uniform axes).
            center_um, sigma_um (sequence of 3 floats): proposal centre and curvature widths (detached).
            unit (torch.Tensor): (n, 3) fixed standard-normal quasi-random points (float64).
            z_floor_um (float): samples below this z are dropped (the atom cannot sit at the surface).
            prop_scale (float): proposal widths in units of the curvature widths.

        Returns:
            tuple: ``(pos, w, info)``: pos (n', 3) float64 sample positions (fixed), w (n',) normalized weights
            proportional to exp(alpha I(pos) / T) / q(pos), differentiable in I, and a dict with the mean position,
            rms widths and the effective sample size.
        """
        from .objective_v6 import tricubic
        if self._alpha is None:
            raise RuntimeError("call calibrate() on the starting design before boltzmann_samples()")
        c = torch.as_tensor([float(v) for v in center_um], dtype=torch.float64, device=unit.device)
        sp = torch.as_tensor([float(prop_scale) * float(v) for v in sigma_um], dtype=torch.float64, device=unit.device)
        pos = c[None, :] + sp[None, :] * unit
        keep = torch.ones(len(pos), dtype=torch.bool, device=pos.device)
        if z_floor_um is not None:
            keep &= pos[:, 2] >= float(z_floor_um)
        for a, ax in enumerate(axes_um):                      # stay inside the simulated potential
            keep &= (pos[:, a] >= float(ax[0])) & (pos[:, a] <= float(ax[-1]))
        pos, g = pos[keep], unit[keep]
        axes = [torch.as_tensor(np.asarray(ax), dtype=torch.float64, device=pos.device) for ax in axes_um]
        Ip = tricubic(I.to(torch.float64), axes, pos)
        logw = float(self._alpha) * Ip / self.T_uK + 0.5 * (g * g).sum(-1)        # -U/kT - log q (+ const)
        w = torch.softmax(logw, dim=0)
        with torch.no_grad():
            m = (w[:, None] * pos).sum(0)
            sd = torch.sqrt((w[:, None] * (pos - m) ** 2).sum(0))
            info = {'mean_um': [float(v) for v in m], 'sigma_nm': [float(v) * 1e3 for v in sd],
                    'ess': float(1.0 / (w * w).sum()), 'n': int(len(w)),
                    'w_max': float(w.max()), 'dropped': int((~keep).sum())}
        return pos, w, info

    def _well_mask(self, I, zs):
        """Boolean mask of the target antinode's well along z."""
        lo, hi = self.well_z_um
        z = zs.reshape(1, 1, -1)
        return (z >= lo) & (z <= hi) & torch.ones_like(I, dtype=torch.bool)
