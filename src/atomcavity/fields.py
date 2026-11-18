"""The cavity field solve on fdtdx, and the torch <-> JAX autograd bridge.

``FdtdxFieldSolver`` builds the fdtdx simulation once (quarter domain, dipole source at the defect, a windowed phasor
detector on 17 frequency bins) and maps a cell-centred permittivity eps to the phasors X (Nf, 3, nx, ny, nz) with a
reverse-mode gradient (fdtdx's reversible adjoint with segmented recording). Only the permittivity changes between
optimization iterations, so the map is built and compiled once.

Conventions: the detector accumulates E exp(+i w t) times the Tukey gate, X is multiplied by dt (in um/c), and the
objective uses E_k = X_k / S_k with S_k the identically windowed DFT of the injected pulse, so dt, the window gain and
the source amplitude cancel. fdtdx's stable time step differs from the reference one, so the physical duration is
matched and the step count is read back from the resolved configuration.

Mirror planes (quarter domain, Ey-polarized mode): y = 0 is an electric wall, placed by a perfect electric conductor on
min_y; z = 0 is a magnetic wall, which is the zero halo fdtdx pads with half a cell below the min_z edge, so min_z
carries no boundary object. This is exact for the classic Yee stencil (curl_order 2).

Requires the fdtdx fork used for the paper (segmented recording, curl_order, wall-parity fix); see the README.
"""
from __future__ import annotations

import math
import os

import numpy as np

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

C0 = 299_792_458.0
C0_UM = C0 * 1e6                      # um/s
LAM_D2_UM = 0.780241
F_D2_SIM = 1.0 / LAM_D2_UM            # 1/um


# ── source and window ─────────────────────────────────────────────────────────────────────────────────────────────
def source_waveform(nt: int, dt_s: float, n_cyc: float = 4.0):
    """Gaussian-modulated D2 pulse (sigma_t = n_cyc / (pi f_D2), centred at 5 sigma_t) sampled on fdtdx's clock."""
    sigma_t = n_cyc / (math.pi * F_D2_SIM) / C0_UM        # sim um -> s
    t0 = 5.0 * sigma_t
    t = np.arange(nt, dtype=np.float64) * dt_s
    wf = np.exp(-0.5 * ((t - t0) / sigma_t) ** 2) * np.sin(2 * np.pi * (C0 / (LAM_D2_UM * 1e-6)) * (t - t0))
    return wf, t, sigma_t, t0


def tukey_gate(t, t_start, ramp_on, t_end, ramp_off):
    """Delayed raised-cosine gate on t: 0 before t_start, cosine ramps of ramp_on / ramp_off, 0 after t_end."""
    t = np.asarray(t, dtype=float)
    W = np.ones_like(t)
    W[t < t_start] = 0.0
    on = (t >= t_start) & (t < t_start + ramp_on)
    W[on] = 0.5 * (1.0 - np.cos(np.pi * (t[on] - t_start) / max(ramp_on, 1e-30)))
    off = (t > t_end - ramp_off) & (t <= t_end)
    W[off] = 0.5 * (1.0 + np.cos(np.pi * (t[off] - (t_end - ramp_off)) / max(ramp_off, 1e-30)))
    W[t > t_end] = 0.0
    return W


def source_spectrum(wf, t, W, freqs_sim, dt):
    """S_k = sum_i dt W[i+1] wf[i] exp(+i 2 pi f_k t[i+1]): the windowed DFT of the injected pulse, index-consistent
    with the field DFT (the sample injected at step i drives snapshot i+1)."""
    t = np.asarray(t, float); wf = np.asarray(wf, float)
    W = np.asarray(W, float); freqs = np.asarray(freqs_sim, float)
    j = np.arange(1, t.shape[0])
    coef = dt * W[j] * wf[j - 1]
    ph = np.exp(1j * 2.0 * np.pi * np.outer(freqs, t[j]))
    return ph @ coef


# ── solver ────────────────────────────────────────────────────────────────────────────────────────────────────────
def require_fork() -> str:
    """Fail unless the fdtdx on the path is the paper's fork (it has the wall-parity fix); return its path."""
    import fdtdx

    path = getattr(fdtdx, "__file__", "?")
    try:
        from fdtdx.core.physics.symmetry import fill_image_halo  # noqa: F401
        from fdtdx.objects.boundaries.boundary import BaseBoundary
    except ImportError as exc:
        raise RuntimeError(f"fdtdx at {path} is not the fork this code needs ({exc}); see the README.") from exc
    if not hasattr(BaseBoundary, "exterior_cell_range"):
        raise RuntimeError(f"fdtdx at {path} predates the wall-parity fix (no BaseBoundary.exterior_cell_range).")
    return path


def eps_at_yee_points(eps, xp=np, skip_axes=(2,)):
    """Cell-centred eps -> (3, nx, ny, nz), each component averaged onto its own Yee node.

    E_c is cell-centred along c and sits on a node along the other two axes, where it sees 0.5 (cell[j-1] + cell[j]);
    the min-face extension replicates the edge cell. z is not averaged: the z mirror plane lies at a cell centre, where
    no averaging is symmetric under the mirror, so averaging there would break the quarter-domain reduction.
    """
    out = []
    for c in range(3):
        a = eps
        for axis in range(3):
            if axis == c or axis in skip_axes:
                continue
            head = [slice(None)] * 3
            head[axis] = slice(0, 1)
            body = [slice(None)] * 3
            body[axis] = slice(0, a.shape[axis] - 1)
            lo = xp.concatenate([a[tuple(head)], a[tuple(body)]], axis=axis)
            a = 0.5 * (lo + a)
        out.append(a)
    return xp.stack(out, axis=0)


def mirror_boundaries(volume, npml, npml_t):
    """PML on x and on the y/z max faces, a PEC (electric wall) on min_y, and no object on min_z (magnetic wall)."""
    from fdtdx import BoundaryConfig, boundary_objects_from_config

    bt = dict(boundary_type_minx="pml", boundary_type_maxx="pml", boundary_type_miny="pec",
              boundary_type_maxy="pml", boundary_type_minz="pml", boundary_type_maxz="pml")
    th = dict(thickness_grid_minx=npml, thickness_grid_maxx=npml, thickness_grid_miny=0,
              thickness_grid_maxy=npml_t, thickness_grid_minz=npml_t, thickness_grid_maxz=npml_t)
    bounds, bcons = boundary_objects_from_config(BoundaryConfig(**bt, **th), volume)
    dropped = bounds.pop("min_z").name
    bcons = [c for c in bcons if c.object != dropped]
    return bounds, bcons


def _edges(n, d):
    return (np.arange(n + 1, dtype=np.float64) - 0.5 * n) * d


class FdtdxFieldSolver:
    """Builds the fdtdx simulation once; maps eps -> X on every call, with a VJP.

    Args:
        shape: (nx, ny, nz) of the quarter domain. dx_um, dy_um, dz_um: cell sizes, um.
        t_total_s: physical duration, s. freqs_sim: detector frequencies, 1/um.
        n_cyc: source pulse width in carrier cycles. npml, npml_t: PML cells on x and on the y/z max faces.
        curl_order: Yee stencil order (2). defect_ix: x index of the dipole (at the mirror corner).
        num_checkpoints: checkpoints of the reversible adjoint. gate_sim: Tukey gate (t_start, ramp, t_end, ramp), um.
        backend: 'gpu' (default) or 'cpu'. eps_skip_axes: axes not averaged onto Yee points.
    """

    def __init__(self, shape, dx_um, dy_um, dz_um, t_total_s, freqs_sim, gate_sim, n_cyc=4.0, npml=8, npml_t=None,
                 curl_order=2, defect_ix=None, num_checkpoints=64, dtype="float32", backend="gpu",
                 eps_skip_axes=(2,), differentiable=True):
        import jax
        import jax.numpy as jnp

        self.fdtdx_path = require_fork()
        self.eps_skip_axes = tuple(int(a) for a in eps_skip_axes)
        from fdtdx import (CustomTimeSignalProfile, GradientConfig, PhasorDetector, PointDipoleSource,
                           RectilinearGrid, Recorder, SimulationConfig, SimulationVolume, WaveCharacter,
                           place_objects)
        from fdtdx.core.window import TukeyWindow

        self._jax, self._jnp = jax, jnp
        nx, ny, nz = (int(v) for v in shape)
        self.shape = (nx, ny, nz)
        jdtype = jnp.float64 if str(dtype) == "float64" else jnp.float32
        # Exact recorder; segmented recording keeps the buffer to one checkpoint segment. A forward-only solver
        # (differentiable=False, for scoring) has no gradient configuration, so fdtdx allocates neither the interface
        # recorder nor the checkpoint buffers: on fine meshes those alone exceed the device memory.
        self.differentiable = bool(differentiable)
        gc = GradientConfig(method="reversible", recorder=Recorder(modules=[]), recording_mode="segmented",
                            num_checkpoints_reversible=int(num_checkpoints)) if differentiable else None
        grid = RectilinearGrid(x_edges=_edges(nx, dx_um * 1e-6), y_edges=_edges(ny, dy_um * 1e-6),
                               z_edges=_edges(nz, dz_um * 1e-6))
        config = SimulationConfig(time=float(t_total_s), grid=grid, backend=backend, dtype=jdtype,
                                  courant_factor=0.99, gradient_config=gc, curl_order=int(curl_order))
        dt = float(config.time_step_duration)
        nt = int(config.time_steps_total)
        self.dt_s, self.nt = dt, nt

        wf, t_s, sigma_t, t0 = source_waveform(nt, dt, n_cyc=n_cyc)
        t_sim = t_s * C0_UM                               # seconds -> sim um
        self.gate_sim = tuple(float(g) for g in gate_sim)
        t_start, ramp_on, t_end, ramp_off = self.gate_sim
        if abs(ramp_on - ramp_off) > 1e-9 * max(ramp_on, 1e-30):
            raise ValueError(f"the gate's two ramps must match (fdtdx TukeyWindow); got {ramp_on} and {ramp_off}")
        alpha = float(np.clip(2.0 * ramp_on / max(t_end - t_start, 1e-30), 0.0, 1.0))
        self.window = tukey_gate(t_sim, *self.gate_sim)
        self.S_k = source_spectrum(wf, t_sim, self.window, freqs_sim, dt * C0_UM)
        self.freqs_sim = list(map(float, freqs_sim))

        volume = SimulationVolume(partial_grid_shape=(nx, ny, nz))
        npml_t = npml if npml_t is None else int(npml_t)
        bounds, bcons = mirror_boundaries(volume, npml, npml_t)
        src = PointDipoleSource(
            temporal_profile=CustomTimeSignalProfile(signal=jnp.asarray(wf, dtype=jnp.float32),
                                                     time_step_duration=dt),
            wave_character=WaveCharacter(wavelength=LAM_D2_UM * 1e-6),
            polarization=1, partial_grid_shape=(1, 1, 1), name="src0")
        waves = [WaveCharacter(frequency=float(f) * C0_UM) for f in freqs_sim]
        det = PhasorDetector(
            partial_grid_shape=(nx, ny, nz), wave_characters=waves, components=("Ex", "Ey", "Ez"),
            reduce_volume=False, scaling_mode="pulse",
            dtype=jnp.complex128 if jdtype is jnp.float64 else jnp.complex64,
            apodization=TukeyWindow(start_time=t_start / C0_UM, end_time=t_end / C0_UM, alpha=alpha),
            name="X")
        self._det_name = "X"
        ix = (nx // 2) if defect_ix is None else int(defect_ix)
        self.src_idx = (ix, 0, 0)
        cons = list(bcons)
        cons.append(src.place_relative_to(volume, axes=(0, 1, 2), own_positions=(-1, -1, -1),
                                          other_positions=(-1, -1, -1), margins=(ix * dx_um * 1e-6, 0.0, 0.0)))
        cons.append(det.place_at_center(volume))

        key = jax.random.PRNGKey(0)
        objects, arrays, params, config, _ = place_objects(
            object_list=[volume, det, src] + list(bounds.values()), config=config, constraints=cons, key=key)
        if abs(float(config.time_step_duration) - dt) > 1e-9 * dt:
            raise RuntimeError("dt changed across place_objects; the source pulse would be sampled on the wrong clock")
        self._objects, self._arrays, self._config, self._key = objects, arrays, config, key
        self._dt_scale = dt * C0_UM

        def _run(inv_perm):
            from fdtdx import run_fdtd
            ar = self._arrays.aset("inv_permittivities", inv_perm)
            _, ar = run_fdtd(arrays=ar, objects=self._objects, config=self._config, key=self._key,
                             show_progress=False)
            ph = ar.detector_states[self._det_name]["phasor"]
            if ph.ndim == 6:                              # (1, Nf, 3, nx, ny, nz): one accumulated snapshot
                ph = ph[0]
            return ph * self._dt_scale

        self._run = _run

    def _to_inv(self, eps_j):
        """eps (nx, ny, nz) -> inverse permittivity at the Yee points (3, nx, ny, nz); an input that is already the
        Yee-point inverse permittivity (3, nx, ny, nz), e.g. from ``raster.inv_eps_subpixel``, passes through."""
        jnp = self._jnp
        dt = self._arrays.inv_permittivities.dtype
        if eps_j.ndim == 4:
            return jnp.clip(eps_j, 0.0, 1.0).astype(dt)
        eps_c = jnp.clip(eps_j, 1.0, None).reshape(self.shape)
        return (1.0 / eps_at_yee_points(eps_c, jnp, self.eps_skip_axes)).astype(dt)

    def fields_and_vjp_jax(self, eps_j):
        """X and a closure mapping dL/dX -> dL/deps (eps (nx, ny, nz), or the Yee inverse permittivity)."""
        jax, jnp = self._jax, self._jnp
        eps_c = eps_j if eps_j.ndim == 4 else jnp.clip(eps_j, 1.0, None)
        prim, pull = jax.vjp(lambda e: self._run(self._to_inv(e)), eps_c)
        return prim, pull


# ── torch <-> JAX bridge ──────────────────────────────────────────────────────────────────────────────────────────
def _t2j(x):
    """torch -> jax, zero-copy on the device (host copy as a last resort)."""
    import jax, torch
    t = x.contiguous().detach()
    try:
        return jax.dlpack.from_dlpack(t)
    except Exception:
        pass
    try:
        return jax.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(t))
    except Exception:
        import jax.numpy as jnp
        _warn_host_copy("torch->jax")
        return jnp.asarray(t.cpu().numpy())


def _j2t(a, device):
    import jax, torch
    try:
        return torch.utils.dlpack.from_dlpack(a)
    except Exception:
        pass
    try:
        return torch.utils.dlpack.from_dlpack(jax.dlpack.to_dlpack(a))
    except Exception:
        _warn_host_copy("jax->torch")
        return torch.as_tensor(np.asarray(a), device=device)


_HOST_COPY_WARNED = set()


def _warn_host_copy(direction):
    if direction not in _HOST_COPY_WARNED:
        _HOST_COPY_WARNED.add(direction)
        print(f"[fields] WARNING: {direction} fell back to a host copy; every iteration now pays a device<->host "
              f"round trip", flush=True)


def _make_autograd_fn():
    import torch

    class FdtdxFieldsFn(torch.autograd.Function):
        """eps (real) -> X as a REAL tensor with a trailing (re, im) axis.

        X is not returned complex: torch's complex autograd uses the conjugate-Wirtinger convention while JAX pairs
        cotangents through Re(sum(conj(y_bar) y)). A real trailing axis makes the cotangent unambiguous on both
        sides; the caller recombines it with torch.complex().
        """

        @staticmethod
        def forward(ctx, eps, solver):
            X, pull = solver.fields_and_vjp_jax(_t2j(eps))
            # JAX dispatches asynchronously: wait for the solve, so that the next one cannot allocate its buffers
            # while this one's working memory is still in use (on fine meshes the two together exceed the device)
            X.block_until_ready()
            ctx.pull = pull
            ctx.solver = solver
            ctx.dev = eps.device
            Xt = _j2t(solver._jnp.stack([X.real, X.imag], axis=-1), eps.device)
            return Xt.to(eps.dtype)

        @staticmethod
        def backward(ctx, gX):
            jnp = ctx.solver._jnp
            g = _t2j(gX.contiguous())
            # jax.vjp's pairing for a complex output is the plain (non-conjugating) transpose, so reproducing
            # L = sum(g_re Re X + g_im Im X) needs the cotangent g_re - i g_im.
            ct = (g[..., 0] - 1j * g[..., 1]).astype(jnp.complex64)
            (eps_bar,) = ctx.pull(ct)
            eps_bar.block_until_ready()                  # the adjoint's buffers are released before anything else
            # Release the VJP closure (it holds the adjoint residuals); torch frees only saved tensors after
            # backward, not attributes on ctx, so keeping it would hold them through the next forward pass.
            ctx.pull = ctx.solver = None
            return _j2t(eps_bar, ctx.dev).to(gX.dtype), None

    return FdtdxFieldsFn


_FN = None


def fdtdx_fields_torch(eps, solver):
    """eps (torch, real, (nx, ny, nz)) -> X (torch, complex, (Nf, 3, nx, ny, nz)), differentiable.

    Without a gradient to propagate (grad mode off, or eps not requiring grad) the solve runs forward only, so the
    reversible adjoint's checkpoints are never stored."""
    import torch
    global _FN
    if torch.is_grad_enabled() and eps.requires_grad and not getattr(solver, 'differentiable', True):
        raise RuntimeError('a gradient was requested from a forward-only solver (differentiable=False)')
    if not (torch.is_grad_enabled() and eps.requires_grad):
        jnp = solver._jnp
        e_j = _t2j(eps)
        X = solver._run(solver._to_inv(e_j if e_j.ndim == 4 else jnp.clip(e_j, 1.0, None)))
        X.block_until_ready()
        Xri = _j2t(jnp.stack([X.real, X.imag], axis=-1), eps.device).to(eps.dtype)
        return torch.complex(Xri[..., 0], Xri[..., 1])
    if _FN is None:
        _FN = _make_autograd_fn()
    Xri = _FN.apply(eps, solver)
    return torch.complex(Xri[..., 0], Xri[..., 1])
