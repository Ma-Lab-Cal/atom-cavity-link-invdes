"""Time axis, time gate, frequency grid, output-port mode and the curl used by the flux proxy.

Lengths are in um and times in um/c ("sim units", c = 1). The output-port mode is the fundamental guided mode of the
feeder cross-section, from a scalar finite-difference eigenproblem (d2/dy2 + d2/dz2 + k0^2 eps) E = beta^2 E on the
cell-sampled permittivity, solved on the full cross-section and restricted to the simulated quarter.
"""
from __future__ import annotations

import numpy as np
import torch

from .constants import C0_UM, EPS_AIR, F_D2
from .raster import material_map_2d


def time_step(dx, dy, dz, courant=0.5):
    """Reference time step courant / sqrt(1/dx^2 + 1/dy^2 + 1/dz^2), um/c (sets the run's physical duration)."""
    return float(courant) / np.sqrt(1.0 / dx ** 2 + 1.0 / dy ** 2 + 1.0 / dz ** 2)


def time_axis_end(dt, nt):
    """Last sample time of the nt-step reference time axis t_n = n dt."""
    return float((0.0 + float(dt) * np.arange(int(nt), dtype=float))[-1])


def default_gate(t_end, n_cyc):
    """Delayed Tukey gate (t_start, ramp_on, t_end, ramp_off) that starts after the source pulse has passed."""
    sigma_t = n_cyc / (np.pi * F_D2)
    t0 = 5 * sigma_t
    pulse_end = float(t0 + 5 * sigma_t)
    tail = max(t_end - pulse_end, 4 * sigma_t)
    t_start = min(pulse_end, t_end - 0.2 * tail)
    ramp = 0.15 * tail
    return tuple(float(x) for x in (t_start, ramp, t_end, ramp))


def freq_grid_sim(f_center_sim, df_GHz=50.0, n_side=8):
    """Frequencies f_center + k df, k = -n_side..n_side (sim units), and the index of the centre bin."""
    df_sim = df_GHz * 1e9 / C0_UM
    offs = list(range(-n_side, n_side + 1))
    return [float(f_center_sim + o * df_sim) for o in offs], offs.index(0)


def curl_H_from_E(E, dx, dy, dz, omega, walls=False):
    """H = curl(E) / (i omega) from the collocated E phasor (3, Nx, Ny, Nz) by central differences.

    The differences wrap at the array ends (the earlier operator). With ``walls`` (the quarter domain's samples from
    j = 0, k = 0) the mirror walls replace the wrap at the low y and z ends: row 0 lies on the y = 0 electric wall,
    where E_x and E_z are odd (image f[-1] = -f[1]); the z = 0 magnetic wall lies one cell below col 0, where E_x and
    E_y are even and take the wall value of the even quartic through cols 0-2, (15 f[0] - 6 f[1] + f[2]) / 10. Only
    those components are differenced along those axes."""
    Ex, Ey, Ez = E[0], E[1], E[2]

    def roll(f, s, a):
        return torch.roll(f, shifts=s, dims=a)

    def d_dx(f): return (roll(f, -1, 0) - roll(f, 1, 0)) / (2 * dx)

    def d_dy(f):                    # f = E_x or E_z: odd across the y = 0 electric wall
        fm = torch.cat([-f[:, 1:2], f[:, :-1]], dim=1) if walls else roll(f, 1, 1)
        return (roll(f, -1, 1) - fm) / (2 * dy)

    def d_dz(f):                    # f = E_x or E_y: even across the z = 0 magnetic wall
        fm = (torch.cat([(15 * f[:, :, :1] - 6 * f[:, :, 1:2] + f[:, :, 2:3]) / 10, f[:, :, :-1]], dim=2) if walls
              else roll(f, 1, 2))
        return (roll(f, -1, 2) - fm) / (2 * dz)
    curl_x = d_dy(Ez) - d_dz(Ey)
    curl_y = d_dz(Ex) - d_dx(Ez)
    curl_z = d_dx(Ey) - d_dy(Ex)
    return torch.stack([curl_x, curl_y, curl_z], dim=0) / (1j * omega)


# ── output-port mode ──────────────────────────────────────────────────────────────────────────────────────────────
def _laplacian_1d(N, d):
    """Second-difference operator with Dirichlet ends."""
    if N < 2:
        return np.zeros((N, N), dtype=float)
    L = np.diag(-2.0 * np.ones(N)) + np.diag(np.ones(N - 1), 1) + np.diag(np.ones(N - 1), -1)
    return L / (d * d)


def solve_cross_section_mode(eps_2d, d_a, d_b, k0, modeIndex=0, dense=None):
    """Scalar guided mode of a cross-section: (neff, profile (Na, Nb), peak-normalised, largest lobe positive).

    The operator A = Laplacian + k0^2 eps is symmetric; the guided modes are its largest eigenvalues (beta^2 below
    k0^2 max(eps)). Small cross-sections use the dense eigensolver; larger ones a sparse shift-invert Lanczos solve
    around k0^2 max(eps) for the top few eigenpairs (the same eigenpairs; the dense solve of the full spectrum is
    O(N^3) and on fine meshes takes hours and tens of GB)."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    eps_2d = np.asarray(eps_2d, dtype=float)
    Na, Nb = eps_2d.shape
    epsv = eps_2d.ravel()
    if dense is None:
        dense = Na * Nb <= 4000
    if dense:
        La, Lb = _laplacian_1d(Na, d_a), _laplacian_1d(Nb, d_b)
        Lap = np.kron(La, np.eye(Nb)) + np.kron(np.eye(Na), Lb)
        A = Lap + (k0 ** 2) * np.diag(epsv)
        w, V = np.linalg.eigh(A)                     # ascending beta^2
    else:
        def lap1(N, d):
            return sp.diags([np.ones(N - 1), -2.0 * np.ones(N), np.ones(N - 1)], [-1, 0, 1]) / (d * d)
        A = (sp.kron(lap1(Na, d_a), sp.identity(Nb)) + sp.kron(sp.identity(Na), lap1(Nb, d_b))
             + sp.diags((k0 ** 2) * epsv)).tocsc()
        sigma = (k0 ** 2) * float(np.max(epsv)) * (1.0 + 1e-6)
        w, V = eigsh(A, k=min(max(6, modeIndex + 4), Na * Nb - 2), sigma=sigma, which='LM')
    order = np.argsort(w)[::-1]                      # fundamental first
    n_lo, n_hi = float(np.sqrt(np.min(epsv))), float(np.sqrt(np.max(epsv)))
    guided = []
    for k in order:
        if w[k] <= 0:
            continue
        neff = np.sqrt(w[k]) / k0
        if n_lo - 1e-6 < neff < n_hi + 1e-6:
            guided.append((neff, V[:, k]))
    if not guided:
        return None, np.zeros_like(eps_2d)
    neff, vec = guided[min(modeIndex, len(guided) - 1)]
    prof = vec.reshape(Na, Nb)
    pk = np.max(np.abs(prof))
    if pk > 0:
        prof = prof / pk
    if prof.ravel()[np.argmax(np.abs(prof))] < 0:
        prof = -prof
    return float(neff), prof


def output_port_mode(holes, width, thickness, eps_sin, xg, yg_full, zg_full, ix_out, dx, dz, f_target_sim, sym,
                     device, dtype):
    """Guided mode of the output feeder at x = xg[ix_out], restricted to the simulated quarter.

    The scalar solve puts the profile in its out-of-plane component, but the Ey-dipole-driven bus mode is
    Ey-polarized (|Ey|^2 ~ 100 |Ez|^2 at the port) with the even/even parity of the y = 0 electric and z = 0 magnetic
    walls, so the profile is assigned to Ey. Returns (m_out (3, Ny, Nz) complex tensor, neff).
    """
    # x index of the plane: round(location / dx) with location at the centre of cell ix_out (round-half-even)
    idx = int(np.clip(round((ix_out + 0.5) * dx / dx), 0, len(xg) - 1))
    mat2d = material_map_2d(holes, width, xg[idx:idx + 1], yg_full)[0]            # (Ny_full,)
    slab = np.abs(zg_full) <= thickness / 2.0
    mat = (mat2d[:, None] * slab[None, :]).astype(int)
    eps_2d = np.where(mat == 1, float(eps_sin), EPS_AIR)
    neff, prof = solve_cross_section_mode(eps_2d, float(dx), float(dz), 2.0 * np.pi * float(f_target_sim))
    Ny_full, Nz_full = len(yg_full), len(zg_full)
    y0 = Ny_full // 2 if 'y' in sym else 0
    z0 = Nz_full // 2 if 'z' in sym else 0
    mE = np.zeros((3,) + prof[y0:, z0:].shape)
    mE[1] = prof[y0:, z0:]
    cdt = torch.complex128 if dtype == torch.float64 else torch.complex64
    return torch.as_tensor(mE.astype(complex), dtype=cdt, device=device), (0.0 if neff is None else neff)
