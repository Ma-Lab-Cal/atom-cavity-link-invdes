"""Differentiable rasterizer: layout -> permittivity on the FDTD grid, plus the grid and material-map helpers.

Each hole is a radial level set phi_i = (s - R_i(psi)) r_char (an approximate signed distance, > 0 outside), softened
by a sigmoid of width w_e = 0.7 dx so the boundary moves continuously with the layout. Holes are carved from the beam,
the beam from air, and the slab sets the z extent. Everything is differentiable with respect to the layout.

Fabrication edge bias b (um): every hole axis grows by 2b and the beam width shrinks by 2b (b > 0 is an over-etch).
"""
from __future__ import annotations

import math

import numpy as np
import torch


def cell_centers(S, d):
    """1-D cell-centre coordinates for a domain of size S and spacing d, centred on 0."""
    n = int(round(S / d))
    return (np.arange(n) - (n - 1) / 2.0) * d, n


def even_extent(S, d):
    """The domain size closest to S that holds an even number of cells of size d (mirror planes on cell edges)."""
    return 2 * max(1, int(round(S / (2.0 * d)))) * d


def material_map_2d(holes, width, xg, yg):
    """1 = SiN, 0 = air on the (xg, yg) mid-plane grid: a beam of the given width with polygon holes carved out."""
    from matplotlib.path import Path as MplPath
    XX, YY = np.meshgrid(xg, yg, indexing='ij')
    mat = (np.abs(YY) <= width / 2).astype(np.int8)
    pts = np.column_stack([XX.ravel(), YY.ravel()])
    flat = mat.ravel()
    for v in holes:
        if v[:, 0].max() < xg[0] or v[:, 0].min() > xg[-1]:
            continue
        m = ((pts[:, 0] >= v[:, 0].min() - 0.005) & (pts[:, 0] <= v[:, 0].max() + 0.005)
             & (np.abs(pts[:, 1]) <= np.abs(v[:, 1]).max() + 0.005))
        idx = np.where(m)[0]
        if idx.size:
            flat[idx[MplPath(v).contains_points(pts[idx])]] = 0
    return mat


def material_map_3d(holes, width, thickness, xg, yg, zg):
    """The 2-D map extruded over the slab |z| <= thickness/2."""
    mat2d = material_map_2d(holes, width, xg, yg)
    slab = np.abs(zg) <= thickness / 2.0
    return (mat2d[:, :, None] * slab[None, None, :]).astype(np.int8)


class Grid:
    def __init__(self, xg, yg, zg, dx, dy, dz, device='cpu', dtype=torch.float64):
        self.dx, self.dy, self.dz = float(dx), float(dy), float(dz)
        self.xg = torch.as_tensor(xg, dtype=dtype, device=device)
        self.yg = torch.as_tensor(yg, dtype=dtype, device=device)
        self.zg = torch.as_tensor(zg, dtype=dtype, device=device)
        self.Nx, self.Ny, self.Nz = len(self.xg), len(self.yg), len(self.zg)
        self.x0 = float(self.xg[0]); self.y0 = float(self.yg[0]); self.z0 = float(self.zg[0])
        self.device = device; self.dtype = dtype


def planar_fill(layout, grid: Grid, width, edge_bias_um=0.0, w_e_factor=0.7,
                margin_cells=3):
    """In-plane dielectric fill (Nx,Ny) in [0,1]: the beam minus its holes, before the slab
    is extruded in z.  ``rasterize`` is this, then the optional density patch, then z."""
    dev, dt = grid.device, grid.dtype
    pos = layout['positions']
    bias = float(edge_bias_um)
    sx = layout['sx'] + 2.0 * bias              # erode (bias>0): holes grow
    sy = layout['sy'] + 2.0 * bias
    width_b = float(width) - 2.0 * bias         # erode: beam narrows
    Rtab = layout['radius_table']               # (N, n_table)
    N = pos.shape[0]
    n_table = Rtab.shape[1]
    two_pi = 2.0 * math.pi
    w_e = w_e_factor * grid.dx

    air_frac = torch.zeros((grid.Nx, grid.Ny), dtype=dt, device=dev)
    # detached scalars for bbox bounds
    pos_d = pos.detach().cpu().numpy()
    sx_d = sx.detach().cpu().numpy()
    sy_d = sy.detach().cpu().numpy()
    Rmax_d = Rtab.detach().max(dim=1).values.cpu().numpy()
    margin = margin_cells * grid.dx + 3 * w_e

    for i in range(N):
        half_x = 0.5 * sx_d[i] * Rmax_d[i] + margin
        half_y = 0.5 * sy_d[i] * Rmax_d[i] + margin
        if half_x <= 0 or half_y <= 0:
            continue
        ix0 = max(0, int(math.floor((pos_d[i] - half_x - grid.x0) / grid.dx)))
        ix1 = min(grid.Nx, int(math.ceil((pos_d[i] + half_x - grid.x0) / grid.dx)) + 1)
        iy0 = max(0, int(math.floor((-half_y - grid.y0) / grid.dy)))
        iy1 = min(grid.Ny, int(math.ceil((half_y - grid.y0) / grid.dy)) + 1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        xloc = grid.xg[ix0:ix1]                 # (lx,)
        yloc = grid.yg[iy0:iy1]                 # (ly,)
        dxl = (xloc[:, None] - pos[i]) / (0.5 * sx[i])     # (lx,1)
        dyl = (yloc[None, :]) / (0.5 * sy[i])              # (1,ly) (hole centered y=0)
        s = torch.sqrt(dxl * dxl + dyl * dyl + 1e-12)      # (lx,ly) by broadcast
        psi = torch.remainder(torch.atan2(dyl, dxl), two_pi)
        p = psi / two_pi * n_table
        i0 = torch.remainder(torch.floor(p), n_table).long()
        i1 = torch.remainder(i0 + 1, n_table)
        frac = (p - torch.floor(p)).to(dt)
        Ri = Rtab[i]                            # (n_table,)
        Rpsi = Ri[i0] * (1 - frac) + Ri[i1] * frac        # (lx,ly)
        r_char = 0.5 * torch.sqrt(sx[i] * sy[i])
        phi_phys = (s - Rpsi) * r_char
        air_i = torch.sigmoid(-phi_phys / w_e)
        air_frac[ix0:ix1, iy0:iy1] = air_frac[ix0:ix1, iy0:iy1] + air_i

    air_frac = air_frac.clamp(0.0, 1.0)
    w_half_x = layout.get('w_half_x', None)
    if w_half_x is not None:
        # Variable-width beam: w_half_x is a (Nx,) tensor of per-column half-widths.
        # beam_y[k, j] = sigmoid((w_half_x[k] - bias - |yg[j]|) / w_e)  → (Nx,Ny)
        # This path is differentiable w.r.t. w_half_x (and hence w.r.t. theta['w']).
        w_half_biased = w_half_x.to(dtype=dt, device=dev) - bias  # (Nx,) absorb edge bias
        beam_y2d = torch.sigmoid(
            (w_half_biased[:, None] - torch.abs(grid.yg)[None, :]) / w_e
        )                                                                         # (Nx,Ny)
        diel2d = beam_y2d * (1.0 - air_frac)                                    # (Nx,Ny)
    else:
        # Legacy uniform-width path — bit-identical to the original code.
        beam_y = torch.sigmoid((width_b / 2.0 - torch.abs(grid.yg)) / w_e)      # (Ny,)
        diel2d = beam_y[None, :] * (1.0 - air_frac)                             # (Nx,Ny)
    return diel2d


def _shifted(grid: Grid, sx=0.0, sy=0.0):
    """The grid with its x and y sample positions moved by (sx, sy) (spacings, Nz and z unchanged)."""
    return Grid(grid.xg + sx, grid.yg + sy, grid.zg, grid.dx, grid.dy, grid.dz, device=grid.device, dtype=grid.dtype)


def _ramp(d, h):
    """Fill of a cell of projected width h whose centre is at signed distance d inside a planar interface, and its
    derivative with respect to d (0 outside the cell): clamp(1/2 + d/h, 0, 1)."""
    h = h.clamp(min=1e-9)                                  # an undefined normal (at a hole centre) is far inside
    u = 0.5 + d / h
    inside = (u > 0.0) & (u < 1.0)
    return u.clamp(0.0, 1.0), torch.where(inside, 1.0 / h, torch.zeros_like(h))


def _planar_fill_once(layout, layout_fn, grid: Grid, width, edge_bias_um=0.0, margin_cells=3, fd_um=1e-3,
                      hx=None, hy=None):
    """In-plane fill (Nx, Ny) of the beam minus its holes as the area fraction of each cell (to first order in the
    interface curvature), and its gradient (gx, gy), um^-1.

    Each interface is a planar ramp across the cell: fill = clamp(1/2 + d / h_n, 0, 1), with d the signed distance of
    the cell centre (first-order estimate f / |grad f| from the interface function f) and h_n = |n_x| dx + |n_y| dy the
    cell's width along the normal n. Holes are exact ellipses (f = s - 1, s the ellipse-normalized radius); the beam
    edge is f = w(x)/2 - |y|. The fill is the product of the beam fill and (1 - hole fill) of every hole (holes do not
    overlap).
    """
    dev, dt = grid.device, grid.dtype
    hx = grid.dx if hx is None else float(hx)
    hy = grid.dy if hy is None else float(hy)
    if not bool((layout['radius_table'] == 1.0).all()):
        raise ValueError('planar_fill_subpixel assumes exact elliptical holes (radius table of ones)')
    pos, bias = layout['positions'], float(edge_bias_um)
    sx, sy = layout['sx'] + 2.0 * bias, layout['sy'] + 2.0 * bias
    dx, dy = grid.dx, grid.dy
    keep = torch.ones((grid.Nx, grid.Ny), dtype=dt, device=dev)            # prod over holes of (1 - air fill)
    gkx = torch.zeros_like(keep)
    gky = torch.zeros_like(keep)
    pos_d, sx_d, sy_d = (t.detach().cpu().numpy() for t in (pos, sx, sy))
    margin = (margin_cells + 1) * dx
    for i in range(pos.shape[0]):
        px, py = 0.5 * sx_d[i] + margin, 0.5 * sy_d[i] + margin            # patch half-sizes
        ix0 = max(0, int(math.floor((pos_d[i] - px - grid.x0) / dx)))
        ix1 = min(grid.Nx, int(math.ceil((pos_d[i] + px - grid.x0) / dx)) + 1)
        iy0 = max(0, int(math.floor((-py - grid.y0) / dy)))
        iy1 = min(grid.Ny, int(math.ceil((py - grid.y0) / dy)) + 1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        ax, ay = 0.5 * sx[i], 0.5 * sy[i]
        X = (grid.xg[ix0:ix1, None] - pos[i]) / ax
        Y = grid.yg[None, iy0:iy1] / ay
        r = torch.sqrt(X * X + Y * Y + 1e-24)
        grx, gry = X / (r * ax), Y / (r * ay)                                # grad r
        gn = torch.sqrt(grx * grx + gry * gry + 1e-24)
        nx, ny = grx / gn, gry / gn                                          # outward normal (into the dielectric)
        d = (r - 1.0) / gn                                                   # signed distance, > 0 in the dielectric
        h = nx.abs() * hx + ny.abs() * hy
        a, da = _ramp(d, h)                                                  # dielectric (non-hole) fill
        k_old = keep[ix0:ix1, iy0:iy1].clone()
        gx_old, gy_old = gkx[ix0:ix1, iy0:iy1].clone(), gky[ix0:ix1, iy0:iy1].clone()
        keep[ix0:ix1, iy0:iy1] = k_old * a
        gkx[ix0:ix1, iy0:iy1] = gx_old * a + k_old * da * nx
        gky[ix0:ix1, iy0:iy1] = gy_old * a + k_old * da * ny
    # beam edge: f = w(x)/2 - bias - |y|
    wh = layout['w_half_x'].to(dtype=dt, device=dev) - bias                  # (Nx,)
    wp = (layout_fn(grid.xg + fd_um)['w_half_x'] - layout_fn(grid.xg - fd_um)['w_half_x']).to(dtype=dt) / (2 * fd_um)
    fb = wh[:, None] - grid.yg.abs()[None, :]
    gbx, gby = wp[:, None].expand_as(fb), -torch.ones_like(fb)               # quarter domain: y >= 0
    gbn = torch.sqrt(gbx * gbx + gby * gby + 1e-24)
    nbx, nby = gbx / gbn, gby / gbn
    b, db = _ramp(fb / gbn, nbx.abs() * hx + nby.abs() * hy)
    fill = b * keep
    return fill, b * gkx + keep * db * nbx, b * gky + keep * db * nby


def planar_fill_subpixel(layout, layout_fn, grid: Grid, width, edge_bias_um=0.0, margin_cells=3, ss=3):
    """``_planar_fill_once`` averaged over ss x ss sub-cells (ramps of the sub-cell size at the sub-cell centres):
    the planar-ramp fill of a cell cut by a curved wall errs at second order in the curvature times the cell size
    (the hole area of the seed is 3% too large on the 32-nm mesh with one ramp per cell); ss = 3 cuts that ninefold.
    Returns the fill and its gradient, (Nx, Ny) each."""
    offs = [((k + 0.5) / ss - 0.5) for k in range(ss)]
    f = gx = gy = 0.0
    for ox in offs:
        for oy in offs:
            g = _shifted(grid, ox * grid.dx, oy * grid.dy)
            fk, gxk, gyk = _planar_fill_once(layout_fn(g.xg), layout_fn, g, width, edge_bias_um=edge_bias_um,
                                             margin_cells=margin_cells, hx=grid.dx / ss, hy=grid.dy / ss)
            f, gx, gy = f + fk, gx + gxk, gy + gyk
    n = float(ss * ss)
    return f / n, gx / n, gy / n


def inv_eps_subpixel(layout_fn, grid: Grid, width, thickness, edge_bias_um=0.0, w_e_factor=0.7, eps_air=1.0,
                     eps_sin=3.9897, margin_cells=3):
    """Inverse permittivity of each E component at its own Yee point, with anisotropic sub-pixel averaging.

    On the quarter grid (cell centres xg, yg, zg; y = 0 electric wall on the lower y edge; z labels on the E_x/E_y
    nodes) the components sit at
        E_x: (xg,        yg - dy/2, zg),  E_y: (xg - dx/2, yg,        zg),  E_z: (xg - dx/2, yg - dy/2, zg + dz/2).
    The cell around each of them has the fill f = f_plane(x, y) f_slab(z) (one-cell planar ramps across every
    interface, ``planar_fill_subpixel``; f_slab = clamp(1/2 + (t/2 - |z|)/dz, 0, 1)) and the interface normal
    n = grad f / |grad f|, which give the diagonal of the averaged inverse permittivity tensor (Kottke, Farjadpour and
    Johnson, Phys. Rev. E 77, 036611 (2008)):
        1/eps_c = n_c^2 <1/eps> + (1 - n_c^2) / <eps>,   <eps> = eps_a + (eps_s - eps_a) f,
        <1/eps> = 1/eps_a + (1/eps_s - 1/eps_a) f.
    The field normal to an interface sees the harmonic mean, the tangential fields the arithmetic one; with one-cell
    fill fractions the discretization error is second order (the sigmoid-edge arithmetic average of ``rasterize`` is
    first order, and its edge spans about three cells). Cells away from interfaces get 1/eps exactly.

    Args:
        layout_fn: callable xg -> layout (the geometry's layout on the given x samples; beam widths are per column).
        grid (Grid): the quarter grid. w_e_factor: unused (kept for the signature of ``rasterize``).

    Returns:
        torch.Tensor: (3, Nx, Ny, Nz), differentiable in the layout.
    """
    dx, dy, dz = grid.dx, grid.dy, grid.dz
    half_t = float(thickness) / 2.0
    out = []
    for c, (sx, sy, sz) in enumerate(((0.0, -0.5 * dy, 0.0), (-0.5 * dx, 0.0, 0.0), (-0.5 * dx, -0.5 * dy, 0.5 * dz))):
        g = _shifted(grid, sx, sy)
        f2, g2x, g2y = planar_fill_subpixel(layout_fn(g.xg), layout_fn, g, width, edge_bias_um=edge_bias_um,
                                            margin_cells=margin_cells)
        z = grid.zg + sz
        fz, dfz = _ramp(half_t - torch.abs(z), torch.full_like(z, dz))
        gz = -torch.sign(z) * dfz
        f = f2[:, :, None] * fz[None, None, :]
        gx = g2x[:, :, None] * fz[None, None, :]
        gy = g2y[:, :, None] * fz[None, None, :]
        gzz = f2[:, :, None] * gz[None, None, :]
        g_c = (gx, gy, gzz)[c]
        n2 = g_c * g_c / (gx * gx + gy * gy + gzz * gzz + 1e-30)
        eps_mean = eps_air + (eps_sin - eps_air) * f
        inv_mean = 1.0 / eps_air + (1.0 / eps_sin - 1.0 / eps_air) * f
        out.append(n2 * inv_mean + (1.0 - n2) / eps_mean)
    return torch.stack(out, dim=0)


def rasterize(layout, grid: Grid, width, thickness, edge_bias_um=0.0, w_e_factor=0.7, eps_air=1.0,
              eps_sin=3.9897, margin_cells=3):
    """Permittivity (Nx, Ny, Nz) of the slab: the in-plane fill extruded over the thickness with a sigmoid edge."""
    w_z = w_e_factor * grid.dz
    diel2d = planar_fill(layout, grid, width, edge_bias_um=edge_bias_um, w_e_factor=w_e_factor,
                         margin_cells=margin_cells)
    slab = torch.sigmoid((float(thickness) / 2.0 - torch.abs(grid.zg)) / w_z)       # (Nz,)
    density = diel2d[:, :, None] * slab[None, None, :]                                # (Nx,Ny,Nz)
    return eps_air + (eps_sin - eps_air) * density
