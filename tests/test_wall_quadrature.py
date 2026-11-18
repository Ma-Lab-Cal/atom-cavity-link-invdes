"""The flux operators' mirror-wall quadrature (``CavityQED.wall_quad``) on an analytic field (CPU).

The co-located phasor samples of the quarter domain sit at y_j = j dy (row 0 on the y = 0 electric wall) and
z_k = (k + 1) dz (the z = 0 magnetic wall one cell below col 0). The reference is the same field on the full symmetric
sample grid (which also holds the z = 0 samples the quarter does not store) with plain central differences and unit
weights, divided by 4.
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atomcavity.cavity_qed import CavityQED
from atomcavity.modes import curl_H_from_E

DX, DY, DZ = 0.032, 0.032, 0.015
F = 1.2816                                    # 1/um
NX, NY, NZ, NPML = 30, 46, 90, 6


def _field(X, Y, Z, wy=1.0, wz=0.8, p=4.0, q=7.0, alpha=6.0, gam=3.0):
    """The quarter domain's parities (E_x, E_z odd across y = 0; E_z odd across z = 0), outgoing in -x and outward."""
    env = np.exp(-(Y / wy) ** 2 - (Z / wz) ** 2 - 1j * 2 * np.pi * F * 2.07 * X + gam * X
                 + 1j * alpha * (Y ** 2 + Z ** 2))
    return torch.as_tensor(np.stack([0.2j * np.sin(p * Y) * np.cos(q * Z) * env,
                                     (np.cos(p * Y) * np.cos(q * Z) + 0.1 * Z ** 2) * env,
                                     0.3 * np.sin(p * Y) * np.sin(q * Z) * env]), dtype=torch.complex128)


def _poynting(E, H):
    return (0.5 * (E[1] * H[2].conj() - E[2] * H[1].conj()).real,
            0.5 * (E[2] * H[0].conj() - E[0] * H[2].conj()).real,
            0.5 * (E[0] * H[1].conj() - E[1] * H[0].conj()).real)


def _obj(wall_quad):
    g = SimpleNamespace(Nx=NX, Ny=NY, Nz=NZ, dx=DX, dy=DY, dz=DZ)
    obj = CavityQED(g, NPML, [F], 0, torch.zeros(3, NY, NZ, dtype=torch.complex128), NPML + 2, (0, 2, 0, 2, 0, 2),
                    (0, 0, 0), device='cpu', dtype=torch.float64)
    obj.wall_quad = wall_quad
    return obj


def _quarter_field():
    X, Y, Z = np.meshgrid(np.arange(NX) * DX, np.arange(NY) * DY, (np.arange(NZ) + 1) * DZ, indexing='ij')
    return _field(X, Y, Z)


def _reference_faces(i0, i1, j1, k1):
    """Outward flux through the four faces of the box (x_lo, x_hi, y_hi, z_hi) from the full grid, / 4."""
    X, Y, Z = np.meshgrid(np.arange(NX) * DX, np.arange(-(NY - 1), NY) * DY, np.arange(-NZ, NZ + 1) * DZ,
                          indexing='ij')
    Ef = _field(X, Y, Z)
    Sx, Sy, Sz = _poynting(Ef, curl_H_from_E(Ef, DX, DY, DZ, 2 * np.pi * F))
    jc, kc = NY - 1, NZ                                                   # y = 0, z = 0
    js, ks = slice(jc - (j1 - 1), jc + j1), slice(kc - k1, kc + k1 + 1)   # the quarter's z_hi face is z = k1 dz
    return np.array([float(-Sx[i0, js, ks].sum()) * DY * DZ, float(Sx[i1 - 1, js, ks].sum()) * DY * DZ,
                     float(Sy[i0:i1, jc + j1 - 1, ks].sum() - Sy[i0:i1, jc - j1 + 1, ks].sum()) * DX * DZ,
                     float(Sz[i0:i1, js, kc + k1].sum() - Sz[i0:i1, js, kc - k1].sum()) * DX * DY]) / 4


def _quarter_faces(obj, E):
    i0, i1, j0, j1, k0, k1 = obj.fi
    Sx, Sy, Sz = _poynting(E, curl_H_from_E(E, DX, DY, DZ, 2 * np.pi * F, walls=obj.wall_quad))
    wy, wz = obj.face_weights()
    W = wy[:, None] * wz[None, :]
    return np.array([float(-(Sx[i0, j0:j1, k0:k1] * W).sum()) * DY * DZ,
                     float((Sx[i1 - 1, j0:j1, k0:k1] * W).sum()) * DY * DZ,
                     float((Sy[i0:i1, j1 - 1, k0:k1] * wz).sum()) * DX * DZ,
                     float((Sz[i0:i1, j0:j1, k1 - 1] * wy).sum()) * DX * DY])


def test_earlier_curl_unchanged():
    E = torch.randn(3, 8, 9, 10, dtype=torch.complex128)
    r = lambda f, s, a: torch.roll(f, shifts=s, dims=a)                                       # noqa: E731
    d = [lambda f: (r(f, -1, 0) - r(f, 1, 0)) / (2 * DX), lambda f: (r(f, -1, 1) - r(f, 1, 1)) / (2 * DY),
         lambda f: (r(f, -1, 2) - r(f, 1, 2)) / (2 * DZ)]
    ref = torch.stack([d[1](E[2]) - d[2](E[1]), d[2](E[0]) - d[0](E[2]), d[0](E[1]) - d[1](E[0])]) / (1j * 3.0)
    assert torch.equal(curl_H_from_E(E, DX, DY, DZ, 3.0), ref)


def test_face_weights():
    wy, wz = _obj(False).face_weights()
    assert bool((wy == 1).all() and (wz == 1).all())
    wy, wz = _obj(True).face_weights()
    assert float(wy[0]) == 0.5 and bool((wy[1:] == 1).all())
    assert [float(v) for v in wz[:4]] == [1.75, 0.7, 1.05, 1.0]
    z = (np.arange(len(wz)) + 1.0) * DZ      # the z rule = the trapezoid with the unstored wall node z = 0, for the
    for p in (0, 1, 2):                      # even polynomials its wall value (the even quartic) is exact for
        f = z ** (2 * p)
        f0 = 1.0 if p == 0 else 0.0
        assert float((wz * torch.as_tensor(f)).sum()) == pytest.approx(0.5 * f0 + f.sum(), rel=1e-12)


def test_quarter_faces_match_the_full_domain():
    i0, i1, _, j1, _, k1 = _obj(True).fi
    ref = _reference_faces(i0, i1, j1, k1)
    E = _quarter_field()
    new = _quarter_faces(_obj(True), E)
    old = _quarter_faces(_obj(False), E)
    assert np.all(np.abs(new / ref - 1) < 1e-6), new / ref - 1
    assert np.all(np.abs(old / ref - 1) > 1e-3), old / ref - 1          # the earlier operator's wall error
    # kappa_tot_raw carries the same faces
    obj = _obj(True)
    P = float(obj.kappa_tot_raw(E[None], torch.ones(1, dtype=torch.float64), torch.ones(1, dtype=torch.float64)))
    assert P == pytest.approx(new.sum(), rel=1e-12)


def test_port_power_split_with_walls():
    obj = _obj(True)
    E = _quarter_field()
    i0, _, j0, j1, k0, k1 = obj.fi
    Ek = E[:, i0 - 1:i0 + 2]
    H = curl_H_from_E(Ek, DX, DY, DZ, 2 * np.pi * F, walls=True)
    mE = torch.stack([Ek[1, 1, j0:j1, k0:k1], Ek[2, 1, j0:j1, k0:k1]])
    mH = torch.stack([H[1, 1, j0:j1, k0:k1], H[2, 1, j0:j1, k0:k1]])
    pm = {'freqs_sim': [F], 'window': (j0, j1, k0, k1), 'shape': (NY, NZ), 'd_um': (DX, DY, DZ),
          'E': [mE], 'H': [mH], 'P': [_quarter_faces(obj, E)[0]], 'c': None, 'wall_quad': True}
    with pytest.raises(ValueError):
        _obj(False).set_port_mode(pm)
    obj.set_port_mode(pm)
    P_g, P_x = obj.port_power(E[None])
    assert float(P_x) == pytest.approx(_quarter_faces(obj, E)[0], rel=1e-12)
    assert float(P_g / P_x) == pytest.approx(1.0, abs=1e-12)            # the field is its own mode
    rad = 0.3 * torch.randn(3, NX, NY, NZ, dtype=torch.complex128, generator=torch.Generator().manual_seed(1))
    P_g2, P_x2 = obj.port_power((E + rad)[None])
    Er = (E + rad)[:, i0 - 1:i0 + 2]
    Hr = curl_H_from_E(Er, DX, DY, DZ, 2 * np.pi * F, walls=True)
    wy, wz = obj.face_weights()                                          # exact split: P_x = P_g + B(rest, rest)
    W = wy[:, None] * wz[None, :] * DY * DZ
    form = lambda Fy, Fz, Gy, Gz, my, mz, hy, hz: -0.25 * (W * ((Fy * hz.conj() - Fz * hy.conj())   # noqa: E731
                                                                + (my.conj() * Gz - mz.conj() * Gy))).sum()
    Fv = (Er[1, 1, j0:j1, k0:k1], Er[2, 1, j0:j1, k0:k1], Hr[1, 1, j0:j1, k0:k1], Hr[2, 1, j0:j1, k0:k1])
    mv = (mE[0], mE[1], mH[0], mH[1])
    a = form(*Fv, *mv) / form(*mv, *mv)
    rest = tuple(f - a * m for f, m in zip(Fv, mv))
    assert float(P_x2) == pytest.approx(float(P_g2) + float(form(*rest, *rest).real), rel=1e-10)
