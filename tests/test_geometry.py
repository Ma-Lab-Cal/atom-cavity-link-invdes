"""Parametrization, rasterizer and fabrication penalties (CPU). Reference values were computed with the code that
produced the paper (identical to this package to the last bit on the same machine)."""
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from atomcavity.constants import DEFAULT_PENALTY_CFG, EPS_SIN, THICKNESS_UM, WIDTH_UM
from atomcavity.fab import total_penalty
from atomcavity.geometry import CavityGeometry, parse_cells
from atomcavity.optimize import copy_theta_, load_theta
from atomcavity.raster import Grid, cell_centers, rasterize
from atomcavity.seed import load_seed

ROOT = Path(__file__).resolve().parents[1]
DESIGNS = ROOT / 'designs'
A = DESIGNS / 'A.json'
X_SHIFT = -3.232
# the paper's minimum feature (--min_feature_nm 80)
CFG80 = dataclasses.replace(DEFAULT_PENALTY_CFG, **{k: dataclasses.replace(getattr(DEFAULT_PENALTY_CFG, k),
                                                                             threshold_um=0.080)
                                                     for k in ('hole_axis', 'x_gap', 'rail')})


def _frame(src):
    """(kept cells, x shift) of a design file; the seed: all cells 4-69."""
    if src == 'seed':
        return '4-69', X_SHIFT
    d = json.loads(Path(src).read_text())
    return d['keep_cells'], d['x_shift_um']


def _design(src, dtype=torch.float32):
    keep, x_shift = _frame(src)
    geo = CavityGeometry('cpu', dtype, keep=parse_cells(keep), x_shift_um=x_shift)
    theta = geo.init_theta(requires_grad=False)
    copy_theta_(theta, load_theta(src))
    return geo, theta


def _paper_grid(dtype=torch.float32):
    xg, _ = cell_centers(24.032, 0.032)
    yg, ny = cell_centers(2.0, 0.032)
    zg, nz = cell_centers(1.8, 0.015)
    return Grid(xg, yg[ny // 2:], zg[nz // 2:], 0.032, 0.032, 0.015, dtype=dtype)


def test_parse_cells():
    assert parse_cells('4-6,9') == [4, 5, 6, 9]


def test_init_theta_is_the_seed():
    geo = CavityGeometry('cpu', torch.float64)
    phys = geo.to_physical_full(geo.init_theta(requires_grad=False))
    seed = load_seed()
    for k in ('a', 'sx', 'sy'):
        np.testing.assert_allclose(phys[k].numpy(), seed[k], rtol=0, atol=1e-9)
    assert seed['removed_cells'] == [0, 1, 2, 3]


def test_device_cells_and_frame():
    geo, theta = _design('seed')
    assert geo.keep == list(range(4, 70))
    with torch.no_grad():
        pos = geo.positions(geo.to_physical(theta)['a'])
    j = geo.keep.index(25)
    assert abs(0.5 * float(pos[j] + pos[j + 1]) - X_SHIFT) < 1e-6       # defect midpoint at x_shift


@pytest.mark.parametrize('src, cfg, L_fab, eps_sum, eps_sq', [
    ('seed', None, 0.004916239995509386, 1457589.8132371902, 1641344.1609438506),
    (DESIGNS / 'hand_n8.json', CFG80, 1.7374951255533233e-07, 1459451.2918964624, 1651792.5167748898),
    (A, CFG80, 0.011108330450952053, 1465612.0465316772, 1682238.0903760823),
])
def test_reference_values(src, cfg, L_fab, eps_sum, eps_sq):
    geo, theta = _design(src)
    layout, width_fn = geo.fab_layout(theta)
    L, parts = total_penalty(layout, width_fn, cfg)
    assert float(L) == pytest.approx(L_fab, rel=1e-6)
    grid = _paper_grid()
    eps = rasterize(geo.layout(theta, grid.xg), grid, WIDTH_UM, THICKNESS_UM, eps_sin=EPS_SIN)
    assert tuple(eps.shape) == (751, 31, 60)
    assert float(eps.min()) >= 1.0 - 1e-6 and float(eps.max()) <= EPS_SIN + 1e-6
    assert float(eps.double().sum()) == pytest.approx(eps_sum, rel=1e-6)
    assert float(eps.double().pow(2).sum()) == pytest.approx(eps_sq, rel=1e-6)


def test_edge_bias_removes_material():
    geo, theta = _design('seed')
    grid = _paper_grid()
    lay = geo.layout(theta, grid.xg)
    s = [float(rasterize(lay, grid, WIDTH_UM, THICKNESS_UM, edge_bias_um=b, eps_sin=EPS_SIN).sum()) for b in
         (-0.002, 0.0, 0.002)]
    assert s[0] > s[1] > s[2]


@pytest.mark.parametrize('name, L_fab', [('A', 0.011108330450952053), ('B', 0.010914831422269344),
                                         ('C', 0.009550238028168678), ('D', 0.007630002684891224),
                                         ('E', 0.013920030556619167), ('F', 0.01727561093866825)])
def test_designs_load_bit_exact(name, L_fab):
    """designs/<name>.json holds the checkpoint's theta to the bit, and its 80-nm penalty is the logged one."""
    d = json.loads((DESIGNS / f'{name}.json').read_text())
    ck = torch.load(DESIGNS / 'checkpoints' / f'{name}.pt', map_location='cpu', weights_only=False)
    assert d['iteration'] == int(ck['iter'])
    for k, v in ck['theta'].items():
        assert torch.equal(torch.tensor(d['theta'][k], dtype=v.dtype), v.cpu()), k
    geo, theta = _design(DESIGNS / f'{name}.json')
    assert float(total_penalty(*geo.fab_layout(theta), CFG80)[0]) == pytest.approx(L_fab, rel=1e-6)
    assert min(d['fab'][k] for k in ('min_sx', 'min_sy', 'min_gap', 'rail')) >= 80.0
    assert len(d['holes']) == len(parse_cells(d['keep_cells']))


def test_gradients_flow_to_every_parameter():
    geo, theta = _design(A)
    for v in theta.values():
        v.requires_grad_(True)
    grid = _paper_grid()
    eps = rasterize(geo.layout(theta, grid.xg), grid, WIDTH_UM, THICKNESS_UM, eps_sin=EPS_SIN)
    layout, width_fn = geo.fab_layout(theta)
    (eps[:, :, :12].sum() * 1e-3 + total_penalty(layout, width_fn)[0]).backward()
    kept = torch.zeros(86, dtype=torch.bool)
    kept[geo.keep] = True
    for k in ('a', 'sx', 'sy'):
        assert torch.isfinite(theta[k].grad).all() and (theta[k].grad[kept] != 0).any(), k
    assert (theta['wf'].grad != 0).any()


def test_conformal_rescale_scales_lattice_and_holes():
    geo, theta = _design('seed', torch.float64)
    before = {k: v.clone() for k, v in geo.to_physical_full(theta).items()}
    geo.conformal_rescale_(theta, 0.99)
    after = geo.to_physical_full(theta)
    for k in ('a', 'sx', 'sy'):
        np.testing.assert_allclose(after[k][4:70].numpy(), 0.99 * before[k][4:70].numpy(), rtol=1e-9)
    np.testing.assert_allclose(after['w'].numpy(), before['w'].numpy(), rtol=0)
