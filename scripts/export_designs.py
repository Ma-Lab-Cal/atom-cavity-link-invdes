"""Design files from the optimizer checkpoints in designs/checkpoints/:

    designs/<name>.json      theta (bit-exact; ``python -m atomcavity.optimize --init designs/<name>.json``), the hole
                             table, the beam outline, the fabrication audit and where the design comes from
    designs/gds/<name>.gds   the SiN beam with its holes (layer 1, datatype 0; um, x = 0 at the trap, y = 0 on the
                             beam axis), from 1.5 um before the first hole to 0.5 um after the last (the simulated span)

    python scripts/export_designs.py        # the GDS files need gdstk (pip install gdstk)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from atomcavity.analysis import design_layout, fab_audit  # noqa: E402
from atomcavity.constants import N_SIN, THICKNESS_UM, WIDTH_UM  # noqa: E402
from atomcavity.geometry import CavityGeometry, parse_cells  # noqa: E402

DES = ROOT / 'designs'
FEEDER_UM, BACK_UM, STEP_UM = 1.5, 0.5, 0.005
# the domain shift of each first kept cell (the runs' campaign logs: x_shift)
X_SHIFT = {4: -3.2320, 5: -3.3920, 6: -3.5520, 7: -3.7440, 8: -3.9040, 9: -4.0640, 10: -4.2240, 11: -4.3840,
           12: -4.5440, 13: -4.7040, 14: -4.8640, 15: -5.0240}
_V = lambda v: dict(kind='visibility threshold', value=v)
_R = lambda r: dict(kind='pair rate (s^-1)', value=r)
# name: (first kept cell, run (Modal job), iteration, start, target, description)
DESIGNS = {
    'A': (12, 'v7_handstart99_k12', 172, 'hand_n8', _V(0.99), 'design A: highest pair rate at Vbar >= 0.99'),
    'B': (9, 'v7_handstart97_k9', 167, 'hand_n5', _V(0.97), 'design B: highest pair rate at Vbar >= 0.97'),
    'C': (8, 'v7_handstart95_k8', 195, 'hand_n4', _V(0.95), 'design C: highest pair rate at Vbar >= 0.95'),
    'D': (12, 'v7_handstart_r10k_k12', 201, 'hand_n8', _R(1e4), 'design D: highest visibility at 1e4 pairs/s'),
    'E': (9, 'v7_handstart_r50k_k9', 201, 'hand_n5', _R(5e4), 'design E: highest visibility at 5e4 pairs/s'),
    'F': (7, 'v7_handstart_r100k_k7', 119, 'hand_n3', _R(1e5), 'design F: highest visibility at 1e5 pairs/s'),
    **{f'hand_n{n}': (n + 4, f'v7_hand_k{n + 4}', 0, 'uncut', None,
                      f'hand-tuned cavity: the uncut cavity with its first {n} mirror period{"s" if n > 1 else ""} '
                      f'on the waveguide side removed (cells {n + 4}-69 kept), re-pinned onto D2')
       for n in range(1, 12)},
    'uncut': (4, 'v7_gds120_v95_mfs80_dftwq_32_15', 0, None, None,
              'the uncut conventional cavity (66 periods, cells 4-69), re-pinned onto D2 on the 32/15-nm mesh'),
    **{f'{n}_from_uncut': (4, f'v7_gds120_{tag}_mfs80_dftwq_32_15', it, 'uncut', t,
                           f"design {n}' (Supplement 1, Section S8): the optimization of design {n} started from the "
                           f'uncut cavity')
       for n, tag, it, t in (('A', 'v99', 60, _V(0.99)), ('B', 'v97', 186, _V(0.97)), ('C', 'v95', 190, _V(0.95)),
                             ('D', 'r10k', 47, _R(1e4)), ('E', 'r50k', 186, _R(5e4)), ('F', 'r100k', 149, _R(1e5)))},
}


def export(name, gds):
    k, run, it, start, target, desc = DESIGNS[name]
    ck = torch.load(DES / 'checkpoints' / f'{name}.pt', map_location='cpu', weights_only=False)
    assert int(ck['iter']) == it, (name, ck['iter'], it)
    th = ck['theta']
    keep, xs, cx = parse_cells(f'{k}-69'), X_SHIFT[k], float(ck['atom_cx_eval'])
    geo = CavityGeometry('cpu', torch.float64, keep=keep, x_shift_um=xs)
    lo, hi = geo.hole_extent({a: v.double() for a, v in th.items()})
    xg = torch.arange(lo - FEEDER_UM, hi + BACK_UM + 0.5 * STEP_UM, STEP_UM, dtype=torch.float64)
    lay = design_layout(th, keep, xs, cx, xg=xg)
    rnd = lambda v, d: [round(float(x), d) for x in v]
    out = dict(name=name, description=desc, run=run, iteration=it, start=start, target=target,
               keep_cells=f'{k}-69', x_shift_um=xs, atom_cx_um=cx,
               frame='x in um from the trap (atom) along the beam, the feeder waveguide at -x; y across the beam',
               dtype=str(next(iter(th.values())).dtype).replace('torch.', ''),
               theta={a: [float(x) for x in v.reshape(-1)] for a, v in th.items()},
               slab=dict(material='SiN', index=N_SIN, thickness_nm=THICKNESS_UM * 1e3, nominal_width_nm=WIDTH_UM * 1e3),
               holes=[dict(cell=c, x_um=round(p, 6), sx_nm=round(a, 4), sy_nm=round(b, 4))
                      for c, p, a, b in zip(lay['cells'], lay['pos'], lay['sx'], lay['sy'])],
               beam=dict(x_um=rnd(lay['x'], 6), half_width_nm=rnd(lay['w_half_nm'], 4)),
               fab={a: float(b) for a, b in fab_audit(th, keep, xs).items()})
    (DES / f'{name}.json').write_text(json.dumps(out, indent=1) + '\n')
    if gds is not None:
        x, w = np.array(lay['x']), np.array(lay['w_half_nm']) * 1e-3
        beam = gds.Polygon(np.concatenate([np.column_stack([x, w]), np.column_stack([x[::-1], -w[::-1]])]))
        holes = [gds.ellipse((p, 0.0), (0.5e-3 * a, 0.5e-3 * b), tolerance=1e-4)
                 for p, a, b in zip(lay['pos'], lay['sx'], lay['sy'])]
        cell = gds.Cell(name)
        cell.add(*gds.boolean(beam, holes, 'not', precision=1e-4, layer=1, datatype=0))
        lib = gds.Library(unit=1e-6, precision=1e-10)
        lib.add(cell)
        lib.write_gds(str(DES / 'gds' / f'{name}.gds'), max_points=8190)
    f = out['fab']
    print(f"{name:14s} {run} it{it:03d}: {len(out['holes'])} holes, smallest axis {min(f['min_sx'], f['min_sy']):.1f} nm, "
          f"gap {f['min_gap']:.1f} nm, rail {f['rail']:.1f} nm")


def main():
    try:
        import gdstk
    except ImportError:
        gdstk = None
        print('gdstk not installed: JSON files only')
    (DES / 'gds').mkdir(exist_ok=True)
    for name in DESIGNS:
        export(name, gdstk)


if __name__ == '__main__':
    main()
