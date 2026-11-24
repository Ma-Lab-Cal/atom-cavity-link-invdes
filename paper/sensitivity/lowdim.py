"""Six global parameters against the full design (CPU) -> lowdim.json (Supplement 1, Section S4).

Run v7_lowdim99_k12 (scripts/modal_app.py, optimize.py --lowdim) optimizes only the global parameters of
src/atomcavity/lowdim.py about A's hand-tuned start (n = 8), with A's objective (V >= 0.99) and optimizer, until the
plateau test stops it. Its start and its best iterate are scored like the devices (sens.score) and set against A:
the rate at the threshold, the share of A's gain, Q, beta, <C>, sigma_C / <C>, the spread per axis, and the vertical
decay length of C (sens.axes_split).
    python lowdim.py      # -> lowdim.json
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import registry  # noqa: E402
from sens import axes_split, score  # noqa: E402

RUN = registry.RUNS / 'v7_lowdim99_k12'
KEY = 'V0.99'


def row(d):
    r, a = score(d), d['aux']
    return dict(R_k=r[KEY], Q=a['Q'], beta=a['beta'], C_mean=r['C_mean'], sigma_r=r['sigma_r'], axes=axes_split(d))


def main():
    log = (RUN / 'campaign.log').read_text()
    best = int(re.findall(r'===== DONE\s+best R=[0-9.]+k/s @ iter (\d+)', log)[-1])
    par = re.findall(r'\[lowdim\] (.*)', log)[-1]
    out = {'start': row(registry.tload(RUN / 'v5_it000.pt')), 'best': row(registry.tload(RUN / f'v5_it{best:03d}.pt')),
           'A': row(registry.dump('A')), 'best_iter': best, 'params': par}
    r0, r1, ra = (out[k]['R_k'] for k in ('start', 'best', 'A'))
    out['gain'], out['gain_A'], out['share_of_A'] = r1 / r0 - 1, ra / r0 - 1, (r1 - r0) / (ra - r0)
    for k in ('start', 'best', 'A'):
        x = out[k]
        print(f"{k:5s} R {x['R_k']:.2f}k  Q {x['Q']:.0f}  beta {x['beta']:.4f}  <C> {x['C_mean']:.3f}  "
              f"sigma_C/<C> {x['sigma_r']:.3f}  z {x['axes']['z']:.3f}  decay {x['axes']['decay_nm']:.1f} nm")
    print(f"low-dim gain {out['gain']:+.1%} at iter {best} ({par}); A {out['gain_A']:+.1%}; "
          f"share of A's gain {out['share_of_A']:.0%}")
    (HERE / 'lowdim.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
