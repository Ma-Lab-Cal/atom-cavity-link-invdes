"""The fixed-rate runs (designs D-F and D'-F') over their accepted iterates, re-scored at the paper's waveguide-to-fiber
efficiency registry.ETA_FIB -> traces.json (CPU; Figs. 3b and S3).

The runs used eta_fib = registry.RUN_ETA_FIB. A pair rate scales as eta_fib^2 at a fixed window and the visibility does
not depend on it, so the max-rate runs' logged rates only scale (hs.py), but the visibility at a fixed rate R0 is the
visibility at a different window: each accepted iterate is re-scored from its objective-input dump
(data/runs/<run>/v5_it*.pt, release asset trace_inputs.tar: python scripts/fetch_data.py --only traces).

    python traces.py
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'rule'))
from hs import ACCEPTED, traj  # noqa: E402
from registry import DES, RUNS, UNCUT, tload  # noqa: E402
from rule import o  # noqa: E402

HERE = Path(__file__).resolve().parent


def rescore(run, R0):
    rows, _ = traj('R', RUNS / run / 'campaign.log')
    out = []
    o.P['R_floor'], o.P['V_target'] = R0, 0.99
    for r in rows:
        assert r['event'] in ACCEPTED
        d = tload(RUNS / run / f"v5_it{r['it']:03d}.pt")
        with torch.no_grad():
            _, R, a = o(torch.as_tensor(d['C']), d['coords'], d['beta'], d['kappa'], d['pos'], d['w'])
        out.append(dict(it=r['it'], V=float(a['V_at_Tw']), R=float(R) / 1e3, feasible=bool(a['feasible'])))
    o.P['R_floor'] = None
    return out


def main():
    res = {}
    for name, (run, _, (kind, R0), _, _) in DES.items():
        if kind == 'R':
            for r in (run, UNCUT[name]):
                res[r] = rescore(r, R0)
                print(f"{name} {r}: {len(res[r])} iterates, last it{res[r][-1]['it']:03d} V {res[r][-1]['V']:.5f}")
    (HERE / 'traces.json').write_text(json.dumps(res))
    print('wrote', HERE / 'traces.json')


if __name__ == '__main__':
    main()
