"""Designs and hand-tuned baselines with random disorder (CPU) -> dis.json (Supplement 1, Section S9).

Runs v7_dis_<device>_s<seed> (scripts/modal_app.py): every hole centre and semi-axis of the device moves by an
independent normal error of 1 nm rms (CavityGeometry.set_jitter; the full axes by 2 nm rms), and the disordered
structure is simulated once at its own resonance, like the etch-bias corners (ideal re-tuning onto the D2 line). Each
run's v5 dump is scored at all six targets with the objective of the runs (sens.score), next to the device without
disorder.
    python disorder.py      # -> dis.json
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import registry  # noqa: E402
from sens import score  # noqa: E402

RUN = re.compile(r'^v7_dis_(?P<dev>[A-F]|k\d+)_s(?P<seed>\d+)$')
RD = re.compile(r'^\[ringdown/fdtdx\] it0: .* f_res=([0-9.]+) Q=([0-9.]+)')   # the resonance of the scored evaluation


def main():
    res = {}
    for p in sorted(registry.RUNS.glob('v7_dis_*/v5_it000.pt')):
        m = RUN.match(p.parent.name)
        if m is None:
            continue
        dev, seed = m['dev'], m['seed']
        d = registry.tload(p)
        a = d['aux']
        r = score(d)
        rd = next(m for m in map(RD.match, (p.parent / 'campaign.log').read_text().splitlines()) if m)
        r.update(Q=a['Q'], beta=a['beta'], f_res_THz=float(rd.group(1)),
                 sigma_nm=json.loads((p.parent / 'disorder.json').read_text())['sigma_nm']
                 if (p.parent / 'disorder.json').exists() else None)
        res.setdefault(dev, {'nominal': score(registry.dump(dev)), 'seeds': {}})['seeds'][seed] = r
        print(dev, seed, {k: r[k] for k in ('V0.99', 'V0.95', 'R10000', 'Q', 'beta')}, flush=True)
    (HERE / 'dis.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
