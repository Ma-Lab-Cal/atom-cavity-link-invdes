"""Download the files that are too large for git, from the repository's release `data-v1`:

    coinc_pairs_tp120_gate3sigma_field_cav.npz  (416 MB)  -> src/atomcavity/data/
        the objective's two-node coincidence table (scripts/tables/coinc_table.py makes it, ~3 h on 26 cores)
    objective_inputs.tar                        (474 MB)  -> data/runs/<run>/v5_it*.pt
        the objective inputs of every evaluated design (optimize.py --dump_v5): what paper/ re-scores
    trace_inputs.tar                            (853 MB)  -> data/runs/<run>/v5_it*.pt
        the objective inputs of every accepted iterate of the fixed-rate runs (D-F, D'-F'): what paper/traces.py
        re-scores
    phase_inputs.tar                            (147 MB)  -> data/runs/v7_phase_*/v5_it000.pt
        the objective inputs of A-F and their baselines with the complex sigma+ coupling (--dump_gsig): what
        paper/sensitivity/bk_motion.py moves the atoms in

    python scripts/fetch_data.py [--only table | dumps | traces | phase]

Each file is checked against its SHA-256. Without network access to the release, `gh release download data-v1 --repo
Ma-Lab-Cal/atom-cavity-link-invdes` (GitHub CLI) gets the same files.
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO, TAG = 'Ma-Lab-Cal/atom-cavity-link-invdes', 'data-v1'
ASSETS = {
    'table': ('coinc_pairs_tp120_gate3sigma_field_cav.npz',
              'a6fe2f19fde92621ccf53cbbe8f23f0c277450758b46d7bdefcd578008bdc359'),
    'dumps': ('objective_inputs.tar', '0fd4fe8c6b3ce615c840a3ca489f2cdc45f6b3502d6300ccd5cd775de7faf5a4'),
    'traces': ('trace_inputs.tar', '86903067e4b3db648a7adf36d95204662d880401475ec0c86b57d8a9aebdf430'),
    'phase': ('phase_inputs.tar', 'e3900313a96a25e6021450b7d0f71da4855664997e647f6923aeed663d65d7ff'),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def download(name, dest):
    """The release asset name into dest: plain HTTPS, else the GitHub CLI (needed while the repository is private)."""
    url = f'https://github.com/{REPO}/releases/download/{TAG}/{name}'
    try:
        print(f'downloading {url}', flush=True)
        with urllib.request.urlopen(url) as r, open(dest, 'wb') as f:
            shutil.copyfileobj(r, f, 1 << 20)
        return
    except OSError as exc:
        print(f'  {exc}; trying the GitHub CLI', flush=True)
    subprocess.run(['gh', 'release', 'download', TAG, '--repo', REPO, '--pattern', name, '--output', str(dest),
                    '--clobber'], check=True)


def fetch(key, tmp):
    name, digest = ASSETS[key]
    f = Path(tmp) / name
    download(name, f)
    got = sha256(f)
    if got != digest:
        raise SystemExit(f'{name}: SHA-256 {got} is not {digest}')
    if key == 'table':
        dest = ROOT / 'src' / 'atomcavity' / 'data' / name
        shutil.move(str(f), dest)
        print('->', dest.relative_to(ROOT))
        return
    with tarfile.open(f) as t:
        members = t.getmembers()
        if not all((m.name == 'runs' or m.name.startswith('runs/')) and '..' not in m.name and (m.isdir() or m.isfile())
                   for m in members):
            raise SystemExit(f'{name}: unexpected member names')
        t.extractall(ROOT / 'data', members=members, **({'filter': 'data'} if hasattr(tarfile, 'data_filter') else {}))
    print(f'-> data/runs/ ({sum(m.isfile() for m in members)} files)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--only', choices=tuple(ASSETS), default=None)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        for key in ([a.only] if a.only else ASSETS):
            name, digest = ASSETS[key]
            if key == 'table' and (ROOT / 'src' / 'atomcavity' / 'data' / name).exists() \
                    and sha256(ROOT / 'src' / 'atomcavity' / 'data' / name) == digest:
                print(f'{name}: present')
                continue
            fetch(key, tmp)


if __name__ == '__main__':
    sys.exit(main())
