"""The paper's simulations on Modal GPUs: the port-mode calibration, the optimizations and the evaluations behind every
number of the paper (job names as in data/runs/, where each job's log and launch commands are kept).

    python scripts/fetch_data.py                                  # the coincidence table goes into the image
    modal deploy scripts/modal_app.py
    python scripts/modal_app.py v7_paper_hsA v7_paper_hsD        # spawn jobs on the deployed app
    modal volume get atomcavity-link-results /v7_paper_hsA results/

or, without deploying, `modal run --detach scripts/modal_app.py --plan 'v7_paper_hsA,v7_paper_hsD;v7_hand_k12'` (batches
separated by ';', the jobs of a batch in parallel). Rerunning a job resumes it from its latest checkpoint.

Jobs (each takes one B200; ATOMCAVITY_GPU=H200,B200 gives a fallback list):
    v7_portmode_32_15_wq[_b2, _b-2]     the forward feeder mode of the 32/15-nm mesh (unbiased, +-2 nm edge bias)
    v7_dftseed_wq_32_15                 the uncut cavity scored once: the kappa unit scale (KAPPA_SCALE below)
    v7_hand_k<k>, k = 5..15             the hand-tuned cavities (n = k - 4 periods removed), scored once
    v7_handstart*                       the optimizations of designs A-F from their hand-tuned cavities
    v7_gds120_*_mfs80_dftwq_32_15       the same targets optimized from the uncut cavity (Supplement S8)
    v7_paper_hs<d>[_b2, _b-2]           designs A-F evaluated once (fields for Fig. 1) and at +-2 nm edge bias
    v7_paper_hand_k<k>_b2, _b-2         the hand-tuned cavities of the paper at +-2 nm edge bias
    v7_lowdim99_k12                     the V >= 0.99 target from the n = 8 cut with six global parameters only
                                        (--lowdim: scale, hole size, ellipticity, taper depth, beam width, first hole)
    v7_dis_<d>_s<seed>                  design d (A-F) or hand-tuned cut d (k<k>) with 1-nm rms random disorder of every
                                        hole centre and semi-axis (seed 1..), evaluated once at its own resonance
    v7_phase_<d>, v7_phase_k<k>         A-F and their hand-tuned baselines evaluated once with the complex sigma+
                                        coupling on the atom box (--dump_gsig)

Each optimization is the last launch logged in data/runs/<job>/commands.txt; some runs were resumed with flags that
changed on the way (see data/README.md), so a rerun from scratch follows the same method but not necessarily the same
iterates (GPU runs are not bitwise reproducible either). The evaluations of a fixed design reproduce the logged numbers.
The jobs read the committed designs (designs/*.json, bit-exact theta) and port modes (data/runs/v7_portmode_*); with
ATOMCAVITY_OWN_CALIB=1 they use the port modes the calibration jobs wrote to the volume instead.

The image: torch 2.14.1 + CUDA 13.2, JAX 0.11.2 (CUDA 13), and fdtdx at commit e7b2776 of github.com/Ma-Lab-Cal/
fdtdx-MaLab with the three performance patches of third_party/fdtdx (the tree the paper ran: d0c9dfb).
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
FDTDX_SHA = 'e7b277655604362140393e2ddaad9b89f8711b62'
FDTDX = f'https://github.com/Ma-Lab-Cal/fdtdx-MaLab/archive/{FDTDX_SHA}.tar.gz'
VOLUME = os.environ.get('ATOMCAVITY_VOLUME', 'atomcavity-link-results')
GPU = os.environ.get('ATOMCAVITY_GPU', 'B200').split(',')
GPU = GPU[0] if len(GPU) == 1 else GPU
MAX_CONTAINERS = int(os.environ.get('ATOMCAVITY_MAXC', '3'))
TABLE = REPO / 'src' / 'atomcavity' / 'data' / 'coinc_pairs_tp120_gate3sigma_field_cav.npz'
PORT_JOBS = ('v7_portmode_32_15_wq', 'v7_portmode_32_15_wq_b2', 'v7_portmode_32_15_wq_b-2')

_skip = lambda p: p.name == '__pycache__' or p.suffix == '.pyc'
image = (
    modal.Image.debian_slim(python_version='3.12')
    .apt_install('curl', 'patch')
    .pip_install('torch==2.14.1', index_url='https://download.pytorch.org/whl/cu132')
    .pip_install('scipy', 'matplotlib')
    .pip_install('fdtdx==0.6.2')
    .pip_install('jax[cuda13]==0.11.2')
    .add_local_dir(str(REPO / 'third_party' / 'fdtdx'), '/opt/fdtdx_patches', copy=True)
    .run_commands(f'cd /tmp && curl -sL {FDTDX} | tar xz && cd fdtdx-MaLab-{FDTDX_SHA} && '
                  'for p in /opt/fdtdx_patches/*.patch; do patch -p1 < $p; done && '
                  'pip install --no-deps --force-reinstall . && rm -rf /tmp/fdtdx-MaLab-*')
    .env({'ATOMCAVITY_MAXC': str(MAX_CONTAINERS)})
    .add_local_dir(str(REPO / 'src' / 'atomcavity'), '/opt/atomcavity/atomcavity', copy=True, ignore=_skip)
    .add_local_dir(str(REPO / 'designs'), '/opt/atomcavity/designs', copy=True,
                   ignore=lambda p: p.suffix not in ('', '.json'))
)
for j in PORT_JOBS:
    image = image.add_local_file(str(REPO / 'data' / 'runs' / j / 'port_mode.pt'), f'/opt/atomcavity/port_modes/{j}.pt',
                                 copy=True)
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
app = modal.App('atomcavity-link', image=image)
ENV = {'PYTHONPATH': '/opt/atomcavity', 'PYTHONUNBUFFERED': '1', 'MPLBACKEND': 'Agg'}

# ── the model and the mesh ──────────────────────────────────────────────────────────────────────────────────────────
# the objective: exact coincidences of two explicit atom + cavity nodes (the table), detectors gated 3 standard
# deviations of the pulse field after its peak, sub-pixel permittivity, the atom box, a 3.0 x 2.8 um transverse domain
V7 = ['--objective', 'v6', '--rule', 'pairs', '--gate', '3sigma_field', '--cavity_table', 'explicit', '--subpixel',
      '--box_half_x', '0.6', '--box_half_y', '0.35', '--box_half_z', '0.15', '--sy', '3.0', '--sz', '2.8']
M32 = ['--n_bins', '5', '--dx', '0.032', '--dz', '0.015', '--tw_dz', '0.01000']        # the 32/15-nm mesh
OWN = os.environ.get('ATOMCAVITY_OWN_CALIB') == '1'
PM = {b: (f'/results/v7_portmode_32_15_wq{b}/port_mode.pt' if OWN else f'/opt/atomcavity/port_modes/v7_portmode_32_15_wq{b}.pt')
      for b in ('', '_b2', '_b-2')}
KAPPA_SCALE = '1.0185679770004003e-14'          # measured by v7_dftseed_wq_32_15 (P0 of the uncut cavity)
DES = '/opt/atomcavity/designs'
BASE = ['--t_p_ps', '120', '--hidden_doubles', '--dark_nojump']
CAL = ['--V_target', '0.99'] + BASE + ['--ckpt_nt', '800000', '--port_gamma0', '1.1847', '--min_feature_nm', '80',
                                      '--score_only', '--tw_calib', 'seed', '--domain', 'seed', '--kappa_from', 'dft',
                                      '--wg_calib'] + M32 + V7
RUN = ['--optimizer', 'lbfgs'] + BASE + ['--dump_v5', '--diag_port', '--max_wall_s', '63000', '--ckpt_nt', '800000',
                                         '--port_gamma0', '1.1847', '--min_feature_nm', '80']
FROM_UNCUT = ['--plateau_from', '0', '--plateau_tol', '0.0005', '--kappa_from', 'dft', '--port_mode', PM[''],
              '--kappa_scale', KAPPA_SCALE] + M32 + V7
HANDSTART = RUN + ['--iters', '450', '--plateau_from', '0', '--plateau_tol', '0.0005', '--kappa_from', 'dft',
                   '--port_mode', PM[''], '--kappa_scale', KAPPA_SCALE, '--antinode_x', '-0.288', '--tw_calib', 'seed',
                   '--domain', 'seed']
# one evaluation of a fixed design at its own resonance (no re-pin), with the tweezer intensity dumped
EVAL = ['--optimizer', 'lbfgs'] + BASE + ['--dump_v5', '--dump_tweezer', '--ckpt_nt', '800000', '--port_gamma0',
                                          '1.1847', '--min_feature_nm', '80', '--iters', '1', '--kappa_from', 'dft',
                                          '--kappa_scale', KAPPA_SCALE]
NO_REPIN = ['--repin_thresh_ghz', '1e6', '--lbfgs_pin_ghz', '1e6', '--repin_offwindow_ghz', '1e6']
SEED_DOMAIN = ['--tw_calib', 'seed', '--domain', 'seed']
BAND = ['--antinode_x', '-0.288', '--rd_band_frac', '0.005']
BIAS = {b: ['--edge_bias_nm', b, '--port_mode', PM[f'_b{b}']] for b in ('2', '-2')}
TGT = {'V99': ['--V_target', '0.99'], 'V97': ['--V_target', '0.97'], 'V95': ['--V_target', '0.95'],
       'R10k': ['--R_floor', '10e3', '--V_target', '0.99'], 'R50k': ['--R_floor', '50e3', '--V_target', '0.99'],
       'R100k': ['--R_floor', '100e3', '--V_target', '0.99']}
# design: (optimization run, first kept cell, target, atom site of its evaluation (shifted frame, um), hand-tuned start)
HS = {'A': ('v7_handstart99_k12', 12, 'V99', '-4.832', 8), 'B': ('v7_handstart97_k9', 9, 'V97', '-4.384', 5),
      'C': ('v7_handstart95_k8', 8, 'V95', '-4.224', 4), 'D': ('v7_handstart_r10k_k12', 12, 'R10k', '-4.832', 8),
      'E': ('v7_handstart_r50k_k9', 9, 'R50k', '-4.352', 5), 'F': ('v7_handstart_r100k_k7', 7, 'R100k', '-4.032', 3)}

JOBS = {
    **{j: ['--campaign', 'V7_PORTCAL_32_15_WQ' + ('_' + j.split('_')[-1].upper() if j[-2:] in ('b2', '-2') else '')]
       + CAL + (['--edge_bias_nm', j.split('_b')[-1]] if '_b' in j else []) for j in PORT_JOBS},
    'v7_dftseed_wq_32_15': ['--campaign', 'V7_DFTSEED_WQ_32_15', '--V_target', '0.99', '--optimizer', 'lbfgs'] + BASE
    + ['--dump_v5', '--diag_port', '--ckpt_nt', '800000', '--port_gamma0', '1.1847', '--min_feature_nm', '80', '--iters',
       '1', '--kappa_from', 'dft', '--port_mode', PM['']] + M32 + V7,
    # Supplement S8: from the uncut cavity (the packaged seed, re-pinned onto D2 at the start)
    **{f'v7_gds120_{tag}_mfs80_dftwq_32_15': ['--campaign', f'V7_GDS120_{tag.upper()}_MFS80_DFTWQ_32_15'] + TGT[t]
       + RUN + ['--iters', it] + FROM_UNCUT
       for tag, t, it in (('v99', 'V99', '160'), ('v97', 'V97', '250'), ('v95', 'V95', '450'), ('r10k', 'R10k', '250'),
                          ('r50k', 'R50k', '250'), ('r100k', 'R100k', '250'))},
    # the hand-tuned cavities: the uncut cavity with front cells 4..k-1 removed, re-pinned onto D2, scored once
    **{f'v7_hand_k{k}': ['--campaign', f'V7_HAND_K{k}', '--init', f'{DES}/uncut.json', '--keep_cells', f'{k}-69',
                         '--V_target', '0.99', '--dump_fields', '--port_mode', PM['']] + EVAL + SEED_DOMAIN + M32 + V7
       + ['--antinode_x', '-0.288']
       for k in range(5, 16)},
    # designs A-F, each from the hand-tuned cavity best at its target
    **{run: ['--campaign', run.upper()] + TGT[t] + ['--init', f'{DES}/hand_n{n}.json', '--keep_cells', f'{k}-69']
       + HANDSTART + (['--rd_band_frac', '0.005'] if d != 'C' else []) + M32 + V7
       + {'B': ['--lbfgs_reopen', 'band005'], 'D': ['--lbfgs_reopen', 'kappa2390']}.get(d, [])
       for d, (run, k, t, cx, n) in HS.items()},
    # the paper's evaluations of A-F (with the field planes, Fig. 1) and their etch-bias corners
    **{f'v7_paper_hs{d}': ['--campaign', f'V7_PAPER_HS{d}', '--init', f'{DES}/{d}.json', '--keep_cells', f'{k}-69',
                           '--atom_cx', cx, '--dump_fields', '--port_mode', PM['']] + TGT[t] + EVAL + NO_REPIN
       + SEED_DOMAIN + M32 + V7 + BAND
       for d, (run, k, t, cx, n) in HS.items()},
    **{f'v7_paper_hs{d}_b{b}': ['--campaign', f'V7_PAPER_HS{d}_B{b}', '--init', f'{DES}/{d}.json', '--keep_cells',
                                f'{k}-69', '--atom_cx', cx] + BIAS[b] + TGT[t] + EVAL + NO_REPIN + SEED_DOMAIN + M32 + V7
       + BAND
       for d, (run, k, t, cx, n) in HS.items() for b in ('2', '-2')},
    **{f'v7_paper_hand_k{k}_b{b}': ['--campaign', f'V7_PAPER_HAND_K{k}_B{b}', '--init', f'{DES}/hand_n{k - 4}.json',
                                    '--keep_cells', f'{k}-69'] + BIAS[b] + TGT[t] + EVAL + NO_REPIN + SEED_DOMAIN + M32
       + V7 + BAND
       for k, t in ((12, 'V99'), (9, 'V97'), (8, 'V95'), (7, 'R100k'), (6, 'R100k'), (13, 'R10k'), (14, 'R10k'))
       for b in ('2', '-2')},
    # the share of A's gain that six global parameters reach under the same objective, from A's hand-tuned start
    'v7_lowdim99_k12': ['--campaign', 'V7_LOWDIM99_K12'] + TGT['V99'] + ['--init', f'{DES}/hand_n8.json',
                                                                          '--keep_cells', '12-69', '--lowdim']
    + HANDSTART + ['--rd_band_frac', '0.005'] + M32 + V7,
    # random disorder of the holes (1 nm rms in every centre and semi-axis), designs and their hand-tuned baselines
    **{f'v7_dis_{d}_s{sd}': ['--campaign', f'V7_DIS_{d}_S{sd}', '--init', f'{DES}/{d}.json', '--keep_cells', f'{k}-69',
                             '--atom_cx', cx, '--port_mode', PM[''], '--disorder_nm', '1', '--disorder_seed', str(sd)]
       + TGT[t] + EVAL + NO_REPIN + SEED_DOMAIN + M32 + V7 + BAND
       for d, (run, k, t, cx, n) in HS.items() for sd in range(1, 9)},
    **{f'v7_dis_k{k}_s{sd}': ['--campaign', f'V7_DIS_K{k}_S{sd}', '--init', f'{DES}/hand_n{k - 4}.json', '--keep_cells',
                              f'{k}-69', '--port_mode', PM[''], '--disorder_nm', '1', '--disorder_seed', str(sd)]
       + TGT[t] + EVAL + NO_REPIN + SEED_DOMAIN + M32 + V7 + BAND
       for k, t in ((12, 'V99'), (9, 'V97'), (8, 'V95'), (6, 'R100k'), (13, 'R10k')) for sd in range(1, 9)},
    # the complex sigma+ coupling on the atom box (--dump_gsig) of A-F and their hand-tuned baselines, for the
    # two-round Barrett-Kok fidelity of moving atoms (paper/sensitivity/bk_motion.py); otherwise as v7_paper_hs<d> and
    # v7_hand_k<k>
    **{f'v7_phase_{d}': ['--campaign', f'V7_PHASE_{d}', '--init', f'{DES}/{d}.json', '--keep_cells', f'{k}-69',
                         '--atom_cx', cx, '--dump_gsig', '--port_mode', PM['']] + TGT[t] + EVAL + NO_REPIN
       + SEED_DOMAIN + M32 + V7 + BAND
       for d, (run, k, t, cx, n) in HS.items()},
    **{f'v7_phase_k{k}': ['--campaign', f'V7_PHASE_K{k}', '--init', f'{DES}/uncut.json', '--keep_cells',
                          f'{k}-69', '--V_target', '0.99', '--dump_gsig', '--port_mode', PM['']] + EVAL + SEED_DOMAIN
       + M32 + V7 + ['--antinode_x', '-0.288']
       for k in (12, 9, 8, 13, 6)},
}

LOCK_STALE_S = 1800                    # a run whose heartbeat is older than this is dead


def _claim(out: str) -> bool:
    """Take the run lock of ``out`` unless another live call holds it (a restarted orchestrator must not start a
    second copy of a running job in the same directory)."""
    path = f'{out}/RUN_LOCK.json'
    me = modal.current_function_call_id()
    vol.reload()
    if os.path.exists(path):
        d = json.load(open(path))
        if d.get('call') != me and d.get('state') == 'running' and time.time() - d.get('beat', 0) < LOCK_STALE_S:
            with open(f'{out}/stdout.log', 'a') as fo:
                fo.write(f'[lock] {me} found {d.get("call")} running (beat {time.time() - d["beat"]:.0f} s ago): '
                         'not starting a second copy\n')
            vol.commit()
            return False
    with open(path, 'w') as f:
        json.dump({'call': me, 'state': 'running', 'start': time.time(), 'beat': time.time()}, f)
    vol.commit()
    return True


def _beat(out: str, stop: threading.Event) -> None:
    """Heartbeat of the run lock every 5 min (with a volume commit)."""
    path = f'{out}/RUN_LOCK.json'
    while not stop.wait(300):
        d = json.load(open(path))
        d['beat'] = time.time()
        with open(path, 'w') as f:
            json.dump(d, f)
        vol.commit()


@app.function(gpu=GPU, timeout=24 * 3600, memory=128 * 1024, cpu=8.0, volumes={'/results': vol},
              max_containers=MAX_CONTAINERS)
def run(name: str) -> tuple[str, int]:
    out = f'/results/{name}'
    os.makedirs(out, exist_ok=True)
    if not _claim(out):
        return name, 75
    stop = threading.Event()
    threading.Thread(target=_beat, args=(out, stop), daemon=True).start()
    cmd = ['python', '-m', 'atomcavity.optimize', '--out', out] + JOBS[name]
    rc = -1
    try:
        with open(f'{out}/stdout.log', 'a') as fo:
            fo.write(f'[stack] fdtdx {FDTDX_SHA[:7]} + third_party/fdtdx patches\n')
            fo.write('$ ' + ' '.join(cmd) + '\n'); fo.flush()
            rc = subprocess.run(cmd, env=dict(os.environ, **ENV), stdout=fo, stderr=subprocess.STDOUT).returncode
    finally:
        stop.set()
        d = json.load(open(f'{out}/RUN_LOCK.json'))
        d.update(state='exited', rc=rc, end=time.time())
        with open(f'{out}/RUN_LOCK.json', 'w') as f:
            json.dump(d, f)
        vol.commit()
    return name, rc


@app.function(timeout=24 * 3600)
def orchestrate(plan: list[list[str]]) -> list[tuple[str, int]]:
    """Run the batches in order, the jobs of a batch in parallel (on Modal, so it survives a local disconnect)."""
    done = []
    for batch in plan:
        calls = [run.spawn(n) for n in batch]
        done += [c.get() for c in calls]
    return done


@app.local_entrypoint()
def main(plan: str = ''):
    plan = [[n for n in batch.split(',') if n] for batch in plan.split(';') if batch]
    assert plan and all(0 < len(b) <= MAX_CONTAINERS for b in plan) and all(n in JOBS for b in plan for n in b), plan
    for name, rc in orchestrate.remote(plan):
        print(name, 'ok' if rc == 0 else f'exit {rc}')


if not TABLE.exists() and modal.is_local():
    raise SystemExit(f'{TABLE.relative_to(REPO)} is missing: python scripts/fetch_data.py')

if __name__ == '__main__':
    # spawn jobs on the deployed app (modal deploy scripts/modal_app.py), without an orchestrator
    import sys
    for name in sys.argv[1:]:
        if name not in JOBS:
            raise SystemExit(f'unknown job {name}; jobs: {", ".join(JOBS)}')
    for name in sys.argv[1:]:
        print(name, modal.Function.from_name(app.name, 'run').spawn(name).object_id)
