# atom-cavity-link-invdes

Code and data for

> N. Morrison, I. Christen, R. Jiang, M. Hu, X. He, A. Suleymanzade, and E. Y. Ma,
> "Inverse design of a nanophotonic atom–cavity interface for photonic entanglement links" (2026).

The paper designs silicon nitride nanobeam photonic-crystal cavities for a single <sup>87</sup>Rb atom held in an
optical tweezer above the beam. Designs A–C maximize the photon-pair rate of a two-node link at an effective
Hong–Ou–Mandel visibility V̄ ≥ 0.99, 0.97 and 0.95; designs D–F maximize V̄ at a pair rate of 10<sup>4</sup>,
5×10<sup>4</sup> and 10<sup>5</sup> s<sup>−1</sup>. The objective is computed from three simulations of the device: the
cavity mode (FDTD), the tweezer trap (FDTD) and the photons emitted by the thermal atom (closed-form emission plus an
exact two-node coincidence table). The chain is differentiable, and its adjoint gradients drive an L-BFGS optimizer.
Each design starts from a hand-tuned cavity: the uncut 66-period cavity with its first n periods removed. Supplement 1,
Section S8 repeats the six optimizations from the uncut cavity itself (designs A′–F′).

| Folder | Contents |
| --- | --- |
| `src/atomcavity/` | the package: geometry, rasterizer, cavity and tweezer FDTD (fdtdx), ring-down, the objective, L-BFGS, the driver `optimize.py` |
| `designs/` | designs A–F, A′–F′, the hand-tuned cavities and the uncut cavity: parameters, hole tables, GDS and checkpoints ([`designs/README.md`](designs/README.md)) |
| `data/runs/` | every simulation of the paper: launch commands, optimization logs, port modes and field planes ([`data/README.md`](data/README.md)) |
| `paper/` | the scripts that compute every number, figure and table of the paper and its supplement ([`paper/README.md`](paper/README.md)) |
| `scripts/` | `fetch_data.py` (the release files), `modal_app.py` (the simulations on Modal GPUs), `export_designs.py` (writes `designs/`), `tables/` (the objective's tables) |
| `third_party/fdtdx/` | three patches to the FDTD solver (see [Solver](#solver)) |
| `tests/` | unit tests (CPU) |

## Installation

Python 3.10 or newer. The field solves need a CUDA GPU with 80 GB of memory (the paper's runs peaked at 53 GB).
Everything in `paper/`, the tests and the design files run on a CPU.

```bash
git clone https://github.com/Ma-Lab-Cal/atom-cavity-link-invdes && cd atom-cavity-link-invdes
pip install -e ".[test,gds]"           # numpy, scipy, matplotlib, torch, jax (+ pytest, gdstk)
python scripts/fetch_data.py           # the release files (1.9 GB)
```

`fetch_data.py` downloads four files from the release
[`data-v1`](https://github.com/Ma-Lab-Cal/atom-cavity-link-invdes/releases/tag/data-v1), checks their SHA-256 and puts
them in place:

- `coinc_pairs_tp120_gate3sigma_field_cav.npz` goes to `src/atomcavity/data/`. It is the objective's two-node
  coincidence table, and every evaluation of the objective needs it.
- `objective_inputs.tar` unpacks to `data/runs/*/v5_it*.pt`. These are the exact objective inputs of every device in
  the paper, which `paper/` re-scores without a field solve.
- `trace_inputs.tar` unpacks to `data/runs/*/v5_it*.pt` as well: the objective inputs of every accepted iterate of the
  fixed-rate runs, which `paper/traces.py` re-scores for Figs. 3b and S3c.
- `phase_inputs.tar` unpacks to `data/runs/v7_phase_*/v5_it000.pt`: the objective inputs of A–F and their baselines
  with the complex coupling of the cavity mode, from which `paper/sensitivity/bk_motion.py` computes the Barrett–Kok
  fidelity with the atoms moving between the rounds (Table S3).

`--only table`, `--only dumps`, `--only traces` or `--only phase` fetches just one of them.

### Solver

The FDTD solver is [fdtdx](https://github.com/ymahlau/fdtdx). The paper ran commit
[`e7b2776`](https://github.com/Ma-Lab-Cal/fdtdx-MaLab/commit/e7b277655604362140393e2ddaad9b89f8711b62) of our fork. The
fork adds the image halos of electric and magnetic walls that the quarter-domain mirror walls rely on; the code checks
for them at start-up. On top of it the runs applied the three patches in `third_party/fdtdx/`:

- fused Yee-step kernels;
- fusable CPML updates;
- array on/off schedules.

These patches change speed only: the fields agree with `e7b2776` to the GPU's run-to-run variation. To install the
dependencies through the released package and then the patched commit over it:

```bash
pip install fdtdx==0.6.2
curl -sL https://github.com/Ma-Lab-Cal/fdtdx-MaLab/archive/e7b277655604362140393e2ddaad9b89f8711b62.tar.gz | tar xz
cd fdtdx-MaLab-e7b277655604362140393e2ddaad9b89f8711b62
for p in ../third_party/fdtdx/*.patch; do patch -p1 < "$p"; done
pip install --no-deps --force-reinstall . && cd ..
```

The paper's runs used torch 2.14.1 (CUDA 13.2) and JAX 0.11.2 (`jax[cuda13]`). The image in `scripts/modal_app.py` pins
the whole stack.

## Reproducing the paper

The figures, tables and quoted numbers are computed from the saved objective inputs on a CPU:

```bash
bash paper/make_all.sh                 # -> paper/**/*.json, paper/out/*.pdf, paper/out/tables.tex
```

[`paper/README.md`](paper/README.md) lists which script makes which figure and table. The JSON files the scripts write
are committed, so the figure scripts also run without the release files.

The simulations behind them are the 50 jobs of `scripts/modal_app.py`, each named after its folder in `data/runs/`:

- the port-mode calibration;
- the hand-tuned cavities;
- the twelve optimizations;
- the evaluations of the designs, with their fields and etch-bias corners.

On [Modal](https://modal.com):

```bash
modal deploy scripts/modal_app.py
python scripts/modal_app.py v7_paper_hsA v7_paper_hsD     # spawn jobs (at most three run at once)
modal volume get atomcavity-link-results /v7_paper_hsA results/
```

An evaluation takes minutes of GPU time. An optimization takes 4–18 GPU-hours, about 150 for all twelve (the sums of
their logged iteration times).

Elsewhere, each job is one command: the last `$ python -m atomcavity.optimize ...` line of
`data/runs/<job>/commands.txt`, with three substitutions:

- `--out` set to a local folder;
- the port modes `/results/v7_portmode_*/port_mode.pt` taken from `data/runs/`;
- a start `/results/<run>/checkpoints/it<i>.pt` replaced by its file in `designs/` (`scripts/modal_app.py` does the
  same).

Rerunning a command resumes the run from its latest checkpoint.

An evaluation of a fixed design reproduces the values logged by its run. Re-scored at the runs' waveguide-to-fiber
efficiency η<sub>fib</sub> = 0.99, design A gives 2.0918 × 10<sup>4</sup> pairs/s at V̄ ≥ 0.99 and design D gives
V̄ = 0.99369 at 10<sup>4</sup> pairs/s (`tests/test_paper_scores.py`). The paper's figures of merit use
η<sub>fib</sub> = 0.97 (`paper/registry.py`): there A gives 2.008 × 10<sup>4</sup> pairs/s and D gives V̄ = 0.99355.

An optimization rerun from scratch follows the same method but not necessarily the same iterates: GPU runs are not
bitwise reproducible, and some runs were resumed with changed settings ([`data/README.md`](data/README.md)).

## Conventions

Inside the solvers:

- lengths are in µm;
- simulation time is in µm/c (c = 1);
- frequencies are in 1/µm.

The objective uses SI rates.

Geometry: x runs along the beam, with the feeder waveguide toward −x, and the trap is above the top surface (+z). The
simulated quarter has an electric wall at y = 0 and a magnetic wall at z = 0 (the slab mid-plane).

The quantization axis is z, and the atom couples to σ<sup>+</sup> light, (E<sub>x</sub> − iE<sub>y</sub>)/√2.

The design files give positions from the trap; the checkpoints use the run's shifted frame
([`designs/README.md`](designs/README.md)).

## Citation

If you use this code or data, please cite the paper above.

## License

MIT (see `LICENSE`).
