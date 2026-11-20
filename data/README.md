# Simulation outputs

`runs/<job>/` holds the outputs of each simulation of the paper, one folder per job of `scripts/modal_app.py`. All jobs
used the 32 × 32 × 15 nm mesh, the 120-ps excitation pulse, the 216.2-ps detector gate and the explicit-cavity
coincidence table. They ran on Modal GPUs with fdtdx `e7b2776` plus the patches in `third_party/fdtdx/`. Their logs
report rates and visibilities at a waveguide-to-fiber efficiency η<sub>fib</sub> = 0.99; the paper's figures of merit
use 0.97, which `paper/` applies when it re-scores the objective inputs (`paper/registry.py`).

| Job | What | Used for |
| --- | --- | --- |
| `v7_portmode_32_15_wq`, `_b2`, `_b-2` | the forward mode of the feeder waveguide at 0 and ±2 nm edge bias; β is the guided power projected on it | every later job (`--port_mode`) |
| `v7_dftseed_wq_32_15` | the uncut cavity scored once; its P0 calibration measures the unit scale of κ (`--kappa_scale 1.0185679770004003e-14`) | every later job |
| `v7_hand_k<k>`, k = 5 … 12 | the hand-tuned cavities `hand_n<n>`, n = k − 4: the uncut cavity with cells 4 … k − 1 removed, re-pinned onto D2 and scored once | Table 1, Figs. 2, 3, S1, S4, Section S4 |
| `v7_handstart99_k12`, `v7_handstart97_k9`, `v7_handstart95_k8` | the optimizations of designs A, B, C | Table 1, Figs. 2, S1 |
| `v7_handstart_r10k_k12`, `v7_handstart_r50k_k9`, `v7_handstart_r100k_k7` | the optimizations of designs D, E, F | Table 1, Figs. 3, S1 |
| `v7_gds120_{v99,v97,v95,r10k,r50k,r100k}_mfs80_dftwq_32_15` | the same six targets optimized from the uncut cavity (A′–F′); the `v95` run's iteration 0 is the uncut cavity | Section S8, Figs. S3, S4, Table S4 |
| `v7_paper_hs<d>` | designs A–F evaluated once at their own resonance, with the field planes | Fig. 1 (A), Section S5 (0 nm) |
| `v7_paper_hs<d>_b2`, `_b-2` | designs A–F at ±2 nm edge bias | Section S5, Fig. S2 |
| `v7_paper_hand_k<k>_b2`, `_b-2`, k = 12, 9, 8, 7, 6 | the hand-tuned cavities at ±2 nm edge bias (k = 6: the baseline of F) | Section S5, Fig. S2 |

## Files

- `commands.txt`: every launch of the job. Each launch has a `[stack]` line (the image and the fdtdx tree) and the
  `$ python -m atomcavity.optimize ...` command line, in which `/results/` is the Modal volume. A job that stopped
  (wall-time budget) or was resumed has one entry per launch.
- `campaign.log`: the run's log. It contains:
  - the header (target, mesh, kept cells, domain);
  - the start-up calibration P0 (re-pin onto D2, tweezer intensity scale, κ scale);
  - one ring-down line per evaluation;
  - one row per iteration: `[ it|lbfgs ] R=... T_w*=... kept=... V_ceil=... <eta>=... <q>=... <1-s>=... <C>=...
    beta=... Q=... g=... ... L_fab=... loss=... feas EVENT`; runs with a rate target start the row with `V=...`.
    EVENT is what the L-BFGS search did with the trial (START, ACCEPT, REJECT, RESTART, ANCHOR, REBASE, ...); the
    accepted iterates are those `paper/hs.py` lists in `ACCEPTED`.
  - `RESUMED`, `PAUSED` and `DONE` lines.
- `port_mode.pt` (calibration jobs): the transverse E and H of the feeder mode at the five frequency bins and its
  power; `port_factor.json`: the calibration's record (mode power and overlaps per bin at the probe planes).
- `fields_it000.npz` (`--dump_fields`; `v7_paper_hs<d>`, `v7_hand_k<k>`):
  - planes through the trap (x–z at y = 0, y–z, and x–y at the trap height) of the cooperativity C, the
    single-photon field |E| (`E1_*`) and the permittivity;
  - C on the atom box;
  - the tweezer potential (`U_*_uK`) and the sampled thermal cloud;
  - the device's Q, κ, β, ⟨C⟩ and rate.
- `v5_it<i>.pt` (`--dump_v5`; release assets `objective_inputs.tar` and `trace_inputs.tar`, `python
  scripts/fetch_data.py`): the exact inputs
  of the objective at iteration i. These are C on the atom box, the box coordinates, β, κ, the Boltzmann cloud
  (positions and weights) and the run's diagnostics (`aux`, `tweezer_aux`). `objective_inputs.tar` holds the iterates
  the paper reports: the best of each optimization, iteration 0 of each evaluation, and iteration 0 of the
  uncut-cavity run. `trace_inputs.tar` holds every accepted iterate of the fixed-rate runs (D–F, D′–F′), whose
  visibility at the target rate depends on η<sub>fib</sub>. `paper/` re-scores these without a field solve.

## Run history

Most optimizations ran in one launch with the flags of `scripts/modal_app.py`. The exceptions were resumed with the
same flags plus a change, so a rerun from scratch of the final command differs from the run before the change:

| Run | Resumed at iteration | Change |
| --- | --- | --- |
| `v7_handstart99_k12` (A) | 48 | `--rd_band_frac 0.01 --lbfgs_reopen`: the search had stopped; the ring-down pole band was narrowed (so that no trial's ring-down takes a neighbouring mode) and the search reopened |
| | 69 | `--rd_band_frac 0.005` (no further reopen) |
| `v7_handstart97_k9` (B) | 73 | `--rd_band_frac 0.005 --lbfgs_reopen band005` |
| `v7_handstart_r10k_k12` (D) | 47 | `--lbfgs_reopen kappa2390`: the objective's tables were extended from κ/2π ≤ 400 GHz to 2.39 THz (the tables in this repository) |
| `v7_handstart_r50k_k9` (E) | 198 | none (wall-time budget) |
| `v7_gds120_v95_mfs80_dftwq_32_15` (C′) | 160 | `--iters 160 → 450` |

`v7_handstart95_k8` (C) ran with the default ring-down pole band (`--rd_band_frac 0.05`); the other designs' final launches
use 0.005. The evaluations `v7_paper_hs<d>` all use 0.005. `--lbfgs_reopen TAG` re-scores the accepted point once
and restarts the search with a unit trust radius; the applied tags are kept in the checkpoint, so a later resume does
not reopen again.
