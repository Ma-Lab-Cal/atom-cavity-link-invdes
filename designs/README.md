# Designs

Every device of the paper, written from the optimizer checkpoints by `scripts/export_designs.py`.

| Name | Device | Run (`data/runs/`) | Iteration | Starts from |
| --- | --- | --- | --- | --- |
| `A`, `B`, `C` | highest pair rate at V̄ ≥ 0.99, 0.97, 0.95 | `v7_handstart99_k12`, `v7_handstart97_k9`, `v7_handstart95_k8` | 172, 167, 195 | `hand_n8`, `hand_n5`, `hand_n4` |
| `D`, `E`, `F` | highest V̄ at 10<sup>4</sup>, 5×10<sup>4</sup>, 10<sup>5</sup> pairs/s | `v7_handstart_r10k_k12`, `v7_handstart_r50k_k9`, `v7_handstart_r100k_k7` | 201, 201, 119 | `hand_n8`, `hand_n5`, `hand_n3` |
| `A_from_uncut` … `F_from_uncut` | designs A′–F′ (Supplement 1, Section S8): the same six targets | `v7_gds120_{v99,v97,v95,r10k,r50k,r100k}_mfs80_dftwq_32_15` | 60, 186, 190, 47, 186, 149 | `uncut` |
| `hand_n1` … `hand_n8` | the hand-tuned cavities: `uncut` with its first n mirror periods on the waveguide side removed (cells n+4 to 69 kept) | `v7_hand_k5` … `v7_hand_k12` | 0 | `uncut` |
| `uncut` | the uncut conventional cavity, 66 periods (cells 4–69) | `v7_gds120_v95_mfs80_dftwq_32_15` | 0 | — |

Each design is the best (last accepted) iterate of its run. Each hand-tuned cavity and the uncut cavity is re-pinned
onto the D2 line, that is, its lattice is rescaled to put the resonance at 384.23 THz.

Scored by the paper's objective on their own thermal clouds, at a waveguide-to-fiber efficiency of 0.97 (Table 1; the
hand-tuned baselines of A–F in the same rows, which for F is `hand_n2`, not the `hand_n3` its run started from):

| | n = 8 | A | n = 5 | B | n = 4 | C | D | E | n = 2 | F |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| target | V̄ ≥ 0.99 | V̄ ≥ 0.99 | V̄ ≥ 0.97 | V̄ ≥ 0.97 | V̄ ≥ 0.95 | V̄ ≥ 0.95 | 10<sup>4</sup> s<sup>−1</sup> | 5×10<sup>4</sup> s<sup>−1</sup> | 10<sup>5</sup> s<sup>−1</sup> | 10<sup>5</sup> s<sup>−1</sup> |
| pair rate (10<sup>3</sup> s<sup>−1</sup>) or V̄ | 15.0 | **20.1** | 41.6 | **52.3** | 56.4 | **69.6** | **0.9936** | **0.9723** | 0.7815 | **0.8590** |
| loaded Q | 1 572 | 1 215 | 5 340 | 3 928 | 8 274 | 6 294 | 662 | 3 431 | 20 331 | 15 682 |
| β | 0.971 | 0.989 | 0.971 | 0.992 | 0.971 | 0.994 | 0.986 | 0.992 | 0.968 | 0.995 |

For D and E the hand-tuned baselines are `hand_n8` (V̄ = 0.9920 at 10<sup>4</sup> s<sup>−1</sup>) and `hand_n5`
(V̄ = 0.9600 at 5×10<sup>4</sup> s<sup>−1</sup>). `paper/hs.json` holds every figure of merit of every device.

## Files

- `<name>.json`: the design.
  - `theta`: the optimizer's parameters, bit-exact (float32). `python -m atomcavity.optimize --init designs/<name>.json
    --keep_cells <keep_cells> ...` starts from or evaluates the design.
  - `keep_cells`, `x_shift_um`, `atom_cx_um`: the cells that carry holes, the shift of the run's frame and the trap
    position in that frame.
  - `holes`: one row per hole: the cell, the centre `x_um` from the trap along the beam, and the full axes `sx_nm`
    (along the beam) and `sy_nm` (across it).
  - `beam`: the half-width of the beam every 5 nm in x, from 1.5 µm before the first hole (the feeder waveguide side,
    −x) to 0.5 µm after the last.
  - `slab`: the SiN film (150 nm, n = 1.9989, nominal width 410 nm).
  - `fab`: the fabrication audit. These are the smallest hole axes, hole-to-hole gap, hole-to-edge rail and beam
    width, and the radius of curvature of the hole tips, all in nm; `edge_R_um` is the smallest radius of curvature
    of the beam edge, in µm. The minimum feature of the optimizations is 80 nm.
  - `run`, `iteration`, `start`, `target`: where the design comes from.
- `gds/<name>.gds`: the beam with its holes as one polygon (layer 1, datatype 0). Units are µm, x = 0 at the trap and
  y = 0 on the beam axis, spanning the same extent as `beam`.
- `checkpoints/<name>.pt`: the optimizer's checkpoint of that iterate (`theta`, `iter`, `atom_cx_eval`, and the
  run's diagnostics in `aux`). `scripts/export_designs.py` makes the files above from these, and `paper/` reads them.

The hole axes are those of the drawn ellipses; the fabricated edges move by the etch bias (Supplement 1, Section S5:
±2 nm, the runs `v7_paper_hs<d>_b±2`).
