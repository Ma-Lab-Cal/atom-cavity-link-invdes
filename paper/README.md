# Paper figures, tables and numbers

All scripts run on a CPU. The data scripts re-score the saved objective inputs in `data/runs/*/v5_it*.pt`, which come
from the release (`python scripts/fetch_data.py`), and write JSON files next to themselves. The figure and table
scripts read only those JSON files, which are committed, plus the field planes in `data/runs/`.

```bash
bash make_all.sh              # everything, in dependency order
bash make_all.sh --figures    # only the figures and tables, from the committed JSON files
```

Set `PYTHON` to choose the interpreter. The figures go to `out/` as PDF and PNG files, the table rows to
`out/tables.tex`.

| Script | Writes | Paper |
| --- | --- | --- |
| `traces.py` | `traces.json`: the fixed-rate runs re-scored over their accepted iterates at η<sub>fib</sub> = 0.97 | Figs. 3b, S3c |
| `hs.py` | `hs.json`: every figure of merit of designs A–F, the hand-tuned cavities, A′–F′ and the uncut cavity; the visibility–rate curves; the runs; the layouts | Table 1, Figs. 1b, 2, 3, Section S8 |
| `fab_hs.py` | `fab_hs.json`: the designs and the hand-tuned cavities at −2, 0 and +2 nm edge bias | Section S5 |
| `rule/rule.py` | `rule/rule.json`: the reduced model against the full objective | Section S4, Table S1 |
| `rule/fig5_data.py` | `rule/fig5.json` | Fig. S1 |
| `rule/fixed_rate_scale.py` | `rule/fixed_rate_scale.json`: D–F against the reduced model | Table S1 |
| `rule/cstar_ladder.py` | `rule/cstar_ladder.json`: what each approximation of Eq. (S9) does to the optimal cooperativity | Table S1 (C\* column) |
| `hand/pairs.py` | `hand/pairs.json`: the family of cuts n = 1 … 11 and the designs against their baselines | Section S4, the hand-tuned baseline |
| `bk_check.py` | `bk_check.json`: effective visibility against the Barrett–Kok fidelity | Section S6, Table S2 |
| `sensitivity/bk_motion.py` | `sensitivity/bk_motion.json`: the Barrett–Kok fidelity with the atoms moving between the rounds, from the complex couplings of the evaluations `v7_phase_*` (`--dump_gsig`); `--table` prints the rows of Table S3 | Section S6, Table S3 |
| `polarization/pol.py` | `polarization/pol.json`: population error from a tilted excitation pulse | Section S7, Table S4 |
| `sensitivity/sens.py` | `sensitivity/sens.json`: every device under other temperatures, trap offsets, intrinsic losses and Sobol samplings, and the spread of C per axis | Section S9, Table S6 |
| `sensitivity/disorder.py` | `sensitivity/dis.json`: the disorder runs `v7_dis_*` scored at all six targets | Section S9, Table S6 |
| `sensitivity/lowdim.py` | `sensitivity/lowdim.json`: the run `v7_lowdim99_k12` (six global parameters about the start of A, `--lowdim`) against A | Section S4 |
| `fig1.py` | `out/fig1_node` | Fig. 1 |
| `designs.py` | `out/fig2_designs`, `out/fig3_fixed_rate_designs` | Figs. 2, 3 |
| `tradeoff.py` | `out/figS2_fab` | Fig. S2 |
| `rule/fig5.py` | `out/figS1_rule` | Fig. S1 |
| `seedstart.py` | `out/figS3_seedstart`, `out/figS4_seedstart_hand`; prints the rows of Table S5 | Section S8, Figs. S3, S4, Table S5 |
| `paper_tables.py` | `out/tables.tex`: the rows of Table 1 and Tables S1, S2, S4 and S6 and the numbers quoted in the text, from all the JSON files above | Tables 1, S1, S2, S4, S6 |

`registry.py` names the devices (runs, kept cells, targets, colours, hand-tuned baselines) and the files they come
from, and sets the waveguide-to-fiber efficiency of the figures of merit, η<sub>fib</sub> = 0.97. The runs used 0.99: at
a fixed window every pair rate scales as η<sub>fib</sub><sup>2</sup> and the visibility does not depend on it, so the
scripts re-score the objective inputs at 0.97. Each design is compared with the hand-tuned cut that is best at its
target at 0.97; that is the cut its run started from for A–C and E, n = 9 for D, whose run started from n = 8 (the
family was extended to n = 11 afterwards), and n = 2 for F, whose run started from n = 3 (which does not reach
10<sup>5</sup> s<sup>−1</sup> at 0.97). `style.py` sets the figure style.

## Fonts

The paper's figures use Arial (the core-fonts release 2.82), which this repository does not include. Put its TTF
files in `paper/fonts/` to reproduce the figures exactly. Without them the figures use Liberation Sans, which has the
same metrics, or else DejaVu Sans.
