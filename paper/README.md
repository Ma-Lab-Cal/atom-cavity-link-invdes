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
| `hs.py` | `hs.json`: every figure of merit of designs A–F, the hand-tuned cavities, A′–F′ and the uncut cavity; the visibility–rate curves; the runs; the layouts | Table 1, Figs. 1b, 2, 3, Section S8 |
| `fab_hs.py` | `fab_hs.json`: the designs and their hand-tuned starts at −2, 0 and +2 nm edge bias | Section S5 |
| `rule/rule.py` | `rule/rule.json`: the reduced model against the full objective | Section S4, Table S1 |
| `rule/fig5_data.py` | `rule/fig5.json` | Fig. S1 |
| `rule/fixed_rate_scale.py` | `rule/fixed_rate_scale.json`: D–F against the reduced model | Table S1 |
| `rule/cstar_ladder.py` | `rule/cstar_ladder.json`: what each approximation of Eq. (S9) does to the optimal cooperativity | Table S1 (C\* column) |
| `hand/pairs.py` | `hand/pairs.json`: the family of cuts n = 1 … 8 and the designs against their starts | Section S4, the hand-tuned baseline |
| `bk_check.py` | `bk_check.json`: effective visibility against the Barrett–Kok fidelity | Section S6, Table S2 |
| `polarization/pol.py` | `polarization/pol.json`: population error from a tilted excitation pulse | Section S7, Table S3 |
| `fig1.py` | `out/fig1_node` | Fig. 1 |
| `designs.py` | `out/fig2_designs`, `out/fig3_fixed_rate_designs` | Figs. 2, 3 |
| `tradeoff.py` | `out/figS2_fab` | Fig. S2 |
| `rule/fig5.py` | `out/figS1_rule` | Fig. S1 |
| `seedstart.py` | `out/figS3_seedstart`, `out/figS4_seedstart_hand`; prints the rows of Table S4 | Section S8, Figs. S3, S4, Table S4 |
| `paper_tables.py` | `out/tables.tex`: the rows of Table 1 and Tables S1–S3 and the numbers quoted in the text, from all the JSON files above | Tables 1, S1–S3 |

`registry.py` names the devices (runs, kept cells, targets, colours) and the files they come from. `style.py` sets the
figure style.

## Fonts

The paper's figures use Arial (the core-fonts release 2.82), which this repository does not include. Put its TTF
files in `paper/fonts/` to reproduce the figures exactly. Without them the figures use Liberation Sans, which has the
same metrics, or else DejaVu Sans.
