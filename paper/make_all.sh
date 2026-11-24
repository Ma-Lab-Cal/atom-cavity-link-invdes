#!/bin/bash
# Every number, figure and table of the paper and its supplement, in dependency order (CPU). The numbers need the
# release files (python scripts/fetch_data.py); with --figures only the figures and tables are redrawn from the
# committed JSON files.
set -e
cd "$(dirname "$0")"
export MPLBACKEND=Agg
PY=${PYTHON:-python}
run() { echo "### $1"; (cd "$(dirname "$1")" && "$PY" "$(basename "$1")"); }
if [ "$1" != "--figures" ]; then
    for s in traces.py hs.py fab_hs.py rule/rule.py rule/fig5_data.py rule/fixed_rate_scale.py rule/cstar_ladder.py \
             hand/pairs.py bk_check.py polarization/pol.py sensitivity/sens.py sensitivity/disorder.py \
             sensitivity/lowdim.py; do run $s; done
fi
for s in fig1.py designs.py tradeoff.py seedstart.py rule/fig5.py; do run $s; done
echo "### paper_tables.py"; "$PY" paper_tables.py > /dev/null
echo "done: paper/out/"
