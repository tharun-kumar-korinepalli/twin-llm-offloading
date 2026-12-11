#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
PY=${PY:-python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs
TWINOFF_EDGE=server $PY scripts/run_pool.py main --seeds 8 --sweep-seeds 5 --workers "${WORKERS:-24}" > logs/pool_server.log 2>&1
TWINOFF_EDGE=laptop $PY scripts/run_pool.py table --seeds 10 --workers "${WORKERS:-24}" > logs/pool_laptop.log 2>&1
for edge in server laptop; do
    TWINOFF_EDGE=$edge $PY scripts/analyze.py
    TWINOFF_EDGE=$edge $PY scripts/figures.py
done
$PY scripts/compare_edges.py --edge "RTX 3000 Ada=laptop" --edge "PRO 6000 MIG 1g.24gb=server"
$PY scripts/paper/fig_tail.py results/server/summary/summary.json figures/paper/fig_decomposition.pdf
$PY scripts/paper/fig_sweeps.py results/server/summary/summary.json figures/paper/fig_sweeps.pdf
