#!/bin/bash
# Round-15 full runs: every benchmark for the given entries, one after another on one GPU.
#
#   experiments/bench/launch_full.sh GPU ENTRY [ENTRY ...]
#   e.g. experiments/bench/launch_full.sh 1 q3 q3_r12 q35 q35_r12
#        experiments/bench/launch_full.sh 0 rg rg_r13 rg_r14
#
# Each job writes results/evolve/round15/<entry>/<bench>.json + .meta.json and its console log <bench>.log
# (BFCL: bfcl.json, bfcl_*.csv, bfcl.log). A job whose .meta.json (bfcl.json) exists is skipped, so the script can
# be re-run after an interruption. Benchmarks: BENCHES (default: the six lm-eval benchmarks, then BFCL).
# Generated text goes only to /mnt/data/limbic-llm/round15_bench/. Failures are listed in
# results/evolve/round15/failures.txt.
set -u
cd "$(dirname "$0")/../.."
GPU=$1; shift
PY=${PY:-$HOME/limbic-data/venvs/bench/bin/python}
BENCHES=${BENCHES:-"mmlu gsm8k math500 ifeval humaneval_plus mbpp_plus bfcl"}
export CUDA_VISIBLE_DEVICES=$GPU
for e in "$@"; do
  d=results/evolve/round15/$e
  mkdir -p "$d"
  for b in $BENCHES; do
    if [ "$b" = bfcl ]; then
      [ -f "$d/bfcl.json" ] && { echo "skip $e bfcl"; continue; }
      $PY experiments/bench/run_bfcl.py --entry "$e" 2>&1 | tee "$d/bfcl.log"
      rc=${PIPESTATUS[0]}
    else
      [ -f "$d/$b.meta.json" ] && { echo "skip $e $b"; continue; }
      $PY experiments/bench/run_lmeval.py --entry "$e" --bench "$b" 2>&1 | tee "$d/$b.log"
      rc=${PIPESTATUS[0]}
    fi
    [ "$rc" -ne 0 ] && echo "$(date -Is) $e $b exit $rc" >> results/evolve/round15/failures.txt
    echo "$(date +%T) finished $e $b (exit $rc)"
  done
done
