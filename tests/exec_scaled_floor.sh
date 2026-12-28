#!/bin/bash
# ENGINE-1652 2.1 (main 12-25, after L24 ran 906 executor ops instead of 9076 with no word): the executor must really run the layers whose experts carry
# per-expert weight scales. Runs llama-bench with the plugin in cache mode, all experts on the CPU, and FAILS when the plugin's count
# "weight-scaled expert ops run by the executor: N" is under MIN. Laptop / PC only: it needs a GGUF with expert scales (Inkling 2 Mini NVFP4 layers);
# CI has none (tests/expert_scale_wiring_test.py checks the counter and the line exist).
# usage: tests/exec_scaled_floor.sh LIB LLAMA_BENCH MODEL [MIN=1000] [TOKENS=32]
# MIN 1000 = about half of the laptop count at tg32 (2013 on Inkling-2-Mini UD-Q2_K_XL, L26, plugin 70a647b1); PC twin: chainkit items_extra/ck_exec_scaled_floor.ps1
set -u
LIB=$1; LB=$2; MODEL=$3; MIN=${4:-1000}; N=${5:-32}
LOG=$(mktemp); trap 'rm -f "$LOG"' EXIT
env LD_PRELOAD="$LIB" MOE_CACHE_PRELOAD=1 MOE_CACHE_GGUF="$MODEL" MOE_CACHE_SIZE_GIB=auto MOE_CACHE_GPU_MIN_TOKENS=0 MOE_CACHE_STATS=1 \
  "$LB" -m "$MODEL" -ngl 99 --n-cpu-moe 99 -fa 1 -p 0 -n "$N" -r 1 -o md > /dev/null 2> "$LOG"; rc=$?
grep -a -E "moe-cache: (executor|weight-scaled|active:|hot-expert bank:)" "$LOG" | cut -c1-240
n=$(grep -a -oE "weight-scaled expert ops run by the executor: [0-9]+" "$LOG" | tail -1 | grep -oE "[0-9]+$")
if [ -z "$n" ]; then echo "FAIL: no 'weight-scaled expert ops' line (llama-bench exit $rc; a plugin without ENGINE-1652 2.1, or MOE_CACHE_STATS lost)"; exit 1; fi
if [ "$n" -lt "$MIN" ]; then echo "FAIL: the executor ran $n weight-scaled expert ops, under the floor $MIN: it fell back to llama.cpp on the scaled layers"; exit 1; fi
echo "PASS: $n weight-scaled expert ops (floor $MIN; llama-bench exit $rc, an exit crash is ENGINE-1712)"
