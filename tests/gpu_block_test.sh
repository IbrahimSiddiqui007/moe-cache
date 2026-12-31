#!/bin/bash
# LAUNCHER-1462 regression test: long prompts through the plugin's GPU prompt block against the same prompts with the experts computed on the CPU.
#   tests/gpu_block_test.sh MODEL.gguf --llama-server GPU_BUILD_OF_LLAMA_SERVER [--tokens N] [--ctx N]
# The bug: a GPU backend may compute several nodes of the expert block with one fused kernel (CUDA: gate + up + GLU for Q4_K, Q5_K, Q6_K, Q8_0,
# IQ4_XS and NVFP4 weights) and asks the allocator to keep that kernel's inputs alive; our block did not ask, the result overwrote the weights being read, every
# value became NaN and the answer was garbage, silently. So this test needs a GPU build of llama-server (CUDA shows the bug; on Vulkan it checks that
# asking the backend changes no answer) and a MoE model whose expert weights are one of those types (a Q4_K_M file is). No GPU on the CI runners:
# it runs on a developer machine with a GPU, before a release; the parts that need no GPU are in tests/block_check_test.cpp.
# Three checks, on the default path (the result check is on, as shipped):
#   1. the tokens are the same as the stock server's (experts on the CPU there), for both long prompts
#   2. GPU blocks really ran, and none of them returned NaN / inf (no "returned NaN or inf" line: that line means the safety net had to step in)
#   3. no block had all tokens on the same experts
# GPU_BLOCK_EXPECT_RULES=1 (set it for a CUDA build with a Q4_K / Q5_K / Q6_K / Q8_0 / IQ4_XS / NVFP4 model): the stats must also say that the backend's
# allocation rules were applied; without them the fused kernel is not covered and the test would pass by luck of the allocator.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
[ $# -ge 1 ] && [ -f "$1" ] || { echo "usage: tests/gpu_block_test.sh MODEL.gguf --llama-server GPU_BUILD [--tokens N] [--ctx N]"; exit 1; }
KEEP=$(mktemp -d); trap 'rm -rf "$KEEP"' EXIT
# all expert layers on the CPU side (identity.sh's default --n-cpu-moe 999), the rest on the GPU: every long prompt goes through the GPU block
IDENT_KEEP="$KEEP" IDENT_PLUGIN_ENV="NJAE_STATS=1 ${GPU_BLOCK_PLUGIN_ENV:-}" "$HERE/tests/identity.sh" "$@" --long > "$KEEP/identity.out" 2>&1
RC=$?
tail -4 "$KEEP/identity.out"
LOG="$KEEP/plugin.log"; FAIL=0
[ -f "$LOG" ] || { echo "FAIL: no plugin server log (identity.sh exit $RC)"; cat "$KEEP/identity.out" | tail -20; exit 2; }
grep -E "njae: (WARNING|warning|GPU block|GPU blocks|long-prompt blocks)" "$LOG" | cut -c1-300
N=$(sed -n 's/.*long-prompt blocks computed on the GPU \([0-9][0-9]*\).*/\1/p' "$LOG" | tail -1)
if [ -z "$N" ] || [ "$N" -eq 0 ]; then echo "FAIL: no long-prompt block ran on the GPU (is this a GPU build, and are the prompts long enough?), so nothing was tested"; FAIL=1; fi
if grep -q "returned NaN or inf" "$LOG"; then echo "FAIL: a GPU block returned NaN or inf (the safety net stepped in: the answer is right, the GPU block is broken)"; FAIL=1; fi
if grep -q "picked the same" "$LOG"; then echo "FAIL: a block had all tokens on the same experts (broken values reached a router)"; FAIL=1; fi
if [ -n "${GPU_BLOCK_EXPECT_RULES:-}" ] && ! grep -q "allocation rule(s) of the GPU backend applied" "$LOG"; then
  echo "FAIL: GPU_BLOCK_EXPECT_RULES is set but the backend's allocation rules were not applied to the blocks"; FAIL=1; fi
if [ $RC -ne 0 ]; then echo "FAIL: the tokens differ from the stock server's (identity.sh exit $RC)"; FAIL=1; fi
# The safety net itself (critic 12-10): a deliberately spoiled result (MOE_CACHE_TEST_POISON_GPU_BLOCK=1: the first checked block gets a NaN) must be found,
# that block computed again on the CPU, and nothing broken may reach the next layer. Once for a whole block, once for a block split into parts with
# MOE_CACHE_GPU_COMPACT=1 (its own return path). The tokens are printed but not judged: one block computed on the CPU instead of the GPU may round
# differently from the stock server, which computes long prompts on the GPU too. GPU_BLOCK_SKIP_POISON=1 skips these three runs.
if [ -z "${GPU_BLOCK_SKIP_POISON:-}" ]; then
  # ENGINE-1975: "sum" spoils the SECOND check of the run, which in a split block is its GPU sum (router-weight multiply + expert sum): that sum must be
  # thrown away and the tail left to the CPU. Without NJAE_GPU_COMPACT: a compact split block returns before the GPU sum (it leaves the sum to the CPU), so with it
  # no sum ever ran on the GPU and the case could not pass (laptop RTX 4060 Vulkan run 12-31)
  for CASE in "whole|1|" "split|1|NJAE_GPU_CHUNKS=3 NJAE_GPU_COMPACT=1" "sum|2|NJAE_GPU_CHUNKS=3"; do
    NAME=${CASE%%|*}; REST=${CASE#*|}; PN=${REST%%|*}; EXTRA=${REST#*|}; K=$(mktemp -d)
    IDENT_KEEP="$K" IDENT_PLUGIN_ENV="NJAE_STATS=1 NJAE_TEST_POISON_GPU_BLOCK=$PN $EXTRA" "$HERE/tests/identity.sh" "$@" --long > "$K/identity.out" 2>&1
    PL="$K/plugin.log"; W=0; [ -f "$PL" ] && W=$(grep -c "WARNING: a long-prompt block computed on .* returned NaN or inf" "$PL")
    # critic-2 a691a7ac N1: a bad split SUM has its own warning (only the sum is redone) and sets no CPU-fallback reason (the block's rows are kept)
    WS=0; [ -f "$PL" ] && WS=$(grep -c "WARNING: the router-weight multiply and expert sum of a split long-prompt block computed on .* returned NaN or inf" "$PL")
    if [ "$NAME" = sum ]; then
      if [ "$W" -ne 0 ]; then echo "FAIL: poison (sum): a bad sum printed the whole-block warning ($W), which says the block is computed again on the CPU"; FAIL=1; fi
      if grep -q "latest reason: the GPU block's result had NaN or inf" "$PL" 2>/dev/null; then echo "FAIL: poison (sum): a bad sum set the CPU-fallback reason, though the block was kept"; FAIL=1; fi
      W=$WS
    elif [ "$WS" -ne 0 ]; then echo "FAIL: poison ($NAME): $WS sum warning(s) where no sum was spoiled"; FAIL=1; fi
    NP=$(sed -n 's/.*long-prompt blocks computed on the GPU \([0-9][0-9]*\) (in parts \([0-9][0-9]*\).*/\1 \2/p' "$PL" 2>/dev/null | tail -1)
    echo "poison ($NAME): $W warning(s), GPU blocks and parts: ${NP:-none}; $(grep '^identical prompts' "$K/identity.out")"
    grep "njae: GPU block check" "$PL" 2>/dev/null | cut -c1-200
    if [ "$W" -ne 1 ]; then echo "FAIL: poison ($NAME): expected exactly one NaN warning, got $W (the spoiled block was not found, or more blocks went bad)"; FAIL=1; fi
    # ENGINE-2019: the exit line names the kind of bad result: a whole or split block computed again, or only a split block's sum
    if [ "$NAME" = sum ]; then KIND="0 block(s) computed again on the CPU, 1 split-block sum(s) computed again on the CPU"; else KIND="1 block(s) computed again on the CPU, 0 split-block sum(s)"; fi
    if ! grep -q "GPU block check: 1 of .*: $KIND" "$PL" 2>/dev/null; then echo "FAIL: poison ($NAME): the stats line does not say \"$KIND\""; FAIL=1; fi
    if [ "$NAME" != sum ] && ! grep -q "latest reason: the GPU block's result had NaN or inf" "$PL" 2>/dev/null; then echo "FAIL: poison ($NAME): the CPU-fallback line does not name the NaN/inf reason"; FAIL=1; fi
    if grep -q "picked the same" "$PL" 2>/dev/null; then echo "FAIL: poison ($NAME): broken values reached the next layer (the CPU redo did not replace the spoiled result)"; FAIL=1; fi
    NB=${NP%% *}; NPARTS=${NP##* }
    if [ -z "$NB" ] || [ "$NB" -eq 0 ]; then echo "FAIL: poison ($NAME): no block ran on the GPU after the spoiled one"; FAIL=1; fi
    if [ "$NAME" != whole ] && { [ -z "$NPARTS" ] || [ "$NPARTS" -eq 0 ]; }; then echo "FAIL: poison (split): no block was computed in parts, so the split path was not tested"; FAIL=1; fi
    rm -rf "$K"
  done
fi
[ $FAIL -eq 0 ] && echo "gpu block test: PASS ($N blocks on the GPU)" || echo "gpu block test: FAIL"
exit $FAIL
