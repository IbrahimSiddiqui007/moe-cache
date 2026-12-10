#!/bin/bash
# LAUNCHER-1462 regression test: long prompts through the plugin's GPU prompt block against the same prompts with the experts computed on the CPU.
#   tests/gpu_block_test.sh MODEL.gguf --llama-server GPU_BUILD_OF_LLAMA_SERVER [--tokens N] [--ctx N]
# The bug: a GPU backend may compute several nodes of the expert block with one fused kernel (CUDA: gate + up + GLU for Q4_K, Q5_K, Q6_K, Q8_0 and
# IQ4_XS weights) and asks the allocator to keep that kernel's inputs alive; our block did not ask, the result overwrote the weights being read, every
# value became NaN and the answer was garbage, silently. So this test needs a GPU build of llama-server (CUDA shows the bug; on Vulkan it checks that
# asking the backend changes no answer) and a MoE model whose expert weights are one of those types (a Q4_K_M file is). No GPU on the CI runners:
# it runs on a developer machine with a GPU, before a release; the parts that need no GPU are in tests/block_check_test.cpp.
# Three checks, on the default path (the result check is on, as shipped):
#   1. the tokens are the same as the stock server's (experts on the CPU there), for both long prompts
#   2. GPU blocks really ran, and none of them returned NaN / inf (no "returned NaN or inf" line: that line means the safety net had to step in)
#   3. no block had all tokens on the same experts
# GPU_BLOCK_EXPECT_RULES=1 (set it for a CUDA build with a Q4_K / Q5_K / Q6_K / Q8_0 / IQ4_XS model): the stats must also say that the backend's
# allocation rules were applied; without them the fused kernel is not covered and the test would pass by luck of the allocator.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
[ $# -ge 1 ] && [ -f "$1" ] || { echo "usage: tests/gpu_block_test.sh MODEL.gguf --llama-server GPU_BUILD [--tokens N] [--ctx N]"; exit 1; }
KEEP=$(mktemp -d); trap 'rm -rf "$KEEP"' EXIT
# all expert layers on the CPU side (identity.sh's default --n-cpu-moe 999), the rest on the GPU: every long prompt goes through the GPU block
IDENT_KEEP="$KEEP" IDENT_PLUGIN_ENV="MOE_CACHE_STATS=1 ${GPU_BLOCK_PLUGIN_ENV:-}" "$HERE/tests/identity.sh" "$@" --long > "$KEEP/identity.out" 2>&1
RC=$?
tail -4 "$KEEP/identity.out"
LOG="$KEEP/plugin.log"; FAIL=0
[ -f "$LOG" ] || { echo "FAIL: no plugin server log (identity.sh exit $RC)"; cat "$KEEP/identity.out" | tail -20; exit 2; }
grep -E "moe-cache: (WARNING|warning|GPU block|GPU blocks|long-prompt blocks)" "$LOG" | cut -c1-300
N=$(sed -n 's/.*long-prompt blocks computed on the GPU \([0-9][0-9]*\).*/\1/p' "$LOG" | tail -1)
if [ -z "$N" ] || [ "$N" -eq 0 ]; then echo "FAIL: no long-prompt block ran on the GPU (is this a GPU build, and are the prompts long enough?), so nothing was tested"; FAIL=1; fi
if grep -q "returned NaN or inf" "$LOG"; then echo "FAIL: a GPU block returned NaN or inf (the safety net stepped in: the answer is right, the GPU block is broken)"; FAIL=1; fi
if grep -q "picked the same" "$LOG"; then echo "FAIL: a block had all tokens on the same experts (broken values reached a router)"; FAIL=1; fi
if [ -n "${GPU_BLOCK_EXPECT_RULES:-}" ] && ! grep -q "allocation rule(s) of the GPU backend applied" "$LOG"; then
  echo "FAIL: GPU_BLOCK_EXPECT_RULES is set but the backend's allocation rules were not applied to the blocks"; FAIL=1; fi
if [ $RC -ne 0 ]; then echo "FAIL: the tokens differ from the stock server's (identity.sh exit $RC)"; FAIL=1; fi
[ $FAIL -eq 0 ] && echo "gpu block test: PASS ($N blocks on the GPU)" || echo "gpu block test: FAIL"
exit $FAIL
