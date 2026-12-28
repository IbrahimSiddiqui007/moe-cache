#!/usr/bin/env bash
# CACHE-1523 T3 (R21 review a759214f finding 9): the long-prompt block with little GPU room, as after the PC's spill of 12-14 (327 MiB free, the block's
# weights 891 MiB). MOE_CACHE_GPU_BLOCK_CAP_MIB caps the room the block may use; the block must then run on the GPU in parts, not on the CPU, with the
# same tokens as the stock server (tests/gpu_block_test.sh does the token check). Needs a GPU build of llama-server and a MoE model; not in CI.
#   tests/gpu_squeeze_test.sh MODEL.gguf --llama-server GPU_BUILD [--tokens N]      (SQUEEZE_CAP_MIB, default 330)
HERE="$(cd "$(dirname "$0")/.." && pwd)"
CAP=${SQUEEZE_CAP_MIB:-330}
OUT=$(GPU_BLOCK_SKIP_POISON=1 GPU_BLOCK_PLUGIN_ENV="MOE_CACHE_GPU_BLOCK_CAP_MIB=$CAP ${GPU_BLOCK_PLUGIN_ENV:-}" "$HERE/tests/gpu_block_test.sh" "$@" 2>&1)
RC=$?
echo "$OUT" | tail -12
LINE=$(echo "$OUT" | grep "long-prompt blocks computed on the GPU" | tail -1)
PARTS=$(echo "$LINE" | sed -n 's/.*(in parts \([0-9][0-9]*\).*/\1/p')
NOMEM=$(echo "$LINE" | sed -n 's/.*too little free GPU memory: \([0-9][0-9]*\)).*/\1/p')
FAIL=0
[ $RC -eq 0 ] || { echo "FAIL: gpu_block_test failed (exit $RC)"; FAIL=1; }
[ -n "$PARTS" ] && [ "$PARTS" -gt 0 ] || { echo "FAIL: no block ran in parts at a ${CAP} MiB cap"; FAIL=1; }
[ "${NOMEM:-1}" -eq 0 ] || { echo "FAIL: ${NOMEM:-?} block(s) went to the CPU for lack of GPU memory at a ${CAP} MiB cap"; FAIL=1; }
echo "gpu squeeze test (cap ${CAP} MiB): parts ${PARTS:-none}, CPU for lack of memory ${NOMEM:-?}: $([ $FAIL -eq 0 ] && echo PASS || echo FAIL)"
exit $FAIL
