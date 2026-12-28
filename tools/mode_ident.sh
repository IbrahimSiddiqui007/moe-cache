#!/bin/bash
# mode_ident.sh MODEL.gguf [N_TOKENS]: bit-identity check of two plugin modes that must not change what is computed (only where data lives or how
# it is copied). The same 4 prompts (tests/ident.py) at temperature 0 / seed 42 through llama-server with the plugin, once per arm; the token ids
# of the two arms must be IDENTICAL, and each arm's server log must show the mode really ran (EFFECT, an extended regex), else the check proves
# nothing and fails with exit 2.
#   A="K=V ..."  B="K=V ..."   each arm's environment (on top of COMMON)
#   COMMON="K=V ..."           both arms (e.g. MOE_CACHE_SIZE_GIB=4 for a RAM cache smaller than the experts)
#   EFFECT='regex'             a line both logs must have (EFFECT_A / EFFECT_B for one arm each)
#   ARGS="..."                 extra llama-server arguments for both arms; NCMOE (default 999: every expert layer on the CPU), CTX (4096), PORT (8097)
#   PROFILE_SRC=FILE           a usage profile each arm gets its own fresh copy of (a run rewrites its profile at exit); unset = a new one
#   OUT=DIR                    keeps each arm's server log and token ids
# Examples:
#   eviction rule (CACHE-1874): COMMON=MOE_CACHE_SIZE_GIB=4 A=MOE_CACHE_POLICY=lru B="MOE_CACHE_POLICY=classlru MOE_CACHE_CLASSES=8" EFFECT='evictions=[1-9]' mode_ident.sh M.gguf
#   hybrid copy modes: A= B=MOE_CACHE_HYBRID_ASYNC=1 COMMON=MOE_CACHE_HYBRID=auto EFFECT='picks computed on the GPU' PROFILE_SRC=M.usage mode_ident.sh M.gguf
# Exit 0 = identical and both arms showed the effect; 1 = different; 2 = an arm did not show the effect (or no server came up).
set -e
HERE="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="$1"; N="${2:-100}"
[ -n "$MODEL" ] || { echo "usage: A=... B=... [COMMON=...] [EFFECT=regex] mode_ident.sh MODEL.gguf [N_TOKENS]" >&2; exit 2; }
LS="${LLAMA_SERVER:-llama-server}"; PORT=${PORT:-8097}
. "$HERE/bin/_moe_cache_env.sh"; moe_cache_load_env "$LS" "${MOE_CACHE_LIB:-$(moe_cache_pick_lib "$LS" "$HERE")}" auto
TMP=$(mktemp -d); trap 'kill $SPID 2>/dev/null || true; rm -rf "$TMP"' EXIT
for arm in A B; do
  ENVS="${!arm}"; EFF="EFFECT_$arm"; EFF="${!EFF:-$EFFECT}"
  if [ -n "$PROFILE_SRC" ]; then cp "$PROFILE_SRC" "$TMP/$arm.usage"; fi
  # shellcheck disable=SC2086  (COMMON / A / B / ARGS are word lists on purpose)
  env "${MOE_CACHE_LOAD[@]}" MOE_CACHE_PROFILE="$TMP/$arm.usage" MOE_CACHE_GGUF="$MODEL" MOE_CACHE_STATS=1 $COMMON $ENVS \
    "$LS" -m "$MODEL" -ngl 99 --n-cpu-moe ${NCMOE:-999} -c ${CTX:-4096} -np 1 -fa on --load-mode mmap --no-warmup --port $PORT --seed 42 $ARGS > "$TMP/$arm.log" 2>&1 & SPID=$!
  up=0
  for i in $(seq 600); do [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health)" = 200 ] && { up=1; break; }; sleep 2; done
  [ $up = 1 ] || { echo "arm $arm: the server did not come up (OUT=DIR keeps the log)"; [ -n "$OUT" ] && mkdir -p "$OUT" && cp "$TMP/$arm.log" "$OUT/"; exit 2; }
  python3 "$HERE/tests/ident.py" "$TMP/$arm.json" $PORT $N
  kill -INT $SPID; wait $SPID 2>/dev/null || true
  [ -n "$OUT" ] && mkdir -p "$OUT" && cp "$TMP/$arm.log" "$TMP/$arm.json" "$OUT/"
  echo "arm $arm (${ENVS:-no extra env}): $(grep -o 'moe-cache: graphs=.*' "$TMP/$arm.log" | tail -1)"
  if [ -n "$EFF" ] && ! grep -Eq "$EFF" "$TMP/$arm.log"; then echo "NO EFFECT: arm $arm's log has no line matching '$EFF': the check would prove nothing"; exit 2; fi
done
if cmp -s "$TMP/A.json" "$TMP/B.json"; then echo "IDENTICAL: B == A"; else echo "DIFFERENT: B != A"; exit 1; fi
