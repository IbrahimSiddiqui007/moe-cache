#!/bin/bash
# policy_ident.sh MODEL.gguf CACHE_GIB [N_TOKENS]: CACHE-1874 bit-identity check for the RAM expert cache's eviction rule. The same 4 prompts at temperature 0 /
# seed 42 through the plugin with every expert layer on the CPU and a RAM cache of CACHE_GIB (smaller than the experts, so experts are evicted and read
# again), once with MOE_CACHE_POLICY=lru and once with classlru (MOE_CACHE_CLASSES, default 8). The eviction rule decides only which expert stays in RAM,
# so the token ids must be IDENTICAL; each run's exit line (policy, hits, misses, evictions) is printed to show the cache really evicted.
# OUT=DIR keeps each run's server log and token ids. Exit 0 = identical and both runs evicted; 1 = different; 2 = a run did not evict (CACHE_GIB too big: the check would prove nothing).
set -e
HERE="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="$1"; GIB="$2"; N="${3:-100}"
[ -n "$MODEL" ] && [ -n "$GIB" ] || { echo "usage: policy_ident.sh MODEL.gguf CACHE_GIB [N_TOKENS]" >&2; exit 2; }
LS="${LLAMA_SERVER:-llama-server}"; PORT=${PORT:-8097}
. "$HERE/bin/_moe_cache_env.sh"; moe_cache_load_env "$LS" "${MOE_CACHE_LIB:-$(moe_cache_pick_lib "$LS" "$HERE")}" auto
TMP=$(mktemp -d); trap 'kill $SPID 2>/dev/null || true; rm -rf "$TMP"' EXIT
for pol in lru classlru; do
  env "${MOE_CACHE_LOAD[@]}" MOE_CACHE_PROFILE="$TMP/$pol.usage" MOE_CACHE_SIZE_GIB="$GIB" MOE_CACHE_GGUF="$MODEL" MOE_CACHE_STATS=1 \
    MOE_CACHE_POLICY=$pol MOE_CACHE_CLASSES=${MOE_CACHE_CLASSES:-8} \
    "$LS" -m "$MODEL" -ngl 99 --n-cpu-moe 999 -c ${CTX:-4096} -np 1 -fa on --load-mode mmap --no-warmup --port $PORT --seed 42 > "$TMP/$pol.log" 2>&1 & SPID=$!
  for i in $(seq 600); do [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health)" = 200 ] && break; sleep 2; done
  python3 "$HERE/tests/ident.py" "$TMP/$pol.json" $PORT $N
  kill -INT $SPID; wait $SPID 2>/dev/null || true
  [ -n "$OUT" ] && mkdir -p "$OUT" && cp "$TMP/$pol.log" "$TMP/$pol.json" "$OUT/"      # OUT=DIR keeps the server logs and token ids
  line=$(grep -o 'moe-cache: graphs=.*' "$TMP/$pol.log" | tail -1)
  echo "$pol: ${line:-no exit stats line (OUT=DIR keeps the log)}"
  ev=$(echo "$line" | grep -o 'evictions=[0-9]*' | cut -d= -f2)
  if [ -z "$ev" ] || [ "$ev" = 0 ]; then echo "NOT EVICTING: $pol had ${ev:-no} evictions: give a smaller CACHE_GIB"; exit 2; fi
done
if cmp -s "$TMP/lru.json" "$TMP/classlru.json"; then echo "IDENTICAL: classlru == lru"; else echo "DIFFERENT: classlru != lru"; exit 1; fi
