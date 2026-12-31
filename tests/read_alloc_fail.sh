#!/bin/bash
# CACHE-693 part 1: a read buffer or an expert id that fails is a failed REQUEST, not a dead server.
#   tests/read_alloc_fail.sh MODEL.gguf MODE      MODE = alloc (MOE_CACHE_TEST_FAIL_ALLOC: the Nth read buffer of the process cannot be allocated)
#                                                      or id    (MOE_CACHE_TEST_BAD_ID: the Nth expert group counts one pick past the last expert)
#                                                      or idreal (ENGINE-1970: the same group gets a REAL id past the last expert, MOE_CACHE_TEST_BAD_ID_REAL=1, with every pick
#                                                               of a token repeated (MOE_CACHE_TEST_DUP_IDS=8) and 4-token ubatches, so the op is one llama.cpp tiles itself
#                                                               from the executor path: before the fix it reached llama.cpp's GGML_ASSERT and the server died)
#                                                      or reffail (ENGINE-1977: MOE_CACHE_EXEC_CHECK=1 and MOE_CACHE_TEST_REF_FAIL: the Nth check's llama.cpp reference counts as
#                                                               failed; it must fail that graph, never count as a comparison, and leave the executor's output in place)
# Starts the server with the plugin and the experts on the CPU (private memory, so reads go through the buffers), sends 12 requests one after another.
# PASS: the server is still alive at the end, the log carries the plugin's own line for the failure (and no "stopping before" / abort line), and the LAST
# requests are answered (200): the failed request did not poison the next ones. The plugin's failure line must come AFTER the server is listening (the switch fired during a request, not while loading).
set -e
HERE="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="$1"; MODE="${2:-alloc}"; PORT=8098
LS="${LLAMA_SERVER:-llama-server}"
[ -f "$MODEL" ] || { echo "usage: tests/read_alloc_fail.sh MODEL.gguf alloc|id|idreal|reffail"; exit 1; }
XSW=""; XARG=""; GLINE="this graph is failed"
case "$MODE" in alloc) SW="MOE_CACHE_TEST_FAIL_ALLOC=${FAIL_N:-40}"; WANT="out of memory for";; id) SW="MOE_CACHE_TEST_BAD_ID=${FAIL_N:-6}"; WANT="expert pick(s) outside the expert tensor";;
  idreal) SW="MOE_CACHE_TEST_BAD_ID=${FAIL_N:-6}"; XSW="MOE_CACHE_TEST_BAD_ID_REAL=1 MOE_CACHE_TEST_DUP_IDS=8"; XARG="-b 4 -ub 4"; WANT="expert pick(s) outside the expert tensor";;
  reffail) SW="MOE_CACHE_TEST_REF_FAIL=${FAIL_N:-6}"; XSW="MOE_CACHE_EXEC_CHECK=1"; WANT="reference compute failed"; GLINE="not counted as a comparison";;
  *) echo "MODE alloc|id|idreal|reffail"; exit 1;; esac
TMP=$(mktemp -d); trap 'kill $SPID 2>/dev/null || true; [ -n "$IDENT_KEEP" ] && mkdir -p "$IDENT_KEEP" && cp "$TMP"/* "$IDENT_KEEP"/ 2>/dev/null; rm -rf "$TMP"' EXIT
if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$PORT/health"; then echo "port $PORT is already in use (a leftover server?)"; exit 1; fi
. "$HERE/bin/_moe_cache_env.sh"; moe_cache_load_env "$LS" "${MOE_CACHE_LIB:-$HERE/build/libggml-moe-cache.so}" "${METHOD:-auto}"
env "${MOE_CACHE_LOAD[@]}" MOE_CACHE_GGUF="$MODEL" MOE_CACHE_SIZE_GIB="${FAIL_CACHE_GIB:-0.2}" MOE_CACHE_EXEC=2 MOE_CACHE_LINUX_VIEW=0 MOE_CACHE_STATS=1 MOE_CACHE_TEST_ARM_FILE="$TMP/armed" "$SW" $XSW \
  "$LS" -m "$MODEL" ${DEVICE:+--device $DEVICE} -ngl 99 --n-cpu-moe 999 -c 4096 -np 1 -fa on --load-mode mmap --no-warmup --no-repack --port $PORT --seed 42 $XARG \
  > "$TMP/plugin.log" 2>&1 & SPID=$!
for i in $(seq 150); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health)" = 200 ] && break
  kill -0 $SPID 2>/dev/null || { echo "FAIL: the server died while starting"; tail -5 "$TMP/plugin.log"; exit 1; }
  sleep 2
done
touch "$TMP/armed"      # the switch was held back until now: the server is listening
ok=1; codes=""
for i in $(seq 12); do
  c=$(curl -s -o /dev/null -w '%{http_code}' --max-time 120 http://127.0.0.1:$PORT/v1/chat/completions -H 'content-type: application/json' \
      -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Name a color and a fruit, request $i.\"}],\"max_tokens\":24,\"temperature\":0}") || c=000
  codes="$codes $c"
done
echo "HTTP codes:$codes"
kill -0 $SPID 2>/dev/null || { echo "FAIL: the server is gone (crashed or stopped)"; ok=0; }
# the injected failure must land DURING a request (after the server is listening), not while the model loads; llama.cpp may retry the failed decode, so the request itself can still end 200
L=$(grep -n -m1 -E "listening on http" "$TMP/plugin.log" | cut -d: -f1); F=$(grep -n -m1 "$WANT" "$TMP/plugin.log" | cut -d: -f1)
[ -n "$L" ] && [ -n "$F" ] && [ "$F" -gt "$L" ] || { echo "FAIL: the switch did not fire during a request (listening line $L, plugin line $F): raise or lower FAIL_N"; ok=0; }
last=$(echo "$codes" | awk '{print $NF}'); [ "$last" = 200 ] || { echo "FAIL: the last request was not answered (the failure poisoned later requests)"; ok=0; }
# F6: the plugin's line for the cause is not enough (the buffer line is printed whether or not a graph was then failed): be_compute's "this graph is failed" line must follow it, after listening
G=$(awk -v l="${L:-0}" -v g="$GLINE" 'NR>l && index($0, g) {print NR; exit}' "$TMP/plugin.log")
[ -n "$G" ] || { echo "FAIL: no graph was failed after the server was listening (the failed read or id was not turned into a failed request)"; ok=0; }
grep -q "$WANT" "$TMP/plugin.log" || { echo "FAIL: the plugin did not print its line ($WANT)"; ok=0; }
if grep -qE "stopping before memory is overwritten|Aborted|SIGABRT" "$TMP/plugin.log"; then echo "FAIL: the server stopped itself"; ok=0; fi
kill $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true
if [ "$MODE" = reffail ]; then      # ENGINE-1977: the end line counts the failed reference apart, and the comparisons that did run all agreed
  grep -qE "checked [0-9]+, mismatches 0, the reference failed 1" "$TMP/plugin.log" || { echo "FAIL: the end line does not count one failed reference apart"; ok=0; }
fi
grep "njae:" "$TMP/plugin.log" | tail -4
[ $ok = 1 ] && echo PASS || { echo FAIL; exit 1; }
