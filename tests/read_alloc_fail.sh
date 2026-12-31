#!/bin/bash
# CACHE-693 part 1: a read buffer or an expert id that fails is a failed REQUEST, not a dead server.
#   tests/read_alloc_fail.sh MODEL.gguf MODE      MODE = alloc (MOE_CACHE_TEST_FAIL_ALLOC: the Nth read buffer of the process cannot be allocated)
#                                                      or id    (MOE_CACHE_TEST_BAD_ID: the Nth expert group counts one pick past the last expert)
#                                                      or idreal (ENGINE-1970: the same group gets a REAL id past the last expert, MOE_CACHE_TEST_BAD_ID_REAL=1, with every pick
#                                                               of a token repeated (MOE_CACHE_TEST_DUP_IDS=8) and 4-token ubatches, so the op is one llama.cpp tiles itself
#                                                               from the executor path: before the fix it reached llama.cpp's GGML_ASSERT and the server died)
#                                                      or reffail (ENGINE-1977: MOE_CACHE_EXEC_CHECK=1 and MOE_CACHE_TEST_REF_FAIL: the Nth check's llama.cpp reference counts as
#                                                               failed; it must fail that graph, never count as a comparison, and leave the executor's output in place)
#                                                      or hybcpu (ENGINE-1971..1974, needs a GPU device: DEVICE=Vulkan0 on lavapipe): a first run without the switch writes a usage
#                                                               profile, then MOE_CACHE_HYBRID=HYB_MIB (default 256) with MOE_CACHE_HYBRID_PERSIST=1 and MOE_CACHE_TEST_HYB_CPU_FAIL:
#                                                               the Nth CPU step between a hybrid group's projections fails; that graph must fail (not be reported complete), later
#                                                               requests run on with the kept GPU graphs (prompt and decode shapes alternate: replaced entries free the old ones), and NJAE_TEST_HYB_PG_BAD (PG_N, default 40) sends one reuse down the rebuild path
# Starts the server with the plugin and the experts on the CPU (private memory, so reads go through the buffers), sends 12 requests one after another.
# PASS: the server is still alive at the end, the log carries the plugin's own line for the failure (and no "stopping before" / abort line), and the LAST
# requests are answered (200): the failed request did not poison the next ones. The plugin's failure line must come AFTER the server is listening (the switch fired during a request, not while loading).
set -e
HERE="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="$1"; MODE="${2:-alloc}"; PORT=8098
LS="${LLAMA_SERVER:-llama-server}"
[ -f "$MODEL" ] || { echo "usage: tests/read_alloc_fail.sh MODEL.gguf alloc|id|idreal|reffail|hybcpu"; exit 1; }
XSW=""; XARG=""; GLINE="this graph is failed"
case "$MODE" in alloc) SW="MOE_CACHE_TEST_FAIL_ALLOC=${FAIL_N:-40}"; WANT="out of memory for";; id) SW="MOE_CACHE_TEST_BAD_ID=${FAIL_N:-6}"; WANT="expert pick(s) outside the expert tensor";;
  idreal) SW="MOE_CACHE_TEST_BAD_ID=${FAIL_N:-6}"; XSW="MOE_CACHE_TEST_BAD_ID_REAL=1 MOE_CACHE_TEST_DUP_IDS=8"; XARG="-b 4 -ub 4"; WANT="expert pick(s) outside the expert tensor";;
  reffail) SW="MOE_CACHE_TEST_REF_FAIL=${FAIL_N:-6}"; XSW="MOE_CACHE_EXEC_CHECK=1"; WANT="reference compute failed"; GLINE="not counted as a comparison";;
  hybcpu) SW="MOE_CACHE_TEST_HYB_CPU_FAIL=${FAIL_N:-6}"; XSW="NJAE_HYBRID=${HYB_MIB:-256} NJAE_HYBRID_PERSIST=1 NJAE_TEST_HYB_PG_BAD=${PG_N:-40}"; WANT="the CPU part of a hybrid group failed"; GLINE="this graph is failed, not reported complete";;
  *) echo "MODE alloc|id|idreal|reffail|hybcpu"; exit 1;; esac
TMP=$(mktemp -d); trap 'kill $SPID 2>/dev/null || true; [ -n "$IDENT_KEEP" ] && mkdir -p "$IDENT_KEEP" && cp "$TMP"/* "$IDENT_KEEP"/ 2>/dev/null; rm -rf "$TMP"' EXIT
if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$PORT/health"; then echo "port $PORT is already in use (a leftover server?)"; exit 1; fi
. "$HERE/bin/_moe_cache_env.sh"; moe_cache_load_env "$LS" "${MOE_CACHE_LIB:-$HERE/build/libggml-moe-cache.so}" "${METHOD:-auto}"
if [ "$MODE" = hybcpu ]; then       # the bank is chosen from a usage profile: one plain run writes it (saved when the server stops)
  XSW="$XSW NJAE_PROFILE=$TMP/profile.bin"
  env "${MOE_CACHE_LOAD[@]}" MOE_CACHE_GGUF="$MODEL" MOE_CACHE_SIZE_GIB="${FAIL_CACHE_GIB:-0.2}" MOE_CACHE_PROFILE="$TMP/profile.bin" \
    "$LS" -m "$MODEL" ${DEVICE:+--device $DEVICE} -ngl 99 --n-cpu-moe 999 -c 4096 -np 1 -fa on --load-mode mmap --no-warmup --no-repack --port $PORT --seed 42 \
    > "$TMP/profile_run.log" 2>&1 & PPID2=$!
  for i in $(seq 150); do [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health)" = 200 ] && break; kill -0 $PPID2 2>/dev/null || break; sleep 2; done
  for i in 1 2 3 4; do curl -s -o /dev/null --max-time 120 http://127.0.0.1:$PORT/v1/chat/completions -H 'content-type: application/json' \
      -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Write two sentences about rivers, take $i.\"}],\"max_tokens\":48,\"temperature\":0}" || true; done
  kill $PPID2 2>/dev/null || true; wait $PPID2 2>/dev/null || true
  [ -s "$TMP/profile.bin" ] || { echo "FAIL: the first run wrote no usage profile"; tail -5 "$TMP/profile_run.log"; exit 1; }
fi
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
if [ "$MODE" = hybcpu ]; then       # the bank ran (groups split between GPU and CPU), and the failed group is counted
  grep -q "njae: hybrid: GPU bank of" "$TMP/plugin.log" || { echo "FAIL: no hybrid bank (the test measured the plain plugin)"; ok=0; }
  grep -qE "njae: hybrid: [1-9][0-9]* groups whose CPU part failed" "$TMP/plugin.log" || { echo "FAIL: the end line does not count the failed CPU part"; ok=0; }
  # critic-2 a691a7ac N3: NJAE_TEST_HYB_PG_BAD sends one kept graph down the rebuild path (ENGINE-1973); prompt and decode shapes alternate, so entries
  # of the old shape are freed and replaced (ENGINE-1974, with the async guard of ENGINE-1972 on every call); the end line counts both. ENGINE-2019:
  # "replaced" no longer counts the forced rebuild (that is "rebuilt"), so replaced >= 1 shows a real shape change
  # critic-2 981a50fa N3: the test switch fires on exactly one reuse (mc_readfail.h, one-shot), and nothing else should rebuild a kept graph of the same
  # shape, so exactly 1 rebuilt: a forced rebuild cannot then pass as a shape change, and a stray rebuild shows up
  grep -qE ", 1 kept GPU graphs rebuilt because the block's inputs changed" "$TMP/plugin.log" || { echo "FAIL: not exactly 1 kept graph rebuilt (the one NJAE_TEST_HYB_PG_BAD forces): $(grep -oE '[0-9]+ kept GPU graphs rebuilt' "$TMP/plugin.log" | tail -1)"; ok=0; }
  grep -qE "[1-9][0-9]* kept GPU graphs replaced for a new shape" "$TMP/plugin.log" || { echo "FAIL: no kept graph was replaced for a new shape (prompt and decode did not alternate?)"; ok=0; }
fi
if [ "$MODE" = reffail ]; then      # ENGINE-1977: the end line counts the failed reference apart, and the comparisons that did run all agreed
  grep -qE "checked [0-9]+, mismatches 0, the reference failed 1" "$TMP/plugin.log" || { echo "FAIL: the end line does not count one failed reference apart"; ok=0; }
fi
grep "njae:" "$TMP/plugin.log" | tail -4
[ $ok = 1 ] && echo PASS || { echo FAIL; exit 1; }
