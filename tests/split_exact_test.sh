#!/bin/bash
# SPLIT-SUM (12-14): a long-prompt block split into parts must give the same bits as the stock server. Starts the stock server, then the plugin with
# MOE_CACHE_GPU_CHUNKS=1 (whole block) and =N for each --parts value, and compares the first answer token's top-20 logprobs on the two long prompts of
# tests/ident.py (README slices) exactly. Before the fix, a split block left the claimed router-weight multiply and expert sum to the CPU: p0 moved by 0.29 on
# CUDA (Qwen3-30B-A3B Q4_K_M, laptop RTX 4060) at every part count, while the whole block matched stock. Needs a GPU build of llama-server and a model:
#   tests/split_exact_test.sh MODEL.gguf --llama-server PATH [--parts "4 32"] [--n-cpu-moe 999]
# Not in the quick suite (tools/run_quick_tests.sh NOT_QUICK). Exit 0 = every arm bit-identical to stock.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; MODEL="${1:-}"; shift || true
LS="${LLAMA_SERVER:-llama-server}"; PARTS="4 32"; NCMOE=999; PORT=8097
while [ $# -gt 0 ]; do case "$1" in --llama-server) LS=$2; shift 2;; --parts) PARTS=$2; shift 2;; --n-cpu-moe) NCMOE=$2; shift 2;; *) echo "unknown option $1"; exit 1;; esac; done
[ -f "$MODEL" ] || { echo "usage: tests/split_exact_test.sh MODEL.gguf --llama-server PATH [--parts \"4 32\"]"; exit 1; }
. "$HERE/bin/_moe_cache_env.sh"; moe_cache_load_env "$LS" "${MOE_CACHE_LIB:-$(moe_cache_pick_lib "$LS" "$HERE")}" "${METHOD:-auto}"
TMP=$(mktemp -d); SPID=""; trap '[ -n "$SPID" ] && kill $SPID 2>/dev/null; rm -rf "$TMP"' EXIT
COMMON=(-m "$MODEL" -ngl 99 --n-cpu-moe "$NCMOE" -c 8192 -np 1 -fa on --load-mode mmap --no-warmup --port $PORT --seed 42)
wait_up() { for i in $(seq 300); do [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health)" = 200 ] && return 0; sleep 2; done; echo "server did not start"; return 1; }
if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$PORT/health"; then echo "port $PORT is in use: stop that server first"; exit 1; fi
probe() {      # $1 = output file: the first token's top-20 logprobs for each long prompt
  python3 - "$1" "$PORT" "$HERE/README.md" <<'PY'
import json, sys, urllib.request
out, port, readme = sys.argv[1], sys.argv[2], sys.argv[3]
txt = open(readme).read().splitlines(True)
res = []
for a, b in [(0, 45), (40, 85)]:
    body = {"prompt": "Summarize this text in two sentences:\n\n" + "".join(txt[a:b])[:9000], "n_predict": 1, "temperature": 0, "seed": 42,
            "cache_prompt": False, "n_probs": 20, "post_sampling_probs": False}
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=3000))
    res.append({str(t["id"]): t["logprob"] for t in r["completion_probabilities"][0]["top_logprobs"]})
json.dump(res, open(out, "w"))
PY
}
arm() { local name=$1; shift; env "$@" "$LS" "${COMMON[@]}" > "$TMP/$name.log" 2>&1 & SPID=$!; wait_up || { tail -5 "$TMP/$name.log"; exit 1; }; probe "$TMP/$name.json"; kill $SPID; wait $SPID 2>/dev/null; SPID=""; }
echo "1 stock server"; arm stock X=1
fail=0
for k in 1 $PARTS; do
  echo "plugin, MOE_CACHE_GPU_CHUNKS=$k"; arm c$k "${MOE_CACHE_LOAD[@]}" MOE_CACHE_SIZE_GIB=auto MOE_CACHE_GGUF="$MODEL" MOE_CACHE_STATS=1 MOE_CACHE_GPU_CHUNKS=$k
  line=$(grep -o 'long-prompt blocks computed on the GPU [0-9]* (in parts [0-9]*' "$TMP/c$k.log" | tail -1)
  parts=$(echo "$line" | grep -o 'in parts [0-9]*' | grep -o '[0-9]*$'); blocks=$(echo "$line" | grep -o 'GPU [0-9]*' | grep -o '[0-9]*$')
  if [ -z "$blocks" ] || [ "$blocks" -eq 0 ]; then echo "FAIL: no long-prompt block ran on the GPU at CHUNKS=$k, so this proves nothing"; fail=1; continue; fi
  if [ "$k" -gt 1 ] && [ "${parts:-0}" -eq 0 ]; then echo "FAIL: CHUNKS=$k but no block was split"; fail=1; continue; fi
  grep -h "SPLIT-SUM" "$TMP/c$k.log" | head -1
  python3 - "$TMP/stock.json" "$TMP/c$k.json" "$k" "$blocks" "${parts:-0}" <<'PY' || fail=1
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
worst = 0.0
for i, (x, y) in enumerate(zip(a, b)):
    if set(x) != set(y):
        print(f"  prompt {i}: the top-20 token sets differ"); worst = float("inf"); continue
    d = max(abs(x[t] - y[t]) for t in x); worst = max(worst, d)
    print(f"  prompt {i}: max |logprob difference| {d:.6f}")
print(f"CHUNKS={sys.argv[3]} (GPU blocks {sys.argv[4]}, in parts {sys.argv[5]}): {'PASS' if worst == 0.0 else 'FAIL'}")
sys.exit(0 if worst == 0.0 else 1)
PY
done
echo "split exact test: $([ $fail = 0 ] && echo PASS || echo FAIL)"; exit $fail
