#!/usr/bin/env python3
"""tools/conversation_bench.py (TEST-699) against a fake llama-server (no model): the history grows turn by turn, the conversation stops before the context
limit, the server's timings are read, the per-depth-band numbers add up, stock and plugin servers are run in A B B A order, the plugin's counters are
read per turn, and the record validates against docs/reference/bench-record.schema.json.
   python3 tests/conversation_bench_test.py"""
import hashlib, http.server, json, os, signal, socketserver, sys, tempfile, threading

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
sys.path.insert(0, os.path.join(HERE, "bin"))
import conversation_bench as cb  # noqa: E402
import moe_cache_record as rr  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

ORDER = []           # which server answered, in order


def toks(m, div=4):
    return len(m["content"]) // div + 8


class Fake(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    def log_message(self, *a): pass

    def do_GET(self):
        if self.path == "/props":
            pr = {"default_generation_settings": {"n_ctx": self.server.n_ctx}}
            if getattr(self.server, "template", None) is not None:
                pr["chat_template"] = self.server.template
            if getattr(self.server, "levels", None) is not None:
                pr["chat_template_caps"] = {"reasoning_effort_levels": self.server.levels}
            b = json.dumps(pr).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        else:
            self.send_response(404); self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        s = self.server
        div = getattr(s, "tok_div", 4)
        if self.path == "/tokenize":                      # llama-server's tokenizer endpoint (a server without it answers 404)
            if getattr(s, "no_tokenize", False):
                self.send_response(404); self.end_headers(); return
            b = json.dumps({"tokens": list(range(len(body.get("content", "")) // div))}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            return
        s.requests.append(body)
        ORDER.append(s.name)
        msgs = body["messages"]
        total = sum(toks(m, div) for m in msgs)
        if getattr(s, "llama_rule", False):               # llama.cpp: refuses only a prompt over the context, with this message
            if total > s.n_ctx:
                s.refused = getattr(s, "refused", 0) + 1
                b = json.dumps({"error": {"code": 400, "message": f"the request ({total} tokens) exceeds the available context size ({s.n_ctx} tokens), try increasing it", "type": "exceed_context_size_error"}}).encode()
                self.send_response(400); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b); return
        elif total + body["max_tokens"] > s.n_ctx:
            self.send_response(400); self.end_headers(); self.wfile.write(b'{"error":"exceeds the context"}'); return
        common = 0
        for a, b in zip(s.last, msgs):
            if a != b:
                break
            common += toks(b, div)
        pn = total - common
        answer = f"Answer {len(msgs)}: " + "word " * (120 if getattr(s, "long_answer", False) else 30)      # TOOLS-1562: long_answer makes every answer over 400 characters
        pred = body["max_tokens"] // 2
        short_from = getattr(s, "short_from", None)       # TEST-1184: from this depth the model answers in 4 tokens, unless ignore_eos forces the full length
        if short_from is not None and body.get("ignore_eos"):
            pred = body["max_tokens"]
        elif short_from is not None and total >= short_from:
            pred = 4
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        se = getattr(s, "stream_error", False)              # CACHE-2039: llama-server's mid-request failure after HTTP 200, in the shapes a client can meet
        if se:
            self.wfile.write({True: b'data: {"error":{"code":500,"message":"Compute error.","type":"server_error"}}\n\n',
                              "after_content": b'data: {"choices":[{"delta":{"content":"Partial"}}]}\n\ndata: {"error":{"message":"Compute error."}}\n\n',
                              "bare": b'{"error":{"code":500,"message":"Compute error."}}\n',
                              "malformed": b'data: {"error":{"message":"Compute err\n\n',
                              "body": b'{\n  "error": {\n    "message": "Compute error."\n  }\n}\n',
                              "ctx": b'data: {"error":{"code":400,"message":"the request (9000 tokens) exceeds the available context size (4096 tokens), try increasing it","type":"exceed_context_size_error"}}\n\n'}[se])
            return
        pieces = [{"content": answer[:20]}, {"content": answer[20:]}]
        if getattr(s, "think_in_text", False):             # INKLING-THINK: a server that does not split the thinking off: it arrives inside content
            pieces = [{"content": "<think>hmm</think>"}] + pieces
        if getattr(s, "always_think", False):              # INKLING-THINK: a server whose template ignores thinking off: reasoning, then the answer
            pieces = [{"reasoning_content": "thinking " * 20}] + pieces
        if getattr(s, "effort_think", False) and "reasoning_effort" not in (body.get("chat_template_kwargs") or {}):
            pieces = [{"reasoning_content": "thinking " * 20}] * 2       # INKLING-1250: the model thinks until the cap and never answers
            pred = body["max_tokens"]
        for piece in pieces:
            self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": piece}]}).encode() + b"\n\n"); self.wfile.flush()
        tm = {"prompt_n": pn, "cache_n": common, "prompt_ms": pn / s.p_tps * 1000, "prompt_per_second": s.p_tps, "predicted_n": pred,
              "predicted_ms": max(pred - 1, 1) / s.d_tps * 1000, "predicted_per_second": s.d_tps}     # TEST-1184: as llama-server: the first token comes with the prompt pass
        self.wfile.write(b"data: " + json.dumps({"choices": [], "timings": tm, "usage": {"prompt_tokens": total, "completion_tokens": pred}}).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")
        s.last = msgs + [{"role": "assistant", "content": answer}]


class Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    short_from = None                 # TEST-1184: from this depth the fake answers in 4 tokens, unless the request carries ignore_eos


def start(name, n_ctx, p_tps, d_tps):
    s = Srv(("127.0.0.1", 0), Fake)
    s.name, s.n_ctx, s.p_tps, s.d_tps, s.requests, s.last = name, n_ctx, p_tps, d_tps, [], []
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_address[1]}"


quiet = lambda *a, **k: None

# ---- the script is fixed by its seed
t1, t2, t3 = cb.make_turn(42, 5), cb.make_turn(42, 5), cb.make_turn(43, 5)
check(t1 == t2 and t1["text"] != t3["text"], "the same seed and turn give the same user message; another seed another one")
kinds = {cb.make_turn(7, i)["kind"] for i in range(60)}
check({"followup", "code", "tool_output"} <= kinds, f"the script mixes small follow-ups and big pastes ({sorted(kinds)})")

# ---- one conversation up to the context limit
A, ua = start("A", 4096, 100.0, 10.0)
run = cb.run_conversation(ua, "stock", 4096, 32, 42, "", "m", 30, None, None, None, False, False, quiet)
turns = run["turns"]
check(len(turns) >= 4 and run["stop_reason"] == "context full", f"it stops because the context is full ({len(turns)} turns, {run['stop_reason']})")
check(run["final_depth"] <= 4096 and all(t["error"] is None for t in turns), f"it never passes the limit (final depth {run['final_depth']} of 4096) and no request failed")
check([len(r["messages"]) for r in A.requests] == [2 + 2 * i for i in range(len(turns))], "the history grows by one user and one assistant message per turn")
check(all(turns[i + 1]["depth_before"] > turns[i]["depth_after"] for i in range(len(turns) - 1)), "each turn starts deeper than the last one ended")
check(all(turns[i + 1]["cache_n"] >= turns[i]["depth_after"] - 8 for i in range(len(turns) - 1)), "the earlier history comes from the cache (cache_n of the fake server)")
check(all(t["prompt_tps"] == 100.0 and t["decode_tps"] == 10.0 for t in turns), "the server's timings are read (prompt 100, decode 10 tok/s)")
check(sum(b["turns"] for b in run["bands"]) == len(turns) and len(run["bands"]) == 4, "every turn is in exactly one of the four depth bands")
big = [b for b in run["bands"] if b["prompt_turns"]]
check(big and all(abs(b["prompt_tps"] - 100.0) < 0.05 and abs(b["decode_tps"] - 10.0) < 0.05 for b in big if b["decode_tps"]), "band speeds are the weighted means of the turns (100 and 10 here)")
check(all(b["cache_reuse_pct"] is None or 0 <= b["cache_reuse_pct"] <= 100 for b in run["bands"]), "cache reuse per band is a percentage")

# ---- the server's own context caps --ctx
B, ub = start("B", 2048, 100.0, 10.0)
rc = cb.main(["run", "--url", ub, "--arm", "moe-cache", "--ctx", "100000", "--max-tokens", "16", "--out", os.path.join(tempfile.mkdtemp(), "r.json")])
check(rc == 0 and max(r["max_tokens"] for r in B.requests) == 16 and B.last, "--ctx above the server's n_ctx is cut to it (the conversation still runs)")

# ---- stock and plugin servers, A B B A, then the record
ORDER.clear()
S, us = start("stock", 4096, 100.0, 10.0)
P, up = start("plugin", 4096, 200.0, 20.0)
out = tempfile.mkdtemp()
rc = cb.main(["ab", "--stock-url", us, "--plugin-url", up, "--out-dir", out, "--ctx", "4096", "--max-tokens", "32", "--command-line", "llama-server -c 4096 -ngl 99"])
k = len(ORDER) // 4
seq = [ORDER[i * k] for i in range(4)]
check(rc == 0 and len(ORDER) == 4 * k and all(len(set(ORDER[i * k:(i + 1) * k])) == 1 for i in range(4)) and seq == ["stock", "plugin", "plugin", "stock"], f"the order is stock, plugin, plugin, stock ({seq})")
rec = json.load(open(os.path.join(out, "record.json")))
check(rr.validate(rec, rr.load_schema()) == [], "the record validates against docs/reference/bench-record.schema.json")
check([r["arm"] for r in rec["runs"]] == ["stock", "moe-cache", "moe-cache", "stock"], "the record keeps the runs in the order they were played")
check(len(rec["runs"]) == 4 and all("turns" in r and "bands" in r for r in rec["runs"]), "four runs, each with its per-turn and per-band numbers")
check(set(rec["summary"]) == {"stock", "moe-cache"} and rec["protocol"]["order"] == "ABBA" and rec["protocol"]["prompt_tokens"] > 3000, "summary per arm, ABBA and the depth reached are in the record")
check(abs(rec["summary"]["stock"]["decode_tps"] - 10.0) < 0.05 and abs(rec["summary"]["moe-cache"]["decode_tps"] - 20.0) < 0.05, "whole-run decode speeds per arm (10 and 20 here)")
runs = [json.load(open(os.path.join(out, f))) for f in sorted(os.listdir(out)) if f[0].isdigit()]
tab = cb.band_table(runs)
check("2.00x" in tab and "stock prompt tok/s" in tab and "moe-cache decode tok/s" in tab, "the band table puts the arms side by side with their ratio (2.00x)")
rc2 = cb.main(["assemble"] + [os.path.join(out, f) for f in sorted(os.listdir(out)) if f[0].isdigit()] + ["--out", os.path.join(out, "again.json")])
check(rc2 == 0 and os.path.exists(os.path.join(out, "again.json")), "assemble builds the same kind of record from the run files")

# ---- the plugin's counters per turn (a SIGUSR1 handler plays the plugin)
if os.name != "nt":
    log = os.path.join(tempfile.mkdtemp(), "server.err.log")
    state = {"n": 0}
    def on_usr1(sig, frm):
        state["n"] += 1
        with open(log, "a") as f:
            f.write("moe-cache-stats " + json.dumps({"hits_dec": 10 * state["n"], "misses_dec": 2 * state["n"], "hits": 0, "misses": 0}) + "\n")
    open(log, "w").close()
    old = signal.signal(signal.SIGUSR1, on_usr1)
    try:
        C, uc = start("C", 4096, 100.0, 10.0)
        st = cb.Stats(os.getpid(), log)
        r3 = cb.run_conversation(uc, "moe-cache", 4096, 32, 42, "", "m", 30, st, 5, None, False, False, quiet)
        check(all(t["hits_dec"] == 10 and t["misses_dec"] == 2 for t in r3["turns"]), "hits_dec and misses_dec of each turn are the difference of two snapshots (10 and 2 here)")
        check(any(b["hit_rate_dec_pct"] == 83.3 for b in r3["bands"]), "the band hit rate is hits / (hits + misses) (83.3 %)")
    finally:
        signal.signal(signal.SIGUSR1, old)
else:
    print("  skip the plugin counter test (needs SIGUSR1)")
no = cb.run_conversation(ua, "stock", 4096, 32, 42, "", "m", 30, None, 3, None, False, False, quiet)
check(all(t["hits_dec"] is None for t in no["turns"]) and all(b["hit_rate_dec_pct"] is None for b in no["bands"]), "without the plugin's counters the hit rate is empty, not guessed")

# ---- a server that fails ends the conversation with the reason, it does not hang
D, ud = start("D", 4096, 100.0, 10.0)
D.n_ctx = 100            # every request is refused with HTTP 400
bad = cb.run_conversation(ud, "stock", 4096, 32, 42, "", "m", 30, None, None, None, False, False, quiet)
check(bad["stop_reason"].startswith("error: HTTP 400") and len(bad["turns"]) == 1, "an HTTP error ends the run with its reason")
E, _eu = start("err", 4096, 100.0, 10.0)
for _k, _want in ((True, "stream error: Compute error."), ("after_content", "stream error: Compute error."), ("bare", "stream error: Compute error."),
                  ("malformed", "stream error: unparsed event: "), ("body", "stream error: Compute error.")):
    E.stream_error = _k
    _r = cb.chat(_eu, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}, None, 30)
    check(str(_r["error"]).startswith(_want) and (_r["text"] == ("Partial" if _k == "after_content" else "")),
          f"CACHE-2039: {_k}: a server error after HTTP 200 is an error turn, not an empty answer ({_r['error']!r}, text {_r['text']!r})")
E.stream_error = "ctx"
_r = cb.chat(_eu, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}, None, 30)
check(cb.is_context_error(_r["error"]) and not cb.is_context_error("stream error: Compute error."), f"CACHE-2039 (critic 4): a streamed context refusal is 'context full', like the HTTP 400 ({_r['error']!r})")
_st = cb.answer_stats([{"turn": 1, "error": "stream error: Compute error."}, {"turn": 2, "error": "HTTP 500: x"}, {"turn": 4, "error": "TimeoutError: timed out"}, {"turn": 3, "error": None, "predicted_n": 40, "answer_chars": 90}])
check(_st["stream_error_turns"] == 1 and _st["http_error_turns"] == 1 and _st["other_error_turns"] == 1 and _st["error_turns"] == 3, f"CACHE-2039 (critic 5): stream and HTTP error turns counted apart ({_st})")


# ---- full metrics (owner's rule): resource peaks, load time, disk reads, per-run settings; stock hit rate is n/a, not a dash
E_srv, ue = start("E", 4096, 100.0, 10.0)
slog = os.path.join(tempfile.mkdtemp(), "server.log")
open(slog, "w").write("llm_load_print_meta: n_layer          = 48\nload_tensors: offloaded 49/49 layers to GPU\nVulkan0 model buffer size = 5000.00 MiB\nVulkan0 KV buffer size = 600.00 MiB\n")
out2 = tempfile.mkdtemp()
cmdfile = os.path.join(out2, "cmd.txt")
open(cmdfile, "w", encoding="utf-8-sig").write("env MOE_CACHE_STATS_SIGNAL=1 llama-server -m \"C:\\my models\\x.gguf\" -c 4096 -ub 2048 --n-cpu-moe 30 -ngl 99\n")
rc = cb.main(["run", "--url", ue, "--arm", "stock", "--ctx", "4096", "--max-tokens", "32", "--max-turns", "6", "--monitor-pid", str(os.getpid()),
              "--command-line", "@" + cmdfile, "--server-log", slog, "--load-s", "42.5",
              "--out", os.path.join(out2, "1-stock.json")])
rs = json.load(open(os.path.join(out2, "1-stock.json")))
check(rc == 0 and rs["load_s"] == 42.5 and rs["settings"]["ctx"] == 4096 and rs["settings"]["ubatch"] == 2048 and rs["settings"]["n_cpu_moe"] == 30, "load time and the run's own settings (ctx, ub, n-cpu-moe) are stored")
check(rs["settings"]["gpu_expert_layers"] == 18 and rs["settings"]["environment"].get("MOE_CACHE_STATS_SIGNAL") == "1", "GPU expert layers come from n_layer in the server log (48 - 30) and the env prefix is kept")
check(isinstance(rs["monitor"]["process_ram_peak_mib"], (int, float)) and rs["monitor"]["samples"] >= 1, "resource peaks are sampled with the bench-report sampler (process RAM here)")
if os.name != "nt":
    log2 = os.path.join(tempfile.mkdtemp(), "server.err.log"); n2 = {"n": 0}
    def on2(sig, frm):
        n2["n"] += 1
        open(log2, "a").write("moe-cache-stats " + json.dumps({"hits_dec": 10 * n2["n"], "misses_dec": 2 * n2["n"], "read_bytes": 2_000_000_000 * n2["n"]}) + "\n")
    open(log2, "w").close(); old2 = signal.signal(signal.SIGUSR1, on2)
    try:
        F, uf = start("F", 4096, 200.0, 20.0)
        rp = cb.run_conversation(uf, "moe-cache", 4096, 32, 42, "", "m", 30, cb.Stats(os.getpid(), log2), 4, None, False, False, quiet)
        check(all(t["read_gb"] == 2.0 for t in rp["turns"]) and rp["logical_expert_gb"] == 8.0 and "disk_read_gb" not in rp, "logical expert reads per turn and per run come from the plugin's read_bytes counter (2 GB per turn here)")
        runs3 = [rs, rp, dict(rp), dict(rs)]
        for r in runs3: r.setdefault("settings", None)
        ns = type("A", (), dict(model=None, llama_server=None, backend=None, model_url=None, command_line=None, server_cmd=None, baseline=None, other_programs=None, cache=None))()
        rec3 = cb.build_record(runs3, ns)
        check(rr.validate(rec3, rr.load_schema()) == [], "a record with monitor, settings and disk reads still validates")
        e0, e1 = rec3["runs"][0], rec3["runs"][1]
        check(isinstance(e0["process_ram_peak_mib"], (int, float)) and e0["load_s"] == 42.5, "the stock run carries its peaks and load time")
        check(e1["logical_expert_gb"] == 8.0 and e1["hit_rate_dec_pct"] == 83.3, "the plugin run carries logical reads and the decode hit rate")
        check(e0["hit_rate_dec_pct"] == "n/a (no cache)", "the stock run's hit rate is n/a (no cache) in the record")
        tab3 = cb.band_table(runs3)
        check("n/a (no cache)" in tab3 and "moe-cache hit rate %" in tab3, "the stock hit-rate cells in the band table say n/a (no cache), not a dash")
        check("n/a (no cache)" in cb.turn_table(rs), "the stock per-turn table says n/a (no cache)")
        check(rec3["runs"][0]["settings"]["ctx"] == 4096 and "settings in this record" in " ".join(rec3["notes"]), "per-run settings and the note on where the record's settings come from are in the record")
    finally:
        signal.signal(signal.SIGUSR1, old2)

# ---- the record names the plugin the moe-cache server ran (its MOE_CACHE_LIB), not a DLL found by a file search; --version is read from stderr too
mc_lib = dict(rs, arm="moe-cache", settings=dict(rs["settings"], environment=dict(rs["settings"]["environment"], MOE_CACHE_LIB="C:\\kit\\ggml-moe-cache-api3.dll")))
ns4 = type("A", (), dict(model=None, llama_server=None, backend=None, model_url=None, command_line=None, server_cmd=None, baseline=None, other_programs=None, cache=None))()
rec4 = cb.build_record([dict(rs), mc_lib, dict(mc_lib), dict(rs)], ns4)
check(rec4["software"]["plugin_file"] == "ggml-moe-cache-api3.dll" and rec4["software"]["plugin_sha256_prefix"] == rr.NR,
      f"plugin_file comes from the njae run's NJAE_LIB, hash not recorded when the file is not on this machine ({rec4['software']['plugin_file']})")
real_lib = os.path.join(tempfile.mkdtemp(), "ggml-moe-cache-api3.dll"); open(real_lib, "wb").write(b"plugin bytes")
mc_real = dict(mc_lib, settings=dict(mc_lib["settings"], environment=dict(mc_lib["settings"]["environment"], MOE_CACHE_LIB=real_lib)))
rec5 = cb.build_record([dict(rs), mc_real, dict(mc_real), dict(rs)], ns4)
check(rec5["software"]["plugin_file"] == "ggml-moe-cache-api3.dll" and rec5["software"]["plugin_sha256_prefix"] == hashlib.sha256(b"plugin bytes").hexdigest()[:12],
      "plugin_file and its hash come from the DLL the server ran when it exists here")
check(rr.validate(rec4, rr.load_schema()) == [] and rr.validate(rec5, rr.load_schema()) == [], "both records still validate")
rec6 = cb.build_record([dict(rs), dict(rs)], ns4)
# ---- TEST-1184 N1-N3 (critic 3c859cd7): the cache_prompt label and note follow every run; the decode warnings travel into the record
_warn = "decode tok/s comes from 2 of 9 turns, the deepest at depth 900 of the 4000 reached: it is not the decode speed at the run's depth"
_off = dict(rs, cache_prompt=False, answer_stats=dict(rs.get("answer_stats") or {}, warnings=[_warn, "the median answer is 4 tokens"]))
rec8 = cb.build_record([dict(rs), _off], ns4)
check("cache_prompt mixed" in rec8["protocol"]["sampler"] and "prompt cache mixed" in rec8["notes"][0] and [r["cache_prompt"] for r in rec8["runs"]] == [True, False],
      f"TEST-1184 N2/N3: runs with the cache on and off: the label says mixed, the note does not claim 'on', each run carries its own setting ({rec8['notes'][0]})")
rec9 = cb.build_record([dict(_off), dict(_off)], ns4)
check("cache_prompt OFF" in rec9["protocol"]["sampler"] and "prompt cache on" not in rec9["notes"][0] and "prompt cache on" in rec6["notes"][0],
      "TEST-1184 N3: the note says OFF when every run had the cache off, on for the default runs")
check(any(n_.startswith("run 2 (") and _warn in n_ for n_ in rec8["notes"]) and rec8["runs"][1]["decode_warnings"] == [_warn] and rec8["runs"][0]["decode_warnings"] == []
      and not any("median answer" in n_ for n_ in rec8["notes"]) and rr.validate(rec8, rr.load_schema()) == [],
      "TEST-1184 N1: the shallow-decode warning reaches the record's notes and its run entry (other answer warnings stay in the run file); the record validates")
check("cache_prompt" in cb.FORCE_SAME, "TEST-1184 N2: a forced run must share cache_prompt with its reference")
check(all(r["decode_basis"] == "n-1" for r in rec8["runs"]), "TEST-1184 critic-2 N3: every run entry of the record writes its decode basis")
check(rec6["software"]["plugin_file"] == rr.NR, "a record without a NJAE_LIB says the plugin is not recorded (no file search)")
check("version: 12064 (51fe42c5d)" in rr._run([sys.executable, "-c", "import sys; sys.stderr.write('version: 12064 (51fe42c5d)\\n')"], both=True)
      and rr._run([sys.executable, "-c", "import sys; sys.stderr.write('x')"]) == "", "_run(both=True) keeps stderr, where llama-server prints --version")

check(rr.llama_build("version: 0.8.0-dev (build 12064, commit 51fe42c5d)\nbuilt with Clang 20.1.8") == (12064, "51fe42c5d")
      and rr.llama_build("version: 11966 (ff0d396e3)") == (11966, "ff0d396e3"), "llama_build reads the new '(build N, commit C)' and the old 'version: N (C)' lines")

# ---- Stage 0: gpu_blocks, upload bytes avoided and SSD wait of a run are the difference between the first and the last snapshot; extra --server-log files are read
if os.name != "nt":
    log4 = os.path.join(tempfile.mkdtemp(), "server.err.log"); n4 = {"n": 0}
    def on4(sig, frm):
        n4["n"] += 1
        open(log4, "a").write("moe-cache-stats " + json.dumps({"hits_dec": 10 * n4["n"], "misses_dec": 2 * n4["n"], "read_bytes": 1_000_000_000 * n4["n"], "gpu_segments": 100 * n4["n"],
                                                               "gpu_up_saved": 3_000_000_000 * n4["n"], "ns_ssd_wait": 1_500_000_000 * n4["n"]}) + "\n")
    open(log4, "w").close(); old4 = signal.signal(signal.SIGUSR1, on4)
    try:
        G, ug = start("G", 4096, 100.0, 10.0)
        r4 = cb.run_conversation(ug, "moe-cache", 4096, 32, 42, "", "m", 30, cb.Stats(os.getpid(), log4), 4, None, False, False, quiet)
        check(all(t["gpu_blocks"] == 100 and t["gpu_up_saved_gb"] == 3.0 and t["ssd_wait_s"] == 1.5 for t in r4["turns"]), "per turn: GPU blocks, upload GB avoided and SSD wait seconds are snapshot differences (100, 3.0, 1.5)")
        check(r4["gpu_blocks"] == 400 and r4["gpu_up_saved_gb"] == 12.0 and r4["ssd_wait_s"] == 6.0, "per run: 4 turns give 400 GPU blocks, 12 GB avoided, 6 s SSD wait")
        ns6 = type("A", (), dict(model=None, llama_server=None, backend=None, model_url=None, command_line=None, server_cmd=None, baseline=None, other_programs=None, cache=None))()
        rec7 = cb.build_record([dict(r4), dict(r4)], ns6)
        e7 = rec7["runs"][0]
        check(e7["gpu_blocks"] == 400 and e7["gpu_up_saved_gb"] == 12.0 and e7["ssd_wait_s"] == 6.0 and rr.validate(rec7, rr.load_schema()) == [], "the record carries gpu_blocks, gpu_up_saved_gb and ssd_wait_s and still validates")
    finally:
        signal.signal(signal.SIGUSR1, old4)
no2 = cb.run_conversation(ua, "stock", 4096, 32, 42, "", "m", 30, None, 2, None, False, False, quiet)
check("gpu_blocks" not in no2 and all(t["gpu_blocks"] is None for t in no2["turns"]), "without the plugin's counters gpu_blocks is absent, so the record says not recorded")
out7 = tempfile.mkdtemp()
so_log, se_log = os.path.join(out7, "o.log"), os.path.join(out7, "e.log")
open(so_log, "w").write("njae: profile x loaded (48 layers x 512 experts)\nnjae: experts of 42 layers stay on the CPU and are managed by the cache\n")
open(se_log, "w").write("0.12.691.866 I cmn          init: llama threadpool init, n_threads = 16\n")
H, uh = start("H", 4096, 100.0, 10.0)
rc = cb.main(["run", "--url", uh, "--arm", "stock", "--ctx", "4096", "--max-tokens", "16", "--max-turns", "2", "--command-line", "llama-server -m x.gguf -c 4096 --n-cpu-moe 42 -ngl 99",
              "--server-log", se_log, "--server-log", so_log, "--out", os.path.join(out7, "r.json")])
rh = json.load(open(os.path.join(out7, "r.json")))["settings"]
check(rc == 0 and rh["threads"] == 16 and rh["n_layer"] == 48 and rh["gpu_expert_layers"] == 6 and str(rh["kv_type_k"]).startswith("f16"),
      f"two --server-log files (stderr and stdout) are read together: threads {rh['threads']}, n_layer {rh['n_layer']}, GPU expert layers {rh['gpu_expert_layers']}, KV {rh['kv_type_k']}")

print("conversation bench test: " + ("PASS" if not fails else f"FAIL ({len(fails)})"))
# TEST-754: the cost-model fit recovers known A, B, C from synthetic turns
def syn(ub, A=3.0, B=1.2, C=0.06):
    out = []
    cache = 0
    for n in (900, 2500, 300, 4000, 1500, 700, 3200, 2048, 5000):
        d = cache + n / 2
        out.append({"error": None, "prompt_n": n, "cache_n": cache, "prompt_ms": 1000 * (A * -(-n // ub) + B * n / 1000 + C * (n / 1000) * (d / 1000))})
        cache += n
    return out
f = cb.cost_fit_runs([(syn(2048), 2048), (syn(4096), 4096)])
check(f is not None and abs(f["a_s_per_pass"] - 3.0) < 0.01 and abs(f["b_s_per_1k"] - 1.2) < 0.01 and abs(f["c_s_per_1k_x_1k_depth"] - 0.06) < 0.001, f"fit over two -ub arms recovers A, B, C ({f})")
check(cb.cost_fit([], 2048) is None, "fit: too few turns gives None, no crash")

# ---- 2026-11-07: visible answers (thinking off, 256 tokens, answer hint) and the short-answer warning; --legacy keeps the v0.3.7 behaviour
import argparse as _ap
def _args(*argv):
    ap = _ap.ArgumentParser(); cb._run_args(ap); return ap.parse_args(list(argv))
check(cb._settings(_args()) == (256, True, True), "defaults: 256 tokens, thinking off, answer hint on")
check(cb._settings(_args("--legacy")) == (128, False, False), "--legacy: 128 tokens, thinking on, no hint (the v0.3.7 settings)")
check(cb._settings(_args("--think")) == (256, False, True) and cb._settings(_args("--no-answer-hint")) == (256, True, False) and cb._settings(_args("--max-tokens", "64")) == (64, True, True), "--think, --no-answer-hint and --max-tokens each change one thing")
check(cb._settings(_args("--no-think")) == (256, True, True), "--no-think from old command lines is accepted and changes nothing")
C1, uc1 = start("C1", 8192, 100.0, 10.0)
rc = cb.main(["run", "--url", uc1, "--arm", "moe-cache", "--ctx", "8192", "--max-turns", "6", "--out", os.path.join(tempfile.mkdtemp(), "r.json")])
rq = C1.requests
check(rc == 0 and all(r["max_tokens"] == 256 and r.get("chat_template_kwargs") == {"enable_thinking": False} for r in rq), "a default run asks for 256 tokens with thinking off")
check(all(r["messages"][-1]["content"].endswith(cb.ANSWER_HINT) for r in rq) and all(not m["content"].endswith(cb.ANSWER_HINT) or m["role"] == "user" for r in rq for m in r["messages"]), "every user message ends with the answer hint")
C2, uc2 = start("C2", 8192, 100.0, 10.0)
rc = cb.main(["run", "--url", uc2, "--arm", "moe-cache", "--ctx", "8192", "--max-turns", "4", "--legacy", "--out", os.path.join(tempfile.mkdtemp(), "r.json")])
rq = C2.requests
check(rc == 0 and all(r["max_tokens"] == 128 and "chat_template_kwargs" not in r and not r["messages"][-1]["content"].endswith(cb.ANSWER_HINT) for r in rq), "--legacy asks for 128 tokens, leaves thinking to the server and adds no hint")
msgs = []
runS = cb.run_conversation(start("C3", 8192, 100.0, 10.0)[1], "stock", 8192, 8, 42, "", "m", 30, None, 4, None, True, False, msgs.append, None, None, True, 24)
check(runS["thinking"] is False and runS["answer_hint"] is True and runS["answer_stats"]["median_tokens"] == 4 and runS["answer_stats"]["warnings"] and any("WARNING" in m for m in msgs),
      f"answers of 4 tokens: the run carries a warning and the log says WARNING ({runS['answer_stats']['median_tokens']})")
runL = cb.run_conversation(start("C4", 8192, 100.0, 10.0)[1], "stock", 8192, 256, 42, "", "m", 30, None, 4, None, True, False, lambda *a: None, None, None, True, 24)
check(runL["answer_stats"]["median_tokens"] == 128 and runL["answer_stats"]["warnings"] == [], "answers of 128 tokens: no warning")
st = cb.answer_stats([{"predicted_n": 40, "answer_chars": 0}] * 3 + [{"predicted_n": 40, "answer_chars": 90}], 24)
check(st["empty_turns"] == 3 and any("no visible answer" in w for w in st["warnings"]), "more than a quarter of the turns without a visible answer: a warning")
check(cb.answer_stats([], 24)["warnings"] == [], "no turns: no warning, no crash")

# ---- cause finding (2026-11-07): answers are kept, the system message / hint / temperature / empty marker can be changed, the stats say what follows a short answer
C5, uc5 = start("C5", 8192, 100.0, 10.0)
rc = cb.main(["run", "--url", uc5, "--arm", "stock", "--ctx", "8192", "--max-turns", "3", "--system", "neutral", "--hint", "Explain in detail.", "--temperature", "0.7",
              "--out", os.path.join(tempfile.mkdtemp(), "r5.json")])
rq = C5.requests
check(rc == 0 and all(r["messages"][0]["content"] == cb.NEUTRAL_SYSTEM and r["temperature"] == 0.7 and r["messages"][-1]["content"].endswith("Explain in detail.") for r in rq),
      "--system neutral, --temperature and --hint reach the request")
C6, uc6 = start("C6", 8192, 100.0, 10.0)
r6 = cb.run_conversation(uc6, "stock", 8192, 32, 42, "", "m", 30, None, 3, None, True, False, lambda *a: None)
check(all("answer_head" in t and t["answer_head"].startswith("Answer ") and "finish_reason" in t for t in r6["turns"]), "every turn keeps the first characters of the answer and its finish reason")
r7 = cb.run_conversation(uc6, "stock", 8192, 32, 42, "", "m", 30, None, 2, None, True, False, lambda *a: None, None, None, False, 24, None, 0.0, "(no visible answer)", None, False)
check(all("answer_head" not in t for t in r7["turns"]), "keep_answers off: no answer text in the run")
seq = [40, 40, 2, 2, 2, 40, 2, 40]
turns = [{"turn": i, "kind": "followup" if i % 2 else "code", "predicted_n": n, "answer_chars": 5, "finish_reason": "stop"} for i, n in enumerate(seq)]
st = cb.answer_stats(turns, 24)
check(st["first_short_turn"] == 2 and st["p_short_after_short"] == 0.5 and st["p_short_after_long"] == 0.667 and st["finish_reasons"] == {"stop": 8} and set(st["median_by_kind"]) == {"code", "followup"},
      f"answer_stats: first short turn, chance of a short answer after a short / a long one, median by kind ({st['first_short_turn']}, {st['p_short_after_short']}, {st['p_short_after_long']})")

# ---- 2026-11-07: turns are sized by the server's own token count; a context-size refusal ends the run as "context full", not as an error
def heavy(name, n_ctx, **kw):
    s, u = start(name, n_ctx, 100.0, 10.0)
    s.tok_div, s.llama_rule = 1, True               # 1 character per token (far denser than any real text: the old guess of 3 undershoots by a lot), the refusal rule and message of llama.cpp
    for k, v in kw.items():
        setattr(s, k, v)
    return s, u
check(cb.count_tokens(heavy("T0", 4096)[1], "", "x" * 100) == 100, "count_tokens asks /tokenize (100 characters = 100 tokens on the dense fake)")
check(cb.count_tokens(heavy("T0b", 4096, no_tokenize=True)[1], "", "x" * 100) is None, "a server without /tokenize gives None, not a crash")
check(cb.is_context_error("HTTP 400: {\"error\":{\"message\":\"the request (66515 tokens) exceeds the available context size (65536 tokens), try increasing it\"}}")
      and not cb.is_context_error("HTTP 500: boom") and not cb.is_context_error(None), "the context-size refusal is recognised, other errors are not")
T1, ut1 = heavy("T1", 8192)
q1 = cb.run_conversation(ut1, "stock", 8192, 256, 42, "", "m", 30, None, None, None, True, False, quiet, None, None, True, 24)
check(q1["stop_reason"] == "context full" and q1["final_depth"] is not None and q1["final_depth"] <= 8192 and not any(t["error"] for t in q1["turns"]),
      f"dense tokens, /tokenize: the run ends with context full, no error, final depth {q1['final_depth']} within 8192 ({len(q1['turns'])} turns)")
T2, ut2 = heavy("T2", 16384, no_tokenize=True)
q2 = cb.run_conversation(ut2, "stock", 16384, 256, 42, "", "m", 30, None, None, None, True, False, quiet, None, None, True, 24)
check(q2["stop_reason"] == "context full" and q2["final_depth"] is not None and not any(t["error"] for t in q2["turns"]),
      f"dense tokens, no /tokenize: the guess may be low, a 400 context refusal still ends as context full ({q2['stop_reason']}, final depth {q2['final_depth']})")
check(T2.requests and True, "the no-/tokenize run did send requests")
check(getattr(T2, "refused", 0) == 0, f"TEST-905: no /tokenize and 1 character per token: the sizes follow the server's own prompt counts, so no request was refused for the context (refused {getattr(T2, 'refused', 0)})")
# ---- TEST-1184: in the deep depth bands the answers are under 16 tokens, so the band's decode tok/s is empty; --ignore-eos-from-depth forces full-length answers from a depth on
def shorty(name, n_ctx, **kw):
    s, u = start(name, n_ctx, 100.0, 10.0)
    for k, v in {"short_from": 2048, **kw}.items():   # short_from: from this depth the fake answers in 4 tokens unless the request carries ignore_eos
        setattr(s, k, v)
    return s, u
S9, us9 = shorty("S9", 8192)
r9 = cb.run_conversation(us9, "stock", 8192, 32, 42, "", "m", 30, None, None, None, False, False, quiet, None, None, True)
last9 = [b for b in r9["bands"] if b["turns"]][-1]
check(all(t["ignore_eos"] is False for t in r9["turns"]), "without --ignore-eos-from-depth no turn asks for ignore_eos")
check(last9["decode_turns"] == 0 and any("--ignore-eos-from-depth" in w for w in r9["answer_stats"]["warnings"]),
      f"TEST-1184: the deepest band's answers are 4 tokens, its decode tok/s is empty and a warning names --ignore-eos-from-depth (band {last9['band']}, {last9['turns']} turns)")
S10, us10 = shorty("S10", 8192)
r10 = cb.run_conversation(us10, "stock", 8192, 32, 42, "", "m", 30, None, None, None, False, False, quiet, None, None, True, 24, None, 0.0, "(no visible answer)", None, True, 2048)
prev10 = [0] + [t["depth_after"] for t in r10["turns"]][:-1]      # the option compares the depth the conversation had BEFORE the new user message
deep10 = [t for t, pv in zip(r10["turns"], prev10) if pv >= 2048]
shallow10 = [t for t, pv in zip(r10["turns"], prev10) if pv < 2048]
check(deep10 and all(t["ignore_eos"] for t in deep10) and shallow10 and all(not t["ignore_eos"] for t in shallow10),
      f"ignore_eos_from_depth: every turn from the depth on asks ignore_eos, every turn below does not ({sum(t['ignore_eos'] for t in r10['turns'])} of {len(r10['turns'])} turns deep)")
check(all(b["decode_turns"] > 0 for b in r10["bands"] if b["turns"]) and not any("none generated" in w for w in r10["answer_stats"]["warnings"]),
      "ignore_eos_from_depth: every band with turns has decode turns and there is no 'none generated' warning")
S11, us11 = shorty("S11", 8192)
rc = cb.main(["run", "--url", us11, "--arm", "stock", "--ctx", "8192", "--max-turns", "4", "--ignore-eos-from-depth", "0",
              "--out", os.path.join(tempfile.mkdtemp(), "r11.json")])
check(rc == 0 and S11.requests and all(r.get("ignore_eos") for r in S11.requests), "--ignore-eos-from-depth parses and sets ignore_eos in every request body")
S13, us13 = start("S13", 8192, 100.0, 10.0)
_o13 = os.path.join(tempfile.mkdtemp(), "r13.json")
rc = cb.main(["run", "--url", us13, "--arm", "stock", "--ctx", "8192", "--max-turns", "3", "--no-cache-prompt", "--out", _o13])
check(rc == 0 and S13.requests and all(r.get("cache_prompt") is False for r in S13.requests) and json.load(open(_o13, encoding="utf-8"))["cache_prompt"] is False,
      "TEST-1184: --no-cache-prompt sends cache_prompt false in every request and the run records it")
check(all(r.get("cache_prompt") is True for r in S11.requests), "without --no-cache-prompt every request keeps cache_prompt true")
check(r10["ignore_eos_from_depth"] == 2048 and r9["ignore_eos_from_depth"] is None, "the run records ignore_eos_from_depth (protocol label, R17)")
S12, us12 = shorty("S12", 8192, short_from=3072)     # long answers up to 3k, then 4 tokens: the run's decode figure comes from the shallow turns only
r12 = cb.run_conversation(us12, "stock", 8192, 32, 42, "", "m", 30, None, None, None, False, False, quiet, None, None, True)
check(r12["turns"][0]["predicted_n"] >= 16 and any("not the decode speed at the run's depth" in w for w in r12["answer_stats"]["warnings"])
      and not any("not the decode speed" in w for w in r10["answer_stats"]["warnings"]),
      "TEST-1184: a run whose decode turns all lie in the first half of its depth is flagged; with forced answers it is not")
# ---- TEST-1184: the run and band decode tok/s are sum(n - 1) / sum(ms), the server's per-turn basis (12-29 Flash-Next long46 record: 22.88 old, 22.67 new)
_t = lambda n, ms, d: {"turn": 0, "error": None, "predicted_n": n, "predicted_ms": ms, "prompt_n": 0, "prompt_ms": 0, "depth_before": d, "cache_n": None, "ttft_s": None,
                       "hits_dec": None, "misses_dec": None}
_run = {"turns": [_t(101, 1000.0, 1000), _t(33, 1000.0, 25000), _t(2, 50.0, 60000)]}
_o = cb.overall(_run)
check(abs(_o["decode_tps"] - 66.0) < 1e-9 and abs(_o["decode_tps_incl_first"] - 67.0) < 1e-9 and _o["decode_turns"] == 2 and _o["deepest_decode_turn_depth"] == 25000,
      f"TEST-1184: overall() decode = (100 + 32) / 2 s = 66.0, the old basis 67.0 is kept apart, the 2-token turn is left out ({_o})")
_b = cb.bands(_run["turns"], 65536)
check(abs(_b[0]["decode_tps"] - 100.0) < 0.01 and abs(_b[1]["decode_tps"] - 32.0) < 0.01 and _b[3]["decode_tps"] is None,
      f"TEST-1184: bands() use the same (n - 1) basis (100.0 and 32.0; the 48k-64k band has no decode turn) ({[b['decode_tps'] for b in _b]})")
check(cb.shallow_decode_warnings(_run) and not cb.shallow_decode_warnings({"turns": _run["turns"][:2]}), "TEST-1184: decode only up to 25k of a run that reached 60k is flagged")

# ---- INKLING-1250: a template that reads reasoning_effort (not enable_thinking) gets the effort; turns that only think are counted
INK = "{%- set eff = reasoning_effort if reasoning_effort is defined else 0.9 -%}"
S12, u12 = start("S12", 8192, 100.0, 10.0); S12.template = INK; S12.effort_think = True; S12.levels = ["none", "low", "high"]
r12 = cb.run_conversation(u12, "stock", 8192, 32, 42, "", "m", 30, None, 3, None, True, False, quiet)
check(all(q["chat_template_kwargs"] == {"enable_thinking": False, "reasoning_effort": "none"} for q in S12.requests) and r12["reasoning_effort_sent"] == "none",
      "a template that reads reasoning_effort gets reasoning_effort 'none' with thinking off, and the run records it")
check(r12["answer_stats"]["empty_turns"] == 0 and r12["answer_stats"]["thinking_only_turns"] == 0, "with the effort sent the fake answers: no empty and no thinking-only turns")
S13, u13 = start("S13", 8192, 100.0, 10.0); S13.template = INK; S13.effort_think = True; S13.levels = ["none"]
r13 = cb.run_conversation(u13, "stock", 8192, 32, 42, "", "m", 30, None, 3, None, True, False, quiet, reasoning_effort="")
st13 = r13["answer_stats"]
check(st13["thinking_only_turns"] == 3 and st13["empty_turns"] == 3 and r13["reasoning_effort_sent"] is None and any("thinking-only" in w for w in st13["warnings"]),
      "without the effort every turn only thinks: counted as thinking_only_turns (3 of 3), named in the warning, nothing sent")
S14, u14 = start("S14", 8192, 100.0, 10.0); S14.template = "{% if enable_thinking %}x{% endif %}{{ reasoning_effort }}"
r14 = cb.run_conversation(u14, "stock", 8192, 32, 42, "", "m", 30, None, 2, None, True, False, quiet)
check(all(q["chat_template_kwargs"] == {"enable_thinking": False} for q in S14.requests) and r14["reasoning_effort_sent"] is None,
      "a template that reads enable_thinking (Qwen style) is unchanged: no reasoning_effort sent")
S15, u15 = start("S15", 8192, 100.0, 10.0)
r15 = cb.run_conversation(u15, "stock", 8192, 32, 42, "", "m", 30, None, 2, None, True, False, quiet)
check(all(q["chat_template_kwargs"] == {"enable_thinking": False} for q in S15.requests), "a server with no template in /props is unchanged")
S16, u16 = start("S16", 8192, 100.0, 10.0); S16.template = INK; S16.levels = ["none"]
r16 = cb.run_conversation(u16, "stock", 8192, 32, 42, "", "m", 30, None, 2, None, False, False, quiet)
check(all("chat_template_kwargs" not in q for q in S16.requests) and r16["reasoning_effort_sent"] is None, "with thinking on (--think) nothing is sent")
S17, u17 = start("S17", 8192, 100.0, 10.0); S17.template = INK; S17.levels = ["low"]
o17 = os.path.join(tempfile.mkdtemp(), "r17.json")
rc = cb.main(["run", "--url", u17, "--arm", "stock", "--ctx", "8192", "--max-turns", "2", "--reasoning-effort", "0.2", "--out", o17])
check(rc == 0 and S17.requests and all(q["chat_template_kwargs"]["reasoning_effort"] == 0.2 for q in S17.requests), "--reasoning-effort 0.2 is sent as the number 0.2")
S18, u18 = start("S18", 8192, 100.0, 10.0); S18.template = INK; S18.levels = ["no_think", "low", "high"]      # Hy3 style: 'none' would raise
r18 = cb.run_conversation(u18, "stock", 8192, 32, 42, "", "m", 30, None, 2, None, True, False, quiet)
check(all(q["chat_template_kwargs"] == {"enable_thinking": False} for q in S18.requests) and r18["reasoning_effort_sent"] is None,
      "a template that reads reasoning_effort but does not list 'none' (Hy3 style) gets no default effort")
S19, u19 = start("S19", 8192, 100.0, 10.0); S19.template = INK; S19.levels = ["no_think", "low"]
r19 = cb.run_conversation(u19, "stock", 8192, 32, 42, "", "m", 30, None, 2, None, True, False, quiet, reasoning_effort="low")
check(all(q["chat_template_kwargs"]["reasoning_effort"] == "low" for q in S19.requests) and r19["reasoning_effort_sent"] == "low", "an explicit effort is sent as given")
bad = False
try:
    cb.effort_value("nan")
except ValueError:
    bad = True
check(bad and cb.effort_value("0") == 0.0 and cb.effort_value("low") == "low", "effort_value: numbers become numbers, words stay words, nan is refused")
S20, u20 = start("S20", 8192, 100.0, 10.0)          # no template in /props: the value would not be sent, a nan is still refused before any request
bad20 = False
try:
    cb.run_conversation(u20, "stock", 8192, 32, 42, "", "m", 30, None, 2, None, True, False, quiet, reasoning_effort="nan")
except ValueError:
    bad20 = True
check(bad20 and not S20.requests, "an unusable --reasoning-effort (nan) is refused up front even when the template would not get it")
logs21 = []
S21, u21 = start("S21", 8192, 100.0, 10.0)
cb.run_conversation(u21, "stock", 8192, 32, 42, "", "m", 30, None, 2, None, True, False, logs21.append, reasoning_effort="low")
check(any("WARNING" in str(x) and "not sent" in str(x) for x in logs21), "an explicit --reasoning-effort that is not sent is named in a warning")
o22 = os.path.join(tempfile.mkdtemp(), "r22.json")
S22, u22 = start("S22", 8192, 100.0, 10.0); S22.template = INK; S22.effort_think = True; S22.levels = ["low"]
rr22 = cb.run_conversation(u22, "stock", 8192, 32, 42, "", "m", 30, None, 2, None, True, False, quiet)
ent22 = cb.build_record([rr22], ns4)
runs22 = ent22.get("runs") or []
check(runs22 and runs22[0].get("thinking_only_turns") == 2 and runs22[0].get("reasoning_effort_sent") is None,
      f"the record's run entry carries thinking_only_turns and reasoning_effort_sent ({runs22 and (runs22[0].get('thinking_only_turns'), runs22[0].get('reasoning_effort_sent'))})")
logs18 = []
cb.run_conversation(u18, "stock", 8192, 32, 42, "", "m", 30, None, 1, None, True, False, logs18.append)
check(any("WARNING" in str(x) and "thinking may stay on" in str(x) for x in logs18), "thinking off with a template that does not list 'none': a warning says thinking may stay on")
r18b = cb.run_conversation(u18, "stock", 8192, 32, 42, "", "m", 30, None, 1, None, True, False, quiet)
check("template reads" in str(r18b.get("thinking_off_note")), "... and the run records why (thinking_off_note)")
tb = cb.band_table([r13])
check("Thinking-only turns" in tb and "stock 3 of 3" in tb, "the band table says how many turns were thinking-only (stock 3 of 3)")
# ---- INKLING-THINK: an empty answer is never silent; reasoning text with thinking off asked is counted and named
st1 = cb.answer_stats([{"predicted_n": 40, "answer_chars": 0, "reasoning_chars": 900, "finish_reason": "length"}] + [{"predicted_n": 40, "answer_chars": 90}] * 5, 24)
check(st1["empty_turns"] == 1 and any("1 of 6 answered turns have no visible answer" in w and "stopped at the token cap" in w for w in st1["warnings"]),
      "one empty turn of six (under a quarter) is a warning now; finish length is named as the token cap")
st1b = cb.answer_stats([{"predicted_n": 40, "answer_chars": 0, "reasoning_chars": 900, "finish_reason": "stop"}] + [{"predicted_n": 40, "answer_chars": 90}] * 3, 24)
check(st1b["thinking_only_turns"] == 1 and st1b["cap_in_thinking_turns"] == 0 and not any("token cap" in w for w in st1b["warnings"]),
      "an empty turn that ended with finish stop is not called a token-cap stop (critic d061ace4)")
st1c = cb.answer_stats([{"predicted_n": None, "answer_chars": 0, "reasoning_chars": 0, "error": "HTTP 500: boom"}] + [{"predicted_n": 40, "answer_chars": 90}] * 3, 24)
check(st1c["empty_turns"] == 0 and st1c["error_turns"] == 1 and st1c["turns"] == 3 and not any("no visible answer" in w for w in st1c["warnings"]),
      "a failed request is kept out of the empty and thinking counts (error_turns 1)")
st1d = cb.answer_stats([{"predicted_n": 40, "answer_chars": 90, "reasoning_chars": 0, "reasoning_in_answer": "<think>"}] * 2, 24, True)
check(st1d["thinking_not_off_turns"] == 2 and any("thinking mark in the answer" in w for w in st1d["warnings"]), "thinking returned inside the answer (a <think> mark) counts as thinking not off")
check(cb.reasoning_in_text("ok <think>x</think> y") == "<think>" and cb.reasoning_in_text("plain answer") is None and cb.reasoning_in_text("a<|content_thinking|>b") == "<|content_thinking|>",
      "reasoning_in_text finds thinking marks in a visible answer")
S23, u23 = start("S23", 8192, 100.0, 10.0); S23.always_think = True
logs23 = []
r23 = cb.run_conversation(u23, "stock", 8192, 32, 42, "", "m", 30, None, 3, None, True, False, logs23.append)
st23 = r23["answer_stats"]
check(st23["thinking_not_off_turns"] == 3 and st23["empty_turns"] == 0 and any("thinking off was asked but 3 of 3" in w for w in st23["warnings"]),
      f"thinking off asked, reasoning returned on every turn: thinking_not_off_turns 3 and a warning ({st23['thinking_not_off_turns']})")
check(sum("THINKING NOT OFF" in str(x) for x in logs23) == 3, "each such turn is named on its own log line")
r23b = cb.run_conversation(u23, "stock", 8192, 32, 42, "", "m", 30, None, 2, None, False, False, quiet)
check(r23b["answer_stats"]["thinking_not_off_turns"] == 0 and not any("thinking off was asked" in w for w in r23b["answer_stats"]["warnings"]),
      "with thinking on (--think) reasoning text is expected: not counted")
ent23 = cb.build_record([r23], ns4)
e23 = (ent23.get("runs") or [{}])[0]
check(e23.get("thinking_not_off_turns") == 3 and e23.get("empty_turns") == 0, f"the record's run entry carries empty_turns and thinking_not_off_turns ({e23.get('empty_turns')}, {e23.get('thinking_not_off_turns')})")
logs13 = []
cb.run_conversation(u13, "stock", 8192, 32, 42, "", "m", 30, None, 2, None, True, False, logs13.append, reasoning_effort="")
check(sum("EMPTY ANSWER" in str(x) for x in logs13) == 2, "each empty turn is named on its own log line (EMPTY ANSWER)")
tb23 = cb.band_table([r23])
check("Empty-answer turns: stock 0 of 3" in tb23 and "thinking off was asked: stock 3 of 3" in tb23, "the band table names empty turns and turns that thought with thinking off")
S25, u25 = start("S25", 8192, 100.0, 10.0); S25.think_in_text = True
logs25 = []
r25 = cb.run_conversation(u25, "stock", 8192, 32, 42, "", "m", 30, None, 2, None, True, False, logs25.append)
check(r25["answer_stats"]["thinking_not_off_turns"] == 2 and all(t["reasoning_in_answer"] == "<think>" for t in r25["turns"]) and sum("inside the answer" in str(x) for x in logs25) == 2,
      "a live run whose answers carry <think> marks: each turn is flagged THINKING NOT OFF (thinking mark inside the answer)")
# a fixed Inkling template (it reads enable_thinking) gets enable_thinking false only: it honours it, the effort level is not needed
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "planner"))
import chat_template_fix as ctf   # noqa: E402
S24, u24 = start("S24", 8192, 100.0, 10.0); S24.template = INK + " Thinking effort level: <|content_thinking|><|message_model|><|content_image|>" + ctf.INKLING_SUFFIX; S24.levels = ["none", "low"]
r24 = cb.run_conversation(u24, "stock", 8192, 32, 42, "", "m", 30, None, 2, None, True, False, quiet)
check(all(q["chat_template_kwargs"] == {"enable_thinking": False, "reasoning_effort": "none"} for q in S24.requests) and r24["reasoning_effort_sent"] == "none",
      "the launcher's fixed Inkling template still reads reasoning_effort: the bench sends enable_thinking false and reasoning_effort none, as a client would")

# F3 (critic 4082b866): build_record keeps each run's own answer hash (conversation_bench itself never calls outputs_from; its record says 'not checked'): the same questions, different answers per arm -> different text hashes per arm, never the user-turn hash
def with_answers(run, answers):
    r = json.loads(json.dumps(run)); r["settings"] = run.get("settings")
    for tn, a in zip(r["turns"], answers): tn["answer_sha256"] = a
    return r
nt = len(rs["turns"])
ra_ = with_answers(rs, ["aa%d" % k for k in range(nt)]); rb_ = dict(with_answers(rs, ["bb%d" % k for k in range(nt)]), arm="moe-cache")
recx = cb.build_record([ra_, rb_, dict(rb_), dict(ra_)], ns4)
by = recx["outputs"]["text_sha256_by_arm"]
check(isinstance(by, dict) and len(by) == 2 and by["stock"] != by["moe-cache"] and len(by["stock"]) == 1 and len(by["moe-cache"]) == 1, f"build_record: two arms with different answers get different text hashes ({by})")
check(rr.NR != recx["runs"][0]["text_sha256"] != recx["runs"][1]["text_sha256"], "build_record: each run entry carries its own answer hash, not the shared user-turn hash")
rc_ = with_answers(rs, ["aa%d" % k for k in range(nt)]); rc_["turns"][0]["answer_sha256"] = None
check(cb.answers_sha256(rc_) == rr.NR and rr.outputs_from([rr.run_entry("stock", 1, {"text_sha256": rr.NR, "decode_tps": 1.0}, None)])["text_sha256_by_arm"] == rr.NR, "a run with an unhashed turn has no hash (not recorded)")
# TOOLS-1522: the record's text hash follows the ANSWERS, not the user turns (two models, same questions, different answers -> different hash)
ra = {"user_turns_sha256": "same", "turns": [{"answer_sha256": "aaaa"}, {"answer_sha256": "bbbb"}]}
rb = {"user_turns_sha256": "same", "turns": [{"answer_sha256": "aaaa"}, {"answer_sha256": "cccc"}]}
check(cb.answers_sha256(ra) != cb.answers_sha256(rb) and cb.answers_sha256(ra) == cb.answers_sha256(json.loads(json.dumps(ra))), "text_sha256: two different answer sets give two hashes, equal answers equal")
check(cb.answers_sha256({"turns": [{"answer_sha256": "a"}, {}]}) == rr.NR and cb.answers_sha256({"turns": []}) == rr.NR, "text_sha256: a turn without an answer hash is 'not recorded', never a made-up hash")
# TOOLS-1567: a replay / script file written by PowerShell (Set-Content -Encoding UTF8) starts with a BOM; load_script and the JSON inputs read it as utf-8-sig
with tempfile.TemporaryDirectory() as bomd:
    bp = os.path.join(bomd, "replay_bom.json"); op = os.path.join(bomd, "replay_plain.json")
    open(bp, "wb").write(b"\xef\xbb\xbf" + json.dumps(["hello", {"text": "w\u00f6rld"}]).encode("utf-8"))
    open(op, "wb").write(json.dumps(["hello", {"text": "w\u00f6rld"}]).encode("utf-8"))
    sb, sp = cb.load_script(bp), cb.load_script(op)
    check(sb == sp and sb[0]["text"] == "hello" and sb[1]["text"] == "w\u00f6rld", "TOOLS-1567: a --script file with a UTF-8 BOM loads the same as one without (utf-8-sig)")
# TOOLS-1562: --full-answers keeps the whole visible answer of every turn (answer_text); without it only the 400-character head
S25, u25 = start("S25", 8192, 100.0, 10.0)
S25.long_answer = True                         # every served answer is over 400 characters, so a cut at 400 cannot pass as the whole answer
r25 = cb.run_conversation(u25, "stock", 8192, 32, 42, "", "m", 30, None, 2, None, True, False, quiet, full_answers=True)
r25n = cb.run_conversation(u25, "stock", 8192, 32, 42, "", "m", 30, None, 2, None, True, False, quiet)
r25k = cb.run_conversation(u25, "stock", 8192, 32, 42, "", "m", 30, None, 2, None, True, False, quiet, keep_answers=False, full_answers=True)
_ok25 = [t for t in r25["turns"] if not t.get("error")]
check(_ok25 and all(len(t["answer_text"]) > 400 and len(t["answer_head"]) == 400 and t["answer_text"].startswith(t["answer_head"]) and t["answer_chars"] == len(t["answer_text"]) for t in _ok25),
      "TOOLS-1562: --full-answers puts the WHOLE answer (over 400 characters) into answer_text, and answer_head stays the first 400")
check(all("answer_text" not in t for t in r25n["turns"]) and all("answer_head" in t for t in r25n["turns"]), "TOOLS-1562: without --full-answers a turn has only the 400-character answer_head")
check(all("answer_text" not in t and "answer_head" not in t for t in r25k["turns"]), "TOOLS-1562: --no-keep-answers wins over --full-answers (no answer text is saved)")
_rs_full = dict(rs, turns=[dict(tn, answer_text="x" * 500) for tn in rs["turns"]])
_mc_full = dict(mc_lib, turns=[dict(tn, answer_text="y" * 500) for tn in mc_lib["turns"]])
_rec_full = cb.build_record([dict(_rs_full), _mc_full, dict(_mc_full), dict(_rs_full)], ns4)
class _Stop(Exception):
    pass


def _stub_rc(*_a, **_k):
    raise _Stop()


_orig_stubs = {n: getattr(cb, n) for n in ("_settings", "_key", "server_ctx", "run_conversation")}
cb._settings, cb._key, cb.server_ctx, cb.run_conversation = (lambda a: (64, False, None)), (lambda u, k: "k"), (lambda u, k: None), _stub_rc
_logged = []
try:
    class _A:      # the attributes _one reads before it starts the conversation
        full_answers, no_keep_answers, ctx, stats_pid, stats_log, script, api_key, seed, temperature, system, server_cmd = True, True, 4096, None, None, None, "", 1, 0.0, None, ""
        def __getattr__(self, name):
            return None
    try:
        cb._one(_A(), "http://x", "A", log=_logged.append)
    except _Stop:
        pass
    _logged_off = []
    _a2 = _A(); _a2.no_keep_answers = False
    try:
        cb._one(_a2, "http://x", "A", log=_logged_off.append)
    except _Stop:
        pass
finally:
    for _n, _v in _orig_stubs.items():
        setattr(cb, _n, _v)
check(any("--full-answers ignored: --no-keep-answers wins" in l for l in _logged) and not any("--full-answers ignored" in l for l in _logged_off), "TOOLS-1562: _one prints the ignored --full-answers line under --no-keep-answers, and only then (critic de992ba2 F2: run, not a source grep)")
check('"answer_text"' not in json.dumps(_rec_full, default=str), "TOOLS-1562: a record assembled from --full-answers runs carries no answer_text (critic F5)")
# TOOLS-1567 guard (AST walk, critic e7a093df F2): no read-only open(..., encoding="utf-8") in the tools or the record tool, except the repo's own files and logs listed here
import ast as _ast
_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
_seen = {}
_ALLOW_TWICE = {('tools/check_doc_links.py', 'for n, line in enumerate(open(os.path.join(ROOT, path), encoding="utf-8", errors="replace").read().split("\\n"), 1):'): 2}      # the same repo-doc read line appears twice in this file (lines 39 and 90): allowed exactly twice
_ALLOW = {      # (file, the exact stripped source line) of each read-only open(..., utf-8) that stays plain utf-8: the repo's own docs / logs / schema, /proc, or a file this tool wrote itself. A new read, or an edited line, must say utf-8-sig or be added here on purpose (critic cdb7198b L1)
    ('tools/njae_rename.py', 'with open(os.path.join(root, p), encoding="utf-8", newline="") as f:'),      # RELEASE-1853: the rename tool reads the repo's own tracked files (a BOM stays in the text and is written back)
    ('tools/njae_rename.py', 'compile(open(os.path.join(root, p), encoding="utf-8").read(), p, "exec")'),
    ('bin/mcmod_record_probe.py', 'with open(path, "r", encoding="utf-8", errors="replace") as f:'),      # CLEANUP-1709: the record tool's code is in its include files
    ('bin/mcmod_record_build.py', 'with open(path or SCHEMA_PATH, encoding="utf-8") as f:'),
    ('tools/card_image.py', 'html = open(CARD, encoding="utf-8").read()'),
    ('tools/card_markdown.py', 'src = open(CARD, encoding="utf-8").read()'),
    ('tools/card_markdown.py', 'text = open(README, encoding="utf-8").read()'),
    ('tools/check_doc_links.py', 'for line in open(p, encoding="utf-8", errors="replace").read().split("\\n"):'),
    ('tools/check_doc_links.py', 'for n, line in enumerate(open(os.path.join(ROOT, path), encoding="utf-8", errors="replace").read().split("\\n"), 1):'),
    ('tools/check_ggml_headers.py', 'mine = open(os.path.join(d, f), encoding="utf-8", errors="replace").read().splitlines()'),
    ('tools/ci/san_report.py', 'ok, out = verdict(open(argv[0], errors="replace", encoding="utf-8").read(), rc, "--need-active" in argv)'),
    ('tools/claim_worklist.py', 'lines = open(f, encoding="utf-8").read().splitlines()'),
    ('tools/claims_gate.py', 'text, rc = open(a.lint_file, encoding="utf-8").read(), 1'),
    ('tools/claims_gate.py', 'waiver = open(a.waiver, encoding="utf-8").read() if os.path.exists(a.waiver) else None'),
    ('tools/conversation_bench.py', 'with open(f"/proc/{int(pid)}/io", encoding="utf-8") as f:'),
    ('tools/env_names_check.py', 'text = open(f, encoding="utf-8", errors="replace").read()'),
    ('tools/gen_llama_flags.py', 'same = os.path.isfile(OUT) and open(OUT, encoding="utf-8").read() == text'),
    ('tools/gen_llama_flags.py', 'text = render(value_flags(open(os.path.join(src, "common", "arg.cpp"), encoding="utf-8").read()), pin)'),
    ('tools/gen_models_md.py', 'text = open(DOC, encoding="utf-8").read()'),
    ('tools/quality_gate.py', 'f.write(open(p, encoding="utf-8", errors="replace").read())'),
    ('tools/quality_gate.py', 'log = open(logf.name, errors="replace", encoding="utf-8").read()'),
    ('tools/rn_blanks_check.py', 'with open(path, encoding="utf-8") as f:'),
    ('tools/win_kit_python.py', 'got = [l.strip() for l in open(pth, encoding="utf-8") if l.strip() and not l.lstrip().startswith("#")]'),
    ('tools/win_kit_python.py', 'if os.path.isfile(vf) and open(vf, encoding="utf-8").read().strip() != version:'),
    ('tools/win_kit_python.py', 'lines = [l.strip() for l in open(path, encoding="utf-8") if l.strip() and not l.lstrip().startswith("#")]'),
}
import glob as _g
_files = sorted(_g.glob(os.path.join(_ROOT, "tools", "**", "*.py"), recursive=True)) + [os.path.join(_ROOT, "bin", "moe_cache_record.py")] + sorted(_g.glob(os.path.join(_ROOT, "bin", "mcmod_record_*.py")))      # CLEANUP-1709: and its include files
assert len(_files) > 2 and any(f.endswith("mcmod_record_probe.py") for f in _files), "the record tool's include files are scanned"
_bad = []
for _f in _files:
    _rel = os.path.relpath(_f, _ROOT).replace(os.sep, "/")
    _src = open(_f, encoding="utf-8").read()
    _lines = _src.split("\n")
    try:
        _tree = _ast.parse(_src)
    except SyntaxError:
        continue
    for _n in _ast.walk(_tree):
        if not (isinstance(_n, _ast.Call) and isinstance(_n.func, _ast.Name) and _n.func.id == "open"):
            continue
        _kw = {k.arg: k.value for k in _n.keywords}
        _enc = _kw.get("encoding")
        if not (isinstance(_enc, _ast.Constant) and _enc.value == "utf-8"):
            continue
        _mode = _kw.get("mode") or (_n.args[1] if len(_n.args) > 1 else None)
        if any(c in str(_mode.value if isinstance(_mode, _ast.Constant) else "") for c in "wax+"):
            continue
        _key_ = (_rel, _lines[_n.lineno - 1].strip())
        _seen[_key_] = _seen.get(_key_, 0) + 1      # critic de992ba2 F3: each allow-list entry covers ONE read; a second identical line in the same file is not allowed
        if _key_ not in _ALLOW or _seen[_key_] > _ALLOW_TWICE.get(_key_, 1):
            _bad.append("%s:%d" % (_rel, _n.lineno))
check(not _bad, "TOOLS-1567: every read-only open(..., utf-8) in the tools and the record tool is on the allow-list (else it breaks on a PowerShell BOM): " + ", ".join(_bad))
# DECODE-1741: the per-turn pauses come from the plugin's list counter "dgap" ([n >= 100 ms, ns, n >= 1 s, ns, longest ns])
_s0, _s1 = {"dgap": [1, 300000000, 0, 0, 300000000]}, {"dgap": [3, 2800000000, 1, 2000000000, 2000000000]}
check(cb.delta_at(_s0, _s1, "dgap", 0) == 2 and cb.delta_at(_s0, _s1, "dgap", 1) == 2500000000 and cb.delta_at(_s0, _s1, "dgap", 2) == 1,
      "the pauses of a turn are the difference of the dgap counters before and after it")
check(cb.delta_at({}, _s1, "dgap", 0) is None and cb.delta_at(None, _s1, "dgap", 0) is None and cb.delta_at({"dgap": 5}, _s1, "dgap", 0) is None,
      "an older plugin without dgap (or a missing stats line) gives no pause number, not an error")
print("conversation bench test (all): " + ("PASS" if not fails else f"FAIL ({len(fails)})"))
sys.exit(1 if fails else 0)
