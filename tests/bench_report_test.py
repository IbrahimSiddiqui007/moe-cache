#!/usr/bin/env python3
"""bench-report (R2-1): report sections and order, backend line, privacy, fit rule, identity, cold/warm stamp, run order. No model, no server:
the doctor, the launcher's plan, the runs and llama-server's device list are replaced by fakes. Same file on Linux and Windows CI."""
import json, os, re as _re_l, socket, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
import moe_cache_bench as mb  # noqa: E402
mb.mc.other_llama_servers = lambda: []     # MULTIMODEL-003 N8: a real llama-server on the test machine would make bench-report refuse; the refusal has its own test (share_ram_page_test)
import moe_cache_ui as ui  # noqa: E402
import moe_cache_record as rr  # noqa: E402

FAILS = []


def check(cond, what):
    print(("  ok   " if cond else "  FAIL ") + what)
    if not cond:
        FAILS.append(what)


# 1. backend line from --list-devices
dev = lambda *names: "Available devices:\n" + "".join(f"  {n}: Some GPU (16304 MiB, 15890 MiB free)\n" for n in names)
for names, want in ((("CUDA0",), "CUDA"), (("Vulkan0",), "Vulkan"), (("ROCm0",), "ROCm-HIP"), (("SYCL0",), "SYCL"), ((), "CPU only"),
                    (("Vulkan0", "Vulkan1"), "Vulkan"), (("CUDA0", "Vulkan0"), "CUDA + Vulkan")):
    check(mb.backend_of(dev(*names)) == want, f"backend: {list(names) or 'no device'} -> {want}")
for names, want in ((("MTL0",), "Metal"), (("MUSA0",), "MUSA"), (("CANN0",), "CANN"), (("RPC0",), "RPC (remote)"), (("Foo0",), "Foo")):
    check(mb.backend_of(dev(*names)) == want, f"backend: {list(names)} -> {want}")
check(mb.backend_of("ggml_vulkan: Found 1 devices:\nAvailable devices:\n  CPU: x\n") == "CPU only", "backend: a CPU line is not a GPU")
check(mb.backend_of("") == "UNKNOWN - please state it" and mb.backend_of("error: unknown option") == "UNKNOWN - please state it", "backend: unreadable -> UNKNOWN")

# 2. order and plan summary
check(mb.order(2) == ["stock", "moe-cache", "moe-cache", "stock"] * 2, "order: stock, njae, njae, stock per pair")
line = "env MOE_CACHE_SIZE_GIB=auto llama-server -m x.gguf -c 8192 -ngl 99 --n-cpu-moe 30 -ub 512 -ctk q8_0"
check(mb.plan_summary(line) == "--n-cpu-moe 30, -ngl 99, -c 8192, -ub 512, -ctk q8_0, cache size: auto", "plan summary from the launcher's command line")

# 3. identity verdicts
run = lambda mode, text, dec=10.0: {"mode": mode, "decode": dec, "prefill": 100.0, "text": text, "plugin_active": mode == "moe-cache"}
s = mb.summarize([run("stock", "a"), run("moe-cache", "a", 20.0), run("moe-cache", "a", 22.0), run("stock", "a")], exact=True)
check(s["identity"] == "IDENTICAL" and s["decode_x"] == 2.1 and s["moe-cache"]["decode_runs"] == [20.0, 22.0], "identity IDENTICAL, ratio 2.1x")
check(mb.summarize([run("stock", "a"), run("moe-cache", "b")], exact=True)["identity"] == "DIFFERENT", "identity DIFFERENT")
check(mb.summarize([run("stock", "a"), run("moe-cache", "b")], exact=False)["identity"] == "n/a (approximate mode)", "identity n/a for --fast")
# TOOLS-1629: ABBA with the text changing by place in time (Windows CI 12-21): the same two texts on both sides are not DIFFERENT
sT = mb.summarize([run("stock", "a"), run("moe-cache", "a"), run("moe-cache", "b"), run("stock", "b")], exact=True)
check(sT["identity"].startswith("SAME TEXTS") and "2 different texts" in sT["identity"] and sT["readable"] is True, f"TOOLS-1629: the same two texts on both sides: SAME TEXTS, readable ({sT['identity'][:60]})")
check(mb.summarize([run("stock", "a"), run("moe-cache", "c"), run("moe-cache", "c"), run("stock", "a")], exact=True)["identity"] == "DIFFERENT", "TOOLS-1629: a text only on one side (stock steady) is still DIFFERENT")
check(mb.summarize([run("stock", "log log log log.: log log log log.:"), run("moe-cache", "log log log log.: log log log log.:")], exact=True)["readable"] is False, "TOOLS-1629: a loop on both sides is not readable")
check(mb.summarize([run("stock", ""), run("moe-cache", "")], exact=True)["readable"] is False, "TOOLS-1629: empty answers are not readable")
# TOOLS-1636: L1 stock differing from itself is not judged; L3 an answer that starts well and then loops is not readable; M1 both arms get the same exact flags
sN = mb.summarize([run("stock", "a"), run("moe-cache", "c"), run("moe-cache", "c"), run("stock", "b")], exact=True)["identity"]
check(sN.startswith("not judged: stock itself gave 2 different texts"), f"TOOLS-1636 L1: stock differs from itself and njae differs: not judged ({sN[:70]})")
good_then_loop = "The water cycle starts when the sun heats the ocean and water rises as vapour into the air, " + "and then then then then then then then then then then then then then then then"
check(mb.summarize([run("stock", good_then_loop), run("moe-cache", good_then_loop)], exact=True)["readable"] is False, "TOOLS-1636 L3: a good start followed by a loop is not readable")
check(mb.summarize([run("stock", "The water cycle starts when the sun heats the ocean and water rises as vapour; clouds form, rain falls, rivers return it to the sea."), run("moe-cache", "x y")], exact=True)["readable"] is True, "TOOLS-1636 L3: normal text stays readable")
check(mb.BENCH_NO_DRAFTING == ("--no-mtp", "--no-ngram") and mb.BENCH_EXACT_ARGS == ("--exact", "--no-long-prompt"), "TOOLS-1636: the bench arm flags are drafting off, and --exact --no-long-prompt when identity is judged")
check(mb.summarize([run("stock", "a"), {"mode": "moe-cache", "error": "x"}], exact=True)["identity"].startswith("not checked"), "identity not checked when a side failed")

# 4. the whole command with fakes: sections in order, privacy, files, exit codes
tmp = tempfile.mkdtemp(prefix="bench report ")                     # a space in the path
user = "zqxüser"; host = socket.gethostname()
os.environ["USER"] = os.environ["USERNAME"] = user
model_dir = os.path.join(tmp, f"{user} models")
os.makedirs(model_dir)
model = os.path.join(model_dir, "Flash-Next-Q2_0.gguf")
open(model, "wb").write(b"GGUF" + b"\0" * 1024)
calls = []
saved = (mb.doctor_facts, mb.launcher_plan, mb.run_one, mb.server_info, ui.flush_model_cache, ui.header_quant, mb.mc.port_busy)


EXTRAS = []
def fake_run(model_, mode, a, port, text="Once upon a time"):
    calls.append(mode)
    EXTRAS.append(list(a.extra))
    return {"mode": mode, "decode": 10.0 if mode == "stock" else 20.0, "prefill": 100.0, "prompt_tokens": 2000, "ttft_s": 1.0, "text": FAKE_TEXT[mode],
            "plugin_active": mode == "moe-cache", "hit_rate": 90.0 if mode == "moe-cache" else None, "load_s": 5.0, "error": "",
            **({"agent_ttft_s": [9.0, 1.0, 0.5] if mode == "stock" else [4.0, 0.8, 0.4], "agent_decode": [10.0, 10.0, 10.0]} if getattr(a, "scenario", "") == "agent" else {})}

# 3b. the noise label: under 10 % is never a claim; the arms' own spread widens the band
r2 = lambda mode, dec, pre=100.0: {"mode": mode, "decode": dec, "prefill": pre, "text": "a", "plugin_active": mode == "moe-cache"}
block = [r2("stock", 10), r2("moe-cache", 20), r2("moe-cache", 20), r2("stock", 10)]
chats = [dict(r, chat={"answer_stats": {"turns": 1}, "turns": [{"answer_chars": 10}]}) for r in block]
for run in chats:
    del run["text"]
check(mb.summarize(chats, False)["noise"]["claimable"], "long chat checks the nested visible answers")
chats[0]["chat"]["turns"][0]["answer_chars"] = 0
check(not mb.summarize(chats, False)["noise"]["claimable"], "an empty chat turn blocks speed claims")
for invalid in (block[:2], block[:2] + [dict(block[2], error="OOM"), dict(block[3], error="timeout")],
                block[:2] + [dict(block[2], plugin_active=False), block[3]], block[:3] + [dict(block[3], text="different")]):
    check(not mb.summarize(invalid, True)["noise"]["claimable"], "no claim from missing, failed, inactive or mismatched runs")
check(mb.summarize(block[:3] + [dict(block[3], decode=None)], True)["decode_x"] is None, "missing metric cannot produce a ratio")
nv = mb.summarize([r2("stock", 10.0, 100.0), r2("moe-cache", 19.0, 190.0), r2("moe-cache", 19.4, 192.0), r2("stock", 10.2, 101.0)], exact=True)["noise"]
check(nv["claimable"] and nv["decode"] == "faster" and nv["prefill"] == "faster" and "larger than the noise" in nv["sentence"] and "1.9x on prompt reading" in nv["sentence"],
      f"noise: 1.9x with tight runs is a claim ({nv['sentence']})")
nv = mb.summarize([r2("stock", 10.0), r2("moe-cache", 10.6), r2("moe-cache", 10.7), r2("stock", 10.1)], exact=True)["noise"]
check(not nv["claimable"] and nv["decode"] == "within noise" and nv["sentence"].startswith("Within noise") and "do not claim" in nv["sentence"], f"noise: +5 % is not a claim ({nv['sentence']})")
nv = mb.summarize([r2("stock", 8.0), r2("moe-cache", 11.0), r2("moe-cache", 9.0), r2("stock", 12.0)], exact=True)["noise"]
check(nv["noise_pct"] > 30 and nv["decode"] == "within noise", f"noise: noisy runs widen the band beyond 10 % ({nv['noise_pct']} %, 1.0x)")
nv = mb.summarize([r2("stock", 20.0), r2("moe-cache", 10.0), r2("moe-cache", 10.2), r2("stock", 20.2)], exact=True)["noise"]
check(nv["claimable"] and nv["decode"] == "slower" and "SLOWER" in nv["sentence"], "noise: a clear slowdown is reported as slower, not hidden")
check(not mb.summarize([r2("stock", 10.0)], exact=True)["noise"]["claimable"], "noise: a side without runs: nothing to claim")


# 3d. the record's JSON in the report stays valid JSON when a Windows path (escaped backslashes) is in it, and the path is still scrubbed
sc = mb.scrubber()
dd = {"record": {"record_schema": 1, "hardware": {"storage": {"drive": "C:\\Users\\Someone Else\\models\\x.gguf", "unc": "\\\\NAS\\share\\big\\y.gguf"}}, "notes": ["n"], "runs": [{"turns": [1], "arm": "stock"}]},
      "facts": {}, "summary": {}, "notes": []}
mb.report_md_saved = mb.report_md
mb.report_md = lambda d_, record_json=None: "head\n```json\n" + (record_json if record_json is not None else "?") + "\n```\ntail C:\\Users\\Someone Else\\z.gguf\n"
try:
    mdw = mb.scrubbed_report(dd, sc)
finally:
    mb.report_md = mb.report_md_saved
import re as _rw
blkw = _rw.search(r"```json\n(.*?)\n```", mdw, _rw.S).group(1)
try:
    jw = json.loads(blkw)
except ValueError as e_:
    jw = None
check(jw is not None and jw["hardware"]["storage"]["drive"] == "x.gguf" and jw["hardware"]["storage"]["unc"] == "y.gguf" and "Someone Else" not in mdw and "z.gguf" in mdw and "Users" not in mdw,
      f"a Windows path in the record: the JSON block stays valid and the path is cut to its last part ({blkw[:120]!r})")


# 3e. presets by machine size (report section 7)
check(mb.preset_for(16, 66)["ctx"] == 16384 and "smaller MoE" in mb.preset_for(16, 66)["text"] and mb.preset_for(16, 66)["emulate_gb"] is None, "preset: 16 GB -> a smaller MoE, 16k")
check(mb.preset_for(32, 66)["ctx"] == 65536 and "Flash-Next Q2_0" in mb.preset_for(32, 66)["text"] and mb.preset_for(32, 66)["pairs"] == 2, "preset: 32 GB -> Flash-Next Q2_0, 65k, 2 pairs")
check(mb.preset_for(24, 40)["ctx"] == 32768, "preset: 24 GB -> 32k")
pb = mb.preset_for(64, 66, can_emulate=True)
check(pb["emulate_gb"] == 32 and "EMULATED" in pb["text"] and mb.preset_for(64, 66, can_emulate=False)["emulate_gb"] is None and "Linux with systemd" in mb.preset_for(64, 66, can_emulate=False)["text"], "preset: 64 GB -> emulate 32 GB when the system can, else say what is needed")
check(mb.preset_for(64, 80, can_emulate=True)["emulate_gb"] is None, "preset: a model that does not fit a 64 GB machine needs no emulation")

# 3c. the ready-to-measure panel (reads only)
mdl = os.path.join(tempfile.mkdtemp(prefix="moe-ready-"), "x.gguf")
open(mdl, "wb").write(b"GGUF" + b"\0" * 4096)
saved_ready = (mb._on_battery, mb._big_programs, mb.mc.meminfo_total_gb, mb.mc.win_memory)
mb._on_battery = lambda: True; mb._big_programs = lambda limit_gb=1.0: [("browser", 3.2)]
mb.mc.meminfo_total_gb = lambda: 32.0; mb.mc.win_memory = lambda: (0, 0)
rd = mb.readiness(mdl, pairs=2)
lv = {c["id"]: c for c in rd["checks"]}
check(lv["size"]["level"] == "bad" and not rd["ready"] and lv["size"]["fix"], "ready: a model that fits in RAM is flagged bad, with the way out")
check(lv["power"]["level"] == "warn" and "charger" in lv["power"]["fix"] and lv["programs"]["level"] == "warn" and "browser 3.2 GB" in lv["programs"]["text"], "ready: battery and big programs are warnings with a fix")
mb._on_battery = lambda: False; mb._big_programs = lambda limit_gb=1.0: []
mb.mc.meminfo_total_gb = lambda: 0.000001
rd = mb.readiness(mdl, pairs=2)
check(rd["ready"] and {c["id"]: c for c in rd["checks"]}["power"]["level"] == "ok" and rd["checks"][-1]["id"] == "estimate" and rd["minutes"] >= 8, "ready: bigger than RAM on mains: ready, with an estimate")
check(mb.estimate(66, 2)[0] > mb.estimate(66, 1)[0] and mb.estimate(66, 1)[1] == 4 * 66, "ready: the estimate grows with the pairs; GB read = runs x model size")
mb._on_battery, mb._big_programs, mb.mc.meminfo_total_gb, mb.mc.win_memory = saved_ready

FAKE_TEXT = {"stock": "same", "moe-cache": "same"}
facts = {"system": "Linux 6.8", "cpu": "Test CPU", "ram": "32 GB total", "gpu": f"Vulkan0 (Test GPU), driver 1.2 on {host}", "moe-cache": "0.3.2",
         "disk": f"files in {os.path.expanduser('~')}/models", "drive speed": "3.1 GB/s", "model": r"D:\Private Stuff\models\x.gguf, 66 GB"}
mb.doctor_facts = lambda m, ls, ram: (False, dict(facts), [])
mb.server_info = lambda ls: (dev("Vulkan0"), "version: 11669 (620d2225c)")
mb.run_one = fake_run
ui.header_quant = lambda p: "Q2_0"
mb.mc.port_busy = lambda p: False
flush_ok = [True]
ui.flush_model_cache = lambda m, other: (flush_ok[0], "flushed" if flush_ok[0] else "no folder with other big files")
plan = ["plugin"]
mb.launcher_plan = lambda m, ls, ram, ctx, extra, limit_gb=None: (plan[0], "env MOE_CACHE_SIZE_GIB=auto llama-server -m x -c 8192 --n-cpu-moe 30")
try:
    out = os.path.join(tmp, "out dir")
    rc = mb.bench_report([model, "--out", out, "--llama-server", "llama-server"])
    files = sorted(os.listdir(out))
    check(rc == 0 and len(files) == 2 and files[0].endswith(".json") and files[1].endswith(".md"), f"exit 0, .md and .json written ({files})")
    md = open(os.path.join(out, files[1]), encoding="utf-8").read()
    js = open(os.path.join(out, files[0]), encoding="utf-8").read()
    order_ = ["njae benchmark report", "**Result:**", "| OS |", "| **Backend** | **Vulkan** |", "| llama.cpp |", "| File |", "| Launcher plan |",
              "| decode tok/s", "| prompt tok/s", "Checks: tokens IDENTICAL", "No prompts, answers"]
    check("**Verdict:** njae vs stock" in md and md.find("**Verdict:**") < md.find("| Machine |"), "the report carries the noise verdict above the tables")
    pos = [md.find(x) for x in order_]
    check(all(p >= 0 for p in pos) and pos == sorted(pos), "report sections present and in order")
    check("**COLD**" in md and calls == ["stock", "moe-cache", "moe-cache", "stock"], "COLD, and the runs went stock, njae, njae, stock")
    for bad, what in ((user, "user name"), (host, "host name"), (os.path.expanduser("~"), "home folder"), (model_dir, "model folder"), ("same", "answer text"),
                      ("Private Stuff", "another folder (Windows path)")):
        check(bad not in md and bad not in js, f"privacy: no {what} in the report or the .json")
    rj = json.loads(js)
    import moe_cache_record as rr
    check("Details (benchmark card format)" in md and "<details><summary>Record (JSON)" in md and rr.validate(rj["record"], rr.load_schema()) == [],
          "benchmark record: the card's detail lines and the record are in the report, and the record is valid against the schema")
    check(rj["record"]["outputs"]["identical_to_baseline"] == "yes" and rj["record"]["protocol"]["order"] == "ABBA" and len(rj["record"]["runs"]) == 4, "record: ABBA, four runs, identity yes")
    check("2.0x" in md, "decode ratio 2.0x in the result line")
    check(isinstance(rj.get("scrubbed"), dict) and rj["scrubbed"].get("user name or host name", 0) >= 1 and rj["scrubbed"].get("folder path", 0) >= 1, f"the .json lists what was removed, by kind ({rj.get('scrubbed')})")

    calls.clear(); flush_ok[0] = False
    rc = mb.bench_report([model, "--out", out, "--llama-server", "llama-server", "--flush-from", ""])
    md = open(os.path.join(out, sorted(f for f in os.listdir(out) if f.endswith(".md"))[-1]), encoding="utf-8").read()
    check("**WARM**" in md and md.count("cold start failed") == 1, "WARM stamp and one note (not one per run) when the cold start fails")
    flush_ok[0] = True

    FAKE_TEXT["moe-cache"] = "other"
    del EXTRAS[:]
    rc = mb.bench_report([model, "--out", out, "--warm"])
    # critic F3 / B1 on 0521d22e: the default report runs our default plans (no --exact); --exact is the mode that gives every arm --exact --no-long-prompt
    check(EXTRAS and all("--exact" not in e_ and "--no-long-prompt" not in e_ for e_ in EXTRAS), f"TOOLS-1636: the default report runs every arm without --exact / --no-long-prompt ({len(EXTRAS)} arms)")
    md = open(os.path.join(out, sorted(f for f in os.listdir(out) if f.endswith(".md"))[-1]), encoding="utf-8").read()
    check(rc == 0 and "tokens DIFFERENT" in md and "tokens differ: stock and njae ran our default plans" in md, "different tokens (default plans that match): reported with the explanation, exit 0")
    del EXTRAS[:]
    rc = mb.bench_report([model, "--out", out, "--warm", "--exact"])
    check(EXTRAS and all("--exact" in e_ and "--no-long-prompt" in e_ for e_ in EXTRAS), f"TOOLS-1636: in the --exact mode every arm runs with --exact --no-long-prompt ({len(EXTRAS)} arms)")
    md = open(os.path.join(out, sorted(f for f in os.listdir(out) if f.endswith(".md"))[-1]), encoding="utf-8").read()
    check(rc == 0 and "tokens DIFFERENT" in md and "tokens differ: stock and njae ran with --exact --no-long-prompt" in md, "different tokens (--exact): reported with the explanation, exit 0")
    FAKE_TEXT["moe-cache"] = "same"


    # long chat (--chat): the arms play the real conversation against fake servers (as tests/conversation_bench_test.py); the report carries the band table, the
    # verdict and a record that validates; the whole record (with turns) goes to .record.json, the issue text has none
    import http.server, socketserver, threading, types
    sys.path.insert(0, os.path.join(HERE, "..", "tools"))
    import conversation_bench as cb

    class FakeSrv(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"
        log_message = lambda *a: None

        def do_GET(self):
            b = json.dumps({"default_generation_settings": {"n_ctx": 4096}}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            s_ = self.server
            msgs = body["messages"]; total = sum(len(m["content"]) // 4 + 8 for m in msgs)
            common = sum(len(b["content"]) // 4 + 8 for a_, b in zip(s_.last, msgs) if a_ == b) if s_.last else 0
            pn = total - common
            ans = "word " * 60
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": ans}}]}).encode() + b"\n\n")
            tm = {"prompt_n": pn, "cache_n": common, "prompt_ms": pn / s_.p * 1000, "prompt_per_second": s_.p, "predicted_n": 60, "predicted_ms": 60 / s_.d * 1000, "predicted_per_second": s_.d}
            self.wfile.write(b"data: " + json.dumps({"choices": [], "timings": tm, "usage": {"prompt_tokens": total, "completion_tokens": 60}}).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            s_.last = msgs + [{"role": "assistant", "content": ans}]

    class Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
    servers = {}
    for name, p_, d_ in (("stock", 100.0, 10.0), ("moe-cache", 200.0, 20.0)):
        sv = Srv(("127.0.0.1", 0), FakeSrv); sv.p, sv.d, sv.last = p_, d_, []
        threading.Thread(target=sv.serve_forever, daemon=True).start(); servers[name] = sv
    chat_calls = []

    def fake_chat(model_, mode, a, port, workdir, key, plan_line):
        chat_calls.append((mode, a.ctx, a.max_turns, key))
        ns = cb.default_args(ctx=a.ctx, max_turns=a.max_turns or None, timeout=30, server_cmd=plan_line, load_s=3.0)
        run = cb._one(ns, "http://127.0.0.1:%d" % servers[mode].server_address[1], mode, log=lambda m: None)
        o = cb.overall(run)
        return {"mode": mode, "error": "", "chat": run, "decode": o["decode_tps"], "prefill": o["prompt_tps"], "ttft_s": o["ttft_s"], "load_s": 3.0, "plugin_active": mode == "moe-cache"}
    saved_chat = (mb.run_chat_arm, mb.mc.stored_key)
    mb.run_chat_arm = fake_chat; mb.mc.stored_key = lambda create=False: "test-key"
    out2 = os.path.join(tmp, "chat out")
    rc = mb.bench_report([model, "--out", out2, "--chat", "--ctx", "4096", "--max-turns", "6", "--llama-server", "llama-server"])
    fl = sorted(os.listdir(out2))
    check(rc == 0 and any(f.endswith(".record.json") for f in fl), f"--chat: exit 0, the whole record is written next to the report ({fl})")
    mdc = open(os.path.join(out2, [f for f in fl if f.endswith(".md")][-1]), encoding="utf-8").read()
    check([c[0] for c in chat_calls] == ["stock", "moe-cache", "moe-cache", "stock"] and all(c[1] == 4096 and c[2] == 6 and c[3] == "test-key" for c in chat_calls), "--chat: A B B A, the context, the turn limit and the key reach every run")
    check("**Long chat**" in mdc and "| band |" in mdc and "2.00x" in mdc and "**Verdict:** njae vs stock" in mdc and "not checked (long chat)" in mdc, "--chat: the report has the long-chat header, the band table (2.00x) and the verdict")
    recc = json.load(open(os.path.join(out2, [f for f in fl if f.endswith(".record.json")][0]), encoding="utf-8"))
    check(rr.validate(recc, rr.load_schema()) == [] and all("turns" in r for r in recc["runs"]) and recc["protocol"]["order"] == "ABBA", "--chat: the full record validates (turns kept, ABBA)")
    import re as _re
    issue_rec = json.loads(_re.search(r"```json\n(.*?)\n```", mdc, _re.S).group(1))
    check(all("turns" not in r for r in issue_rec["runs"]) and rr.validate(issue_rec, rr.load_schema()) == [] and len(mdc) < 60000, f"--chat: the issue text carries the record without per-turn lists, valid, under 60k characters ({len(mdc)})")
    check("test-key" not in mdc and "test-key" not in open(os.path.join(out2, [f for f in fl if f.endswith(".json") and not f.endswith("record.json")][0])).read(), "--chat: the API key is in no output file")
    check(mb.bench_report([model, "--out", out2, "--chat", "--scenario", "agent"]) == 2 and mb.bench_report([model, "--out", out2, "--chat", "--fast"]) == 2, "--chat with --scenario agent or --fast: refused (exit 2)")
    check((mb.chat_ctx(16), mb.chat_ctx(20), mb.chat_ctx(24), mb.chat_ctx(32), mb.chat_ctx(64), mb.chat_ctx(None)) == (16384, 16384, 32768, 65536, 65536, 65536), "chat context by RAM: 16k up to 20 GB, 32k up to 28 GB, else 65k")
    check(mb.estimate(66, 1, 65536)[0] > mb.estimate(66, 1, 0)[0] + 30, "the long chat's time estimate adds the conversation (about 10 min per run at 65k)")
    mb.run_chat_arm, mb.mc.stored_key = saved_chat
    for sv in servers.values():
        sv.shutdown()


    # memory-limit emulation (--limit-gb): refused where it cannot work, both arms get the limit, the report says EMULATED, the record says it and stays valid
    check(mb.limit_prefix(16)[:4] == ["systemd-run", "--user", "--scope", "--quiet"] and "MemoryMax=16G" in mb.limit_prefix(16) and "MemorySwapMax=0" in mb.limit_prefix(16) and mb.limit_prefix(16)[-1] == "--", "limit: systemd-run user scope, MemoryMax, no swap")
    saved_lim = mb.can_limit
    mb.can_limit = lambda: (False, "memory-limit emulation is Linux only")
    check(mb.bench_report([model, "--out", out, "--limit-gb", "16", "--warm"]) == 2, "limit: refused (exit 2) where the system cannot limit")
    mb.can_limit = lambda: (True, "")
    check(mb.bench_report([model, "--out", out, "--limit-gb", "2", "--warm"]) == 2 and mb.bench_report([model, "--out", out, "--limit-gb", "100000", "--warm"]) == 2, "limit: under 4 GB or not below the RAM: refused")
    seen_lim = []
    saved_run_one = mb.run_one
    mb.run_one = lambda m_, mode, a_, port: (seen_lim.append(a_.limit_gb), fake_run(m_, mode, a_, port))[1]
    plans_lim = []
    saved_plan = mb.launcher_plan
    mb.launcher_plan = lambda m_, ls_, ram_, ctx_, extra_, limit_gb=None: (plans_lim.append(limit_gb), saved_plan(m_, ls_, ram_, ctx_, extra_))[1]
    mb.mc.meminfo_total_gb = lambda: 64.0
    out3 = os.path.join(tmp, "limit out")
    rc = mb.bench_report([model, "--out", out3, "--limit-gb", "16", "--warm"])
    mdl_ = open(os.path.join(out3, [f for f in os.listdir(out3) if f.endswith(".md")][-1]), encoding="utf-8").read()
    recl = json.loads(_re_l.search(r"```json\n(.*?)\n```", mdl_, _re_l.S).group(1))
    check(recl["conditions"].get("memory_limit", "").startswith("EMULATED 16 GB") and rr.validate(recl, rr.load_schema()) == [], "limit: the record carries conditions.memory_limit and stays valid")
    check(rc == 0 and seen_lim == [16.0] * 4 and plans_lim == [16.0, 16.0], f"limit: every run and both plans get the limit ({seen_lim}, {plans_lim})")
    check("**EMULATED machine: 16 GB memory limit**" in mdl_ and "EMULATED machine: every server ran in a cgroup" in mdl_ and mdl_.find("EMULATED") < mdl_.find("**Result:**"), "limit: the report says EMULATED above the result and explains it in the notes")
    mb.run_one, mb.launcher_plan = saved_run_one, saved_plan
    mb.can_limit = saved_lim

    plan[0] = "stock"; calls.clear()
    check(mb.bench_report([model, "--out", out, "--warm"]) == 3 and calls == [], "model fits in RAM -> exit 3, nothing run")
    check(mb.bench_report([model, "--out", out, "--warm", "--force-plugin"]) == 0 and len(calls) == 4, "--force-plugin measures anyway")
    plan[0] = "plugin"

    rc = mb.bench_report([model, "--out", out, "--warm", "--scenario", "agent", "--gap", "0"])
    md = open(os.path.join(out, sorted(f for f in os.listdir(out) if f.endswith(".md"))[-1]), encoding="utf-8").read()
    check(rc == 0 and "agent turns: time to first token" in md and "9.0 / 1.0 / 0.5" in md and "4.0 / 0.8 / 0.4" in md, "--scenario agent: per-turn time to first token, stock and njae")
    rc = mb.bench_report([model, "--out", out, "--warm"])
    md = open(os.path.join(out, sorted(f for f in os.listdir(out) if f.endswith(".md"))[-1]), encoding="utf-8").read()
    check("agent turns" not in md, "default scenario: no agent row")

    # critic F3 on 0fec64fd (rule 7: test against our default): the default report times the default plans, drafting off; --exact is its own mode
    plan_calls, run_extra = [], []
    saved_plan2, saved_run2 = mb.launcher_plan, mb.run_one
    line_for = {"moe": "env MOE_CACHE_SIZE_GIB=auto llama-server -m x -c 8192 --n-cpu-moe 30", "stock": "llama-server -m x -c 8192 --n-cpu-moe 30"}
    mb.launcher_plan = lambda m_, ls_, ram_, ctx_, extra_, limit_gb=None: (plan_calls.append(list(extra_)), ("plugin", line_for["stock" if "--stock" in extra_ else "moe"]))[1]
    mb.run_one = lambda m_, mode, a_, port: (run_extra.append((mode, list(a_.extra))), fake_run(m_, mode, a_, port))[1]
    newest_md = lambda d_: open(os.path.join(d_, sorted(f for f in os.listdir(d_) if f.endswith(".md"))[-1]), encoding="utf-8").read()
    newest_js = lambda d_: json.loads(open(os.path.join(d_, sorted(f for f in os.listdir(d_) if f.endswith(".json"))[-1]), encoding="utf-8").read())
    try:
        o1 = os.path.join(tmp, "f3-default")
        rc = mb.bench_report([model, "--out", o1, "--warm"])
        md = newest_md(o1)
        check(rc == 0 and plan_calls and all("--exact" not in c and "--no-long-prompt" not in c for c in plan_calls)
              and run_extra and all("--exact" not in e and "--no-long-prompt" not in e for _, e in run_extra),
              f"critic F3: the default report plans and runs both arms without --exact / --no-long-prompt ({plan_calls}, {run_extra[:1]})")
        check("mode default plans, drafting off" in md and "Checks: tokens IDENTICAL" in md, "critic F3: the header says default plans, drafting off; matching plans: identity judged")
        plan_calls.clear(); run_extra.clear()
        o2 = os.path.join(tmp, "f3-exact")
        rc = mb.bench_report([model, "--out", o2, "--warm", "--exact"])
        md = newest_md(o2)
        check(rc == 0 and len(plan_calls) == 2 and all("--exact" in c and "--no-long-prompt" in c for c in plan_calls)
              and all("--exact" in e and "--no-long-prompt" in e for _, e in run_extra),
              f"critic F3: --exact gives both arms --exact --no-long-prompt ({plan_calls})")
        check("mode exact (both arms --exact --no-long-prompt" in md and "not our default's" in md and "Checks: tokens IDENTICAL" in md,
              "critic F3: the --exact header and a note say these speeds are not our default's")
        line_for["stock"] = "llama-server -m x -c 8192 -ub 512 --n-cpu-moe 30"
        line_for["moe"] = "env MOE_CACHE_SIZE_GIB=auto llama-server -m x -c 8192 -ub 4096 --n-cpu-moe 30"
        o3 = os.path.join(tmp, "f3-differ")
        rc = mb.bench_report([model, "--out", o3, "--warm"])
        md, js3 = newest_md(o3), newest_js(o3)
        check(rc == 0 and "Checks: tokens not judged (the two arms ran different default plans" in md and "-ub: stock 512, njae 4096" in md
              and js3["record"]["outputs"]["identical_to_baseline"] == "not checked",
              "critic F3: default plans that differ (-ub): identity not judged in the report and 'not checked' in the record")
        m3 = _rw.search(r"Checks: tokens [^;]*; answers readable yes; plugin active yes", md)
        check(m3 is not None, "critic F3: the not-judged Checks line still matches the CI pattern (no ';' inside the tokens word)")
        # B1 note on 0521d22e: --min-p differs on every real model (stock default vs the card's), but greedy requests make it unable to change an answer
        line_for["stock"] = "llama-server -m x -c 8192 --n-cpu-moe 30"
        line_for["moe"] = "env MOE_CACHE_SIZE_GIB=auto llama-server -m x -c 8192 --min-p 0 --n-cpu-moe 30"
        o4 = os.path.join(tmp, "f3-minp")
        rc = mb.bench_report([model, "--out", o4, "--warm"])
        md = newest_md(o4)
        check(rc == 0 and "Checks: tokens IDENTICAL" in md and "--min-p: stock default, njae 0" in md,
              "B1: plans that differ only in --min-p: identity still judged (greedy), the difference still in the notes")
        check(mb.arm_differences(line_for["moe"], line_for["stock"]) and not mb.arm_differences(line_for["moe"], line_for["stock"], skip=mb.IDENTITY_IGNORE_FLAGS),
              "B1: arm_differences reports --min-p, and leaves it out with skip=IDENTITY_IGNORE_FLAGS")
        check(mb.bench_report([model, "--out", o3, "--exact", "--fast"]) == 2 and mb.bench_report([model, "--out", o3, "--exact", "--chat"]) == 2, "critic F3: --exact with --fast or --chat is refused")
    finally:
        mb.launcher_plan, mb.run_one = saved_plan2, saved_run2

    mb.doctor_facts = lambda m, ls, ram: (True, {}, ["[FAIL] plugin  not found"])
    check(mb.bench_report([model, "--out", out]) == 2, "a doctor FAIL stops with exit 2")
finally:
    mb.doctor_facts, mb.launcher_plan, mb.run_one, mb.server_info, ui.flush_model_cache, ui.header_quant, mb.mc.port_busy = saved

# AUD-032: UNC and \\?\ paths are scrubbed down to the file name like drive-letter paths
_sc = mb.scrubber()
for src, want in ((r"\\NAS\share\q.gguf", "q.gguf"), (r"model=\\NAS\my share\sub\q.gguf ok", "model=q.gguf ok"),
                  (r"\\?\C:\Users\zed\models\q.gguf", "q.gguf"), (r"\\?\UNC\NAS\share\dir\q.gguf", "q.gguf"),
                  (r"D:\Private Stuff\x.gguf", "x.gguf"), ("see http://a.example/b", "see http://a.example/b")):
    got = _sc(src)
    check(got == want and "NAS" not in got and "zed" not in got, f"scrub: {src!r} -> {want!r} (got {got!r})")

# 5. bench-pack (LAUNCHER-1941): a whitelisted spec, the arms through the launcher's own start, one zip; fakes for the servers
import zipfile
import moe_cache_bench_pack as bp  # noqa: E402
spec_ok, errs_ok = bp.parse_spec('{"arms": [{"name": "A"}, {"name": "B", "engine": "stock", "exact": true, "ctx": 4096, "ram_gb": 12.5}], "label": "my box 1", "pairs": 1}')
check(not errs_ok and spec_ok["scenario"] == "answer" and spec_ok["tokens"] == 128 and spec_ok["arms"][0] == {"name": "A", "engine": "default", "exact": False}, f"pack spec: defaults filled ({errs_ok})")
bad_specs = {"an unknown top key": '{"arms": [{"name": "A"}], "cmd": "x"}', "an unknown arm key": '{"arms": [{"name": "A", "flags": "--host 0.0.0.0"}]}',
             "a name with a space and a semicolon": '{"arms": [{"name": "A; ls"}]}', "a string where a number goes": '{"arms": [{"name": "A", "ctx": "4096"}]}',
             "a bool as a number": '{"arms": [{"name": "A", "ctx": true}]}', "a context out of range": '{"arms": [{"name": "A", "ctx": 100}]}',
             "a repeated key": '{"arms": [{"name": "A", "name": "B"}]}', "NaN": '{"arms": [{"name": "A", "ram_gb": NaN}]}', "a list on top": '[1]',
             "no arms": '{"label": "x"}', "an empty arms list": '{"arms": []}', "seven arms": '{"arms": [' + ",".join('{"name": "A%d"}' % i for i in range(7)) + ']}',
             "the same arm name twice": '{"arms": [{"name": "A"}, {"name": "A"}]}', "an engine of our own invention": '{"arms": [{"name": "A", "engine": "plugin"}]}',
             "a path in the label": '{"arms": [{"name": "A"}], "label": "C:/Users/x"}', "ram of zero": '{"arms": [{"name": "A", "ram_gb": 0}]}',
             "a scenario that is not ours": '{"arms": [{"name": "A"}], "scenario": "bash"}', "an arm without a name": '{"arms": [{"engine": "stock"}]}', "not JSON": '{arms'}
for why, text in bad_specs.items():
    sp_, er_ = bp.parse_spec(text)
    check(sp_ is None and bool(er_), f"pack spec refused: {why} ({(er_ or ['accepted'])[0][:70]})")
big = os.path.join(tmp, "big.json")
open(big, "w").write('{"arms": [{"name": "A"}]}' + " " * 20000)
check(bp.load_spec(big)[0] is None and "limit" in bp.load_spec(big)[1][0] and bp.load_spec(os.path.join(tmp, "nope.json"))[0] is None, "pack spec: a file over 16 KiB or a missing file is refused")
two, _ = bp.parse_spec('{"arms": [{"name": "A"}, {"name": "B"}, {"name": "C"}], "pairs": 2}')
check(bp.run_order(spec_ok["arms"], 1) == ["A", "B", "B", "A"] and bp.run_order(two["arms"], 2) == ["A", "B", "C", "C", "B", "A"] * 2, "pack order: A B B A, mirrored per pair")
ar_x = bp.arm_args(spec_ok, spec_ok["arms"][1], "llama-server", 32.0)
ar_d = bp.arm_args(spec_ok, spec_ok["arms"][0], "llama-server", 32.0)
check(ar_x.extra == list(mb.BENCH_EXACT_ARGS) and ar_x.ram == "12.5" and ar_x.ctx == 4096 and ar_d.extra == [] and ar_d.ram is None and ar_d.ctx == 8192, "pack arm: exact adds only our constant flags; ram and ctx from the spec")
av_d, av_s = mb.arm_argv(model, "default", ar_d, 8099), mb.arm_argv(model, "stock", ar_d, 8099)
check("--stock" not in av_d and "--always-plugin" not in av_d and "--no-mtp" in av_d and "--no-ngram" in av_d and "--stock" in av_s and "--no-mtp" in av_s, "pack arm: the default arm adds neither --stock nor --always-plugin; drafting is off on both")
PLAN_OPEN, PLAN_LOCAL, PLAN_NONE = "srv -m x --host 0.0.0.0 --port 8099", "srv -m x --host 127.0.0.1", "srv -m x"
check(bool(bp.listen_problem(PLAN_OPEN)) and not bp.listen_problem(PLAN_LOCAL) and not bp.listen_problem(PLAN_NONE), "pack: a plan with a --host beyond this computer is refused")
os.environ["LLAMA_ARG_HOST"] = "0.0.0.0"
try:
    check("LLAMA_ARG_HOST" in bp.listen_problem(PLAN_NONE), "pack: LLAMA_ARG_HOST beyond this computer in the environment is refused")
finally:
    del os.environ["LLAMA_ARG_HOST"]
rn = lambda arm, dec, pre, text="t", exact=False, ctx=8192, err="": {"arm": arm, "mode": "default", "ctx": ctx, "exact": exact, "decode": dec, "prefill": pre, "text": text, "error": err, "plugin_active": True}
sm = bp.summarize_arms(spec_ok, [rn("A", 10.0, 100.0), rn("B", 20.0, 200.0, "x", True, 4096), rn("B", 20.2, 199.0, "x", True, 4096), rn("A", 10.2, 101.0)])
check(not sm["arms"]["A"]["void"] and not sm["arms"]["B"]["void"] and sm["arms"]["B"]["decode"] == 20.1 and sm["identity"] == {"4096": "IDENTICAL (2 runs, 1 arm(s))"}, f"pack summary: tight runs are ok, the exact arm is IDENTICAL ({sm['identity']})")
sm = bp.summarize_arms(spec_ok, [rn("A", 10.0, 100.0), rn("B", 20.0, 200.0, "x", True, 4096), rn("B", 20.2, 199.0, "y", True, 4096), rn("A", 11.0, 100.0)])
check("decode runs" in sm["arms"]["A"]["void"] and sm["identity"]["4096"].startswith("DIFFERENT"), f"pack summary: A vs A2 over 5 % is VOID, different exact tokens are DIFFERENT ({sm['arms']['A']['void']})")
sm = bp.summarize_arms(spec_ok, [rn("A", 10.0, 100.0), rn("B", 20.0, 200.0, "x", True, 4096), rn("B", 20.2, 199.0, err="OOM"), rn("A", 10.0, 100.0)])
check("good runs" in sm["arms"]["B"]["void"] and sm["identity"]["4096"].startswith("not checked"), "pack summary: a failed run voids its arm; one exact run is not an identity check")

PK = {"calls": [], "line": PLAN_LOCAL, "void": False}
def pk_run(model_, mode, a, port, tee=None):
    PK["calls"].append((mode, a.ctx, list(a.extra)))
    open(tee, "w", encoding="utf-8").write(f"loading {model_}\nuser {user} ran this under {os.path.expanduser('~')}/x\nserver listening on 127.0.0.1:{port}\n")
    return {"mode": mode, "decode": 30.0 if PK["void"] and len(PK["calls"]) == 4 else 20.0, "prefill": 200.0, "prompt_tokens": 2000, "ttft_s": 1.0, "text": "same words",
            "plugin_active": mode == "default", "load_s": 3.0, "error": ""}
pk_saved = (mb.doctor_facts, mb.launcher_plan, mb.run_one, mb.server_info, mb.mc.port_busy)
mb.doctor_facts = lambda m, ls, ram: (False, {"RAM": "32 GB"}, [])
mb.launcher_plan = lambda m, ls, ram, ctx, extra, limit=None: ("plugin", PK["line"])
mb.run_one, mb.server_info, mb.mc.port_busy = pk_run, (lambda ls: (dev("Vulkan0"), "version: 1 (abc)")), (lambda p: False)
specf = os.path.join(tmp, "spec.json")
open(specf, "w").write('{"label": "box 1", "arms": [{"name": "A"}, {"name": "B", "exact": true}, {"name": "C", "exact": true, "engine": "stock"}], "tokens": 16, "prompt_tokens": 300}')
try:
    outp = os.path.join(tmp, "pack out")
    check(bp.bench_pack([specf, "--model", model, "--out", outp, "--check"]) == 0 and not PK["calls"] and not os.path.exists(outp), "pack --check: nothing runs, nothing is written")
    check(bp.bench_pack([specf, "--model", model, "--out", outp]) == 0 and [c[0] for c in PK["calls"]] == ["default", "default", "stock", "stock", "default", "default"]
          and PK["calls"][1][2] == ["--exact", "--no-long-prompt"] and PK["calls"][0][2] == [], f"pack runs the arms A B C C B A through run_one ({PK['calls']})")
    zs = [x for x in os.listdir(outp) if x.endswith(".zip")]
    z = zipfile.ZipFile(os.path.join(outp, zs[0])) if len(zs) == 1 else None
    names_ = sorted(z.namelist()) if z else []
    check(names_ == sorted(["results.json", "report.md", "machine.json", "spec.json"] + [f"logs/0{i}-{n}.log" for i, n in enumerate("ABCCBA", 1)]), f"pack zip: results, report, machine facts, spec and six server logs ({names_})")
    alltxt = "\n".join(z.read(n).decode("utf-8") for n in names_) if z else ""
    check(user not in alltxt and "<name>" in alltxt and os.path.expanduser("~") not in alltxt and model_dir not in alltxt and "Flash-Next-Q2_0.gguf" in alltxt, "pack zip: user name, home and model folder are scrubbed; the file name stays")
    res = json.loads(z.read("results.json")) if z else {}
    check(res.get("summary", {}).get("identity") == {"8192": "IDENTICAL (4 runs, 2 arm(s))"} and "Vulkan" in res.get("backend", "") and "127.0.0.1 only" in res.get("machine", {}).get("listen", ""), f"pack results: exact arms IDENTICAL across engines, backend, listen ({res.get('summary', {}).get('identity')})")
    PK["calls"].clear(); PK["void"] = True
    check(bp.bench_pack([specf, "--model", model, "--out", outp + "2"]) == 0, "pack: a void arm still writes the zip")
    z2 = zipfile.ZipFile(os.path.join(outp + "2", [x for x in os.listdir(outp + "2") if x.endswith(".zip")][0]))
    check("VOID" in z2.read("report.md").decode("utf-8") and "is VOID" in z2.read("results.json").decode("utf-8"), "pack report: a spread over 5 % says VOID")
    PK["calls"].clear(); PK["void"] = False
    bad_f = os.path.join(tmp, "bad.json"); open(bad_f, "w").write('{"arms": [{"name": "A", "flags": "x"}]}')
    check(bp.bench_pack([bad_f, "--model", model, "--out", outp + "3"]) == 2 and not PK["calls"] and not os.path.exists(outp + "3"), "pack: a spec with an unknown key exits 2 before anything runs")
    check(bp.bench_pack([specf, "--model", os.path.join(tmp, "x.txt"), "--out", outp + "3"]) == 2 and not PK["calls"], "pack: a model that is not an existing .gguf exits 2")
    PK["line"] = PLAN_OPEN
    check(bp.bench_pack([specf, "--model", model, "--out", outp + "3"]) == 2 and not PK["calls"] and not os.path.exists(outp + "3"), "pack: a plan that listens beyond this computer exits 2 before any run")
finally:
    mb.doctor_facts, mb.launcher_plan, mb.run_one, mb.server_info, mb.mc.port_busy = pk_saved

print("bench-report test: " + ("PASS" if not FAILS else f"FAIL ({len(FAILS)})"))
sys.exit(1 if FAILS else 0)
