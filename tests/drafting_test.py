#!/usr/bin/env python3
"""drafting_test suite (13 cases): each case is a former tests/<name>.py, byte for byte between its markers (tests/suite_loader.py runs one case per interpreter;
the text between markers is never edited or indented here). python3 tests/drafting_test.py --list | --case NAME [-- ARGS] | (no argument: every case)"""
__import__("suite_loader").run(__file__)
# ==== case: drafting_label_test ====
#!/usr/bin/env python3
"""TOOLS-1614 (plan review F10, critic-opus-25 H1/M2/L3): tools/drafting_probe.py (shared by conversation_bench.py and agent_bench.py) reads what drafting a llama-server really ran, from REAL captures
(tests/fixtures/drafting_b13565/, the pin, and drafting_b12969/ with DRAFTING_FIXTURES=drafting_b12969: /props, /slots mid-run and after the run, the final responses and the INFO log of a server with and without --spec-type ngram-simple), no model.
A fake server then serves those real bodies to a whole run_conversation.
   python3 tests/drafting_label_test.py"""
import http.server, json, os, socketserver, sys, threading

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
sys.path.insert(0, os.path.join(HERE, "bin"))
import drafting_probe as dp  # noqa: E402
import conversation_bench as cb  # noqa: E402
import agent_bench as ab  # noqa: E402

FX = os.path.join(HERE, "tests", "fixtures", os.environ.get("DRAFTING_FIXTURES", "drafting_b13565"))   # PATCH-1336: the pin; DRAFTING_FIXTURES=drafting_b12969 checks the old capture
fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def fx(tag, name):
    with open(os.path.join(FX, tag, name), encoding="utf-8") as f:
        return f.read()


# ---- the real shape (H1): /props never shows the running drafting, /slots does
for tag, want in (("plain", []), ("ngram_simple", ["ngram-simple"])):
    props = json.loads(fx(tag, "props.json"))
    check(props["default_generation_settings"]["params"].get("speculative.types") == "none" and "speculative" not in props,
          f"{tag}: the real /props gives the DEFAULT 'none' (flat key, no top-level 'speculative') whatever the server runs")
    check(dp.slots_spec_types(json.loads(fx(tag, "slots_after.json"))) == want and dp.slots_spec_types(json.loads(fx(tag, "slots_mid.json"))) == want,
          f"{tag}: /slots (mid-run and after the run) gives {want}")
check(dp.slots_spec_types([{"id": 0, "params": {}}]) is None and dp.slots_spec_types([]) is None and dp.slots_spec_types({"error": "x"}) is None,
      "an idle slot (params {}), no slots or an error answer: not recorded (None)")
check(dp.parse_types("none,ngram-simple") == ["ngram-simple"] and dp.parse_types("none") == [] and dp.parse_types(None) is None and dp.parse_types("draft-mtp") == ["draft-mtp"],
      "the comma string is parsed; 'none' is an empty list")

# ---- the real responses: draft_n only when drafts were made
plain = json.loads(fx("plain", "chat_response.json"))["timings"]
ng = json.loads(fx("ngram_simple", "chat_response.json"))["timings"]
DN = {"drafting_b12969": (83, 47), "drafting_b13565": (84, 32)}[os.path.basename(FX)]     # the counts of each capture (the greedy text of the 0.6B model differs between the builds)
check("draft_n" not in plain and (ng["draft_n"], ng["draft_n_accepted"]) == DN, f"the real timings carry draft_n / draft_n_accepted only in the drafting run {DN}")
check("draft acceptance =" in fx("ngram_simple", "server.log") and "draft acceptance" not in fx("plain", "server.log"), "the INFO log line 'draft acceptance =' exists only in the drafting run")
comp = json.loads(fx("ngram_simple", "completion_response.json"))
check(comp["generation_settings"]["speculative.types"] == "none,ngram-simple", "the final non-OAI response carries generation_settings['speculative.types'] too")

# ---- labels (M2: a clean run is 'none' when the source can prove it)
check(dp.drafting_label([], None, 6) == "none" and dp.drafting_label([], 0, 6) == "none", "types read as none: none")
check(dp.drafting_label(None, None, 6) == "not recorded", "types not readable and 6 responses with no draft_n: not recorded (N3: not proof of none)")
check(dp.drafting_label(None, None, 0) == "not recorded" and dp.drafting_label(None, None, None) == "not recorded", "types not readable and no response read: not recorded")
check(dp.drafting_label(["ngram-simple"], 0, 6) == "ngram" and dp.drafting_label(["draft-mtp"], 5, 6) == "mtp" and dp.drafting_label(["draft-mtp", "ngram-mod"], 5, 6) == "both"
      and dp.drafting_label(["draft-simple"], 5, 6) == "draft" and dp.drafting_label(None, 7, 6) == "draft", "types name the kind; draft_n > 0 with no types says drafting ran")
check(ab.drafting_block is dp.drafting_block and cb.drafting_block is dp.drafting_block and ab.server_spec_types is dp.server_spec_types, "both bench tools use the one shared helper (L3)")
rows = [{"draft_n": 90, "draft_n_accepted": 51}, {}, {"draft_n": None}]
b = dp.drafting_block(["ngram-simple"], rows)
check(b["label"] == "ngram" and b["draft_n"] == 90 and b["draft_n_accepted"] == 51 and b["responses_with_draft"] == 1 and b["responses_read"] == 3 and "/slots" in b["label_source"], f"the block sums the rows ({b})")
b = dp.drafting_block(None, [{}, {}])
check(b["label"] == "not recorded" and b["draft_n"] is None and "no draft_n in 2 responses" in b["label_source"], f"unreadable types and no draft_n: not recorded, says why ({b})")
check(dp.drafting_block(None, [])["label"] == "not recorded", "no rows: not recorded")


# ---- a fake server that serves the REAL bodies; one whole run_conversation
class Fake(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *a):
        pass

    def _send(self, body, ctype="application/json", status=200):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(status); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        t = self.server.tag
        if self.path == "/props":
            self._send(fx(t, "props.json"))
        elif self.path == "/slots":
            if self.server.no_slots:
                self._send('{"error": {"message": "slots disabled"}}', status=501)
            else:
                self._send(fx(t, "slots_after.json") if self.server.ran else '[{"id": 0, "params": {}}]')
        else:
            self._send("{}", status=404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            self._send(json.dumps({"tokens": list(range(len(body.get("content", "")) // 4))}))
            return
        self.server.ran = True
        real = json.loads(fx(self.server.tag, "chat_response.json"))["timings"]
        tm = {"prompt_n": 10, "cache_n": 0, "prompt_ms": 100.0, "prompt_per_second": 100.0, "predicted_n": 16, "predicted_ms": 1600.0, "predicted_per_second": 10.0}
        for k in ("draft_n", "draft_n_accepted"):
            if k in real:
                tm[k] = real[k] // 3 if k == "draft_n" else real[k] // 3
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": "Answer " + "word " * 20}}]}).encode() + b"\n\n")
        msgs = body.get("messages") or []
        self.wfile.write(b"data: " + json.dumps({"choices": [], "timings": tm, "usage": {"prompt_tokens": sum(len(m["content"]) // 4 + 8 for m in msgs), "completion_tokens": 16}}).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


class Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def start(tag, no_slots=False):
    s = Srv(("127.0.0.1", 0), Fake)
    s.tag, s.ran, s.no_slots = tag, False, no_slots
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{s.server_address[1]}"


quiet = lambda *a, **k: None
for tag, label, types in (("ngram_simple", "ngram", ["ngram-simple"]), ("plain", "none", [])):
    u = start(tag)
    run = cb.run_conversation(u, "A", 4096, 32, 42, "", "m", 30, None, 2, None, False, False, quiet)
    d = run["drafting"]
    check(d["label"] == label and d["types"] == types, f"{tag}: a whole run reads /slots after the run and labels it {label} ({d['label']}, {d['types']}, {d['label_source']})")
    if tag == "ngram_simple":
        check(d["draft_n"] == (ng["draft_n"] // 3) * len(run["turns"]) and all(t["draft_n"] == ng["draft_n"] // 3 for t in run["turns"]), "the drafting run sums the per-turn draft_n")
    else:
        check(d["draft_n"] is None and all(t["draft_n"] is None for t in run["turns"]), "the plain run has no draft_n in any turn")
u = start("plain", no_slots=True)
run = cb.run_conversation(u, "A", 4096, 32, 42, "", "m", 30, None, 2, None, False, False, quiet)
check(run["drafting"]["types"] is None and run["drafting"]["label"] == "not recorded" and "no draft_n" in run["drafting"]["label_source"],
      "a server with /slots disabled and no draft_n: not recorded (N3), and it says why")
u = start("ngram_simple", no_slots=True)
run = cb.run_conversation(u, "A", 4096, 32, 42, "", "m", 30, None, 2, None, False, False, quiet)
check(run["drafting"]["types"] is None and run["drafting"]["label"] == "draft", "/slots disabled but draft_n > 0: label draft (drafting ran)")
check(dp.server_spec_types("http://127.0.0.1:1") is None, "a server that does not answer is not recorded")

print("FAIL: %d" % len(fails) if fails else "drafting label tests passed")
sys.exit(1 if fails else 0)
# ==== end: drafting_label_test ====
# ==== case: drafting_warmup_test ====
#!/usr/bin/env python3
"""DECODE-1520: with drafting on, the launcher keeps llama-server's 2-token warm-up (--warmup instead of its own --no-warmup), because drafting skips the
load-time probe decode and the plugin's start-up fill would land in the first request. Model-free.
   python3 tests/drafting_warmup_test.py"""
import os, sys
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin"))
import moe_cache as mc

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

base = ["llama-server", "-m", "m.gguf", "-ngl", "99", "--n-cpu-moe", "30", "-c", "65536", "-fa", "on", "--load-mode", "mmap", "--no-warmup", "--port", "8080"]
mtp = base + ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-n-ubatch", "512"]
c, line = mc.drafting_warmup(mtp, [])
check("--warmup" in c and "--no-warmup" not in c and line and "--warmup" in line, "MTP on: --no-warmup becomes --warmup, one start line")
check(c.index("--warmup") == base.index("--no-warmup") and len(c) == len(mtp), "in place: nothing else moves")
check(mtp.count("--no-warmup") == 1, "the input command is not changed")
c, line = mc.drafting_warmup(base + ["--spec-type=ngram-simple"], [])
check("--warmup" in c and line, "n-gram drafting (--spec-type=...) too")
c, line = mc.drafting_warmup(base, [])
check(c == base and line is None, "drafting off: unchanged (the load-time probe decode runs)")
c, line = mc.drafting_warmup(mtp + ["--no-warmup"], ["--no-warmup"])
check(c == mtp + ["--no-warmup"] and line is None, "your own --no-warmup stays")
c, line = mc.drafting_warmup(mtp, ["--warmup"])
check(c == mtp and line is None, "your own --warmup: the launcher changes nothing")
nw = [x for x in mtp if x != "--no-warmup"]
c, line = mc.drafting_warmup(nw, [])
check(c == nw and line is None, "no --no-warmup in the command: unchanged")
# DECODE-1661: "--spec-type none" is no drafting; the environment and a draft model with no type count
c, line = mc.drafting_warmup(base + ["--spec-type", "none"], [])
check("--no-warmup" in c and line is None, "--spec-type none: no drafting, --no-warmup stays")
c, line = mc.drafting_warmup(base + ["--spec-type=none"], [])
check("--no-warmup" in c and line is None, "--spec-type=none: no drafting")
c, line = mc.drafting_warmup(base + ["--spec-type", "none,draft-mtp"], [])
check("--warmup" in c and line, "--spec-type none,draft-mtp: drafting (the values add up)")
saved_env = dict(os.environ)
try:
    os.environ["LLAMA_ARG_SPEC_TYPE"] = "ngram-simple"
    c, line = mc.drafting_warmup(base, [])
    check("--warmup" in c and line, "LLAMA_ARG_SPEC_TYPE=ngram-simple in the environment: drafting")
    os.environ["LLAMA_ARG_SPEC_TYPE"] = "none"
    c, line = mc.drafting_warmup(base, [])
    check("--no-warmup" in c and line is None, "LLAMA_ARG_SPEC_TYPE=none: no drafting")
    del os.environ["LLAMA_ARG_SPEC_TYPE"]
    c, line = mc.drafting_warmup(base + ["-md", "draft.gguf"], [])
    check("--warmup" in c and line, "a draft model with no --spec-type (the server infers the type): drafting")
finally:
    os.environ.clear(); os.environ.update(saved_env)
# the stage is wired into the server path right after the hand-over stage
src = launcher_src.read_launcher_src()
check("cmd, warm_line = drafting_warmup(cmd, list(argv) + user_extra)" in src, "wired into the server command path")
# DECODE-1661: end to end, the real server stage chain in --dry-run on a fake machine (tests/launch_plan_test.py helpers, a synthetic MoE header with an MTP head)
import tempfile                                    # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import launch_plan_test as lp                      # noqa: E402
import gguf_plan                                   # noqa: E402
real_layers, real_help = gguf_plan.mtp_layers, mc.ls_help
gguf_plan.mtp_layers = lambda model: (1, 1)
mc.ls_help = lambda ls: lp.HELP_TEXT
def plan_cmd(opts, extra):
    with tempfile.TemporaryDirectory() as t:
        m = os.path.join(t, "moe.gguf"); lp.make_synthetic_model(m)
        r = lp.run_case("linux", opts, extra, m, t)
    lines = [l for l in r["stdout"].splitlines() if "llama-server" in l and " -m " in l]
    return r, (lines[-1] if lines else "")
try:
    r, cmdline = plan_cmd(["--ram", "12", "--mtp"], [])
    check(r["rc"] in (0, None) and "draft-mtp" in cmdline and " --warmup" in cmdline and "--no-warmup" not in cmdline,
          f"dry run with MTP on: the planned command has --warmup ({cmdline[-160:]!r}, rc {r['rc']})")
    check("drafting on: llama-server's 2-token warm-up runs at load" in r["stdout"] + r["stderr"], "dry run with MTP on: the start line is printed")
    r, cmdline = plan_cmd(["--ram", "12", "--no-mtp"], [])
    check("--no-warmup" in cmdline and "draft-mtp" not in cmdline, f"dry run with --no-mtp: --no-warmup stays ({cmdline[-120:]!r})")
    r, cmdline = plan_cmd(["--ram", "12", "--no-mtp"], ["--spec-type", "none"])
    check("--no-warmup" in cmdline, f"dry run with your --spec-type none: --no-warmup stays ({cmdline[-120:]!r})")
finally:
    gguf_plan.mtp_layers, mc.ls_help = real_layers, real_help
if fails:
    print(f"drafting warmup test: FAIL ({len(fails)})"); sys.exit(1)
print("drafting warmup test: all passed")
# ==== end: drafting_warmup_test ====
# ==== case: mtp_default_test ====
#!/usr/bin/env python3
"""DEFAULTS-1613 (owner 2026-12-21: "why is MTP and [n-gram] not already on? ... Why do we have to turn something on?"): MTP drafting is ON by default for users wherever the
model has an MTP head and llama-server has draft-mtp; OFF only in our own speed tests (they pass --no-mtp). The decision table (on, off by flag, off by --exact, off by --stock,
off for a dense model, off by fit), the restart without MTP when the start check fails with it on (and the remembered result), and the REAL launch path (lp.run_case with the
real stage chain, fake machine probes only). No model weights, no real server.   python3 tests/mtp_default_test.py"""
import json, os, sys, tempfile, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner")); sys.path.insert(0, os.path.join(HERE, "bin"))
import launch_plan_test as lp   # noqa: E402
import gguf_plan   # noqa: E402
import speed_feature_probe as sfp   # noqa: E402
import moe_cache_approx as ax   # noqa: E402
import moe_cache_probe as pr   # noqa: E402
mc = lp.mc
fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


# ---- 1. the table row and the pure decision ----
# DECODE-1860 (2026-12-28): the shipped row is OFF (emergency wrong-output guard, rule 6) until MTP's same-meaning gate passes; --mtp still turns it on.
check(ax.token_mode("mtp")["status"] == "lost" and not ax.default_on("mtp") and "mtp" not in ax.default_ids(), "row mtp: OFF by default (DECODE-1860 wrong-output guard)")
_MTP_SHIPPED_ON = ax.default_on("mtp")      # the shipped row, before the checks below set it on in-process (the help test at the end reads it)
_on, _why = mc.mtp_decide(None, ax.default_on("mtp"), 1, 1, True, False, loud=False)
check(not _on and _why and "held since 2026-12-28" in _why and "--mtp turns it on" in _why, f"guard: the start line says MTP is off, why, and how to turn it on ({_why})")
check("wrong-output guard (2026-12-28)" in ax.token_mode("mtp")["reason"] and "--mtp still turns it on" in ax.token_mode("mtp")["reason"] and "off by default" in ax.token_mode("mtp")["switch"],
      "row mtp says why it is off and how to turn it on")
# The rest of this file checks the default-on path (DEFAULTS-1613) with the row turned back on in this process only, so the path stays tested for when the gate passes.
ax.token_mode("mtp")["status"] = "kept"
check(ax.default_on("mtp"), "row mtp set to kept for the default-on checks below (this process only)")
check("owner 2026-12-21" in ax.token_mode("mtp")["reason"] and "speed tests" in ax.token_mode("mtp")["reason"], "row mtp keeps the owner's 12-21 reason and that our speed tests run it off")
check(mc.mtp_held("/m/Qwen4-35B-A3B-UD-Q4_K_M.gguf") is None, "the qwen4exp hold is dropped (MODELS-1364 findings predate the draft budget; record in MTP_QWEN4_WHY's comment)")
D = mc.mtp_decide
on, why = D(None, True, 1, 1, True, False, loud=False)
check(on and "MTP on: by default" in why and "--no-mtp turns it off" in why, f"default, head, server has draft-mtp: on, said, with the way out ({why[:80]}...)")
on, why = D(True, True, 1, 1, True, False)
check(on and "(the default)" not in why and "--no-mtp turns it off" not in why, "--mtp: on, said as asked")
on, why = D(False, True, 1, 1, True, False)
check(not on and why == "njae: MTP off (--no-mtp)", "--no-mtp: off, said")
on, why = D(None, True, 0, 0, True, False, loud=False)
check(not on and why is None, "no head, plain server: off, quiet (nothing changes)")
on, why = D(None, True, 0, 1, True, False, loud=False)
check(not on and "quant dropped them" in why, "header declares a head the file lacks: off, said")
on, why = D(None, True, 1, 1, False, False, loud=False)
check(not on and "lacks --spec-type draft-mtp" in why, "head, old llama-server: off, said (a default the user would have had)")
on, why = D(None, True, 1, 1, True, False, dense=True)
check(on and "per-machine rule" in why, "dense model: on by default too, the per-machine rule decides after the fit (LAUNCHER-1641), said")
on, why = D(True, True, 1, 1, True, False, dense=True)
check(on, "dense model with --mtp: on")
on, why = D(None, True, 1, 1, True, True)
check(not on and "left as given" in why, "your own --spec-type / -md: left as given")
on, why = D(None, False, 1, 1, True, False, loud=False)
check(not on and "row of the mode table is off" in why, "a build with the table row off: off, and says how to turn it on")
try:
    D(True, True, 0, 0, True, False); check(False, "--mtp with no head stops")
except SystemExit as e:
    check("no MTP head" in str(e), "--mtp with no head stops with the reason")

# ---- 1b. NJAE_MTP_KV_Q8 is read through the shared alias reader (ENGINE-2062, njae-rename-1): NJAE_ wins even when set empty ----
import moe_cache_draft as _mcd                     # noqa: E402
check(not _mcd.mtp_kv_q8_on({"NJAE_MTP_KV_Q8": "", "MOE_CACHE_MTP_KV_Q8": "1"}), "MTP_KV_Q8: NJAE_ set empty wins over the old spelling: off")
check(_mcd.mtp_kv_q8_on({"MOE_CACHE_MTP_KV_Q8": "1"}), "MTP_KV_Q8: only the old spelling set: on")
check(_mcd.mtp_kv_q8_on({"NJAE_MTP_KV_Q8": "1"}), "MTP_KV_Q8: NJAE_=1: on")
check(_mcd.mtp_kv_q8_on({"NJAE_MTP_KV_Q8": "Yes"}) and not _mcd.mtp_kv_q8_on({"NJAE_MTP_KV_Q8": "0"}) and not _mcd.mtp_kv_q8_on({}), "MTP_KV_Q8: on words; 0 and unset are off")

# ---- 2. mtp_args: the default, the flags, --exact, --stock ----
real_ml, real_help, real_say, real_dense = gguf_plan.mtp_layers, mc.ls_help, mc.say, mc.is_dense_model
said = []
gguf_plan.mtp_layers = lambda model: (1, 1)
mc.ls_help = lambda ls: "--spec-type draft-mtp"
mc.say = lambda s, err=False: said.append(s)
try:
    r = mc.mtp_args(None, False, "ls", "m.gguf", [], dense=False)
    check(list(r) == mc.MTP_ARGS and r.added and "MTP on: by default" in said[-1], f"default, plain server (not agent mode): MTP on, said ({r})")
    r = mc.mtp_args(None, True, "ls", "m.gguf", [], dense=False)
    check(list(r) == mc.MTP_ARGS and r.added, "default, agent mode: MTP on")
    check(mc.mtp_args(False, False, "ls", "m.gguf", [], dense=False) == [], "--no-mtp: off")
    said.clear()
    check(mc.mtp_args(None, False, "ls", "m.gguf", [], exact=True, dense=False) == [] and not said, "--exact: off, quiet (the --exact line names it)")
    check(mc.mtp_args(None, False, "ls", "m.gguf", [], dense=False, stock=True) == [], "--stock (the comparison arm): off by default")
    check(list(mc.mtp_args(True, False, "ls", "m.gguf", [], dense=False, stock=True)) == mc.MTP_ARGS, "--stock --mtp: on (you asked)")
    check(mc.mtp_args(None, False, "ls", "m.gguf", [], dense=True) == mc.MTP_ARGS, "dense model: on by default (LAUNCHER-1641: mtp_dense_stage decides)")
    check(mc.mtp_args(None, False, "ls", "m.gguf", ["--spec-type", "ngram-simple"], dense=False) == [], "your own --spec-type: nothing added")
    mc.ls_help = lambda ls: "--spec-type draft-mtp --spec-draft-n-ubatch N"
    r = mc.mtp_args(None, False, "ls", "m.gguf", [], dense=False)
    check(list(r) == mc.MTP_ARGS + ["--spec-draft-n-ubatch", "512"], "the draft micro-batch comes with the default too")
    # mtp_will_run (the rules decided before mtp_args that were measured with MTP off)
    A = types.SimpleNamespace
    check(mc.mtp_will_run(A(mtp=None, exact=False, stock=False), "ls", "m.gguf", [], False), "mtp_will_run: the default with a head: True")
    check(not mc.mtp_will_run(A(mtp=False, exact=False, stock=False), "ls", "m.gguf", [], False), "mtp_will_run: --no-mtp: False")
    check(not mc.mtp_will_run(A(mtp=None, exact=True, stock=False), "ls", "m.gguf", [], False), "mtp_will_run: --exact: False")
    check(not mc.mtp_will_run(A(mtp=None, exact=False, stock=False), "ls", "m.gguf", [], True), "mtp_will_run: dense: False")
    check(mc.mtp_will_run(A(mtp=True, exact=False, stock=False), "ls", "m.gguf", [], True), "mtp_will_run: --mtp: True")
    gguf_plan.mtp_layers = lambda model: (0, 0)
    check(not mc.mtp_will_run(A(mtp=None, exact=False, stock=False), "ls", "m.gguf", [], False), "mtp_will_run: no head: False")
finally:
    gguf_plan.mtp_layers, mc.ls_help, mc.say = real_ml, real_help, real_say

# ---- 3. mtp_strip and the fit stage ----
added = mc.MTP_ARGS + ["--spec-draft-n-ubatch", "512"]
cmd = ["llama-server", "-m", "x", "-c", "8192"] + added + ["-ub", "512", "--spec-draft-n-max", "2"]
check(mc.mtp_strip(cmd, added) == ["llama-server", "-m", "x", "-c", "8192", "-ub", "512", "--spec-draft-n-max", "2"], "mtp_strip takes each launcher pair out once")
check(mc.mtp_strip(["a", "--spec-type", "ngram-simple"], added) == ["a", "--spec-type", "ngram-simple"], "mtp_strip leaves another --spec-type alone")
real_tl, real_say = mc.tune_launch, mc.say
said = []
mc.say = lambda s, err=False: said.append(s)
retunes = []
def fake_tl(a, extra, *rest):
    retunes.append(list(extra))
    return {"hard_room_mib": 50, "n_cpu_moe": 40, "inputs": []}, {"desk": 1}, "512"
mc.tune_launch = fake_tl
try:
    a = types.SimpleNamespace(mtp=None)
    ex = ["-c", "8192"] + list(mc.MTP_ARGS)
    m = mc.MtpArgs(mc.MTP_ARGS); m.added = True
    tuned = {"hard_room_mib": -300, "n_cpu_moe": 40, "inputs": [{"setting": "mtp_draft_mib", "value": 900}]}
    t2, d2, u2, m2 = mc.mtp_fit_stage(a, ex, "ls", "m", 8192, None, None, "off", False, 0, tuned, {}, None, m)
    check(ex == ["-c", "8192"] and list(m2) == [] and not getattr(m2, "added", False) and retunes == [["-c", "8192"]], "off by fit: the MTP flags leave the command and the plan is made again without them")
    check(t2["hard_room_mib"] == 50 and "MTP off: the plan does not fit the GPU with the MTP draft (300 MiB short" in said[-1] and "900 MiB" in said[-1], f"off by fit: said, with the shortfall and the draft ({said[-1][:120]})")
    retunes.clear(); said.clear()
    ex = ["-c", "8192"] + list(mc.MTP_ARGS)
    t2, d2, u2, m2 = mc.mtp_fit_stage(a, ex, "ls", "m", 8192, None, None, "off", False, 0, dict(tuned, hard_room_mib=10), {}, None, m)
    check(list(m2) == mc.MTP_ARGS and retunes == [["-c", "8192"]] and len(said) == 2 and "not decided by the per-machine rule" in said[0] and "layer count is not known" in said[0]
          and "MTP on by the per-machine forecast" in said[1] and "same expert layers" in said[1],
          f"a plan that fits, the layer count unknown: the forecast decides, said ({said[:2]})")
    check(ex == ["-c", "8192"] + list(mc.MTP_ARGS), "a plan that fits: the command keeps MTP")
    real_mel = mc.moe_expert_layers
    try:
        mc.moe_expert_layers = lambda model: 40
        for n, want in ((24, True), (28, False)):
            retunes.clear(); said.clear()
            ex = ["-c", "8192"] + list(mc.MTP_ARGS)
            t2, d2, u2, m2 = mc.mtp_fit_stage(a, ex, "ls", "m", 8192, None, None, "off", False, 0, dict(tuned, hard_room_mib=10, n_cpu_moe=n), {}, None, m)
            check((list(m2) == mc.MTP_ARGS) == want and (ex[-len(mc.MTP_ARGS):] == mc.MTP_ARGS) == want and len(said) == 1 and f"MTP {'on' if want else 'off'} by the per-machine rule" in said[0]
                  and f"{n} of the model's 40" in said[0], f"v2c' on the fit stage: {n}/40 on the CPU -> MTP {'on' if want else 'off'}, one line ({said[:1]})")
    finally:
        mc.moe_expert_layers = real_mel
    # LAUNCHER-1641: the plan without MTP has 10 more expert layers on the GPU: the forecast takes MTP off and the plan without it runs (no second retune)
    retunes.clear(); said.clear()
    a = types.SimpleNamespace(mtp=None, marker="mtp plan")
    def fake_tl2(a_, extra, *rest):
        retunes.append(list(extra)); a_.marker = "off plan"
        return {"hard_room_mib": 50, "n_cpu_moe": 30, "ub": 2048, "inputs": []}, {"desk": 2}, "2048"
    mc.tune_launch = fake_tl2
    t2, d2, u2, m2 = mc.mtp_fit_stage(a, ex, "ls", "m", 65536, None, None, "off", False, 0, dict(tuned, hard_room_mib=10), {}, None, m)
    check(list(m2) == [] and ex == ["-c", "8192"] and t2["n_cpu_moe"] == 30 and d2 == {"desk": 2} and len(retunes) == 1 and a.marker == "off plan",
          "forecast off (10 layers lost at 64k): MTP leaves the command, the plan without it is the one planned for the forecast (its state kept)")
    check(any("MTP off by the per-machine forecast" in x and "10 more expert layers" in x for x in said) and any("MTP off: the per-machine forecast says" in x for x in said),
          f"forecast off: both lines said ({said})")
    retunes.clear(); said.clear()
    ex = ["-c", "8192"] + list(mc.MTP_ARGS)
    a = types.SimpleNamespace(mtp=None, marker="mtp plan")
    def fake_tl3(a_, extra, *rest):
        retunes.append(list(extra)); a_.marker = "off plan"
        return {"hard_room_mib": 50, "n_cpu_moe": 39, "ub": 2048, "inputs": []}, {"desk": 2}, "2048"
    mc.tune_launch = fake_tl3
    t2, d2, u2, m2 = mc.mtp_fit_stage(a, ex, "ls", "m", 8192, None, None, "off", False, 0, dict(tuned, hard_room_mib=10), {}, None, m)
    check(list(m2) == mc.MTP_ARGS and t2["n_cpu_moe"] == 40 and a.marker == "mtp plan" and d2 == {},
          "forecast on (1 layer lost at 8k): the MTP plan and its state stay (the plan made for the forecast leaves no trace)")
    mc.tune_launch = fake_tl
    retunes.clear(); said.clear()
    a = types.SimpleNamespace(mtp=True)
    t2, d2, u2, m2 = mc.mtp_fit_stage(a, ex, "ls", "m", 8192, None, None, "off", False, 0, tuned, {}, None, m)
    check(list(m2) == mc.MTP_ARGS and not retunes, "your own --mtp: kept even when the plan does not fit (you asked)")
    check(said and "warning: with your --mtp the plan is 300 MiB short" in said[-1] and "--no-mtp" in said[-1], f"your own --mtp that cannot fit: the start warns before the load (R22, laptop Flash-Next 64k) ({said[-1:]})")
    said.clear()
    mc.mtp_fit_stage(a, ex, "ls", "m", 8192, None, None, "off", False, 0, dict(tuned, hard_room_mib=10), {}, None, m)
    check(not said, "your own --mtp that fits: nothing said")
finally:
    mc.tune_launch, mc.say = real_tl, real_say

# ---- 4. the start check: one restart without MTP ----
with tempfile.TemporaryDirectory() as tmp:
    model = os.path.join(tmp, "m.gguf"); open(model, "wb").write(b"GGUF" + b"\0" * 64)
    real_cd, real_http, real_rco, real_say = mc.CACHE_DIR, mc.http, mc.run_child_once, mc.say
    mc.CACHE_DIR = tmp
    said = []
    mc.say = lambda s, err=False: said.append(s)
    state = {"cmd": None, "starts": []}
    answers = {}
    def fake_http(url, body, key=None, timeout=None):
        with_mtp = "draft-mtp" in state["cmd"]
        return 200, json.dumps({"content": answers["mtp" if with_mtp else "plain"], "tokens": []})
    class P:
        def terminate(self): pass
        def wait(self, timeout=None): return 0
        def kill(self): pass
    def fake_rco(cmd, env, port=None, expect_plugin=False, mem_limit=None, allow_sleep=False, final=False, mtp_added=None, probe=None):
        state["cmd"] = [str(x) for x in cmd]; state["starts"].append((list(state["cmd"]), mtp_added))
        seen = {"ready": True, "oom": False}
        if probe and not mc.probe_check(probe, seen, P()):
            return 1, seen
        return 0, seen
    mc.http, mc.run_child_once = fake_http, fake_rco
    try:
        base = ["llama-server", "-m", model, "-c", "8192", "-ub", "512"] + list(mc.MTP_ARGS)
        def start(a, cmd=None):
            cmd = cmd or base
            state["starts"].clear(); said.clear()
            env = dict(os.environ)          # what run_launch_plan passes: the process environment plus the plan's own
            pcfg = mc.start_check_config(a, cmd, env, model, 8080, None, [], None)
            rc = mc._run_child(cmd, env, 8080, False, None, False, None, mtp_added=True, probe=pcfg["probe"], probe_retry=pcfg["retry"])
            return rc
        mk = lambda **k: types.SimpleNamespace(**dict(dict(dry_run=False, plan_json=False, no_probe=False, long_prompt=False, mtp=None, mtp_launcher_args=list(mc.MTP_ARGS)), **k))
        answers.update(mtp="log log log log log log log log", plain=" 41, 42, 43,")
        a = mk()
        rc = start(a)
        check(rc == 0 and len(state["starts"]) == 2 and "draft-mtp" in state["starts"][0][0] and "draft-mtp" not in state["starts"][1][0] and state["starts"][1][1] is False,
              f"garbage with MTP on, right without: one restart without MTP, which runs (rc {rc}, {len(state['starts'])} starts)")
        check(any("starting again once without MTP" in s for s in said) and any("passed without MTP" in s for s in said), "both steps are said")
        plan = types.SimpleNamespace(env=[], key_env=[], cmd=base, model=model)
        check(mc.start_check_mtp_bad(a, plan), "remembered: the next start with this plan is planned without MTP")
        check(not mc.start_check_mtp_bad(mk(mtp=True), plan), "your own --mtp is never planned away by the memory")
        os.remove(os.path.join(tmp, pr.CACHE_NAME))
        b4 = ["llama-server", "-m", model, "-c", "8192", "-ub", "4096", "-b", "4096"] + list(mc.MTP_ARGS)
        a4 = mk(long_prompt=True, ub="auto")
        rc = start(a4, b4)
        ubs = [(s[0][s[0].index("-ub") + 1], "draft-mtp" in s[0]) for s in state["starts"]]
        p4 = types.SimpleNamespace(env=[], key_env=[], cmd=b4, model=model, extra=[])
        check(rc == 0 and ubs == [("4096", True), ("2048", True), ("2048", False)], f"-ub 4096 long-prompt mode, MTP the cause: 4096 + MTP, 2048 + MTP, 2048 without MTP ({ubs})")
        check(mc.start_check_mtp_bad(a4, p4) and not mc.start_check_known_bad(a4, p4), "critic 09e5f6a7 #1: remembered against the 4096 plan the next start makes: planned without MTP (not blamed on -ub 4096)")
        check(mc._with_no_mtp(["m.gguf", "--ctx", "8", "--", "-fa", "on"]) == ["m.gguf", "--ctx", "8", "--no-mtp", "--", "-fa", "on"], "--no-mtp goes before the bare --")
        os.remove(os.path.join(tmp, pr.CACHE_NAME))
        answers.update(mtp="garbage garbage garbage garbage garbage garbage garbage garbage", plain="garbage garbage garbage garbage garbage garbage garbage garbage")
        rc = start(mk())
        check(rc == 3 and len(state["starts"]) == 2 and any("again, after the restart without MTP" in s for s in said), f"garbage with and without MTP: stop (exit 3), said (rc {rc})")
        os.remove(os.path.join(tmp, pr.CACHE_NAME))
        answers.update(mtp=" the end.", plain=" the end.")
        rc = start(mk())
        check(rc == 0 and len(state["starts"]) == 2 and any("with MTP or without it" in s and "not a pass" in s for s in said), "wrong both ways: starts, said as a note that is not a pass (ENGINE-1617 rule)")
        check(pr.cache_get(tmp, pr.cache_key(model, base, dict(os.environ))) == "indeterminate" and not mc.start_check_mtp_bad(a, plan), "wrong both ways: remembered 'indeterminate', not 'ok', and MTP is not planned away")
        check(not mc.start_check_mtp_bad(mk(), plan), "the same answer both ways is not remembered against MTP")
        os.remove(os.path.join(tmp, pr.CACHE_NAME))
        answers.update(mtp="log log log log log log log log", plain=" 41,")
        rc = start(mk(mtp=True))
        check(rc == 3 and len(state["starts"]) == 1, "your own --mtp: no restart without it (refused with the fix list)")
        os.remove(os.path.join(tmp, pr.CACHE_NAME))
        rc = start(mk(mtp_launcher_args=[]))
        check(rc == 3 and len(state["starts"]) == 1, "MTP not added by the launcher: no MTP restart")
        os.remove(os.path.join(tmp, pr.CACHE_NAME))
        answers.update(mtp=" 41, 42,", plain=" 41, 42,")
        rc = start(mk())
        check(rc == 0 and len(state["starts"]) == 1, "a passing check with MTP on: one start, MTP kept")
    finally:
        mc.CACHE_DIR, mc.http, mc.run_child_once, mc.say = real_cd, real_http, real_rco, real_say

# ---- 5. the real launch path (fake machine, a synthetic MoE file whose header is read as having a head) ----
with tempfile.TemporaryDirectory() as tmp:
    q = os.path.join(tmp, "moe.gguf"); lp.make_synthetic_model(q)
    gguf_plan.mtp_layers = lambda model: (1, 1)
    try:
        def go(opts=(), extra=(), machine="linux", flag="--dry-run"):
            r = lp.run_case(machine, ["--ctx", "8192"] + list(opts), list(extra), q, tmp, flag=flag)
            cmdl = [l for l in r["stdout"].splitlines() if "llama-server" in l and " -m " in l]
            return r["stderr"] + r["stdout"], (cmdl[-1] if cmdl else ""), r
        o, c, r = go()      # LAUNCHER-1641 v2c': this fake machine's MTP plan puts 30 of 40 expert layers on the CPU (75 %): off by the rule, on the real path
        check("draft-mtp" not in c and "MTP off by the per-machine rule" in o and "30 of the model's 40" in o and "--mtp turns it on" in o, f"v2c' real path: 75 % on the CPU, MTP off, said ({c[-90:]})")
        o, c, r = go(["--mtp"])
        check("--spec-type draft-mtp" in c and "per-machine rule" not in o, "v2c' real path: your --mtp keeps it on, the rule not asked")
        real_lv = mc.MTP_RULE_MOE_LEVEL
        mc.MTP_RULE_MOE_LEVEL = 0.80        # the same fake machine with the line moved above its plan, so the 'on' half of the real path is checked too
        o, c, r = go()
        check("--spec-type draft-mtp" in c and "MTP on: by default" in o and "--no-mtp turns it off" in o, f"default start: --spec-type draft-mtp, and the start line says it is on and how to turn it off ({c[-90:]})")
        o, c, r = go(["--agent"])
        check("--spec-type draft-mtp" in c, "agent mode: on")
        sfp.on(check, "MTP drafting", o, "default start")
        o, c, r = go(["--no-mtp"])
        check("draft-mtp" not in c and "MTP off (--no-mtp)" in o, "--no-mtp: off, said")
        sfp.off(check, "MTP drafting", o, "--no-mtp")
        o, c, r = go(["--exact"])
        check("draft-mtp" not in c, "--exact: off")
        sfp.off(check, "MTP drafting", o, "--exact")
        o, c, r = go(["--stock"])
        check("draft-mtp" not in c, "--stock: off")
        o, c, r = go(["--no-mtp", "--no-ngram"])
        check("--spec-type" not in c, "our speed-test arm (--no-mtp --no-ngram): no drafting at all")
        o, c, r = go(flag="--plan-json")
        check("draft-mtp" in r["stdout"], "--plan-json: the plan carries the MTP flags")
        mc.MTP_RULE_MOE_LEVEL = real_lv
    finally:
        gguf_plan.mtp_layers = real_ml

# ---- 6. our bench tools run drafting-free ----
import moe_cache_bench as mb   # noqa: E402
check(tuple(mb.BENCH_NO_DRAFTING) == ("--no-mtp", "--no-ngram"), "bench-report: both arms pass --no-mtp --no-ngram")
src = open(os.path.join(HERE, "tools", "agent_bench_pair.sh")).read()
check(src.count("--no-mtp --no-ngram") == 2, "agent_bench_pair.sh: the stock dry run and the njae arm pass --no-mtp --no-ngram")
src = open(os.path.join(HERE, "tools", "agent_bench_pair.ps1")).read()
check('[string]$Mtp = "off"' in src and '"off" { "--no-mtp", "--no-ngram" }' in src, "agent_bench_pair.ps1: -Mtp defaults to off (--no-mtp --no-ngram)")

# ---- the --mtp help text says what the shipped default does (rule 8: it once said "off for a dense model (measured slower)" while the per-machine rule turned
# it on; since the DECODE-1860 guard the shipped row is off, so the help must say OFF BY DEFAULT and how to turn it on) ----
H = " ".join(mc.SERVER_HELP.split())
hm = H[H.index("--mtp / --no-mtp"):H.index("--ngram / --no-ngram")]
check("off for a dense model" not in hm and "measured slower" not in hm, "help: --mtp does not say MTP is off for a dense model (the code never did that)")
if _MTP_SHIPPED_ON:
    check("ON BY DEFAULT" in hm and "OFF BY DEFAULT" not in hm, "help: the shipped mtp row is on, and the --mtp help says ON BY DEFAULT")
else:
    check("OFF BY DEFAULT" in hm and "ON BY DEFAULT" not in hm and "--mtp turns it on" in hm, "help: the shipped mtp row is off (wrong-output guard), and the --mtp help says OFF BY DEFAULT and --mtp turns it on")
check(mc.mtp_decide(True, _MTP_SHIPPED_ON, 1, 1, True, False, loud=False)[0], "help claim: --mtp turns it on with the shipped row")
check(mc.mtp_decide(None, _MTP_SHIPPED_ON, 1, 1, True, False, loud=False)[0] == _MTP_SHIPPED_ON, "help claim: the default follows the shipped row")

print("FAIL %d failed" % len(fails) if fails else "all passed")
sys.exit(1 if fails else 0)
# ==== end: mtp_default_test ====
# ==== case: mtp_fit_test ====
#!/usr/bin/env python3
"""LAUNCHER-1641: the per-machine MTP forecast (mtp_forecast, mtp_forecast_moe) on the measured cases it was built from, and the dense stage (mtp_dense_stage)."""
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import moe_cache as mc  # noqa: E402
import gguf_plan  # noqa: E402

fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


F = mc.mtp_forecast
# ---- 1. the measured MoE cases (each one the forecast must get right; sources in the MTP_FC_* comments) ----
check(F(65536, layers_lost=0)["on"], "MoE, same placement at 64k (PC Qwen3.6-35B-A3B --n-cpu-moe 21 both arms: MTP whole conversation -5.6 %): on")
r = F(65536, layers_lost=2)
check(r["on"] and r["ratio"] > 1.0, f"MoE, 2 layers lost at 64k (PC Qwen3.6 MTP plan 23 vs 21, Qwen4 29 vs 27: MTP shorter): on (ratio {r['ratio']:.3f})")
r = F(65536, layers_lost=5)
check(not r["on"], f"MoE, 5 layers lost at 64k (PC Qwen4 12-14: 35 vs 30 layers, prompt 0.46x): off (ratio {r['ratio']:.3f})")
check(F(8192, layers_lost=2)["on"], "MoE, 2 layers lost at 8k (outside tester's RTX 3070 Laptop, Qwen4 and Qwen3.6 warm runs: MTP faster): on")
check(F(8192, layers_lost=2)["ratio"] > F(65536, layers_lost=2)["ratio"], "a longer context weighs MTP's slower prompts more (ratio falls with the context)")
check(F(65536, layers_lost=1)["ratio"] > F(65536, layers_lost=3)["ratio"], "more layers lost = a lower ratio")
# ---- 2. the MoE plan pair: layers from the two plans, a smaller micro-batch on the MTP plan ----
M = mc.mtp_forecast_moe
r = M(65536, {"n_cpu_moe": 40, "ub": 1024}, {"n_cpu_moe": 39, "ub": 2048})
r0 = M(65536, {"n_cpu_moe": 40, "ub": 2048}, {"n_cpu_moe": 39, "ub": 2048})
check(r["prefill"] < r0["prefill"] and "-ub 1024 instead of 2048" in r["parts"] and "--n-cpu-moe 40" in r["parts"], f"a smaller -ub on the MTP plan lowers the prompt factor and is named ({r['parts']})")
check(not r["on"] and r0["on"], "our laptop's Qwen4-35B-A3B UD-IQ3_XXS 64k plans (40 at -ub 1024 vs 39 at -ub 2048): off; the same layers at the same -ub would be on")
r = M(8192, {"n_cpu_moe": 33, "ub": 2048}, {"n_cpu_moe": 31, "ub": 2048})
check(r["on"], "our laptop's Qwen4-35B-A3B 8k plans (33 vs 31): on")
r = M(65536, {"n_cpu_moe": 40, "ub": 2048}, None)
check(r["on"] and "could not be made" in r["parts"], "no plan without MTP: counted as no layers lost, said")
r = M(65536, {"n_cpu_moe": 999, "gpu_cache_mib": 2000, "ub": 2048}, {"n_cpu_moe": 999, "gpu_cache_mib": 2400, "ub": 2048})
check(r["on"] and "GPU expert cache" in r["parts"], "a GPU expert cache plan: no layer count, said")
# ---- 3. the dense cases ----
r = F(65536, dense=True, ram_gib_off=0.0, ram_gib_on=0.0, weights_gib=15.0)
check(not r["on"], f"dense, all on the GPU with and without MTP (PC Qwen3.8-27B 64k: 26.8 vs 27.8 tok/s): off (ratio {r['ratio']:.3f})")
r = F(131072, dense=True, ram_gib_off=0.0, ram_gib_on=0.8, weights_gib=15.0)
check(not r["on"] and r["decode"] < 1.0, f"dense, fits without MTP but spills with it (PC 27B 128k: 9.55 vs 15.4): off, decode below 1 (x{r['decode']:.2f})")
r = F(8192, dense=True, ram_gib_off=9.0, ram_gib_on=9.4, weights_gib=15.6)
check(r["on"] and r["decode"] > 1.3, f"dense, most of the model in RAM (outside tester's 3070, 27B Q4_K_M 8k: +50 %): on, decode x{r['decode']:.2f}")
line = mc.mtp_forecast_line(F(8192, dense=True, ram_gib_off=4.3, ram_gib_on=4.9, weights_gib=11.4), 8192, True)
check("per-machine forecast" in line and "not measured on this machine" in line and "--no-mtp turns it off" in line, f"the start line names the forecast, its source and the way out ({line[:90]}...)")

# ---- 4. mtp_dense_stage ----
said = []
real = (mc.say, mc.dense_gpu_fit_pair, mc.mtp_layer_skipped, mc.dense_spill_rule_applies, gguf_plan.mtp_draft_estimate_mib, mc.draft_compute_shared)
mc.say = lambda s, err=False: said.append(s)
mc.mtp_layer_skipped = lambda ls, extra, machine: True
mc.dense_spill_rule_applies = lambda a, ctx, machine, extra: False
est_kw = []
gguf_plan.mtp_draft_estimate_mib = lambda path, ctx, ub, floor=True, shared=False: (est_kw.append(shared), (200.0, "test"))[1]


def fit(over, model=10.5, kv=0.9, free=7.6):
    need = model + kv + 0.3 + 0.25
    r = {"fits": over <= 0, "over_gib": max(over, 0.0), "need_gib": free + max(over, 0.0) if over > 0 else need, "free_gib": free, "model_gib": model, "kv_gib": kv}
    return (r, dict(r))


try:
    fits = {}
    mc.dense_gpu_fit_pair = lambda a, model, ctx, machine, skip_mtp=False, **k: fits[skip_mtp]
    m = mc.MtpArgs(mc.MTP_ARGS); m.added = True
    a = types.SimpleNamespace(mtp=None, model="d.gguf", plan_ub=None)
    fits.update({True: fit(4.3), False: fit(4.5)})
    ex = ["-c", "8192"] + list(mc.MTP_ARGS)
    out = mc.mtp_dense_stage(a, ex, 8192, "ls", None, m, True)
    check(list(out) == mc.MTP_ARGS and ex[-len(mc.MTP_ARGS):] == mc.MTP_ARGS and any("MTP on by the per-machine rule" in x and "41 %" in x and x.endswith("--no-mtp turns it off") for x in said), f"dense spilled at 8k (4.3 of 10.5 GiB in RAM): MTP stays on by the rule, said ({said})")
    said.clear()
    fits.update({True: fit(-0.5, model=13.0, free=15.0), False: fit(-0.2, model=13.2, free=15.0)})
    ex = ["-c", "65536"] + list(mc.MTP_ARGS)
    out = mc.mtp_dense_stage(a, ex, 65536, "ls", None, m, True)
    check(list(out) == [] and not getattr(out, "added", False) and ex == ["-c", "65536"] and any("MTP off by the per-machine rule" in x and "fits the GPU without MTP" in x and x.endswith("--mtp turns it on") for x in said),
          f"dense all on the GPU at 64k: MTP leaves the command, said ({said})")
    said.clear()
    ex = ["-c", "65536"] + list(mc.MTP_ARGS)
    out = mc.mtp_dense_stage(types.SimpleNamespace(mtp=True, model="d.gguf"), ex, 65536, "ls", None, m, True)
    check(list(out) == mc.MTP_ARGS and not said, "your own --mtp: not weighed, nothing said")
    mu = mc.MtpArgs(mc.MTP_ARGS)            # not added by the launcher (yours)
    check(list(mc.mtp_dense_stage(a, list(ex), 65536, "ls", None, mu, True)) == mc.MTP_ARGS and not said, "MTP not added by the launcher: left alone")
    check(mc.mtp_dense_stage(a, list(ex), 65536, "ls", None, m, False) is m, "a MoE model: not this stage's")
    # critic 0fec64fd M5 low (mtp-fit-1): the forecast's draft estimate counts the compute buffer the way the fit does: shared on a build that shares
    for sh in (True, False):
        mc.draft_compute_shared = lambda ls, extra=(), n_devices=1, env=None, _v=sh: _v
        est_kw.clear(); said.clear()
        fits.update({True: fit(4.3), False: fit(4.5)})
        m2 = mc.MtpArgs(mc.MTP_ARGS); m2.added = True
        mc.mtp_dense_stage(a, ["-c", "8192"] + list(mc.MTP_ARGS), 8192, "ls", None, m2, True)
        check(est_kw == [sh], f"dense forecast: the draft estimate gets shared={sh} from draft_compute_shared ({est_kw})")
    # v2c': between 'fits' and 10 % in RAM the rule does not decide; the forecast does, said
    said.clear(); fits.update({True: fit(0.8), False: fit(0.6)})
    m3 = mc.MtpArgs(mc.MTP_ARGS); m3.added = True
    mc.mtp_dense_stage(a, ["-c", "8192"] + list(mc.MTP_ARGS), 8192, "ls", None, m3, True)
    check(len(said) == 2 and "not decided by the per-machine rule" in said[0] and "per-machine forecast" in said[1], f"dense 6 % in RAM: the forecast decides, said ({said})")
    mc.dense_gpu_fit_pair = lambda *x, **k: None
    out = mc.mtp_dense_stage(a, list(ex), 65536, "ls", None, m, True)
    check(list(out) == mc.MTP_ARGS and said and "not known here" in said[-1], "unknown fit: MTP stays on, said (R22)")
finally:
    mc.say, mc.dense_gpu_fit_pair, mc.mtp_layer_skipped, mc.dense_spill_rule_applies, gguf_plan.mtp_draft_estimate_mib, mc.draft_compute_shared = real

# ---- 5. LAUNCHER-1641 v2c': the rule ----
RM = mc.mtp_rule_moe
t = lambda n, **k: dict({"n_cpu_moe": n}, **k)
check(RM(t(23), t(21), 40)["on"] and "58 %" in RM(t(23), t(21), 40)["why"] and "Qwen3.6-35B-A3B" in RM(t(23), t(21), 40)["why"], "MoE 23/40 (PC Qwen3.6 record): on, the nearest record named")
check(RM(t(27), t(26), 40)["on"], "MoE 27/40 (67.5 %): on")
check(not RM(t(28), t(26), 40)["on"] and "Swift-Qwen4" in RM(t(28), t(26), 40)["why"], "MoE 28/40 = 70 %: off (the line is 'under 70 %'), the Swift laptop record named")
check(not RM(t(40), t(37), 40)["on"] and "10 % longer" in RM(t(40), t(37), 40)["why"], "MoE 40/40 (laptop deep record): off")
check(not RM(t(999), t(37), 40)["on"] and "40 of the model's 40" in RM(t(999), t(37), 40)["why"], "a placeholder --n-cpu-moe above the layer count counts as all layers")
check(RM(t(-3), t(-1), 40)["level"] == 0 and "0 of the model's 40" in RM(t(-3), t(-1), 40)["why"] and "without MTP 0)" in RM(t(-3), t(-1), 40)["why"], "critic N4: a negative --n-cpu-moe counts as 0 layers on the CPU (no negative share)")
check("a tie under our bar" in RM(t(28), t(26), 40)["why"], "critic N2: the 70 % record reads as a tie under our bar")
check(RM(t(23), None, 40) is None and RM(t(23), t(21, gpu_cache_mib=500), 40) is None and RM(t(23, gpu_cache_mib=1), t(21), 40) is None and RM(t(23), t(21), None) is None and RM(t(None), t(21), 40) is None,
      "unmatched (no plan without MTP, a GPU expert cache, unknown layer count or placement): the rule does not decide")
for r in (RM(t(23), t(21), 40), RM(t(30), t(28), 40), mc.mtp_rule_dense(5.0, 10.0), mc.mtp_rule_dense(0.0, 10.0)):
    ln = mc.mtp_rule_line(r)
    check(ln.startswith("njae: MTP o") and "by the per-machine rule:" in ln and "nearest record" in ln and ("our laptop" in ln or "our PC" in ln)
          and ln.endswith("--no-mtp turns it off" if r["on"] else "--mtp turns it on"), f"the rule line names the record, its machine label and the way out ({ln[:80]}...{ln[-30:]})")
RD = mc.mtp_rule_dense
check(RD(1.0, 10.0)["on"] and RD(0.0, 10.0)["on"] is False and RD(0.5, 10.0) is None and RD(1.0, 0) is None, "dense: 10 % in RAM on, fits off, 5 % undecided, unknown size undecided")
check(mc.moe_expert_layers("/nonexistent.gguf") is None, "expert layers of an unreadable model: unknown")

print("mtp_fit_test: " + ("all passed" if not fails else f"{len(fails)} failed"))
sys.exit(1 if fails else 0)
# ==== end: mtp_fit_test ====
# ==== case: mtp_pin_spec_test ====
#!/usr/bin/env python3
"""LAUNCHER-1641 (upstream note, so a pin bump is noticed): at the pinned llama.cpp (b13565) llama-server does not parse per-request drafting parameters
(tools/server/server-schema.cpp: speculative.n_max / n_min / p_min sit inside `#if 0`, "TODO: ... disable speculative parameter adjustments for now"). The MTP default is
therefore a per-machine rule at start, not a run-time probe that turns drafting off per request. This test reads the pinned server source and FAILS when that block is
enabled, so a pin bump revisits the probe. No source tree on disk (LLAMA_SRC, ../llama-<pin> or ../llama-<pin>-plain next to this checkout): skipped, said."""
import os, re, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def inside_if0(text, needle):
    """True when the first line holding `needle` sits inside an `#if 0` block (nested #if counted)."""
    depth, zero = 0, []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#if"):
            depth += 1
            zero.append(re.match(r"#if\s+0\b", s) is not None)
        elif s.startswith("#endif") and depth:
            depth -= 1
            zero.pop()
        elif s.startswith("#else") and zero:
            zero[-1] = not zero[-1]
        if needle in line:
            return any(zero)
    return None          # not found


# the detector itself
check(inside_if0("a\n#if 0\nx(\"speculative.n_max\")\n#endif\n", "speculative.n_max") is True, "detector: inside #if 0")
check(inside_if0("a\n#if 1\nx(\"speculative.n_max\")\n#endif\n", "speculative.n_max") is False, "detector: an enabled block")
check(inside_if0("#if 0\n#else\nx(\"speculative.n_max\")\n#endif\n", "speculative.n_max") is False, "detector: the #else half of #if 0 is enabled")
check(inside_if0("x(\"speculative.n_max\")\n", "speculative.n_max") is False and inside_if0("y\n", "speculative.n_max") is None, "detector: plain code, and not found")

readme = open(os.path.join(HERE, "patches", "llama.cpp", "README.md")).read()
m = re.search(r"\*\*Pinned base:\*\* release `(b\d+)`", readme)
pin = m.group(1) if m else None
check(pin is not None, f"patches/llama.cpp/README.md names the pinned base ({pin})")
up = os.path.dirname(HERE)
cands = [os.environ.get("LLAMA_SRC")] + ([os.path.join(up, f"llama-{pin}"), os.path.join(up, f"llama-{pin}-plain")] if pin else [])
src = next((c for c in cands if c and os.path.isfile(os.path.join(c, "tools", "server", "server-schema.cpp"))), None)
if src is None:
    print(f"  skip: no llama.cpp {pin} tree with tools/server/server-schema.cpp (set LLAMA_SRC); the per-request drafting block is not checked here")
else:
    text = open(os.path.join(src, "tools", "server", "server-schema.cpp"), encoding="utf-8", errors="replace").read()
    r = inside_if0(text, '"speculative.n_max"')
    check(r is not None, f"{src}: server-schema.cpp still names speculative.n_max (if it moved, find where per-request drafting is parsed now)")
    check(r is not False, "the per-request drafting block is still compiled out at this pin" + ("" if r is not False else ": per-request drafting params are ON now, revisit the LAUNCHER-1641 run-time probe (a request could turn drafting off when it loses)"))

print("mtp_pin_spec_test: " + ("all passed" if not fails else f"{len(fails)} failed"))
sys.exit(1 if fails else 0)
# ==== end: mtp_pin_spec_test ====
# ==== case: mtp_served_edge_test ====
#!/usr/bin/env python3
"""LAUNCHER-1433: an MTP plan at or below a recorded out-of-memory --n-cpu-moe takes one layer more (mtp_served_edge_stage). Model-free.
   python3 tests/mtp_served_edge_test.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bin"))
import moe_cache as mc  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

said = []
mc.say = lambda s, err=False: said.append(s)
edge = [40]
real_known_failed_edge = mc.known_failed_edge
mc.known_failed_edge = lambda a, machine, ls, model, ctx, cmd, engine: edge[0]
sys.path.insert(0, os.path.join(ROOT, "planner"))
import gguf_plan  # noqa: E402
heads = [0]
gguf_plan.mtp_layers = lambda model: (heads[0], heads[0])
mc.planner_path = lambda: None
MTP = ["llama-server", "-m", "x.gguf", "--n-cpu-moe", "40", "--spec-type", "draft-mtp"]
st = lambda cmd, user=(), n=40, layers=41: mc.mtp_served_edge_stage(None, list(cmd), str(n), list(user), None, "ls", "x.gguf", 32768, "plugin", layers)
cmd, n = st(MTP)
check(n == "41" and mc.arg_after(cmd, "--n-cpu-moe") == "41" and "ran out of GPU memory here at 40" in said[-1], f"failed at 40, plan 40 -> 41 and says why [{n} {said[-1:]}]")
cmd, n = st(MTP[:4] + ["38"] + MTP[5:], n=38)
check(n == "41", f"plan below the failed value also goes to failed + 1 [{n}]")
cmd, n = st(MTP[:4] + ["41"] + MTP[5:], n=41)
check(n == "41" and mc.arg_after(cmd, "--n-cpu-moe") == "41", "plan above the failed value: unchanged")
cmd, n = st(MTP, user=["--n-cpu-moe", "40"])
check(n == "40", "the user's own --n-cpu-moe is left as given")
cmd, n = st([x for x in MTP if x not in ("--spec-type", "draft-mtp")])
check(n == "40", "no MTP: unchanged")
# critic 58d40489 F3: MTP from the environment or a comma list counts as MTP, as the planner reads it
_NOSPEC = [x for x in MTP if x not in ("--spec-type", "draft-mtp")]
os.environ["LLAMA_ARG_SPEC_TYPE"] = "draft-mtp"
try:
    cmd, n = st(_NOSPEC)
    check(n == "41", f"F3: MTP from LLAMA_ARG_SPEC_TYPE alone takes the recorded edge [{n}]")
finally:
    os.environ.pop("LLAMA_ARG_SPEC_TYPE")
cmd, n = st(MTP[:-1] + ["draft-mtp,ngram-simple"])
check(n == "41", f"F3: a comma list (draft-mtp,ngram-simple) is MTP too [{n}]")
edge[0] = None
cmd, n = st(MTP)
check(n == "40", "nothing recorded: unchanged")
edge[0] = 41
cmd, n = st(MTP, layers=41)
check(n == "41", f"failed at 41 of 41 layers, plan 40 -> 41 (capped at the layer count) [{n}]")
cmd, n = st(MTP[:4] + ["41"] + MTP[5:], n=41, layers=41)
check(n == "41", f"already every layer on the CPU: unchanged [{n}]")
edge[0] = 40
cmd, n = st(MTP, user=["--n-cpu-moe=40"])
check(n == "40", "the user's --n-cpu-moe=N form is left as given too")
# the real line from the laptop run (handover drafting-1 files/abba/r1/mtp_2.server.log)
REAL = b"1.05.072.851 E ggml_vulkan: graph compute failed (vk::Device::allocateMemory: ErrorOutOfDeviceMemory); returning status -1\n"
check(mc.served_oom_line(REAL) and mc.served_oom_line(REAL.decode()), "served_oom_line: the real Vulkan line (bytes and text)")
check(not mc.served_oom_line(b"ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory\n") and not mc.served_oom_line(b"graph compute failed: aborted\n"),
      "served_oom_line: neither half alone")
# a 40-layer model with its MTP block inside (Qwen4): the block counts, so 40 -> 41 is allowed (the laptop dry run stayed at 40 before this)
heads[0] = 1
edge[0] = 40
cmd, n = st(MTP, layers=40)
check(n == "41", f"40 expert layers + 1 MTP block: failed at 40 -> 41 [{n}]")
cmd, n = st(MTP + ["-md", "head.gguf"], layers=40)
check(n == "40", f"a separate head file adds no block to the model: capped at 40 [{n}]")
heads[0] = 0
# critic b0566eb2 #1: the real chain, recorder factory -> Recorder.served_oom -> known_failed_edge, with the same command (only machine, build and model ids stubbed)
import tempfile, types  # noqa: E402
import load_record as lr  # noqa: E402
mc.known_failed_edge = real_known_failed_edge
mc.CACHE_DIR = tempfile.mkdtemp(prefix="served-e2e-")
mc.load_record_on = lambda: True
lr.build_id = lambda ls: "build1"
lr.model_id = lambda model: "model1"
gguf_plan.model_layout = lambda model: {"n_layers": 40}
gguf_plan.gpu_expert_bytes = lambda lay, n: 0
mach = types.SimpleNamespace(gpu_identity=lambda: "gpu1", free_vram_bytes=lambda: None)
A = types.SimpleNamespace(vram=None, vram_user=None, plan_free_mib=None, plan_free_source=None, plan_gpu_ident="gpu1")
def chain(dub_args, look_args=None):
    lr_dir = tempfile.mkdtemp(prefix="served-e2e-"); mc.CACHE_DIR = lr_dir
    run = ["llama-server", "-m", "x.gguf", "--n-cpu-moe", "40", "-c", "32768", "-ub", "2048", "--spec-type", "draft-mtp"] + dub_args
    make = mc.load_recorder_for(A, run, mach, "ls", "x.gguf", 32768, "plugin")
    rec = make(run)
    rec.feed("srv  load_model: model loaded")
    stored = rec.served_oom()
    look = run if look_args is None else run[:-len(dub_args)] + look_args if dub_args else run + look_args
    return stored, mc.known_failed_edge(A, mach, "ls", "x.gguf", 32768, look, "plugin")
check(chain(["--spec-draft-n-ubatch", "512"]) == (True, 40), f"e2e: stored at draft 512, found again for the same command [{chain(['--spec-draft-n-ubatch', '512'])}]")
check(chain(["--spec-draft-n-ubatch=512"]) == (True, 40), "e2e: the =N form is read the same on both sides")
check(chain(["--spec-draft-n-ubatch", "2048"], ["--spec-draft-n-ubatch", "512"])[1] is None, "e2e: a failure at draft 2048 is not found for a 512-draft plan")
check(chain(["--spec-draft-n-ubatch", "x"])[0] is True, "e2e: a non-number draft value still records (draft taken as the target's)")
check(mc.draft_ub_of(["--spec-draft-n-ubatch", "x"]) is None and mc.draft_ub_of(["--spec-draft-n-ubatch=256"]) == 256, "draft_ub_of: number, =N, garbage")
# critic 58d40489 L2: through the live log hook of run_child_once (a fake server that becomes healthy, then prints llama-server's Vulkan graph-compute OOM line)
import subprocess, tempfile as _tf
_fake = os.path.join(_tf.mkdtemp(), "fake_srv.py")
open(_fake, "w").write("import sys, time\ntime.sleep(1.2)\nsys.stderr.write('ggml_vulkan: Device memory allocation failed\\n')\n"
                       "sys.stderr.write('srv  process_single_task: graph compute failed: ErrorOutOfDeviceMemory\\n'); sys.stderr.flush()\ntime.sleep(0.8)\n")
class _Rec:
    calls = 0
    def feed(self, line): pass
    def served_oom(self): _Rec.calls += 1; return True
    note = None
def live(extra, env_type=None, added=None, text=False):
    _Rec.calls = 0
    _old = (mc._LOAD_RECORDER[0], mc.healthy, os.environ.get("LLAMA_ARG_SPEC_TYPE"))
    mc._LOAD_RECORDER[0] = lambda cmd: _Rec(); mc.healthy = lambda port: True
    if env_type: os.environ["LLAMA_ARG_SPEC_TYPE"] = env_type
    out = []; _say = mc.say; mc.say = lambda t, err=False: out.append(t)
    try:
        mc.run_child_once([sys.executable, _fake] + extra, dict(os.environ), port=65000, mtp_added=added)
    finally:
        mc.say = _say; mc._LOAD_RECORDER[0], mc.healthy = _old[0], _old[1]
        os.environ.pop("LLAMA_ARG_SPEC_TYPE", None)
        if _old[2] is not None: os.environ["LLAMA_ARG_SPEC_TYPE"] = _old[2]
    if text: return " ".join(out)
    return _Rec.calls, any("ran out of GPU memory while serving" in t for t in out)
check(live(["--spec-type", "draft-mtp"]) == (1, True), "L2: the live hook stores and says it for an MTP server (argv)")
check(live(["--spec-type", "draft-mtp,ngram-simple"]) == (1, True), "L2: ... and for a comma list")
check(live([], env_type="draft-mtp") == (1, True), "L2: ... and for MTP set only by LLAMA_ARG_SPEC_TYPE")
check(live([]) == (0, False), "L2: no MTP: the hook stays silent")
# critic 60aa879e F1/F2: the plan's own answer reaches the served-OOM advice through run_child_once(mtp_added=...)
_t = live(["--spec-type", "draft-mtp"], added=True, text=True)
check("Restart with --no-mtp" in _t and "also set by" not in _t.split("Restart with --no-mtp")[0], f"F2: mtp_added=True (launcher put the flags) says --no-mtp [{_t[-160:]}]")
_t = live(["--spec-type", "draft-mtp"], added=False, text=True)
check("--no-mtp does not" in _t, f"F2: mtp_added=False: the --spec-type is named as yours [{_t[-200:]}]")
# the wiring from the plan: run_launch_plan hands plan.mtp_added to run_child
import inspect
_src = inspect.getsource(mc.run_launch_plan)
check('mtp_added=bool(getattr(plan, "mtp_added", False))' in _src, "F2: run_launch_plan passes plan.mtp_added to run_child")
check("LAUNCHER_ADDED_MTP" not in _src and not hasattr(mc, "LAUNCHER_ADDED_MTP"), "F2: no process-global")
# critic 175180b3 finding 1: a served OOM with an unchecked (uncached) -hfd draft: said without the MTP claim, no layer stored; a cached repo with no file picked stays silent
_hc2 = _tf.mkdtemp(); os.environ["HF_HUB_CACHE"] = _hc2
try:
    _calls, _said = live(["-hfd", "org/nope"])
    _t = live(["-hfd", "org/nope"], text=True)
    check(_calls == 0 and "with a draft model (-hfd org/nope) that was not checked for an MTP head" in _t and "MTP ran out of GPU memory" not in _t and "not found in the launcher's HF cache" in _t, f"unchecked -hfd: worded without the MTP claim, nothing stored [{_t[:260]}]")
    _snap = os.path.join(_hc2, "models--org--cached", "snapshots", "abc"); os.makedirs(_snap); open(os.path.join(_snap, "plain.gguf"), "wb").write(b"x")
    _t = live(["-hfd", "org/cached"], text=True)
    check("ran out of GPU memory" not in _t and "not checked" not in _t, "a cached -hfd repo (no MTP file picked): silent, not 'unchecked'")
    _sub = os.path.join(_hc2, "models--org--subonly", "snapshots", "abc", "sub"); os.makedirs(_sub); open(os.path.join(_sub, "mtp-head.gguf"), "wb").write(b"x")
    _t = live(["-hfd", "org/subonly"], text=True)
    check("ran out of GPU memory" not in _t and "not checked" not in _t, "a cached -hfd repo whose only sidecar is in a subfolder (no file picked, the server skips it too): silent through the served branch")
finally:
    os.environ.pop("HF_HUB_CACHE", None)
print("FAILED: " + "; ".join(fails) if fails else "mtp_served_edge_test: all passed")
sys.exit(1 if fails else 0)
# ==== end: mtp_served_edge_test ====
# ==== case: seed_replay_test ====
#!/usr/bin/env python3
"""PREFILL-940: tools/seed_replay.py on synthetic traces (no model), and the recorder's prompt record in src/mc_compute.inl (source level).
   python3 tests/seed_replay_test.py"""
import os, re, struct, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
import seed_replay as sr

fails = []
def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


def prompt_rec(layer, hist):
    b = struct.pack("<hh", -1 - layer, len(hist))
    for e, c in hist:
        b += struct.pack("<hh", e, c)
    return b


def dec_rec(layer, ids):
    return struct.pack("<hh", layer, len(ids)) + struct.pack("<%dh" % len(ids), *ids)


def conv(reqs):
    """reqs: list of (prompt {layer: [(e, c)]}, decode tokens [{layer: ids}])"""
    b = b""
    for prompt, dec in reqs:
        for L in sorted(prompt):
            b += prompt_rec(L, prompt[L])
        for t in dec:
            for L in sorted(t):
                b += dec_rec(L, t[L])
    return b


tmp = tempfile.mkdtemp(prefix="seedreplay-")
# 2 layers x 32 experts = 64 slots; frac 0.125 -> 8 slots. Request 1 routes to experts 0..3 in both layers, request 2 to 8..11.
pad = {0: [(31, 1)], 1: [(31, 1)]}          # one pick of expert 31 so that every run sees 32 experts per layer
r1p = {L: [(e, 50) for e in range(4)] + pad[L] for L in (0, 1)}
r2p = {L: [(e, 500) for e in range(8, 12)] for L in (0, 1)}
r1d = [{0: [0, 1, 2, 3], 1: [0, 1, 2, 3]} for _ in range(300)]
r2d = [{0: [8, 9, 10, 11], 1: [8, 9, 10, 11]} for _ in range(300)]
p = os.path.join(tmp, "c.bin")
open(p, "wb").write(conv([(r1p, r1d), (r2p, r2d)]))
reqs = sr.load(p)
check(len(reqs) == 2 and len(reqs[0]["dec"]) == 300 and len(reqs[1]["dec"]) == 300, "two requests of 300 decode tokens are found")
check(reqs[1]["prompt"][(0, 8)] == 500 and reqs[0]["prompt"][(1, 31)] == 1, "prompt histograms are summed per (layer, expert)")
profiles = [lambda qi: sr.dec_counts([r for j, r in enumerate(reqs) if j != qi])]
res = sr.replay([reqs], profiles, [0.125], [256], 4096.0)[0.125]
pol = {k: {w: 100.0 * h / n for w, (h, n) in v.items()} for k, v in res["policies"].items()}
check(res["bank_slots"] == 8, f"bank = 12.5 % of 2 x 32 = 8 slots (got {res['bank_slots']})")
check(pol["prompt1"][0] == 100.0 and pol["oracle"][0] == 100.0, f"this request's prompt seeds the bank it decodes from: prompt1 {pol['prompt1'][0]:.0f} %, oracle {pol['oracle'][0]:.0f} %")
check(pol["profile"][0] == 0.0, f"the other request's profile holds none of these experts: profile {pol['profile'][0]:.0f} %")
check(pol["prompt"][0] == 100.0, f"the conversation's prompt so far (request 2's larger counts win): prompt {pol['prompt'][0]:.0f} %")
check(50.0 <= pol["blend"][0] <= 100.0, f"blend 0.3 profile + 0.7 prompt sits between them: {pol['blend'][0]:.0f} %")
check(pol["prompt"][256] == 100.0, "the first-256 window is counted")

# decode-only (old) trace: parses, no prompt records
p2 = os.path.join(tmp, "old.bin")
open(p2, "wb").write(conv([({}, r1d)]))
old = sr.load(p2)
check(len(old) == 1 and not old[0]["prompt"] and len(old[0]["dec"]) == 300, "a decode-only trace reads as one request without prompt records")

# a cut tail (a killed server) drops the last record with a warning (critic F5)
p3 = os.path.join(tmp, "cut.bin")
open(p3, "wb").write(open(p, "rb").read()[:-3])
cut = sr.load(p3)
check(len(cut) == 2 and len(cut[1]["dec"]) == 300 and any("cut decode record" in w for w in cut.warnings),
      f"a cut trace keeps what was whole and warns ({cut.warnings})")

# a 2-token verify batch in the middle of decode is skipped, not a new request (critic F4)
vb = conv([(r1p, r1d[:100])]) + b"".join(prompt_rec(L, [(5, 8)]) for L in (0, 1)) + b"".join(dec_rec(L, [0, 1, 2, 3]) for t in r1d[:100] for L in (0, 1))
p4 = os.path.join(tmp, "verify.bin"); open(p4, "wb").write(vb)
v = sr.load(p4)
check(len(v) == 1 and len(v[0]["dec"]) == 200 and v[0]["prompt"][(0, 5)] == 0 and any("verify" in w for w in v.warnings),
      f"a short batch after decode started is a verify batch: {len(v)} request(s), {len(v[0]['dec'])} tokens, {v.warnings}")

# one request and no usage file: no profile arm, not an empty bank that loses (critic F1)
out1 = subprocess.run([sys.executable, os.path.join(HERE, "tools", "seed_replay.py"), p2, "--fracs", "0.125", "--windows", "256"], capture_output=True, text=True)
prow = [l for l in out1.stdout.splitlines() if l.startswith("profile ")]
check(out1.returncode == 0 and "no profile to compare with" in out1.stdout and prow and "nan" in prow[0], f"one request without --usage: the profile row is blank ({prow})")

# leave-one-out is labelled ACAUSAL (critic F2); every bank has B slots, padding is reported (critic F3)
check("ACAUSAL" in out.stdout if (out := subprocess.run([sys.executable, os.path.join(HERE, "tools", "seed_replay.py"), p, "--fracs", "0.125", "--windows", "256"],
      capture_output=True, text=True)) else False, "leave-one-out profiles are labelled ACAUSAL")
bank, pad = sr.top({(0, 1): 1.0}, 4, [(0, 7), (0, 1), (0, 8), (0, 9)])
check(len(bank) == 4 and pad == 3 and (0, 1) in bank and (0, 7) in bank, f"a sparse arm is padded to B slots from the fill order ({sorted(bank)}, padded {pad})")

# a usage file gives the expert count and the headline (causal) profile
u = os.path.join(tmp, "m.usage")
cnt = [0.0] * 64
for e in range(8, 12):
    cnt[e] = cnt[32 + e] = 10.0
open(u, "wb").write(struct.pack("<iii", 1, 2, 32) + struct.pack("<64f", *cnt))
uo = subprocess.run([sys.executable, os.path.join(HERE, "tools", "seed_replay.py"), p, "--usage", u, "--fracs", "0.125", "--windows", "256"], capture_output=True, text=True)
check(uo.returncode == 0 and "causal" in uo.stdout and "of 64 experts =" in uo.stdout and "lower bound" not in uo.stdout, "--usage gives the causal headline and the model's expert count")

# the command line runs end to end
out = subprocess.run([sys.executable, os.path.join(HERE, "tools", "seed_replay.py"), p, "--fracs", "0.125", "--windows", "256"], capture_output=True, text=True)
check(out.returncode == 0 and "prompt1" in out.stdout and "100.0%" in out.stdout, "seed_replay.py prints the policy table")

# recorder (source level): the prompt record is written only with the switch, for batches of 2+ tokens, layer as -1 - layer; the decode record is unchanged
src = re.sub(r"//[^\n]*", "", open(os.path.join(HERE, "src", "mc_compute.inl"), encoding="utf-8").read())
check("if (s.trace_f && s.trace_prompt && n_tok > 1)" in src, "prompt records only with NJAE_TRACE_PROMPT and a batch of 2+ tokens")
check("(int16_t) (-1 - s.tensors[tidx[0]]->layer)" in src, "the prompt record's layer is -1 - layer")
check("if (s.trace_f && n_tok == 1) {" in src and "int16_t hdr[2] = { (int16_t) s.tensors[tidx[0]]->layer, (int16_t) n_used };" in src, "the decode record is unchanged")
state = open(os.path.join(HERE, "src", "mc_state.inl"), encoding="utf-8").read()
check('trace_prompt = trace_f != nullptr && mcenv::env_on("MOE_CACHE_TRACE_PROMPT")' in state, "NJAE_TRACE_PROMPT is read only when the trace file opened")

for f in os.listdir(tmp):
    os.remove(os.path.join(tmp, f))
os.rmdir(tmp)
print("seed_replay_test: " + ("PASS (0 failed)" if not fails else f"FAIL ({len(fails)} failed)"))
sys.exit(1 if fails else 0)
# ==== end: seed_replay_test ====
# ==== case: prefill_opt_test ====
#!/usr/bin/env python3
"""Unit tests for PREFILL-1640 L1/L2 and ENGINE-1639 opt-in launcher/planner switches.
Run: python3 tests/prefill_opt_test.py"""

import os
import sys
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
sys.path.insert(0, os.path.join(HERE, "planner"))
import gguf_plan as gp  # noqa: E402
import moe_cache as mc  # noqa: E402

fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


# 1. PREFILL-1640 L2: MOE_CACHE_DENSE_KV_FIT_ONLY=1 keeps f16 when q8_0 saves < 1.5 GiB and still spills
orig_pair = mc.dense_gpu_fit_pair
orig_say = mc.say
orig_skip = mc.mtp_layer_skipped
orig_rule = mc.dense_spill_rule_applies
notes = []
try:
    mc.say = lambda msg, err=False: notes.append(msg)
    mc.mtp_layer_skipped = lambda *a, **k: False
    mc.dense_spill_rule_applies = lambda *a, **k: False
    # 27B at 8k on 8 GB card: f16 KV = 0.5 GiB (spills 9.0), q8_0 KV = 0.27 GiB (saves 0.23 GiB, still spills 8.77)
    fake_triple = [
        {"fits": False, "kv_gib": 0.50, "over_gib": 9.00, "model_gib": 15.0, "fixed_gib": 1.0, "margin_gib": 0.5, "need_gib": 17.0, "free_gib": 7.5},
        {"fits": False, "kv_gib": 0.27, "over_gib": 8.77, "model_gib": 15.0, "fixed_gib": 1.0, "margin_gib": 0.5, "need_gib": 16.77, "free_gib": 7.5},
        {"fits": False, "kv_gib": 0.21, "over_gib": 8.71, "model_gib": 15.0, "fixed_gib": 1.0, "margin_gib": 0.5, "need_gib": 16.71, "free_gib": 7.5},
        {"fits": False, "kv_gib": 0.14, "over_gib": 8.64, "model_gib": 15.0, "fixed_gib": 1.0, "margin_gib": 0.5, "need_gib": 16.64, "free_gib": 7.5},
    ]
    mc.dense_gpu_fit_pair = lambda *a, **k: fake_triple

    class FakeM:
        windows = False
        def pick_gpu(self, l): return ("Vulkan0", "RTX 4060", 7500)
        def list_devices(self, ls): return ""

    os.environ["MOE_CACHE_DENSE_KV_FIT_ONLY"] = "1"
    a = types.SimpleNamespace(model="m.gguf", vram="7.5", fast=None, exact=False, stock=False,
                              approx_kv=False, kv_4bit=False, no_long_prompt=False, long_prompt=False,
                              ub="auto", partial_offload=False, forced_plugin_fits=False)
    extra = []
    kv_q8 = mc.kv_stage(a, extra, 8192, "llama-server", "", FakeM(), stock=False, dense=True)
    check(not kv_q8 and a.fast is None and any("keeping f16 KV cache" in n for n in notes),
          f"PREFILL-1640 L2: NJAE_DENSE_KV_FIT_ONLY=1 keeps f16 when q8_0 saves 0.23 GiB and still spills ({notes})")

    # When q8_0 actually FITS, MOE_CACHE_DENSE_KV_FIT_ONLY=1 still upgrades to q8_0
    notes.clear()
    fake_fits = [dict(fake_triple[0]), dict(fake_triple[1], fits=True, over_gib=0.0), fake_triple[2], fake_triple[3]]
    mc.dense_gpu_fit_pair = lambda *a, **k: fake_fits
    a2 = types.SimpleNamespace(model="m.gguf", vram="7.5", fast=None, exact=False, stock=False,
                               approx_kv=False, kv_4bit=False, no_long_prompt=False, long_prompt=False,
                               ub="auto", partial_offload=False, forced_plugin_fits=False)
    extra2 = []
    mc.kv_stage(a2, extra2, 8192, "llama-server", "", FakeM(), stock=False, dense=True)
    check(a2.fast == "kv", "PREFILL-1640 L2: NJAE_DENSE_KV_FIT_ONLY=1 still takes q8_0 when q8_0 actually fits")
finally:
    os.environ.pop("MOE_CACHE_DENSE_KV_FIT_ONLY", None)
    mc.dense_gpu_fit_pair = orig_pair
    mc.say = orig_say
    mc.mtp_layer_skipped = orig_skip
    mc.dense_spill_rule_applies = orig_rule

# 2. ENGINE-1639: the compact-bias plugin -ub stays 128 (the INKLING_PLUGIN_UB option is removed)
orig_say = mc.say
orig_lbuild = mc.ls_build_cached
orig_lmeta = mc.loop_meta
orig_ldflt = mc.loop_default_on
orig_lcu = mc.loop_compact_ub
notes.clear()
try:
    mc.say = lambda msg, err=False: notes.append(msg)
    mc.ls_build_cached = lambda ls: 13565
    mc.loop_meta = lambda m: ("qwen35moe", 24, 6, 18, 3, 24)
    mc.loop_default_on = lambda *a, **k: False
    mc.loop_compact_ub = lambda *a, **k: (False, None)
    a3 = types.SimpleNamespace(exact=False, cpu_only=False, ub="auto", n_cpu_moe=None,
                               loop_rule_compact=True, model_type={"loop": ("qwen35moe", 24, 6, 18, 3, 24)})
    extra3 = ["-ub", "2048"]
    ub_def, _ = mc.inkling_loop_stage(a3, list(extra3), "m.gguf", "2048", "12", None, False, ctx=8192, tuned=None, ls="ls", dense=False)
    check(ub_def == "128", f"ENGINE-1639: default keeps -ub 128 (got {ub_def})")

    # ENGINE-1639 (removed): the MOE_CACHE_INKLING_PLUGIN_UB option could never be reached (`elif compact` takes -ub 1024 first), so setting it changes nothing
    os.environ["MOE_CACHE_INKLING_PLUGIN_UB"] = "1"
    ex_opt = ["-ub", "2048"]
    ub_opt, _ = mc.inkling_loop_stage(a3, ex_opt, "m.gguf", "2048", "12", None, False, ctx=8192, tuned=None, ls="ls", dense=False)
    check(ub_opt == "128" and ex_opt[:2] == ["-ub", "128"], f"ENGINE-1639: NJAE_INKLING_PLUGIN_UB=1 is ignored now (got {ub_opt}, {ex_opt[:2]})")
finally:
    os.environ.pop("MOE_CACHE_INKLING_PLUGIN_UB", None)
    mc.say = orig_say
    mc.ls_build_cached = orig_lbuild
    mc.loop_meta = orig_lmeta
    mc.loop_default_on = orig_ldflt
    mc.loop_compact_ub = orig_lcu

print("FAILED: " + "; ".join(fails) if fails else "prefill_opt_test: all passed")
sys.exit(1 if fails else 0)
# ==== end: prefill_opt_test ====
# ==== case: draft_pick_lows_test ====
#!/usr/bin/env python3
"""LAUNCHER-1497 lows (critic ab3a4e3b): the -hfd draft is read from the snapshot refs/main names; with explicit --spec-type the sidecar order is the server's
(mtp, dflash, eagle3, dspark); the probe's shell crash codes 132/135/136 are crashes like 134/139. Model-free."""
import os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc   # noqa: E402
fails = 0
def check(ok, what):
    global fails
    print(("ok   " if ok else "FAIL ") + what)
    fails += 0 if ok else 1

# L1: two snapshots, refs/main names the new one
with tempfile.TemporaryDirectory() as d:
    repo = os.path.join(d, "models--n--snap")
    for snap, name in (("aaold", "Q-Q8_0.gguf"), ("zznew", "Q-Q4_K_M.gguf")):
        os.makedirs(os.path.join(repo, "snapshots", snap)); open(os.path.join(repo, "snapshots", snap, name), "w").close()
    os.makedirs(os.path.join(repo, "refs")); open(os.path.join(repo, "refs", "main"), "w").write("zznew\n")
    env = {"LLAMA_CACHE": d}
    p, k = mc.hf_draft_cached("n/snap:Q8_0", env)
    check(p is None, f"-hfd n/snap:Q8_0: the old snapshot's Q8_0 is not the server's cached view ({p})")
    p, k = mc.hf_draft_cached("n/snap", env)
    check(p and p.endswith(os.path.join("zznew", "Q-Q4_K_M.gguf")), f"-hfd n/snap: the refs/main snapshot's file is sized ({p})")
    os.remove(os.path.join(repo, "refs", "main"))
    p, k = mc.hf_draft_cached("n/snap:Q8_0", env)
    check(p and "aaold" in p, f"no refs/main: every snapshot is read, as before ({p})")
    check(mc.hf_snapshot_dir(os.path.join(repo, "snapshots")).endswith("*"), "no refs/main: the wildcard folder")

# L2: both sidecars cached, explicit types: the server's order
files = ["m-Q4_K_M.gguf", "dspark-x.gguf", "dflash-x.gguf"]
check(mc.hf_pick_draft_file(files, "", None, ["draft-dflash", "draft-dspark"])[1] == "dflash", "--spec-type draft-dflash,draft-dspark with both cached: dflash first (the server's order)")
check(mc.hf_pick_draft_file(files, "", None, [])[1] == "dspark", "no type: dspark before dflash (inferred order unchanged)")

# L4: probe exit codes
txt = "Available devices:\n  Vulkan0: NVIDIA GeForce RTX 4060 (8188 MiB, 7000 MiB free)\n"
for rc in (132, 134, 135, 136, 139, -11):
    check(mc.list_devices_crash_note("ls", rc, txt) is not None, f"probe exit {rc} after the device list: noted")
for rc in (0, 1, -2, -9, 130, 137):
    check(mc.list_devices_crash_note("ls", rc, txt) is None, f"probe exit {rc}: no crash note")
print("draft pick lows: " + (f"{fails} failed" if fails else "all passed"))
sys.exit(1 if fails else 0)
# ==== end: draft_pick_lows_test ====
# ==== case: mtp_cap_test ====
#!/usr/bin/env python3
"""LAUNCHER-1433 (critic a36c155b M2 / N3): an MTP start whose draft runs at the target's -ub (a llama-server without --spec-draft-n-ubatch, or your own --spec-type so the launcher
adds no flag) is planned at -ub 2048 when the launcher picks the micro-batch, with the cause named; a -ub you asked for stays, with the warning. Laptop only, synthetic GGUF + a fake
server whose --help text decides what it "has"."""
import contextlib, io, os, sys, tempfile
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "planner")); sys.path.insert(0, os.path.join(R, "bin")); sys.path.insert(0, os.path.join(R, "tests"))
import moe_cache as mc
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
import launch_plan_test as lpt
import struct

bad = 0


def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)


tmp = tempfile.mkdtemp()
mdl = os.path.join(tmp, "q36mtp.gguf")
MiB = 1 << 20


def write_gguf(path, meta, tensors):
    def s(x):
        b = x.encode(); return struct.pack("<Q", len(b)) + b
    kv = [s(k) + (struct.pack("<I", 8) + s(v) if isinstance(v, str) else struct.pack("<I", 4) + struct.pack("<I", v)) for k, v in meta.items()]
    infos, off = [], 0
    for name, size in tensors:
        infos.append(s(name) + struct.pack("<I", 1) + struct.pack("<Q", 1) + struct.pack("<IQ", 0, off)); off += size
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv)) + b"".join(kv) + b"".join(infos)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head); f.seek(len(head) + off + 63); f.write(b"\0")


meta = {"general.architecture": "qwen35moe", "qwen35moe.block_count": 41, "qwen35moe.nextn_predict_layers": 1, "qwen35moe.context_length": 262144,
        "qwen35moe.embedding_length": 2048, "qwen35moe.attention.head_count": 16, "qwen35moe.attention.head_count_kv": 2, "qwen35moe.attention.key_length": 256,
        "qwen35moe.attention.value_length": 256, "qwen35moe.expert_count": 256, "qwen35moe.expert_used_count": 8, "qwen35moe.expert_feed_forward_length": 512,
        "qwen35moe.full_attention_interval": 4}
t = [("token_embd.weight", 250 * MiB), ("output.weight", 300 * MiB)]
for b in range(41):
    t += [(f"blk.{b}.attn_q.weight", 12 * MiB), (f"blk.{b}.ffn_gate_exps.weight", 100 * MiB), (f"blk.{b}.ffn_up_exps.weight", 100 * MiB), (f"blk.{b}.ffn_down_exps.weight", 100 * MiB)]
t += [("blk.40.nextn.eh_proj.weight", 10 * MiB), ("blk.40.nextn.enorm.weight", 1 * MiB)]
write_gguf(mdl, meta, t)
open(os.path.join(tmp, "libggml-moe-cache.so"), "w").close()
mc.CACHE_DIR = os.path.join(tmp, "cache"); mc.KEY_FILE = os.path.join(mc.CACHE_DIR, "api.key"); mc.WINDOWS = False


def fake_server(name, has_flag):
    f = os.path.join(tmp, name)
    help_ = "--spec-type draft-mtp" + (" --spec-draft-n-ubatch N" if has_flag else "")
    open(f, "w").write("#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'version: 12969 (abcdef0)'; fi\nif [ \"$1\" = \"--help\" ]; then echo '%s'; fi\n" % help_)
    os.chmod(f, 0o755)
    return f


def run(ls, args):
    mc._LS_BUILD.clear()
    for k in list(getattr(mc, "_HELP_CACHE", {})):
        mc._HELP_CACHE.pop(k, None)
    a, ex, argv = mc.parse_server([mdl, "--llama-server", ls, "--ctx", "65536", "--ram", "24", *args])
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        m = lpt.FakeMachine(tmp, 16304, 15400)
        # DEFAULTS-1613: the fake server's own --help, also through the machine (FakeMachine.run's stub help would be cached for this binary when a plan with your own MTP
        # settings asks the machine first: mtp_layer_skipped; before MTP was a default, mtp_args always asked the real binary first)
        m.run = lambda cmd, **kw: __import__("subprocess").run(cmd, capture_output=True, text=True, timeout=30)
        pl = mc.launch_plan(a, ex, argv, machine=m, quiet=False)
    return pl, out.getvalue()


def ub_of(pl):
    return pl.cmd[pl.cmd.index("-ub") + 1] if "-ub" in pl.cmd else None


# 1. server WITHOUT the flag, the launcher picks -ub (long-prompt mode picks 4096 otherwise): capped at 2048, cause: the server
pl, txt = run(fake_server("ls_noflag", False), ["--mtp", "--long-prompt"])
check(ub_of(pl) == "2048" and "planned at -ub 2048 instead of 4096" in txt and "has no --spec-draft-n-ubatch" in txt, f"no flag on the server: planned at -ub 2048 (not 4096), cause named ({ub_of(pl)})")
# 2. same server, -ub asked: stays, with the warning naming the same cause
pl, txt = run(fake_server("ls_noflag", False), ["--mtp", "--ub", "4096"])
check(ub_of(pl) == "4096" and "WARNING: the MTP draft runs at -ub 4096" in txt and "has no --spec-draft-n-ubatch" in txt, f"no flag, -ub 4096 asked: stays 4096 with the warning ({ub_of(pl)})")
# 3. server WITH the flag but your own --spec-type: no flag added by the launcher, the cap names the other cause
pl, txt = run(fake_server("ls_flag", True), ["--long-prompt", "--", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"])
check("--spec-draft-n-ubatch" not in pl.cmd and ub_of(pl) == "2048" and "you gave your own MTP settings" in txt and "has no --spec-draft-n-ubatch" not in txt,
      f"own --spec-type on a server that has the flag: capped at 2048, cause is your own flags, not the server ({ub_of(pl)})")
# 4. own --spec-type and -ub asked: stays with the warning naming your own flags
pl, txt = run(fake_server("ls_flag", True), ["--ub", "4096", "--", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"])
check(ub_of(pl) == "4096" and "WARNING: the MTP draft runs at -ub 4096" in txt and "you gave your own MTP settings" in txt, f"own --spec-type, -ub 4096 asked: stays with the warning naming your flags ({ub_of(pl)})")
# 5. server with the flag, launcher's own MTP: draft at 512, no cap line
pl, txt = run(fake_server("ls_flag", True), ["--mtp", "--long-prompt"])
check("--spec-draft-n-ubatch" in pl.cmd and ub_of(pl) == "4096" and "MTP draft at the target's -ub" not in txt, f"server with the flag, launcher's MTP: -ub 4096 kept, draft micro-batch added ({ub_of(pl)})")
# 6. P1: LLAMA_ARG_SPEC_DRAFT_N_UBATCH=512 and a server WITHOUT the flag: the server ignores it and drafts at the target's -ub, so the cap fires
os.environ["LLAMA_ARG_SPEC_DRAFT_N_UBATCH"] = "512"
try:
    pl, txt = run(fake_server("ls_noflag", False), ["--mtp", "--long-prompt"])
    check(ub_of(pl) == "2048" and "ignores it" in txt and "planned at -ub 2048 instead of 4096" in txt, f"env 512 + server without the flag: the variable is ignored (said) and -ub is capped at 2048 ({ub_of(pl)})")
    # 7. env 512 and a server WITH the flag: planned at 512, no cap, the flag is on the command
    pl, txt = run(fake_server("ls_flag", True), ["--mtp", "--long-prompt"])
    i = pl.cmd.index("--spec-draft-n-ubatch") if "--spec-draft-n-ubatch" in pl.cmd else -1
    check(i >= 0 and pl.cmd[i + 1] == "512" and ub_of(pl) == "4096" and "MTP draft at the target's -ub" not in txt, f"env 512 + server with the flag: draft planned at 512, no cap ({ub_of(pl)})")
    # 8. env + own --spec-type on a flagless server: still the cap (the reader ignores the variable there)
    pl, txt = run(fake_server("ls_noflag", False), ["--long-prompt", "--", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"])
    check(ub_of(pl) == "2048", f"env 512 + own --spec-type + server without the flag: capped at 2048 ({ub_of(pl)})")
    check(mc.draft_ub_of(["--spec-type", "draft-mtp"], fake_server("ls_noflag", False)) is None and mc.draft_ub_of(["--spec-type", "draft-mtp"], fake_server("ls_flag", True)) == 512 and mc.draft_ub_of(["--spec-type", "draft-mtp"]) is None,
          "draft_ub_of: the environment value only on a server that has the flag")
finally:
    os.environ.pop("LLAMA_ARG_SPEC_DRAFT_N_UBATCH")
# 9. P5: the cap also holds when the auto-tune is off
os.environ["MOE_CACHE_NO_AUTOTUNE"] = "1"
try:
    pl, txt = run(fake_server("ls_noflag", False), ["--mtp", "--long-prompt"])
    check(ub_of(pl) == "2048" and "planned at -ub 2048 instead of 4096" in txt, f"NJAE_NO_AUTOTUNE=1: the cap still holds ({ub_of(pl)})")
finally:
    os.environ.pop("MOE_CACHE_NO_AUTOTUNE")
# 10. P4 (critic 24d15b7c): a config.ini spec-type is your own MTP flag too: no --spec-draft-n-ubatch added, so the cap fires with the cause "your own MTP settings"
_ini = os.path.join(tmp, "config.ini")
open(_ini, "w").write("[*]\nspec-type = draft-mtp\n")
_old_sys = mc.LLAMA_SYSTEM_CONFIG
mc.LLAMA_SYSTEM_CONFIG = _ini
try:
    pl, txt = run(fake_server("ls_flag", True), ["--long-prompt"])
    check(ub_of(pl) == "2048" and "your own MTP settings" in txt, f"config.ini spec-type on a server with the flag: capped at 2048, cause is your own flags ({ub_of(pl)})")
finally:
    mc.LLAMA_SYSTEM_CONFIG = _old_sys
# 11. F2 (critic 58d40489): a config.ini spec-draft-n-ubatch is the draft's real micro-batch: planned at it, so the target is not capped
open(_ini, "w").write("[*]\nspec-type = draft-mtp\nspec-draft-n-ubatch = 512\n")
mc.LLAMA_SYSTEM_CONFIG = _ini
try:
    pl, txt = run(fake_server("ls_flag", True), ["--long-prompt"])
    check(ub_of(pl) == "4096" and "MTP draft at the target's -ub" not in txt, f"config.ini spec-draft-n-ubatch = 512 + spec-type: the draft is planned at 512, no cap ({ub_of(pl)})")
finally:
    mc.LLAMA_SYSTEM_CONFIG = _old_sys
# 12. critic dc2b260a: a draft micro-batch of 0 (variable or config.ini) names itself as the cause, not "your own MTP settings"
os.environ["LLAMA_ARG_SPEC_DRAFT_N_UBATCH"] = "0"
try:
    pl, txt = run(fake_server("ls_flag", True), ["--mtp", "--long-prompt"])
    check(ub_of(pl) == "2048" and "LLAMA_ARG_SPEC_DRAFT_N_UBATCH=0 makes the draft run at the target's -ub: unset it, or give a number" in txt and "your own MTP settings" not in txt and "add --spec-draft-n-ubatch 512" not in txt, f"variable = 0: capped at 2048 with its own cause ({ub_of(pl)})")
finally:
    os.environ.pop("LLAMA_ARG_SPEC_DRAFT_N_UBATCH")
open(_ini, "w").write("[*]\nspec-draft-n-ubatch = 0\n")
mc.LLAMA_SYSTEM_CONFIG = _ini
try:
    pl, txt = run(fake_server("ls_flag", True), ["--mtp", "--long-prompt"])
    check(ub_of(pl) == "2048" and "spec-draft-n-ubatch = 0 in the llama.cpp config.ini makes the draft" in txt, f"config.ini = 0: capped at 2048 with its own cause ({ub_of(pl)})")
finally:
    mc.LLAMA_SYSTEM_CONFIG = _old_sys
# 13. critic 6ab969f4: a 0 on the command line ("--spec-draft-n-ubatch 0", "=0", "00") and "00" in the variable name themselves
pl, txt = run(fake_server("ls_flag", True), ["--mtp", "--long-prompt", "--", "--spec-draft-n-ubatch", "0"])
check(ub_of(pl) == "2048" and "--spec-draft-n-ubatch 0 on the command line makes the draft run at the target's -ub" in txt and "your own MTP settings" not in txt, f"command-line 0: named ({ub_of(pl)})")
pl, txt = run(fake_server("ls_flag", True), ["--mtp", "--long-prompt", "--", "--spec-draft-n-ubatch=00"])
check(ub_of(pl) == "2048" and "on the command line makes the draft run at the target's -ub" in txt, f"command-line =00: named ({ub_of(pl)})")
os.environ["LLAMA_ARG_SPEC_DRAFT_N_UBATCH"] = "00"
try:
    pl, txt = run(fake_server("ls_flag", True), ["--mtp", "--long-prompt"])
    check(ub_of(pl) == "2048" and "LLAMA_ARG_SPEC_DRAFT_N_UBATCH=00 makes the draft run at the target's -ub" in txt, f"variable 00: named ({ub_of(pl)})")
finally:
    os.environ.pop("LLAMA_ARG_SPEC_DRAFT_N_UBATCH")
# 14. critic 54829abb F1: a draft micro-batch you set above 2048 is kept, with a warning naming the measured risk; 512 and 0 give none
pl, txt = run(fake_server("ls_flag", True), ["--mtp", "--long-prompt", "--", "--spec-draft-n-ubatch", "4096"])
check(ub_of(pl) == "4096" and "the MTP draft micro-batch is 4096 (set by you)" in txt and "--spec-draft-n-ubatch 512" in txt and "those runs also placed a different number of expert layers on the CPU" in txt, f"draft ub 4096 set by you: kept, warned ({ub_of(pl)})")
pl, txt = run(fake_server("ls_flag", True), ["--mtp", "--long-prompt", "--", "--spec-draft-n-ubatch", "512"])
check("the MTP draft micro-batch is" not in txt, "draft ub 512 set by you: no warning")
os.environ["LLAMA_ARG_SPEC_DRAFT_N_UBATCH"] = "4096"
try:
    pl, txt = run(fake_server("ls_flag", True), ["--mtp", "--long-prompt"])
    check("the MTP draft micro-batch is 4096 (set by you)" in txt, "draft ub 4096 from the variable: warned")
finally:
    os.environ.pop("LLAMA_ARG_SPEC_DRAFT_N_UBATCH")
print("mtp_cap_test:", "ok" if not bad else f"{bad} failure(s)")
sys.exit(1 if bad else 0)
# ==== end: mtp_cap_test ====
# ==== case: mtp_layout_autopick_test ====
#!/usr/bin/env python3
"""DEFAULTS-1478: MTP layout auto-pick. With MTP on, the auto-tune measures the launcher's MTP plan (C0) against the --no-mtp placement with MTP on and keeps the faster one
by the time of a whole conversation on fixed work (R23). Fake timings (the PC's 64k figures of a record kept outside this repository); no model weights, no real server.
   python3 tests/mtp_layout_autopick_test.py"""
import atexit, os, shutil, sys, tempfile, types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402
import moe_cache_autotune as at  # noqa: E402
import launch_plan_test as lpt  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

# PC 64k 6-turn means (forecast, n=2 per arm), prompt tok/s and decode tok/s: M = the launcher's MTP plan, P = the --no-mtp placement with MTP on
Q36 = {"M": (1424.8, 73.62), "P": (1485.9, 76.42)}       # Qwen3.6-35B-A3B Q4_K_M: P faster per conversation (61.0 s vs 63.5 s)
Q4 = {"M": (1079.5, 49.78), "P": (658.8, 53.94)}         # Qwen4-35B-A3B UD-Q4_K_M: M faster (87.3 s vs 119.9 s), although P decodes faster

def row(pp, dec):
    return {"prompt_tps": pp, "decode_tps": dec}

# --- the score ---
check(abs(at.score(row(*Q36["P"]), conv=True) - 61.0) < 0.2 and abs(at.score(row(*Q36["M"]), conv=True) - 63.5) < 0.2,
      "conversation score reproduces the PC's fixed-work times for Qwen3.6 (61.0 / 63.5 s)")
check(at.score(row(*Q4["M"]), conv=True) < at.score(row(*Q4["P"]), conv=True), "Qwen4: the MTP plan wins by conversation time")
check(at.score(row(*Q4["P"])) < at.score(row(*Q4["M"])), "Qwen4: the chat score alone would have picked the slower P (why the layout pick uses the conversation score)")

# --- the candidate ---
check(at.layout_candidate(20, 20) is None and at.layout_candidate(20, 22) is None and at.layout_candidate(None, 3) is None, "no layout candidate when the plans agree, or the MTP plan has fewer CPU layers, or a value is missing")
lc = at.layout_candidate(23, 21)
check(lc is not None and lc.id == at.LAYOUT_ID and lc.edits == [{"dim": "ncmoe", "flag": "--n-cpu-moe", "delta": -2}] and getattr(lc, "first", False),
      "the layout candidate is an --n-cpu-moe delta (23 -> 21), run first")

# --- tune(): fake runner by --n-cpu-moe ---
def runner_for(nums, base=23, alt=21, order=None):
    def run(c, left, n):
        if order is not None:
            order.append(c.id)
        d = sum(e.get("delta", 0) for e in c.edits if e.get("flag") == "--n-cpu-moe")
        nc = base + d
        if nc == alt:
            pp, dec = nums["P"]
        elif nc == base:
            pp, dec = nums["M"]
        else:
            pp, dec = nums["M"][0] * 0.9, nums["M"][1] * 0.9          # other walk steps: slower
        return {"ok": True, "load_s": 5, "prompt_tps": pp, "decode_tps": dec, "decode_n": n}
    return run

for name, nums, want in (("Qwen3.6", Q36, at.LAYOUT_ID), ("Qwen4", Q4, "C0")):
    for walk in (None, 23):
        order = []
        res = at.tune([at.Candidate("C0", "the plan as it is", []), at.layout_candidate(23, 21)], runner_for(nums, order=order), walk=walk, conv=True)
        check(res["picked"] == want, f"{name}, walk {walk}: picked {res['picked']} (want {want}): {res['why'][:140]}")
        check(order[:2] == ["C0", at.LAYOUT_ID], f"{name}, walk {walk}: the layout is measured right after C0 ({order[:4]})")
        check(res.get("score", {}).get("kind") == "conversation", f"{name}, walk {walk}: the result says it was scored by the conversation")
        if walk is not None:
            check(res.get("walk", {}).get("steps", 0) >= 1, f"{name}: the edge walk still runs after the layout candidate ({res.get('walk')})")
        if want == at.LAYOUT_ID:
            check("fixed work)" in res["why"], "the why names the conversation score")

# a gain under LAYOUT_MARGIN keeps the MTP plan
tiny = {"M": (1000.0, 50.0), "P": (1000.0, 50.5)}
res = at.tune([at.Candidate("C0", "x", []), at.layout_candidate(23, 21)], runner_for(tiny), conv=True)
check(res["picked"] == "C0", f"a 1 % layout gain stays under the {at.LAYOUT_MARGIN * 100:.0f} % bar ({res['why'][:100]})")
# a layout candidate that does not load: the MTP plan stays, said
def failing(c, left, n):
    if c.id == at.LAYOUT_ID:
        return {"ok": False, "error": "out of GPU memory"}
    return {"ok": True, "load_s": 5, "prompt_tps": 1000.0, "decode_tps": 50.0, "decode_n": n}
res = at.tune([at.Candidate("C0", "x", []), at.layout_candidate(23, 21)], failing, conv=True)
res["mtp_layout"] = {"mtp_ncmoe": 23, "nomtp_ncmoe": 21}
check(res["picked"] == "C0" and any("could not be measured" in l for l in at.layout_lines(res)), "a layout that fails to load: the MTP plan stays and the line says why")

# --- layout_lines ---
res = at.tune([at.Candidate("C0", "x", []), at.layout_candidate(23, 21)], runner_for(Q36), conv=True)
res["mtp_layout"] = {"mtp_ncmoe": 23, "nomtp_ncmoe": 21}
ll = at.layout_lines(res)
check(len(ll) == 1 and "--no-mtp placement (--n-cpu-moe 21) with MTP on" in ll[0] and "measured on this machine" in ll[0] and "--exact" in ll[0], f"the source line: {ll}")
check(any("MTP layout" in l for l in at.summary_lines(res)), "summary_lines carries the layout line")
check(at.layout_lines({"rows": [], "picked": "C0"}) == [], "no layout line without a layout choice")
check(at.pick_edits(res, ["llama-server", "--n-cpu-moe", "23"]) == [{"dim": "ncmoe", "flag": "--n-cpu-moe", "delta": -2}], "the stored layout pick replays as its --n-cpu-moe delta")
res["base_ncmoe"] = 23
check(at.pick_edits(res, ["llama-server", "--n-cpu-moe", "23"], floor=22) == [{"dim": "ncmoe", "flag": "--n-cpu-moe", "delta": -2}],
      "Windows: the MTP plan's walk floor (22) does not clamp the --no-mtp layout pick (21)")
_walk = dict(res, picked="ncmoe-2")
_walk["rows"] = res["rows"] + [{"id": "ncmoe-2", "status": "measured", "edits": [{"dim": "ncmoe", "flag": "--n-cpu-moe", "delta": -2}]}]
check(at.pick_edits(_walk, ["llama-server", "--n-cpu-moe", "23"], floor=22) == [], "a walk pick is still clamped by the floor: 21 is lifted to 23 (floor + 1), no edit (unchanged behaviour)")
# critic 0b9234a7 F1: a stored layout pick replayed on a later plan of 22 runs at 21 (23 - 2, re-based on the MTP plan it was measured on), never 20, and the line says what runs
_l = dict(res, base_ncmoe=23)
check(at.pick_edits(_l, ["llama-server", "--n-cpu-moe", "22"], floor=21) == [{"dim": "ncmoe", "flag": "--n-cpu-moe", "delta": -1}], "a later plan of 22: the layout pick runs at 21, not 20")
check("this start runs" not in " ".join(at.layout_lines(_l, ran="21")) and "this start runs --n-cpu-moe 20" in " ".join(at.layout_lines(_l, ran="20")),
      "the layout line names the --n-cpu-moe that runs when it differs from the measured one")

# --- mtp_layout_alt (plan side) ---
A = lambda **k: types.SimpleNamespace(exact=False, cpu_only=False, **k)
seen = []
def retune(**kw):
    seen.append(kw)
    return {"n_cpu_moe": 21}
check(mc.mtp_layout_alt(A(), {"n_cpu_moe": 23}, {"mtp": True, "mtp_draft_ub": 512}, retune) == {"mtp_ncmoe": 23, "nomtp_ncmoe": 21}, "MTP on: the --no-mtp placement is planned")
check(seen and seen[-1]["mtp"] is False and seen[-1]["mtp_draft_ub"] is None, "the alternative is planned with MTP off (same planner, same inputs)")
check(mc.mtp_layout_alt(A(), {"n_cpu_moe": 23}, {"mtp": False}, retune) is None, "MTP off: nothing")
check(mc.mtp_layout_alt(types.SimpleNamespace(exact=True, cpu_only=False), {"n_cpu_moe": 23}, {"mtp": True}, retune) is None, "--exact: nothing")
check(mc.mtp_layout_alt(A(), {"n_cpu_moe": 23, "gpu_cache_mib": 900}, {"mtp": True}, retune) is None, "a GPU expert cache plan: nothing")
check(mc.mtp_layout_alt(A(), {"n_cpu_moe": 21}, {"mtp": True}, retune) is None, "same placement both ways: nothing")
# critic d6743bfa: the --no-mtp plan reads the MTP-OFF load records (the MTP-on records count the draft: a bigger non-expert size and gap)
REC_ON, REC_OFF = {"non_expert_mib": 3000, "gap_mib": 400, "mtp": True}, {"non_expert_mib": 2400, "gap_mib": 250, "mtp": False}
def retune_by_record(**kw):
    seen.append(kw)
    return {"n_cpu_moe": 21 if kw.get("measured") is REC_OFF else 23}        # with the MTP-on record the --no-mtp plan looks as full as the MTP plan: no choice
said = []
_say = mc.say
mc.say = lambda t, err=False: said.append(t)
try:
    got = mc.mtp_layout_alt(A(), {"n_cpu_moe": 23}, {"mtp": True, "measured": REC_ON}, retune_by_record, remeasure=lambda: REC_OFF)
    check(got == {"mtp_ncmoe": 23, "nomtp_ncmoe": 21} and seen[-1]["measured"] is REC_OFF, f"the --no-mtp plan is made from the MTP-off load records ({got})")
    said.clear()
    got = mc.mtp_layout_alt(A(), {"n_cpu_moe": 23}, {"mtp": True, "measured": REC_ON}, retune_by_record)
    check(got is None and any("only the MTP plan is used" in t and "--n-cpu-moe 23 vs 23" in t for t in said),
          f"with the MTP-on records the candidate drops out, and it says why (R22): {said}")
    a_once = A()
    said.clear()
    mc.mtp_layout_alt(a_once, {"n_cpu_moe": 21}, {"mtp": True}, retune)
    mc.mtp_layout_alt(a_once, {"n_cpu_moe": 21}, {"mtp": True}, retune)
    check(len([t for t in said if "MTP layout" in t]) == 1, "the no-choice line is said once per start")
    said.clear()
    mc.mtp_layout_alt(A(), {"n_cpu_moe": 23, "gpu_cache_mib": 900}, {"mtp": True}, retune)
    check(any("GPU expert cache" in t for t in said), "a GPU-cache plan says why there is no layout choice")
    said.clear()
    mc.mtp_layout_alt(A(), {"n_cpu_moe": 23}, {"mtp": False}, retune)
    check(not said, "MTP off: nothing said")
finally:
    mc.say = _say
# critic d636ebeb FIX-1: your --ub 4096 did not fit, ub_too_big planned at 2048 (tuned["ub"]) while kw["ub"] kept 4096: the record lookup and the --no-mtp plan use 2048
check(mc.layout_record_keys({"ub": 2048, "ub_fit": 2048}, {"ub": 4096}, "2048", ["-fa", "on"]) == ("2048", mc.fa_key(["-fa", "on"], "on")),
      "the remeasure looks the records up at the -ub the server runs (2048), not your 4096")
check(mc.layout_record_keys({}, {"ub": 1024}, None, [])[0] == "1024" and mc.layout_record_keys({}, {}, "512", [])[0] == "512" and mc.layout_record_keys(None, {}, None, [])[0] is None,
      "without a final plan -ub: the planned one, else the asked one, else none")
seen.clear()
mc.mtp_layout_alt(A(), {"n_cpu_moe": 23, "ub": 2048, "ub_fit": 2048}, {"mtp": True, "ub": 4096}, retune)
check(seen and seen[-1]["ub"] == 2048, f"the --no-mtp plan is made at the final -ub 2048, not the asked 4096 ({seen[-1].get('ub') if seen else None})")
def boom(**kw):
    raise ValueError("x")
said = []
_say = mc.say
mc.say = lambda t, err=False: said.append(t)
try:
    check(mc.mtp_layout_alt(A(), {"n_cpu_moe": 23}, {"mtp": True}, boom) is None and any("could not be planned" in t for t in said), "a planner error: the MTP plan runs, said")
finally:
    mc.say = _say

# --- autotune_stage end to end ---
tmp = tempfile.mkdtemp(prefix="mtp-layout-")
atexit.register(lambda: shutil.rmtree(tmp, ignore_errors=True))
model = os.path.join(tmp, "m.gguf"); lpt.make_synthetic_model(model)
ls = os.path.join(tmp, "llama-server"); open(ls, "w").close()
saved = (mc.CACHE_DIR, mc.port_busy)
mc.CACHE_DIR = os.path.join(tmp, "cache"); mc.port_busy = lambda port: False
class M(lpt.FakeMachine):
    def physical_cores(self): return 8
    def other_llama_servers(self): return []
    def list_devices(self, ls): return "Available devices:\n  CUDA0: Fake GPU (8188 MiB, 7600 MiB free)\n"
CMD = ["llama-server", "-m", "m.gguf", "--port", "8080", "-c", "65536", "-ub", "2048", "-b", "2048", "--n-cpu-moe", "23", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
def stage_run(layout, runner, argv=("--mtp",), retune=False, exact=False, walk_floor=None):
    a = types.SimpleNamespace(exact=exact, stock=False, retune=retune, agent=False, project=None, ub="auto", n_cpu_moe=None, hybrid=False, port=8080, autotune_probe=True,
                              mtp=True, mtp_layout=layout, walk_floor=walk_floor)
    out = []
    cmd, env, info = mc.autotune_stage(a, list(argv), list(CMD), [], [], model, 65536, ls, M(tmp), "plugin", 40, say_fn=lambda t, err=False: out.append(t), runner=lambda c, e, l, n: runner(c, n))
    return cmd, info, out
def by_nc(nums):
    def r(cmd, n):
        nc = int(at.flag_value(cmd, "--n-cpu-moe"))
        pp, dec = nums["P"] if nc == 21 else nums["M"] if nc == 23 else (nums["M"][0] * 0.9, nums["M"][1] * 0.9)
        return {"ok": True, "load_s": 5, "prompt_tps": pp, "decode_tps": dec, "decode_n": n}
    return r
try:
    lay = {"mtp_ncmoe": 23, "nomtp_ncmoe": 21}
    cmd, info, out = stage_run(lay, by_nc(Q36))
    check(at.flag_value(cmd, "--n-cpu-moe") == "21" and info.get("picked") == at.LAYOUT_ID, f"Qwen3.6 numbers: the --no-mtp placement runs ({at.flag_value(cmd, '--n-cpu-moe')}, {info.get('picked')})")
    check(info.get("mtp_layout") == lay and any(l.startswith("njae: MTP layout:") for l in out), "the stored result carries the layout and the start prints its source")
    check(info["key_parts"]["limits"].get("mtp_layout") == "1", "a layout tune has its own store key")
    cmd2, info2, out2 = stage_run(lay, lambda c, n: {"ok": False, "error": "must not be called"})
    check(info2.get("state") == "cached" and at.flag_value(cmd2, "--n-cpu-moe") == "21" and any(l.startswith("njae: MTP layout:") for l in out2),
          "the next start replays the stored layout without measuring, and prints the source again")
    cmd, info, out = stage_run(lay, by_nc(Q36), retune=True, walk_floor=22)
    check(at.flag_value(cmd, "--n-cpu-moe") == "21" and info.get("picked") == at.LAYOUT_ID, f"Windows-style walk floor 22: the measured --no-mtp layout still runs at 21 ({at.flag_value(cmd, '--n-cpu-moe')})")
    cmd2, info2, out2 = stage_run(lay, lambda c, n: {"ok": False, "error": "must not be called"}, walk_floor=22)
    check(info2.get("state") == "cached" and at.flag_value(cmd2, "--n-cpu-moe") == "21", f"... and is replayed at 21 at the next start ({at.flag_value(cmd2, '--n-cpu-moe')})")
    # critic 0b9234a7 F1 end to end: a layout tune WITHOUT a walk (the walk floor blocks it) stores base_ncmoe; replayed on a later plan of 22 it runs at 21 and says 21
    cmd, info, out = stage_run(lay, by_nc(Q36), retune=True, walk_floor=23)
    check(info.get("picked") == at.LAYOUT_ID and info.get("base_ncmoe") == 23 and not info.get("walk", {}).get("steps"), f"a tune with no walk step stores base_ncmoe 23 ({info.get('base_ncmoe')}, walk {info.get('walk')})")
    _cmd22 = [t if t != "23" else "22" for t in CMD]
    a22 = types.SimpleNamespace(exact=False, stock=False, retune=False, agent=False, project=None, ub="auto", n_cpu_moe=None, hybrid=False, port=8080, autotune_probe=True,
                                mtp=True, mtp_layout=lay, walk_floor=21)
    o22 = []
    c22, e22, i22 = mc.autotune_stage(a22, ["--mtp"], _cmd22, [], [], model, 65536, ls, M(tmp), "plugin", 40, say_fn=lambda t, err=False: o22.append(t), runner=lambda c, e, l, n: {"ok": False})
    lay_line = [l for l in o22 if l.startswith("njae: MTP layout:")]
    check(i22.get("state") == "cached" and at.flag_value(c22, "--n-cpu-moe") == "21" and lay_line and "--n-cpu-moe 21" in lay_line[0] and "this start runs" not in lay_line[0],
          f"replayed on a later plan of 22 (floor 21): runs at 21 and the line says 21 ({at.flag_value(c22, '--n-cpu-moe')}; {lay_line[:1]})")
    # NO_AUTOTUNE: the tuner is off, nothing of the layout runs (critic F6)
    os.environ["MOE_CACHE_NO_AUTOTUNE"] = "1"
    try:
        cmd, info, out = stage_run(lay, by_nc(Q36), retune=True)
        check(info.get("state") == "off" and at.flag_value(cmd, "--n-cpu-moe") == "23" and not any("MTP layout" in l for l in out), "NJAE_NO_AUTOTUNE=1: the tuner is off, the MTP plan runs")
    finally:
        os.environ.pop("MOE_CACHE_NO_AUTOTUNE", None)
    # an older store (no layout choice: the key has no mtp_layout) still loads (critic F6)
    shutil.rmtree(os.path.join(mc.CACHE_DIR, "autotune"), ignore_errors=True)
    stage_run(None, by_nc(Q36))
    cmd, info, out = stage_run(None, lambda c, n: {"ok": False, "error": "must not be called"})
    check(info.get("state") == "cached" and "mtp_layout" not in info["key_parts"]["limits"], "a start with no layout choice keeps the old key: a store from before this change is still read")
    cmd, info, out = stage_run(lay, by_nc(Q4), retune=True)
    check(at.flag_value(cmd, "--n-cpu-moe") == "23" and info.get("picked") == "C0", f"Qwen4 numbers: the MTP plan stays ({at.flag_value(cmd, '--n-cpu-moe')}, {info.get('picked')})")
    cmd, info, out = stage_run(lay, by_nc(Q36), argv=("--mtp", "--n-cpu-moe", "23"), retune=True)
    check(not any(r["id"] == at.LAYOUT_ID for r in info.get("rows", [])) and "mtp_layout" not in info, "your own --n-cpu-moe: no layout candidate")
    cmd, info, out = stage_run(lay, by_nc(Q36), exact=True)
    check(info.get("state") == "off" and at.flag_value(cmd, "--n-cpu-moe") == "23", "--exact: the tuner is off, the MTP plan runs")
    cmd, info, out = stage_run(None, by_nc(Q36), retune=True)
    check(not any(r["id"] == at.LAYOUT_ID for r in info.get("rows", [])) and not any("MTP layout" in l for l in out), "no layout from the plan: the tune is as before")
finally:
    mc.CACHE_DIR, mc.port_busy = saved

print(f"\n{len(fails)} failed" if fails else "\nall passed")
sys.exit(1 if fails else 0)
# ==== end: mtp_layout_autopick_test ====
# ==== case: mtp_weights_test ====
#!/usr/bin/env python3
"""LAUNCHER-1491: with MTP drafting off the header estimate of the model's GPU weights leaves out the MTP head's block (this llama.cpp does not load it then): the PC
measured 805 MiB non-expert weights on Qwen3.6-35B-A3B Q4_K_M against the header's 1330 (525 MiB over, 6 expert layers at 256k). Synthetic header: 2 main blocks + 1 MTP
block (blk.2.nextn.*), the same plan with MTP on counts it, off does not; a model with no MTP block is unchanged."""
import os, struct, sys, tempfile
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "planner"))
import gguf_plan
bad = 0
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)
def write_gguf(path, meta, tensors):
    def s(x):
        b = x.encode(); return struct.pack("<Q", len(b)) + b
    kv = [s(k) + (struct.pack("<I", 8) + s(v) if isinstance(v, str) else struct.pack("<I", 4) + struct.pack("<I", v)) for k, v in meta.items()]
    infos, off = [], 0
    for name, size in tensors:
        infos.append(s(name) + struct.pack("<I", 1) + struct.pack("<Q", 1) + struct.pack("<IQ", 0, off)); off += size
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv)) + b"".join(kv) + b"".join(infos)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head); f.seek(len(head) + off + 63); f.write(b"\0")      # sparse: the sizes are only in the header
MiB = 1 << 20
T = tempfile.mkdtemp()
meta = {"general.architecture": "qwen35moe", "qwen35moe.block_count": 3, "qwen35moe.nextn_predict_layers": 1}
base = [("token_embd.weight", 100 * MiB), ("output.weight", 50 * MiB), ("blk.0.attn_q.weight", 40 * MiB), ("blk.0.ffn_gate_exps.weight", 300 * MiB),
        ("blk.1.attn_q.weight", 40 * MiB), ("blk.1.ffn_gate_exps.weight", 300 * MiB)]
mtp = [("blk.2.nextn.eh_proj.weight", 10 * MiB), ("blk.2.attn_q.weight", 40 * MiB), ("blk.2.shared_exp.weight", 25 * MiB), ("blk.2.ffn_gate_exps.weight", 300 * MiB)]
pm, pn = os.path.join(T, "with_mtp.gguf"), os.path.join(T, "no_mtp.gguf")
write_gguf(pm, meta, base + mtp); write_gguf(pn, dict(meta, **{"qwen35moe.nextn_predict_layers": 0, "qwen35moe.block_count": 2}), base)
lm, ln = gguf_plan.model_layout(pm), gguf_plan.model_layout(pn)
check(lm["mtp_blocks"] == 1 and lm["mtp_other_bytes"] == 75 * MiB, f"layout: the MTP block's non-expert tensors are counted apart ({lm['mtp_other_bytes'] / MiB} MiB)")
check(ln["mtp_blocks"] == 0 and ln["mtp_other_bytes"] == 0, "layout: a model with no MTP block has none")
on = gguf_plan.gpu_fixed_weights_bytes(lm)
off = gguf_plan.gpu_fixed_weights_bytes(lm, skip_mtp=True)
check(on - off == 75 * MiB and off == gguf_plan.gpu_fixed_weights_bytes(ln), f"skip_mtp drops exactly the head's block ({(on - off) / MiB} MiB), the rest equals the same model without the head")
check(gguf_plan.gpu_fixed_weights_bytes(ln, skip_mtp=True) == gguf_plan.gpu_fixed_weights_bytes(ln), "no head: skip_mtp changes nothing")
kw = dict(free=12 * 2**30, want_cache=False)
p_off = gguf_plan.tune(pm, 65536, mtp=False, **kw); p_on = gguf_plan.tune(pm, 65536, mtp=True, **kw)
w = lambda t: next(i for i in t["inputs"] if i["setting"] == "gpu_weights_mib")["value"]
check(w(p_on) - w(p_off) == 75, f"tune: MTP off plans with {w(p_off)} MiB of weights, MTP on with {w(p_on)} (75 MiB more)")
# critic f4fdfd51: MTP asked in any --spec-type form (also "ngram-simple,draft-mtp"), by the same helper everywhere the plan reads it; the multi-GPU plan counts it like tune()
import ast, io, contextlib, shutil
src = launcher_src.read_launcher_src()
want = {"llama_config_ini_paths", "parse_llama_ini", "config_ini_spec_options", "config_ini_spec_types", "hf_cache_base", "hf_pick_draft_file", "hf_snapshot_dir", "hf_draft_cached", "draft_repo_missing_line", "spec_type_values", "resolve_draft_model", "mtp_in_args"}
# CLEANUP-812 part 1: the draft-model helpers moved to bin/moe_cache_draft.py and read every launcher name as _mc.NAME; the ones that stayed come from
# bin/moe_cache.py (not its thin wrappers), and _mc below is a stand-in that reads the same namespace at call time (the test changes LLAMA_SYSTEM_CONFIG in it)
dsrc = open(os.path.join(R, "bin", "moe_cache_draft.py"), encoding="utf-8").read()
stay = {"llama_config_ini_paths", "parse_llama_ini", "hf_cache_base", "hf_snapshot_dir"}
fns = [n for n in ast.parse(src).body if (isinstance(n, ast.FunctionDef) and n.name in want & stay) or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_SPEC_OPT_KEYS")]
fns += [n for n in ast.parse(dsrc).body if isinstance(n, ast.FunctionDef) and n.name in want - stay]
assert {n.name for n in fns if isinstance(n, ast.FunctionDef)} == want, "a helper this test runs is in neither file"
import glob as _glob, re as _re
ns = {"os": os, "re": _re, "sys": sys, "glob": _glob, "LLAMA_SYSTEM_CONFIG": "/nonexistent/config.ini", "_MTP_NOTE_SHOWN": set()}
class _StandInMc:          # what the moved code reads as _mc.NAME, looked up in ns when it is read
    def __getattr__(self, k):
        return ns[k]
ns["_mc"] = _StandInMc()
sys.path.insert(0, os.path.join(R, "planner")); exec(compile(ast.Module(fns, []), "mtp_in_args", "exec"), ns)
HOMEDIR = os.path.join(T, "home"); os.makedirs(HOMEDIR, exist_ok=True)      # hermetic: no real config.ini, no real env
# critic fda6e34e L5: every home / config variable of both platforms points into the temp folder (no real environment, same result on Windows and Linux)
BASEENV = {"HOME": HOMEDIR, "USERPROFILE": HOMEDIR, "APPDATA": os.path.join(HOMEDIR, "appdata"), "XDG_CONFIG_HOME": os.path.join(HOMEDIR, ".config")}
f = lambda a, e=None: ns["mtp_in_args"](a, dict(BASEENV) if e is None else {**BASEENV, **e})
check(f(["--spec-type", "draft-mtp"]) and f(["--spec-type", "ngram-simple,draft-mtp"]) and f(["--spec-type=draft-mtp"]) and not f(["--spec-type", "ngram-simple"]) and not f([]), "mtp_in_args: draft-mtp as a --spec-type value, in a list, or after '='")
check(not f(["-m", "/models/draft-mtp-test.gguf"]) and not f(["--alias", "draft-mtp"]), "a model path or another argument that merely contains the text is not MTP (critic 6404c994)")
check(f([], {"LLAMA_ARG_SPEC_TYPE": "draft-mtp"}) and not f([], {"LLAMA_ARG_SPEC_TYPE": "ngram-simple"}) and f(["--spec-type", "ngram-simple"], {"LLAMA_ARG_SPEC_TYPE": "draft-mtp"}) and f(["--spec_type", "draft-mtp"]) and f(["--spec_type=ngram-simple,draft-mtp"]) and not f(["--spec-type", "ngram-simple"], {}), "LLAMA_ARG_SPEC_TYPE and the command line add up (the same append handler: env draft-mtp + CLI ngram-simple keeps MTP); --spec_type too")
check(all('"draft-mtp" in extra' not in x and '"draft-mtp" in cmd' not in x for x in (src, dsrc)), "no exact-token MTP test is left in the launcher (bin/moe_cache.py, bin/moe_cache_draft.py)")
import multigpu
cards = [{"free_mib": 12000}]
m_off = multigpu.plan(pm, 65536, [12000 * MiB], mtp=False)
# an older llama-server loads the head whatever MTP says: the estimate keeps it
w_old = next(i for i in gguf_plan.tune(pm, 65536, mtp=False, mtp_head_loaded=True, free=12 * 2**30, want_cache=False)["inputs"] if i["setting"] == "gpu_weights_mib")["value"]
calls = []
chk = lambda lay, m, h: gguf_plan.skip_mtp_head(lay, m, h)
check(chk(ln, False, lambda: calls.append(1) or True) and calls == [], "a model with no MTP head never asks whether the build loads it (no extra llama-server --help)")
check(not chk(lm, False, lambda: calls.append(1) or True) and calls == [1], "a model with a head and MTP off asks once")
check(w_old == w(p_on), f"mtp_head_loaded: an old build keeps the head's block in the weights estimate ({w_old} MiB, same as MTP on)")
m_on = multigpu.plan(pm, 65536, [12000 * MiB], mtp=True)
check(m_off is not None and m_on is not None and "skip_mtp=gguf_plan.skip_mtp_head(lay, mtp, mtp_head_loaded)" in open(os.path.join(R, "planner", "multigpu.py"), encoding="utf-8").read(), "multigpu plan counts the MTP head only when MTP is asked, like tune()")
# critic 0c0c8e32: a local draft GGUF with the MTP head switches MTP on when no --spec-type is given (llama-server's own inference)
dm = os.path.join(T, "draft_mtp.gguf"); dn = os.path.join(T, "draft_plain.gguf")
write_gguf(dm, meta, base[:2] + [("blk.2.nextn.eh_proj.weight", 10 * MiB)])
write_gguf(dn, meta, base[:2])
check(gguf_plan.draft_gguf_is_mtp(dm) and not gguf_plan.draft_gguf_is_mtp(dn) and not gguf_plan.draft_gguf_is_mtp(os.path.join(T, "missing.gguf")), "draft_gguf_is_mtp: the last block's nextn.eh_proj.weight marks an MTP draft")
sys.path.insert(0, os.path.join(R, "bin"))
check(f(["-md", dm]) and f(["--spec-draft-model=" + dm]) and not f(["-md", dn]) and not f(["-md", dm, "--spec-type", "ngram-simple"]), "mtp_in_args: a local MTP draft file counts when no --spec-type is given; an explicit --spec-type wins")
# critic 86226883 M2: config.ini presets (default / * sections and keys before a section; other sections and other keys do not count), and the cached file of -hfd
cfg = ns["llama_config_ini_paths"](BASEENV)[-1]; cfgdir = os.path.dirname(cfg); os.makedirs(cfgdir, exist_ok=True)
open(cfg, "w").write("spec-type = draft-mtp  ; comment\n[other-model]\nspec-type = draft-mtp\n")
check(f([]), "config.ini: a key before any section counts")
open(cfg, "w").write("[other-model]\nspec-type = draft-mtp\n[*]\nctx-size = 4096\n")
check(not f([]), "config.ini: a named section and other keys do not count")
open(cfg, "w").write("[*]\nspec-type = ngram-simple, draft-mtp\n")
check(f([]) and f(["--spec-type", "ngram-simple"]), "config.ini: [*] spec-type adds up with the command line")
ns["LLAMA_SYSTEM_CONFIG"] = cfg; os.remove(cfg)
open(os.path.join(HOMEDIR, "sys.ini"), "w").write("[default]\nLLAMA_ARG_SPEC_TYPE=draft-mtp\n"); ns["LLAMA_SYSTEM_CONFIG"] = os.path.join(HOMEDIR, "sys.ini")
check(f([]), "config.ini: the system file counts too")
ns["LLAMA_SYSTEM_CONFIG"] = "/nonexistent/config.ini"
hubdir = ns["hf_cache_base"](BASEENV)
snap = os.path.join(hubdir, "models--acme--drafty", "snapshots", "abc"); os.makedirs(snap)
shutil.copy(dm, os.path.join(snap, "drafty-Q4_K_M.gguf"))
err = io.StringIO()
check(f(["-hfd", "acme/drafty:Q4_K_M"]) and not f(["-hfd", "acme/drafty:Q8_0"]) and f(["--hf-repo-draft=acme/drafty"]), "-hfd: the downloaded file is read for the MTP head")
with contextlib.redirect_stderr(err):
    r = f(["-hfd", "acme/other"])
check(not r and "not downloaded yet" in err.getvalue(), "-hfd not downloaded: one line says the plan cannot know")
# critic fda6e34e L1: a draft model given only by the environment or by config.ini is read too (the server applies config, then env, then the command line)
open(cfg, "w").write("")
check(f([], {"LLAMA_ARG_SPEC_DRAFT_MODEL": dm}) and not f([], {"LLAMA_ARG_SPEC_DRAFT_MODEL": dn}) and f([], {"LLAMA_ARG_SPEC_DRAFT_HF_REPO": "acme/drafty"}), "L1: LLAMA_ARG_SPEC_DRAFT_MODEL / _HF_REPO from the environment are read")
check(not f(["-md", dn], {"LLAMA_ARG_SPEC_DRAFT_MODEL": dm}) and f(["-md", dm], {"LLAMA_ARG_SPEC_DRAFT_MODEL": dn}), "L1: the command line replaces the environment's draft model")
open(cfg, "w").write("[*]\nmd = " + dm + "\n")
check(f([]) and not f([], {"LLAMA_ARG_SPEC_DRAFT_MODEL": dn}), "L1: a draft model from config.ini counts; the environment replaces it")
open(cfg, "w").write("spec-draft-hf = acme/drafty\n")
check(f([]), "L1: a draft repo from config.ini counts")
# L2: -md beside -hfd names the file inside that repo: only that file is read, not every GGUF the repo has
shutil.copy(dn, os.path.join(snap, "drafty-plain.gguf"))
open(cfg, "w").write("")
check(not f(["-hfd", "acme/drafty", "-md", "drafty-plain.gguf"]) and f(["-hfd", "acme/drafty", "-md", "drafty-Q4_K_M.gguf"]), "L2: -md with -hfd reads only the named file of the repo")
# L3: a comment starts at the first ; or # (no blank needed), a repeated key keeps its last value, the same key twice in one section is not counted twice
open(cfg, "w").write("spec-type = draft-mtp;c\n")
check(f([]), "L3: 'draft-mtp;c' is draft-mtp (comment cut without a blank)")
open(cfg, "w").write("spec-type = draft-mtp\nspec-type = ngram-simple\n")
check(not f([]), "L3: a repeated key keeps its last value")
open(cfg, "w").write("[default]\nspec-type = draft-mtp\n[default]\nctx-size = 8\n")
check(not f([]), "L3: a repeated [default] header starts the section again")
# L4: on Windows the server's HF cache lives under USERPROFILE, not HOME (a Git Bash HOME differs)
other = os.path.join(T, "githome")
want_home = "USERPROFILE" if os.name == "nt" else "HOME"
check(ns["hf_cache_base"]({**BASEENV, want_home: other}).startswith(other), f"L4: the HF cache default follows {want_home} on this OS")
shutil.rmtree(T, ignore_errors=True)
print("FAIL" if bad else "ok"); sys.exit(1 if bad else 0)
# ==== end: mtp_weights_test ====
# ==== case: prompt_offload_launcher_test ====
#!/usr/bin/env python3
"""The launcher's opt-in plugin env stages (bin/mcinc_argenv.py). PROMPT-1362: the hybrid stage (prompt_offload_stage), opt-in through NJAE_PROMPT_OFFLOAD,
only on the fits-in-RAM plugin path. CACHE-1874: --cache-policy (cache_policy_stage), opt-in classlru with 8 classes for the plugin's RAM expert cache; the
default adds nothing; --stock and --exact ignore it with a line; your own NJAE_POLICY / NJAE_CLASSES win."""
import contextlib, io, os, sys, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402

fails = 0
def check(c, what):
    global fails
    if not c:
        fails += 1
        print("FAIL:", what)

A = lambda **kw: types.SimpleNamespace(**{"exact": False, "hybrid": False, "fast": None, "partial_offload": True, **kw})
for k in ("MOE_CACHE_PROMPT_OFFLOAD", "GGML_OP_OFFLOAD_MIN_BATCH"):
    os.environ.pop(k, None)

a = A(); env = mc.prompt_offload_stage(a, [], False)
check(a.prompt_offload is False and env == [], "unset: off, nothing added")

os.environ["MOE_CACHE_PROMPT_OFFLOAD"] = "1"
a = A(); env = mc.prompt_offload_stage(a, [("MOE_CACHE_SIZE_GIB", "auto")], False)
check(a.prompt_offload is True, "on for the fits-in-RAM plugin path")
check(("MOE_CACHE_PROMPT_OFFLOAD", "1") in env and ("GGML_OP_OFFLOAD_MIN_BATCH", str(mc.STOCK_OFFLOAD_MIN_BATCH)) in env, "env: the switch and stock's short-batch threshold")
check(("MOE_CACHE_SIZE_GIB", "auto") in env, "other env kept")

os.environ["GGML_OP_OFFLOAD_MIN_BATCH"] = "128"
a = A(); env = mc.prompt_offload_stage(a, [], False)
check(not any(k == "GGML_OP_OFFLOAD_MIN_BATCH" for k, _ in env), "your own GGML_OP_OFFLOAD_MIN_BATCH wins (not added)")
os.environ.pop("GGML_OP_OFFLOAD_MIN_BATCH")

for kw, stock, label in (({}, True, "stock"), ({"exact": True}, False, "--exact"), ({"partial_offload": False}, False, "not the fits-in-RAM path"),
                         ({"hybrid": True}, False, "--hybrid"), ({"fast": "kv"}, False, "--fast")):
    a = A(**kw); env = mc.prompt_offload_stage(a, [("MOE_CACHE_PROMPT_OFFLOAD", "1")], stock)
    check(a.prompt_offload is False and env == [("MOE_CACHE_PROMPT_OFFLOAD", "0")], f"{label}: off, and the server is told so (no inherited 1)")
a = A(); env = mc.prompt_offload_stage(a, [], False, "on")
check(a.prompt_offload is False, "GPU expert cache: off")
a = A(); env = mc.prompt_offload_stage(a, [("MOE_CACHE_PROMPT_OFFLOAD", "1")], False, "auto")
check(a.prompt_offload is False and env == [("MOE_CACHE_PROMPT_OFFLOAD", "0")], "--gpu-cache auto on the plugin path: off, and the server is told so")
a = A(partial_offload=False, always_plugin=True); env = mc.prompt_offload_stage(a, [], False)
check(a.prompt_offload is False, "--always-plugin on a fits-in-RAM model (not the partial-offload path): off")

os.environ["MOE_CACHE_PROMPT_OFFLOAD"] = "0"
a = A(); env = mc.prompt_offload_stage(a, [], False)
check(a.prompt_offload is False and env == [], "explicit 0: off")
os.environ.pop("MOE_CACHE_PROMPT_OFFLOAD")

# CACHE-1874: --cache-policy
def run(a, env, stock):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        pol = mc.cache_policy_stage(a, env, stock)
    return pol, out.getvalue()

AC = lambda **kw: types.SimpleNamespace(**{"exact": False, "cache_policy": None, **kw})
for k in ("MOE_CACHE_POLICY", "MOE_CACHE_CLASSES"):
    os.environ.pop(k, None)

for cp in (None, "lru"):
    env = [("MOE_CACHE_SIZE_GIB", "auto")]
    pol, text = run(AC(cache_policy=cp), env, False)
    check(pol == "lru" and env == [("MOE_CACHE_SIZE_GIB", "auto")] and text == "", f"--cache-policy {cp}: plain LRU, nothing added, nothing said")

env = [("MOE_CACHE_SIZE_GIB", "auto")]
pol, text = run(AC(cache_policy="classlru"), env, False)
check(pol == "classlru", "classlru: on")
check(("MOE_CACHE_POLICY", "classlru") in env and ("MOE_CACHE_CLASSES", "8") in env, "classlru: the plugin is told classlru with 8 classes")
check(("MOE_CACHE_SIZE_GIB", "auto") in env, "other env kept")
check(text.count("\n") == 1 and "RAM expert cache: classlru, 8 classes" in text and "residency only" in text and "replay forecast" in text, "one start line naming the policy, its gain labelled a forecast")

env = [("MOE_CACHE_POLICY", "lru")]
run(AC(cache_policy="classlru"), env, False)
check(env.count(("MOE_CACHE_POLICY", "classlru")) == 1 and ("MOE_CACHE_POLICY", "lru") not in env, "an earlier NJAE_POLICY entry is replaced, not doubled")

for kw, stock, label in (({}, True, "--stock"), ({"exact": True}, False, "--exact")):
    env = []
    pol, text = run(AC(cache_policy="classlru", **kw), env, stock)
    check(pol == "lru" and env == [] and "ignored" in text, f"{label}: ignored with a line, nothing added")

os.environ["MOE_CACHE_CLASSES"] = "4"
env = []
pol, text = run(AC(cache_policy="classlru"), env, False)
check(("MOE_CACHE_CLASSES", "4") in env and "your NJAE_CLASSES" in text, "your NJAE_CLASSES wins")
os.environ.pop("MOE_CACHE_CLASSES")

os.environ["MOE_CACHE_POLICY"] = "lru"
env = []
pol, text = run(AC(cache_policy="classlru"), env, False)
check(pol == "lru" and env == [] and "your NJAE_POLICY=lru wins" in text, "your NJAE_POLICY wins")
os.environ["MOE_CACHE_POLICY"] = "classlru"
env = []
pol, text = run(AC(cache_policy="classlru"), env, False)
check(pol == "classlru" and env == [] and "your NJAE_POLICY=classlru kept" in text and "ignored" not in text, "your own NJAE_POLICY=classlru: kept, not 'ignored'")
os.environ.pop("MOE_CACHE_POLICY")

# the flag is parsed, defaults to None (plain LRU), and has a help line; the stage is called on the launch path
src = {f: open(os.path.join(HERE, "bin", f)).read() for f in ("mcinc_planobj.py", "mcinc_launch_body.py")}
check('"--cache-policy", dest="cache_policy", choices=["lru", "classlru"], default=None' in src["mcinc_planobj.py"], "argparse: --cache-policy lru|classlru, default None")
check("--cache-policy lru|classlru" in src["mcinc_planobj.py"], "help line")
check("cache_policy_stage(a, env," in src["mcinc_launch_body.py"], "the launch path calls the stage")

print("prompt_offload_launcher_test:", "ok" if not fails else f"{fails} failure(s)")
sys.exit(1 if fails else 0)
# ==== end: prompt_offload_launcher_test ====
