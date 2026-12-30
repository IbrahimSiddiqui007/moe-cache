#!/usr/bin/env python3
"""drafting_test suite (8 cases): each case is a former tests/<name>.py, byte for byte between its markers (tests/suite_loader.py runs one case per interpreter;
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
        o, c, r = go(["--no-mtp"])
        check("draft-mtp" not in c and "MTP off (--no-mtp)" in o, "--no-mtp: off, said")
        o, c, r = go(["--exact"])
        check("draft-mtp" not in c, "--exact: off")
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
