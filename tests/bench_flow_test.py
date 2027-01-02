#!/usr/bin/env python3
"""bench_flow_test suite (15 cases): each case is a former tests/<name>.py, byte for byte between its markers (tests/suite_loader.py runs one case per interpreter;
the text between markers is never edited or indented here). python3 tests/bench_flow_test.py --list | --case NAME [-- ARGS] | (no argument: every case)"""
__import__("suite_loader").run(__file__)
# ==== case: conversation_bench_answers_test ====
#!/usr/bin/env python3
"""KV27B-2: conversation_bench.py --save-answers / --force-answers (teacher forcing) against a fake llama-server (no model).
A saves every answer; B (a server whose picks differ from turn 3 on) is run once free (its history drifts away from A's) and once forced on A's answers
(every request equals A's request, and each turn records where B's answer first differs from A's).
   python3 tests/conversation_bench_answers_test.py"""
import http.server, json, os, socketserver, sys, tempfile, threading

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
sys.path.insert(0, os.path.join(HERE, "bin"))
import conversation_bench as cb  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def tid(w):
    return sum(ord(c) for c in w)


class Fake(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    def log_message(self, *a): pass

    def do_GET(self):
        props = {"default_generation_settings": {"n_ctx": 1 << 20}}
        if getattr(self.server, "template", None):
            props.update(chat_template=self.server.template, chat_template_caps={"reasoning_effort_levels": ["none", "low", "high"]})
        b = json.dumps(props).encode() if self.path == "/props" else b"{}"
        self.send_response(200 if self.path == "/props" else 404); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        s = self.server
        if self.path == "/tokenize":
            b = json.dumps({"tokens": [tid(w) for w in body.get("content", "").split()]}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b); return
        msgs = body["messages"]
        s.requests.append(msgs)
        if s.fail_at is not None and len(s.requests) > s.fail_at:
            b = b'{"error": {"message": "failed"}}'
            self.send_response(500); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b); return
        prev = next((m["content"].split()[1] for m in reversed(msgs) if m["role"] == "assistant"), "none")
        gamma = "GAMMA" if (s.flip and len(msgs) >= 6) else "gamma"
        answer = f"R{len(msgs)} {prev} alpha beta {gamma} delta"
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": answer}}]}).encode() + b"\n\n")
        tm = {"prompt_n": 10, "cache_n": 0, "prompt_ms": 10, "prompt_per_second": 100.0, "predicted_n": 6, "predicted_ms": 600, "predicted_per_second": 10.0}
        self.wfile.write(b"data: " + json.dumps({"choices": [], "timings": tm, "usage": {"prompt_tokens": 10 * len(msgs), "completion_tokens": 6}}).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


class Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def start(flip, fail_at=None, template=None):
    s = Srv(("127.0.0.1", 0), Fake)
    s.requests, s.flip, s.fail_at, s.template = [], flip, fail_at, template
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_address[1]}"


quiet = lambda *a, **k: None
tmp = tempfile.mkdtemp()
f = os.path.join(tmp, "a.json")
N = 6

SA, ua = start(False)
ra = cb.run_conversation(ua, "A", 1 << 20, 32, 42, "", "m", 30, None, N, None, False, False, quiet, save_answers=f)
saved = json.load(open(f))
check(len(saved["answers"]) == N and saved["answers"][0].startswith("R2 none") and saved["arm"] == "A", f"--save-answers: {N} answers saved with the arm ({saved['answers'][:2]})")
check(not any("agree" in t for t in ra["turns"]), "a run without --force-answers records no agreement fields")

SF, uf = start(True)
rf = cb.run_conversation(uf, "B", 1 << 20, 32, 42, "", "m", 30, None, N, None, False, False, quiet)
check(SF.requests[-1] != SA.requests[-1], "B free-running: its history drifts from A's (answers carry the earlier answer)")

ST, ut = start(True)
rt = cb.run_conversation(ut, "B", 1 << 20, 32, 42, "", "m", 30, None, N, None, False, False, quiet, force_answers=f)
check(ST.requests == SA.requests, "B forced on A's answers: every request equals A's request, turn by turn")
ag = [t["agree"] for t in rt["turns"]]
check(all(t["forced"] for t in rt["turns"]) and len(ag) == N, "every turn is marked forced and carries agree")
check(all(a["identical"] for a in ag[:2]), "turns before B's picks change agree completely")
late = [a for a in ag if not a["identical"]]
check(len(late) >= 1 and all(a["common_prefix_tokens"] == 4 and a["own_tokens"] == 6 and a["ref_tokens"] == 6 for a in late),
      f"a changed pick is found at its token: 4 tokens agree, then GAMMA vs gamma ({[a['common_prefix_tokens'] for a in ag]})")
check(all(0 < a["match_ratio"] < 1 for a in late) and all(a["match_ratio"] == 1.0 for a in ag if a["identical"]), "match_ratio is 1.0 when identical and between 0 and 1 when not")

# the forced run's own answers can still be saved (they differ from the reference), and a bad file is refused
g = os.path.join(tmp, "b.json")
SB, ub = start(True)
cb.run_conversation(ub, "B", 1 << 20, 32, 42, "", "m", 30, None, N, None, False, False, quiet, save_answers=g, force_answers=f)
own = json.load(open(g))["answers"]
check(own != saved["answers"] and own[0] == saved["answers"][0], "--save-answers beside --force-answers stores this run's OWN answers, not the reference's")
bad = os.path.join(tmp, "bad.json"); open(bad, "w").write('{"x": 1}')
try:
    cb.load_answers(bad); check(False, "a file with no answers list is refused")
except ValueError:
    check(True, "a file with no answers list is refused")

# critic 7d636f2a med 3: the reference file names its settings, picks and requests; a forced run never mixes in free turns
check(saved.get("complete") is True and len(saved["attempts"]) == N and len(saved["prompt_sha256"]) == N, "--save-answers records the turn picks, request hashes and the end of the run")
check(all(t.get("prompt_identical") for t in rt["turns"]), "the forced run checks each request against the reference's hash")
def refused(path, **kw):
    try:
        cb.run_conversation(start(False)[1], "B", 1 << 20, 32, 42, "", "m", 30, None, N, None, False, False, quiet, force_answers=path, **kw)
        return ""
    except ValueError as ex:
        return str(ex)
old = os.path.join(tmp, "old.json"); json.dump({"answers": saved["answers"]}, open(old, "w"))
check("older --save-answers" in refused(old) or "did not finish" in refused(old), "a reference with no picks or request hashes (older file) is refused")
part = os.path.join(tmp, "part.json"); json.dump(dict(saved, complete=False), open(part, "w"))
check("did not finish" in refused(part), "an unfinished reference is refused")
check("temperature" in refused(f, temperature=0.7), "a reference run with another temperature is refused (its prompts would not be the same)")
sp = os.path.join(tmp, "short.json")
json.dump(dict(saved, answers=saved["answers"][:2], attempts=saved["attempts"][:2], prompt_sha256=saved["prompt_sha256"][:2], depth_after=saved["depth_after"][:2]), open(sp, "w"))
SS, us = start(False)
rs = cb.run_conversation(us, "B", 1 << 20, 32, 42, "", "m", 30, None, N, None, False, False, quiet, force_answers=sp)
check(len(rs["turns"]) == 2 and rs["stop_reason"] == "reference answers ended", f"the run stops where the reference ends, no free turns after it ({rs['stop_reason']})")

# critic b16e4ae9 high 3: a reference that stopped on an error is never complete, so it cannot force a run
ef = os.path.join(tmp, "err.json")
SE, ue = start(False, fail_at=1)
re_ = cb.run_conversation(ue, "A", 1 << 20, 32, 42, "", "m", 30, None, N, None, False, False, quiet, save_answers=ef)
ej = json.load(open(ef))
check(re_["stop_reason"].startswith("error") and len(ej["answers"]) == 1 and ej["complete"] is False, f"an error after one good turn: the answers file says complete False ({ej.get('complete')}, {re_['stop_reason']})")
check("did not finish" in refused(ef), "and a forced run refuses it")
# critic b16e4ae9 med: the effective reasoning setting, model and template are compared too, and a forced run cut short is not 'identical'
TPL = "{% if reasoning_effort %}{{ reasoning_effort }}{% endif %}"
rf_ = os.path.join(tmp, "eff.json")
SR, ur = start(False, template=TPL)
cb.run_conversation(ur, "A", 1 << 20, 32, 42, "", "m", 30, None, N, None, True, False, quiet, save_answers=rf_)
check(json.load(open(rf_)).get("reasoning_effort_sent") == "none" and json.load(open(rf_)).get("template_sha256"), "the reference records the reasoning effort it sent and the template hash")
try:
    cb.run_conversation(start(False, template=TPL)[1], "B", 1 << 20, 32, 42, "", "m", 30, None, N, None, True, False, quiet, force_answers=rf_, reasoning_effort="high")
    msg = ""
except ValueError as ex:
    msg = str(ex)
check("reasoning_effort_sent" in msg, f"a forced run that would send another reasoning effort is refused ({msg[:120]})")
try:
    cb.run_conversation(start(False)[1], "B", 1 << 20, 32, 42, "", "other-model", 30, None, N, None, False, False, quiet, force_answers=f)
    msg = ""
except ValueError as ex:
    msg = str(ex)
check("model" in msg, "a forced run against another model name is refused")
SC, uc = start(True)
rc_ = cb.run_conversation(uc, "B", 1 << 20, 32, 42, "", "m", 30, None, 2, None, False, False, quiet, force_answers=f)
LOG = []
cb.run_conversation(ut, "B", 1 << 20, 32, 42, "", "m", 30, None, N, None, False, False, lambda *a, **k: LOG.append(" ".join(map(str, a))), force_answers=f)
check(any("chat template of this run and the reference run is unknown" in x for x in LOG), f"N3: the warning names whose template is unknown ({[x for x in LOG if 'template' in x][:2]})")
check(rt.get("forced_template_known") is False and rt["forced_prompts_identical"] is False,
      "critic c355c01f: no template from /props on either run: the forced run is not called identical (no evidence of the same rendering)")
SK, uk = start(True, template=TPL)
rk = cb.run_conversation(uk, "B", 1 << 20, 32, 42, "", "m", 30, None, N, None, True, False, quiet, force_answers=rf_)
check(rk.get("forced_template_known") is True and rk["forced_prompts_identical"] is True, "with the same known template on both runs a full replay is identical")
check(len(rc_["turns"]) == 2 and rc_["forced_prompts_identical"] is False, "a forced run that stops after 2 of 6 reference turns is not called identical")
# critic b16e4ae9 med: the record says the temperature the runs had
check(cb.temp_of([{}]) == "not recorded" and "not recorded" in cb.sampler_of([{}]), "an older run file without a temperature: not recorded, not greedy (critic c355c01f low)")
check(cb.temp_of([{"temperature": 0.0}]) == 0.0 and cb.sampler_of([{"temperature": 0.0}]).startswith("greedy") and cb.sampler_of([{"temperature": 0.7}]) == "sampled at temperature 0.7"
      and cb.temp_of([{"temperature": 0.0}, {"temperature": 0.7}]) == "mixed", "the protocol's temperature and sampler come from the runs, not a fixed 0 / greedy")
check(rc_.get("temperature") == 0.0, "each run records its temperature")

print("conversation bench answers test: " + ("PASS" if not fails else f"FAIL ({len(fails)})"))
sys.exit(1 if fails else 0)
# ==== end: conversation_bench_answers_test ====
# ==== case: stage2_arms_test ====
#!/usr/bin/env python3
"""tools/stage2_arms.py: the four IQ3_XXS stage 2 arms give the defined llama-server options in the launcher's --dry-run (synthetic MoE header, no model run).
   python3 tests/stage2_arms_test.py"""
import os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "tools"))
import launch_plan_test as lp   # noqa: E402
import stage2_arms as sa        # noqa: E402

with tempfile.TemporaryDirectory() as t:
    m = os.path.join(t, "synthetic-moe.gguf"); lp.make_synthetic_model(m)
    def runner(opts):
        # the arms are for the PC's 16 GB card (RX 9070 XT); the fake Linux machine has an 8 GB card, where -ub 4096 cannot keep the long-prompt block's room
        # (arm C was capped to 2048 there, arm B over-full): --vram 16 gives the test the target's card
        r = lp.run_case("linux", ["--ram", "24", "--ctx", "65536", "--always-plugin", "--vram", "16"] + opts, [], m, t)
        return r["rc"], r["stdout"] + r["stderr"]
    bad = sa.check(m, runner=runner)
    for b in bad:
        print("  FAIL " + b)
    if not bad:
        print("  ok   arms A B C D: -ub 2048 / 4096 and the q8_0 KV flags are in the dry-run line as defined")
    # R16: an arm whose dry run shows the launcher changed a declared setting gets no PC line (the 8 GB card: arm C's -ub 4096 is capped to 2048)
    def runner8(opts):
        r = lp.run_case("linux", ["--ram", "24", "--ctx", "65536", "--always-plugin"] + opts, [], m, t)
        return r["rc"], r["stdout"] + r["stderr"]
    res8 = sa.check_arms(m, runner=runner8)
    lines8 = sa.pc_lines(m, refused={n for n, ps in res8.items() if ps})
    okc = (any("changed its -ub 4096 to 2048" in p for p in res8["C"]) and any("declared -ub 4096, the llama-server line has -ub 2048" in p for p in res8["C"])
           and "REFUSED" in lines8[2] and "--ub=4096" not in lines8[2] and not res8["A"] and not res8["D"] and "REFUSED" not in lines8[0]
           and "REFUSED" in lines8[1] and any("does not fit on this machine's GPU" in p for p in res8["B"]))
    print(("  ok   " if okc else "  FAIL ") + f"a changed or over-full arm is refused a PC line (8 GB card: arm C capped to -ub 2048, arm B over-full): {res8['C']} {res8['B']}")
    # the launcher's own warning (main38 12-10): an asked -ub that does not fit even without the long-prompt block is said, kept as asked, and names the -ub that fits
    rb8 = runner8(["--ub=4096"])[1]
    okw = ("WARNING: -ub 4096 does not fit on the GPU by this plan, even without the long-prompt block" in rb8 and "about 428 MiB more" in rb8
           and "-ub 2048 fits with the block" in rb8 and "Kept as asked" in rb8 and "using -ub" not in rb8)
    okw = okw and "does not fit on the GPU by this plan" not in runner8(["--ub=4096", "--fast=kv"])[1] and "does not fit on the GPU by this plan" not in runner8(["--ub=2048"])[1]
    print(("  ok   " if okw else "  FAIL ") + "over-full -ub warning: 8 GB card, f16 KV, -ub 4096 (428 MiB over without the block) is said and kept; q8_0 KV (the block cap's case) and -ub 2048 get none")
    fake = ("njae: -ub 4096 leaves no room on the GPU for the long-prompt block (1107 MiB), so long prompts would be read on the CPU: using -ub 2048, the largest that fits\n"
            "llama-server -m x.gguf -ub 4096 -ctk q8_0 -ctv q8_0\n")
    oke = (any("changed its -ub" in p for p in sa.arm_problems("C", sa.ARMS["C"], 0, fake))
           and any("declared -ub 2048" in p for p in sa.arm_problems("A", sa.ARMS["A"], 0, "llama-server -m x.gguf -ub 1024\n")))
    print(("  ok   " if oke else "  FAIL ") + "either sign alone refuses the arm: the change line, or a -ub in the command that differs from the declared one")
    lines = sa.pc_lines(m)
    ok = len(lines) == 4 and "LLAMA_N_OUTPUTS_MAX" in lines[1] and "LLAMA_N_OUTPUTS_MAX" in lines[2] and "LLAMA_N_OUTPUTS_MAX" not in lines[0]
    print(("  ok   " if ok else "  FAIL ") + "the PC lines carry the output-row cap on B and C only")
    sys.exit(0 if not bad and ok and okc and oke and okw else 1)
# ==== end: stage2_arms_test ====
# ==== case: long_prompt_model_test ====
#!/usr/bin/env python3
"""LAUNCHER-1244b (R19): the long-prompt mode (-ub 4096 with the f16 KV cache since LAUNCHER-1354) is a per-model planner rule and the plan says where the pick came from.
ON by default for a model bigger than the memory it may use (Flash-Next, PC 64k item 361: prompt +50.7 %, decode +5.3 %, one A B B A = forecast);
OFF by default for a model that fits in RAM (35B, PC 64k item 351: prompt -42 %, decode -4.5 %, one A B B A = forecast). Both: LAUNCHER-1236 row.
Model-free: a 35B header twin (sparse file; --ram 12 makes it 'bigger than RAM' the way Flash-Next is on the PC), fake machines, dry-runs. Linux / macOS only."""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(HERE, "tests"), os.path.join(HERE, "planner"), os.path.join(HERE, "bin")]
import launch_plan_test as lp   # noqa: E402
from twin35b import make_twin   # noqa: E402

fails = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        fails.append(msg)


if os.name == "nt":
    print("long-prompt per-model checks: sparse header twin, Linux / macOS only")
    sys.exit(0)

FLASH = os.path.expanduser("~/models/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS.gguf")      # the real header when this machine has it (dev laptop); skipped otherwise

with tempfile.TemporaryDirectory() as tmp:
    twin = os.path.join(tmp, "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf")
    make_twin(twin)

    def plan(machine, model, opts, extra=()):
        r = lp.run_case(machine, ["--ctx", "65536", "--no-floor"] + opts, list(extra), model, tmp)
        out = r["stdout"] + r["stderr"]
        cmd = next((ln for ln in out.splitlines() if "llama-server -m" in ln), "")
        g = lambda f: (cmd.split(f, 1)[1].split()[0] if f in cmd else None)     # noqa: E731
        return dict(ub=g("-ub "), ctk=g("-ctk "), out=out, on="long-prompt mode (the default" in out, off_line="long-prompt mode: off by default" in out)

    # 35B, fits in RAM: OFF, and the plan says why (item 351)
    for label, opts in (("PC card (stock path)", ["--vram", "15"]), ("8 GiB card (plugin for a partial offload)", ["--vram", "8"])):
        p = plan("linux", twin, opts)
        check(not p["on"] and p["ub"] == "2048" and p["ctk"] is None and p["off_line"] and "off by default for a model that fits in RAM" in p["out"],
              f"35B fits in RAM, {label}: long-prompt OFF (-ub {p['ub']}, KV {p['ctk'] or 'f16'}) and the plan says why")
    p = plan("linux", twin, ["--vram", "15", "--long-prompt"])
    check(p["ub"] == "4096" and p["ctk"] is None and not p["off_line"], "35B: --long-prompt still asks for it (-ub 4096, f16 KV: LAUNCHER-1354) and prints no 'off by default' line")
    p = plan("linux", twin, ["--vram", "15", "--no-long-prompt"])
    check(p["ub"] == "2048" and p["ctk"] is None and not p["off_line"], "35B: --no-long-prompt prints no 'off by default' line (the user chose)")
    p = plan("linux", twin, ["--vram", "15", "--exact"])
    check(p["ub"] == "2048" and p["ctk"] is None and not p["off_line"], "35B: --exact keeps it off without that line")
    check(plan("linux", twin, ["--vram", "15"])["ub"] == "2048", "35B again: the pick is stable")
    # LAUNCHER-1382: --always-plugin forces the engine only; a model that fits in RAM keeps the default's micro-batch and placement
    d, p = plan("linux", twin, ["--vram", "8"]), plan("linux", twin, ["--vram", "8", "--always-plugin"])
    cl = lambda r: next((ln for ln in r["out"].splitlines() if "llama-server -m" in ln), "")                   # noqa: E731
    n = lambda r: cl(r).split("--n-cpu-moe ", 1)[1].split()[0] if "--n-cpu-moe " in cl(r) else None            # noqa: E731
    check(not p["on"] and p["off_line"] and p["ub"] == d["ub"] == "2048" and n(p) == n(d) and n(p) is not None,
          f"35B fits in RAM, --always-plugin: long-prompt OFF, same -ub and CPU expert layers as the default ({p['ub']} / {n(p)}, default {d['ub']} / {n(d)})")
    p = plan("linux", twin, ["--vram", "15", "--always-plugin", "--long-prompt"])
    check(p["ub"] == "4096", "35B, --always-plugin --long-prompt: still asked for")
    # The twin stands in for a model bigger than RAM the way Flash-Next is on the PC: for these two checks the Qwen3.6-35B shape test says "another model" (LAUNCHER-1477 M2: for the real
    # 35B shape the general default now goes through the RAM check, tests/ub4096_35b_default_test.py)
    _real35 = lp.mc.gguf_plan_qwen35b
    lp.mc.gguf_plan_qwen35b = lambda path: False
    try:
        p = plan("linux", twin, ["--vram", "15", "--always-plugin", "--ram", "12"])
        check(p["on"] and p["ub"] == "4096", f"--always-plugin on a model bigger than RAM: long-prompt stays ON (-ub {p['ub']})")
        # model bigger than the memory it may use: ON
        p = plan("linux", twin, ["--vram", "15", "--ram", "12"])
        check(p["on"] and p["ub"] == "4096" and p["ctk"] is None and "NOT MEASURED" in p["out"],
              f"model bigger than RAM (--ram 12): long-prompt ON by default (-ub {p['ub']}, KV {p['ctk']}), line cites its measurement")
    finally:
        lp.mc.gguf_plan_qwen35b = _real35
    p = plan("linux", twin, ["--vram", "15", "--ram", "12"])
    check(p["ub"] != "4096" and "RAM check for -ub 4096" in p["out"], f"the real 35B shape at --ram 12: the general default goes through the RAM check (-ub {p['ub']})")
    # L2 (critic #5): --fast / --hybrid on a NON-35B model: a model that fits in RAM keeps the default off (-ub 2048); one bigger than the memory it may use keeps the default (-ub 4096)
    _real35b = lp.mc.gguf_plan_qwen35b
    lp.mc.gguf_plan_qwen35b = lambda path: False
    try:
        for mode in ("--fast", "--fast=kv", "--fast=2", "--hybrid"):
            pf = plan("linux", twin, ["--vram", "15", mode])
            check(pf["ub"] == "2048", f"non-35B model that fits in RAM, {mode}: the long-prompt default stays off (-ub {pf['ub']})")
            pb = plan("linux", twin, ["--vram", "15", mode, "--ram", "12"])
            check(pb["ub"] == "4096", f"non-35B model bigger than the memory it may use, {mode}: the default stays (-ub {pb['ub']})")
    finally:
        lp.mc.gguf_plan_qwen35b = _real35b
    if os.path.exists(FLASH):
        for m in ("win",):
            p = plan(m, FLASH, [])
            check(p["on"] and p["ub"] == "4096" and not p["off_line"], f"Flash-Next on the PC machine model: long-prompt ON (-ub {p['ub']}); line cites its measurement")
        p = plan("win", FLASH, ["--no-long-prompt"])
        check(p["ub"] != "4096" and not p["on"], "Flash-Next --no-long-prompt: off")
    else:
        print("  skip Flash-Next real-header checks (model not on this machine)")

print("long-prompt per-model checks: " + (f"{len(fails)} failed" if fails else "all passed"))
sys.exit(1 if fails else 0)
# ==== end: long_prompt_model_test ====
# ==== case: long_ctx_probs_test ====
#!/usr/bin/env python3
"""long_ctx_probs_test (LAUNCHER-1354 tool): a fake llama-server answers /completion with canned top-k log-probabilities; run + compare are checked. No model."""
import json, math, os, sys, tempfile, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import long_ctx_probs as L  # noqa: E402
FAILS = []


def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c:
        FAILS.append(w)


def comp(tokens, shift=0.0):
    out = []
    for i, t in enumerate(tokens):
        out.append({"token": t, "logprob": math.log(0.6) + shift, "top_logprobs": [{"token": t, "logprob": math.log(0.6) + shift}, {"token": "x%d" % i, "logprob": math.log(0.3)}, {"token": "y", "logprob": math.log(0.1)}]})
    return out


ANS = {"toks": ["The", " river", " met", " stone"]}


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        H.last = body
        resp = {"content": "".join(ANS["toks"]), "timings": {"prompt_n": 123}, "completion_probabilities": comp(ANS["toks"], ANS.get("shift", 0.0))}
        data = json.dumps(resp).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def log_message(self, *a):
        pass


srv = HTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{srv.server_port}"
with tempfile.TemporaryDirectory() as t:
    ref, same, shifted, flipped = (os.path.join(t, n + ".json") for n in ("ref", "same", "shifted", "flipped"))
    L.main(["run", "--url", url, "--out", ref, "--label", "f16", "--words", "50", "--n-predict", "4"])
    check(H.last["temperature"] == 0 and H.last["top_k"] == 1 and H.last["cache_prompt"] is False and H.last["n_probs"] == 10 and H.last["seed"] == 1, "request is greedy, seeded, no prompt cache, n_probs set")
    L.main(["run", "--url", url, "--out", same, "--label", "q8", "--words", "50", "--n-predict", "4"])
    ANS["shift"] = -0.2
    L.main(["run", "--url", url, "--out", shifted, "--label", "q8s", "--words", "50", "--n-predict", "4"])
    ANS["shift"] = 0.0; ANS["toks"] = ["The", " river", " met", " harbor"]
    L.main(["run", "--url", url, "--out", flipped, "--label", "q8f", "--words", "50", "--n-predict", "4"])
    R = json.load(open(ref))
    r = L.compare(R, json.load(open(same)))
    check(r["identical_text"] and r["first_flip"] is None and abs(r["kl_top_mean"]) < 1e-9 and r["d_logprob_mean"] < 1e-9, f"identical runs: no flip, KL 0 ({r})")
    r = L.compare(R, json.load(open(shifted)))
    check(r["identical_text"] and r["d_logprob_mean"] > 0.19 and r["kl_top_mean"] > 0, f"same text, moved distribution: logprob difference {r['d_logprob_mean']:.2f}, KL {r['kl_top_mean']:.4f}")
    r = L.compare(R, json.load(open(flipped)))
    check(r["first_flip"] == 3 and r["compared_tokens"] == 3 and not r["identical_text"], f"a changed 4th token: first flip at 3, 3 positions compared ({r})")
    other = json.load(open(same)); other["seed"] = 2
    try:
        L.compare(R, other); check(False, "other seed refused")
    except SystemExit:
        check(True, "compare refuses another seed / prompt / n_predict")
    check(L._local("http://127.0.0.1:8080") and L._local("http://localhost:1/x") and not L._local("http://192.168.1.5:8080") and not L._local("https://example.org"), "1354 tool: LLAMA_API_KEY goes only to localhost unless --send-key (Opus critic of 8d355ee9)")
    p1, p2 = L.make_prompt(100), L.make_prompt(100)
    check(p1 == p2 and len(p1.split()) >= 100 and "Question:" in p1, "the default prompt is deterministic and long enough")
    old = {"completion_probabilities": [{"content": "a", "probs": [{"tok_str": "a", "prob": 0.7}, {"tok_str": "b", "prob": 0.3}]}]}
    pr = L.probs_of(old)
    check(pr[0][0] == "a" and abs(pr[0][1] - math.log(0.7)) < 1e-9, "older server format (probs with prob) is read too")
print(f"\n{len(FAILS)} failed" if FAILS else "\nall passed")
sys.exit(1 if FAILS else 0)
# ==== end: long_ctx_probs_test ====
# ==== case: ready_gap_test ====
"""LAUNCHER-1690: the GPU overhead learned at ready time.

The overhead (what the plan's free figure overstates) was learned only from llama-server's exit memory table, and only on a stock, MTP-off first load. On the
owner's PC the store held 0 overhead entries ever (servers stopped by a kill, MTP and the plugin), so the room figure planned with 0 and a 3-layer plan spilled
into shared memory (a replay of that PC's loads and one of its server logs, kept outside this repository). Now the launcher reads the free memory again after
"model loaded": overhead = free before the load - free after - the buffers the log printed.
"""
import os
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
sys.path.insert(0, os.path.join(HERE, "bin"))
import load_record as lr    # noqa: E402

fails = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        fails.append(msg)


REC = {"model_mib": 11000.0, "context_mib": 1531.2, "compute_mib": 545.1}       # 13076.3 MiB printed by the load
check(lr.ready_gap(REC, 15420.0, 1700.0) == round(15420.0 - 1700.0 - 13076.3, 1), f"overhead = free before - free after - the printed buffers ({lr.ready_gap(REC, 15420.0, 1700.0)})")
check(lr.ready_gap(REC, 15420.0, 2400.0) is None, "a negative result (another program freed memory during the load) is not stored")
check(lr.ready_gap(REC, 16000.0, 0.0) is None, f"over the {lr.READY_GAP_CAP_MIB} MiB cap (another program took memory) is not stored")
check(lr.ready_gap(REC, None, 1700.0) is None and lr.ready_gap(REC, 15420.0, None) is None, "a free reading that is missing: nothing learned")
check(lr.ready_gap(dict(REC, draft_mib=300.0), 15420.0, 1400.0) == round(15420.0 - 1400.0 - 13376.3, 1), "with MTP the draft's buffers are subtracted too")

cache = tempfile.mkdtemp(prefix="lr1690-")
got = [lr.save_ready_gap(cache, "g", "b", "plugin", "room", g) for g in (643.7, 500.0, 700.0)]
check(got == [643.7, 643.7, 700.0], f"stored as the largest of the last loads ({got})")
m = lr.lookup(cache, "g", "b", "m", 65536, 2048, ("f16", "f16"), "plugin", False, "room")
check(m.get("gap_mib") == 700.0 and m.get("gap_mib_how") == ("ready", 3), f"the plan reads it, with how it was learned ({m.get('gap_mib')}, {m.get('gap_mib_how')})")
check(lr.lookup(cache, "g", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False, "room").get("gap_mib") is None, "kept per engine: plain llama-server's plan does not read the plugin's")
check(lr.lookup(cache, "g", "b", "m", 65536, 2048, ("f16", "f16"), "plugin", False, "nvidia-smi").get("gap_mib") is None, "kept per free-figure source")
for i in range(8):
    lr.save_ready_gap(cache, "g", "b", "plugin", "room", 400.0)
check(lr.lookup(cache, "g", "b", "m", 65536, 2048, ("f16", "f16"), "plugin", False, "room").get("gap_mib") == 400.0, "a large figure ages out after 8 more loads")

# critic O1 (bf170fcd), its exact probe: ready 300, 450, 380, then an exit table of 250: the plan keeps 450 and the window keeps all four
cache4 = tempfile.mkdtemp(prefix="lr1690p-")
for v in (300.0, 450.0, 380.0):
    lr.save_ready_gap(cache4, "g", "b", "stock", "room", v)
lr.save(cache4, "g", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False, {"overhead": {"gap_mib": 250.0, "free_source": "room", "at": "exit"}}, free_source="room")
e4 = lr._read(cache4)["overhead"][lr._key("g", "b", "stock", False, "room")]
check(e4["gap_mib"] == 450.0 and e4["how"] == "ready" and [x[0] for x in e4["recent"]] == [300.0, 450.0, 380.0, 250.0],
      f"critic O1 probe: ready 300/450/380 then exit 250 keeps 450 and all four ({e4})")

# critic O2 (bf170fcd): one noisy read must not set the reserve for 8 loads
check(lr.ready_gap(REC, None, None) is None and lr.READY_GAP_CAP_MIB == 1024, "the cap is 1024 MiB (the PC's figures are 300-600)")
check(lr.plan_overhead([[300.0, "a", "ready"]] * 7 + [[900.0, "b", "ready"]])[0] == 300.0, "a lone 900 among seven 300s is left out: the plan counts 300")
check(lr.plan_overhead([[300.0, "a", "ready"], [450.0, "b", "ready"], [380.0, "c", "ready"]])[0] == 450.0, "300, 450, 380: the largest (450) is counted")
check(lr.plan_overhead([[300.0, "a", "ready"], [900.0, "b", "ready"], [950.0, "c", "ready"]])[0] == 950.0, "two high figures are not noise: 950 is counted")
check(lr.plan_overhead([[700.0, "a", "ready"]])[0] == 700.0 and lr.plan_overhead([[300.0, "a", "ready"], [900.0, "b", "ready"]])[0] == 900.0, "under 3 loads the largest is counted")
check(lr.ready_gap({"model_mib": None, "context_mib": 1531.2, "compute_mib": 545.0}, 15000.0, 12000.0) is None, "no model buffer printed: not learned (the start says so)")

# critic note bf170fcd (rule 8): an exit-table figure joins the window, it does not overwrite what ready-time loads learned
cache3 = tempfile.mkdtemp(prefix="lr1690x-")
lr.save_ready_gap(cache3, "g", "b", "stock", "room", 700.0)
lr.save(cache3, "g", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False, {"overhead": {"gap_mib": 300.0, "free_source": "room", "at": "exit"}}, free_source="room")
o3 = lr.lookup(cache3, "g", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False, "room")
e3 = lr._read(cache3)["overhead"][lr._key("g", "b", "stock", False, "room")]
check(o3.get("gap_mib") == 700.0 and o3.get("gap_mib_how") == ("ready", 2) and [x[2] for x in e3["recent"]] == ["ready", "exit"],
      f"a smaller exit-table figure after a ready-time one: the window keeps both, the plan uses 700 ({o3.get('gap_mib')}, {e3['recent']})")
lr.save(cache3, "g", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False, {"overhead": {"gap_mib": 900.0, "free_source": "room", "at": "exit2"}}, free_source="room")
o4 = lr.lookup(cache3, "g", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False, "room")
check(o4.get("gap_mib") == 900.0 and "gap_mib_how" not in o4, f"a larger exit-table figure is used, and the row then names the exit table ({o4.get('gap_mib')}, {o4.get('gap_mib_how')})")

# the launcher's path: a Recorder that saw a load, a free reading before and after
import moe_cache as mc   # noqa: E402
said = []
mc.say = lambda *a, **k: said.append(" ".join(str(x) for x in a))
cache2 = tempfile.mkdtemp(prefix="lr1690b-")
rec = types.SimpleNamespace(ctx={"cache_dir": cache2, "machine": "g", "build": "b", "engine": "stock", "free_source": "room",
                                 "free_before_raw": 15420.0, "read_free_mib": lambda: 1700.0}, last_rec=REC)
g = mc.learn_ready_gap(rec)
check(g == round(15420.0 - 1700.0 - 13076.3, 1) and lr.lookup(cache2, "g", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False, "room").get("gap_mib") == g,
      f"learn_ready_gap stores the figure for the next start ({g})")
check(any("GPU overhead: this load held" in x and "the next start plans with" in x for x in said), f"...and says it in one line ({said[-1:]})")
check(mc.learn_ready_gap(rec) is None, "one run learns once (a second call for the same run stores nothing)")
rec.ctx.pop("ready_gap_saved", None)
rec.ctx["read_free_mib"] = lambda: 0.0
check(mc.learn_ready_gap(rec) is None and any("not learned from this load" in x for x in said), "a figure outside the cap is not stored, and the line says so")
said.clear(); rec.ctx.pop("ready_gap_saved", None); rec.last_rec = dict(REC, model_mib=None)
check(mc.learn_ready_gap(rec) is None and any("printed no model buffer size" in x for x in said), f"critic O6: no model buffer printed: the line says which ({said[-1:]})")
said.clear(); rec.ctx.pop("ready_gap_saved", None); rec.last_rec = REC; rec.ctx["read_free_mib"] = lambda: (_ for _ in ()).throw(OSError("no reading"))
check(mc.learn_ready_gap(rec) is None and any("OSError" in x for x in said), f"critic O6: a failed reading is said, not silent ({said[-1:]})")

# the plan row names a ready-time figure
import gguf_plan   # noqa: E402
sys.path.insert(0, os.path.join(HERE, "tests"))
if os.name != "nt":
    from twin35b import make_twin   # noqa: E402
    t = tempfile.mkdtemp(prefix="lr1690c-")
    twin = os.path.join(t, "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf")
    make_twin(twin)
    meas = {"non_expert_mib": 1596.8, "buffers": {2048: {"compute_mib": 545.1, "context_mib": 1531.2}}, "gap_mib": 643.7, "gap_mib_at": "2026-12-25 02:05", "gap_mib_how": ("ready", 2)}
    tt = gguf_plan.tune(twin, 65536, free=int(13.75 * 1024) * 1048576, want_cache=False, kv_q8=False, plugin=False, measured=meas, free_source="room")
    row = {r["setting"]: r for r in tt["inputs"]}["gpu_overhead_mib"]
    check(row["source"] == "measured" and "learned at ready time" in row["why"] and "the largest of the last 2 loads" in row["why"], f"the plan row says how it was learned ({row['why'][-160:]})")
    os.environ["MOE_CACHE_ROOM_GAP_MIB"] = "0"          # the old plan: no overhead counted
    t0 = gguf_plan.tune(twin, 65536, free=int(13.75 * 1024) * 1048576, want_cache=False, kv_q8=False, plugin=False, measured=dict(meas, gap_mib=None), free_source="room")
    os.environ.pop("MOE_CACHE_ROOM_GAP_MIB")
    check(int(tt["n_cpu_moe"]) > int(t0["n_cpu_moe"]), f"a learned overhead keeps more expert layers on the CPU ({t0['n_cpu_moe']} -> {tt['n_cpu_moe']})")

    # C: the room figure (Windows, AMD / Intel) before this machine's first load is learned counts our PC's figure
    nogap = dict(meas); nogap.pop("gap_mib"); nogap.pop("gap_mib_how")
    saved_env = os.environ.pop("MOE_CACHE_ROOM_GAP_MIB", None)
    try:
        t_off = gguf_plan.tune(twin, 65536, free=int(13.75 * 1024) * 1048576, want_cache=False, kv_q8=False, plugin=False, measured=nogap, free_source="room")
        check(gguf_plan.ROOM_GAP_FIRST_START_MIB == 0 and int(t_off["n_cpu_moe"]) == 3,
              f"C is off by default until its PC test: no learned overhead, none counted (3 layers, as before) ({t_off['n_cpu_moe']})")
        os.environ["MOE_CACHE_ROOM_GAP_MIB"] = "600"         # the forecast figure, as the PC test will set it
        tc = gguf_plan.tune(twin, 65536, free=int(13.75 * 1024) * 1048576, want_cache=False, kv_q8=False, plugin=False, measured=nogap, free_source="room")
        rc = {r["setting"]: r for r in tc["inputs"]}["gpu_overhead_mib"]
        check(rc["value"] == 600 and "your NJAE_ROOM_GAP_MIB" in rc["why"] and rc["source"] == "user" and int(tc["n_cpu_moe"]) == 5,
              f"C with NJAE_ROOM_GAP_MIB=600: the 13.75 GiB plan keeps 5 CPU layers, not 3 ({tc['n_cpu_moe']}, {rc['value']})")
        os.environ["MOE_CACHE_ROOM_GAP_MIB"] = "0"
        t0b = gguf_plan.tune(twin, 65536, free=int(13.75 * 1024) * 1048576, want_cache=False, kv_q8=False, plugin=False, measured=nogap, free_source="room")
        check(int(t0b["n_cpu_moe"]) == 3, f"NJAE_ROOM_GAP_MIB=0 counts none (3 layers, as before) ({t0b['n_cpu_moe']})")
        os.environ.pop("MOE_CACHE_ROOM_GAP_MIB")
        tn = gguf_plan.tune(twin, 65536, free=int(13.75 * 1024) * 1048576, want_cache=False, kv_q8=False, plugin=False, measured=nogap, free_source="nvidia-smi")
        os.environ["MOE_CACHE_ROOM_GAP_MIB"] = "600"
        tn = gguf_plan.tune(twin, 65536, free=int(13.75 * 1024) * 1048576, want_cache=False, kv_q8=False, plugin=False, measured=nogap, free_source="nvidia-smi")
        check({r["setting"]: r for r in tn["inputs"]}["gpu_overhead_mib"]["value"] != 600, "C applies to the room figure only (nvidia-smi keeps its own gap)")
    finally:
        if saved_env is not None:
            os.environ["MOE_CACHE_ROOM_GAP_MIB"] = saved_env

# outside review (12-25), checked at the source: on Windows AMD / Intel free_vram_bytes() is None, so the free-memory path never fired on our test PC
said.clear()
cache5 = tempfile.mkdtemp(prefix="lr1690w-")
recw = types.SimpleNamespace(ctx={"cache_dir": cache5, "machine": "g", "build": "b", "engine": "stock", "free_source": "room",
                                  "free_before_raw": None, "read_free_mib": lambda: None}, last_rec=REC)
check(mc.learn_ready_gap(recw) is None and not said, "Windows (no free reading): the ready-time call stores nothing and says nothing (the process counter comes next)")
ded = sum(REC[k] for k in ("model_mib", "context_mib", "compute_mib")) + 420.0
gw = mc.learn_ready_gap(recw, dedicated_mib=ded)
check(gw == 420.0 and lr.lookup(cache5, "g", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False, "room").get("gap_mib") == 420.0,
      f"Windows: llama-server's own dedicated memory minus its buffers is learned (420 MiB) ({gw})")
check(any("llama-server's own dedicated GPU memory" in x for x in said), f"...and the line names that reading ({said[-1:]})")
check(lr.lookup(cache5, "g", "b", "m", 65536, 2048, ("f16", "f16"), "plugin", False, "room").get("gap_mib") == 420.0,
      "the plugin's plan reads plain llama-server's figure (ready-time figures are learned on stock loads only)")
check(lr.process_gap(REC, ded + 5000) is None and lr.process_gap(REC, None) is None and lr.process_gap(dict(REC, model_mib=None), ded) is None,
      "process_gap: over the cap, no counter, no model buffer: None")
said.clear()
recp = types.SimpleNamespace(ctx={"cache_dir": cache5, "machine": "g", "build": "b", "engine": "plugin", "free_source": "room"}, last_rec=REC)
check(mc.learn_ready_gap(recp, dedicated_mib=ded + 900) is None and not said, "the plugin engine's own loads are not learned (its banks come after ready)")
# critic 818d126c M1 / M2
said.clear()
recm = types.SimpleNamespace(ctx={"cache_dir": cache5, "machine": "g2", "build": "b", "engine": "stock", "free_source": "room", "mmproj": True}, last_rec=REC)
check(mc.learn_ready_gap(recm, dedicated_mib=ded + 300) is None and lr.lookup(cache5, "g2", "b", "m", 65536, 2048, ("f16", "f16"), "stock", False, "room").get("gap_mib") is None,
      "M1: a start with a projector learns nothing (its buffers are not llama's overhead)")
said.clear()
recn = types.SimpleNamespace(ctx={"cache_dir": cache5, "machine": "g3", "build": "b", "engine": "stock", "free_source": "room"}, last_rec=REC)
check(mc.learn_ready_gap(recn, dedicated_mib=ded - 1500) is None and any("below its printed buffers" in x for x in said), f"M2: a reading below the buffers says so ({said[-1:]})")
check("less than the printed buffers" in lr.ready_gap_why(REC, 15000.0, 15000.0), "M2: the free-memory path says the same for a negative gap")
# PC Part 4b (12-25, records n1225win4_fbs4b): a stock start on Windows learned nothing and said nothing; every path without a figure now says one line (rule 8)
said.clear()
recz = types.SimpleNamespace(ctx={"cache_dir": cache5, "machine": "g4", "build": "b", "engine": "stock", "free_source": "room"}, last_rec=None)
check(mc.learn_ready_gap(recz, dedicated_mib=ded) is None and any("buffer sizes were not parsed" in x for x in said), f"4b: a Windows reading with no parsed buffers says so ({said[-1:]})")
said.clear()
check(mc.learn_ready_gap(recz) is None and not said, "4b: the ready-time call without a reading stays quiet (the Windows reading comes next)")
# critic 94ccb03d F2: room_watch_start run for real with a fake watch (no thread, no Windows needed)
def rws(engine="stock", free_before=None, device="AMD Radeon RX 9070 XT", windows=True, watch=None, rec_none=False, cmd=("llama-server", "-m", "x.gguf")):
    said.clear()
    try:
        mc._SAID_ONCE.clear()
    except Exception:
        pass
    c = {"cache_dir": cache5, "machine": "g9", "build": "b", "engine": engine, "free_source": "room", "free_before_raw": free_before}
    r = None if rec_none else types.SimpleNamespace(ctx=c, last_rec=REC)
    out = mc.room_watch_start(r, list(cmd), 1234, {"ready": True, "buf": []}, lambda: True, windows=windows,
                              real_room=({"device": device} if device else {}), cache_dir=cache5, watch=watch, thread=False)
    return out, list(said)
def reads(*vals):
    def w(pid, dev, cache, say_fn, alive, ready, room_mib=None, others_mib=None, on_reading=None):
        for v in vals:
            on_reading(v, 12.0)
    return w
out, ss = rws(device=None)
check(out is None and any("no GPU room watch on this start" in x for x in ss), f"F2: Windows AMD stock start, no watch: one line says the overhead is not learned ({ss[-1:]})")
out, ss = rws(device=None, free_before=9000.0)
check(not ss, f"F1: a card with a free-memory reading (NVIDIA on Windows) learns at ready: no 'no watch' line ({ss})")
out, ss = rws(device=None, engine="plugin")
check(not ss, f"F2: the plugin engine says nothing (it reads plain llama-server's figure by design) ({ss})")
out, ss = rws(device=None, windows=False)
check(out is None and not ss, "F2: Linux: no watch, no line")
out, ss = rws(device=None, rec_none=True)
check(not ss, "F4f: no load recorder (a user placement): nothing is learned and that is by design: no line")
ded9 = sum(REC[k] for k in ("model_mib", "context_mib", "compute_mib")) + 250.0
out, ss = rws(watch=reads(ded9))
check(out and any("first reading after ready" in x for x in ss) and any("this load held 250 MiB" in x for x in ss),
      f"F2: the watch's first reading is said and the overhead learned from it (250 MiB) ({ss})")
out, ss = rws(watch=reads())
check(any("ended before its first reading" in x for x in ss), f"F4b-d: a watch that ends with no reading says so ({ss[-1:]})")
def boom(*a, **k):
    raise RuntimeError("sampler broke")
out, ss = rws(watch=boom)
check(any("the GPU room watch stopped: RuntimeError" in x for x in ss) and not any("ended before" in x for x in ss), f"F4e: a watch that raises says so once ({ss})")
out, ss = rws(watch=reads(ded9), engine="plugin")
check(not any("GPU overhead" in x or "first reading" in x for x in ss), f"F2: a plugin start's watch learns nothing and says nothing about the overhead ({ss})")

# reason-aware lines
check("could not be read after" in lr.ready_gap_why(REC, 15000.0, None) and "no model buffer" in lr.ready_gap_why(dict(REC, model_mib=None), 15000.0, 1000.0)
      and "outside 0..1024" in lr.ready_gap_why(REC, 16000.0, 0.0), "the not-learned line gives the real reason, never 'None MiB'")
# one run enters the buffer window once (finish at ready and again at exit)
cache6 = tempfile.mkdtemp(prefix="lr1690d-")
rr_ = lr.Recorder({"cache_dir": cache6, "machine": "g", "build": "b", "model": "m", "ctx": 65536, "ub": 2048, "kv": ("f16", "f16"), "engine": "stock", "mtp": False})
for ln in ("load_tensors:   Vulkan0 model buffer size =  5000.00 MiB", "llama_kv_cache:    Vulkan0 KV buffer size =   640.00 MiB",
           "sched_reserve:    Vulkan0 compute buffer size =   811.70 MiB", "llama_context: n_ctx = 65536", "main: model loaded"):
    rr_.feed(ln)
rr_.finish(); rr_.finish()
b6 = [v for v in lr._read(cache6)["buffers"].values() if isinstance(v, dict)]
check(b6 and b6[0].get("loads") == 1, f"one run (finish at ready and at exit) counts as one load in the buffer window ({b6[0].get('loads') if b6 else None})")
# a pre-1688 entry is seeded into its own engine's window only
leg = {"compute_mib": 900.0, "context_mib": 1531.2, "at": "old", "engine": "stock"}
pl = lr.keep_largest_buffers_by_engine(leg, {"compute_mib": 520.0, "context_mib": 1531.2, "at": "new"}, "plugin")
check(pl["by_engine"]["plugin"]["compute_mib"] == 520.0, f"a v0.3.10.4 stock entry is not counted as a plugin load ({pl['by_engine']['plugin']['compute_mib']})")
st = lr.keep_largest_buffers_by_engine(leg, {"compute_mib": 520.0, "context_mib": 1531.2, "at": "new"}, "stock")
check(st["compute_mib"] == 900.0, "...but as one load of the stock engine that stored it")
# MOE_CACHE_ROOM_GAP_MIB bounds
for v, want in (("inf", 0.0), ("nan", 0.0), ("99999", 4096.0), ("-5", 0.0), ("300", 300.0)):
    os.environ["MOE_CACHE_ROOM_GAP_MIB"] = v
    check(gguf_plan.room_gap_first_start_mib() == want, f"MOE_CACHE_ROOM_GAP_MIB={v} -> {want} ({gguf_plan.room_gap_first_start_mib()})")
os.environ.pop("MOE_CACHE_ROOM_GAP_MIB")

print(f"ready gap: {len(fails)} failed")
sys.exit(1 if fails else 0)
# ==== end: ready_gap_test ====
# ==== case: pack_verify_joint_test ====
#!/usr/bin/env python3
"""Joint test: `njae pack --hash` output is accepted by the plugin's verify code (tests/pack_verify_joint.cpp replicating NJAE_PACK_VERIFY=1), a corrupted payload is refused.
   python3 tests/pack_verify_joint_test.py   (needs g++; skips with a message when it is missing and CI is unset)"""
import os, shutil, struct, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "bin"))
from pack_test import make_gguf          # noqa: E402
import moe_cache_pack as mp              # noqa: E402

fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def flip_byte(path, off):
    with open(path, "r+b") as f:
        f.seek(off)
        b = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([b[0] ^ 1]))


d = tempfile.mkdtemp(prefix="pack-verify-joint-")
cpp = os.path.join(HERE, "pack_verify_joint.cpp")
exe = os.path.join(d, "pack_verify_joint")
gpp = shutil.which("g++")
if not gpp:
    msg = "g++ not found: skipping pack_verify_joint_test (install g++ to run it)"
    print(msg)
    sys.exit(1 if os.environ.get("CI") else 0)

r = subprocess.run([gpp, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-Isrc", cpp, "-o", exe],
                   cwd=ROOT, capture_output=True, text=True)
check(r.returncode == 0, f"the helper compiles clean with -Wall -Wextra -Werror ({r.stderr[-200:] if r.returncode else 'ok'})")


def helper(pack):
    return subprocess.run([exe, pack], capture_output=True, text=True, timeout=120)


def pack_for(name, *args):
    m = os.path.join(d, name + ".gguf")
    make_gguf(m)
    check(mp.pack_main([m, *args]) == 0, f"{name}: pack_main {list(args) or ''} ok")
    return m.replace(".gguf", ".njaepack"), m


# a good --hash pack is accepted: exit 0, "ok: 3 layers"
pack, _ = pack_for("good", "--hash")
r = helper(pack)
check(r.returncode == 0 and "ok: 3 layers" in r.stdout, f"intact --hash pack: exit 0 and 'ok: 3 layers' (exit {r.returncode}, out {r.stdout.strip()!r})")

# one flipped byte in the last layer's payload -> exit 3 naming that layer (same trick as pack_test.test_hash_catches_a_flipped_byte)
pack_last, m_last = pack_for("last", "--hash")
flip_byte(pack_last, os.path.getsize(pack_last) - 4096 + 3)
files, layers = mp.plan(m_last)
last = max(layers)
r = helper(pack_last)
check(r.returncode == 3 and f"REFUSED: layer {last}:" in r.stdout,
      f"corrupt last layer: exit 3 naming layer {last} (exit {r.returncode}, out {r.stdout.strip()!r})")

# one flipped byte in layer 0's payload of a fresh pack -> exit 3 naming layer 0
pack_l0, m_l0 = pack_for("l0", "--hash")
lay, _ = mp.layout(mp.plan(m_l0)[1], mp.round_up(256 + 512 * len(mp.plan(m_l0)[1])))
flip_byte(pack_l0, lay[0][0] + 3)
r = helper(pack_l0)
check(r.returncode == 3 and "REFUSED: layer 0:" in r.stdout,
      f"corrupt layer 0: exit 3 naming layer 0 (exit {r.returncode}, out {r.stdout.strip()!r})")

# a pack made without --hash has no payload hash -> exit 2
pack_nh, _ = pack_for("nohash")
r = helper(pack_nh)
check(r.returncode == 2 and "REFUSED: no payload hash" in r.stdout,
      f"pack without --hash: exit 2 (exit {r.returncode}, out {r.stdout.strip()!r})")

# a --hash pack whose header hash-flag bytes 28..31 are zeroed -> exit 2
pack_fz, _ = pack_for("flagzero", "--hash")
with open(pack_fz, "r+b") as f:
    f.seek(28)
    f.write(b"\0\0\0\0")
check(struct.unpack_from("<I", open(pack_fz, "rb").read(32), 28)[0] == 0, "flagzero: header bytes 28..31 are zero")
r = helper(pack_fz)
check(r.returncode == 2 and "REFUSED: no payload hash" in r.stdout,
      f"zeroed hash flag: exit 2 (exit {r.returncode}, out {r.stdout.strip()!r})")

import shutil; shutil.rmtree(d, ignore_errors=True)
# TEST-1296: the plugin runs the SAME record loop as this test's helper (mcpack::verify_records); a private copy in the plugin would let them drift
check("mcpack::verify_records(" in open(os.path.join(ROOT, "src", "mc_state_pack.inl")).read(), "the plugin's NJAE_PACK_VERIFY branch calls mcpack::verify_records")
print(f"pack_verify_joint_test: {len(fails)} failed")
sys.exit(1 if fails else 0)

# the record offsets verify_records reads must be the ones the plugin's layer-table parser reads (layer 0, n_expert 4, CRC 12, base 16, stride 24)
_inl = open(os.path.join(ROOT, "src", "mc_state_pack.inl")).read()
_h = open(os.path.join(ROOT, "src", "mc_pack_check.h")).read()
check("rd64(b, 16)" in _inl and "rd64(b, 24)" in _inl and "memcpy(&n_exp, b + 4, 4)" in _inl, "the layer-table parser reads base at 16, stride at 24, n_expert at 4")
check("b + 12" in _h and "memcpy(&base, b + 16, 8)" in _h and "memcpy(&stride, b + 24, 8)" in _h and "memcpy(&n_exp, b + 4, 4)" in _h, "verify_records reads the same offsets")
# ==== end: pack_verify_joint_test ====
# ==== case: bench_bugs_1642_test ====
#!/usr/bin/env python3
"""bench_bugs_1642_test (TOOLS-1642): the bench-report, record and check bugs an outside tester found on Windows 10 + an NVIDIA 8 GB laptop (v0.3.10.2, 2026-12-21).
One block per item from the outside tester's 2026-12-21 findings (kept outside this repository). No model, no server, no GPU, no Windows: the Windows parts are pure
functions driven with the tester's own strings. Same file on Linux and Windows CI."""
import contextlib, io, os, sys, tempfile
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
import moe_cache_bench as mb  # noqa: E402
import moe_cache_record as rr  # noqa: E402
import moe_cache_ui as ui  # noqa: E402
import gguf_plan as gp  # noqa: E402

FAILS = []
GIB = 2 ** 30


def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c:
        FAILS.append(w)


# ---- item 1: the record names the plugin DLL the plan loads, not the newest DLL by date
d = tempfile.mkdtemp(prefix="bench bugs 1642 ")
api4 = os.path.join(d, "ggml-moe-cache-api4.dll")
api2 = os.path.join(d, "ggml-moe-cache-api2.dll")
for p_ in (api4, api2):
    open(p_, "wb").write(b"x")
os.utime(api4, (1, 1)); os.utime(api2, (2_000_000_000, 2_000_000_000))        # api2 is the NEWER file
line = f'$env:GGML_BACKEND_PATH="{api4}"; $env:MOE_CACHE_SIZE_GIB="auto"; & C:\\x\\llama-server.exe -m x.gguf -c 8192'
check(mb.plan_plugin_lib(line) == api4, "item 1: the plan's GGML_BACKEND_PATH (a path with spaces, PowerShell quotes) is the DLL the record names, not the newer api2 file")
d2 = tempfile.mkdtemp(prefix="bb1642-")
so = os.path.join(d2, "libggml-moe-cache.so")
open(so, "wb").write(b"x")
if os.name != "nt":      # a Linux list syntax (colon separated)
    check(mb.plan_plugin_lib(f"env LD_PRELOAD=/other.so:{so} llama-server -m x") == so, "item 1: LD_PRELOAD (a list) works the same on Linux")
check(mb.plan_plugin_lib("llama-server -m x") is None, "item 1: no plugin in the plan: None (the record keeps its own search)")

# ---- item 2: the server process under the launcher at any depth (a venv python.exe redirector adds a level)
procs = [(10, 1, "python.exe"), (11, 10, "python.exe"), (12, 11, "llama-server.exe"), (20, 10, "conhost.exe"), (30, 1, "llama-server.exe")]
check(ui.pick_descendant(procs, 10) == 12, "item 2: launcher -> python redirector -> python -> llama-server: found at depth 2 (a direct-child match gave None)")
check(ui.pick_descendant([(10, 1, "python.exe"), (12, 10, "Llama-Server.exe")], 10) == 12, "item 2: a direct child still found, any letter case")
check(ui.pick_descendant(procs, 20) is None and ui.pick_descendant([], 10) is None, "item 2: none below the pid: None (not a server elsewhere in the table)")
check(ui.server_running(None) is False and ui.server_running(0) is False, "LAUNCHER-2066: server_running of no pid is False")
if os.name != "nt":
    check(ui.server_running(os.getpid()) is True and ui.win_procs() == [], "LAUNCHER-2066: off Windows server_running is alive(pid), and win_procs() is []")
check(ui.pick_descendant([(10, 11, "python.exe"), (11, 10, "python.exe")], 10) is None, "item 2: a parent-id cycle ends (never loops)")

# ---- item 3: PowerShell env syntax in the plan line
ps = '$env:MOE_CACHE_SIZE_GIB="auto"; $env:LLAMA_NO_MMAP_PREFETCH="1"; $env:MOE_CACHE_RAM_GIB="11.293"; & llama-server.exe -m x.gguf -ngl 99 --n-cpu-moe 35 -c 8192 -ub 2048'
check(rr.env_in_line(ps) == {"MOE_CACHE_SIZE_GIB": "auto", "LLAMA_NO_MMAP_PREFETCH": "1", "MOE_CACHE_RAM_GIB": "11.293"}, f"item 3: record env without quotes or ';' ({rr.env_in_line(ps)})")
check(rr.env_in_line("env MOE_CACHE_SIZE_GIB=auto GGML_VK_X=1 llama-server") == {"MOE_CACHE_SIZE_GIB": "auto", "GGML_VK_X": "1"}, "item 3: the Linux 'env A=1 B=2' form is unchanged")
check("cache size: auto" in mb.plan_summary(ps) and '"' not in mb.plan_summary(ps) and ";" not in mb.plan_summary(ps), f"item 3: the report says 'cache size: auto' ({mb.plan_summary(ps)})")
check("cache 11.293 GiB" in mb.plan_summary(ps.replace('"auto"', '"11.293"')), "item 3: a number is still 'cache N GiB'")

# ---- item 5: the 'Fits in RAM' row is the real comparison, apart from the launcher's pick
ft = mb.fits_text(15.5, 34, "plugin", False)
check(ft.startswith("yes: model 15.5 GB, RAM 34 GB") and "launcher picked moe-cache" in ft, f"item 5: a 15.5 GB model on 34 GB RAM fits although the launcher picked the plugin ({ft})")
check(mb.fits_text(66, 32, "plugin", False).startswith("no:") and "forced" in mb.fits_text(15.5, 34, "stock", True), "item 5: a model over the RAM is 'no'; a forced report says so")
check(mb.fits_text(None, 34, "stock", False).startswith("not known"), "item 5: a missing figure is said, not guessed")

# ---- item 6: the commit bar of `check` follows the detected GPU, no '16 GB GPU' literal
bar8, keep = mc.commit_bar(46.7e9, 8192)
bar0, _ = mc.commit_bar(46.7e9, None)
check(abs(bar8 - (keep + 8192 * 2 ** 20)) < 1 and keep == max(6e9, 0.125 * 46.7e9) and bar0 == keep, f"item 6: bar = GPU memory + the launcher's kept commit ({bar8 / 1e9:.1f} GB for 8 GB, {bar0 / 1e9:.1f} GB without a GPU)")
w8 = mc.commit_bar_words(bar8, keep, 8192)
check("16 GB" not in w8 and "8 GB GPU" in w8, f"item 6: the words name the detected 8 GB card ({w8[:70]})")
src = launcher_src.read_launcher_src()
check("tight for a 16 GB GPU" not in src and "cfree >= 20e9" not in src, "item 6: neither the 16 GB text nor the 20e9 bar is in the launcher")

# ---- item 14.6: the commit limit cross-check against Windows' own counter
tp_ok = '"(PDH-CSV 4.0)","\\\\PC\\Memory\\Commit Limit"\n"12/22/2026 10:00:00.123","49400000000"\n\nThe command completed successfully.\n'
ag, tx = mc.commit_limit_crosscheck(40.9e9, tp_ok)
check(ag is False and "40.9 GB" in tx and "49.4 GB" in tx and "report both numbers" in tx, f"item 14.6: the tester's 40.9 vs 49.4 GB is reported as a difference ({tx[:80]})")
check(mc.commit_limit_crosscheck(49.3e9, tp_ok)[0] is True and mc.commit_limit_crosscheck(49.4e9, "")[0] is None, "item 14.6: equal figures agree; an unreadable counter is None")

# ---- item 7: the MTP head of a dense model is counted
def tensors(names):
    return [(n, 100) for n in names]
saved = (gp.shards, gp.read_tensors)
gp.shards = lambda p: [p]
try:
    gp.read_tensors = lambda p: tensors(["blk.0.attn_q.weight", "blk.1.attn_q.weight", "blk.2.nextn.eh_proj.weight", "blk.2.ffn_up.weight"])
    dense = gp.model_layout("x.gguf")
    gp.read_tensors = lambda p: tensors(["blk.0.ffn_up_exps.weight", "blk.1.ffn_up_exps.weight", "blk.1.nextn.eh_proj.weight"])
    moe = gp.model_layout("x.gguf")
finally:
    gp.shards, gp.read_tensors = saved
check(dense["mtp_head_blocks"] == 1 and dense["mtp_blocks"] == 0, f"item 7: a dense model's head (no experts) is 1 block for display, mtp_blocks (experts) stays 0 ({dense['mtp_head_blocks']}, {dense['mtp_blocks']})")
check(moe["mtp_head_blocks"] == 1 and moe["mtp_blocks"] == 1, "item 7: a MoE head is counted both ways")

# ---- item 11: a dense model gets the RAM warning on the stock path
class M(mc.Machine):
    def __init__(self, avail, total=31.4 * GIB):
        self.avail, self.total = avail, total
    def mem_for_server(self, ram_gb): return self.avail
    def mem_available(self): return self.avail
    def mem_total(self): return self.total

out = io.StringIO()
with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
    r_low = mc.dense_weights_ram_warn(9.0, M(1.0 * GIB), 8192)           # the tester's dense 27B: 1.0 GiB available
    r_ok = mc.dense_weights_ram_warn(9.0, M(20 * GIB), 8192)
    r_none = mc.dense_weights_ram_warn(0, M(1.0 * GIB), 8192)
check(r_low and "warning" in out.getvalue() and "RAM" in out.getvalue(), "item 11: 9 GiB left in RAM with 1 GiB available warns")
check(r_ok is None and r_none is None, "item 11: enough RAM, or nothing left in RAM: silent")

# ---- item 13: the record collects the thread count; the model hash says it is head-only
facts = mb._log_facts(["llama threadpool init, n_threads = 16", "print_info: n_layer = 65", "unrelated line"])["lines"]
check(len(facts) == 2 and any("n_threads" in l for l in facts), "item 13: the server's n_threads line is kept")
st = rr.settings_from("llama-server -m x.gguf -c 8192", log_lines=facts)
check(st["threads"] == 16, f"item 13: threads {st['threads']} from the server log")
mdl = os.path.join(d, "m.gguf")
open(mdl, "wb").write(b"GGUF" + b"\0" * 64)
env = rr.collect_environment(mdl, None, listing="", version_line="", backend="Vulkan", lib=api4, identity={"quant": "Q4"})
check(env["model"]["sha256_full"] == rr.HEAD_ONLY and rr.NR not in env["model"]["sha256_full"], "item 13: sha256_full says 'head 16 MiB only', not 'not recorded'")
check(env["software"]["plugin_file"] == "ggml-moe-cache-api4.dll", "item 1: collect_environment names the lib it is given")

# ---- item 14.1: the path scrubber keeps the flags between two paths
home = os.path.expanduser("~")
cmd = f'& {home}\\llama\\llama-server.exe -m D:\\models\\Qwen3.8-27B.gguf -c 8192 -fa on --jinja --chat-template-file {home}\\AppData\\Local\\Temp\\midsystem-6c38.jinja --min-p 0 -ctk q8_0'
sc = mb.scrubber()(cmd)
check("-c 8192 -fa on --jinja --chat-template-file" in sc and "Qwen3.8-27B.gguf" in sc and "-ctk q8_0" in sc and "midsystem-6c38.jinja" in sc, f"item 14.1: flags between -m and the template path survive ({sc})")
sp = mb.scrubber()(r"D:\Private Stuff\models\x.gguf and C:\Users\Someone Else\y.gguf")
check("Private" not in sp and "Someone" not in sp and "x.gguf" in sp and "y.gguf" in sp, f"item 14.1: a folder with a space is still removed ({sp})")

# ---- item 14.2: -ot patterns count as CPU expert layers
ot = r"-ngl 99 --n-cpu-moe 0 -c 8192 -ot blk\.(0|1|2|3|4|5|6|7|8|9|10|11|12|13|18|19|20|21|22|23)\.ffn_(gate_up|gate|up|down)_exps\.weight=CPU --no-op-offload"
check(rr.ot_cpu_layers(ot) == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 18, 19, 20, 21, 22, 23], "item 14.2: the launcher's -ot form is read (20 layers)")
st = rr.settings_from("llama-server -m x.gguf " + ot, log_lines=["print_info: n_layer          = 44"])
check(st["n_cpu_moe"] == 20 and st["gpu_expert_layers"] == 24, f"item 14.2: 44 layers, 20 experts on the CPU by -ot: {st['gpu_expert_layers']} on the GPU ({st['n_cpu_moe']} on the CPU)")
st2 = rr.settings_from("llama-server -m x.gguf --n-cpu-moe 5 -ot blk\\.(3|4|9)\\.ffn_up_exps\\.weight=CPU", log_lines=["print_info: n_layer = 44"])
check(st2["n_cpu_moe"] == 6, f"item 14.2: --n-cpu-moe 5 (layers 0-4) and -ot 3|4|9 together: 6 layers ({st2['n_cpu_moe']})")
check(rr.ot_cpu_layers("llama-server -m x --n-cpu-moe 3") is None and rr.parse_cmdline("llama-server -m x")["ot_cpu_layers"] is None, "item 14.2: no -ot: None, nothing changes")

# ---- item 14.3: the table shows the tokens the servers counted
check(mb.real_prompt_tokens([{"prompt_tokens": 1741}, {"prompt_tokens": 1741}], 2000) == "1741", "item 14.3: 1741 counted, not the 2000 asked for")
check(mb.real_prompt_tokens([{"prompt_tokens": 1741}, {"prompt_tokens": 1848}], 2000) == "1741 / 1848", "item 14.3: two tokenizers: both numbers")
check(mb.real_prompt_tokens([{"error": "x"}], 2000) == "2000 requested", "item 14.3: no run counted: says 'requested'")

# ---- item 14.4: the auto-tune probe: a slow model is stopped with the real reason, and status 0 is a timeout
why = mc.decode_probe_too_slow(2.05, 512, 150)
check(why and "too slow" in why and "2.0 tok/s" in why.replace("2.1", "2.0") or (why and "tok/s" in why), f"item 14.4: 2 tok/s, 512 tokens, 150 s left: stopped at once ({str(why)[:80]})")
check(mc.decode_probe_too_slow(40.0, 512, 150) is None and mc.decode_probe_too_slow(None, 512, 150) is None, "item 14.4: a fast model, or no pre-check figure: the probe runs")
check("HTTP 0" not in mc.probe_failure_text("decode", 0, 12) and "no answer" in mc.probe_failure_text("decode", 0, 12), "item 14.4: status 0 is worded as no answer in the time left")
check(mc.probe_failure_text("prompt", 500, 12) == "the prompt probe failed (HTTP 500)", "item 14.4: a real HTTP code is still shown")

# ---- item 14.5: the NVIDIA commit warning no longer claims the estimate is only for AMD / Intel
wv = mc.nvidia_commit_warning("3.5 GPU buffers = 5.4 GB", 11.8e9, 40.8e9, True)
wc = mc.nvidia_commit_warning("3.5 GPU buffers = 5.4 GB", 11.8e9, 40.8e9, False)
check("AMD / Intel GPUs)" not in wv and "counts the card's memory" in wv and "not a refusal" in wv, "item 14.5: Vulkan build: says the card IS counted, and that it is a warning")
check("leaves the card's memory out" in wc, "item 14.5: CUDA build: says the card is left out")

# ---- item 14.8 / 14.9: both arms get the same --cache-ram; the notes declare the remaining differences
moe_l = "& x -m a.gguf -ngl 99 --n-cpu-moe 35 -c 8192 -fa on --min-p 0 -ub 2048 -b 2048 --cache-ram 0 --chat-template-file C:/t/m.jinja --jinja"
stk_l = "& x -m a.gguf -ngl 99 --n-cpu-moe 33 -c 8192 -fa on -ub 512 -b 2048 --cache-ram 2048"
check(mb.cache_ram_pin(moe_l, []) == ["--", "--cache-ram", "0"] and mb.cache_ram_pin(moe_l, ["--cache-ram", "5"]) == [] and mb.cache_ram_pin(stk_l.replace(" --cache-ram 2048", ""), []) == [],
      "item 14.8: the njae plan's --cache-ram goes to both arms; the user's own wins; none in the plan: nothing")

# main 12-23 (identity 51172314336 on f5495b66): the pin goes through the launcher's REAL parser, as the plan probe and every arm send it (no model is opened)
import types as _ty
mc_ = mb.mc
_pin = mb.cache_ram_pin(moe_l, [])
for _mode in ("stock", "moe-cache"):
    _a = _ty.SimpleNamespace(llama_server="llama-server", ctx=2048, ram=None, extra=list(_pin))
    _argv = mb.arm_argv("m.gguf", _mode, _a, 8099)
    try:
        _o, _ex, _ = mc_.parse_server(_argv[1:])
        _ok = _ex == ["--cache-ram", "0"] and _o.model == "m.gguf"
    except SystemExit as _e:
        _ok, _ex = False, f"refused: {_e}"
    check(_argv[0] == "server" and _ok, f"the {_mode} arm's command with the --cache-ram pin parses in the launcher and hands --cache-ram 0 to llama-server ({_ex})")
for _ext in (["--stock"] + _pin, list(_pin), ["--exact", "--no-long-prompt"] + _pin):
    try:
        _o, _ex, _ = mc_.parse_server(mb.plan_argv("m.gguf", "llama-server", None, 2048, _ext)[1:])
        _ok = _ex == ["--cache-ram", "0"] and _o.plan_json
    except SystemExit as _e:
        _ok, _ex = False, f"refused: {_e}"
    check(_ok, f"the plan probe {_ext[:-3] or 'default'} with the pin parses in the launcher ({_ex})")
try:
    mc_.parse_server(["m.gguf", "--cache-ram", "0"]); _old_ok = True
except SystemExit:
    _old_ok = False
check(not _old_ok, "the old pin (--cache-ram as a launcher flag) is refused by the launcher's parser: the check above can fail")
note = mb.arm_differences(moe_l, stk_l)
check(len(note) == 1 and "-ub: stock 512, njae 2048" in note[0] and "--min-p: stock default, njae 0" in note[0] and "--cache-ram: stock 2048, njae 0" in note[0]
      and "--n-cpu-moe" not in note[0], f"item 14.9: -ub, --min-p and --cache-ram differences are declared, the engine split is not ({note[0][:90]})")
check(mb.arm_differences(moe_l, moe_l) == [], "item 14.9: equal arms: no note")

# ---- the cache-hit note (item 2): the report says why the counters are empty
src_b = open(os.path.join(HERE, "..", "bin", "moe_cache_bench.py"), encoding="utf-8").read()
check('res["stats_note"]' in src_b and "cache hit rate and logical expert reads are empty" in src_b, "item 2: a run records why its counters are missing and the report prints it")

print("bench-bugs-1642 test: " + ("PASS" if not FAILS else f"FAIL ({len(FAILS)})"))
sys.exit(1 if FAILS else 0)
# ==== end: bench_bugs_1642_test ====
# ==== case: expert_mix_test ====
#!/usr/bin/env python3
"""tools/expert_mix.py on tiny synthetic GGUF files (MODELS-759/760): header listing, the cold-first choice from a usage profile, and a mix whose experts come from
file A or file B. Uses the numpy codec (Q8_0 and Q4_0 inputs, Q8_0 output); when a libggml is given in EXPERT_MIX_LIBGGML the ggml codec is compared with it too.
   python3 tests/expert_mix_test.py"""
import os, struct, sys, tempfile
try:
    import numpy as np
except ImportError:             # the tool needs numpy; CI installs it (quick.yml), a contributor machine without it skips
    if os.environ.get("CI"):
        raise
    print("expert_mix_test: skipped (numpy is not installed)")
    sys.exit(0)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
import expert_mix as em   # noqa: E402
import stitch_gguf as sg  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

N_L, N_E, NE0, NE1 = 2, 4, 64, 8       # 2 layers, 4 experts, each expert slice 8 rows x 64 columns
rng = np.random.default_rng(7)

def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
def kv_str(k, v): return s(k) + struct.pack("<I", 8) + s(v)
def kv_u32(k, v): return s(k) + struct.pack("<II", 4, v)

def q8(x):
    return em.PyCodec().quant(8, x, NE1, NE0)

def q4_0(x):                       # a simple Q4_0 quantiser for the test: d = max-abs/8 as fp16, values 0..15 around 8
    x = x.reshape(-1, 32)
    d = (np.abs(x).max(axis=1) / 8.0).astype(np.float16); dd = d.astype(np.float32)
    q = np.clip(np.rint(x / np.where(dd == 0, 1, dd)[:, None]) + 8, 0, 15).astype(np.uint8)
    out = np.empty((x.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q[:, :16] | (q[:, 16:] << 4)
    return out.tobytes()

def write_gguf(path, ty, quant, values):
    """values[layer][expert] = float32 (NE1 x NE0); tensors: blk.L.ffn_up_exps.weight (type ty) and token_embd.weight (F32)."""
    tens = []
    for L in range(N_L):
        raw = b"".join(quant(values[L][e].reshape(-1)) for e in range(N_E))
        tens.append((f"blk.{L}.ffn_up_exps.weight", [NE0, NE1, N_E], ty, raw))
    emb = np.arange(32, dtype=np.float32)
    tens.append(("token_embd.weight", [32], 0, emb.tobytes()))
    kv = kv_str("general.architecture", "test") + kv_u32("test.block_count", N_L) + kv_u32("test.expert_count", N_E) + kv_u32("general.alignment", 32)
    info, off = b"", 0
    for name, dims, t, raw in tens:
        info += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", t, off)
        off += (len(raw) + 31) // 32 * 32
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tens), 4) + kv + info
    head += b"\0" * (-len(head) % 32)
    with open(path, "wb") as f:
        f.write(head)
        for _, _, _, raw in tens:
            f.write(raw + b"\0" * (-len(raw) % 32))

def read_experts(path):
    g = sg.Gguf(path)
    out = {}
    with open(path, "rb") as f:
        for L in range(N_L):
            t = g.by_name[f"blk.{L}.ffn_up_exps.weight"]
            row = em.PyCodec().row_size(t["type"], NE0)
            for e in range(N_E):
                f.seek(g.data_start + t["offset"] + e * NE1 * row)
                out[(L, e)] = em.PyCodec().dequant(t["type"], f.read(NE1 * row), NE0 * NE1).reshape(NE1, NE0)
    return g, out

tmp = tempfile.mkdtemp(prefix="moe-mix-test-")
valsA = [[rng.normal(0, 1, (NE1, NE0)).astype(np.float32) for _ in range(N_E)] for _ in range(N_L)]
valsB = [[rng.normal(0, 1, (NE1, NE0)).astype(np.float32) for _ in range(N_E)] for _ in range(N_L)]
A, B = os.path.join(tmp, "a.gguf"), os.path.join(tmp, "b.gguf")
write_gguf(A, 8, lambda x: q8(x), valsA)
write_gguf(B, 2, q4_0, valsB)
_, deqA = read_experts(A)
_, deqB = read_experts(B)

# usage: expert (L, e) has count 10*L + e, so the coldest are (0,0), (0,1), (0,2), (0,3), (1,0) ...
usage = os.path.join(tmp, "u.usage")
open(usage, "wb").write(b"XUSE" + struct.pack("<ii", N_L, N_E) + np.array([[10 * L + e for e in range(N_E)] for L in range(N_L)], dtype="<f4").tobytes())
n_l, n_e, u = em.load_usage(usage)
check((n_l, n_e) == (N_L, N_E) and u[1, 2] == 12, "the usage profile is read (layers, experts, counts)")
pick = em.pick_from_b(u, 0.5)
check(pick == {(0, 0), (0, 1), (0, 2), (0, 3)}, f"fraction 0.5 takes the 4 coldest of 8 experts ({sorted(pick)})")
check(em.pick_from_b(u, 0.0) == set() and len(em.pick_from_b(u, 1.0)) == 8 and em.pick_from_b(u, 0.25) == {(0, 0), (0, 1)}, "fractions 0, 1 and 0.25")
ties = em.pick_from_b(np.zeros((N_L, N_E), dtype=np.float32), 0.25)
check(ties == {(0, 0), (0, 1)}, "ties go by (layer, expert), so a run can be repeated")

import contextlib, io
def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = em.main(list(argv))
    return rc, out.getvalue(), err.getvalue()

rc, out, _ = run("types", A, B)
check(rc == 0 and "Q8_0" in out and "Q4_0" in out and "expert tensors with another type in B: 2" in out, "types: both headers listed, 2 expert tensors differ in type")

for f in (0.0, 0.5, 1.0):
    M = os.path.join(tmp, f"mix{int(f * 100)}.gguf")
    rc, out, err = run("mix", "--a", A, "--b", B, "--fraction", str(f), "--usage", usage, "--fine", "q8_0", "--out", M)
    check(rc == 0, f"mix fraction {f}: written ({err.strip()})")
    g, deq = read_experts(M)
    types = {t["type"] for t in g.tensors if t["name"].startswith("blk.")}
    check(types == {8}, f"mix {f}: the expert tensors are Q8_0")
    want_b = em.pick_from_b(u, f)
    exact = all(np.abs(deq[k] - (deqB[k] if k in want_b else deqA[k])).max() < 0.02 * max(np.abs(deqA[k]).max(), np.abs(deqB[k]).max()) for k in deq)
    check(exact, f"mix {f}: every expert equals its source (B for {len(want_b)}, A for {len(deq) - len(want_b)}) within the Q8_0 error")
    emb = np.frombuffer(open(M, "rb").read()[g.data_start + g.by_name["token_embd.weight"]["offset"]:][:128], dtype=np.float32)
    check((emb == np.arange(32, dtype=np.float32)).all(), f"mix {f}: the other tensors are copied byte for byte")
    import json
    man = json.load(open(M + ".mix.json"))
    check(man["experts_from_b"] == len(want_b) and man["experts_from_a"] == 8 - len(want_b), f"mix {f}: the manifest counts {man['experts_from_a']} from A, {man['experts_from_b']} from B")

rc, _, err = run("mix", "--a", A, "--b", B, "--fraction", "0.5", "--usage", usage, "--fine", "q8_0", "--out", os.path.join(tmp, "mix50.gguf"))
check(rc == 2 and "exists" in err, "an existing output is never overwritten")
rc, _, err = run("mix", "--a", A, "--b", B, "--fraction", "0.5", "--usage", usage, "--out", os.path.join(tmp, "q6.gguf"))
check(rc == 0 and {t["type"] for t in sg.Gguf(os.path.join(tmp, "q6.gguf")).tensors if t["name"].startswith("blk.")} == {8}, f"default q6_k: 64-column tensors fall back to Q8_0 ({err.strip()[:60]})")

# A model in two files (NAME-00001-of-00002.gguf, as Hugging Face ships the big ones): the expert tensors in part 1, token_embd in part 2.
# 2026-11-08 the PC mix of Flash-Next read part 1 only (1,223 of 1,224 tensors) and copied split.count = 2 into a one-file output, which llama.cpp refuses.
def kv_u16(k, v): return s(k) + struct.pack("<IH", 2, v)
def split_copy(src, prefix):
    """Rewrite one test file as two parts with split.* metadata; -> path of part 1."""
    g = sg.Gguf(src)
    data = open(src, "rb").read()
    parts = [[t for t in g.tensors if t["name"].startswith("blk.")], [t for t in g.tensors if not t["name"].startswith("blk.")]]
    base = kv_str("general.architecture", "test") + kv_u32("test.block_count", N_L) + kv_u32("test.expert_count", N_E) + kv_u32("general.alignment", 32)
    for no, tens in enumerate(parts):
        kv = base + kv_u16("split.no", no) + kv_u16("split.count", 2) + struct.pack("<Q", len("split.tensors.count")) + b"split.tensors.count" + struct.pack("<Ii", 5, len(g.tensors))
        info, off, blobs = b"", 0, []
        for t in tens:
            raw = data[g.data_start + t["offset"]:][:t["bytes"]]
            info += s(t["name"]) + struct.pack("<I", len(t["dims"])) + b"".join(struct.pack("<Q", d) for d in t["dims"]) + struct.pack("<IQ", t["type"], off)
            off += (len(raw) + 31) // 32 * 32
            blobs.append(raw + b"\0" * (-len(raw) % 32))
        head = b"GGUF" + struct.pack("<IQQ", 3, len(tens), 7) + kv + info
        head += b"\0" * (-len(head) % 32)
        open(f"{prefix}-{no + 1:05d}-of-00002.gguf", "wb").write(head + b"".join(blobs))
    return f"{prefix}-00001-of-00002.gguf"

As, Bs = split_copy(A, os.path.join(tmp, "as")), split_copy(B, os.path.join(tmp, "bs"))
check(len(sg.Gguf(As).tensors) == 2 and em.Model(As).shards[1].path.endswith("-00002-of-00002.gguf") and len(em.Model(As).tensors) == 3, "a two-file model is read as one table (2 + 1 tensors)")
MS = os.path.join(tmp, "mix_split.gguf")
rc, out, err = run("mix", "--a", As, "--b", Bs, "--fraction", "0.5", "--usage", usage, "--fine", "q8_0", "--out", MS)
check(rc == 0, f"mix of two-file models: written ({err.strip()})")
gs, deqs = read_experts(MS)
check(len(gs.tensors) == 3 and "token_embd.weight" in gs.by_name, f"the one-file output holds all 3 tensors, also the one from part 2 ({len(gs.tensors)})")
check(not any(k.startswith("split.") for k, _, _ in gs.kv_spans) and gs.meta.get("general.architecture") == "test", "the output has no split.* metadata (llama.cpp would look for a part 2) and keeps the rest")
want_b = em.pick_from_b(u, 0.5)
check(all(np.abs(deqs[k] - (deqB[k] if k in want_b else deqA[k])).max() < 0.02 * max(np.abs(deqA[k]).max(), np.abs(deqB[k]).max()) for k in deqs), "two-file mix: every expert equals its source")
emb = np.frombuffer(open(MS, "rb").read()[gs.data_start + gs.by_name["token_embd.weight"]["offset"]:][:128], dtype=np.float32)
check((emb == np.arange(32, dtype=np.float32)).all(), "two-file mix: the tensor from part 2 is copied byte for byte")
os.rename(os.path.join(tmp, "as-00002-of-00002.gguf"), os.path.join(tmp, "as-gone.gguf"))
rc, _, err = run("mix", "--a", As, "--b", Bs, "--fraction", "0.5", "--usage", usage, "--fine", "q8_0", "--out", os.path.join(tmp, "x.gguf"))
check(rc == 2 and "missing" in err, "a missing part is refused, nothing written")
rc, _, err = run("mix", "--a", os.path.join(tmp, "bs-00002-of-00002.gguf"), "--b", Bs, "--fraction", "0.5", "--usage", usage, "--fine", "q8_0", "--out", os.path.join(tmp, "y.gguf"))
check(rc == 2 and "first file" in err, "part 2 given as --a is refused")

lib = os.environ.get("EXPERT_MIX_LIBGGML")
if lib and os.path.isfile(lib):          # Q6_K through libggml: 64 columns fall back to Q8_0 for that tensor, threads give the same bytes as one thread
    outs = []
    for th in (1, 3):
        M = os.path.join(tmp, f"q6_t{th}.gguf")
        rc, out, err = run("mix", "--a", A, "--b", B, "--fraction", "0.5", "--usage", usage, "--libggml", lib, "--threads", str(th), "--out", M)
        outs.append(open(M, "rb").read())
        check(rc == 0 and {t["type"] for t in sg.Gguf(M).tensors if t["name"].startswith("blk.")} == {8}, f"q6_k with libggml, {th} thread(s): 64-column tensors fall back to Q8_0 ({err.strip()[:60]})")
    check(outs[0] == outs[1], "one thread and three threads write the same bytes")
if lib and os.path.isfile(lib):
    c = em.GgmlCodec(lib)
    raw = q8(valsA[0][0].reshape(-1))
    check(np.allclose(c.dequant(8, raw, NE0 * NE1), em.PyCodec().dequant(8, raw, NE0 * NE1)), "libggml dequantises Q8_0 like the numpy codec")
    x6 = rng.normal(0, 1, (NE1, 256)).astype(np.float32)
    q6 = c.quant(14, x6, NE1, 256)
    check(len(q6) == c.row_size(14, 256) * NE1 and np.abs(c.dequant(14, q6, NE1 * 256) - x6.reshape(-1)).max() < 0.1, "libggml writes Q6_K and reads it back within its error")
else:
    print("  skip libggml checks (set EXPERT_MIX_LIBGGML to a libggml-base.so)")

import shutil; shutil.rmtree(tmp, ignore_errors=True)
print("FAILED: " + "; ".join(fails) if fails else "expert_mix_test: all passed")
sys.exit(1 if fails else 0)
# ==== end: expert_mix_test ====
# ==== case: bench_key_lookup_test ====
#!/usr/bin/env python3
"""TOOLS-1779: a bench whose API-key lookup fails must say so and stop (it used to send requests with no key: a silent 401 against an --agent server, PC 12-26 item 060).
   python3 tests/bench_key_lookup_test.py"""
import os, sys, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools")); sys.path.insert(0, os.path.join(HERE, "bin"))
import conversation_bench as cb  # noqa: E402
import agent_bench as ab  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def exits(fn, *a):
    try:
        fn(*a)
    except SystemExit as e:
        return str(e.code)
    return None

check(cb._key("http://127.0.0.1:1", "given") == "given", "a given key is used as it is")
real = ab._key_for
ab._key_for = lambda url: (_ for _ in ()).throw(ImportError("No module named moe_cache"))
m = exits(cb._key, "http://127.0.0.1:1", "")
check(m is not None and "ImportError" in m and "--api-key" in m and "above" not in m and "any text works" in m, "conversation_bench._key: a failed lookup stops with the exception and --api-key (got %r)" % m)
ab._key_for = lambda url: "k-from-launcher"
check(cb._key("http://127.0.0.1:1", "") == "k-from-launcher", "conversation_bench._key: a working lookup still returns the key")
ab._key_for = real
saved = sys.modules.pop("moe_cache", None)
fake = types.ModuleType("moe_cache")
def boom(url): raise RuntimeError("record file unreadable")
fake.launcher_owns = boom
sys.modules["moe_cache"] = fake
m = exits(ab._key_for, "http://127.0.0.1:1")
check(m is not None and "RuntimeError" in m and "--api-key" in m, "agent_bench._key_for: launcher_owns failing stops with the exception (got %r)" % m)
fake.launcher_owns = lambda url: False
check(ab._key_for("http://127.0.0.1:1") == "", "agent_bench._key_for: a server the launcher does not own gets no key, no stop")
# F1: a launcher-owned server that does not answer the key check, or has no stored key: one line says no key was sent
import io, contextlib, socket
fake.launcher_owns = lambda url: True
s0 = socket.socket(); s0.bind(("127.0.0.1", 0)); dead = s0.getsockname()[1]      # bound and never listening, kept open during the check: the OS refuses the connection and no other program can take the port
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    k = ab._key_for(f"http://127.0.0.1:{dead}")
s0.close()
check(k == "" and "no API key is sent" in buf.getvalue() and "did not answer" in buf.getvalue(), "agent_bench._key_for: an owned server that does not answer says no key was sent (got %r)" % buf.getvalue())
if saved is not None:
    sys.modules["moe_cache"] = saved
# TOOLS-2027: the replay starts a small pool (as many workers as requests overlapped in the recording), not one thread per request, and says what it waited
import contextlib, io, http.server, json as _json, tempfile, threading as _th, time
class _H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"{}")
    def log_message(self, *a_):
        pass
_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H); _srv.daemon_threads = True
_th.Thread(target=_srv.serve_forever, daemon=True).start()
_reqs = [{"method": "GET", "path": "/x", "t_start": float(i), "t_end": i + 0.5} for i in range(60)]
_reqs += [{"method": "GET", "path": "/x", "t_start": 60.0, "t_end": 62.0}, {"method": "GET", "path": "/x", "t_start": 61.0, "t_end": 63.0}]      # two that overlap
_sf = os.path.join(tempfile.mkdtemp(), "s.json")
with open(_sf, "w", encoding="utf-8") as _f:
    _json.dump({"name": "t", "requests": _reqs}, _f)
check(ab._peak_overlap(_reqs) == 2 and ab._peak_overlap([]) == 1, "agent_bench: the worker pool is as big as the recorded overlap (2 here, 1 for none)")
class _CountThread(_th.Thread):
    made = 0
    def __init__(self, *a_, **k_):
        _CountThread.made += 1; super().__init__(*a_, **k_)
_real_threading = ab.threading
ab.threading = types.SimpleNamespace(**{k_: getattr(_real_threading, k_) for k_ in dir(_real_threading) if not k_.startswith("__")}); ab.threading.Thread = _CountThread
_out = os.path.join(os.path.dirname(_sf), "o.json")
_ns = types.SimpleNamespace(session=_sf, url=f"http://127.0.0.1:{_srv.server_address[1]}", wait_health=0, api_key="k", all_requests=True, gap_scale=0.0, timeout=10,
                            label="", json=_out, model="", no_cap=False)
try:
    with contextlib.redirect_stdout(io.StringIO()) as _buf:
        _rc = ab.replay(_ns)
finally:
    ab.threading = _real_threading
_o = _json.load(open(_out, encoding="utf-8"))
check(_rc == 0 and _CountThread.made == 3 and len(_o["rows"]) == 62, f"agent_bench: 62 requests (60 in a row + 2 overlapping) replayed by {_CountThread.made} threads (2 workers for the recorded overlap, 1 grower, no worker added), not 62 (rc {_rc})")
check(_o["summary"]["pauses_s"] == 0 and _o["summary"]["pauses_recorded_s"] > 0 and _o["summary"]["gap_scale"] == 0.0 and _o["summary"]["idle_s"] >= 0,
      f"agent_bench: at gap scale 0 the summary says it waited 0 s of the recorded {_o['summary']['pauses_recorded_s']} s, and gives the idle time")
# a pool too small for the server (the recording overlapped 2, the pool starts with 1): a worker is added when a request is due and none is free, so nothing starts late
_slow = [{"method": "GET", "path": "/slow", "t_start": 0.0, "t_end": 0.6}, {"method": "GET", "path": "/x", "t_start": 0.1, "t_end": 0.2}]
_sf2 = os.path.join(os.path.dirname(_sf), "s2.json")
with open(_sf2, "w", encoding="utf-8") as _f:
    _json.dump({"name": "t2", "requests": _slow}, _f)
class _H2(_H):
    def do_GET(self):
        if self.path == "/slow":
            time.sleep(0.8)          # slower than the recorded 0.6 s: the first request is still running when the second is due
        super().do_GET()
_srv2 = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H2); _srv2.daemon_threads = True
_th.Thread(target=_srv2.serve_forever, daemon=True).start()
_real_peak = ab._peak_overlap
_CountThread.made = 0
ab.threading = types.SimpleNamespace(**{k_: getattr(_real_threading, k_) for k_ in dir(_real_threading) if not k_.startswith("__")}); ab.threading.Thread = _CountThread
ab._peak_overlap = lambda r_: 1
_out2 = os.path.join(os.path.dirname(_sf), "o2.json")
_ns2 = types.SimpleNamespace(session=_sf2, url=f"http://127.0.0.1:{_srv2.server_address[1]}", wait_health=0, api_key="k", all_requests=True, gap_scale=1.0, timeout=10,
                             label="", json=_out2, model="", no_cap=False)
try:
    with contextlib.redirect_stdout(io.StringIO()):
        _rc2 = ab.replay(_ns2)
finally:
    ab._peak_overlap = _real_peak
    ab.threading = _real_threading
_o2 = _json.load(open(_out2, encoding="utf-8"))
check(_rc2 == 0 and _o2["summary"]["late_count"] == 0 and _o2["rows"][1]["at"] < 0.3 and _CountThread.made == 3, f"agent_bench: a pool that starts too small grows, the second request starts on time ({_o2['rows'][1]['at']} s, late {_o2['summary']['late_count']}, threads {_CountThread.made} (1 worker, 1 added, 1 grower), rc {_rc2}, errors {[r_.get('error') or r_.get('status') for r_ in _o2['rows']]})")
print("bench key lookup test: " + ("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
# ==== end: bench_key_lookup_test ====
# ==== case: bench_orphan_test ====
#!/usr/bin/env python3
"""bench-report starts `njae server` for every run. When the control page cancels "Share my numbers" it sends SIGTERM to bench-report alone
(Python dies without running its finally), so on Linux each server it started must carry the parent-death signal (SERVER-1465: set by _own_group_child, which also gives it its own session), or the launcher and llama-server stay
running on the benchmark port. Fake process, no server.
   python3 tests/bench_orphan_test.py"""
import io, os, sys, types
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bin"))
import moe_cache_bench as mb  # noqa: E402

seen = []
class FakeProc:
    def __init__(self, cmd, **kw):
        seen.append(kw)
        self.stdout = io.BytesIO(b"")
        self.pid = 0
    def poll(self): return 1
    def wait(self, timeout=None): return 1
    def terminate(self): pass
    def kill(self): pass
mb.subprocess.Popen = FakeProc
mb.mc.healthy = lambda port, key=None: False
mb.mc.port_busy = lambda port: False
a = types.SimpleNamespace(llama_server="x", ctx=2048, ram=None, extra=[], load_timeout=5, prompt_tokens=100, tokens=8, scenario="chat")
res = mb.run_one("m.gguf", "stock", a, 9)
# SERVER-1465: the bench's servers now start through _own_group_child (own session + PR_SET_PDEATHSIG); check the hook and that it really sets both
fails = 0
linux = sys.platform.startswith("linux")
ok = bool(seen) and (not linux or seen[0].get("preexec_fn") == mb.mc._own_group_child)
print(("  ok   " if ok else "  FAIL ") + "the server bench-report starts gets the launcher's child hook (_own_group_child on Linux)")
fails += not ok
if linux:
    calls = []
    real_setsid, real_prctl = mb.mc.os.setsid, mb.mc._PRCTL
    mb.mc.os.setsid = lambda: calls.append("setsid")
    mb.mc._PRCTL = lambda opt, sig: calls.append(("prctl", opt, sig))
    try:
        mb.mc._own_group_child()          # run in this process with both calls faked (the real ones would detach the test)
    finally:
        mb.mc.os.setsid, mb.mc._PRCTL = real_setsid, real_prctl
    ok = calls == ["setsid", ("prctl", 1, mb.mc.signal.SIGTERM)]
    print(("  ok   " if ok else "  FAIL ") + "that hook puts it in its own session and sets the parent-death signal (prctl PR_SET_PDEATHSIG, SIGTERM): " + repr(calls))
    fails += not ok
sys.exit(1 if fails else 0)
# ==== end: bench_orphan_test ====
# ==== case: depth_facts_test ====
#!/usr/bin/env python3
"""DENSE-DEPTHQ: tools/depth_facts.py without a server: the document is deterministic per seed, sized to the target, every answer is in it exactly where the
question says, look-alike names differ, corrections come after the entry they replace, and parse / score / compare follow the written bar.
   python3 tests/depth_facts_test.py"""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
import depth_facts as D            # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

t1, q1 = D.make(1, 20000); t1b, q1b = D.make(1, 20000); t2, q2 = D.make(2, 20000)
check(t1 == t1b and q1 == q1b and t1 != t2, "the document is the same for a seed and differs between seeds")
check(abs(len(t1) // 4 - 20000) <= 400, f"sized to the target within 2 % ({len(t1) // 4} of 20000 estimated tokens)")
check(len(q1) == 24 and [q["kind"] for q in q1].count("direct") == 12 and [q["kind"] for q in q1].count("corrected") == 6, "24 questions: 12 direct, 6 corrected, 6 reverse")
for q in q1:
    if q["kind"] == "direct":
        who = q["q"].split("assigned to ")[1].rstrip("?")
        ok = f"vault code assigned to {who} is {q['answer']}." in t1
    elif q["kind"] == "corrected":
        who = q["q"].split("vault code of ")[1].rstrip("?")
        ok = t1.index(f"vault code of {who} was changed to {q['answer']}") > t1.index(f"vault code assigned to {who} is")
    else:
        code = q["q"].split("vault code ")[1].split("?")[0]
        ok = f"vault code assigned to {q['answer']} is {code}." in t1
    if not ok:
        check(False, f"answer present and ordered: {q}")
check(not fails, "every answer is in the document (corrections after the entry they replace)")
names = [l.split("assigned to ")[1].split(" is ")[0] for l in t1.splitlines() if "vault code assigned to" in l]
check(len(names) == len(set(names)), f"no two registry entries share a name ({len(names)} entries, look-alikes included)")
txt = "Q1: 123456\nQ2: wrong\n**Q3**: Kalomi Neru\nQ1: " + q1[0]["answer"]
ans = D.parse(txt, 24)
check(ans.get(1) == q1[0]["answer"] and ans.get(3) == "Kalomi Neru" and 4 not in ans, "parse: Q<n> lines, bold numbers, the last line for a number wins")
sc = D.score(q1, {1: q1[0]["answer"], 2: "000000"})
check(sc[0] is True and sc[1] is False and sc[2] is None, "score: right / wrong / missing")
rev = next(i for i, q in enumerate(q1) if q["kind"] == "reverse")
check(D.score(q1, {rev + 1: q1[rev]["answer"].upper()})[rev] is True, "score: a reverse answer matches the name case-blind")
def run(label, correct, missing=0, loop=False, qs=q1):
    sc_ = [True] * correct + [False] * (24 - correct - missing) + [None] * missing
    return {"label": label, "gen": D.GEN, "tokens": 65536, "questions": 24, "model": "m.gguf", "build": "b1", "n_ctx": 70000,
            "seeds": [{"seed": 1, "questions": qs, "score": sc_, "correct": correct, "missing": missing, "loop": loop, "answers": {}, "prompt_sha256": "p1"}]}
ref = run("q8_0", 22)
_, v = D.compare(ref, [run("a", 21), run("b", 20), run("c", 22, loop=True), run("d", 22, missing=1), run("e", 23, qs=q2)])
check(v == {"a": "PASS", "b": "FAIL", "c": "FAIL", "d": "FAIL", "e": "FAIL"}, f"compare: the bar (>= ref - 1, no loop, no extra missing, same questions) ({v})")
# critic 7d636f2a high 3: mismatched runs are refused, empty answers never pass, a weak reference never gives PASS
def run2(label, correct, missing=0, **kw):
    r = run(label, correct, missing); r.update(dict({"gen": D.GEN, "tokens": 65536, "questions": 24, "model": "m.gguf", "build": "b1", "n_ctx": 70000}, **kw)); return r
ref2 = run2("q8_0", 22)
_, v = D.compare(ref2, [run2("same", 22), run2("depth", 22, tokens=8192), run2("model", 22, model="other.gguf"), run2("build", 22, build="b2"), run2("gen", 22, gen=1)])
check(v == {"same": "PASS", "depth": "MISMATCH", "model": "MISMATCH", "build": "MISMATCH", "gen": "MISMATCH"}, f"compare: another depth, model, build or generator is refused ({v})")
empty_ref, empty_arm = run2("q8_0", 0, missing=24), run2("empty", 0, missing=24)
lines, v = D.compare(empty_ref, [empty_arm])
check(v == {"empty": "FAIL"} and any("WEAK REFERENCE" in x for x in lines) and "same answer as ref 0/24" in lines[-1], f"compare: two empty answer sets FAIL, never agree ({v})")
_, v = D.compare(run2("q8_0", 10), [run2("a", 10)])
check(v == {"a": "WEAK"}, f"compare: a reference under half right gives WEAK, not PASS ({v})")
r1, r2 = run2("q8_0", 22), run2("a", 22)
r1["seeds"][0]["prompt_tokens"], r2["seeds"][0]["prompt_tokens"] = 65000, 33000
_, v = D.compare(r1, [r2])
check(v == {"a": "MISMATCH"}, f"compare: a seed with another prompt size is MISMATCH, as documented ({v})")
# critic b16e4ae9: identity fields that are missing or empty never compare equal; the rendered prompt is compared; the parser stays on its line
_, v = D.compare(run2("q8_0", 22, build=""), [run2("a", 22, build="")])
check(v == {"a": "MISMATCH"}, f"compare: an empty build in both runs is MISMATCH (not recorded), not equal ({v})")
_, v = D.compare(run2("q8_0", 22, model=None), [run2("a", 22, model=None)])
check(v == {"a": "MISMATCH"}, f"compare: a model recorded in neither run is MISMATCH ({v})")
r1, r2 = run2("q8_0", 22), run2("a", 22); r2["seeds"][0]["prompt_sha256"] = "p2"
_, v = D.compare(r1, [r2])
check(v == {"a": "MISMATCH"}, f"compare: another rendered prompt is MISMATCH ({v})")
pa = D.parse("Q1:\nQ2: 123\nQ3: ...\nQ4: 456", 24)
check(pa == {2: "123", 4: "456"}, f"parse: an empty Q1 does not swallow the Q2 line, and a punctuation-only Q3 is no answer ({pa})")
e1, e2 = run2("q8_0", 22), run2("a", 22)
e1["seeds"][0]["answers"], e2["seeds"][0]["answers"] = {"1": ""}, {"1": ""}
lines, _ = D.compare(e1, [e2])
check("same answer as ref 0/24" in lines[-1], f"compare: two empty answers never agree ({lines[-1][:80]})")
import json as _j, tempfile as _tf, contextlib as _cl, io as _io
with _tf.TemporaryDirectory() as _d:
    fr, fa, fb = (os.path.join(_d, x) for x in ("r.json", "a.json", "b.json"))
    _j.dump(run2("q8_0", 22), open(fr, "w")); _j.dump(run2("a", 22), open(fa, "w")); _j.dump(run2("b", 15), open(fb, "w"))
    codes = []
    for arms in ([fa], [fa, fb]):
        sys.argv = ["depth_facts.py", "compare", fr] + arms
        with _cl.redirect_stdout(_io.StringIO()):
            codes.append(D.main())
    check(codes == [0, 1], f"compare CLI: exit 0 only when every arm passes ({codes})")
    # critic c355c01f high 2: two arms with one label: refused (a later PASS hid the earlier FAIL)
    fa2 = os.path.join(_d, "a2.json"); _j.dump(run2("a", 15), open(fa2, "w"))
    sys.argv = ["depth_facts.py", "compare", fr, fa2, fa]
    out = _io.StringIO()
    with _cl.redirect_stdout(out):
        dcode = D.main()
    check(dcode == 2 and "same label" in out.getvalue(), f"compare CLI: two arms named 'a' (15/24 then 22/24) are refused, exit {dcode}")
pz = D.parse("Q1: ___\nQ2: 123\nQ2: ...", 24)
check(pz == {}, f"parse: underscores only is no answer, and a later empty Q2 line wins over the earlier 123 (critic c355c01f low) ({pz})")
# critic 7d636f2a med 4: questions across the whole document
for seed in (1, 2, 3):
    _, qs = D.make(seed, 20000)
    deep = max(q["depth"] for q in qs); shallow = min(q["depth"] for q in qs)
    kinds_deep = {q["kind"] for q in qs if q["depth"] > 0.66}
    check(deep > 0.9 and shallow < 0.1 and kinds_deep == {"direct", "corrected", "reverse"},
          f"seed {seed}: questions from {shallow:.2f} to {deep:.2f} of the document, every kind in the last third ({sorted(kinds_deep)})")
print("depth facts checks", "FAILED: %d" % len(fails) if fails else "passed")
sys.exit(1 if fails else 0)
# ==== end: depth_facts_test ====
# ==== case: hard_tasks_test ====
#!/usr/bin/env python3
"""MODELS-1141: tools/hard_tasks_run.py against a fake llama-server: right answers pass, wrong / missing answers fail, thinking tokens are counted up to </think>, a looping answer is flagged,
the cap is sent (and not sent when 0), a stop=limit answer counts as a cap hit; tools/hard_tasks.json is well formed (27 tasks, unique ids, every check kind known).
   python3 tests/hard_tasks_test.py"""
import http.server, json, os, subprocess, sys, tempfile, threading

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS = json.load(open(os.path.join(HERE, "tools", "hard_tasks.json"), encoding="utf-8"))
fails = 0


def chk(name, cond):
    global fails
    print(("  ok   " if cond else "  FAIL ") + name)
    fails += 0 if cond else 1


BY_PROMPT = {t["prompt"]: t for t in TASKS}
SEEN = []


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, obj):
        b = json.dumps(obj).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self): self.send({"model_path": "fake.gguf", "build_info": "fake"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/apply-template": return self.send({"prompt": body["messages"][0]["content"]})
        if self.path == "/tokenize": return self.send({"tokens": list(range(len(body["content"].split())))})
        SEEN.append(body["n_predict"]); t = BY_PROMPT[body["prompt"]]; i = TASKS.index(t); ans = t["check"]["answer"]
        if i == 0: text, toks, stop = "word " * 40 + "</think>\n\nANSWER: " + ans, list(range(46)), "eos"                      # right, 40 thinking tokens
        elif i == 1: text, toks, stop = "hmm </think>\n\nANSWER: 000", list(range(5)), "eos"                              # wrong
        elif i == 2: text, toks, stop = "no answer line </think> done", list(range(5)), "eos"                              # no ANSWER line
        elif i == 3: text, toks, stop = "loop " * 50, [1, 2, 3] * 30, "limit"                                              # loops, never leaves thinking, cap hit
        else: text, toks, stop = "ok </think>\n\nANSWER: " + ans, list(range(6)), "eos"
        self.send({"content": text, "tokens": toks, "stop_type": stop})


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{srv.server_port}"; out = os.path.join(tempfile.mkdtemp(), "run.json")
r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "tools", "hard_tasks_run.py"), "run", "--url", url, "--out", out, "--label", "fake", "--cap", "0", "--workers", "3"], capture_output=True, text=True)
chk("the runner exits 0", r.returncode == 0)
items = json.load(open(out))["items"]
chk("one item per task, in order", [x["id"] for x in items] == [t["id"] for t in TASKS])
chk("a right answer passes", items[0]["pass"] and items[4]["pass"] and all(x["pass"] for x in items[4:]))
chk("a wrong answer fails", not items[1]["pass"] and items[1]["answer"] == "000")
chk("no ANSWER line fails with answer None", not items[2]["pass"] and items[2]["answer"] is None)
chk("thinking tokens are counted up to </think>", items[0]["think_tokens"] == 40 and items[1]["think_tokens"] == 1)
chk("a looping answer is flagged and a clean one is not", items[3]["loop"] and not items[0]["loop"])
chk("stop=limit is a cap hit and all its tokens are thinking", items[3]["cap_hit"] and items[3]["think_tokens"] == items[3]["n_tokens"] and not items[0]["cap_hit"])
chk("cap 0 sends n_predict -1", set(SEEN) == {-1})
SEEN.clear()
r2 = subprocess.run([sys.executable, "-I", os.path.join(HERE, "tools", "hard_tasks_run.py"), "run", "--url", url, "--out", out, "--cap", "512", "--only", TASKS[0]["id"]], capture_output=True, text=True)
chk("a cap of 512 is sent as n_predict 512", r2.returncode == 0 and SEEN == [512])
s = subprocess.run([sys.executable, "-I", os.path.join(HERE, "tools", "hard_tasks_run.py"), "summary", out], capture_output=True, text=True)
chk("summary prints pass count and thinking tokens", "1/1 pass" in s.stdout and "thinking tokens" in s.stdout)
sys.path.insert(0, os.path.join(HERE, "tools")); import hard_tasks_run as HR
chk("thinking never closed: a draft ANSWER inside it is no answer; --no-think: the plain text is the answer", HR.final_answer("draft ANSWER: 5") is None and HR.final_answer("x</think>ANSWER: 5") == "5" and HR.final_answer("ANSWER: 5", False) == "5" and HR.think_tokens("", "ANSWER: 5", 9, "", False) == 0)
chk("a summary of a run with no finished items does not crash", "no finished items" in HR.summary_text({"label": "x", "items": [None]}))
ids = [t["id"] for t in TASKS]
chk("the task file: 27 tasks, unique ids, known check kinds, an ANSWER instruction in every prompt", len(TASKS) == 27 and len(set(ids)) == 27 and all(t["check"]["kind"] in ("int", "word", "exact") and "ANSWER:" in t["prompt"] and t["why_hard"] for t in TASKS))
print("hard_tasks_test: " + ("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
# ==== end: hard_tasks_test ====
# ==== case: stage0_records_test ====
#!/usr/bin/env python3
"""Stage 0 of the IQ3_XXS speed plan: the benchmark record fills what the server command line, the server log (stdout and stderr), the model file and the kit
already say, and keeps "not recorded" only where the fact is truly absent. No model, no server, no GPU (a tiny GGUF header is written here).
   python3 tests/stage0_records_test.py"""
import json, os, re, signal, struct, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
sys.path.insert(0, os.path.join(HERE, "tools"))
import moe_cache_record as rr  # noqa: E402
import conversation_bench as cb  # noqa: E402

NR = rr.NR
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

tmp = tempfile.mkdtemp(prefix="stage0-")

# ---- a tiny GGUF: block_count, optional file_type, one expert tensor of a given ggml type
def s_(x):
    b = x.encode(); return struct.pack("<Q", len(b)) + b
def kv_u32(k, v): return s_(k) + struct.pack("<II", 4, v)
def kv_str(k, v): return s_(k) + struct.pack("<I", 8) + s_(v)
def write_gguf(name, block_count, ftype, ggml_type):
    kvs = [kv_str("general.architecture", "qwen3moe"), kv_u32("qwen3moe.block_count", block_count), kv_u32("qwen3moe.expert_count", 8)]
    if ftype is not None:
        kvs.append(kv_u32("general.file_type", ftype))
    t = s_("blk.0.ffn_up_exps.weight") + struct.pack("<I", 3) + struct.pack("<3Q", 128, 4, 8) + struct.pack("<IQ", ggml_type, 0)
    h = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kvs)) + b"".join(kvs) + t
    p = os.path.join(tmp, name)
    with open(p, "wb") as f:
        f.write(h + b"\0" * (4096 + 4096))
    return p

# ---- 1. the server logs of v0.3.7 night 11-06 (llama.cpp b12064 prints almost nothing at the default verbosity)
stock_err = ["0.00.091.602 I srv  llama_server: initializing ...", "0.12.691.866 I cmn          init: llama threadpool init, n_threads = 16",
             "0.14.119.499 I srv    load_model: initializing, n_slots = 4, n_ctx_slot = 65536, kv_unified = 'true'"]
mc_out = ["njae: profile C:\\x.usage loaded (48 layers x 512 experts)", "njae: experts of 42 layers stay on the CPU and are managed by the cache; plugin loaded by path"]
lg = rr.parse_llama_log(stock_err + mc_out)
check(lg["threads"] == 16 and lg["plugin_layers"] == 48 and lg["plugin_cpu_expert_layers"] == 42, f"log: threads 16 from the threadpool line, 48 layers and 42 CPU expert layers from the plugin ({lg['threads']}, {lg['plugin_layers']}, {lg['plugin_cpu_expert_layers']})")
lg2 = rr.parse_llama_log(["njae: IQ3_XXS kernel (for IQ3_XXS expert weights, if the model has any) picked at start: llama.cpp's own 300 ns, the plugin's AVX-VNNI 250 ns per 2048-weight dot (median of 31, alternating): the plugin's is used",
                          "njae: active: load=GGML_BACKEND_PATH cache=on iq3_xxs_kernel=on(executor) multi_col=on(2-8 tokens: IQ3_XXS)"])
check(lg2["plugin_iq3_xxs_kernel"] == "on" and lg2["plugin_iq3_pick_ns"] == {"llama": 300, "plugin": 250}, f"log: the plugin's IQ3_XXS pick is kept (ENGINE-1739 N3): {lg2['plugin_iq3_xxs_kernel']} {lg2['plugin_iq3_pick_ns']}")
check(rr.parse_llama_log(["nothing"])["plugin_iq3_xxs_kernel"] is None, "log: no pick line, no kernel fact (old logs)")
check(rr.parse_llama_log([])["threads"] is None, "an empty log gives no threads")

cmd_stock = r"llama-server -m D:\models\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf -ngl 99 --n-cpu-moe 42 -c 65536 -fa on --load-mode mmap --port 8099 -ub 2048 -b 2048 --cache-ram 2048"
st = rr.settings_from(cmd_stock, env={}, log_lines=stock_err)
check(st["threads"] == 16 and st["fact_sources"]["threads"].startswith("server log"), "threads come from the server log when the command line has no -t")
check(st["kv_type_k"].startswith("f16") and st["kv_type_v"].startswith("f16") and "default" in st["fact_sources"]["kv_type_k"], "no -ctk / -ctv on a real command line: the llama.cpp default f16, and the record says it is the default")
check(st["n_layer"] == NR and st["gpu_expert_layers"] == NR, "stock log without layer facts and no model file here: n_layer and GPU expert layers stay 'not recorded'")
st2 = rr.settings_from(cmd_stock, env={}, log_lines=stock_err + mc_out)
check(st2["n_layer"] == 48 and st2["gpu_expert_layers"] == 6 and st2["fact_sources"]["gpu_expert_layers"].startswith("n_layer - n_cpu_moe"), "with the plugin's layer line: n_layer 48, GPU expert layers 48 - 42 = 6")
g_iq3 = write_gguf("m-iq3.gguf", 48, 23, 18)
st3 = rr.settings_from(cmd_stock, env={}, log_lines=stock_err, model=g_iq3)
check(st3["n_layer"] == 48 and st3["gpu_expert_layers"] == 6 and "GGUF header" in st3["fact_sources"]["n_layer"], "stock arm: n_layer from the model's own GGUF block_count (the log has none)")
# TOOLS-1683: the plugin's "(16 layers x 512 experts)" line counts cached layers; the model's own header (48 blocks) wins when the file is here
mc16 = [l.replace("(48 layers", "(16 layers") for l in mc_out]
st3b = rr.settings_from(cmd_stock, env={}, log_lines=stock_err + mc16, model=g_iq3)
check(st3b["n_layer"] == 48 and st3b["gpu_expert_layers"] == 6 and "GGUF header" in st3b["fact_sources"]["n_layer"], f"TOOLS-1683: a plugin line saying 16 layers does not beat the header's 48 ({st3b['n_layer']}, {st3b['fact_sources']['n_layer']})")
st3c = rr.settings_from(cmd_stock, env={}, log_lines=stock_err + mc16)
check(st3c["n_layer"] == 16 and "may be the cached layers" in st3c["fact_sources"]["n_layer"], "TOOLS-1683: with no model file the plugin line is still used, and its source says it may be the cached layers")
check("may be wrong" in st3c["fact_sources"].get("gpu_expert_layers", "") or st3c["gpu_expert_layers"] == "not recorded", "TOOLS-1683 (critic L1): a gpu_expert_layers computed from the plugin line's n_layer carries its own caveat")
_orig_mm = sys.modules.get("moe_cache_model")
_bad = type(sys)("moe_cache_model")
sys.modules["moe_cache_model"] = _bad      # no identity(): the header read raises AttributeError
st3d = rr.settings_from(cmd_stock, env={}, log_lines=stock_err + mc16, model=g_iq3)
if _orig_mm is not None:
    sys.modules["moe_cache_model"] = _orig_mm
else:
    del sys.modules["moe_cache_model"]
check("GGUF header not read: AttributeError" in st3d["fact_sources"]["n_layer"], "TOOLS-1683 (critic L2): a failed header read says why instead of looking like a missing file")
st4 = rr.settings_from(cmd_stock.replace("-ub 2048", "-ub 2048 -ctk q8_0 -ctv q4_0 -t 8"), env={}, log_lines=stock_err)
check(st4["kv_type_k"] == "q8_0" and st4["kv_type_v"] == "q4_0" and st4["threads"] == 8 and "kv_type_k" not in st4.get("fact_sources", {}), "explicit -ctk / -ctv / -t win over the defaults and the log")
st5 = rr.settings_from("", env={}, log_lines=[])
check(st5["kv_type_k"] == NR and st5["threads"] == NR and st5["n_layer"] == NR, "no command line and no log: everything stays 'not recorded' (nothing guessed)")
check(rr.parse_cmdline(r'llama-server -m "C:\my models\x.gguf" -c 8')["model"] == r"C:\my models\x.gguf", "the -m path is read, also with spaces in quotes")

# ---- 2. model quant for every file, Q2_0 included
check(rr._file_quant(g_iq3) == "IQ3_XXS", "file_type 23 names IQ3_XXS")
g_q2 = write_gguf("m-q2.gguf", 48, None, 42)
check(rr._file_quant(g_q2) == "Q2_0", "a Q2_0 file has no file_type name: the type of its expert tensors names it (Q2_0)")
check(rr._file_quant(os.path.join(tmp, "nope.gguf")) is None, "an unreadable file gives no quant (not recorded)")
env = rr.collect_environment(g_q2, None, listing="", version_line="version: 12064 (51fe42c5d)", backend="Vulkan")
check(env["model"]["quant"] == "Q2_0", f"software/model section: quant {env['model']['quant']}")

# ---- 3. kit commit without git: REVISION, else README_WINDOWS.txt
kit = os.path.join(tmp, "kit"); os.makedirs(kit)
check(rr.git_commit(kit) is None, "a folder with neither git nor a revision file: no commit")
open(os.path.join(kit, "README_WINDOWS.txt"), "w").write("njae v0.3.7 for Windows (x64), built from commit f928d1c. Experimental.\r\n")
check(rr.git_commit(kit) == "f928d1c", "kit README_WINDOWS.txt names the commit it was built from")
open(os.path.join(kit, "REVISION"), "w").write("0123abc\n")
check(rr.git_commit(kit) == "0123abc", "a REVISION file wins over the README line")
env2 = rr.collect_environment(None, None, listing="", version_line="", backend="Vulkan", root=kit)
check(env2["software"]["moe_cache_commit"] == "0123abc", "collect_environment records the kit's commit (root = the kit folder)")
mk = open(os.path.join(HERE, "tools", "make_windows_kit.sh")).read()
check('> "$K/REVISION"' in mk, "make_windows_kit.sh writes the REVISION file into the kit")

# ---- 4. disk reads, stock arm on Windows
check(cb.parse_drive_raw("123456789012\r\n") == 123456789012 and cb.parse_drive_raw("") is None and cb.parse_drive_raw("error") is None, "the drive raw counter text is read (a number or nothing)")
check(cb.model_drive(r"llama-server -m D:\models\x.gguf -c 8") == "D" and cb.model_drive(r'env A=1 llama-server -m "e:/m/x.gguf"') == "E" and cb.model_drive("llama-server -m /m/x.gguf") is None, "the model's drive letter comes from -m")
f = cb.disk_read_facts([], True, 100, 5_000_000_100, 10, 90_000_000_010, "D")
check(f["disk_read_gb"] == 90.0 and "PhysicalDisk" in f["disk_read_source"] and "D:" in f["disk_read_source"] and f["disk_read_process_gb"] == 5.0, "Windows stock arm: the model drive's counter is the disk read, the process counter is kept next to it")
f = cb.disk_read_facts([], True, 100, 5_000_000_100, None, None, "D")
check("disk_read_gb" not in f and f["disk_read_process_gb"] == 5.0 and "lower bound" in f["disk_read_process_source"], "Windows without the drive counter: the process counter, labelled as a lower bound with mmap")
f = cb.disk_read_facts([2.0, 2.0], True, 100, 5_000_000_100, 10, 90_000_000_010, "D")
check(f["logical_expert_gb"] == 4.0 and f["disk_read_gb"] == 90.0, "logical expert bytes stay separate from physical reads")
f = cb.disk_read_facts([], False, 0, 3_000_000_000, None, None, None)
check(f["disk_read_gb"] == 3.0 and "/proc" in f["disk_read_source"], "Linux: /proc/<pid>/io")
check(cb.disk_read_facts([], True, None, None, None, None, "D") == {}, "nothing readable: no field (the record says not recorded)")
b = cb.proc_read_bytes(os.getpid())
check(b is None or b >= 0, "proc_read_bytes reads this process (a non-negative integer, or None where the OS refuses)")
if os.name != "nt":
    check(isinstance(b, int), "Linux: /proc/<pid>/io is readable for our own process")

# ---- 5. the plugin's stats line carries the new counters (source check: the C++ side needs ggml headers and a model to run)
snap = open(os.path.join(HERE, "src", "mc_state_io.inl")).read()
check(all(k in snap for k in ('\\"gpu_up_saved\\":', '\\"ns_ssd_wait\\":', '\\"n_ssd_wait\\":')), "moe-cache-stats prints gpu_up_saved, ns_ssd_wait and n_ssd_wait")
cnt = open(os.path.join(HERE, "src", "mc_state_counters.h")).read()
check("std::atomic<uint64_t>" in cnt and re.search(r"ns_ssd_wait\{0\}", cnt) and re.search(r"n_ssd_wait\{0\}", cnt), "the SSD-wait counters are plain atomics")
be = open(os.path.join(HERE, "src", "mc_backend.inl")).read()
body = be[be.index("static bool wait_experts("):]
body = body[:body.index("\n}\n")]
check("ns_ssd_wait +=" in body and "lock_guard" not in body and "mutex" not in body and "unique_lock" not in body, "wait_experts counts the wait without a lock")
check(body.index("steady_clock::now()") > body.index("if (__atomic_load_n(f"), "the clock is read only after the flag was seen set (a flag already clear costs one atomic load, as before)")



# TOOLS-1683 (critic 3450e722 L2): the real Windows launcher line, `env A=1 ... llama-server -m D:\...` and the PowerShell form, still gives the model path (the header read keys on it)
for _line in (r"env MOE_CACHE_X=1 GGML_Y=2 llama-server.exe -m D:\models\m.gguf -ngl 99 --n-cpu-moe 42 -c 65536",
              r'$env:MOE_CACHE_X="1"; & llama-server.exe -m "D:\my models\m.gguf" -ngl 99 --n-cpu-moe 42'):
    _pm = rr.parse_cmdline(_line)["model"]
    check(_pm is not None and _pm.endswith("m.gguf") and _pm.startswith("D:\\"), f"TOOLS-1683 (critic L2): model path parsed from a Windows command line: {_pm!r}")
print("stage 0 records test: " + ("PASS" if not fails else f"FAIL ({len(fails)})"))
sys.exit(1 if fails else 0)
# ==== end: stage0_records_test ====
# ==== case: cache_line_1653_test ====
#!/usr/bin/env python3
"""ENGINE-1639 / rule 8: with --n-cpu-moe 0 and an -ot placement the launcher must not say "the cache has nothing to manage" (the plugin's own log says cache=on for the
CPU-side expert tensors). The text names the tensors, layers and size, counted PER TENSOR NAME with the same helper as the RAM-for-weights figure (planner/gguf_plan.py
cpu_override_bytes); the old sentence stays only when there is no -ot rule. The size is checked against an INDEPENDENT parser of the GGUF header (tensor offsets) on the
real Inkling-2-Mini file when it is on this machine (skipped otherwise). Model-free part runs everywhere."""
import os, re, struct, sys
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bin"))
import moe_cache as mc
bad = 0
def check(name, ok):
    global bad
    print(("PASS " if ok else "FAIL ") + name)
    bad += (not ok)

cmd = ["llama-server", "-m", "x.gguf", "-ot", r"blk\.(3|4|5)\.ffn_(up|down|gate)_exps\.weight=CPU"]
t = mc.ot_cpu_managed_text(cmd, "/nonexistent.gguf")
check("an unreadable file says so and gives no figure", "could not be read" in t and "GiB" not in t and "nothing to manage" not in t and "the experts placed on the CPU side by -ot are managed by the cache" in t and "your -ot rule" in t)
t_own = mc.ot_cpu_managed_text(cmd, "/nonexistent.gguf", own=True)
check("the launcher's own rule is named as such, not as yours", "the launcher's own -ot rule" in t_own and "your" not in t_own)
src = launcher_src.read_launcher_src()
seg = src[src.index('    elif ncmoe == "0":\n        if any(x in'):][:900]
check("no -ot keeps the old sentence", "the cache has nothing to manage for this model/context" in seg and "ot_cpu_managed_text" in seg)

def header_sizes(path):
    """independent of the launcher: tensor name -> bytes from the gaps between the tensor data offsets"""
    f = open(path, "rb")
    u32 = lambda: struct.unpack("<I", f.read(4))[0]
    u64 = lambda: struct.unpack("<Q", f.read(8))[0]
    def s():
        return f.read(u64()).decode()
    assert f.read(4) == b"GGUF"; u32(); nt = u64(); nkv = u64()
    def val(t):
        if t in (0, 1, 7): f.read(1)
        elif t in (2, 3): f.read(2)
        elif t in (4, 5, 6): f.read(4)
        elif t in (10, 11, 12): f.read(8)
        elif t == 8: s()
        elif t == 9:
            et = u32(); n = u64()
            for _ in range(n): val(et)
    for _ in range(nkv):
        s(); val(u32())
    ts = []
    for _ in range(nt):
        name = s(); nd = u32(); [u64() for _ in range(nd)]; u32(); ts.append((u64(), name))
    ts.sort()
    return {ts[i][1]: (ts[i + 1][0] - ts[i][0]) for i in range(len(ts) - 1)}

MODEL = os.environ.get("INKLING_MINI_GGUF", "/home/ibrum/models/inkling2/Inkling-2-Mini-UD-IQ4_XS.gguf")
if os.path.exists(MODEL):
    sizes = header_sizes(MODEL)
    def indep(layers, types):
        rx = re.compile(r"blk\.(\d+)\.ffn_(%s)_exps\.weight$" % types)
        return sum(v for k, v in sizes.items() if (m := rx.match(k)) and int(m.group(1)) in layers) / 2**30
    cases = [("tester rule (layers 0-13, 18-23, all expert tensor types)", list(range(14)) + list(range(18, 24)), "gate_up|gate|up|down"),
             ("layers 0-19, all types", list(range(20)), "gate_up|gate|up|down"),
             ("layers 0-19, ffn_down_exps ONLY (3.56 GiB really on the CPU, not 10.68)", list(range(20)), "down")]
    for label, layers, types in cases:
        rule = r"blk\.(%s)\.ffn_(%s)_exps\.weight=CPU" % ("|".join(map(str, layers)), types)
        text = mc.ot_cpu_managed_text(["llama-server", "-m", MODEL, "-ot", rule], MODEL)
        m = re.search(r"([0-9.]+) GiB\)", text)
        want = indep(set(layers), types)
        check(f"{label}: line {m.group(1) if m else None} GiB vs header {want:.2f} GiB", bool(m) and abs(float(m.group(1)) - want) < 0.006)
else:
    print("SKIP the real-file check (", MODEL, "not on this machine)")
sys.exit(1 if bad else 0)
# ==== end: cache_line_1653_test ====
# ==== case: bugrows_test ====
#!/usr/bin/env python3
"""bugrows (2026-12-13, R22): tests for the parked rows that turned out to be bugs.
MODELS-731  the picker / control page no longer say "fits in RAM" for a dense file that does not fit the GPU (part of the layers then run on the CPU: measured 16.9 against 35 tok/s)
DECODE-816  closes the launcher half: a dense plan never gets GGML_OP_OFFLOAD_MIN_BATCH=512 (llama.cpp's own 32 stays), so the dense spill rule's -ub 256 still reaches the op offload
DOCS-002    docs/reference/launch_plan.md lists every setting the plan file writes
DOCS-742    the README row for the plugin on models that fit in RAM carries the start-up time
BENCH-1294  benchmarks/README.md documents the resolved_plan column (the chainkit side is tested outside this repository)"""
import os, re, sys, types
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc            # noqa: E402
import moe_cache_pick as pk       # noqa: E402

fails = 0
def check(c, what):
    global fails
    if not c:
        fails += 1; print("FAIL:", what)
    else:
        print("  ok  ", what)
GIB = 1 << 30

# MODELS-731
k, w = pk.dense_fit_words(16.5e9, 30e9, 16 * GIB, kv=1e9)
check(k == "spill" and "not in" in w and "slower" in w and "28.8" in w and "35.0" in w and "forecast" in w, f"16.5 GB dense on a 16 GiB card, 30 GB RAM -> spill, with the measurement: {k}")
check(pk.dense_fit_words(13.5e9, 30e9, 16 * GIB, kv=1e9)[0] == "gpu", "a 13.5 GB file with its KV cache fits the card -> gpu")
check(pk.dense_fit_words(16.5e9, 30e9, None)[0] == "ram" and pk.dense_fit_words(16.5e9, 30e9, 0)[0] == "ram" and pk.dense_fit_words(16.5e9, 30e9, None, vram_free=True)[0] == "ram", "no GPU known (None, or a total of 0 from the picker): fits in RAM, no spill claim")
k0, w0 = pk.dense_fit_words(16.5e9, 30e9, 0, vram_free=True)
check(k0 == "spill" and "no free GPU memory right now" in w0 and "llama.cpp's --fit" in w0 and "few or no layers on the GPU" in w0 and "forecast, not measured" in w0 and "part of the layers" not in w0 and "the plan keeps" not in w0 and "smaller quant" not in w0,
      f"LAUNCHER-1514 N2/C1: a GPU with 0 bytes free (free memory read) -> spill, with its own words (all layers, no 'smaller quant'): {k0}")
# C3: the control page's verdict at 0 bytes free reaches the spill line
import moe_cache_ui as ui_mod
_si = ui_mod.system_info
ui_mod.system_info = lambda *a, **k: {"vram_free": 0}
_out = {"reasons": []}
try:
    ui_mod.dense_verdict(_out, "x.gguf", 16.5e9, 30e9, False, None, 8192, None)
finally:
    ui_mod.system_info = _si
check(_out.get("kind") == "dense" and "no free GPU memory right now: llama.cpp's --fit places the layers" in str(_out.get("verdict")), f"LAUNCHER-1514 C3: dense_verdict with 0 free VRAM says spill ({_out.get('verdict')})")
check(pk.dense_fit_words(30e9, 20e9, 12 * GIB)[0] == "split" and pk.dense_fit_words(60e9, 20e9, 8 * GIB)[0] == "drive", "bigger than RAM: split / drive as before")
ui_src = open(os.path.join(HERE, "bin", "moe_cache_ui.py"), encoding="utf-8").read()
check('elif key == "spill":' in ui_src and 'key in ("spill", "split", "drive")' in ui_src, "the control page's dense verdict has a spill branch and says layers on the CPU are slow")

# DECODE-816 (launcher half)
a = types.SimpleNamespace(stock=True, api_stock=None, loop_min_batch=None)
os.environ.pop("GGML_OP_OFFLOAD_MIN_BATCH", None)
env, _ = mc.stock_env_stage(a, [], True, "7", 20e9, 40e9, "plugin", dense=True)
env_moe, _ = mc.stock_env_stage(a, [], True, "7", 20e9, 40e9, "plugin", dense=False)
check(not any(n == "GGML_OP_OFFLOAD_MIN_BATCH" for n, _ in env) and ("GGML_OP_OFFLOAD_MIN_BATCH", "512") in env_moe, "dense stock plan (CPU layers): no GGML_OP_OFFLOAD_MIN_BATCH, a MoE one gets 512; so llama.cpp's own 32 is below the spill rule's -ub 256")
check(mc.DENSE_SPILL_UB == 256 and mc.DENSE_SPILL_UB > 32 and mc.STOCK_OFFLOAD_MIN_BATCH == 512, "constants: -ub 256 > llama.cpp's op-offload minimum 32; 512 is set only for MoE stock runs with CPU expert layers")

# DOCS-002
import moe_cache_planfile as pf
src = open(os.path.join(HERE, "bin", "moe_cache_planfile.py"), encoding="utf-8").read()
doc = open(os.path.join(HERE, "docs", "reference", "launch_plan.md"), encoding="utf-8").read()
names = sorted(set(re.findall(r'_row\("([a-z_]+)"', src)))
miss = [n for n in names if f"| `{n}` |" not in doc]
check(not miss, f"launch_plan.md lists all {len(names)} settings of the plan file (missing: {miss})")
check(all(f"`{s}`" in doc for s in pf.SOURCES), "launch_plan.md explains every source word")

# DOCS-742
readme = open(os.path.join(HERE, "docs", "reference", "known-issues.md"), encoding="utf-8").read()    # DOCS-1546: the Known issues table moved out of the README
check(re.search(r"Start-up through the launcher is slower.*our test PC.*2026-11-06.*two runs per arm.*21.1 and 22.1 s.*13.9 and 12.8 s", readme) is not None, "known-issues.md: start-up time of the plugin on a model that fits in RAM, with machine, date, runs and both stock values")
import csv
check("resolved_plan" in next(csv.reader(open(os.path.join(HERE, "benchmarks", "reference.csv"), encoding="utf-8"))), "benchmarks/reference.csv has the resolved_plan column")
_refrows = list(csv.DictReader(open(os.path.join(HERE, "benchmarks", "reference.csv"), encoding="utf-8")))
check(_refrows and all(r.get("decode_basis") in ("incl-first", "n-1") for r in _refrows) and "`decode_basis`" in open(os.path.join(HERE, "benchmarks", "README.md"), encoding="utf-8").read(),
      "TEST-1184: every reference.csv row says its decode basis (incl-first or n-1), and benchmarks/README.md documents the column")

# BENCH-1294
bd = open(os.path.join(HERE, "benchmarks", "README.md"), encoding="utf-8").read()
check("`resolved_plan`" in bd and "plan_hash" in bd, "benchmarks/README.md documents resolved_plan next to plan_hash")

# DECODE-817 (long-prompt default excludes dense models)
src = launcher_src.read_launcher_src()
m = re.search(r"a\.long_prompt = a\.lp_explicit or \(ax\.default_on\(\"long-prompt\"\)[^\n]*", src)
check(m is not None and " not dense " in m.group(0), "DECODE-817: the long-prompt default is off for dense models (moe_cache.py, 'not dense' in the long_prompt default line)")

print("bugrows_test:", "ok" if not fails else f"{fails} failure(s)")
sys.exit(1 if fails else 0)
# ==== end: bugrows_test ====
