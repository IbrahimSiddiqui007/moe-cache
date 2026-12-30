#!/usr/bin/env python3
"""bench_flow_test suite (6 cases): each case is a former tests/<name>.py, byte for byte between its markers (tests/suite_loader.py runs one case per interpreter;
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
    return m.replace(".gguf", ".moepack"), m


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
