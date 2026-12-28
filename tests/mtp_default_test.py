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
check(not on and why == "moe-cache: MTP off (--no-mtp)", "--no-mtp: off, said")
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
check(src.count("--no-mtp --no-ngram") == 2, "agent_bench_pair.sh: the stock dry run and the moe-cache arm pass --no-mtp --no-ngram")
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
