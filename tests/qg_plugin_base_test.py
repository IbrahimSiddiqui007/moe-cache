#!/usr/bin/env python3
"""CACHE-1421 / TOOLS-1543: tools/quality_gate.py --base-lib: the base runs the plugin too (same load and memory settings) without the candidate's level / --env / --args,
so a hand-over switch is judged on the plugin path alone. Critic 46a103a7 fixes: a cached base (KL logits, task answers) is reused only when its fingerprint
(command, env, model, text, binaries, plugin) matches and it is not empty, and is published atomically after validation; shared settings are resolved once
(--env cannot override --ram-env) and an inherited compute switch or candidate key never reaches the base; the reference arm is labelled 'base', not 'stock'."""
import contextlib, io, json, os, sys, tempfile, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
import quality_gate as qg  # noqa: E402

FAILS = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        FAILS.append(what)

ACTIVE = "moe-cache: cache mode\nMean KLD: 0.0 ± 0.0\nSame top p: 100.0 ± 0.0 %\nMaximum KLD: 0.0\nMean PPL(Q): 5.0\nMean PPL(base): 5.0\nMean PPL(Q)/PPL(base): 1.0\n"
OFF = "Mean KLD: 0.0 ± 0.0\n"

def gate(extra, out, plugin_seen=True, parent=None, tasks=False, model="m.gguf"):
    runs, served, buf, code = [], [], io.StringIO(), None
    class Rep:
        returncode = 0
        def __init__(self, text): self.stdout = text
    def fake(cmd, env=None, **kw):
        cmd = list(cmd)
        if cmd[:1] != ["ppl"]:
            return Rep(ACTIVE)            # ldd and other probes: not a gate run
        runs.append((cmd, dict(env or {})))
        if "--kl-divergence" not in cmd:  # a base run writes its logits where it was told
            open(cmd[cmd.index("--kl-divergence-base") + 1], "w").write("logits")
        return Rep(ACTIVE if plugin_seen else OFF)
    def fake_serve(a, env, extra_args, tag, port, drop=()):
        e = {k: v for k, v in os.environ.items() if k not in drop}; e.update(env)
        served.append((tag, e))
        p = os.path.join(a.out, f"tasks_{tag}.json"); json.dump({"tag": tag}, open(p, "w"))
        return p, ("moe-cache: cache mode" if plugin_seen or tag == "candidate" else "")
    saved = (qg.subprocess.run, qg.machine_limit_gb, qg.serve_and_run_tasks, sys.argv, dict(os.environ), sys.modules.get("quality_yardstick"))
    qg.subprocess.run, qg.machine_limit_gb, qg.serve_and_run_tasks = fake, (lambda *_: 20.0), fake_serve
    sys.modules["quality_yardstick"] = types.SimpleNamespace(summary=lambda d: {"task_ok": 10, "task_n": 10, "loops": 0})
    for k in [k for k in os.environ if k.startswith(("MOE_CACHE_", "GGML_SCHED"))]:
        del os.environ[k]
    os.environ.update(parent or {})
    sys.argv = ["quality_gate.py", "--llama-server", "srv", "--perplexity", "ppl", "--model", model, "--lib", "/x/libggml-moe-cache.so", "--level", "exact",
                "--no-floor", "--text", os.devnull, "--out", out] + ([] if tasks else ["--no-tasks"]) + extra
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                qg.main()
            except SystemExit as e:
                code = e.code
    finally:
        qg.subprocess.run, qg.machine_limit_gb, qg.serve_and_run_tasks, sys.argv = saved[:4]
        os.environ.clear(); os.environ.update(saved[4])
        if saved[5] is None:
            sys.modules.pop("quality_yardstick", None)
        else:
            sys.modules["quality_yardstick"] = saved[5]
    return runs, served, buf.getvalue(), code

HO = ["--env", "GGML_SCHED_HANDOVER=1", "--env", "GGML_SCHED_HANDOVER_MAX_NODES=400"]
with tempfile.TemporaryDirectory() as t:
    A = os.path.join(t, "a")
    runs, _, txt, code = gate(["--base-lib"] + HO, A)
    check(len(runs) == 2, f"--base-lib: a base run and a candidate run ({len(runs)})")
    (bcmd, benv), (ccmd, cenv) = runs[0], runs[1]
    check("MOE_CACHE_GGUF" in benv and benv.get("MOE_CACHE_MAX_RAM_GB") == "20.000", "--base-lib: the base loads the plugin with the same memory cap")
    check("GGML_SCHED_HANDOVER" not in benv and cenv.get("GGML_SCHED_HANDOVER") == "1" and cenv.get("GGML_SCHED_HANDOVER_MAX_NODES") == "400",
          "--base-lib: --env reaches the candidate only (the base has the hand-over off)")
    check(any(x.endswith("base_plugin.kld.tmp") for x in bcmd) and any(x.endswith("base_plugin.kld") for x in ccmd),
          "--base-lib: the base writes a temp file, the candidate reads the published base_plugin.kld")
    check("base: plugin base" in txt, "--base-lib: the gate prints which base it used")
    check(json.load(open(os.path.join(A, "gate.json"))).get("base") == "plugin", "--base-lib: gate.json records base 'plugin'")
    check(os.path.isfile(os.path.join(A, "base_plugin.kld.fp.json")) and not os.path.exists(os.path.join(A, "base_plugin.kld.tmp")),
          "a validated base is published with its fingerprint, no temp file left")
    runs, _, txt, code = gate(HO, os.path.join(t, "b"))
    check(len(runs) == 2 and "MOE_CACHE_GGUF" not in runs[0][1] and any(x.endswith(os.sep + "base.kld.tmp") for x in runs[0][0]),
          "without --base-lib: the stock base as before (no plugin, base.kld)")
    runs, _, txt, code = gate(["--base-lib", "--no-plugin"], os.path.join(t, "c"))
    check(code and "choose one" in str(code) and not runs, "--base-lib with --no-plugin is refused before any run")
    # reuse only with a matching fingerprint (critic 46a103a7 finding 1)
    runs, _, txt, code = gate(["--base-lib"] + HO, A)
    check(len(runs) == 1 and "reused" in txt and "fingerprint matches" in txt, "same protocol: the base is reused (only the candidate runs)")
    open(os.path.join(A, "base_plugin.kld"), "w").close()
    runs, _, txt, code = gate(["--base-lib"] + HO, A)
    check(len(runs) == 2 and "empty" in txt, "an emptied base is NOT reused, it is written again")
    runs, _, txt, code = gate(["--base-lib", "--chunks", "5"] + HO, A)
    check(len(runs) == 2 and "fingerprint differs in cmd" in txt, "a changed protocol (--chunks) makes the base stale: written again")
    runs, _, txt, code = gate(["--base-lib", "--batch", "1"] + HO, A)
    check(len(runs) == 2 and "fingerprint differs in cmd" in txt, "a changed batch makes the base stale: written again")
    mdl = os.path.join(t, "model.gguf"); open(mdl, "w").write("weights v1")
    M = os.path.join(t, "m"); gate(["--base-lib"] + HO, M, model=mdl)
    runs, _, txt, code = gate(["--base-lib"] + HO, M, model=mdl)
    check(len(runs) == 1, "same model file: reused")
    open(mdl, "w").write("weights v2")
    runs, _, txt, code = gate(["--base-lib"] + HO, M, model=mdl)
    check(len(runs) == 2 and "fingerprint differs in files" in txt, "a changed model file makes the base stale: written again")
    os.remove(os.path.join(A, "base_plugin.kld.fp.json"))
    runs, _, txt, code = gate(["--base-lib"] + HO, A)
    check(len(runs) == 2 and "no fingerprint" in txt, "a base without a fingerprint (old gate, crash before publish) is NOT reused")
    F = os.path.join(t, "f")
    runs, _, txt, code = gate(["--base-lib"] + HO, F, plugin_seen=False)
    check(code == 2 and "plugin was not active in the base run" in txt and len(runs) == 1 and os.path.isfile(os.path.join(F, "base_plugin.kld.VOID"))
          and not os.path.exists(os.path.join(F, "base_plugin.kld")) and not os.path.exists(os.path.join(F, "base_plugin.kld.fp.json")),
          "a base run without the plugin stops the gate, moves its logits to .VOID and publishes nothing")
    # env resolved once (critic 46a103a7 finding 2)
    runs, _, txt, code = gate(["--base-lib", "--ram-env", "MOE_CACHE_MAX_RAM_GB=17", "--env", "MOE_CACHE_MAX_RAM_GB=12"], os.path.join(t, "g"))
    check(code and "given twice with different values" in str(code) and not runs, "--env and --ram-env with different values for one key: refused before any run")
    runs, _, txt, code = gate(["--base-lib", "--ram-env", "MOE_CACHE_MAX_RAM_GB=17"] + HO, os.path.join(t, "h"))
    check(len(runs) == 2 and runs[0][1].get("MOE_CACHE_MAX_RAM_GB") == "17" and runs[1][1].get("MOE_CACHE_MAX_RAM_GB") == "17", "--ram-env reaches both arms with one value")
    runs, _, txt, code = gate(["--base-lib"] + HO, os.path.join(t, "i"), parent={"GGML_SCHED_HANDOVER": "1", "GGML_SCHED_HANDOVER_MAX_NODES": "400"})
    check(len(runs) == 2 and "GGML_SCHED_HANDOVER" not in runs[0][1] and "GGML_SCHED_HANDOVER_MAX_NODES" not in runs[0][1] and runs[1][1].get("GGML_SCHED_HANDOVER") == "1"
          and "removed" in txt, "an exported GGML_SCHED_HANDOVER does not reach the base arm (it is printed as removed)")
    runs, _, txt, code = gate(["--base-lib"], os.path.join(t, "j"), parent={"GGML_SCHED_HANDOVER": "1"})
    check(len(runs) == 2 and "GGML_SCHED_HANDOVER" not in runs[0][1], "an exported compute switch stays out of the base also when --env does not name it")
    # tasks: fingerprint, atomic publish, label (findings 1 and 4)
    T = os.path.join(t, "t"); C = os.path.join(t, "tc")
    runs, served, txt, code = gate(["--base-lib", "--cache-dir", C] + HO, T, tasks=True)
    res = json.load(open(os.path.join(T, "gate.json")))
    check("tasks_base" in res and "tasks_stock" not in res and "loops_base" in res, "plugin base: task counts are labelled 'base' in gate.json, not 'stock'")
    check("tasks right: base" in txt and "stock" not in txt.split("3. tasks")[1], "plugin base: the task lines say 'base'")
    check(os.path.isfile(os.path.join(C, "tasks_plugin_base.json.fp.json")) and "GGML_SCHED_HANDOVER" not in served[0][1], "the base task run is published with its fingerprint, hand-over off")
    runs, served, txt, code = gate(["--base-lib", "--cache-dir", C] + HO, T, tasks=True)
    check([s[0] for s in served] == ["candidate"], "same protocol: the base task run is reused")
    open(os.path.join(C, "tasks_plugin_base.json"), "w").close()
    runs, served, txt, code = gate(["--base-lib", "--cache-dir", C] + HO, T, tasks=True)
    check([s[0] for s in served] == ["plugin_base", "candidate"], "an emptied base task file is NOT reused")
    runs, served, txt, code = gate(["--base-lib", "--cache-dir", C, "--ctx", "8192"] + HO, T, tasks=True)
    check([s[0] for s in served] == ["plugin_base", "candidate"], "a changed task protocol (--ctx) makes the base task run stale")
    U = os.path.join(t, "u"); UC = os.path.join(t, "uc")
    runs, served, txt, code = gate(["--base-lib", "--cache-dir", UC] + HO, U, tasks=True, plugin_seen=False)
    check(code == 2 and not os.path.exists(os.path.join(UC, "tasks_plugin_base.json")), "a base KL run without the plugin publishes no task file either")
    res_s = None
    runs, served, txt, code = gate(HO, os.path.join(t, "s"), tasks=True)
    res_s = json.load(open(os.path.join(t, "s", "gate.json")))
    check("tasks_stock" in res_s and "tasks right: stock" in txt, "stock base: the old 'stock' labels stay")
print("PASS (0 failed)" if not FAILS else f"FAIL ({len(FAILS)} failed)")
sys.exit(1 if FAILS else 0)
