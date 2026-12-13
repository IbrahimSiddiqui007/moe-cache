#!/usr/bin/env python3
"""CACHE-1421: tools/quality_gate.py --base-lib: the base runs the plugin too (same load and memory settings) without the candidate's level / --env / --args,
so a hand-over switch is judged on the plugin path alone and a model bigger than RAM (Qwen4-35B-A3B Q4 on a 32 GB PC) needs no stock base that pages the file."""
import contextlib, io, os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
import quality_gate as qg  # noqa: E402

FAILS = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        FAILS.append(what)

class R:
    returncode = 0
    stdout = "moe-cache: cache mode\nMean KLD: 0.0 ± 0.0\nSame top p: 100.0 ± 0.0 %\nMaximum KLD: 0.0\nMean PPL(Q): 5.0\nMean PPL(base): 5.0\nMean PPL(Q)/PPL(base): 1.0\n"
class Stock(R):
    stdout = "Mean KLD: 0.0 ± 0.0\n"

def gate(extra, out, reply=R):
    runs, buf, code = [], io.StringIO(), None
    def fake(cmd, env=None, **kw):
        if list(cmd)[:1] != ["ppl"]:
            return R()                    # ldd and other probes: not a gate run
        runs.append((list(cmd), dict(env or {}))); return reply()
    saved = (qg.subprocess.run, qg.machine_limit_gb, sys.argv, dict(os.environ))
    qg.subprocess.run, qg.machine_limit_gb = fake, (lambda *_: 20.0)
    for k in [k for k in os.environ if k.startswith(("MOE_CACHE_", "GGML_SCHED"))]:
        del os.environ[k]
    sys.argv = ["quality_gate.py", "--llama-server", "srv", "--perplexity", "ppl", "--model", "m.gguf", "--lib", "/x/libggml-moe-cache.so", "--level", "exact",
                "--no-tasks", "--no-floor", "--text", os.devnull, "--out", out] + extra
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                qg.main()
            except SystemExit as e:
                code = e.code
    finally:
        qg.subprocess.run, qg.machine_limit_gb, sys.argv = saved[:3]
        os.environ.clear(); os.environ.update(saved[3])
    return runs, buf.getvalue(), code

HO = ["--env", "GGML_SCHED_HANDOVER=1", "--env", "GGML_SCHED_HANDOVER_MAX_NODES=400"]
with tempfile.TemporaryDirectory() as t:
    runs, txt, code = gate(["--base-lib"] + HO, os.path.join(t, "a"))
    check(len(runs) == 2, f"--base-lib: a base run and a candidate run ({len(runs)})")
    (bcmd, benv), (ccmd, cenv) = runs[0], runs[1]
    check("MOE_CACHE_GGUF" in benv and benv.get("MOE_CACHE_MAX_RAM_GB") == "20.000", "--base-lib: the base loads the plugin with the same memory cap")
    check("GGML_SCHED_HANDOVER" not in benv and cenv.get("GGML_SCHED_HANDOVER") == "1" and cenv.get("GGML_SCHED_HANDOVER_MAX_NODES") == "400",
          "--base-lib: --env reaches the candidate only (the base has the hand-over off)")
    check(any(x.endswith("base_plugin.kld") for x in bcmd) and any(x.endswith("base_plugin.kld") for x in ccmd), "--base-lib: its own base file (base_plugin.kld), also read by the candidate")
    check("base: plugin base" in txt, "--base-lib: the gate prints which base it used")
    import json
    check(json.load(open(os.path.join(t, "a", "gate.json"))).get("base") == "plugin", "--base-lib: gate.json records base 'plugin'")
    runs, txt, code = gate(HO, os.path.join(t, "b"))
    check(len(runs) == 2 and "MOE_CACHE_GGUF" not in runs[0][1] and any(x.endswith(os.sep + "base.kld") for x in runs[0][0]), "without --base-lib: the stock base as before (no plugin, base.kld)")
    runs, txt, code = gate(["--base-lib", "--no-plugin"], os.path.join(t, "c"))
    check(code and "choose one" in str(code) and not runs, "--base-lib with --no-plugin is refused before any run")
    runs, txt, code = gate(["--base-lib"] + HO, os.path.join(t, "d"), reply=Stock)
    check(code == 2 and "plugin was not active in the base run" in txt and len(runs) == 1, "--base-lib: a base log without the plugin line stops the gate")
    # n1214qgq4 12-13 18:16: a base written while the plugin was off was reused by the next run; a plugin base is reused only with its .ok mark
    a_dir = os.path.join(t, "a")
    check(os.path.isfile(os.path.join(a_dir, "base_plugin.kld.ok")), "--base-lib: a base with the plugin seen active gets its .ok mark")
    open(os.path.join(a_dir, "base_plugin.kld"), "w").close()
    runs, txt, code = gate(["--base-lib"] + HO, a_dir)
    check(len(runs) == 1 and "base logits reused" in txt, "--base-lib: a base with its .ok mark is reused (only the candidate runs)")
    e_dir = os.path.join(t, "e"); os.makedirs(e_dir); open(os.path.join(e_dir, "base_plugin.kld"), "w").close()
    runs, txt, code = gate(["--base-lib"] + HO, e_dir)
    check(len(runs) == 2 and "not reused, written again" in txt, "--base-lib: a base without the .ok mark is not reused")
    f_dir = os.path.join(t, "f"); os.makedirs(f_dir); open(os.path.join(f_dir, "base_plugin.kld"), "w").close()
    runs, txt, code = gate(["--base-lib"] + HO, f_dir, reply=Stock)
    check(code == 2 and os.path.isfile(os.path.join(f_dir, "base_plugin.kld.VOID")) and not os.path.exists(os.path.join(f_dir, "base_plugin.kld"))
          and not os.path.exists(os.path.join(f_dir, "base_plugin.kld.ok")), "--base-lib: a base run without the plugin moves its logits to .VOID and leaves no mark")
print("PASS (0 failed)" if not FAILS else f"FAIL ({len(FAILS)} failed)")
sys.exit(1 if FAILS else 0)
