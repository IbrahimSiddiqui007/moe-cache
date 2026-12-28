#!/usr/bin/env python3
"""CACHE-1421 / TOOLS-1543: tools/quality_gate.py --base-lib: the base runs the plugin too (same load and memory settings) without the candidate's level / --env / --args,
so a hand-over switch is judged on the plugin path alone. Critic 46a103a7 fixes: a cached base (KL logits, task answers) is reused only when its fingerprint
(command, env, model, text, binaries, plugin) matches and it is not empty, and is published atomically after validation; shared settings are resolved once
(--env cannot override --ram-env) and an inherited compute switch or candidate key never reaches the base; the reference arm is labelled 'base', not 'stock'."""
import contextlib, io, json, os, re, sys, tempfile, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
import quality_gate as qg  # noqa: E402

FAILS = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        FAILS.append(what)

ACTIVE = "moe-cache: cache mode\nMean KLD: 0.0 ± 0.0\nSame top p: 100.0 ± 0.0 %\nMaximum KLD: 0.0\nMean PPL(Q): 5.0\nMean PPL(base): 5.0\nMean PPL(Q)/PPL(base): 1.0\n"
OFF = ACTIVE.replace("moe-cache: cache mode\n", "")      # a stock run: the same numbers, no plugin line

def gate(extra, out, plugin_seen=True, parent=None, tasks=False, model="m.gguf", stock_active=False, floor=False, ppl="ppl"):
    runs, served, buf, code = [], [], io.StringIO(), None
    class Rep:
        returncode = 0
        def __init__(self, text): self.stdout = text
    def fake(cmd, env=None, **kw):
        cmd = list(cmd)
        if cmd[:1] != [ppl]:
            return Rep(ACTIVE)            # ldd and other probes: not a gate run
        runs.append((cmd, dict(env or {})))
        if "--kl-divergence" not in cmd:  # a base run writes its logits where it was told
            open(cmd[cmd.index("--kl-divergence-base") + 1], "w").write("logits")
        if "MOE_CACHE_GGUF" not in (env or {}) and not stock_active:
            return Rep(OFF)               # a stock run prints no plugin line
        return Rep(ACTIVE if plugin_seen else OFF)
    def fake_serve(a, env, extra_args, tag, port, drop=()):
        e = {k: v for k, v in os.environ.items() if k not in drop}; e.update(env)
        served.append((tag, e))
        p = os.path.join(a.out, f"tasks_{tag}.json"); json.dump({"tag": tag}, open(p, "w"))
        return p, ("moe-cache: cache mode" if (plugin_seen or tag == "candidate") and ("MOE_CACHE_GGUF" in e or stock_active) else "")
    saved = (qg.subprocess.run, qg.machine_limit_gb, qg.serve_and_run_tasks, sys.argv, dict(os.environ), sys.modules.get("quality_yardstick"))
    qg.subprocess.run, qg.machine_limit_gb, qg.serve_and_run_tasks = fake, (lambda *_: 20.0), fake_serve
    sys.modules["quality_yardstick"] = types.SimpleNamespace(summary=lambda d: {"task_ok": 10, "task_n": 10, "loops": 0})
    for k in [k for k in os.environ if k.startswith(("MOE_CACHE_", "GGML_SCHED", "GGML_BACKEND", "LLAMA_ARG", "LD_PRELOAD"))]:
        del os.environ[k]
    os.environ.update(parent or {})
    sys.argv = ["quality_gate.py", "--llama-server", "srv", "--perplexity", ppl, "--model", model, "--lib", "/x/libggml-moe-cache.so", "--level", "exact",
                "--text", os.devnull, "--out", out] + ([] if floor else ["--no-floor"]) + ([] if tasks else ["--no-tasks"]) + extra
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
    check(any("base_plugin.kld.tmp." in x for x in bcmd) and any("base_plugin.kld.pin." in x for x in ccmd),
          "--base-lib: the base writes a temp file, the candidate reads its own pinned copy of base_plugin.kld (critic 7d636f2a med 1)")
    check("base: plugin base" in txt, "--base-lib: the gate prints which base it used")
    check(json.load(open(os.path.join(A, "gate.json"))).get("base") == "plugin", "--base-lib: gate.json records base 'plugin'")
    check(os.path.isfile(os.path.join(A, "base_plugin.kld.fp.json")) and not any(".tmp" in x for x in os.listdir(A)),
          "a validated base is published with its fingerprint, no temp file left")
    runs, _, txt, code = gate(HO, os.path.join(t, "b"))
    check(len(runs) == 2 and "MOE_CACHE_GGUF" not in runs[0][1] and any((os.sep + "base.kld.tmp.") in x for x in runs[0][0]),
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
    # critic 3bb9331f fixes
    runs, _, txt, code = gate(HO, os.path.join(t, "k1"), parent={"GGML_BACKEND_PATH": "/x/libggml-moe-cache.so", "MOE_CACHE_ROUTE": "skip",
                                                                 "LD_PRELOAD": "/x/libggml-moe-cache.so:/lib/libfoo.so"})
    be = runs[0][1]
    check(len(runs) == 2 and "GGML_BACKEND_PATH" not in be and "MOE_CACHE_ROUTE" not in be and be.get("LD_PRELOAD") == "/lib/libfoo.so" and "stock arms: inherited" in txt,
          "stock base: an exported plugin loader (GGML_BACKEND_PATH, our LD_PRELOAD entry) and MOE_CACHE_* never reach it; other preloads stay; printed")
    K2 = os.path.join(t, "k2")
    gate(HO, K2, parent={"LLAMA_ARG_TEMPERATURE": "0"})
    runs, _, txt, code = gate(HO, K2, parent={"LLAMA_ARG_TEMPERATURE": "0.8"})
    check(len(runs) == 2 and "fingerprint differs in env" in txt, "an inherited LLAMA_ARG_* that changed makes the cached base stale (the fingerprint has the final env)")
    runs, _, txt, code = gate(HO, K2, parent={"LLAMA_ARG_TEMPERATURE": "0.8"})
    check(len(runs) == 1, "the same inherited setting again: reused")
    open(os.path.join(K2, "base.kld"), "w").write("other run's logits")
    runs, _, txt, code = gate(HO, K2, parent={"LLAMA_ARG_TEMPERATURE": "0.8"})
    check(len(runs) == 2 and "content differs" in txt, "a cached file whose content is not the one its manifest names is NOT reused (no data/fingerprint mix-up)")
    check(qg.tmp_name("/d/base.kld") != qg.tmp_name("/d/base.kld") and ".tmp." in qg.tmp_name("/d/base.kld"), "each publish uses its own temp name (concurrent runs)")
    runs, _, txt, code = gate(HO, os.path.join(t, "k3"), stock_active=True)
    check(code == 2 and "active in the STOCK base" in txt and os.path.isfile(os.path.join(t, "k3", "base.kld.VOID")) and not os.path.exists(os.path.join(t, "k3", "base.kld")),
          "a stock base run that shows the plugin stops the gate and publishes nothing")
    runs, _, txt, code = gate(["--base-lib"] + HO, os.path.join(t, "k4"), parent={"GGML_SCHED_HANDOVER_DOORBELL": "1"})
    check(len(runs) == 2 and "GGML_SCHED_HANDOVER_DOORBELL" not in runs[0][1], "every GGML_SCHED_HANDOVER* key is a compute switch (DOORBELL too): kept out of the base")
    runs, _, txt, code = gate(["--base-lib", "--ram-env", "GGML_SCHED_HANDOVER=1"], os.path.join(t, "k5"))
    check(code and "--ram-env is for settings of BOTH arms" in str(code) and not runs, "a compute switch in --ram-env is refused (it would be on in both arms)")
    runs, _, txt, code = gate(["--base-lib", "--stock-only", "--cache-dir", os.path.join(t, "k6c")], os.path.join(t, "k6"))
    check("base KL base ready" in txt and "stock KL base ready" not in txt, "--stock-only --base-lib says it made a plugin base, not a stock one")
    sh = [os.path.join(t, "s-%05d-of-00003.gguf" % i) for i in (1, 2, 3)]
    for i, x in enumerate(sh):
        open(x, "w").write(f"shard {i}")
    S3 = os.path.join(t, "k7"); gate(HO, S3, model=sh[0])
    fp = json.load(open(os.path.join(S3, "base.kld.fp.json")))["fp"]
    check(all(os.path.abspath(x) in fp["files"] for x in sh), "every shard of a split model is in the fingerprint (keyed by full path), not only the first 8")
    open(sh[2], "w").write("shard 2 changed")
    runs, _, txt, code = gate(HO, S3, model=sh[0])
    check(len(runs) == 2 and "fingerprint differs in files" in txt, "a changed last shard makes the base stale")
    big = os.path.join(t, "big.bin"); open(big, "wb").write(b"a" * (3 << 20))
    old_max = qg.FP_FULL_HASH_MAX; qg.FP_FULL_HASH_MAX = 1 << 20
    try:
        st = os.stat(big); i1 = qg.file_id(big)
        with open(big, "r+b") as f:
            f.seek(3 << 19); f.write(b"b")
        os.utime(big, ns=(st.st_atime_ns, st.st_mtime_ns))
        check(qg.file_id(big) != i1 and os.path.getsize(big) == st.st_size, "a big file changed in the middle (same size and mtime) gets another id")
    finally:
        qg.FP_FULL_HASH_MAX = old_max
    res_s = None
    runs, served, txt, code = gate(HO, os.path.join(t, "s"), tasks=True)
    res_s = json.load(open(os.path.join(t, "s", "gate.json")))
    check("tasks_stock" in res_s and "tasks right: stock" in txt, "stock base: the old 'stock' labels stay")

    # critic 7d636f2a high 1: --no-plugin with the floor ON and a parent shell that exported a plugin loader and a plugin setting
    DIRTY = {"GGML_BACKEND_PATH": "/x/plugin.so", "MOE_CACHE_ROUTE": "skip"}
    runs, _, txt, code = gate(["--no-plugin"], os.path.join(t, "np"), parent=DIRTY, floor=True)
    check(len(runs) == 3 and code is None, f"--no-plugin, floor on: base, candidate and floor run ({len(runs)}, exit {code})")
    check(all("GGML_BACKEND_PATH" not in e and "MOE_CACHE_ROUTE" not in e for _, e in runs),
          "--no-plugin: no inherited plugin loader or plugin setting reaches the base, the candidate OR the floor arm")
    runs, _, txt, code = gate(["--no-plugin"], os.path.join(t, "np2"), parent=DIRTY, floor=True, stock_active=True)
    check(code == 2 and "plugin was active in the" in txt, "--no-plugin: an arm that still shows the plugin fails the gate (checked in every arm)")
    runs, _, txt, code = gate(HO, os.path.join(t, "fl"), floor=True)
    check(len(runs) == 3 and "MOE_CACHE_GGUF" not in runs[2][1] and "GGML_SCHED_HANDOVER" not in runs[2][1] and code is None,
          "stock base: the floor arm reruns the stock base (no plugin, no candidate switch; TOOLS-1738)")
    runs, _, txt, code = gate(["--base-lib"] + HO, os.path.join(t, "flb"), floor=True)
    check(len(runs) == 3 and "MOE_CACHE_GGUF" in runs[2][1] and "GGML_SCHED_HANDOVER" not in runs[2][1] and code is None,
          "--base-lib: the floor arm reruns the plugin base (the plugin without the candidate's switch), checked for plugin activity")
    runs, _, txt, code = gate(HO, os.path.join(t, "fl2"), floor=True, plugin_seen=False)
    check(code == 2 and "not active in the candidate run" in txt, "plugin arms: a run without the plugin fails")
    # critic 7d636f2a high 2: credentials stay out of the manifest and gate.json
    C = os.path.join(t, "cred")
    _, _, ctxt, _ = gate(HO + ["--common-args", "--api-key sekrit-flag", "--env", "MY_API_KEY=sekrit-env", "--env", "LLAMA_API_KEY=sekrit-env2", "--cache-dir", C], C,
                         parent={"LLAMA_API_KEY": "sekrit-parent"}, tasks=True)
    blob = "".join(open(os.path.join(C, x), errors="replace").read() for x in os.listdir(C) if x.endswith((".json",)))
    check("sekrit" not in blob and "<redacted>" in blob, "no credential (LLAMA_API_KEY, --api-key, a *_API_KEY setting) in a fingerprint manifest or gate.json")
    check("sekrit" not in ctxt and "<redacted>" in ctxt, "critic b16e4ae9 high 2: no credential in the printed output either (candidate line, commands)")
    _, _, xt, xcode = gate(["--env", "MY_API_KEY=sekrit-a", "--ram-env", "MY_API_KEY=sekrit-b"], os.path.join(t, "clash"))
    check("sekrit" not in str(xcode) + xt and "given twice" in str(xcode), "the --env / --ram-env clash message does not print a credential")
    # critic b16e4ae9 high 1: the engine's own *_TOKENS settings stay in the fingerprint; credentials are matched by name, not by a substring
    nsf = types.SimpleNamespace(model="m.gguf", lib="", text=None)
    fa = qg.fingerprint("k", nsf, {"MOE_CACHE_GPU_MIN_TOKENS": "0"}, ["x"]); fb = qg.fingerprint("k", nsf, {"MOE_CACHE_GPU_MIN_TOKENS": "32"}, ["x"])
    check(fa != fb and fa["env"] == {"MOE_CACHE_GPU_MIN_TOKENS": "0"}, f"a changed MOE_CACHE_GPU_MIN_TOKENS changes the fingerprint ({fa['env']})")
    check(not qg.is_secret("MOE_CACHE_SCAN_TOKENS") and not qg.is_secret("MOE_CACHE_GPU_MIN_TOKENS") and qg.is_secret("LLAMA_API_KEY") and qg.is_secret("HF_TOKEN")
          and qg.is_secret("my_service_access_token") and not qg.is_secret("LLAMA_ARG_N_PREDICT_TOKENS"), "is_secret: exact names and endings only")
    # critic c355c01f high 1: bare API_KEY / TOKEN are credentials, and the engine's prefixes give no blanket exemption
    # critic bf6c89db high: a bare SECRET_KEY reached the console and gate.json
    _, _, bs, _ = gate(HO + ["--env", "SECRET_KEY=sk-dummy-val", "--env", "AWS_SECRET_ACCESS_KEY=aws-dummy-val"], os.path.join(t, "skey"))
    gj = open(os.path.join(t, "skey", "gate.json")).read() if os.path.exists(os.path.join(t, "skey", "gate.json")) else ""
    check(qg.is_secret("SECRET_KEY") and qg.is_secret("PRIVATE_KEY") and qg.is_secret("aws_secret_access_key") and not qg.is_secret("MOE_CACHE_SORT_KEY")
          and gj and "sk-dummy-val" not in bs + gj and "aws-dummy-val" not in bs + gj, "SECRET_KEY and *_ACCESS_KEY are kept out of the console and gate.json (a bare _KEY ending is not)")
    check(qg.is_secret("API_KEY") and qg.is_secret("TOKEN") and qg.is_secret("SECRET") and qg.is_secret("PASSWORD") and qg.is_secret("MOE_CACHE_API_KEY")
          and qg.is_secret("GGML_X_TOKEN"), "is_secret: bare API_KEY / TOKEN / SECRET / PASSWORD, and credentials under MOE_CACHE_ / GGML_")
    _, _, bt, _ = gate(HO + ["--env", "API_KEY=demo-cred", "--env", "TOKEN=sample-cred", "--env", "MOE_CACHE_API_KEY=mc-cred"], os.path.join(t, "bare"))
    check("demo-cred" not in bt and "sample-cred" not in bt and "mc-cred" not in bt, "the gate prints none of API_KEY, TOKEN, MOE_CACHE_API_KEY")
    nsc = types.SimpleNamespace(model="m.gguf", lib="", text=None)
    check("MOE_CACHE_API_KEY" not in qg.fingerprint("k", nsc, {"MOE_CACHE_API_KEY": "x", "MOE_CACHE_SCAN_TOKENS": "64"}, ["x"])["env"]
          and "MOE_CACHE_SCAN_TOKENS" in qg.fingerprint("k", nsc, {"MOE_CACHE_SCAN_TOKENS": "64"}, ["x"])["env"], "fingerprint: a credential out, an allow-listed compute key in")
    import subprocess as _sp
    names = set(re.findall(r"\b(?:MOE_CACHE|GGML)_[A-Z0-9_]+", _sp.run(["git", "-C", HERE, "grep", "-h", "-o", "-E", r"\b(MOE_CACHE|GGML)_[A-Z0-9_]+", "--", "src", "bin", "planner", "tools"],
                                                                         capture_output=True, text=True).stdout))
    flagged = sorted(n for n in names if qg.is_secret(n))
    check(flagged == ["MOE_CACHE_API_KEY"], f"every engine setting name read in code is classified: only MOE_CACHE_API_KEY counts as a credential ({flagged})")
    # critic b16e4ae9 high 5: a gate that runs nothing cannot pass
    _, _, nt, ncode = gate(["--no-kl"], os.path.join(t, "none"))
    check(ncode and "checks nothing" in str(ncode), f"--no-kl with --no-tasks is refused ({ncode})")
    # critic b16e4ae9 med: a bare name is the PATH binary, as the OS runs it, even with a same-named file in the working directory
    old_cwd = os.getcwd(); cwdd = os.path.join(t, "cwd"); os.makedirs(cwdd); open(os.path.join(cwdd, "pplq"), "w").write("not the binary")
    bq = os.path.join(t, "binq"); os.makedirs(bq); exq = os.path.join(bq, "pplq"); open(exq, "w").write("#!/bin/sh\n"); os.chmod(exq, 0o755)
    old_path = os.environ.get("PATH", ""); os.environ["PATH"] = bq + os.pathsep + old_path
    try:
        os.chdir(cwdd)
        check(qg.resolve_exe("pplq") == exq and qg.resolve_exe("./pplq") == "./pplq", f"resolve_exe: a bare name comes from PATH ({qg.resolve_exe('pplq')}), a path stays a path")
    finally:
        os.chdir(old_cwd); os.environ["PATH"] = old_path
    # critic c355c01f high 4: a data file is fingerprinted at its own path even when a PATH program has the same name
    old_cwd = os.getcwd(); dd = os.path.join(t, "data"); os.makedirs(dd); open(os.path.join(dd, "corpus"), "w").write("the text")
    bz = os.path.join(t, "binz"); os.makedirs(bz); open(os.path.join(bz, "corpus"), "w").write("#!/bin/sh\n"); os.chmod(os.path.join(bz, "corpus"), 0o755)
    old_path = os.environ.get("PATH", ""); os.environ["PATH"] = bz + os.pathsep + old_path
    try:
        os.chdir(dd)
        fz = qg.fingerprint("k", types.SimpleNamespace(model="m.gguf", lib="", text="corpus"), {}, ["x"], ["corpus"])
        check(os.path.join(bz, "corpus") not in fz["files"] and "<text>" in fz["files"], f"a bare data name is the file in the working directory, not a PATH program ({sorted(fz['files'])})")
    finally:
        os.chdir(old_cwd); os.environ["PATH"] = old_path
    # critic b16e4ae9 med: the task answers are written under a name no other run uses, never in place under the cached name
    src_qg = open(qg.__file__).read()
    sv = src_qg[src_qg.index("def serve_and_run_tasks"):src_qg.index("def ", src_qg.index("def serve_and_run_tasks") + 10)]
    check('out = tmp_name(os.path.join(a.out, f"tasks_{tag}.json"))' in sv and "os.replace(ctmp, canon)" in sv and "atexit.register(lambda: os.path.exists(out) and os.remove(out))" in sv,
          "serve_and_run_tasks: the yardstick writes a private name; the usual name is swapped in by rename")
    # critic 7d636f2a high 4: a binary given by name is found through PATH and fingerprinted; the yardstick is part of the task fingerprint
    bind = os.path.join(t, "bin"); os.makedirs(bind)
    exe = os.path.join(bind, "pplx"); open(exe, "w").write("#!/bin/sh\n"); os.chmod(exe, 0o755)
    P = os.path.join(t, "path"); env_path = {"PATH": bind + os.pathsep + os.environ.get("PATH", "")}
    gate(HO, P, parent=env_path, ppl="pplx")
    fp = json.load(open(os.path.join(P, "base.kld.fp.json")))["fp"]
    check(os.path.abspath(exe) in fp["files"], "a binary given by its name (found through PATH) is in the fingerprint")
    open(exe, "w").write("#!/bin/sh\n# another build\n")
    runs, _, txt, code = gate(HO, P, parent=env_path, ppl="pplx")
    check("fingerprint differs in files" in txt, "a changed binary on PATH makes the cached base stale")
    tf = json.load(open(os.path.join(C, "tasks_stock.json.fp.json")))["fp"]
    check(any(k.endswith("quality_yardstick.py") for k in tf["files"]) and "--task-n-predict" in tf["cmd"], "the task fingerprint holds the yardstick file and its fixed settings")
    # critic 7d636f2a med 2: the KL text is keyed by content, so the default text (written into each --out) is reused across runs
    d1, d2 = os.path.join(t, "o1"), os.path.join(t, "o2"); os.makedirs(d1); os.makedirs(d2)
    for d in (d1, d2):
        open(os.path.join(d, "text.txt"), "w").write("same text")
    ns = lambda d: types.SimpleNamespace(model="m.gguf", lib="", text=os.path.join(d, "text.txt"))
    f1 = qg.fingerprint("k", ns(d1), {}, ["x", "-f", os.path.join(d1, "text.txt")], [os.path.join(d1, "text.txt")])
    f2 = qg.fingerprint("k", ns(d2), {}, ["x", "-f", os.path.join(d2, "text.txt")], [os.path.join(d2, "text.txt")])
    check(f1 == f2 and "<text>" in f1["files"], "the same KL text in two output dirs gives the same fingerprint")
    open(os.path.join(d2, "text.txt"), "w").write("other text")
    check(qg.fingerprint("k", ns(d2), {}, ["x"], [os.path.join(d2, "text.txt")]) != f1, "another text still changes it")
    # critic 7d636f2a med 1: what is checked is what is read
    R = os.path.join(t, "race"); os.makedirs(R); src = os.path.join(R, "base.kld")
    tmp = qg.tmp_name(src); open(tmp, "w").write("first"); qg.publish(tmp, src, {"k": 1})
    own, why = qg.cached_pin(src, {"k": 1})
    tmp = qg.tmp_name(src); open(tmp, "w").write("second, published by another run"); qg.publish(tmp, src, {"k": 1})
    check(own and open(own).read() == "first", "a pinned base keeps the content that was checked when another run publishes a new one")

print("PASS (0 failed)" if not FAILS else f"FAIL ({len(FAILS)} failed)")
sys.exit(1 if FAILS else 0)
