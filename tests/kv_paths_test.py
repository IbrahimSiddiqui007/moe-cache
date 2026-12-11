#!/usr/bin/env python3
"""Your own -ctk / -ctv reach every MoE plan as the KV type you set (DeepSeek 3a8fce84 follow-up, R22): the multi-GPU plan (multi_gpu_apply, multigpu.fit_check) and the
two out-of-memory retry plans (oom_retry: the GPU-cache fall-back and the static re-plan) used to plan f16 whenever you set them (kv_q8 is False then). Synthetic MoE header,
FAKE machines (tests/launch_plan_test.py), no model run, no GPU.
   python3 tests/kv_paths_test.py"""
import contextlib, copy, io, os, re, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner"))
import launch_plan_test as lp   # noqa: E402
import multigpu                 # noqa: E402
import gguf_plan as gp          # noqa: E402

mc = lp.mc
fails = 0


def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what)
    fails += 0 if ok else 1


Q4 = ["-ctk", "q4_0", "-ctv", "q4_0"]
TWO = "Available devices:\n  CUDA0: NVIDIA RTX A (8188 MiB, 7600 MiB free)\n  CUDA1: NVIDIA RTX B (8188 MiB, 7600 MiB free)\n"

# --- multigpu.kv_flags / fit_check: the KV types go to llama-fit-params as set ---
check(multigpu.kv_flags(False) == [] and multigpu.kv_flags("f16") == [] and multigpu.kv_flags(True) == ["-ctk", "q8_0", "-ctv", "q8_0"]
      and multigpu.kv_flags("q4_0") == ["-ctk", "q4_0", "-ctv", "q4_0"] and multigpu.kv_flags(("q8_0", "q4_0")) == ["-ctk", "q8_0", "-ctv", "q4_0"],
      "kv_flags: f16 none, q8_0, q4_0 and a K / V pair as given")
cmds = []
def runner(cmd):
    cmds.append(cmd)
    return "CUDA0 3000 1000 500\nCUDA1 3000 1000 500\n"
cards = [{"dev": "CUDA0", "free_mib": 7600}, {"dev": "CUDA1", "free_mib": 7600}]
for kv in (False, True, "q4_0", ("q8_0", "q4_0")):
    multigpu.fit_check("fp", "m.gguf", 65536, 2048, ["--device", "CUDA0,CUDA1", "-ts", "1,1"], 20, cards, kv_q8=kv, runner=runner)
got = [(c[c.index("-ctk") + 1], c[c.index("-ctv") + 1]) if "-ctk" in c else None for c in cmds]
check(got == [None, ("q8_0", "q8_0"), ("q4_0", "q4_0"), ("q8_0", "q4_0")], f"fit_check passes the KV types it is given (f16: none, as before) ({got})")

with tempfile.TemporaryDirectory() as tmp:
    model = os.path.join(tmp, "synthetic-moe.gguf"); lp.make_synthetic_model(model)
    lp.MACHINES["linux2"] = dict(copy.deepcopy(lp.MACHINES["linux"]), listing=TWO)
    real_tune, real_la, real_fc = gp.tune, multigpu.launch_args, multigpu.fit_check

    # --- multi_gpu_apply: the split plan and the projection get your KV type ---
    seen = {}
    multigpu.launch_args = lambda *a, **k: (seen.setdefault("la", []).append(k.get("kv_q8")), real_la(*a, **k))[1]
    fp_saved = gp.find_fit_params
    gp.find_fit_params = lambda ls=None: "fp"
    multigpu.fit_check = lambda *a, **k: (seen.setdefault("fc", []).append(k.get("kv_q8")), real_fc(*a, **dict(k, runner=runner)))[1]
    try:
        def ncm(extra):
            seen.clear()
            # --ub 512 in both: with the ladder free, the room q4_0 frees goes to a bigger -ub (512 -> 2048) instead of layers, as on one card
            r = lp.run_case("linux2", ["--ram", "12", "--always-plugin", "--multi-gpu", "--ctx", "131072", "--ub", "512"], extra, model, tmp)
            line = next((l for l in r["stdout"].splitlines() if re.search(r"llama-server\S* -m ", l)), "")
            m = re.search(r"--n-cpu-moe (\d+)", line)
            return r["rc"], int(m.group(1)) if m else None, "--device CUDA0,CUDA1" in line, dict(seen)
        rc0, n0, two0, s0 = ncm([])
        rc4, n4, two4, s4 = ncm(Q4)
    finally:
        multigpu.launch_args, multigpu.fit_check, gp.find_fit_params = real_la, real_fc, fp_saved
    check(rc0 == 0 and two0 and s0.get("la") == [False] and s0.get("fc") == [False], f"multi-GPU without -ctk: planned and projected as f16, as before ({s0})")
    check(rc4 == 0 and two4 and s4.get("la") == ["q4_0"] and s4.get("fc") == ["q4_0"], f"multi-GPU with your own q4_0: planned and projected as q4_0 ({s4})")
    check(n0 is not None and n4 is not None and n4 < n0, f"... and at the same -ub 512 the smaller KV cache leaves room for more expert layers on the GPUs (--n-cpu-moe {n0} -> {n4})")

    # --- oom_retry: a real start (run_child faked) whose first load runs out of GPU memory; the retry's tune gets your KV type ---
    def retry_kv(opts, extra):
        calls, out = [], {}
        def spy(*a, **k):
            calls.append(k.get("kv_q8"))
            return real_tune(*a, **k)
        def fake_run_child(cmd, env, **kw):
            gp.tune = spy
            try:
                out["new"] = kw["oom_retry"]()
            finally:
                gp.tune = real_tune
            return 1
        saved = (mc.run_child, mc.port_busy, mc.time.sleep, gp.gpu_total_free_bytes)
        mc.run_child, mc.port_busy, mc.time.sleep = fake_run_child, (lambda port: False), (lambda s: None)
        gp.gpu_total_free_bytes = lambda *a, **k: (8188 * 2**20, 7000 * 2**20)
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                r = lp.run_case("linux", ["--ram", "12", "--ctx", "65536"] + opts, extra, model, tmp, flag="--no-warm")
        finally:
            mc.run_child, mc.port_busy, mc.time.sleep, gp.gpu_total_free_bytes = saved
        new = out.get("new")
        cmd_new = (new[0] if new and isinstance(new[0], (list, tuple)) else new) or []       # a command, or (command, environment) from the cache fall-back
        m = re.search(r"--n-cpu-moe (\d+)", " ".join(map(str, cmd_new)))
        return calls, int(m.group(1)) if m else None, r
    c0, n0, r0 = retry_kv(["--always-plugin"], [])
    c4, n4, r4 = retry_kv(["--always-plugin"], Q4)
    check(c0 == [False], f"static re-plan after out-of-memory, no -ctk: planned as f16, as before ({c0})")
    check(c4 == ["q4_0"], f"static re-plan after out-of-memory, your own q4_0: planned as q4_0 ({c4})")
    check(n0 is not None and n4 is not None and n4 < n0, f"... and the q4_0 re-plan keeps fewer expert layers on the CPU than the f16 one (--n-cpu-moe {n0} vs {n4})")
    g0, m0, _ = retry_kv(["--stock", "--gpu-cache", "auto"], [])
    g4, m4, _ = retry_kv(["--stock", "--gpu-cache", "auto"], Q4)
    check(g0 == [False], f"GPU-cache fall-back after out-of-memory, no -ctk: planned as f16, as before ({g0})")
    check(g4 == ["q4_0"], f"GPU-cache fall-back after out-of-memory, your own q4_0: planned as q4_0 ({g4})")
    check(m0 is not None and m4 is not None and m4 < m0, f"... and its static plan keeps fewer expert layers on the CPU with q4_0 (--n-cpu-moe {m0} vs {m4})")
sys.exit(1 if fails else 0)
