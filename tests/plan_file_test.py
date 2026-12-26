#!/usr/bin/env python3
"""The plan file (bin/moe_cache_planfile.py): `server --dry-run --plan-file PATH` writes one JSON row per decided setting (value, source, reason), the sources are
the right ones for a few known cases (your flag = user, the stock path still shows its --n-cpu-moe), and the summary is printed. Same fake machines as launch_plan_test.py
(no model, no GPU). The 'commands unchanged' proof is launch_plan_test.py (golden) itself."""
import json, os, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests"))
import launch_plan_test as lp   # noqa: E402


def row(rec, name):
    return next(r for r in rec["settings"] if r["setting"] == name)


import moe_cache_planfile as pf  # noqa: E402


def main():
    bad = 0
    def check(ok, what):
        nonlocal bad
        print(("  ok   " if ok else "  FAIL ") + what)
        bad += 0 if ok else 1
    with tempfile.TemporaryDirectory() as tmp:
        model = os.path.join(tmp, "synthetic-moe.gguf")
        lp.make_synthetic_model(model)
        def plan(opts, extra=(), machine="linux"):
            path = os.path.join(tmp, "plan.json")
            if os.path.exists(path):
                os.unlink(path)
            r = lp.run_case(machine, opts + ["--plan-file", path], list(extra), model, tmp)
            return r, (json.load(open(path)) if os.path.exists(path) else None)
        # LAUNCHER-1312: the real Inkling command (server log 2026-11-28, chain30 c1271_trace_inkling): --n-cpu-moe 0 plus the planner's 13 layers by -ot
        ot = "blk\\.(0|1|2|3|4|5|6|18|19|20|21|22|23)\\.ffn_(gate_up|gate|up|down)_exps\\.weight=CPU"
        check(pf.cpu_expert_layers(["llama-server", "--n-cpu-moe", "0", "-ot", ot]) == [0, 1, 2, 3, 4, 5, 6, 18, 19, 20, 21, 22, 23], "1312: the -ot rule is read as the real CPU expert layers (13)")
        check(pf.cpu_expert_layers(["llama-server", "--n-cpu-moe", "0"]) == [] and pf.cpu_expert_layers(["-ot", "exps=CPU"]) == [], "1312: no launcher -ot rule = no layers")
        _mini = os.environ.get("INKLING_MINI_GGUF", "/home/ibrum/models/inkling2/Inkling-2-Mini-UD-IQ4_XS.gguf")
        if os.path.exists(_mini):      # ENGINE-1639 rule 8: with the model file the layers come from the shared per-tensor helper
            _lay = list(range(14)) + list(range(18, 24))
            _rule = "blk\\.(" + "|".join(map(str, _lay)) + ")\\.ffn_(gate_up|gate|up|down)_exps\\.weight=CPU"
            check(pf.cpu_expert_layers(["llama-server", "--n-cpu-moe", "0", "-ot", _rule], _mini) == _lay, "ENGINE-1639: the plan-file layers from the shared helper on the real Inkling-2-Mini file (20 layers)")
            check(pf.cpu_expert_layers(["llama-server", "-ot", "blk\\.(3|4)\\.ffn_down_exps\\.weight=CPU"], _mini) == [3, 4], "ENGINE-1639: a partial-type rule names only the layers it really touches")
        r, rec = plan(["--ram", "12"])
        check(rec is not None and rec["schema"] == 1 and rec["settings"], "a dry run with --plan-file writes the file")
        check(all(x["source"] in ("probe", "measured", "constant", "user", "llama") and x["why"] for x in rec["settings"]), "every row has a source and a reason")
        check("launch plan" in r["stdout"], "the summary is printed")
        r, rec = plan(["--ram", "12", "--n-cpu-moe", "20"])
        check(row(rec, "n_cpu_moe")["source"] == "user" and row(rec, "n_cpu_moe")["value"] == "20", "--n-cpu-moe is the user's")
        r, rec = plan(["--ram", "12"], ["-ub", "256"])
        check(row(rec, "ub")["source"] == "user" and row(rec, "ub")["value"] == "256", "-ub after -- is the user's")
        r, rec = plan(["--ram", "12", "--stock"])
        check(rec["engine"] == "stock" and row(rec, "n_cpu_moe")["value"] is not None, "the stock path shows its final --n-cpu-moe")
        r, rec = plan(["--ram", "12", "--ctx", "131072"])
        check(row(rec, "context")["source"] == "user" and row(rec, "kv_type")["value"] == "f16" and "owner 2026-12-03" in row(rec, "kv_type")["why"], "context from --ctx is the user's; the 128k KV type is f16 (LAUNCHER-1354), with the reason")
        r, rec = plan(["--ram", "12", "--stock"])
        check(row(rec, "engine")["source"] == "user", "--stock is the user's")
        r, rec = plan(["--ram", "12", "--leave-room"])
        check(row(rec, "threads")["source"] == "constant" and "leave-room" in row(rec, "threads")["why"], "--leave-room threads are labelled as --leave-room, not as pinning")
        r, rec = plan(["--ram", "12", "--mtp"])
        check(rec is None and r["rc"] not in (None, 0), "--mtp on a model without an MTP head stops, no plan file")
        r, rec = plan(["--ram", "12", "--ctx", "65536"], machine="win")
        check(row(rec, "ub")["source"] in ("probe", "user", "constant") and rec["engine"] in ("plugin", "stock"), "a Windows fake machine builds the file")
        # stubs for paths the fake machines do not reach: a stored auto-tune pick, the Windows commit check
        import types
        def stub(cmd, tune=None, changed=None, **kw):
            a = types.SimpleNamespace(stock=False, ub="auto", ctx=None, vram=None, ram=None, mtp=None, leave_room=False, dense_kv=False, lp_kv=False, fast=None, approx_spec=False)
            return types.SimpleNamespace(a=a, cmd=cmd, env=[], plan_env=[], argv_in=[], user_flags={}, user_extra=[], commit_changed=changed or {}, autotune=tune, tuned={"why": []},
                                         planner_info={"free_vram_GiB": 7.5}, ncmoe_user=None, engine="plugin", model="m.gguf", port=8080, ctx=8192, avail=None)
        base = ["llama-server", "--n-cpu-moe", "27", "-ub", "1024", "-c", "8192"]
        rec2 = pf.build(stub(base, {"changed": True, "state": "tuned", "picked": "ramlock"}))
        check(row(rec2, "n_cpu_moe")["source"] == "probe", "a ramlock pick does not make --n-cpu-moe 'measured'")
        rec2 = pf.build(stub(base, {"changed": True, "state": "cached", "picked": "ncmoe-2"}))
        check(row(rec2, "n_cpu_moe")["source"] == "measured", "an ncmoe pick makes --n-cpu-moe 'measured'")
        rec2 = pf.build(stub(base, None, {"ub": ("2048", "1024"), "n_cpu_moe": ("25", "27")}))
        check(row(rec2, "ub")["source"] == "probe" and "commit" in row(rec2, "ub")["why"] and "commit" in row(rec2, "n_cpu_moe")["why"], "a value the commit check changed says so")
        # LAUNCHER-1792 (critic 0a130ca9 F1): layers the floor set by its measured offset are not "your --n-cpu-moe", and the planner's input rows stay
        st_f = stub(["llama-server", "--n-cpu-moe", "45", "-ub", "4096", "-c", "65536"])
        st_f.ncmoe_user, st_f.ncmoe_floor = "45", 45
        st_f.tuned = {"why": [], "inputs": [{"setting": "gpu_weights_mib", "value": 1000, "source": "measured", "why": "w"}]}
        rec_f = pf.build(st_f)
        check(row(rec_f, "n_cpu_moe")["source"] == "constant" and "measured on our test PC" in row(rec_f, "n_cpu_moe")["why"] and "your --n-cpu-moe" not in row(rec_f, "n_cpu_moe")["why"],
              "1792: the floor's layer offset is labelled as the floor's, not yours")
        check(row(rec_f, "gpu_weights_mib") is not None, "1792: the planner's input rows stay with the floor's layer offset")
        st_u = stub(["llama-server", "--n-cpu-moe", "45", "-ub", "4096", "-c", "65536"])
        st_u.ncmoe_user = "45"
        check(row(pf.build(st_u), "n_cpu_moe")["source"] == "user", "1792: a typed --n-cpu-moe is still yours")
        # LAUNCHER-1152: the table and the control page's figures show the GPU memory the placement planned with (the room), not the driver's figure
        st = stub(base)
        st.a.plan_free_mib, st.a.plan_free_source = 13.66 * 1024, "room"
        st.planner_info = {"free_vram_GiB": 15.06}
        rec4 = pf.build(st)
        r4 = row(rec4, "free_gpu_gib")
        check(r4["value"] == 13.66 and "room figure" in r4["why"] and "15.06" in r4["why"] and r4["source"] == "probe", "1152: free_gpu_gib is the room figure, with the driver's named")
        st.a.plan_free_mib = 15.06 * 1024
        check(pf.planned_free_gib(st) is None and row(pf.build(st), "free_gpu_gib")["value"] == 15.06, "1152: figures that agree change nothing")
        st.a.plan_free_mib, st.a.plan_free_source = 13.66 * 1024, "nvidia-smi-free"
        # INKLING-1250 (critic d14a8412 m8): a model that FITS the RAM but keeps expert layers on the CPU (plugin_for_partial_offload, any model, looped or not: here a
        # non-looped Qwen-style command) no longer reads "does not fit the RAM"; a model that does not fit keeps the old text; the looped-switch reason is added only when set
        st5 = stub(base)
        st5.a.partial_offload = True
        e5 = row(pf.build(st5), "engine")["why"]
        check("fits the RAM this server may use, but some expert layers stay on the CPU" in e5 and "does not fit" not in e5 and "looped-model switch" not in e5,
              f"m8: a non-looped partial-offload plan names the real reason [{e5[:160]}]")
        st5.a.loop_check_why = "the headroom check failed: X"
        check("the looped-model switch to plain llama-server was not used: the headroom check failed" in row(pf.build(st5), "engine")["why"], "m8: a looped model adds the switch reason")
        check("does not fit the RAM" in row(pf.build(stub(base)), "engine")["why"], "m8: without partial offload (model bigger than RAM) the old text stays")
        check(pf.planned_free_gib(st) is None, "1152: a second driver reading that differs, with nothing taken off, is no override")
        st.mm_bytes = 600 * 2**20
        check(pf.planned_free_gib(st) == 13.66 and "vision projector or MTP head" in row(pf.build(st), "free_gpu_gib")["why"], "1152: a projector / MTP head file taken off is named")
        st.mm_bytes, st.a.plan_free_source = 0, "room"
        st.a.plan_free_mib, st.tuned = 13.66 * 1024, None
        check(pf.planned_free_gib(st) is None, "1152: no tuned placement, no override")
        n = lp.mc.LaunchPlan.numbers(types.SimpleNamespace(planner_info={"layers": 48, "n_cpu_moe": 40, "cache_GiB": 1, "cpu_experts_GiB": 1, "free_vram_GiB": 15.06, "experts": 1, "used": 1, "arch": "x"},
                                                          tuned={"ub": 512}, n_cpu_moe="46", ub="512", kv="f16", kv_q8=False, a=types.SimpleNamespace(plan_free_mib=13.66 * 1024, plan_free_source="room")))
        check(n["free_vram_GiB"] == 13.66, "1152: the control page's free VRAM is the planned figure")
        # LAUNCHER-1312 (critic): build() with the launcher's own -ot placement shows the real CPU layers, labelled probe / measured, never constant
        inkling = ["llama-server", "--n-cpu-moe", "0", "-ot", ot, "-ub", "128", "-c", "131072"]
        rec3 = pf.build(stub(inkling))
        r3 = row(rec3, "n_cpu_moe")
        check(r3["value"] == 13 and "0, 1, 2" not in r3["why"] and "18,19,20,21,22,23" in r3["why"] and r3["source"] == "probe", "1312: build() prints 13 CPU expert layers (layers listed) with source probe")
        check(row(pf.build(stub(inkling, {"changed": True, "state": "cached", "picked": "ncmoe-2"})), "n_cpu_moe")["source"] == "measured", "1312: a measured pick labels the -ot row measured")
        user_ot = stub(inkling); user_ot.user_extra = ["-ot", ot]
        check(row(pf.build(user_ot), "n_cpu_moe")["value"] == "0", "1312: the user's own -ot keeps the flag value (their placement, not ours)")
        own_ot = stub(inkling); own_ot.argv_in = ["--override-tensor", ot]
        check(row(pf.build(own_ot), "n_cpu_moe")["value"] == "0", "1312: a user -ot before -- keeps the flag value")
        path = os.path.join(tmp, "x", "p.json")
        check(pf.write(os.path.join(tmp, "y", "p.json"), {"bad": object()}) is False, "a value that cannot be written never raises")
        pf.write(path, rec2)
        pf.remove(path, rec2)
        check(not os.path.exists(path), "remove deletes the file this launcher wrote")
        pf.write(path, rec2)
        pf.remove(path, {"other": 1})
        check(os.path.exists(path), "remove keeps a file another launcher wrote")
        os.unlink(path)
        check(pf.write(path, {"schema": 1}) and json.load(open(path)) == {"schema": 1}, "write makes the folder and the file")
    print("plan file: all checks passed" if not bad else f"{bad} checks failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
