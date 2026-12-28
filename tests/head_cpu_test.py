#!/usr/bin/env python3
"""LAUNCHER-1067: the output head (output.weight, or a tied model's token_embd copy that llama.cpp loads as the output layer) in the dense planners, and the opt-in
--head-cpu / MOE_CACHE_HEAD_CPU=1 that keeps it in host RAM before any FFN layer when the plan does not fit the GPU.
   python3 tests/head_cpu_test.py   (no model: sparse GGUF headers)"""
import os, re, struct, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(HERE, "tests"), os.path.join(HERE, "planner"), os.path.join(HERE, "bin")]
import sparsefile                     # noqa: E402
import launch_plan_test as lp         # noqa: E402
import gguf_plan as gp                # noqa: E402
import moe_cache as mc                # noqa: E402

GIB = 2**30
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def make_dense(path, tied, n_layers=48, d=4096, vocab=152064, interval=0):
    def string(x):
        b = x.encode(); return struct.pack("<Q", len(b)) + b
    infos, off = [], 0
    def add(name, dims, ty, nbytes):
        nonlocal off
        infos.append((name, dims, ty, off)); off += (nbytes + 31) // 32 * 32
    add("token_embd.weight", [d, vocab], 1, d * vocab * 2)
    for l in range(n_layers):
        add(f"blk.{l}.attn_q.weight", [d, d], 12, d // 256 * 144 * d)
        add(f"blk.{l}.ffn_up.weight", [d, 4 * d], 12, d // 256 * 144 * 4 * d)
    if not tied:
        add("output.weight", [d, vocab], 1, d * vocab * 2)
    kv = [("general.architecture", 8, string("llama")), ("llama.block_count", 4, struct.pack("<I", n_layers)), ("llama.context_length", 4, struct.pack("<I", 8192)),
          ("llama.embedding_length", 4, struct.pack("<I", d)), ("llama.attention.head_count", 4, struct.pack("<I", 32)), ("llama.attention.head_count_kv", 4, struct.pack("<I", 8))]
    if interval:
        kv.append(("llama.full_attention_interval", 4, struct.pack("<I", interval)))      # dense_ffn_split says no: the --fit branch places the layers
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv))
    for k, t, v in kv:
        head += string(k) + struct.pack("<I", t) + v
    for name, dims, ty, o in infos:
        head += string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", x) for x in dims) + struct.pack("<IQ", ty, o)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head); sparsefile.truncate(f, len(head) + off)

def cmdline(r):
    m = re.search(r"^.*llama-server\S* -m .*$", r["stdout"], re.M)
    return m.group(0) if m else ""

# output_head / head_cpu_rule on their own
h = gp.output_head([("token_embd.weight", 100), ("output.weight", 50)])
check(h == {"bytes": 50, "tensor": "output.weight", "tied": False}, "an untied model: the head is output.weight")
h = gp.output_head([("token_embd.weight", 100), ("blk.0.per_layer_token_embd.weight", 9)])
check(h == {"bytes": 100, "tensor": "token_embd.weight", "tied": True}, "a tied model: the head is the token_embd copy (per-layer tables are not it)")
check(gp.output_head([("blk.0.attn_q.weight", 5)])["bytes"] == 0, "no head tensor: 0 bytes")
rule = gp.head_cpu_rule("token_embd.weight")
check(rule == "^token_embd\\.weight$=CPU" and re.search(rule.split("=")[0], "token_embd.weight") and not re.search(rule.split("=")[0], "blk.0.per_layer_token_embd.weight"),
      "the -ot rule is anchored: it does not catch per-layer embedding tables")

with tempfile.TemporaryDirectory() as tmp:
    tied = os.path.join(tmp, "t", "tied-dense-Q4.gguf"); os.makedirs(os.path.dirname(tied)); make_dense(tied, True)
    untied = os.path.join(tmp, "u", "untied-dense-Q4.gguf"); os.makedirs(os.path.dirname(untied)); make_dense(untied, False)
    head_gib = 4096 * 152064 * 2 / GIB

    # the planners count a tied model's head on the GPU (it was taken off with the input embedding before)
    big = 64 * GIB
    ft, fu = gp.dense_gpu_fit(tied, 8192, big), gp.dense_gpu_fit(untied, 8192, big)
    check(ft and fu and abs(ft["model_gib"] - fu["model_gib"]) < 0.01, f"dense_gpu_fit: the tied and untied models weigh the same on the GPU (head counted; {ft['model_gib']:.2f} vs {fu['model_gib']:.2f} GiB)")
    st, su = gp.dense_ffn_split(tied, 8192, big), gp.dense_ffn_split(untied, 8192, big)
    check(st and su and abs(st["need_gib"] - su["need_gib"]) < 0.01, "dense_ffn_split: the same need for the tied and untied models")

    # head_cpu: only when the plan does not fit, and the head goes first
    need = fu["need_gib"] - fu["margin_gib"]
    free_short = (need - head_gib / 2) * GIB + 0.25 * GIB         # short by half a head: the head alone closes it
    off = gp.dense_gpu_fit(untied, 8192, free_short)
    on = gp.dense_gpu_fit(untied, 8192, free_short, head_cpu=True)
    check(not off["fits"] and on["fits"] and on["head_cpu"], "dense_gpu_fit: a plan short by half a head fits with --head-cpu, and says head_cpu")
    on_fit = gp.dense_gpu_fit(untied, 8192, big, head_cpu=True)
    check(on_fit["fits"] and not on_fit["head_cpu"], "dense_gpu_fit: a plan that fits keeps the head on the GPU even with --head-cpu")
    gap = big / GIB - su["free_gib"]                                # dense_ffn_split's own reporting gap and need (its constants differ from dense_gpu_fit's)
    f_short = (su["need_gib"] - head_gib / 2 + gap) * GIB
    s_off = gp.dense_ffn_split(untied, 8192, f_short)
    s_on = gp.dense_ffn_split(untied, 8192, f_short, head_cpu=True)
    check(s_off["n_off"] and s_off["n_off"] > 0, f"dense_ffn_split without --head-cpu: FFN layers go to RAM ({s_off['n_off']})")
    check(s_on["head_cpu"] and s_on["n_off"] == 0, "dense_ffn_split with --head-cpu: the head alone closes the gap, no FFN layer goes to RAM")
    free_more = (su["need_gib"] - head_gib - 0.3 + gap) * GIB      # short by a head and 0.3 GiB more
    s2 = gp.dense_ffn_split(untied, 8192, free_more, head_cpu=True)
    s2off = gp.dense_ffn_split(untied, 8192, free_more)
    check(s2["head_cpu"] and 0 < s2["n_off"] < s2off["n_off"], f"dense_ffn_split: head first, then fewer FFN layers ({s2['n_off']} vs {s2off['n_off']})")

    # LAUNCHER-1889: on by default; the FFN plan moves the head only when the FFN weights it replaces are at least its size ("auto"); --head-cpu moves it whenever the plan does not fit
    a_auto = gp.dense_ffn_split(untied, 8192, f_short, head_cpu="auto")
    check(not a_auto["head_cpu"] and a_auto["n_off"] == s_off["n_off"] and "read less from RAM per token than the head" in a_auto.get("head_skip_why", ""),
          f"auto: short by half a head, the FFN move ({s_off.get('off_gib', 0):.2f} GiB) is smaller than the head ({head_gib:.2f} GiB): FFN weights go, the head stays, and why")
    src_gp = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "planner", "gguf_plan.py")).read()
    check("with_head = head[\"bytes\"] + c1" in src_gp, "critic a42560d4 F2: the auto rule compares the FFN-only move with the head PLUS the FFN still needed after it")
    a2 = gp.dense_ffn_split(untied, 8192, free_more, head_cpu="auto")
    check(a2["head_cpu"] and a2["n_off"] == s2["n_off"], "auto: short by more than a head: the head goes first, like --head-cpu")
    # the launcher: the anchored -ot rule and its start line; --no-head-cpu, MOE_CACHE_HEAD_CPU=0 and --exact win; MoE: nothing said unless you asked
    vram = f"{(need - head_gib / 2) + 0.25:.2f}"
    run = lambda model, opts: lp.run_case("linux", ["--vram", vram, "--ram", "24"] + opts, [], model, tmp)
    r0 = run(untied, [])
    check("output\\.weight" not in cmdline(r0) and "ffn_(up|down|gate|gate_up)" in cmdline(r0) and "output head: the output head stays where llama.cpp puts it (the FFN weights that close the gap" in r0["stdout"],
          "default, short by half a head: FFN weights to RAM, the head stays, one line says why (the half-head rule)")
    r0b = lp.run_case("linux", ["--vram", f"{float(vram) - head_gib:.2f}", "--ram", "24"], [], untied, tmp)
    check("^output\\.weight$=CPU" in cmdline(r0b) and "output head in host RAM (on by default for a dense model that does not fit the GPU): output.weight" in r0b["stdout"],
          "default, short by more than a head: the head rule and the on-by-default line")
    # critic a42560d4 F1: the band where f16 spills and q8_0 fits: the KV ladder picks q8_0 and the head stays on the GPU (it was sized at the f16 rung and moved)
    nq = lambda q: gp.dense_gpu_fit(untied, 8192, 64 * GIB, q, 0.0, 0.0, 0.20)["need_gib"]
    vb = (nq(False) + nq(True)) / 2
    rq = lp.run_case("linux", ["--vram", f"{vb:.3f}", "--ram", "24", "--ctx", "8192"], [], untied, tmp)
    check("-ctk q8_0" in cmdline(rq) and "output\\.weight$=CPU" not in cmdline(rq) and "output head in host RAM" not in rq["stdout"],
          f"f16 spills, q8_0 fits (--vram {vb:.2f}): q8_0 KV and the head stays on the GPU (KV picked first)")
    rq2 = lp.run_case("linux", ["--vram", f"{vb:.3f}", "--ram", "24", "--ctx", "8192"], [], tied, tmp)
    check("-ctk q8_0" in cmdline(rq2) and "token_embd\\.weight$=CPU" not in cmdline(rq2), "the same band, tied model: q8_0 and no head rule")
    r1 = run(untied, ["--head-cpu"])
    c1 = cmdline(r1)
    check("^output\\.weight$=CPU" in c1 and "output head in host RAM (--head-cpu): output.weight" in r1["stdout"], "--head-cpu: the -ot rule for output.weight and its start line")
    check("ffn_(up|down|gate|gate_up)" not in c1, "--head-cpu: the head alone closes the gap, no FFN-in-RAM rule")
    rt = run(tied, ["--head-cpu"])
    check("^token_embd\\.weight$=CPU" in cmdline(rt) and "tied to the input embedding" in rt["stdout"], "a tied model: the rule names token_embd.weight and the line says it is tied")
    os.environ["MOE_CACHE_HEAD_CPU"] = "1"
    try:
        re_ = lp.run_case("linux", ["--vram", vram, "--ram", "24"], [], untied, tmp, call=lambda: os.environ.__setitem__("MOE_CACHE_HEAD_CPU", "1"))
    finally:
        os.environ.pop("MOE_CACHE_HEAD_CPU", None)
    check("^output\\.weight$=CPU" in cmdline(re_), "MOE_CACHE_HEAD_CPU=1 turns it on like --head-cpu")
    try:
        r_off = lp.run_case("linux", ["--vram", f"{float(vram) - head_gib:.2f}", "--ram", "24"], [], untied, tmp, call=lambda: os.environ.__setitem__("MOE_CACHE_HEAD_CPU", "0"))
    finally:
        os.environ.pop("MOE_CACHE_HEAD_CPU", None)
    check("output\\.weight$=CPU" not in cmdline(r_off), "MOE_CACHE_HEAD_CPU=0 turns the default off")
    rn = run(untied, ["--head-cpu", "--no-head-cpu"])
    check("output\\.weight$=CPU" not in cmdline(rn) and "--no-head-cpu wins" in rn["stdout"] + rn.get("stderr", ""), "--no-head-cpu wins over --head-cpu, and the conflict line says so")
    rx = run(untied, ["--head-cpu", "--exact"])
    check("output\\.weight$=CPU" not in cmdline(rx), "--exact turns it off")
    rb = lp.run_case("linux", ["--vram", "64", "--ram", "24", "--head-cpu"], [], untied, tmp)
    check("output\\.weight$=CPU" not in cmdline(rb) and "the output head stays where llama.cpp puts it (the model and its KV cache fit the GPU)" in rb["stdout"],
          "--head-cpu with room to spare: no rule, a line says why")
    # critic 9bea912e F2: the --fit branch (no FFN-in-RAM plan) sizes with dense_gpu_fit_pair, which must still return a plan with --head-cpu on
    hyb = os.path.join(tmp, "h", "hybrid-dense-Q4.gguf"); os.makedirs(os.path.dirname(hyb)); make_dense(hyb, False, interval=4)
    rf = lp.run_case("linux", ["--vram", "3.0", "--ram", "24", "--head-cpu", "--ctx", "8192"], [], hyb, tmp)      # need 3.85 GiB with the head, 2.68 without
    check("^output\\.weight$=CPU" in cmdline(rf) and "no dense GPU plan was made" not in rf["stdout"], "--fit branch: --head-cpu adds the head rule (the fit pair still sizes the plan)")
    import types
    a_ = types.SimpleNamespace(vram=3.0, gpu_margin=None, ub="auto", plan_ub=None, head_cpu=True, exact=False, no_head_cpu=False)
    pair = mc.dense_gpu_fit_pair(a_, hyb, 8192, None, head=True)
    check(pair is not None and pair[0] is not None and pair[0].get("head_cpu"), "dense_gpu_fit_pair(head=True) with --head-cpu returns the ladder (no swallowed TypeError) and moves the head")
    pair0 = mc.dense_gpu_fit_pair(a_, hyb, 8192, None)
    check(pair0 is not None and not pair0[0].get("head_cpu") and not pair0[0]["fits"],
          "LAUNCHER-1889: without head=True (the KV ladder, the -ub rule, MTP, the tuner) the head stays on the GPU in the sizing: moving it never changes the KV type picked")
    rfd = lp.run_case("linux", ["--vram", "3.0", "--ram", "24", "--ctx", "8192"], [], hyb, tmp)
    check("^output\\.weight$=CPU" in cmdline(rfd) and "on by default for a dense model that does not fit the GPU" in rfd["stdout"], "--fit branch, default: the head rule (a layer split would move whole layers)")
    # LAUNCHER-1916: llama.cpp's --fit refuses to run beside any -ot (b13565 fit.cpp "tensor_buft_overrides already set by user, abort") and then loads every layer on the GPU,
    # so the head rule on this path comes only with a plan of ours that fits every layer, and with -ngl 999; otherwise no rule and --fit runs
    for rr_case, what in ((rf, "--head-cpu"), (rfd, "default")):
        c_ = cmdline(rr_case)
        check(" -ngl 999" in c_ and " -fitt " not in c_ and "every layer on the GPU (-ngl 999) with the output head in host RAM: our plan needs" in rr_case["stdout"]
              and "llama.cpp's --fit is off for this start" in rr_case["stdout"] and "llama.cpp's --fit places the layers by free GPU memory" not in rr_case["stdout"],
              f"LAUNCHER-1916, --fit branch, the head closes the gap ({what}): -ngl 999 with the head rule, no --fit-target, and the line says this plan places the layers, --fit is off")
    for opts_, what in ((["--head-cpu"], "--head-cpu"), ([], "default")):
        rs = lp.run_case("linux", ["--vram", "2.2", "--ram", "24", "--ctx", "8192"] + opts_, [], hyb, tmp)      # 2.68 GiB needed even without the head: it cannot close the gap
        c_ = cmdline(rs)
        parts = [("no head rule", "output\\.weight$=CPU" not in c_), ("no -ngl", " -ngl " not in c_), ("no -ot of ours", " -ot " not in c_),          # (the test's llama-server has no --fit-target, so no -fitt: its own margin, said in the --fit line)
                 ("--fit line", "llama.cpp's --fit places the layers by free GPU memory" in rs["stdout"]),
                 ("why line", "stays where llama.cpp's --fit puts it: even with the head in host RAM" in rs["stdout"]), ("no head-moved line", "output head in host RAM (" not in rs["stdout"])]
        bad = [n for n, ok in parts if not ok]
        lines_ = [l for l in rs["stdout"].splitlines() if "head" in l or "--fit" in l or "dense model" in l]
        check(not bad, f"LAUNCHER-1916, --fit branch, short by more than the head ({what}): no head rule (it would turn --fit off and spill), --fit runs, one line says why"
              + (f" [failed: {bad}; command: {c_[-300:]}; lines: {lines_}]" if bad else ""))
    ru = lp.run_case("linux", ["--vram", "3.0", "--ram", "24", "--ctx", "8192"], ["-ot", "blk\\.3\\.ffn_up\\.weight=CPU"], hyb, tmp)
    check("output\\.weight$=CPU" not in cmdline(ru) and "your -ot after -- turns llama.cpp's --fit off" in ru["stdout"] and "llama.cpp's --fit places the layers by free GPU memory" not in ru["stdout"],
          "LAUNCHER-1916: your own -ot on the --fit branch: no head rule of ours, and one line says your -ot turns --fit off (never 'llama.cpp's --fit places the layers')")
    # critic ffff126a F1: a vision projector sits in the same VRAM (the FFN path counts it; dense_gpu_fit does not): the head plan counts it too
    hv = os.path.join(tmp, "hv", "hybrid-dense-Q4.gguf"); os.makedirs(os.path.dirname(hv)); make_dense(hv, False, interval=4)
    pj = os.path.join(tmp, "hv", "mmproj-hybrid-f16.gguf"); open(pj, "wb").write(b"GGUF"); sparsefile.truncate_path(pj, 600 * 2**20)
    rv = lp.run_case("linux", ["--vram", "3.0", "--ram", "24", "--ctx", "8192", "--mmproj", "auto"], [], hv, tmp)      # 2.68 GiB + 0.6 GiB projector + 0.47 GiB headroom > 3.0
    check("output\\.weight$=CPU" not in cmdline(rv) and " -ngl " not in cmdline(rv) and "and the vision projector need" in rv["stdout"] and "mmproj-hybrid-f16.gguf" in cmdline(rv),
          "critic ffff126a F1: with a vision projector the head plan counts it: short with it, so no head rule and no -ngl 999; --fit places the layers, one line says why")
    # critic ffff126a N1: an out-of-memory re-plan of our head plan goes back to --fit (no FFN rule that would replace the head rule and keep -ngl 999)
    hcmd = ["ls", "-m", hyb, "-c", "8192", "-fa", "on", "-ot", "^output\\.weight$=CPU", "-ngl", "999"]
    new_, what_ = mc.dense_oom_replan(hcmd, hyb, 8192, True, 2.0 * GIB, 0.25)
    check(new_ is not None and "-ot" not in new_ and "-ngl" not in new_ and "--fit places the layers" in what_ and mc.DENSE_PLACEMENT_WATCH[0] == "llama.cpp's --fit",
          f"critic ffff126a N1: the re-plan drops the head rule and -ngl 999, --fit places the layers, the read-back says --fit ({what_})")
    mc.DENSE_PLACEMENT_WATCH[0] = False
    rn9 = lp.run_case("linux", ["--vram", "3.0", "--ram", "24", "--ctx", "8192", "--no-head-cpu"], [], hyb, tmp)
    check("output\\.weight$=CPU" not in cmdline(rn9) and " -ngl " not in cmdline(rn9) and "llama.cpp's --fit places the layers by free GPU memory" in rn9["stdout"],
          "LAUNCHER-1916: --no-head-cpu on the --fit branch: --fit places the layers, as before")
    # LAUNCHER-1889 (rule 8): the RAM check counts what goes to RAM by rule: the head on the --fit path, FFN weights plus the head on the FFN path
    seen = []
    orig_warn = mc.dense_weights_ram_warn
    mc.dense_weights_ram_warn = lambda gib, *a, **k: seen.append(round(gib, 3))
    try:
        lp.run_case("linux", ["--vram", "3.0", "--ram", "24", "--ctx", "8192"], [], hyb, tmp)
        fit_seen = list(seen); seen.clear()
        lp.run_case("linux", ["--vram", f"{float(vram) - head_gib:.2f}", "--ram", "24"], [], untied, tmp)
        ffn_head_seen = list(seen); seen.clear()
        run(untied, [])
        ffn_seen = list(seen)
    finally:
        mc.dense_weights_ram_warn = orig_warn
    hh = 4096 * 152064 * 2 / GIB
    check(fit_seen and fit_seen[-1] >= hh - 0.01, f"RAM check, --fit path with the head rule: counts at least the head ({fit_seen} GiB, head {hh:.3f}); it was never called")
    check(ffn_head_seen and all(x > hh for x in ffn_head_seen), f"RAM check, FFN path, the head and FFN weights: counts both, more than the head alone ({ffn_head_seen}, head {hh:.3f})")
    check(ffn_seen and ffn_seen[-1] > 0, f"RAM check, FFN path with FFN weights in RAM: called with their size ({ffn_seen}; it had no RAM check)")
    # measured records (LAUNCHER-1131) stay in use with the default on: a load that kept the head in RAM stores it and the measured need adds it back
    import real_room as rr_
    rec = {"model_mib": 1000.0, "kv_mib": 100.0, "compute_mib": 300.0, "ub": 512, "head_cpu_mib": 600.0}
    check(abs(rr_.measured_need_gib(rec, 512, 0.2)[0] - (1000 + 600 + 100 + 300) / 1024) < 1e-6, "measured_need_gib adds back the head a load kept in RAM (the all-on-GPU need)")
    check(rr_.head_cpu_mib(["ls", "-m", untied, "-ot", "^output\\.weight$=CPU"], untied) > 0 and rr_.head_cpu_mib(["ls", "-m", untied], untied) == 0
          and rr_.head_cpu_mib(["ls", "-m", untied, "-ot", "blk\\.(3)\\.ffn_(up|down|gate|gate_up)\\.weight=CPU,^output\\.weight$=CPU"], untied) > 0,
          "head_cpu_mib: the head's MiB when the command has our head rule (alone or after an FFN rule), 0 without it")
    check(rr_.head_cpu_mib(["ls", "-m", untied, "-ot", "output.weight=CPU"], untied) > 0 and rr_.head_cpu_mib(["ls", "-m", untied, "-ot", "blk\\.3\\.ffn_up\\.weight=CPU"], untied) == 0,
          "critic a42560d4 N1: your own unanchored -ot for the head counts too; a rule that does not match the head does not")
    check(rr_.MEASURE_VERSION >= 3, "the measurement version moved on, so a version-2 record that may hide a head-in-RAM load is not read")
    src_dw = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bin", "mcinc_draftwrap.py")).read()
    check("ms = [None] * len(rungs)" not in src_dw, "dense_gpu_fit_pair no longer throws the measured figures away when the head rule is on")
    # the placement line counts every mapped range: the token embedding and the head are two CPU_Mapped lines in one load pass
    b = rr_.parse_load_buffers(["load_tensors: offloaded 0/67 layers to GPU", "load_tensors:   CPU_Mapped model buffer size =     0.00 MiB",
                                "load_tensors: offloaded 67/67 layers to GPU", "load_tensors:   CPU_Mapped model buffer size =   682.03 MiB",
                                "load_tensors:      Vulkan0 model buffer size = 11893.00 MiB", "load_tensors:   CPU_Mapped model buffer size =   521.00 MiB"])
    check(abs(b["cpu"]["model"] - 1203.03) < 0.01 and b["gpu"]["model"] == 11893.0, f"parse_load_buffers sums the mapped ranges of the last pass ({b['cpu']}; it kept only the last line: 521)")
    moe = os.path.join(tmp, "m", "synthetic-moe.gguf"); os.makedirs(os.path.dirname(moe)); lp.make_synthetic_model(moe)
    rm = lp.run_case("linux", ["--vram", "8", "--head-cpu"], [], moe, tmp)
    check("not used on a MoE model" in rm["stdout"] and "output\\.weight$=CPU" not in cmdline(rm), "a MoE model with --head-cpu: not used, a line says why")
    rm0 = lp.run_case("linux", ["--vram", "8"], [], moe, tmp)
    check("output head" not in rm0["stdout"] and "--head-cpu" not in rm0["stdout"] and "output\\.weight$=CPU" not in cmdline(rm0), "a MoE model by default: no head rule and no head line")
print("head_cpu_test: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
