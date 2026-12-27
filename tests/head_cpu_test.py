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

    # the launcher: --head-cpu adds the anchored -ot rule, says so; off by default, --no-head-cpu and --exact win; MoE says why not
    vram = f"{(need - head_gib / 2) + 0.25:.2f}"
    run = lambda model, opts: lp.run_case("linux", ["--vram", vram, "--ram", "24"] + opts, [], model, tmp)
    r0 = run(untied, [])
    check("output\\.weight" not in cmdline(r0) and "--head-cpu" not in r0["stdout"], "default: no head rule, no --head-cpu line (opt-in)")
    r1 = run(untied, ["--head-cpu"])
    c1 = cmdline(r1)
    check("^output\\.weight$=CPU" in c1 and "--head-cpu (opt-in, not measured): the output head (output.weight" in r1["stdout"], "--head-cpu: the -ot rule for output.weight and its start line")
    check("ffn_(up|down|gate|gate_up)" not in c1, "--head-cpu: the head alone closes the gap, no FFN-in-RAM rule")
    rt = run(tied, ["--head-cpu"])
    check("^token_embd\\.weight$=CPU" in cmdline(rt) and "tied to the input embedding" in rt["stdout"], "a tied model: the rule names token_embd.weight and the line says it is tied")
    os.environ["MOE_CACHE_HEAD_CPU"] = "1"
    try:
        re_ = lp.run_case("linux", ["--vram", vram, "--ram", "24"], [], untied, tmp, call=lambda: os.environ.__setitem__("MOE_CACHE_HEAD_CPU", "1"))
    finally:
        os.environ.pop("MOE_CACHE_HEAD_CPU", None)
    check("^output\\.weight$=CPU" in cmdline(re_), "MOE_CACHE_HEAD_CPU=1 turns it on like --head-cpu")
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
    pair = mc.dense_gpu_fit_pair(a_, hyb, 8192, None)
    check(pair is not None and pair[0] is not None and pair[0].get("head_cpu"), "dense_gpu_fit_pair with --head-cpu returns the ladder (no swallowed TypeError) and moves the head")
    moe = os.path.join(tmp, "m", "synthetic-moe.gguf"); os.makedirs(os.path.dirname(moe)); lp.make_synthetic_model(moe)
    rm = lp.run_case("linux", ["--vram", "8", "--head-cpu"], [], moe, tmp)
    check("not used on a MoE model" in rm["stdout"] and "output\\.weight$=CPU" not in cmdline(rm), "a MoE model: not used, a line says why")
print("head_cpu_test: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
