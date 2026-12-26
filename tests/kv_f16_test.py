#!/usr/bin/env python3
"""LAUNCHER-1354 (owner 2026-12-03): the KV cache is f16 by default at every context; q8_0 only when f16 cannot fit the GPU at all (row kv-fit of TOKEN_MODES).
Fake machines, a synthetic MoE header and a synthetic dense header (as tests/long_prompt_test.py and tests/dense_kv_fit_test.py); no model, no GPU.
   python3 tests/kv_f16_test.py
Pins (R21 review findings): F1 the dense ladder has its own row (kv8 lost does not turn it off); F3 MOE_CACHE_GPU_MIN_TOKENS=64 stays exactly where the old defaults set it;
F4/F5 the MoE fallback comes from the plan's own numbers (tune() hard_room_mib), the plan runs f16 first and tunes again with q8_0 only on a no-fit; F6/D3 the Windows
commit guard takes q8_0 last; F8 the same inputs always give the same KV type; the plan table says why."""
import os, re, struct, sys, tempfile
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
import sparsefile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import launch_plan_test as lp  # noqa: E402
import moe_cache_approx as ax  # noqa: E402
import gguf_plan as gp         # noqa: E402
import commit_guard as cg      # noqa: E402

GIB = 2**30
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def cmd(r):
    return next((l for l in (r["stdout"] + r["stderr"]).split("\n") if " -m " in l and "llama-server" in l), "")
def envs(r):
    return dict(re.findall(r'\$env:(\w+)="([^"]*)"', cmd(r)))
def text(r):
    return r["stdout"] + "\n" + r["stderr"]

def make_dense(path, n_layers=24, d=2048):
    def string(x):
        b = x.encode(); return struct.pack("<Q", len(b)) + b
    infos, off = [], 0
    def add(name, dims, ty, nbytes):
        nonlocal off
        infos.append((name, dims, ty, off)); off += (nbytes + 31) // 32 * 32
    add("token_embd.weight", [d, 32000], 1, d * 32000 * 2)
    for l in range(n_layers):
        add(f"blk.{l}.attn_q.weight", [d, d], 12, d // 256 * 144 * d)
        add(f"blk.{l}.ffn_up.weight", [d, 4 * d], 12, d // 256 * 144 * 4 * d)
    kv = [("general.architecture", 8, string("llama")), ("llama.block_count", 4, struct.pack("<I", n_layers)), ("llama.context_length", 4, struct.pack("<I", 262144)),
          ("llama.embedding_length", 4, struct.pack("<I", d)), ("llama.attention.head_count", 4, struct.pack("<I", 16)), ("llama.attention.head_count_kv", 4, struct.pack("<I", 4))]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv))
    for k, t, v in kv:
        head += string(k) + struct.pack("<I", t) + v
    for name, dims, ty, o in infos:
        head += string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", x) for x in dims) + struct.pack("<IQ", ty, o)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head); sparsefile.truncate(f, len(head) + off)

# --- the table ---
check(ax.token_mode("kv8")["status"] == "lost" and not ax.default_on("kv8"), "kv8 (q8_0 KV from 128k) is marked lost: not a default any more")
check(ax.token_mode("kv-fit")["status"] == "kept" and ax.default_on("kv-fit") and "fastest-default rule" in ax.token_mode("kv-fit")["reason"], "kv-fit (8-bit only when f16 cannot fit) is kept, and its reason names the owner's exception to R19")
check("not measured" in ax.token_mode("long-prompt")["what"].lower() and "not measured" in ax.token_mode("long-prompt")["reason"].lower(), "the long-prompt row says 'not measured' in its description and its reason")

with tempfile.TemporaryDirectory() as t:
    m = os.path.join(t, "synthetic-moe.gguf"); lp.make_synthetic_model(m)
    run = lambda *o, mach="win": lp.run_case(mach, ["--ram", "12", "--no-floor", *o], [], m, t)          # LAUNCHER-1646: the KV and long-prompt rules themselves (the floor on top: tests/floor_test.py)

    # --- default plans: f16 at every context, the long-prompt mode only 32k up to 128k ---
    r = {c: run("--ctx", str(c)) for c in (8192, 32768, 65536, 131072, 262144)}
    for c, x in r.items():
        check(x["rc"] == 0 and "-ctk" not in cmd(x) and "-ctv" not in cmd(x), f"default at {c}: no -ctk / -ctv (f16 KV cache)")
    check(" -ub 4096 " in cmd(r[32768]) + " " and " -ub 4096 " in cmd(r[65536]) + " ", "default at 32k and 64k: the long-prompt mode, -ub 4096 with the f16 KV cache")
    check(" -ub 4096 " not in cmd(r[131072]) + " " and " -ub 4096 " not in cmd(r[262144]) + " " and " -ub 4096 " not in cmd(r[8192]) + " ", "default at 8k, 128k and 256k: no long-prompt mode (as before)")
    lpline = " ".join(l for l in r[65536]["stdout"].splitlines() if "long-prompt mode" in l)
    check("NOT MEASURED" in lpline and "f16 KV cache" in lpline and "%" not in lpline and "may be slower" in lpline, "F-B: the long-prompt line says f16, NOT MEASURED, answers may be slower, and quotes no figure")
    check("q8_0" not in text(r[65536]).split("long-prompt mode", 1)[1].split("\n", 1)[0].replace("before 2026-12-03", ""), "...and does not say q8_0")

    # --- F3: MOE_CACHE_GPU_MIN_TOKENS=64 exactly where the old defaults set it (long-prompt mode and 128k+; never below 32k; never with --no-long-prompt) ---
    mt = lambda x: envs(x).get("MOE_CACHE_GPU_MIN_TOKENS")
    check([mt(r[c]) for c in (8192, 32768, 65536, 131072, 262144)] == [None, "64", "64", "64", "64"], f"MIN_TOKENS 64 at 8k/32k/64k/128k/256k = none/64/64/64/64 ({[mt(r[c]) for c in (8192, 32768, 65536, 131072, 262144)]})")
    nl = {c: run("--ctx", str(c), "--no-long-prompt") for c in (65536, 131072)}
    check(mt(nl[65536]) is None and mt(nl[131072]) is None and "-ctk" not in cmd(nl[131072]), "--no-long-prompt: no threshold, f16, at 64k and 128k (as before)")
    ex = {c: run("--ctx", str(c), "--exact") for c in (65536, 131072)}
    check(mt(ex[65536]) is None and mt(ex[131072]) is None and "-ctk" not in cmd(ex[131072]), "--exact: no threshold, f16")
    check(mt(run("--ctx", "65536", "--fast=kv")) == "64" and "-ctk q8_0 -ctv q8_0" in cmd(run("--ctx", "65536", "--fast=kv")), "--fast=kv at 64k: q8_0 KV and the threshold (opt-in works)")
    fk = run("--ctx", "131072", "--fast=kv")
    check("-ctk q8_0 -ctv q8_0" in cmd(fk) and "users report lower quality" in text(fk), "--fast=kv at 128k: q8_0 KV, with the Flash-Next quality warning (D4)")
    ap = run("--ctx", "131072", "--approx", "safe", "--approx-unverified", "--no-approx-canary")
    check("-ctk q8_0 -ctv q8_0" in cmd(ap), "--approx safe at 128k: q8_0 KV (opt-in works)")
    own = lp.run_case("win", ["--ram", "12", "--ctx", "131072"], ["-ctk", "f16", "-ctv", "f16"], m, t)
    check("-ctk q8_0" not in cmd(own) and (mt(own) is None or (mt(own) == "0" and "long-prompt GPU block off" in text(own))),
          "your own -ctk f16 stands (no 64-token threshold: as before; a 0 only where the floor switched the long-prompt block off, said in its line)")
    # the plan table says why
    pj = lp.run_case("win", ["--ram", "12", "--ctx", "131072"], [], m, t, flag="--plan-json")
    kvrow = re.search(r'"setting": "kv_type"[^}]*', pj["stdout"])
    check(kvrow is not None and "f16" in kvrow.group(0) and "owner 2026-12-03" in kvrow.group(0), "the plan table has a kv_type row: f16, with the reason")

    # --- F4/F5: the MoE fallback comes from the plan's own numbers; q8_0 only when f16 does not fit AT ALL ---
    def hard(free_gib, ctx, q8):
        t_ = gp.tune(m, ctx, free=free_gib * GIB, kv_q8=q8, want_cache=False)
        return t_["hard_room_mib"]
    ctx = 131072
    lo, hi = 0.3, 12.0
    check(hard(hi, ctx, False) >= 0 and hard(lo, ctx, False) < 0, "tune() reports hard_room_mib: positive on a big card, negative on a tiny one")
    # find the card size where f16 stops fitting (bisection on the planner's own number) and check the launcher flips there
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if hard(mid, ctx, False) < 0 else (lo, mid)
    edge = hi
    check(hard(edge, ctx, True) > hard(edge, ctx, False), "q8_0 leaves more room than f16 at the edge")
    above = lp.run_case("linux", ["--ram", "12", "--ctx", str(ctx), "--vram", f"{edge + 1.0:.3f}"], [], m, t)
    check("-ctk" not in cmd(above) and "does not fit the GPU at all" not in text(above), f"a card {edge + 1.0:.2f} GiB (f16 fits with room): f16, nothing said")
    # between the edge and the point where q8_0 fits nothing more is irrelevant: just below the edge f16 does not fit, q8_0 does (if q8_0 fits there)
    below_v = edge - 0.15
    below = lp.run_case("linux", ["--ram", "12", "--ctx", str(ctx), "--vram", f"{below_v:.3f}"], [], m, t)
    check(hard(below_v, ctx, False) < 0 and "-ctk q8_0 -ctv q8_0" in cmd(below) and "does not fit the GPU at all" in text(below) and "MiB short" in text(below),
          f"a card {below_v:.2f} GiB (f16 {hard(below_v, ctx, False)} MiB short): q8_0 KV cache, and the line says by how much")
    lp_row = re.search(r'"setting": "kv_type"[^}]*', lp.run_case("linux", ["--ram", "12", "--ctx", str(ctx), "--vram", f"{below_v:.3f}"], [], m, t, flag="--plan-json")["stdout"])
    check(lp_row is not None and "does not fit the GPU at all" in lp_row.group(0) and "kv-fit" in lp_row.group(0), "...and the plan table's kv_type row carries the same reason")
    check("-ctk" not in cmd(lp.run_case("linux", ["--ram", "12", "--ctx", str(ctx), "--vram", f"{below_v:.3f}", "--exact"], [], m, t)), "...--exact keeps f16 there")
    ownr = lp.run_case("linux", ["--ram", "12", "--ctx", str(ctx), "--vram", f"{below_v:.3f}"], ["-ctk", "f16", "-ctv", "f16"], m, t)
    check("-ctk q8_0" not in cmd(ownr) and "-ctk f16" in cmd(ownr), "...your own -ctk f16 stands there")
    tiny = lp.run_case("linux", ["--ram", "12", "--ctx", str(ctx), "--vram", "1.0"], [], m, t)
    check("-ctk" not in cmd(tiny) and "does not fit the GPU at all" not in text(tiny), "F-D (owner 'Full precision'): a card where even q8_0 does not fit: f16 stays (a MoE model takes q8_0 only when it fits)")
    # F-C: a no-fit card with --long-prompt: the lines say the KV type the plan really has (q8_0), never f16
    lpn = lp.run_case("linux", ["--ram", "12", "--ctx", "65536", "--vram", "3.0", "--long-prompt"], [], m, t)
    lpl = " ".join(l for l in text(lpn).splitlines() if "long-prompt" in l)
    check("-ctk q8_0" in cmd(lpn) and "f16 KV" not in lpl and "q8_0 KV cache stay" in lpl, "F-C: no-fit (q8_0) + --long-prompt: the long-prompt line says q8_0, not f16")
    # F-A: --fast=kv at 128k keeps the long-prompt -ub 4096 (as before)
    fk = lp.run_case("linux", ["--ram", "12", "--ctx", "131072", "--vram", "16", "--fast=kv", "--no-floor"], [], m, t)
    check(" -ub 4096 " in cmd(fk) + " " and "-ctk q8_0" in cmd(fk), "F-A: --fast=kv at 128k keeps -ub 4096 (the long-prompt mode with the user's 8-bit cache)")
    mgr = lp.run_case("linux", ["--ram", "12", "--ctx", str(ctx), "--vram", f"{below_v:.3f}", "--multi-gpu"], [], m, t)
    check("does not fit the GPU at all" not in text(mgr), "F9: --multi-gpu: one card's no-fit does not pick q8_0 (the cards' own plan decides)")
    again = lp.run_case("linux", ["--ram", "12", "--ctx", str(ctx), "--vram", f"{below_v:.3f}"], [], m, t)
    check(cmd(again) == cmd(below), "F8: the same inputs give the same command (the KV type is a function of the plan's numbers)")
    # losing expert layers to f16 is NOT a reason: a card where f16 fits but q8_0 would put more layers on the GPU stays f16
    mid_v = edge + 0.3
    mid_r = lp.run_case("linux", ["--ram", "12", "--ctx", str(ctx), "--vram", f"{mid_v:.3f}"], [], m, t)
    check("-ctk" not in cmd(mid_r), "D1: f16 fits (even with fewer expert layers on the GPU than q8_0 would give): f16 stays")
    # the kv-fit row gates it
    try:
        ax.token_mode("kv-fit")["status"] = "lost"
        off = lp.run_case("linux", ["--ram", "12", "--ctx", str(ctx), "--vram", f"{below_v:.3f}"], [], m, t)
        check("-ctk" not in cmd(off), "kv-fit marked lost: no fallback, f16 even when it does not fit")
    finally:
        ax.token_mode("kv-fit")["status"] = "kept"

    # --- F1: the dense ladder has its own row; kv8 lost (today's state) does not turn it off ---
    dm = os.path.join(t, "dense-7b-Q4.gguf"); make_dense(dm)
    dctx = 8192
    need = lambda q: gp.dense_gpu_fit(dm, dctx, 64 * GIB, q, 0.0, 0.0, 0.20)["need_gib"]
    f16n, q8n = need(False), need(True)
    drun = lambda vram, ctx_=dctx, *o: lp.run_case("linux", ["--ram", "12", "--vram", f"{vram:.3f}", "--ctx", str(ctx_), *o], [], dm, t)
    tight = drun((f16n + q8n) / 2)
    check(not ax.default_on("kv8") and "-ctk q8_0" in cmd(tight) and "q8_0 KV cache, which does" in text(tight), "F1: kv8 lost, dense f16 does not fit but q8_0 does: q8_0 KV (the 27B-at-64k case)")
    check("-ctk" not in cmd(drun(f16n + 1)), "dense, room for f16: f16, nothing said")
    check("-ctk" not in cmd(drun((f16n + q8n) / 2, dctx, "--exact")), "dense, --exact keeps f16")
    try:
        ax.token_mode("kv-fit")["status"] = "lost"
        check("-ctk" not in cmd(drun((f16n + q8n) / 2)), "kv-fit marked lost: the dense ladder is off too")
    finally:
        ax.token_mode("kv-fit")["status"] = "kept"
    # at 128k+ the dense ladder now runs too (before, the 128k default took q8_0 without asking): room for f16 -> f16
    big_f16 = gp.dense_gpu_fit(dm, 131072, 64 * GIB, False, 0.0, 0.0, 0.20)["need_gib"]
    big_q8 = gp.dense_gpu_fit(dm, 131072, 64 * GIB, True, 0.0, 0.0, 0.20)["need_gib"]
    check("-ctk" not in cmd(drun(big_f16 + 1, 131072)), "dense at 128k with room for f16: f16 (the old 128k default would have taken q8_0)")
    check("-ctk q8_0" in cmd(drun((big_f16 + big_q8) / 2, 131072)), "dense at 128k, f16 does not fit, q8_0 does: q8_0 (D2)")
    check("-ctk q8_0" in cmd(drun(big_q8 / 2, 131072)), "dense at 128k, even q8_0 spills: q8_0 anyway, the smaller spill (D2)")

# --- F6 / D3: the Windows commit guard takes the 8-bit KV cache LAST, after weights to RAM ---
src = open(os.path.join(HERE, "planner", "commit_guard.py")).read()
iw, iq = src.index("_more_weights_to_ram(f, cur, est, free, limit, windows)"), src.index('settle(dict(cur, kv_q8=True)')
check(iw < iq, "commit_guard.decide: the 'more weights in RAM' step comes before the q8_0 KV step")
check('ax.default_on("kv-fit")' in launcher_src.read_launcher_src().split("def commit_stage", 1)[1].split("def ", 1)[0], "commit_stage: allow_q8 follows the kv-fit row")

print("FAILED: " + "; ".join(fails) if fails else "kv_f16_test: all passed")
sys.exit(1 if fails else 0)
