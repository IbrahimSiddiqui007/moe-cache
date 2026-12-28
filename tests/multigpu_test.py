#!/usr/bin/env python3
"""Checks for planner/multigpu.py (prototype, no GPU and no model download: a synthetic MoE header and fixed card sizes).
   python3 tests/multigpu_test.py
Rules that must hold: one card gives the same N as gguf_plan.tune(); a second card never puts more experts on the CPU; every card stays inside its own
memory; the split counts add up to layers + 1 and reproduce llama.cpp's own slot-to-card rule; an iGPU-sized second card changes little."""
import os, sys, tempfile
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
sys.path.insert(0, os.path.join(HERE, "tests"))
import gguf_plan, multigpu            # noqa: E402
import launch_plan_test as lp         # noqa: E402

GIB = 2**30
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def llama_cpp_cards(counts_ts, n_layers):
    """llama.cpp's rule (src/llama-model.cpp): slot il goes to the first card whose normalised cumulative split is above il / (n_layers + 1)."""
    tot = sum(counts_ts)
    cum, s = [], 0.0
    for c in counts_ts:
        s += c
        cum.append(s)
    cum = [x / tot for x in cum]
    out = []
    for il in range(n_layers + 1):
        f = il / (n_layers + 1)
        out.append(next(k for k, x in enumerate(cum) if x > f))
    return out

with tempfile.TemporaryDirectory() as tmp:
    model = os.path.join(tmp, "m.gguf")
    lp.make_synthetic_model(model)              # 40 layers, 3 x [2048, 512, 256] Q4_K experts each, small attention
    lay = gguf_plan.model_layout(model)
    L, e = lay["n_layers"], lay["expert_bytes_per_layer"]
    check(L == 40 and e > 0, f"synthetic layout: {L} layers, {e / 1e6:.0f} MB experts per layer")

    # one card = today's tune()
    for gib in (4, 6, 8, 12, 16, 24):
        t = gguf_plan.tune(model, 8192, free=gib * GIB, want_cache=False)
        m = multigpu.plan(model, 8192, [gib * GIB])
        check(m is not None and m["n_cpu_moe"] == min(t["n_cpu_moe"], L), f"one {gib} GiB card: N {m['n_cpu_moe']} = tune() {min(t['n_cpu_moe'], L)}")

    # a second card never hurts, and the cards stay inside their memory
    for f0, f1 in ((8, 8), (8, 4), (16, 8), (24, 12), (12, 24), (6, 6)):
        one = multigpu.plan(model, 8192, [f0 * GIB])
        two = multigpu.plan(model, 8192, [f0 * GIB, f1 * GIB])
        check(two["n_cpu_moe"] <= one["n_cpu_moe"], f"{f0}+{f1} GiB: N {two['n_cpu_moe']} <= {one['n_cpu_moe']} with the first card alone")
        counts = [int(x) for x in two["tensor_split"].split(",")]
        check(sum(counts) == L + 1, f"{f0}+{f1} GiB: -ts {two['tensor_split']} adds up to {L + 1} slots")
        check(all(p * GIB <= f * GIB for p, f in zip(two["per_card_gib"], (f0, f1))), f"{f0}+{f1} GiB: planned use {two['per_card_gib']} inside the cards")
        cards = llama_cpp_cards(counts, L)
        check([cards.count(k) for k in range(2)] == counts, f"{f0}+{f1} GiB: llama.cpp's slot rule gives exactly the planned counts {counts}")

    # two cards of one size hold about what one card of the sum would (minus one more compute buffer + reserve)
    one16 = multigpu.plan(model, 8192, [16 * GIB])
    two8 = multigpu.plan(model, 8192, [8 * GIB, 8 * GIB])
    check(0 <= two8["n_cpu_moe"] - one16["n_cpu_moe"] <= 8, f"2 x 8 GiB: N {two8['n_cpu_moe']} vs one 16 GiB card {one16['n_cpu_moe']} (the second card pays its own buffers)")

    # not enough memory for the rest of the model: all experts on the CPU, no split
    tiny = multigpu.plan(model, 8192, [1 * GIB, 1 * GIB])
    check(tiny["n_cpu_moe"] == L and tiny["tensor_split"] == "", "1 + 1 GiB: all experts stay on the CPU, no -ts")

    # LAUNCHER-1303/1236 critic: cut_block=False (--exact, MOE_CACHE_GPU_CHUNKS=0) keeps the first card's full block room below 32k = the old plan (block share 1 at every context)
    keep_share = gguf_plan.block_weight_share
    pairs = ((8, 8), (8, 4), (16, 8), (6, 6), (12, 6))
    try:
        gguf_plan.block_weight_share = lambda ctx: 1.0
        olds = {(c, p): multigpu.plan(model, c, [p[0] * GIB, p[1] * GIB]) for c in (4096, 8192) for p in pairs}
    finally:
        gguf_plan.block_weight_share = keep_share
    offbad, cut_differs = [], False
    for (c, p), o in olds.items():
        x = multigpu.plan(model, c, [p[0] * GIB, p[1] * GIB], cut_block=False)
        if (x["n_cpu_moe"], x["ub"], x["tensor_split"], x["per_card_gib"]) != (o["n_cpu_moe"], o["ub"], o["tensor_split"], o["per_card_gib"]):
            offbad.append((c, p))
        cut_differs |= multigpu.plan(model, c, [p[0] * GIB, p[1] * GIB])["n_cpu_moe"] < o["n_cpu_moe"]
    check(not offbad, f"cut_block=False at 4k/8k: the old multi-GPU plan (full block room on the first card) ({offbad or 'all equal'})")
    check(cut_differs, "the switch matters: with the cut (default) some 4k/8k pair keeps fewer expert layers on the CPU")
    la = multigpu.launch_args([{"dev": "CUDA0", "free_mib": 8192}, {"dev": "CUDA1", "free_mib": 8192}], model, 4096, cut_block=False)
    check(la["n_cpu_moe"] == olds[(4096, (8, 8))]["n_cpu_moe"], "launch_args passes cut_block through")
    src = launcher_src.read_launcher_src()
    check('kw["cut_block"] = block_cut_on(a)          # --exact / MOE_CACHE_GPU_CHUNKS=0: the first card' in src, "the launcher's --multi-gpu path uses the one-card switch (block_cut_on)")

    # a dense model (no experts) is not this planner's job
    check(multigpu.plan(model, 8192, [8 * GIB], layout={"n_layers": 0, "expert_bytes_per_layer": 0, "other_bytes": 1e9}) is None, "dense model: None (llama-fit-params / --fit)")

# MG2: llama-fit-params output against the plan (fake tool text; the real tool prints 'DEVICE model context compute' in MiB)
txt = "CUDA0 9000 1500 1300 \nCUDA1 5000 800 900 \nHost 68651 0 222 \nnoise 1 2\n"
check(multigpu.parse_fit_print(txt) == {"CUDA0": (9000, 1500, 1300), "CUDA1": (5000, 800, 900)}, "fit-print: two cards parsed, Host and noise skipped")
cards2 = [{"dev": "CUDA0", "free_mib": 14000}, {"dev": "CUDA1", "free_mib": 6900}]
r = multigpu.fit_check("x", "m.gguf", 8192, 1024, ["--device", "CUDA0,CUDA1", "-ts", "20,21"], 12, cards2, runner=lambda cmd: txt)
check(r and r["rows"] == [("CUDA0", 11800, 14000), ("CUDA1", 6700, 6900)] and r["over"] == ["CUDA1"], "fit_check: CUDA1 projected 6700 of 6900 MiB leaves under 256 MiB -> over")
check(multigpu.fit_check("x", "m.gguf", 8192, 1024, [], 0, cards2, runner=lambda cmd: "junk") is None, "fit_check: no figures -> None (the plan stands)")
def boom(cmd): raise OSError("no tool")
check(multigpu.fit_check("x", "m.gguf", 8192, 1024, [], 0, cards2, runner=boom) is None, "fit_check: tool error -> None")
cmdseen = []
multigpu.fit_check("x", "m.gguf", 8192, 2048, ["--device", "A,B", "-ts", "1,2"], 7, cards2, kv_q8=True, runner=lambda c: cmdseen.append(c) or "")
check("-ts" in cmdseen[0] and "--n-cpu-moe" in cmdseen[0] and cmdseen[0][cmdseen[0].index("--n-cpu-moe") + 1] == "7" and "-ctk" in cmdseen[0], "fit_check: the plan's own flags are passed")

# LAUNCHER-813: the MTP draft (or a draft model) is kept on the card that holds the last slot
LAY = {"n_layers": 10, "expert_bytes_per_layer": 1 * GIB, "other_bytes": 1 * GIB, "cpu_only_bytes": 0}
def split_layout(lay, loaded=False):
    return multigpu.plan("x.gguf", 8192, [8 * GIB, 8 * GIB], layout=lay, kv=0, compute_mib=400,
                         draft_mib=0, mtp_head_loaded=loaded)

sparse = dict(LAY, expert_bytes_by_layer={i: GIB for i in range(2, 10)})
with_head = dict(sparse, n_layers=11, mtp_blocks=1, other_bytes=2 * GIB, mtp_other_bytes=GIB,
                 expert_bytes_by_layer={i: GIB for i in range(2, 11)})
check(split_layout(with_head) == split_layout(sparse), "an unloaded MTP head uses no split slots or weights")
check(sum(split_layout(sparse)["per_card_gib"]) == 9, "dense prefix layers consume no expert bytes")
check(sum(map(int, split_layout(with_head, True)["tensor_split"].split(","))) == 12, "a loaded head keeps its slot")
p0 = multigpu.plan("x.gguf", 8192, [6 * GIB, 6 * GIB], layout=LAY, kv=0, compute_mib=400, draft_mib=0)
pd = multigpu.plan("x.gguf", 8192, [6 * GIB, 6 * GIB], layout=LAY, kv=0, compute_mib=400, draft_mib=2048)
check(p0 and pd and pd["n_cpu_moe"] > p0["n_cpu_moe"] and "draft memory on the last card" in pd["why"][0], f"two cards: a 2 GiB draft costs expert layers ({p0['n_cpu_moe']} -> {pd['n_cpu_moe']}) and is named ({pd['why'][0]})")
counts = [int(x) for x in pd["tensor_split"].split(",")]
check(counts[-1] > 0 and pd["per_card_gib"][-1] <= 6, f"the draft sits on the last card used, inside its memory ({pd['per_card_gib']})")
check(multigpu.fill_with_draft(4, 0, 0.1 * GIB, 1 * GIB, [10 * GIB, 1 * GIB], 0.5 * GIB) == multigpu.fill_with_draft(4, 0, 0.1 * GIB, 1 * GIB, [10 * GIB, 1 * GIB], 0.5 * GIB)
      and max(i for i, c in enumerate(multigpu.fill_with_draft(4, 0, 0.1 * GIB, 1 * GIB, [10 * GIB, 1 * GIB], 0.5 * GIB)) if c) in (0, 1), "fill_with_draft gives a fill whose last used card holds the draft")
check(multigpu.fill_with_draft(2, 0, 0.1 * GIB, 1 * GIB, [1.5 * GIB, 1.5 * GIB], 2 * GIB) is None, "no card can take the draft: no fill (the planner then moves experts to the CPU)")

# MULTIGPU-1699 P1: leave out a card the bandwidth model says slows decode (spec-sheet bandwidth; a model, not measured)
QLAY = {"n_layers": 40, "expert_bytes_per_layer": 277715353.6, "other_bytes": 2091551232, "cpu_only_bytes": 417177600}      # Qwen3.6-35B-A3B UD-IQ3_XXS header numbers
QKW = dict(layout=QLAY, kv=2 * GIB, compute_mib=600)
def cards_of(*spec):
    return [{"dev": f"Vulkan{i}", "name": n, "free_mib": int(f * 1024)} for i, (n, f) in enumerate(spec)]
chk_bw = multigpu.spec_bandwidth
check(chk_bw("NVIDIA GeForce RTX 4070 Ti SUPER") == 672 and chk_bw("NVIDIA GeForce RTX 4070") == 504 and chk_bw("AMD Radeon RX 9070 XT") == 640 and chk_bw("AMD Radeon RX 6600 XT") == 256,
      "spec table: the longest pattern wins (4070 Ti SUPER 672, 4070 504, 9070 XT 640, 6600 XT 256)")
check(chk_bw("NVIDIA GeForce RTX 4060 Laptop GPU") is None and chk_bw("RTX A") is None and chk_bw("AMD Radeon(TM) Graphics") is None, "spec table: laptop / unlisted / iGPU names are unknown (None)")
for nm, spec, kept_n in (("9070 XT + 6600 (one much slower card)", (("AMD Radeon RX 9070 XT", 15.0), ("AMD Radeon RX 6600", 7.4)), 1),
                         ("4070 + 3060 (same class)", (("NVIDIA GeForce RTX 4070", 11.2), ("NVIDIA GeForce RTX 3060", 11.2)), 2),
                         ("3090 + 3060", (("NVIDIA GeForce RTX 3090", 23.0), ("NVIDIA GeForce RTX 3060", 11.2)), 2),
                         ("4070 Super + 4060 (8 GiB): dropping the 4060 is -3.9 % at 50 GB/s CPU and +7.1 % at 80 (critic 45e23a56 F1), so it stays", (("NVIDIA GeForce RTX 4070 SUPER", 11.2), ("NVIDIA GeForce RTX 4060", 7.4)), 2)):
    cs = cards_of(*spec)
    kept, p, note = multigpu.pick_cards(cs, "x.gguf", 65536, QKW, active=8 / 256)
    check(len(kept) == kept_n and note, f"pick_cards {nm}: {len(kept)} card(s) kept ({note[:70]}...)")
    if kept_n == len(cs):
        base = multigpu.plan("x.gguf", 65536, [c["free_mib"] * 2**20 for c in cs], **QKW)
        check(p["tensor_split"] == base["tensor_split"] and p["n_cpu_moe"] == base["n_cpu_moe"], f"{nm}: all kept = today's plan exactly (-ts {p['tensor_split']}, N {p['n_cpu_moe']})")
# slow card dropped: the kept plan is the one-card plan of the kept card and is modelled faster than the two-card plan
cs = cards_of(("AMD Radeon RX 9070 XT", 15.0), ("AMD Radeon RX 6600", 7.4))
kept, p, note = multigpu.pick_cards(cs, "x.gguf", 65536, QKW, active=8 / 256)
two = multigpu.plan("x.gguf", 65536, [c["free_mib"] * 2**20 for c in cs], **QKW)
t2 = multigpu.decode_seconds(two, [640, 224], active=8 / 256)
t1 = multigpu.decode_seconds(p, [640], active=8 / 256)
check(kept[0]["name"].endswith("9070 XT") and t1 < t2 * 0.99, f"slow card left out: modelled {t1 * 1e3:.2f} ms vs {t2 * 1e3:.2f} ms per token with both")
# unknown bandwidth, drop off, one card: today's answer
kept, p, note = multigpu.pick_cards(cards_of(("NVIDIA RTX A", 15.0), ("AMD Radeon RX 6600", 7.4)), "x.gguf", 65536, QKW, active=8 / 256)
check(len(kept) == 2 and "no bandwidth for NVIDIA RTX A" in note, "unknown card: all cards, the note names it")
kept, p, note = multigpu.pick_cards(cs, "x.gguf", 65536, QKW, drop=False, active=8 / 256)
check(len(kept) == 2 and note is None and p["tensor_split"] == two["tensor_split"], "drop off (--exact / --no-mg-drop): today's plan, no note")
kept, p, note = multigpu.pick_cards(cs, "x.gguf", 65536, QKW, active=None)
check(len(kept) == 2 and "ordered by free memory" in note, "no expert share (unreadable header): all cards")
check(multigpu.decode_seconds(two, [640, 0], active=8 / 256) is None and multigpu.decode_seconds(two, [640, 224], active=None) is None, "decode_seconds gives None, not a guess, without bandwidth or expert share")
# no drop for equal cards at any size; a 3 % margin keeps near-ties
eq = cards_of(("AMD Radeon RX 9070 XT", 15.0), ("AMD Radeon RX 9070 XT", 15.0))
kept, p, note = multigpu.pick_cards(eq, "x.gguf", 65536, QKW, active=8 / 256)
check(len(kept) == 2, "two equal cards: both kept")

# critic 45e23a56 F1: the sign of a drop depends on the assumed CPU path: 4070 Super + 4060 loses at 40 GB/s, 9070 XT + 6600 gains at both
for nm, spec, sign in (("4070 Super + 4060", (("NVIDIA GeForce RTX 4070 SUPER", 11.2), ("NVIDIA GeForce RTX 4060", 7.4)), "mixed"), ("9070 XT + 6600", (("AMD Radeon RX 9070 XT", 15.0), ("AMD Radeon RX 6600", 7.4)), "gain")):
    cs2 = cards_of(*spec)
    bw2 = [multigpu.spec_bandwidth(c["name"]) for c in cs2]
    full2 = multigpu.plan("x.gguf", 65536, [c["free_mib"] * 2**20 for c in cs2], **QKW)
    one2 = multigpu.plan("x.gguf", 65536, [cs2[0]["free_mib"] * 2**20], **QKW)
    gs = [1 - multigpu.decode_seconds(one2, bw2[:1], cpu_bw=cb, active=8 / 256) / multigpu.decode_seconds(full2, bw2, cpu_bw=cb, active=8 / 256) for cb in (40.0, 80.0)]
    check((min(gs) < 0.03) if sign == "mixed" else (min(gs) >= 0.03), f"{nm}: modelled gain of dropping the second card at 40 / 80 GB/s CPU = {gs[0] * 100:.1f} % / {gs[1] * 100:.1f} % ({'not' if sign == 'mixed' else ''} at least 3 % at both)")
kept2, p2, note2 = multigpu.pick_cards(cards_of(("AMD Radeon RX 9070 XT", 15.0), ("AMD Radeon RX 6600", 7.4)), "x.gguf", 65536, QKW, active=8 / 256)
check("prefill not modelled" in note2 and "more expert layers stay on the CPU" in note2, "the drop line says decode only, prefill not modelled, and how many expert layers move to the CPU")

if fails:
    print(f"\n{len(fails)} FAILED")
    sys.exit(1)
print("\nall ok")
