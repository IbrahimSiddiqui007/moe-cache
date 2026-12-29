#!/usr/bin/env python3
"""LAUNCHER-1839 part 3 r2: a dense model whose start spilled into shared GPU memory learns how many of its last layers get their FFN weights in RAM
(planner/real_room.py dense_learn / dense_k), and the launcher turns that count into llama-server's -ot (bin/moe_cache.py dense_ffn_override).
On our test PC (n1228abba1839 item 040, Qwen3.8-27B UD-IQ4_XS at 64k, n=1, forecast) the FFN weights of the last 24 layers in RAM ran nearly clean and
faster than llama.cpp's own layer split; the worked example here is item 090's spill (2600 MiB, 146.2 MiB per layer's FFN): 19 layers next.
   python3 tests/dense_ffn_learn_test.py"""
import os, sys, tempfile, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-dense-ffn-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
os.environ["MOE_CACHE_REAL_ROOM"] = "1"
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc   # noqa: E402
import real_room as rr   # noqa: E402
import gguf_plan as gp   # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

DEV, T0 = "AMD Radeon RX 9070 XT", 1_800_000_000.0
CFG = rr.demand_config("Qwen3.8-27B-UD-IQ4_XS.gguf", 65536, "q8_0", "q8_0", 512)
def store(name):
    return os.path.join(TMP, name)

print("the bracket")
s = store("b")
check(rr.dense_k(s, DEV, CFG, now=T0) is None, "nothing learned: no count")
check(rr.dense_learn(s, DEV, CFG, 0, 0, 146.2, now=T0) is False, "a clean start with no spill known teaches nothing")
check(rr.dense_learn(s, DEV, CFG, 0, 2600, 146.2, now=T0), "item 090's spill at our default is recorded")
k = rr.dense_k(s, DEV, CFG, n_layers=65, now=T0 + 60)
check(k and k[0] == 19 and "held about 2600 MiB" in k[1] and "MOE_CACHE_REAL_ROOM=0" in k[1], f"next: 19 layers, one line that says why and how to turn it off ({k})")
check(rr.dense_learn(s, DEV, CFG, 19, 300, 146.2, now=T0 + 120), "19 layers still spilled 300 MiB: the bad record moves up")
k = rr.dense_k(s, DEV, CFG, n_layers=65, now=T0 + 180)
check(k and k[0] == 19 + 4, f"then 19 + ceil((300 + 146.2) / 146.2) = 23 ({k and k[0]})")
check(rr.dense_learn(s, DEV, CFG, 23, 0, 146.2, now=T0 + 240), "23 ran clean: the ok record")
check(rr.dense_k(s, DEV, CFG, n_layers=65, now=T0 + 300)[0] == 22, "critic F2: no count under 19 + 2 (the layers that do not cover 300 MiB) can be clean, so between 21 and 23: 22")
check(rr.dense_learn(s, DEV, CFG, 22, 0, 146.2, now=T0 + 360) and rr.dense_k(s, DEV, CFG, n_layers=65, now=T0 + 420)[0] == 22, "22 clean: ok - lo = 1, the stop rule keeps 22")
check(rr.dense_learn(s, DEV, CFG, 10, 500, 146.2, now=T0 + 600) is False, "a spill with less offload than the bad record says nothing new")
check(rr.dense_k(s, DEV, CFG, n_layers=65, now=T0 + 31 * 86400) is None, "the bad record is forgotten after 30 days")

print("critic F3: the real bytes of the last layers, not the mean")
s = store("f3")
rr.dense_learn(s, DEV, CFG, 0, 2600, 146.2, now=T0)
big = [176.0] * 24 + [120.0] * 41          # a synthetic case (critic fb1ebf75 N2: not item 040, whose spill fell about 125 MiB a layer, under the 146.2 header mean): bigger last layers step fewer
k = rr.dense_k(s, DEV, CFG, n_layers=65, now=T0, layers_mib=big)
check(k and k[0] == 16 and "settles in about two starts" in k[1], f"2600 MiB at 176 MiB a layer: 15 cover it, plus one: 16, not 19 ({k and k[0]})")

print("caps, other configs, learning off")
s = store("c")
rr.dense_learn(s, DEV, CFG, 0, 50000, 146.2, now=T0)
check(rr.dense_k(s, DEV, CFG, n_layers=65, now=T0)[0] == 65, "never more layers than the model has")
other = rr.demand_config("Qwen3.8-27B-UD-IQ4_XS.gguf", 131072, "q8_0", "q8_0", 512)
check(rr.dense_k(s, DEV, other, now=T0) is None, "another context does not reuse the count")
rr.dense_learn(s, DEV, other, 0, 2600, 146.2, now=T0)
check(rr.dense_k(s, DEV, CFG, now=T0) is None and rr.dense_k(s, DEV, other, n_layers=65, now=T0)[0] == 19, "a new config replaces the entry")
os.environ["MOE_CACHE_REAL_ROOM"] = "0"
check(rr.dense_k(s, DEV, other, now=T0) is None and rr.dense_learn(s, DEV, other, 0, 2600, 146.2, now=T0) is False, "MOE_CACHE_REAL_ROOM=0: nothing read or written")
os.environ["MOE_CACHE_REAL_ROOM"] = "1"

print("the -ot the launcher builds from the count (MTP block left out)")
real_ffn = gp.ffn_layers
gp.ffn_layers = lambda path: ({b: 150 * 2**20 for b in range(65)}, 65, 1)
said = []; sv = mc.say; mc.say = lambda t, err=False: said.append(t)
try:
    a = types.SimpleNamespace(no_ffn_ram=False, dense_ffn_k=19, vram=None, gpu_margin=None)
    ot = mc.dense_ffn_override(a, "m.gguf", 65536, True, None, None, [])
    check(ot == "blk\\.(" + "|".join(str(b) for b in range(45, 64)) + ")\\.ffn_(up|down|gate|gate_up)\\.weight=CPU", f"19 layers: blk 45-63, not the MTP block 64 ({ot})")
    a.no_ffn_ram = True
    check(mc.dense_ffn_override(a, "m.gguf", 65536, True, None, None, []) is None, "--no-ffn-ram: none")
    a.no_ffn_ram = False
    check(mc.dense_ffn_override(a, "m.gguf", 65536, True, None, None, ["-ot", "x=CPU"]) is None, "your own -ot after -- stands")
    print("critic a56dc14c F1: the record learns the count that really runs")
    a = types.SimpleNamespace(no_ffn_ram=False, dense_ffn_k=19, dense_ffn_line="moe-cache: dense model: the FFN weights of the last 19 layers go to RAM ...")
    said.clear()
    room = {"dense_learn": True}
    check(mc.dense_k_ran(a, ot, [], room) == 19 and room["dense_k"] == 19 and said == [a.dense_ffn_line], "our learned -ot: 19, and its start line is said here")
    room = {"dense_learn": True}
    check(mc.dense_k_ran(types.SimpleNamespace(no_ffn_ram=False), None, [], room) == 0, "llama.cpp's own placement: 0")
    for what, aa, extra in (("--no-ffn-ram", types.SimpleNamespace(no_ffn_ram=True), []), ("your own -ot", types.SimpleNamespace(no_ffn_ram=False), ["-ot", "x=CPU"])):
        room = {"dense_learn": True, "dense_k": 5}
        check(mc.dense_k_ran(aa, None, extra, room) is None and "dense_k" not in room, f"{what}: no count, so no record")
    room = {"dense_k": 7}
    check(mc.dense_k_ran(a, ot, [], room) is None and "dense_k" not in room, "not a dense start of the room stage (your -ngl skips the stage's branch; CPU-only, MoE): no count")
    print("rule 8 (main 12-27): the dense spill lines count the FFN weights the learned -ot puts in RAM")
    a = types.SimpleNamespace(no_ffn_ram=False, dense_ffn_k=19)
    n_, g_ = mc.learned_ffn_ram(a, "m.gguf", extra=[])
    check(n_ == 19 and abs(g_ - 19 * 150 / 1024) < 1e-9, f"the learned count before the command: 19 layers, {19 * 150 / 1024:.2f} GiB ({n_}, {g_:.2f})")
    check(mc.learned_ffn_ram(a, "m.gguf", extra=["-ngl", "40"]) == (0, 0.0) and mc.learned_ffn_ram(types.SimpleNamespace(no_ffn_ram=True, dense_ffn_k=19), "m.gguf") == (0, 0.0),
          "your -ngl or --no-ffn-ram: the count is not applied, nothing is subtracted")
    check(mc.learned_ffn_ram(types.SimpleNamespace(dense_ffn_k=19, no_auto_fit=True, auto_fit=False), "m.gguf") == (0, 0.0)
          and mc.learned_ffn_ram(types.SimpleNamespace(dense_ffn_k=19, cpu_only=True), "m.gguf") == (0, 0.0),
          "critic 3b9e22a9 N1: --no-auto-fit or CPU-only: command_stage applies no -ot, so nothing is subtracted")
    n_, g_ = mc.learned_ffn_ram(types.SimpleNamespace(), "m.gguf", cmd=["llama-server", "-ngl", "99", "-ot", ot])
    check(n_ == 19, f"from the -ot in the command: 19 blocks ({n_})")
    real_pair, real_entry = mc.dense_gpu_fit_pair, mc.kv_fit_entry
    mc.dense_gpu_fit_pair = lambda *x, **k: ("x", "y", "z")
    mach = type("M", (), {"windows": True})()
    au = types.SimpleNamespace(exact=False, model="m.gguf", ub="auto")
    def unruled(over, cmd):
        mc.kv_fit_entry = lambda *x, **k: {"fits": False, "over_gib": over, "need_gib": 13.4, "free_gib": 13.1, "margin_gib": 0.0, "measured": False, "np1_saves_gib": 0.44}
        said.clear()
        mc.dense_spill_unruled_line(au, cmd, 65536, "ls", mach, [])
        return " ".join(said)
    try:
        base = ["llama-server", "-m", "m.gguf", "-ngl", "99"]
        check("0.3 GiB over" in unruled(0.3, base), "no -ot: the spill line as before (0.3 GiB over)")
        check(unruled(0.3, base + ["-ot", ot]) == "", "the learned -ot covers the 0.3 GiB: no spill line")
        txt = unruled(4.0, base + ["-ot", ot])
        check(f"{4.0 - 19 * 150 / 1024:.1f} GiB over" in txt, f"the learned -ot covers part: the line says what is left ({txt[:120]})")
        mc.PLAN_OVER_MIB[0] = None
        txt = unruled(2.4, base)                      # LAUNCHER-1932: the 09:22 bluescreen plan (2.4 GiB over)
        check("WARNING: this plan is 2.4 GiB over the GPU room" in txt and "bugcheck 0x133" in txt and "driver hang" not in txt and abs(mc.PLAN_OVER_MIB[0] - 2.4 * 1024) < 1,
              f"LAUNCHER-1932: over 2.0 GiB: the loud line, and the over figure kept for the spill watch ({txt[-200:]})")
        check("WARNING" not in unruled(2.0, base), "LAUNCHER-1932: at the 2.0 GiB bar: no loud line")
        check("WARNING" not in unruled(2.04, base), "critic-2 F3: 2.04 prints as 2.0: no loud line")
        import re as _re
        CK = r"dense model at \d+k, \d+ slots: the plan needs [\d.]+ GiB \(.*?\) against a GPU room of [\d.]+ GiB, ([\d.]+) GiB over"      # chainkit plan.py's regex
        said.clear(); mc.dense_spill_unruled_line(au, base + ["-np", "2"], 65536, "ls", mach, ["-np", "2"])
        own = " ".join(said)
        check(_re.search(CK, own) and "with your own -np" in own and "+959 MiB" not in own,
              f"critic-2 F4: your own -np: the plain over line in chainkit's form, not the measured paragraph ({own[:140]})")
        said.clear(); mc.dense_spill_unruled_line(au, base, 32768, "ls", mach, [])
        low = " ".join(said)
        check(_re.search(CK, low) and "under 64k" in low, f"critic-2 F4: under 64k: the plain over line ({low[:120]})")
        check(_re.search(CK, unruled(2.4, base)).group(1) == "2.4", "the measured 64k line still matches chainkit's regex")
        unruled(0.3, base + ["-ot", ot])
        check(mc.PLAN_OVER_MIB[0] is None, "critic-2 F2: a start that says no spill line leaves no over figure from an earlier plan")
    finally:
        mc.dense_gpu_fit_pair, mc.kv_fit_entry = real_pair, real_entry
finally:
    mc.say = sv
    gp.ffn_layers = real_ffn

print("dense FFN learn checks: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
