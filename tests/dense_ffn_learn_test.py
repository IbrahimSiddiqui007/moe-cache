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
check(rr.dense_k(s, DEV, CFG, n_layers=65, now=T0 + 300)[0] == 21, "between 19 and 23: 21")
check(rr.dense_learn(s, DEV, CFG, 21, 0, 146.2, now=T0 + 360) and rr.dense_k(s, DEV, CFG, n_layers=65, now=T0 + 420)[0] == 20, "21 clean: between 19 and 21 is 20")
check(rr.dense_learn(s, DEV, CFG, 20, 0, 146.2, now=T0 + 480) and rr.dense_k(s, DEV, CFG, n_layers=65, now=T0 + 540)[0] == 20, "20 clean: ok - bad = 1, the stop rule keeps 20")
check(rr.dense_learn(s, DEV, CFG, 10, 500, 146.2, now=T0 + 600) is False, "a spill with less offload than the bad record says nothing new")
check(rr.dense_k(s, DEV, CFG, n_layers=65, now=T0 + 31 * 86400) is None, "the bad record is forgotten after 30 days")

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
finally:
    mc.say = sv
    gp.ffn_layers = real_ffn

print("dense FFN learn checks: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
