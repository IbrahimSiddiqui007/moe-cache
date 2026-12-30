#!/usr/bin/env python3
"""LAUNCHER-1744: the GPU spill watch (planner/vram_watch.py) on fake PDH readings and recorded log lines. No server, no GPU, no Windows needed.
   python3 tests/vram_watch_test.py"""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
import vram_watch as vw   # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

# the PC's ready lines (LAUNCHER-1716 probe, -ub 2048): llama.cpp's Vulkan_Host buffers, then the plugin's pinned lines
HOST = ["sched_reserve:  Vulkan_Host compute buffer size =   342.45 MiB", "llama_context:  Vulkan_Host  output buffer size =     3.79 MiB"]
def pc_pinned(plugin=317.0):
    p = vw.Pinned(); p.set_llama(HOST, True)
    p.feed(f"njae: pinned host buffer: +{plugin:.2f} MiB for hand-over compute, plugin total {plugin:.2f} MiB")
    return p

def feed_all(det, rows, t0=0.0, dt=2.0):
    out = []
    for i, (ded, sha) in enumerate(rows):
        ev = det.feed(t0 + i * dt, ded, sha)
        if ev:
            out.append(ev)
    return out

print("pinned sizes")
p = pc_pinned()
check(p.known and abs(p.total() - (342.45 + 3.79 + 317.0)) < 0.01, f"llama.cpp _Host lines + the plugin total are the pinned figure ({p.total():.2f} MiB)")
p.feed("njae: pinned host buffer: +16.00 MiB for read-back, plugin total 333.00 MiB")
check(abs(p.plugin_mib - 333.0) < 0.01, "a later plugin line replaces the plugin total (not added)")
p.feed(b"moe-cache: pinned host buffer: +1.00 MiB for x, plugin total 334.00 MiB")
check(abs(p.plugin_mib - 334.0) < 0.01, "bytes lines are read too")
q = vw.Pinned(); q.set_llama([], True)
check(q.known and q.total() == 0.0, "buffer sizes printed, none pinned: known, 0 MiB")
u = vw.Pinned(); u.set_llama([], False)
check(not u.known, "no buffer sizes at all (a lowered log level): not known")

print("no false warning on the PC's steady state (pinned 663 MiB, no paging)")
det = vw.SpillDetector(pc_pinned(), room_mib=13505)
ev = feed_all(det, [(12522, 663.0)] * 3 + [(13129 + i % 80, 663.0 + (i % 5)) for i in range(200)])
check(ev == [], f"flat residual: no warning ({len(ev)})")
check(det.base is not None and abs(det.base) < 5, f"baseline is the residual near 0 ({det.base})")

print("a spill: residual +200 MiB for 2 readings")
det = vw.SpillDetector(pc_pinned(), room_mib=13505)
ev = feed_all(det, [(13100, 663.0)] * 3 + [(13100, 663.0), (12900, 863.0), (12900, 863.0), (12900, 870.0), (12900, 870.0)])
check(len(ev) == 1 and ev[0]["kind"] == "spill" and 195 <= ev[0]["moved"] <= 210, f"one warning, about 200 MiB ({[e['moved'] for e in ev]})")
check(det.warnings == 1, "said once while it lasts")

print("one high reading only: no warning")
det = vw.SpillDetector(pc_pinned(), room_mib=13505)
ev = feed_all(det, [(13100, 663.0)] * 3 + [(13100, 900.0), (13100, 663.0), (13100, 900.0), (13100, 663.0)])
check(ev == [], "a single reading over the line, twice apart, is not a spill")

print("the plugin allocates more pinned memory (its line is read): no warning")
p = pc_pinned()
det = vw.SpillDetector(p, room_mib=13505)
feed_all(det, [(13100, 663.0)] * 3)
p.feed("njae: pinned host buffer: +300.00 MiB for read-back, plugin total 617.00 MiB")
ev = feed_all(det, [(13100, 963.0)] * 5, t0=10)
check(ev == [], "shared up by exactly the new pinned buffer: residual flat")

print("re-arm: back under baseline + 64 MiB and 10 min later")
det = vw.SpillDetector(pc_pinned(), room_mib=13505)
feed_all(det, [(13100, 663.0)] * 3)
e1 = feed_all(det, [(12900, 900.0)] * 3, t0=10)
e2 = feed_all(det, [(13100, 663.0)] * 2 + [(12900, 900.0)] * 3, t0=20)          # back, then up again 20 s later: still disarmed (10 min)
e3 = feed_all(det, [(13100, 663.0)] * 2 + [(12900, 900.0)] * 3, t0=20 + 700)     # back after 10 min: armed, a new spill warns again
check(len(e1) == 1 and e2 == [] and len(e3) == 1, f"warn, quiet inside 10 min, warn again after ({len(e1)}, {len(e2)}, {len(e3)})")
e4 = feed_all(det, [(12900, 900.0)] * 3, t0=2000)
check(e4 == [], "still up (never fell back): no new warning")

print("spill already present at start (B4)")
det = vw.SpillDetector(pc_pinned(), room_mib=13505)
ev = feed_all(det, [(13300, 663.0 + 600)] + [(13300, 1263.0)] * 4)      # LAUNCHER-1937: the at-start level is AT_START_MIB (512), so 600 here
check(len(ev) == 1 and ev[0]["kind"] == "at_start" and ev[0]["moved"] > 590, f"first reading 600 MiB over the pinned buffers near the room: warned at start ({[e['kind'] for e in ev]})")
det = vw.SpillDetector(pc_pinned(), room_mib=13505)
ev = feed_all(det, [(9000, 1063.0)] + [(9000, 1063.0)] * 4)
check(ev == [], "the same residual with dedicated far below the room: staging, not a spill at start")
det = vw.SpillDetector(pc_pinned(), room_mib=None)
ev = feed_all(det, [(9000, 1263.0)])
check(len(ev) == 1 and ev[0]["kind"] == "at_start", "room unknown: the residual alone counts at the first reading")

print("P2 12-26 (PC, Qwen3.6-35B-A3B UD-IQ3_XXS 64k, our default ncmoe 4): shared rose 8 -> 1142 MiB with about 920 MiB of the room left: no warning")
p2 = vw.Pinned(); p2.set_llama(["sched_reserve:  Vulkan_Host compute buffer size =   337.09 MiB", "llama_context:  Vulkan_Host  output buffer size =     3.79 MiB"], True)
p2.feed("njae: pinned host buffer: +96.00 MiB for the long-prompt block's read-back, plugin total 96.00 MiB")
det = vw.SpillDetector(p2, room_mib=13998)                    # the plan's 13.67 GiB
ev = feed_all(det, [(12780, 8.0)] * 3 + [(12781, 875.3)] * 3 + [(13090, 1141.8)] * 4 + [(13075, 1141.8)] * 3 + [(13147, 1141.8)] * 3)
check(ev == [], f"the P2 run's readings: no spill warning (was a false one) ({[e['kind'] for e in ev]})")
check(700 < det.grew < 710 and "cannot be told from a slow block in system memory" in det.summary(), "the summary says the shared rise with room left is not judged without the block's placement (LAUNCHER-1937: the baseline floored at 0, 1141.8 - 437 = ~705 MiB beyond the pinned buffers; was ~1134 from a negative baseline)")
det = vw.SpillDetector(p2, room_mib=13998)
ev = feed_all(det, [(12780, 8.0)] * 3 + [(13850, 875.3)] * 3)
check(len(ev) == 1, "the same rise with dedicated within 256 MiB of the room: a spill")
det = vw.SpillDetector(p2, room_mib=13998)
ev = feed_all(det, [(13090, 8.0)] * 3 + [(12900, 875.3)] * 3)
check(len(ev) == 1, "the same rise while dedicated fell 190 MiB (Windows evicted): a spill")
det = vw.SpillDetector(p2, room_mib=13998)
ev = feed_all(det, [(13300, 8.0 + 437 + 400)] + [(13300, 845.0)] * 4)
check(ev == [], "at start: 400 MiB residual with 700 MiB of the room left is not a spill")

print("critic F1 on fa5e9f69: other programs fill the card after the plan (the room is stale), dedicated flat: still a spill")
oth = [1118.0]
det = vw.SpillDetector(p2, room_mib=13998, total_mib=16304, others=lambda: oth[0])
ev = feed_all(det, [(13100, 450.0)] * 3, t0=0)
oth[0] = 3100.0                                                # another program took 2 GiB of the card
ev = feed_all(det, [(13100, 450.0 + 1450), (13100, 450.0 + 1950), (13100, 2400.0)], t0=100)
check(len(ev) == 1 and ev[0]["kind"] == "spill", f"dedicated 13100 + others 3100 is the card's 16304 MiB: warned ({[e['kind'] for e in ev]})")
det = vw.SpillDetector(p2, room_mib=13998, total_mib=16304, others=lambda: 1118.0)
ev = feed_all(det, [(12780, 8.0)] * 3 + [(12781, 875.3)] * 3 + [(13090, 1141.8)] * 4 + [(13147, 1141.8)] * 3)
check(ev == [], "P2 with the card's size and the others' 1118 MiB: no warning (about 2 GiB left on the card)")
def boom():
    raise OSError("counters")
det = vw.SpillDetector(p2, room_mib=13998, total_mib=16304, others=boom)
ev = feed_all(det, [(12780, 8.0)] * 3 + [(13090, 1141.8)] * 4)
check(ev == [], "the others' use cannot be read: only the room and eviction tests decide (no exception)")
calls = []
det = vw.SpillDetector(p2, room_mib=13998, total_mib=16304, others=lambda: calls.append(1) or 1118.0)
feed_all(det, [(12780, 8.0)] * 3 + [(13090, 1141.8)] * 20, dt=2.0)
check(1 <= len(calls) <= 3, f"the others' use is read at most every {vw.OTHERS_EVERY_S} s ({len(calls)} reads in 40 s)")
check("within 256 MiB of full" in vw.RULE_LABEL, "the warning's rule label names the full test (critic F2)")

print("pinned sizes not known: eviction signature only (F-3)")
det = vw.SpillDetector(u, room_mib=13505)
ev = feed_all(det, [(13100, 663.0)] * 3 + [(13100, 900.0)] * 4)
check(ev == [], "shared up with dedicated flat: not counted (it may be a pinned buffer)")
det = vw.SpillDetector(vw.Pinned(), room_mib=13505)
ev = feed_all(det, [(13100, 663.0)] * 3 + [(12850, 900.0)] * 3)
check(len(ev) == 1 and ev[0]["weak"], "dedicated down 250 and shared up 237: a spill, marked weak")
det = vw.SpillDetector(vw.Pinned(), room_mib=13505)
ev = feed_all(det, [(13300, 5000.0)])
check(ev == [], "no at-start warning when the pinned sizes are not known")

print("lines")
ln = vw.warning_line({"kind": "spill", "ded": 12900, "sha": 900, "moved": 237, "ded_peak": 13100, "pinned": 663, "weak": False}, others_mib=2400, ncmoe="7")
check(ln.startswith("njae: warning: GPU spill:") and "237 MiB" in ln and "other programs hold 2400 MiB" in ln and "--n-cpu-moe 8" in ln and "not measured" in ln, "warning line: figures, the others, the labelled hint")
check("another program" in ln and "own memory grew" in ln and "moves back" not in ln, "both causes named, no promise that it moves back (F-1)")
ln2 = vw.warning_line({"kind": "spill", "ded": 1, "sha": 2, "moved": 3, "ded_peak": 4, "pinned": None, "weak": True}, ncmoe=None)
check("--n-cpu-moe" not in ln2 and "not known at this log level" in ln2, "no hint without a known --n-cpu-moe; the weak mode is said")
check(vw.start_line(False, True) is None and vw.start_line(True, True).startswith("njae: GPU spill watch: on") and "--no-vram-watch" in vw.start_line(True, True), "start line: none on Linux, one on Windows naming the off flag")
check("off" in vw.start_line(True, False) and "dedicated to shared" in vw.start_line(True, True, pinned_known=False), "start line: off, and the weak mode")
check(vw.plan_line(False, True).startswith("GPU spill watch: off (Windows only"), "plan line on Linux")
check(vw.enabled([], {}) and not vw.enabled(["--no-vram-watch"], {}) and not vw.enabled([], {"MOE_CACHE_VRAM_WATCH": "0"}) and vw.enabled(["--exact"], {}), "off flag and env; --exact keeps it")

print("recorded PDH instance names (F-8)")
items = [("pid_4242_luid_0x00000000_0x0000d1a5_phys_0", 734003200.0), ("pid_4242_luid_0x00000000_0x0000e2b6_phys_0", 10485760.0),
         ("pid_42_luid_0x00000000_0x0000d1a5_phys_0", 999999999.0), ("pid_14242_luid_0x00000000_0x0000d1a5_phys_0", 1.0)]
check(abs(vw.sum_items(items, 4242) - 710.0) < 0.01, f"this pid only, both adapters summed ({vw.sum_items(items, 4242):.2f} MiB)")
check(abs(vw.sum_items(items, 4242, (0, 0xD1A5)) - 700.0) < 0.01, "the picked adapter's LUID only")
check(vw.sum_items(items, 7) is None, "no instance of the pid: None (not 0)")
check(vw.counter_paths(4242)["sha"] == r"\GPU Process Memory(pid_4242_*)\Shared Usage", "the counter path names the pid")

class FakeCounters:
    def __init__(self, rows):
        self.rows = list(rows); self.cur = None; self.closed = False
    def collect(self):
        self.cur = self.rows.pop(0) if self.rows else None
        return self.cur is not None
    def read(self, key):
        d, s = self.cur
        return [("pid_9_luid_0x00000000_0x00000001_phys_0", (d if key == "ded" else s) * 1048576.0)]
    def close(self):
        self.closed = True

print("the loop, fake clock and fake counters")
steps = [(13100, 663.0)] * 4 + [(12900, 900.0)] * 3
fc = FakeCounters(steps)
smp = vw.PdhSampler(9, counters=fc)
n = {"i": 0}
def alive():
    n["i"] += 1
    return n["i"] < 40 and bool(fc.rows)
said, st, slept = [], {}, []
det = vw.run(9, said.append, alive, lambda: True, pc_pinned(), room_mib=13505, ncmoe="7", others=lambda: 2400.0, sampler=smp, sleep=slept.append, clock=lambda: 0.0, state=st)
check(det is st.get("det") and det.n >= 6, f"the loop read every fake sample ({det.n if det else None})")
check(sum(1 for m in said if m.startswith("njae: warning: GPU spill:")) == 1 and any("other programs hold 2400 MiB" in m for m in said), "one warning, with the others read at the warning")
check(slept[0] == vw.SETTLE_S and set(slept[1:]) == {vw.EVERY_S}, f"settle, then every {vw.EVERY_S} s ({slept[:3]})")
check(fc.closed, "the PDH query is closed when the server ends")
s = vw.summary_line(st)
check(s and s.startswith("njae: GPU spill watch:") and "1 warning(s)" in s and "readings" in s, f"exit summary line ({s})")
check(vw.summary_line({}) is None, "no summary before the first reading")

print("slow samples move the interval to 10 s")
fc = FakeCounters([(13100, 663.0)] * 8)
t = {"v": 0.0}
def clock():
    t["v"] += 0.06              # every reading 60 ms (start and end calls each add)
    return t["v"]
said, slept = [], []
vw.run(9, said.append, lambda: bool(fc.rows), lambda: True, pc_pinned(), sampler=vw.PdhSampler(9, counters=fc), sleep=slept.append, clock=clock)
check(any("reading every 10 s" in m for m in said) and slept[-1] == vw.SLOW_EVERY_S, f"said once, interval 10 s ({slept[-2:]})")

print("counters never readable: one stop line")
said = []
fc = FakeCounters([])
vw.run(9, said.append, lambda: True, lambda: True, pc_pinned(), sampler=vw.PdhSampler(9, counters=fc), sleep=lambda s: None, clock=lambda: 0.0)
check(len(said) == 1 and "stopped" in said[0] and "at all" in said[0], f"stop line ({said})")

print("the server ends before ready: nothing said")
said = []
r = vw.run(9, said.append, lambda: False, lambda: False, pc_pinned(), sampler=vw.PdhSampler(9, counters=FakeCounters([])), sleep=lambda s: None)
check(r is None and said == [], "no reading, no line")

print("a sampler that raises: one stop line, no exception")
class Boom:
    def sample(self):
        raise RuntimeError("x")
said = []
vw.run(9, said.append, lambda: True, lambda: True, pc_pinned(), sampler=Boom(), sleep=lambda s: None, clock=lambda: 0.0)
check(len(said) == 1 and "stopped (RuntimeError" in said[0], f"({said})")

print("ENGINE-1876 (review item 16): a reading needs both counters; a missing one stops the watch with a warning that names it")
class SeqSampler:
    def __init__(self, rows):
        self.rows = list(rows)
    def sample(self):
        return self.rows.pop(0) if self.rows else (None, None)
for rows, lost, ever in (([(13100.0, None)] * 3, "'Shared Usage'", False), ([(13100.0, 663.0)] + [(13100.0, None)] * 3, "'Shared Usage'", True),
                         ([(None, 663.0)] * 3, "'Dedicated Usage'", False)):
    said = []
    smp = SeqSampler(rows); n = {"i": 0}
    def alive():
        n["i"] += 1
        return n["i"] < 20
    det = vw.run(9, said.append, alive, lambda: True, pc_pinned(), sampler=smp, sleep=lambda s: None, clock=lambda: 0.0)
    check(len(said) == 1 and said[0].startswith("njae: warning: GPU spill watch: stopped") and lost in said[0]
          and (("3 times in a row" in said[0]) if ever else ("at all" in said[0])), f"{rows[-1]} x{len(rows)}: one warning stop naming {lost} ({said})")
    check(det is not None and det.n == (1 if ever else 0), f"the half readings never reach the detector ({det.n if det else None})")
said = []
smp = SeqSampler([(13100.0, None), (13100.0, None), (13100.0, 663.0), (13100.0, None), (13100.0, None)]); n = {"i": 0}
def alive():
    n["i"] += 1
    return n["i"] < 6
vw.run(9, said.append, alive, lambda: True, pc_pinned(), sampler=smp, sleep=lambda s: None, clock=lambda: 0.0)
check(not any("stopped" in m for m in said), f"two half readings, a full one, two more: no stop (the count restarts) ({said})")

print("ENGINE-1876 (review item 11): the card's adapter LUID")
A = lambda name, lo, ded_gib, sw=False: {"name": name, "luid": (0, lo), "dedicated": int(ded_gib * 2**30), "software": sw}
basic = A("Microsoft Basic Render Driver", 0x99, 0, True)
r = vw.resolve_luid("AMD Radeon RX 9070 XT (RADV GFX1201)", 16304, [A("AMD Radeon RX 9070 XT", 0xd1a5, 15.9), basic], "")
check(r[0] == (0, 0xd1a5) and not r[2], f"one hardware adapter (the software one skipped) ({r})")
igpu = A("AMD Radeon(TM) Graphics", 0xe2b6, 0.5)
r = vw.resolve_luid("AMD Radeon RX 9070 XT", 16304, [igpu, A("AMD Radeon RX 9070 XT", 0xd1a5, 15.9), basic], "")
check(r[0] == (0, 0xd1a5) and not r[2], f"iGPU + card: the card by name ({r})")
r = vw.resolve_luid("NVIDIA GeForce RTX 4070", 12282, [A("NVIDIA GeForce RTX 4070", 1, 12), A("NVIDIA GeForce RTX 4070", 2, 12)], "")
check(r[0] is None and r[2] and "2 of the 2" in r[1], f"two identical cards: ambiguous, said ({r})")
r = vw.resolve_luid("NVIDIA GeForce RTX 4070", 12282, [A("NVIDIA GeForce RTX 4070", 1, 12), A("NVIDIA GeForce RTX 4070 Ti SUPER", 2, 16)], "")
check(r[0] == (0, 1) and not r[2], f"two cards of one name family: the one of the listed size ({r})")
r = vw.resolve_luid("Radeon RX 9070 XT (RADV GFX1201)", 16304, [igpu, A("AMD Radeon(TM) RX 9070 XT Graphics", 0xd1a5, 15.9)], "")
check(r[0] == (0, 0xd1a5) and not r[2] and "16304 MiB" in r[1], f"critic F1: iGPU + card, the names spelled differently: the only adapter of the card's size ({r})")
r = vw.resolve_luid("Intel(R) Arc(TM) A770", 16000, [A("AMD Radeon RX 7600", 1, 8), A("NVIDIA GeForce RTX 3060", 2, 12)], "")
check(r[0] is None and r[2] and "none of the 2" in r[1], f"no adapter by that name among several: ambiguous ({r})")
TXT = (r"\GPU Adapter Memory(luid_0x00000000_0x0000D1A5_phys_0)\Dedicated Usage|2013265920;"
       r"\GPU Adapter Memory(luid_0x00000000_0x0000E2B6_phys_0)\Dedicated Usage|4194304000")
r = vw.resolve_luid("AMD Radeon RX 9070 XT", 16304, [], TXT)
check(r[0] is None and r[2], f"no DXGI list, two adapters in the counters: ambiguous ({r})")
r = vw.resolve_luid("AMD Radeon RX 9070 XT", 16304, [], TXT.split(";")[0])
check(r[0] == (0, 0xd1a5) and not r[2], f"no DXGI list, one adapter in the counters: that one ({r})")
r = vw.resolve_luid("AMD Radeon RX 9070 XT", 16304, [], "")
check(r[0] is None and not r[2], f"nothing names an adapter: not known, not ambiguous (nothing to mix) ({r})")

print("ENGINE-1876 (review item 11): the others' use and the server's own use read only the card's adapter")
import gguf_plan as gp   # noqa: E402
# the iGPU (e2b6) is the busiest adapter here: before, the others came from it and were compared with the card's room
T = TXT + (r";\GPU Process Memory(pid_7_luid_0x00000000_0x0000d1a5_phys_0)\Dedicated Usage|1048576000"
           r";\GPU Process Memory(pid_8_luid_0x00000000_0x0000e2b6_phys_0)\Dedicated Usage|3145728000"
           r";\GPU Process Memory(pid_9_luid_0x00000000_0x0000d1a5_phys_0)\Dedicated Usage|524288000"
           r";\GPU Process Memory(pid_9_luid_0x00000000_0x0000d1a5_phys_0)\Shared Usage|104857600"
           r";\GPU Process Memory(pid_9_luid_0x00000000_0x0000e2b6_phys_0)\Dedicated Usage|209715200"
           r";\GPU Process Memory(pid_9_luid_0x00000000_0x0000e2b6_phys_0)\Shared Usage|314572800")
old = gp.others_dedicated_mib(T, exclude_pid=9)
new = gp.others_dedicated_mib(T, exclude_pid=9, luid=(0, 0xd1a5))
check(abs(old - 3000) < 1 and abs(new - 1000) < 1, f"others: busiest adapter {old:.0f} MiB (old), the card {new:.0f} MiB with its LUID")
d0, s0 = gp.parse_gpu_process_counters(T, 9)
d1, s1 = gp.parse_gpu_process_counters(T, 9, (0, 0xd1a5))
check(abs(d0 - 700) < 1 and abs(s0 - 400) < 1 and abs(d1 - 500) < 1 and abs(s1 - 100) < 1, f"own use: all adapters {d0:.0f}/{s0:.0f} MiB, the card {d1:.0f}/{s1:.0f} MiB")
items = [("pid_9_luid_0x00000000_0x0000d1a5_phys_0", 524288000.0), ("pid_9_luid_0x00000000_0x0000e2b6_phys_0", 209715200.0)]
check(abs(vw.sum_items(items, 9, (0, 0xd1a5)) - 500) < 1 and abs(vw.sum_items(items, 9) - 700) < 1, "the spill watch's sampler sums only the card's instances with its LUID")

print("LAUNCHER-1744 n1228p1869 (PC RX 9070 XT, Qwen4-35B-A3B UD-Q4_K_M 64k -ub 4096, kit 77bafb5f; raw records kept outside this repository): the block's own placement line")
P1869_HOST = ["llama_context: Vulkan_Host  output buffer size =     3.79 MiB", "sched_reserve: Vulkan_Host compute buffer size =   321.95 MiB"]
def p1869(place=None, mib=977.0):
    p = vw.Pinned(); p.set_llama(P1869_HOST, True)
    p.feed("njae: pinned host buffer: +484.13 MiB for a hand-over compute buffer, plugin total 484.13 MiB")
    if place:      # the plugin's 0131 line, said at warm-up before ready (block size about 980 MiB, from the run notes: the old kit printed no line)
        p.feed(f"njae: GPU block buffer: {mib:.1f} MiB in {place} memory (Vulkan0)")
    p.feed("njae: pinned host buffer: +32.00 MiB for the long-prompt block's read-back, plugin total 516.13 MiB")
    return p
q = p1869("host_visible")
check(q.block_place == "host_visible" and abs(q.block_mib - 977.0) < 0.01 and abs(q.total() - (325.74 + 516.13)) < 0.01, "the block line is read and is not counted as pinned")
r = vw.Pinned(); r.feed(b"moe-cache: GPU block buffer: 67.8 MiB in device_local memory (Vulkan1_DeviceLocal)")
check(r.block_place == "device_local" and abs(r.block_mib - 67.8) < 0.01, "the laptop smoke's real line (bytes) is read")
ROOM_1869 = 13701                                              # the plan's 13.38 GiB
ARM_P = [(12307, 1834.0)] * 3 + [(12462, 1834.0)] * 4         # gtm samples of arm P: the block was placed at warm-up, so the baseline already holds it
det = vw.SpillDetector(p1869("host_visible"), room_mib=ROOM_1869)
ev = feed_all(det, ARM_P)
check(len(ev) == 1 and ev[0]["kind"] == "block_host_visible" and 985 <= ev[0]["moved"] <= 1000, f"arm P (host_visible block, residual ~990 MiB, block 7.85x slower): one warning ({[(e['kind'], round(e['moved'])) for e in ev]})")
w = vw.warning_line(ev[0], None, "27") if ev else ""
check("GPU block buffer (977.0 MiB) is in host-visible memory" in w and "rule of ours" in w and "--n-cpu-moe 28" in w, f"its line names the block, the rule label and the hint ({w[:160]})")
check(det.warnings == 1 and "GPU block buffer 977.0 MiB in host_visible memory" in det.summary(), "the summary names the block's placement")
det = vw.SpillDetector(p1869(None), room_mib=ROOM_1869)
ev = feed_all(det, ARM_P)
check(ev == [] and "GPU block placement not reported" in det.summary(), "the same readings with no block line (the old kit): the old rule, no warning, the summary says the placement was not reported (the silent miss stays visible)")
ARM_H = [(13152, 1358.0)] * 3 + [(13387, 1358.0)] * 4         # arm H (GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1): residual 516 MiB, block fast (0.96x)
det = vw.SpillDetector(p1869("device_local"), room_mib=ROOM_1869)
ev = feed_all(det, ARM_H)
check(ev == [], f"arm H (device_local block, residual 516 MiB): no warning ({[e['kind'] for e in ev]})")
det = vw.SpillDetector(p1869("host_visible"), room_mib=ROOM_1869)
ev = feed_all(det, ARM_H)
check(ev == [], "residual 516 MiB under 90 % of a 977 MiB host_visible block: no block warning")
det = vw.SpillDetector(p1869("host_visible"), room_mib=ROOM_1869)
ev = feed_all(det, [(12307, 1834.0), (12307, 900.0), (12307, 1834.0), (12307, 900.0)])
check(ev == [], "a host_visible block covered in one reading at a time: no warning (2 in a row needed)")
det = vw.SpillDetector(p1869("host", 178.5), room_mib=ROOM_1869)
ev = feed_all(det, [(12307, 842.0)] * 4)
check(len(ev) == 1 and ev[0]["kind"] == "block_host" and "in host memory, not on the card" in vw.warning_line(ev[0]), "a host block warns at once, whatever the residual")
det = vw.SpillDetector(p1869("unknown"), room_mib=ROOM_1869)
ev = feed_all(det, ARM_P)
check(ev == [] and "the plugin's line said unknown" in det.summary(), "unknown: the old rule, and the summary says so")
p = p1869(None); det = vw.SpillDetector(p, room_mib=ROOM_1869)
ev = feed_all(det, [(12307, 842.0)] * 3)
p.feed("njae: GPU block buffer: 977.0 MiB in host_visible memory (Vulkan0)")       # a later first long prompt places the block after the baseline
ev += feed_all(det, [(12307, 1834.0)] * 3, t0=6.0)
check([e["kind"] for e in ev] == ["block_host_visible"] and det.warnings == 1, f"a block placed after the baseline: one warning, not two ({[e['kind'] for e in ev]})")
check(vw.demand_spill({"kind": "block_host_visible", "moved": 990.0}, 0, {"device": "x"}, None) is False, "a block warning writes no demand record (kind 'spill' only)")
print("critic-2 F1-F3 on fd48af3f: a healthy residual, a full card, no plugin")
det = vw.SpillDetector(p1869("host_visible", 96.0), room_mib=ROOM_1869)
ev = feed_all(det, [(12307, 841.9 + 875.0)] * 6)
check(ev == [], f"F1: a 96 MiB host_visible block placed at warm-up with a healthy 875 MiB residual (P2 12-26's size): no warning ({[e['kind'] for e in ev]})")
det = vw.SpillDetector(p1869("host_visible", 500.0), room_mib=ROOM_1869)
ev = feed_all(det, [(12307, 841.9 + 516.0)] * 6)
check(ev == [], "F1: a 500 MiB host_visible block with arm H's 516 MiB residual: no warning (the level rule needs 900 MiB)")
def later_block(mib, rise, room=ROOM_1869, ded=12307, base=300.0):
    p = p1869(None); det = vw.SpillDetector(p, room_mib=room)
    ev = feed_all(det, [(ded, 841.9 + base)] * 4)
    p.feed(f"njae: GPU block buffer: {mib:.1f} MiB in host_visible memory (Vulkan0)")
    ev += feed_all(det, [(ded, 841.9 + base + rise)] * 4, t0=8.0)
    return det, ev
det, ev = later_block(178.5, 180.0)
check([e["kind"] for e in ev] == ["block_host_visible"], f"F1: a 178.5 MiB block placed after the readings began, residual rose 180 MiB with it: one warning ({[e['kind'] for e in ev]})")
det, ev = later_block(178.5, 60.0)
check(ev == [], "F1: the same block with a residual rise of 60 MiB (it stayed on the card): no warning")
p = p1869("host_visible"); det = vw.SpillDetector(p, room_mib=ROOM_1869)
ev = feed_all(det, ARM_P[:1])
p.feed("njae: GPU block buffer: 977.0 MiB in host_visible memory (Vulkan0)")       # the same line again at the next upload
ev += feed_all(det, ARM_P[1:], t0=2.0)
check([e["kind"] for e in ev] == ["block_host_visible"], f"F1: the same line repeated at the next upload is no news: arm P still warns once ({[e['kind'] for e in ev]})")
det, ev = later_block(977.0, 992.0, room=12500, ded=12400, base=0.0)
check([e["kind"] for e in ev] == ["block_host_visible"] and det.warnings == 1, f"F2: a full card (dedicated within 256 MiB of the room): the block warning only, no second 'spill' warning ({[e['kind'] for e in ev]})")
nop = vw.Pinned(); nop.set_llama(P1869_HOST, True)
det = vw.SpillDetector(nop, room_mib=ROOM_1869); feed_all(det, [(12307, 330.0)] * 4)
check("placement" not in det.summary(), "F3: no plugin line at all (stock llama-server): the summary says nothing about a block")
det = vw.SpillDetector(p2, room_mib=13998)
feed_all(det, [(12780, 8.0)] * 3 + [(12781, 875.3)] * 3)
check("cannot be told from a slow block" in det.summary(), "P2's grown residual without a block line no longer says 'not a spill'")
p2.feed("njae: GPU block buffer: 96.0 MiB in device_local memory (Vulkan0_DeviceLocal)")
det = vw.SpillDetector(p2, room_mib=13998)
feed_all(det, [(12780, 8.0)] * 3 + [(12781, 875.3)] * 3)
check("host-visible memory, not the plugin's GPU block" in det.summary(), "with a device_local block line it says the growth is not the block")

print("LAUNCHER-1932 (PC 12-29, the 09:22 bluescreen run: llama-server dedicated 12731 MiB, shared 2718 MiB, pinned 1720 MiB, room 13.5 GiB, plan 2.4 GiB over)")
pb = vw.Pinned(); pb.set_llama(["sched_reserve:  Vulkan_Host compute buffer size =   150.49 MiB", "llama_context:  Vulkan_Host  output buffer size =     3.79 MiB",
                                "load_tensors:  Vulkan_Host model buffer size =  1566.19 MiB"], True)
det = vw.SpillDetector(pb, room_mib=13824)
check(feed_all(det, [(12731, 2718.0)] * 4) == [], "as before: dedicated 800 MiB under the room, no plan figure: nothing said (the gap of 09:22)")
det = vw.SpillDetector(pb, room_mib=13824, plan_over_mib=2.4 * 1024)
ev = feed_all(det, [(12731, 2718.0)] * 4)
check(len(ev) == 1 and ev[0]["kind"] == "at_start" and 2555 < ev[0]["moved"] < 2575, f"with the launcher's over-room figure: warned at start, ~2564 MiB beyond compute + output (LAUNCHER-1937: the model buffer is not in shared; was ~998) ({[(e['kind'], e['moved']) for e in ev]})")
line = vw.warning_line(ev[0]) if ev else ""
check("estimated 2.4 GiB over the GPU room" in line and "beyond its compute and output host buffers" in line, f"the line names the plan's over-room estimate ({line[:160]})")
det = vw.SpillDetector(pb, room_mib=13824, plan_over_mib=2.4 * 1024)
check(feed_all(det, [(12731, 214.0)] * 4) == [], "the plan figure alone is not a warning: the residual must be there too (60 MiB)")

print("LAUNCHER-1937 (PC 12-29, the LAUNCHER-1932 screen warm-up: pinned 2425.25 MiB = compute 150.49 + output 3.79 + model 2270.97, shared 308 MiB, clean)")
pw = vw.Pinned(); pw.set_llama(["sched_reserve:  Vulkan_Host compute buffer size =   150.49 MiB", "llama_context:  Vulkan_Host  output buffer size =     3.79 MiB",
                                "load_tensors:  Vulkan_Host model buffer size =  2270.97 MiB"], True)
check(abs(pw.total() - 154.28) < 0.01 and abs(pw.llama_model_mib - 2270.97) < 0.01, f"only compute + output count as pinned in shared memory ({pw.total():.2f} MiB)")
check(abs(pb.total() - 154.28) < 0.01, "the 09:22 lines: compute + output only, the model buffer apart")
det = vw.SpillDetector(pw, room_mib=14221)
ev = feed_all(det, [(14566, 308.0)] * 6)
check(ev == [], f"the clean warm-up start (residual 154 MiB, card full) does not warn at start ({[(e['kind'], e['moved']) for e in ev]})")
det = vw.SpillDetector(pw, room_mib=14221)
ev = feed_all(det, [(14566, 2718.0)] * 4)
check(len(ev) == 1 and ev[0]["kind"] == "at_start", f"the same plan with the 09:22 shared figure warns at start ({[(e['kind'], e['moved']) for e in ev]})")
line = vw.warning_line({"kind": "spill", "ded": 14811.0, "sha": 335.0, "moved": 334.0, "ded_peak": 15003.0, "pinned": pw.total(), "weak": False}, others_mib=898)
check("shared GPU memory beyond its compute and output host buffers rose about 334 MiB since its first readings" in line and "Windows moved" not in line and "pinned compute + output host buffers 154 MiB" in line,
      f"main 12-29: the growth line says the measured rise, not a cause, and names what the pinned figure counts ({line[:200]})")
det = vw.SpillDetector(pw, room_mib=14221)      # screen run 1's trace (hand watch, every 10 s; the launcher reads every 2 s): 1.7 MiB after ready, 127 at the first request, 335 at 17:26
ev = feed_all(det, [(13200, 1.7)] * 5 + [(15003, 127.4)] * 5 + [(14811, 335.0)] * 3)
line = vw.warning_line(ev[0], others_mib=898) if ev else ""
check("beyond its compute and output host buffers rose about 181 MiB" in line and "shared 335 MiB" in line, f"critic-2 F1 on 6c2b49a0: the line's own figures agree (181 beyond the buffers, shared 335) ({line[:220]})")
check(len(ev) == 1 and ev[0]["kind"] == "spill" and 175 < ev[0]["moved"] < 185, f"LAUNCHER-1937: the baseline is floored at 0, so run 1 reads about 181 MiB, not 334 (dedicated 192 MiB under its peak: a likely real move) ({[(e['kind'], round(e['moved'])) for e in ev]})")
chk = vw.SpillDetector(pw, room_mib=14221)
feed_all(chk, [(14566, 308.0)] * 3)
check("residual (shared minus pinned) 154 to 154 MiB" in chk.summary(), f"the summary's residual uses compute + output ({chk.summary()[:120]})")

# LAUNCHER-1937 note (critic-2 12-29): with the plugin on, its pinned buffers are subtracted too, and every text says so
lp = vw.warning_line({"kind": "spill", "ded": 12900, "sha": 900, "moved": 237, "ded_peak": 13100, "pinned": 599, "plugin_mib": 258, "weak": False}, others_mib=None, ncmoe=None)
check("beyond its compute and output host buffers and the plugin's pinned buffers rose about 237 MiB" in lp and "pinned compute + output host buffers 341 MiB + the plugin's 258 MiB" in lp, f"plugin on: the rise line names the plugin's buffers ({lp[:220]})")
la = vw.warning_line({"kind": "at_start", "ded": 12900, "sha": 900, "moved": 600, "ded_peak": 13100, "pinned": 599, "plugin_mib": 258, "weak": False})
check("shared system memory beyond its compute and output host buffers and the plugin's pinned buffers" in la, "plugin on: the at-start line names them too")
lo = vw.warning_line({"kind": "spill", "ded": 12900, "sha": 900, "moved": 237, "ded_peak": 13100, "pinned": 154, "plugin_mib": 0.0, "weak": False})
check("plugin" not in lo and "pinned compute + output host buffers 154 MiB" in lo, "plugin off: as before")
check("and the plugin's pinned buffers" in vw.start_line(True, True, True, plugin=True) and "plugin" not in vw.start_line(True, True, True), "ready line: names the plugin's buffers only when it is on")
print(f"\n{'FAILED: ' + str(len(fails)) if fails else 'all passed'}")
sys.exit(1 if fails else 0)
