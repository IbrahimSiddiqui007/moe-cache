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
    p.feed(f"moe-cache: pinned host buffer: +{plugin:.2f} MiB for hand-over compute, plugin total {plugin:.2f} MiB")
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
p.feed("moe-cache: pinned host buffer: +16.00 MiB for read-back, plugin total 333.00 MiB")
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
p.feed("moe-cache: pinned host buffer: +300.00 MiB for read-back, plugin total 617.00 MiB")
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
ev = feed_all(det, [(13300, 663.0 + 400)] + [(13300, 1063.0)] * 4)
check(len(ev) == 1 and ev[0]["kind"] == "at_start" and ev[0]["moved"] > 390, f"first reading 400 MiB over the pinned buffers near the room: warned at start ({[e['kind'] for e in ev]})")
det = vw.SpillDetector(pc_pinned(), room_mib=13505)
ev = feed_all(det, [(9000, 1063.0)] + [(9000, 1063.0)] * 4)
check(ev == [], "the same residual with dedicated far below the room: staging, not a spill at start")
det = vw.SpillDetector(pc_pinned(), room_mib=None)
ev = feed_all(det, [(9000, 1063.0)])
check(len(ev) == 1 and ev[0]["kind"] == "at_start", "room unknown: the residual alone counts at the first reading")

print("P2 12-26 (PC, Qwen3.6-35B-A3B UD-IQ3_XXS 64k, our default ncmoe 4): shared rose 8 -> 1142 MiB with about 920 MiB of the room left: no warning")
p2 = vw.Pinned(); p2.set_llama(["sched_reserve:  Vulkan_Host compute buffer size =   337.09 MiB", "llama_context:  Vulkan_Host  output buffer size =     3.79 MiB"], True)
p2.feed("moe-cache: pinned host buffer: +96.00 MiB for the long-prompt block's read-back, plugin total 96.00 MiB")
det = vw.SpillDetector(p2, room_mib=13998)                    # the plan's 13.67 GiB
ev = feed_all(det, [(12780, 8.0)] * 3 + [(12781, 875.3)] * 3 + [(13090, 1141.8)] * 4 + [(13075, 1141.8)] * 3 + [(13147, 1141.8)] * 3)
check(ev == [], f"the P2 run's readings: no spill warning (was a false one) ({[e['kind'] for e in ev]})")
check(det.grew > 1000 and "host-visible memory, not a spill" in det.summary(), "the summary says the shared rise was host-visible memory with room left")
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
check(ln.startswith("moe-cache: warning: GPU spill:") and "237 MiB" in ln and "other programs hold 2400 MiB" in ln and "--n-cpu-moe 8" in ln and "not measured" in ln, "warning line: figures, the others, the labelled hint")
check("another program" in ln and "own memory grew" in ln and "moves back" not in ln, "both causes named, no promise that it moves back (F-1)")
ln2 = vw.warning_line({"kind": "spill", "ded": 1, "sha": 2, "moved": 3, "ded_peak": 4, "pinned": None, "weak": True}, ncmoe=None)
check("--n-cpu-moe" not in ln2 and "not known at this log level" in ln2, "no hint without a known --n-cpu-moe; the weak mode is said")
check(vw.start_line(False, True) is None and vw.start_line(True, True).startswith("moe-cache: GPU spill watch: on") and "--no-vram-watch" in vw.start_line(True, True), "start line: none on Linux, one on Windows naming the off flag")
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
check(sum(1 for m in said if m.startswith("moe-cache: warning: GPU spill:")) == 1 and any("other programs hold 2400 MiB" in m for m in said), "one warning, with the others read at the warning")
check(slept[0] == vw.SETTLE_S and set(slept[1:]) == {vw.EVERY_S}, f"settle, then every {vw.EVERY_S} s ({slept[:3]})")
check(fc.closed, "the PDH query is closed when the server ends")
s = vw.summary_line(st)
check(s and s.startswith("moe-cache: GPU spill watch:") and "1 warning(s)" in s and "readings" in s, f"exit summary line ({s})")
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

print(f"\n{'FAILED: ' + str(len(fails)) if fails else 'all passed'}")
sys.exit(1 if fails else 0)
