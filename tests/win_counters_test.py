#!/usr/bin/env python3
"""LAUNCHER-1725 (E-356 B.1): planner/win_counters.py, the native PDH read of the GPU memory counters that replaced one PowerShell start per read.
The text it builds from PDH instance names must read exactly as the PowerShell text did (the recorded PC capture of 2026-11-12 gives both); the fallback to PowerShell
when the native read gives nothing; on Windows the real readers run (a runner without GPU counters may read nothing, but nothing may raise).
   python3 tests/win_counters_test.py"""
import csv, os, sys
import os
os.environ.setdefault("MOE_CACHE_REAL_ROOM", "0")      # the learned GPU room is on by default (LAUNCHER-1839): this test checks plans, not learning, so it never reads the real cache


HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
import win_counters as wc  # noqa: E402
import gguf_plan as gp  # noqa: E402
import real_room as rr  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def capture(name):
    """the recorded typeperf CSV -> (PowerShell-style text, [(wildcard path, [(instance, value)])] as PDH gives it)"""
    rows = [r for r in csv.reader(open(os.path.join(HERE, "tests", "data", name), encoding="utf-8-sig")) if r]
    pairs = [(h, v) for h, v in zip(rows[0][1:], rows[1][1:]) if h and v.strip()]
    text = ";".join(f"{h}|{v}" for h, v in pairs)
    by = {}
    for h, v in pairs:
        p = h.split("\\", 3)[-1]                       # '\\pc\GPU Process Memory(pid_1_luid_..)\Dedicated Usage' -> 'GPU Process Memory(pid_..)\Dedicated Usage'
        obj, rest = p.split("(", 1)
        inst, tail = rest.rsplit(")", 1)
        by.setdefault(f"\\{obj}(*){tail}", []).append((inst, float(v)))
    return text, list(by.items())


ps_p, pdh_p = capture("gpu_counters_pc_20261112_process.csv")
ps_a, pdh_a = capture("gpu_counters_pc_20261112_adapter.csv")
check([p for p, _ in pdh_p] == [wc.PROC_DEDICATED] and [p for p, _ in pdh_a] == [wc.ADAPTER_DEDICATED], "the capture's counters are the paths win_counters asks PDH for")
nat = wc.as_text(pdh_p + pdh_a)
old = gp.others_dedicated_mib(ps_p + ";" + ps_a)
new = gp.others_dedicated_mib(nat)
check(old is not None and new is not None and abs(old - new) < 1e-6, f"real PC capture: the native text gives the same other-programs figure as the PowerShell text ({new} vs {old} MiB)")
check(abs(gp.others_dedicated_mib(wc.as_text(pdh_p)) - gp.others_dedicated_mib(ps_p)) < 1e-6, "process counters only: the same plain sum")
for pid in (10580, 12520, 13676):
    check(gp.parse_gpu_process_counters(nat, pid) == gp.parse_gpu_process_counters(ps_p, pid), f"pid {pid}: the same dedicated figure from both texts")
    check(abs((gp.others_dedicated_mib(nat, pid) or 0) - (gp.others_dedicated_mib(ps_p + ";" + ps_a, pid) or 0)) < 1e-6, f"pid {pid} excluded: the same others figure")
shared = [(wc.PROC_DEDICATED, [("pid_42_luid_0x00000000_0x000145FA_phys_0", 3.0 * 2**30)]), (wc.PROC_SHARED, [("pid_42_luid_0x00000000_0x000145FA_phys_0", 512 * 2**20), ("pid_7_luid_0x00000000_0x000145FA_phys_0", 2**30)])]
d, s = gp.parse_gpu_process_counters(wc.as_text(shared), 42)
check(abs(d - 3072) < 1e-6 and abs(s - 512) < 1e-6, f"the watch's read (dedicated + shared of this pid only): {d} / {s} MiB")
check(wc.as_text([]) == "" and wc.as_text(None) == "" and wc.as_text([(wc.PROC_DEDICATED, [(None, 1.0), ("x", None)])]) == "", "nothing read: empty text")

calls = []
def ps(t):
    def f():
        calls.append(1)
        return t
    return f
wc.LAST_SOURCE[0] = None
check(wc.read([wc.PROC_DEDICATED], ps("PS"), reader=lambda paths: pdh_p) == wc.as_text(pdh_p) and wc.LAST_SOURCE[0] == "native" and not calls, "native text with process counters: used, PowerShell not started")
check(wc.read([wc.PROC_DEDICATED], ps("PS"), reader=lambda paths: []) == "PS" and wc.LAST_SOURCE[0] == "PowerShell" and calls, "native read empty: PowerShell as before")
calls.clear()
check(wc.read([wc.PROC_DEDICATED], ps("PS"), reader=lambda paths: pdh_a) == "PS" and calls, "native text with only the adapter counter: PowerShell too (the old path keeps its cases)")
def boom(paths):
    raise OSError("PdhOpenQuery failed")
check(wc.read([wc.PROC_DEDICATED], ps(""), reader=boom) == "" and wc.LAST_SOURCE[0] is None, "native error and PowerShell empty: '' and no source")
def ps_boom():
    raise OSError("no powershell")
check(wc.read([wc.PROC_DEDICATED], ps_boom, reader=boom) == "", "both raise: '' (never raises)")
if os.name != "nt":
    check(wc.native_text([wc.PROC_DEDICATED]) == "", "not Windows: no native read")

# `moe_cache.py room`: the DXGI budget beside the counters' room (the PC read that decides whether the budget can plan, LAUNCHER-1725 part 2)
ad = [{"name": "AMD Radeon RX 9070 XT", "dedicated": 16304 * 2**20, "budget": 13800 * 2**20, "usage": 0, "software": False},
      {"name": "Microsoft Basic Render Driver", "dedicated": 0, "budget": None, "usage": None, "software": True}]
wc.LAST_SOURCE[0] = "native"
lines = rr.now_text(adapters=ad, counters=nat)
check(len(lines) == 2 and "9070 XT" in lines[1] and "DXGI budget 13800 MiB" in lines[1] and "other programs on this card 1965 MiB (native)" in lines[1] and "(DXGI)" in lines[1]
      and f"room {16304 - new - 300:.0f} MiB" in lines[1] and "Basic Render" not in "".join(lines), f"room: one line per hardware adapter, budget and counters' room side by side ({lines})")
wc.LAST_SOURCE[0] = None
l2 = rr.now_text(adapters=[dict(ad[0], budget=None, usage=None)], counters="")
check("DXGI budget not read" in l2[1] and "other programs on this card not read" in l2[1] and "room " not in l2[1].split("counters:")[1], f"room: missing figures say 'not read', no room without the counters ({l2})")
# critic F4: each adapter gets the other programs' use on ITS LUID (the capture: card 0x145FA, iGPU 0x16A03), not the busiest card's figure
two = [dict(ad[0], luid=(0, 0x145FA)), {"name": "AMD Radeon(TM) Graphics", "luid": (0, 0x16A03), "dedicated": 512 * 2**20, "budget": 400 * 2**20, "usage": 0, "software": False}]
l3 = rr.now_text(adapters=two, counters=nat)
ig = gp.others_dedicated_mib(";".join(x for x in nat.split(";") if "0x00016a03" in x.lower()))
check(len(l3) == 3 and "on this card 1965 MiB" in l3[1] and (f"on this card {ig:.0f} MiB" in l3[2]) and ig != new and "room under 1 GiB" in l3[2],
      f"per-LUID figures: the iGPU line has its own ({ig} MiB) and says its room is under 1 GiB ({l3})")
check(rr.now_text(adapters=[], counters="")[1].strip() == "DXGI: no hardware adapter read", "room: no adapter read: one plain line")
if os.name != "nt":
    check(rr.now_text() == [], "room: not Windows: no section")

if os.name == "nt":
    lines = rr.now_text()
    check(isinstance(lines, list) and lines and lines[0].startswith("this machine now"), f"Windows: room's live section answers ({lines})")
    # the real readers: a CI runner has no GPU process counters (or only some); any answer is fine, a raise or a wrong type is not
    t = wc.native_text([wc.PROC_DEDICATED, wc.ADAPTER_DEDICATED])
    check(isinstance(t, str), f"Windows: the real native read returns text ({len(t)} characters)")
    t2 = gp.counters_text()
    check(isinstance(t2, str) and wc.LAST_SOURCE[0] in ("native", "PowerShell", None), f"Windows: counters_text answers (source {wc.LAST_SOURCE[0]}, {len(t2)} characters)")
    t3 = rr.process_counters_text(os.getpid())
    check(isinstance(t3, str), f"Windows: process_counters_text answers ({len(t3)} characters)")

print(f"\n{'FAIL' if fails else 'PASS'}: {len(fails)} failed")
sys.exit(1 if fails else 0)
