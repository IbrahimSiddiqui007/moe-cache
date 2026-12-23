#!/usr/bin/env python3
"""LAUNCHER-1649 (rule 8): the Windows GPU room changes smoothly with the other programs' use. The old rule took
llama-server's free figure whole on one side of "free >= card - others" and took the others off it on the other side:
a 16304 MiB card with 15000 MiB free gave 14.36 GiB of room at 1300 MiB of desktop use and 13.08 GiB at 1304 MiB."""
import os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
import moe_cache as mc

fails = []
def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)

MIB = 1024 * 1024
TOTAL, DRIVER = 16304.0, 15000.0

def room(others, driver=DRIVER, total=TOTAL):
    a = types.SimpleNamespace()
    text = "\\\\pc\\gpu process memory(pid_4_luid_0x0_0x1_phys_0)\\dedicated usage|%d" % int(others * MIB)
    old = os.environ.get("MOE_CACHE_LEARN_ROOM")
    os.environ["MOE_CACHE_LEARN_ROOM"] = "0"           # no learned ceiling: the fresh room alone
    try:
        mc.real_room_stage(a, (0, "Vulkan0", driver, total), types.SimpleNamespace(gpu_process_text=lambda: text))
    finally:
        if old is None:
            os.environ.pop("MOE_CACHE_LEARN_ROOM", None)
        else:
            os.environ["MOE_CACHE_LEARN_ROOM"] = old
    return getattr(a, "room_gib", driver / 1024)

def old_by_driver(total, driver, others):
    by_card = total - others
    return driver - others if driver >= by_card else driver

# the named case: 1300 vs 1304 MiB of desktop use give nearly the same room (within 16 MiB), and the old rule did not
r1300, r1304 = room(1300), room(1304)
check(abs(r1300 - r1304) * 1024 <= 16, f"1300 vs 1304 MiB of desktop use: room {r1300:.2f} vs {r1304:.2f} GiB (within 16 MiB)")
check(r1304 <= r1300, "more desktop use never gives more room")
o13, o1304 = min(TOTAL - 1300, old_by_driver(TOTAL, DRIVER, 1300)), min(TOTAL - 1304, old_by_driver(TOTAL, DRIVER, 1304))
check(o13 - o1304 > 1000, f"the old rule jumped at the line ({o13:.0f} vs {o1304:.0f} MiB before the reserve): the test sees the bug")

# smooth and never rising over a sweep of the others' use and of the free figure
prev = None; worst = 0.0
for o in range(0, 4001, 4):
    v = mc.room_by_driver(TOTAL, DRIVER, o)
    if prev is not None:
        worst = max(worst, abs(v - prev))
        if v > prev + 1e-9:
            fails.append(f"room rose at others {o}")
    prev = v
check(worst <= 8.0 + 1e-9, f"others' use 0-4000 MiB in 4 MiB steps: the largest step is {worst:.0f} MiB (at most twice the step)")
prev = None; worst = 0.0
for d in range(10000, 16305, 4):
    v = mc.room_by_driver(TOTAL, d, 1300)
    if prev is not None:
        worst = max(worst, abs(v - prev))
        if v < prev - 1e-9:
            fails.append(f"room fell as the free figure rose at {d}")
    prev = v
check(worst <= 4.0 + 1e-9, f"free figure 10000-16304 MiB in 4 MiB steps: the largest step is {worst:.0f} MiB, never falling")

# the two sides away from the band keep the old answers
for d, o in ((15770, 1331), (15000, 1304), (16000, 500), (12000, 1300), (13000, 1500), (11000, 2400)):
    check(mc.room_by_driver(TOTAL, d, o) == old_by_driver(TOTAL, d, o), f"free {d} / others {o}: the same as before ({old_by_driver(TOTAL, d, o):.0f} MiB)")
# inside the band the careful side: critic N2's 12000 free with 2400 held
check(mc.room_by_driver(TOTAL, 12000, 2400) == TOTAL - 2 * 2400, "free 12000 / others 2400 (inside the band): the card's size minus twice the others (11504 MiB)")
# the sweep over others at other free figures too
for dr in (14000, 15500, 16000):
    vals = [mc.room_by_driver(TOTAL, dr, o) for o in range(0, 4001, 4)]
    check(all(b <= a + 1e-9 for a, b in zip(vals, vals[1:])) and max(abs(b - a) for a, b in zip(vals, vals[1:])) <= 8.0 + 1e-9, f"free {dr}: smooth and never rising over others 0-4000 MiB")

print("room cliff: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
