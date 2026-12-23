#!/usr/bin/env python3
"""MULTIMODEL-003: the guard against other llama-server instances (default on, --no-share-ram off), model-free.
   python3 tests/share_ram_test.py
Pure parts: share_ram_plan (budget cut, --ram kept, 2 GB floor, the line names each process with RAM and VRAM), drm_vram_bytes (DRM fdinfo, one client
counted once), win_vram_by_pid (Windows GPU Process Memory counters). share_ram_start on a fake machine: a.ram set only when the budget really shrinks.
Never touch: os.kill / signal sending raise while the whole check runs. The launcher path end to end is in tests/dense_share_test.py."""
import os, sys, tempfile, types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc                # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

GB = 10**9

# --- share_ram_plan ---
ram, line, short = mc.share_ram_plan([(10, 8 * GB), (11, 4 * GB)], {10: 5 * GB}, 28 * GB, 26 * GB, None)
check(ram == "16.0" and not short, f"28 GB cap, 12 GB held by two others, 26 GB room alone: budget cut to 16.0 GB (got {ram})")
check("pid 10: RAM 8.0 GB, VRAM 5.0 GB" in line and "pid 11: RAM 4.0 GB, VRAM not readable" in line, "the line names each process with its RAM and VRAM")
check("left untouched" in line and "--no-share-ram" in line, "the line says the others are left alone and how to opt out")
ram, line, short = mc.share_ram_plan([(10, 2 * GB)], {}, 28 * GB, 20 * GB, None)
check(ram is None and "already fits" in line and not short, "room alone (20 GB) already under cap minus held (26 GB): no cut")
ram, line, short = mc.share_ram_plan([(10, 8 * GB)], {}, 28 * GB, 26 * GB, "12")
check(ram is None and "--ram 12 GB as given" in line, "a --ram of the user's is kept")
ram, line, short = mc.share_ram_plan([(10, 27 * GB)], {}, 28 * GB, 26 * GB, None)
check(ram is None and short and "only 1.0 GB" in line, "others hold nearly all of the cap: no cut below 2 GB, a warning")
ram, line, short = mc.share_ram_plan([(10, 4 * GB)], {}, None, 20 * GB, None)
check(ram is None and not short and "no memory cap" in line and "20.0 GB" in line,
      f"critic F3: no cap (--max-ram 0): free RAM already leaves out the others, so no cut (was 16.0, taken off twice) (got {ram})")
ram, line, short = mc.share_ram_plan([(1, 5 * GB)], {}, None, 10 * GB, None)
check(ram is None and "cut" not in line.split("not cut")[0], f"critic F3 case: 5 GB held, no cap, 10 GB free: no cut (got {ram})")
ram, line, short = mc.share_ram_plan([(1, 5 * GB)], {}, None, None, None)
check(ram is None and not short and "0.0 GB" not in line.split("they hold")[1] and "could not be read" in line,
      "critic F3: cap and free RAM both unknown: the list only, never '0.0 GB of the 0.0 GB cap'")
ram, line, short = mc.share_ram_plan([(1, 5 * GB)], {}, 28 * GB, None, None)
check(ram == "23.0", f"cap known, free RAM not readable: cap minus held (got {ram})")
ram, line, short = mc.share_ram_plan([(1, 5 * GB)], {}, None, 10 * GB, "8")
check(ram is None and "--ram 8 GB as given" in line and "cap leaves" not in line, "no cap, --ram given: kept, no cap figure")

# --- drm_vram_bytes: a fake /proc ---
with tempfile.TemporaryDirectory() as proc:
    fd = os.path.join(proc, "4242", "fdinfo"); os.makedirs(fd)
    open(os.path.join(fd, "5"), "w").write("pos:\t0\ndrm-driver:\tamdgpu\ndrm-pdev:\t0000:03:00.0\ndrm-client-id:\t17\ndrm-memory-vram:\t2097152 KiB\n")
    open(os.path.join(fd, "6"), "w").write("pos:\t0\ndrm-driver:\tamdgpu\ndrm-pdev:\t0000:03:00.0\ndrm-client-id:\t17\ndrm-memory-vram:\t2097152 KiB\n")   # same client, 2nd fd
    open(os.path.join(fd, "7"), "w").write("pos:\t0\ndrm-driver:\txe\ndrm-pdev:\t0000:00:02.0\ndrm-client-id:\t3\ndrm-resident-vram0:\t1 GiB\n")
    open(os.path.join(fd, "8"), "w").write("pos:\t0\nflags:\t02\n")                                                                    # not a DRM fd
    check(mc.drm_vram_bytes(4242, proc=proc) == 2 * 2**30 + 2**30, "DRM fdinfo: amdgpu 2 GiB (one client through two fds counted once) + xe 1 GiB")
    check(mc.drm_vram_bytes(9999, proc=proc) is None, "no such process: None")
    os.makedirs(os.path.join(proc, "77", "fdinfo"))
    check(mc.drm_vram_bytes(77, proc=proc) is None, "a process with no DRM fd: None")

# --- win_vram_by_pid ---
text = ("\\\\pc\\gpu process memory(pid_4242_luid_0x0_0x1_phys_0)\\dedicated usage|3221225472;"
        "\\\\pc\\gpu process memory(pid_4242_luid_0x0_0x1_phys_0)\\shared usage|99;"
        "\\\\pc\\gpu process memory(pid_51_luid_0x0_0x1_phys_0)\\dedicated usage|1048576\n"
        "\\\\pc\\gpu adapter memory(luid_0x0_0x1_phys_0)\\dedicated usage|9999999999")
check(mc.win_vram_by_pid(text) == {4242: 3 * 2**30, 51: 2**20}, "Windows counters: dedicated usage per pid; shared and adapter rows ignored")
check(mc.win_vram_by_pid("") == {}, "Windows counters: empty text -> {}")

# --- share_ram_start on a fake machine, with every way of touching a process made to fail ---
class M:
    def __init__(self, others): self.others = others
    def other_llama_servers(self): return self.others
    def other_servers_vram(self, pids): return {p: GB for p in pids}
    def mem_cap(self): return 28 * GB
    def mem_for_server(self, ram): return 26 * GB
said = []
real = (mc.say, os.kill, getattr(os, "killpg", None))
def no_touch(*a, **k):
    raise AssertionError("a process was signalled")
mc.say = lambda msg, err=False: said.append(msg)
os.kill = no_touch
if real[2]:
    os.killpg = no_touch
try:
    a = types.SimpleNamespace(ram=None, share_ram=False)
    mc.share_ram_start(a, M([(5, 10 * GB)]))
    check(a.ram == "18.0" and any("budget is cut to 18.0 GB" in s for s in said), "default: 10 GB held elsewhere -> budget 18.0 GB and one line")
    said.clear(); a = types.SimpleNamespace(ram=None, share_ram=False)
    mc.share_ram_start(a, M([]))
    check(a.ram is None and not said, "default, nobody else running: nothing set, nothing printed")
    said.clear(); a = types.SimpleNamespace(ram=None, share_ram=False)
    m = M([(5, 10 * GB)]); m.mem_cap = lambda: None
    mc.share_ram_start(a, m)
    check(a.ram is None and any("no memory cap" in s for s in said), "critic F3: share_ram_start with the cap off passes no cap: no cut (was free RAM used as the cap)")
    said.clear(); a = types.SimpleNamespace(ram=None, share_ram=True)
    mc.share_ram_start(a, M([]))
    check(a.ram is None and any("no other llama-server" in s for s in said), "--share-ram asked for, nobody running: the one line")
    # the real readers on this machine (whatever runs here) must not raise and must only read
    got = mc.other_llama_servers()
    check(isinstance(got, list) and all(isinstance(p, int) and isinstance(b, int) for p, b in got), f"other_llama_servers() on this machine: a list of (pid, bytes) ({len(got)} found)")
    check(isinstance(mc.other_servers_vram([p for p, _ in got]), dict), "other_servers_vram() on this machine: a dict")
except AssertionError as e:
    check(False, f"never touch the other processes: {e}")
finally:
    mc.say, os.kill = real[0], real[1]
    if real[2]:
        os.killpg = real[2]


# --- the launcher's own server is not "another" one (a re-plan or a retry while its child runs) ---
with tempfile.TemporaryDirectory() as proc:
    for pid, ppid, name in ((100, 1, "python3"), (200, 100, "llama-server"), (300, 200, "sh (x) y"), (400, 300, "llama-server"), (500, 1, "llama-server")):
        os.makedirs(os.path.join(proc, str(pid)))
        open(os.path.join(proc, str(pid), "stat"), "w").write(f"{pid} ({name}) S {ppid} 0 0\n")
    pp = lambda x: mc.linux_ppid(x, proc=proc)
    check(mc.linux_ppid(300, proc=proc) == 200, "linux_ppid reads the field after a name with spaces and ')'")
    check(mc.is_descendant(200, 100, pp) and mc.is_descendant(400, 100, pp), "child and grandchild of the launcher (pid 100) are its own")
    check(not mc.is_descendant(500, 100, pp), "a server started elsewhere (parent 1) is another one")

# --- the flag ---
a, extra, argv = mc.parse_server(["m.gguf", "--no-share-ram"])
check(a.no_share_ram is True, "--no-share-ram is a launcher flag")
a, extra, argv = mc.parse_server(["m.gguf"])
check(a.no_share_ram is False, "the check is on by default")

print("FAILED: " + "; ".join(fails) if fails else "all ok")
sys.exit(1 if fails else 0)
