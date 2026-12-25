#!/usr/bin/env python3
"""MULTIMODEL-003: the guard against other llama-server instances (default on, --no-share-ram off), model-free.
   python3 tests/share_ram_test.py
Pure parts: share_ram_plan (budget cut, --ram kept, 2 GB floor, the line names each process with RAM and VRAM), drm_vram_bytes (DRM fdinfo, one client
counted once), win_vram_by_pid (Windows GPU Process Memory counters). share_ram_start on a fake machine: a.ram set only when the budget really shrinks.
Never touch: os.kill / signal sending raise while the whole check runs. The launcher path end to end is in tests/dense_share_test.py."""
import os, sys, tempfile, types
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)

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
check(ram is None and not short and "the memory cap is off (--max-ram 0)" in line and "20.0 GB" in line,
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

# critic 12-23 FIX-7: 'off' only when the user switched the cap off; 'not known' otherwise
ram, line, short = mc.share_ram_plan([(1, 5 * GB)], {}, None, 10 * GB, None, cap_off=False)
check(ram is None and "the memory cap is not known" in line and "--max-ram 0" not in line, "cap unknown (not switched off): the line says 'not known', not '--max-ram 0'")
old = os.environ.get("MOE_CACHE_MAX_RAM_GB")
os.environ["MOE_CACHE_MAX_RAM_GB"] = "0"; off0 = mc.mem_cap_off()
os.environ["MOE_CACHE_MAX_RAM_GB"] = "28"; off28 = mc.mem_cap_off()
os.environ.pop("MOE_CACHE_MAX_RAM_GB"); offnone = mc.mem_cap_off()
if old is not None:
    os.environ["MOE_CACHE_MAX_RAM_GB"] = old
check(off0 and not off28 and not offnone, f"mem_cap_off(): True only for 0 ({off0}, {off28}, {offnone})")
check("of their own RAM (not counting mapped model files)" in mc.share_ram_plan([(1, 5 * GB)], {}, 28 * GB, 20 * GB, None)[1], "the line says the figure is the processes' own RAM (critic N6)")

# critic 12-23 FIX-3 (N6): Linux private RAM and the exact name
check(mc.linux_private_rss("Name:\tllama-server\nVmRSS:\t 9000000 kB\nRssAnon:\t 1000 kB\nRssFile:\t 8000000 kB\nRssShmem:\t 24 kB\n") == 1024 * 1024,
      "Linux: RssAnon + RssShmem, not VmRSS (which counts the mapped model file)")
check(mc.linux_private_rss("VmRSS:\t 2048 kB\n") == 2048 * 1024, "Linux: VmRSS when the kernel has no RssAnon line")
check(mc.linux_private_rss("Name:\tx\n") is None, "Linux: neither line: None")
with tempfile.TemporaryDirectory() as proc:
    for pid, comm in ((10, "llama-server"), (11, "llama-server-ui"), (12, "python3")):
        os.makedirs(os.path.join(proc, str(pid)))
        open(os.path.join(proc, str(pid), "comm"), "w").write(comm + "\n")
    os.symlink("/opt/kit/llama-server", os.path.join(proc, "12", "exe"))
    check(mc.linux_is_llama_server(10, proc) and not mc.linux_is_llama_server(11, proc), "Linux: comm 'llama-server' matches exactly; 'llama-server-ui' does not (was a prefix match)")
    check(mc.linux_is_llama_server(12, proc), "Linux: a process whose program file is llama-server matches (a renamed comm)")
    check(not mc.linux_is_llama_server(99, proc), "Linux: a gone process: False")

# critic 12-23 FIX-6: the Windows structures have the SDK's x64 sizes (checked here on any machine), and the name is read from WCHAR[260]
import ctypes
PE32, PMCX, FT = mc._win_structs()
check(ctypes.sizeof(PE32) == 568 and ctypes.sizeof(PMCX) == 80 and ctypes.sizeof(FT) == 8, f"Windows structs: PROCESSENTRY32W 568, PROCESS_MEMORY_COUNTERS_EX 80, FILETIME 8 ({ctypes.sizeof(PE32)}, {ctypes.sizeof(PMCX)}, {ctypes.sizeof(FT)})")
check(PE32.th32ParentProcessID.offset == 32 and PE32.szExeFile.offset == 44 and PMCX.PrivateUsage.offset == 72, "Windows structs: field offsets as in the SDK (parent pid 32, exe name 44, PrivateUsage 72)")
pe = PE32()
for i, c in enumerate("llama-server.exe"):
    pe.szExeFile[i] = ord(c)
check(pe.exe == "llama-server.exe", f"Windows: the exe name read from WCHAR[260] ({pe.exe!r})")

# critic 12-23 FIX-4 (N7): Windows pid reuse: a parent link counts only when the parent was created before the child
table = {100: (1, "python.exe", 50, None), 200: (100, "llama-server.exe", 60, 1), 300: (100, "llama-server.exe", 40, 1), 400: (200, "llama-server.exe", 70, 1)}
po = mc.win_parent_of(table)
check(mc.is_descendant(200, 100, po) and mc.is_descendant(400, 100, po), "Windows: a child and a grandchild created after the launcher are its own (critic N4: grandchildren too)")
check(not mc.is_descendant(300, 100, po), "Windows: a 'child' created BEFORE the launcher holds a reused pid: not the launcher's own (critic N7)")

# critic 12-23 FIX-1/2 (N4, N5): skip list and the launcher's own servers
os.environ["MOE_CACHE_SHARE_RAM_SKIP"] = "12, 34"
check(mc.share_ram_skip() == {12, 34}, "MOE_CACHE_SHARE_RAM_SKIP: the pids to leave out")
os.environ.pop("MOE_CACHE_SHARE_RAM_SKIP")
check(mc.share_ram_skip() == set(), "no MOE_CACHE_SHARE_RAM_SKIP: nothing left out")
real_win, real_wlp, real_ps, real_run = mc.WINDOWS, mc.win_llama_processes, mc.win_ps_llama_processes, mc.subprocess.run
try:
    mc.WINDOWS = True
    mc.win_llama_processes = lambda: None
    me = os.getpid()
    mc.win_ps_llama_processes = lambda: [(me, 0, 1, 500), (7, 3 * GB, me, 600), (8, 2 * GB, me, 400), (9, GB, 55, 10)]
    got = mc.other_llama_servers()
    check(got == [(8, 2 * GB), (9, GB)], f"Windows PowerShell fallback: own child (created after) out, reused-pid 'child' and others in ({got})")
    mc.win_ps_llama_processes = lambda: None
    mc.OWN_SERVER_PIDS.add(4242)
    mc.subprocess.run = lambda *x, **k: types.SimpleNamespace(stdout='"llama-server.exe","4242","Console","1","1,000 K"\n"llama-server.exe","77","Console","1","2,048 K"\n"llama-server-x.exe","78","Console","1","9 K"\n')
    got = mc.other_llama_servers()
    check(got == [(77, 2048 * 1024)], f"Windows tasklist fallback: the launcher's own server (OWN_SERVER_PIDS) out, exact name only ({got})")
finally:
    mc.WINDOWS, mc.win_llama_processes, mc.win_ps_llama_processes, mc.subprocess.run = real_win, real_wlp, real_ps, real_run
    mc.OWN_SERVER_PIDS.discard(4242)
src = launcher_src.read_launcher_src()
check(src.count("OWN_SERVER_PIDS.add(p.pid)") == 2, "both places that start a llama-server (run_child_once, the probe) record its pid")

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
    check(a.ram is None and any("memory cap is" in s for s in said), "critic F3: share_ram_start with the cap off passes no cap: no cut (was free RAM used as the cap)")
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
