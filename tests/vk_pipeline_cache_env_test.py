#!/usr/bin/env python3
"""PATCH-1648: the launcher sets GGML_VK_PIPELINE_CACHE_DIR (patch 0110) to <cache>/vk-pipeline-cache by default, only where the kit's note lists 0110; the user's own value
(also empty = off) wins; --no-vk-pipeline-cache and --exact leave it unset; every case with 0110 in the kit prints one start line. Mocked machine, no model, no GPU."""
import contextlib, io, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner")); sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import moe_cache as mc   # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
GIB = 2 ** 30
FAILS = []
def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c: FAILS.append(w)
class M(mc.Machine):
    def __init__(self, windows): self._w = windows
    @property
    def windows(self): return self._w
    def mem_for_server(self, r): return 17 * GIB
    def mem_available(self): return 17 * GIB
    def mem_total(self): return 31 * GIB
    def mem_cap(self): return 27 * GIB
    def cgroup_limit(self): return None
    def load_env(self, ls, lib, method="auto"): return [("LD_PRELOAD", lib)], "preload"
OUT = [""]
def get(args, win=False, stock=False, ls="llama-server", cmd=None, dry=False):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"] + args + (["--stock"] if stock else []))
    buf = io.StringIO()
    e = []
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        mc.vk_pipeline_cache_stage(a, ls, e, cmd or [ls, "-m", "m.gguf", "-ngl", "99"], M(win), dry)
    OUT[0] = buf.getvalue()
    return [v for k, v in e if k == "GGML_VK_PIPELINE_CACHE_DIR"]
def lines():
    return [l for l in OUT[0].splitlines() if "Vulkan pipeline cache" in l]
os.environ.pop("GGML_VK_PIPELINE_CACHE_DIR", None)
T = tempfile.mkdtemp(); PL = os.path.join(T, "llama-server"); NOTE = os.path.join(T, "PATCHES-moe-cache.txt")
mc.CACHE_DIR = os.path.join(T, "cache", "moe-cache")          # never the real user cache in a test
WANT = os.path.join(mc.CACHE_DIR, "vk-pipeline-cache")
open(NOTE, "w").write("llama.cpp b13565 + moe-cache patches 0004,0020,0108,0110 built in, switches all off\n")
os.environ.pop("LOCALAPPDATA", None)
check(get([], ls=PL, dry=True) == [WANT] and not os.path.lexists(WANT) and "dry run makes no folder" in OUT[0], "--dry-run / --plan-json: the plan shows the folder, none is made")
for win in (False, True):
    nm = "Windows" if win else "Linux"
    check(get([], win, ls=PL) == [WANT] and len(lines()) == 1 and "on (default)" in lines()[0] and WANT in lines()[0] and "--no-vk-pipeline-cache" in lines()[0],
          f"{nm}, kit with 0110: set to <cache>/vk-pipeline-cache, one 'on (default)' line naming the folder and the off flag")
check(get([], stock=True, ls=PL) == [WANT], "stock engine on the kit's llama.cpp: also set (the patch is in llama.cpp, not the plugin)")
check(get(["--no-vk-pipeline-cache"], ls=PL) == [] and len(lines()) == 1 and "off (--no-vk-pipeline-cache)" in lines()[0], "--no-vk-pipeline-cache: unset, one 'off' line")
check(get(["--exact"], ls=PL) == [] and len(lines()) == 1 and "off (--exact)" in lines()[0], "--exact: unset, one 'off (--exact)' line")
check(get([], ls=PL, cmd=[PL, "-m", "m.gguf", "-ngl", "0", "--device", "none"]) == [] and len(lines()) == 1 and "not used (--device none" in lines()[0],
      "CPU-only (--device none, from --cpu-only or the user's own): no folder, one 'not used' line")
check(get([], ls=PL, cmd=[PL, "--device=None"]) == [], "--device=None (any case): not used")
check(get([], ls=PL, cmd=[PL, "--device", "Vulkan0"]) == [WANT], "--device Vulkan0: used")
if os.name != "nt":
    import shutil, stat
    check(stat.S_IMODE(os.lstat(WANT).st_mode) == 0o700, "the folder is made private (mode 0700) under the user's cache folder")
    os.chmod(WANT, 0o755)
    check(get([], ls=PL) == [WANT] and stat.S_IMODE(os.lstat(WANT).st_mode) == 0o700, "an existing folder of ours open to others is narrowed to 0700 and used")
    shutil.rmtree(WANT); os.makedirs(os.path.join(T, "elsewhere")); os.symlink(os.path.join(T, "elsewhere"), WANT)
    check(get([], ls=PL) == [] and len(lines()) == 1 and "off (" in lines()[0] and "not a folder" in lines()[0], "a link in place of the folder: not used, an 'off' line says why")
    os.remove(WANT)
    real_uid = os.getuid
    os.getuid = lambda: real_uid() + 1
    try:
        check(get([], ls=PL) == [] and "belongs to another user" in OUT[0], "a folder owned by another user: not used, said")
    finally:
        os.getuid = real_uid
    if os.getuid() != 0:
        os.chmod(WANT, 0o500)
        check(get([], ls=PL) == [] and len(lines()) == 1 and "off (" in lines()[0] and "cannot be used" in lines()[0], "a folder that cannot be written: off, said at start (not 'on')")
        os.chmod(WANT, 0o700)
    check(get([], ls=PL) == [WANT] and not [f for f in os.listdir(WANT) if f.startswith(".write-test-")], "the write test leaves no file behind")
    os.chmod(WANT, 0o755)
    check(get([], True, ls=PL) == [WANT] and stat.S_IMODE(os.lstat(WANT).st_mode) == 0o755, "mocked Windows machine: the Windows branch runs (no owner or mode check, nothing narrowed)")
    os.environ["LOCALAPPDATA"] = os.path.join(T, "lad")
    WWANT = os.path.join(T, "lad", "moe-cache", "vk-pipeline-cache")
    check(get([], True, ls=PL) == [WWANT] and os.path.isdir(WWANT), "mocked Windows machine with LOCALAPPDATA: the folder is made under it")
    check(get([], False, ls=PL) == [WANT], "Linux machine: LOCALAPPDATA ignored")
    os.environ.pop("LOCALAPPDATA", None)
    shutil.rmtree(WANT)
    open(WANT, "w").close()
    check(get([], ls=PL) == [] and "off (" in OUT[0], "a file in place of the folder: not used, said")
    os.remove(WANT)
check(mc.vk_pipeline_cache_dir(windows=True, env={"LOCALAPPDATA": r"C:\\Users\\u\\AppData\\Local"}) == os.path.join(r"C:\\Users\\u\\AppData\\Local", "moe-cache", "vk-pipeline-cache"),
      "Windows: the folder is under %LOCALAPPDATA% (per user)")
check(mc.vk_pipeline_cache_dir(windows=True, env={}) == WANT, "Windows without LOCALAPPDATA: the launcher's cache folder")
check(mc.vk_pipeline_cache_dir(windows=False, env={"LOCALAPPDATA": "x"}) == WANT, "Linux: the launcher's cache folder (LOCALAPPDATA ignored)")
os.environ["GGML_VK_PIPELINE_CACHE_DIR"] = "/my/vkc"
check(get([], ls=PL) == [] and len(lines()) == 1 and "/my/vkc" in lines()[0] and "kept" in lines()[0], "user folder: not added twice (it reaches the server from the environment), one 'kept' line")
check(get(["--exact"], ls=PL) == [] and "kept" in OUT[0], "user folder with --exact: the user's word wins")
if os.name != "nt":
    UF = os.path.join(T, "userfolder"); os.makedirs(UF); os.chmod(UF, 0o775)
    os.environ["GGML_VK_PIPELINE_CACHE_DIR"] = UF
    check(get([], ls=PL) == [] and "writable by group or others" in OUT[0] and "chmod 700" in OUT[0], "user folder open to group: the line says llama.cpp will not use it, and why")
    os.chmod(UF, 0o700)
    check(get([], ls=PL) == [] and "will not use" not in OUT[0], "user folder 0700: no warning")
os.environ["GGML_VK_PIPELINE_CACHE_DIR"] = ""
check(get([], ls=PL) == [] and len(lines()) == 1 and "off (your GGML_VK_PIPELINE_CACHE_DIR is empty)" in lines()[0], "user set empty: off, said")
os.environ.pop("GGML_VK_PIPELINE_CACHE_DIR", None)
open(NOTE, "w").write("llama.cpp b13565 + moe-cache patches 0004,0020,0108 built in, switches all off\n")
check(get([], ls=PL) == [] and lines() == [], "kit without 0110: unset, no line")
open(NOTE, "w").write("llama.cpp b13565 + moe-cache patches 0004,01100 built in, switches all off\n")
check(get([], ls=PL) == [] and lines() == [], "a patch number that only contains 0110 (01100): unset, no line")
os.remove(NOTE)
check(get([], ls=PL) == [] and lines() == [], "official llama-server (no note): unset, no line")
check(get([]) == [] and lines() == [], "no kit folder at all: unset, no line")
a, _, _ = mc.parse_server(["m.gguf", "--no-vk-pipeline-cache"])
check(a.no_vk_pipeline_cache is True, "--no-vk-pipeline-cache parses")
a, _, _ = mc.parse_server(["m.gguf"])
check(a.no_vk_pipeline_cache is False, "default: the flag is off")
P110 = os.path.join(HERE, "..", "patches", "llama.cpp", "0110-vk-pipeline-cache.patch")
check('getenv("GGML_VK_PIPELINE_CACHE_DIR")' in open(P110, encoding="utf-8").read(), "patch 0110 reads the variable this launcher sets")
# critic f6b8e5f1 F4 (rule 7 fair arms): every speed-test arm that starts the launcher runs with the cache off, so arm order gives no warm start
import types   # noqa: E402
import moe_cache_bench as mb   # noqa: E402
_ns = types.SimpleNamespace(llama_server="ls", ctx=65536, ram=None, extra=[])
check(all("--no-vk-pipeline-cache" in mb.arm_argv("m.gguf", m, _ns, 8080) for m in ("stock", "moe-cache")), "bench-report: both arms pass --no-vk-pipeline-cache")
check("--no-vk-pipeline-cache" in mb.plan_argv("m.gguf", "ls", None, 65536, []), "bench-report: the plan probe passes it too")
for f in ("tools/prefill_ab.py", "tools/agent_bench_pair.sh", "tools/conversation_bench_pair.sh", "tools/agent_bench_pair.ps1", "tools/conversation_bench_pair.ps1"):
    src = open(os.path.join(HERE, "..", f), encoding="utf-8").read()
    check("--no-vk-pipeline-cache" in src, f"{f}: its launcher arms pass --no-vk-pipeline-cache")
# PATCH-1674 G4: a kit with 0110 but no Vulkan device in llama-server's own list gets no folder and says so; an unknown list keeps the old behaviour
check(mc.vk_devices_listed("Available devices:\n  Vulkan0: NVIDIA GeForce RTX 4060 (8188 MiB, 7900 MiB free)\n") is True, "device list with Vulkan0: True")
check(mc.vk_devices_listed("Available devices:\n  CUDA0: NVIDIA GeForce RTX 4060 (8188 MiB, 7900 MiB free)\n") is False, "device list with only CUDA0: False")
check(mc.vk_devices_listed("") is None and mc.vk_devices_listed(None) is None and mc.vk_devices_listed("Available devices:\n") is None, "no list or an empty list: None (not known)")
os.environ.pop("GGML_VK_PIPELINE_CACHE_DIR", None)
open(NOTE, "w").write("llama.cpp b13565 + moe-cache patches 0004,0020,0108,0110 built in, switches all off\n")     # the kit with 0110 again (cases above changed it)
_ga = mc.parse_server
def _no_vk(argv):
    a, x, y = _ga(argv); a.vk_devices = False; return a, x, y
mc.parse_server = _no_vk
check(get([], ls=PL) == [] and len(lines()) == 1 and "not used (this llama-server lists no Vulkan device)" in lines()[0], "a kit with 0110 and no Vulkan device: no folder, one 'not used' line")
mc.parse_server = _ga
check(get([], ls=PL) == [WANT], "vk_devices not set (no list read): used as before")
# PATCH-1670: the sweep of files of older drivers, and PATCH-1674 G2: a .write-test-* file left by a killed start
import time as _t
SW = os.path.join(T, "sweep"); os.makedirs(SW)
NOW = _t.time(); DAY = 86400
U1, U2 = "a" * 32, "b" * 32
def mk(n, age_days):
    pth = os.path.join(SW, n); open(pth, "w").write("x"); os.utime(pth, (NOW - age_days * DAY, NOW - age_days * DAY)); return pth
new_nv = mk("ggml-vk-10de-28e0-00000101-%s.cache" % U1, 1)            # current NVIDIA driver
old_nv = mk("ggml-vk-10de-28e0-00000100-%s.cache" % U2, 40)           # older driver, 40 days: goes
mid_nv = mk("ggml-vk-10de-28e0-000000ff-%s.cache" % U2, 10)           # older driver, 10 days: stays (under 30)
intel = mk("ggml-vk-8086-a7a0-00000001-%s.cache" % U1, 90)            # the only file of another card, 90 days: stays (newest of its card)
other = mk("notes.txt", 400)                                          # not 0110's: stays
wt_old = mk(".write-test-abc", 1)                                     # a killed start's test file, a day old: goes
wt_new = os.path.join(SW, ".write-test-now"); open(wt_new, "w").write("x")   # one being written now: stays
gone = sorted(mc.vk_pipeline_cache_sweep(SW, now=NOW))
check(gone == sorted([os.path.basename(old_nv), os.path.basename(wt_old)]), "sweep removes only an older driver's file over 30 days and an old .write-test file (%s)" % gone)
check(all(os.path.exists(x) for x in (new_nv, mid_nv, intel, other, wt_new)), "sweep keeps the newest file per card, a recent older one, another card's only file, other files and a fresh test file")
if os.name != "nt":
    os.symlink(new_nv, os.path.join(SW, "ggml-vk-10de-28e0-00000001-%s.cache" % U2))
    check(sorted(mc.vk_pipeline_cache_sweep(SW, now=NOW + 100 * DAY)) == sorted([os.path.basename(mid_nv), ".write-test-now"]) and os.path.exists(new_nv), "sweep never follows or removes a link; the newest real file stays")
check(mc.vk_pipeline_cache_sweep(os.path.join(T, "no-such")) == [], "sweep of a missing folder: nothing, no error")
outside = os.path.join(T, "ggml-vk-10de-28e0-00000001-%s.cache" % U1)          # main 12-26: a 0110-named file outside our folder, very old
open(outside, "w").write("x"); os.utime(outside, (NOW - 400 * DAY, NOW - 400 * DAY))
mc.vk_pipeline_cache_sweep(SW, now=NOW + 400 * DAY)
check(os.path.exists(outside), "sweep never touches a file outside its own folder (a 0110-named file in the parent folder stays)")
import launcher_src  # noqa: E402
_src = launcher_src.read_launcher_src()
check("a.vk_devices = vk_devices_listed(dev_listing)" in _src and _src.index("a.vk_devices = vk_devices_listed(dev_listing)") < _src.index("    vk_pipeline_cache_stage(a, ls, env, cmd, machine, dry)"),
      "the launch sets a.vk_devices from the server's own device list before the pipeline cache stage")
print("FAIL" if FAILS else "PASS", "vk_pipeline_cache_env_test")
sys.exit(1 if FAILS else 0)
