#!/usr/bin/env python3
"""PATCH-1648: the launcher sets GGML_VK_PIPELINE_CACHE_DIR (patch 0110) to <cache>/vk-pipeline-cache by default, only where the kit's note lists 0110; the user's own value
(also empty = off) wins; --no-vk-pipeline-cache and --exact leave it unset; every case with 0110 in the kit prints one start line. Mocked machine, no model, no GPU."""
import contextlib, io, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner")); sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import moe_cache as mc   # noqa: E402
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
def get(args, win=False, stock=False, ls="llama-server"):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"] + args)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        e = mc.memory_env_stage(a, ls, "lib.so", "m.gguf", "p", stock, "off", M(win))[3]
    OUT[0] = buf.getvalue()
    return [v for k, v in e if k == "GGML_VK_PIPELINE_CACHE_DIR"]
def lines():
    return [l for l in OUT[0].splitlines() if "Vulkan pipeline cache" in l]
os.environ.pop("GGML_VK_PIPELINE_CACHE_DIR", None)
T = tempfile.mkdtemp(); PL = os.path.join(T, "llama-server"); NOTE = os.path.join(T, "PATCHES-moe-cache.txt")
mc.CACHE_DIR = os.path.join(T, "cache", "moe-cache")          # never the real user cache in a test
WANT = os.path.join(mc.CACHE_DIR, "vk-pipeline-cache")
open(NOTE, "w").write("llama.cpp b13565 + moe-cache patches 0004,0020,0108,0110 built in, switches all off\n")
for win in (False, True):
    nm = "Windows" if win else "Linux"
    check(get([], win, ls=PL) == [WANT] and len(lines()) == 1 and "on (default)" in lines()[0] and WANT in lines()[0] and "--no-vk-pipeline-cache" in lines()[0],
          f"{nm}, kit with 0110: set to <cache>/vk-pipeline-cache, one 'on (default)' line naming the folder and the off flag")
check(get([], stock=True, ls=PL) == [WANT], "stock engine on the kit's llama.cpp: also set (the patch is in llama.cpp, not the plugin)")
check(get(["--no-vk-pipeline-cache"], ls=PL) == [] and len(lines()) == 1 and "off (--no-vk-pipeline-cache)" in lines()[0], "--no-vk-pipeline-cache: unset, one 'off' line")
check(get(["--exact"], ls=PL) == [] and len(lines()) == 1 and "off (--exact)" in lines()[0], "--exact: unset, one 'off (--exact)' line")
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
print("FAIL" if FAILS else "PASS", "vk_pipeline_cache_env_test")
sys.exit(1 if FAILS else 0)
