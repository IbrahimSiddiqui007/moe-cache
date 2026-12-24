#!/usr/bin/env python3
"""LAUNCHER-1691 (owner yes E-344, v0.4.0): on the stock path a MoE model with CPU-side experts whose file plus prompt cache plus reserve fits the RAM the server may use
loads with --load-mode none and one start line; the plugin path, all experts on the GPU, CPU-only, --exact, --stock, -ot, a load flag of yours (--load-mode mmap after --)
and a model that does not fit keep mmap. Through the real command_stage on a fake machine and a faked file size, no model.
    python3 tests/loadmode_stock_none_test.py"""
import contextlib, io, os, sys, tempfile, types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
import moe_cache as mc  # noqa: E402

FAILS = []
GIB = 2 ** 30


def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c:
        FAILS.append(w)


d = tempfile.mkdtemp()
f = os.path.join(d, "m.gguf")
open(f, "wb").close()
FAKE_SIZE = {f: int(12.3 * GIB)}
_real_getsize = os.path.getsize
os.path.getsize = lambda p: FAKE_SIZE[p] if p in FAKE_SIZE else _real_getsize(p)


class PCMachine(mc.Machine):
    windows = True
    def __init__(self, avail): self.avail = avail
    def mem_total(self): return 32 * GIB
    def mem_cap(self): return 28 * GIB
    def mem_for_server(self, ram): return self.avail
    def mem_available(self): return self.avail
    def list_devices(self, ls): return ""
    def run(self, cmd, **kw): return types.SimpleNamespace(returncode=0, stdout="", stderr="")


def stage(avail=24 * GIB, ncmoe="4", method="none (stock)", extra=("--cache-ram", "2048"), args=(), windows=True):
    a, _, _ = mc.parse_server([f, "--no-pin", *args])
    m = PCMachine(avail); m.windows = windows
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        cmd, _ = mc.command_stage(a, "llama-server", f, 65536, 8080, ncmoe, list(extra), [], None, False, method, "p", m)
    return cmd[cmd.index("--load-mode") + 1], out.getvalue()


mode, say = stage()
check(mode == "none" and "moe-cache: load: --load-mode none (default on the stock path with CPU-side experts)" in say and "--load-mode mmap after --" in say and "a forecast" in say and "drafting off" in say and "1.3 GiB higher" in say and " GB" not in say.split("--load-mode none (default")[1].split("\n")[0],
      f"stock path, 4 expert layers on the CPU, 12.3 GiB file, 24 GiB for the server: --load-mode none and one start line ({mode})")
check(say.count("moe-cache: load: --load-mode none") == 1, "the start line is printed once")
mode, say = stage(windows=False)
check(mode == "mmap" and "--load-mode mmap kept on Linux" in say and "Windows only" in say and "a forecast" in say, f"Linux: mmap stays and the start line says why (main 12-25: the laptop measured none slower and with less free RAM) ({mode})")
mode, say = stage(ncmoe="0")
check(mode == "mmap" and "moe-cache: load:" not in say, f"all experts on the GPU (--n-cpu-moe 0): mmap stays, nothing measured there ({mode})")
mode, say = stage(method="preload")
check(mode == "mmap" and "moe-cache: load:" not in say, f"the plugin path: mmap stays (the plugin maps the experts itself; a model bigger than RAM must not be read whole) ({mode})")
mode, say = stage(avail=16 * GIB)
check(mode == "mmap", f"12.3 GiB file + 2 GiB prompt cache + 4 GiB reserve does not fit 16 GiB: mmap stays ({mode})")
mode, say = stage(args=["--exact"])
check(mode == "mmap", f"--exact keeps mmap ({mode})")
mode, say = stage(extra=("--cache-ram", "2048", "--load-mode", "mmap"))
check(mode == "mmap" and "moe-cache: load:" not in say, f"--load-mode mmap after -- (the off switch) keeps mmap ({mode})")
mode, say = stage(extra=("--cache-ram", "2048", "-ot", "blk\\.0\\.ffn_.*=CPU"))
check(mode == "mmap", f"an -ot of yours: mmap stays ({mode})")
mode, say = stage(extra=("--cache-ram", "2048", "--no-mmap"))
check("moe-cache: load:" not in say, "--no-mmap of yours: the rule says nothing")
check(mc.LOAD_NONE_BY_RULE[0] is False, "not locked for the commit check: on Windows it may still step back to mmap (none raises private commit: 15.5 -> 16.8 GB on the PC)")
print("loadmode_stock_none_test: " + ("PASS" if not FAILS else f"FAIL ({len(FAILS)})"))
sys.exit(1 if FAILS else 0)
