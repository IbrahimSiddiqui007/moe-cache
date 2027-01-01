#!/usr/bin/env python3
"""Planner / tuner / launcher checks on a real MoE GGUF (I13; CI runs it on Granite 1B). No GPU needed: VRAM is passed in.
   python3 tests/planner_test.py MODEL.gguf     a real GGUF (CI: Granite 1B in identity.yml)
   python3 tests/planner_test.py                a synthetic 18 GB MoE header, no download (sparse file) and a fake llama-server: runs model-free in quick.yml (AUD-091)
Checks rules that must hold for any model: more VRAM never puts more expert layers on the CPU, the margin is respected, the micro-batch is one the
tuner knows, plan.py's answer is in range, and the launcher passes --vram to the tuner in GiB (audit A12) and --gpu-margin through (audit A05)."""
import json, os, shutil, subprocess, sys, time, types
import sparsefile                       # big fake files stay sparse on Windows too (CI disk)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
import gguf_plan  # noqa: E402

import stat, tempfile  # noqa: E402
_TMP = tempfile.mkdtemp(prefix="planner_test_")
import atexit, shutil  # noqa: E402
atexit.register(shutil.rmtree, _TMP, True)
if len(sys.argv) > 1:
    model = sys.argv[1]
else:
    sys.path.insert(0, os.path.join(HERE, "tests"))
    import launch_plan_test as _lpt            # noqa: E402  (its synthetic GGUF writer)
    model = os.path.join(_TMP, "synthetic-moe.gguf")
    _lpt.make_synthetic_model(model)
    # a fake llama-server and plugin file: the launcher only asks the server for --help / --list-devices / --version
    _fake_ls = os.path.join(_TMP, "llama-server")
    with open(_fake_ls, "w") as f:
        f.write("#!/bin/sh\ncase \"$*\" in\n *--list-devices*) echo 'Available devices:' ;;\n *--version*) echo 'version: 11966 (ff0d396)' ;;\n *) printf 'usage: llama-server\\n  --cache-ram N\\n' ;;\nesac\nexit 0\n")
    os.chmod(_fake_ls, os.stat(_fake_ls).st_mode | stat.S_IXUSR)
    open(os.path.join(_TMP, "libggml-moe-cache.so"), "w").write("MOE_CACHE_GPU_BLOCK_CAP_MIB")   # a current build (LAUNCHER-1303 c)
    os.environ["LLAMA_SERVER"] = _fake_ls
    os.environ["MOE_CACHE_LIB"] = os.path.join(_TMP, "libggml-moe-cache.so")
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

lay = gguf_plan.model_layout(model)
check(lay["n_layers"] > 0 and lay["expert_bytes_per_layer"] > 0, f"layout: {lay['n_layers']} layers, {lay['expert_bytes_per_layer'] / 1e6:.1f} MB experts per layer")

GIB = 2**30
prev = None
for gib in (2, 3, 4, 6, 8, 12, 16, 24):
    t = gguf_plan.tune(model, 8192, free=gib * GIB, want_cache=False)
    check(t["ub"] in (512, 1024, 2048), f"tune at {gib} GiB: ub {t['ub']} is a known micro-batch")
    ncm = min(t["n_cpu_moe"], lay["n_layers"])
    if prev is not None:
        check(ncm <= prev, f"tune at {gib} GiB: {ncm} CPU expert layers <= {prev} with less VRAM")
    prev = ncm

# a larger margin can only keep the same or more expert layers on the CPU
a = gguf_plan.tune(model, 8192, free=8 * GIB, want_cache=False, reserve_gb=0.5)
b = gguf_plan.tune(model, 8192, free=8 * GIB, want_cache=False, reserve_gb=3.0)
check(min(b["n_cpu_moe"], lay["n_layers"]) >= min(a["n_cpu_moe"], lay["n_layers"]), "a 3 GB margin keeps at least as many expert layers on the CPU as 0.5 GB")

# plan.py (the launcher's first opinion) answers in range
out = subprocess.run([sys.executable, os.path.join(HERE, "planner", "plan.py"), model, "--ctx", "8192", "--vram-gib", "8", "--ram-gib", "16", "--json"],
                     capture_output=True, text=True, timeout=120)
try:
    info = json.loads(out.stdout)
    check(0 <= info["n_cpu_moe"] <= lay["n_layers"], f"plan.py: n_cpu_moe {info['n_cpu_moe']} within 0..{lay['n_layers']}")
except Exception as e:
    check(False, f"plan.py --json: {e} {out.stderr[-300:]}")

# the launcher's dry run: --vram is GiB for the tuner too, --gpu-margin reaches the tuner
def dry(*extra):
    env = dict(os.environ, MOE_CACHE_MAX_RAM_GB="0")      # no machine-dependent memory cap: a 16 GB CI runner capped --ram 32 to ~12 GB and the 18 GB model stopped "fitting"
    env.setdefault("MOE_CACHE_LIB", os.path.join(HERE, "build", "libggml-moe-cache.so"))
    r = subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py"), "server", model, "--ram", "4", "--always-plugin", "--dry-run", *extra],
                       capture_output=True, text=True, timeout=300, env=env)
    out = r.stdout + r.stderr
    if "plugin not built" in out or "NJAE_LIB points to a file that does not exist" in out:
        # stop with the reason instead of failing every launcher check (a fresh worktree has no build/; 2026-10-27 that read as 16 planner bugs)
        sys.exit(f"planner_test: the launcher checks need the plugin: run ./build.sh first (or set NJAE_LIB). Launcher said: {out.strip().splitlines()[-1]}")
    return out
def ncmoe(text):
    import re
    m = re.search(r"--n-cpu-moe (\d+)", text)
    return int(m.group(1)) if m else None
for v in ("2", "4", "8"):
    want = min(gguf_plan.tune(model, 8192, free=float(v) * GIB, want_cache=False)["n_cpu_moe"], 999)
    got = ncmoe(dry("--vram", v, "--no-floor"))          # LAUNCHER-1646: the tuner's own answer (the floor may then take fewer CPU layers: tests/floor_test.py)
    check(got == want, f"launcher --vram {v} --no-floor: --n-cpu-moe {got} equals the tuner at {v} GiB ({want})")
    fl = ncmoe(dry("--vram", v))
    check(fl is not None and fl <= want, f"launcher --vram {v} (floor on): --n-cpu-moe {fl} at most the tuner's {want}")
lo, hi = ncmoe(dry("--vram", "8", "--gpu-margin", "0.2")), ncmoe(dry("--vram", "8", "--gpu-margin", "3"))
check(lo is not None and hi is not None and hi >= lo, f"launcher --gpu-margin 3 keeps at least as many CPU expert layers ({hi}) as 0.2 ({lo})")

# a stock run (model fits, or --stock) needs no plugin build (T5: Nemotron Bolt on the PC stopped with "plugin not built" before deciding stock)
def dry_nolib(*extra):
    env = dict(os.environ, MOE_CACHE_MAX_RAM_GB="0", MOE_CACHE_LIB=os.path.join(HERE, "no-such-dir", "libggml-moe-cache.so"))
    r = subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py"), "server", model, "--dry-run", "--vram", "4", *extra],
                       capture_output=True, text=True, timeout=300, env=env)
    return r.returncode, r.stdout + r.stderr
FIT = "8" if len(sys.argv) > 1 else "32"          # GB that hold the whole model (Granite 1B: 8; the synthetic 18 GB MoE: 32)
for args, what in ((("--ram", FIT), "fits in RAM"), (("--ram", FIT, "--stock"), "--stock")):
    rc, out = dry_nolib(*args)
    check(rc == 0 and "does not exist" not in out and "running stock llama-server" in out and "GGML_BACKEND_PATH" not in out and "LD_PRELOAD" not in out,
          f"launcher, plugin missing, {what}: runs stock without asking for the plugin (rc {rc})")
# stock with CPU expert layers: short batches stay on the CPU (GGML_OP_OFFLOAD_MIN_BATCH; T5); a user's own value wins; the plugin run never gets it
rc, out = dry_nolib("--ram", FIT, "--vram", "0.3")
check(rc == 0 and (ncmoe(out) or 0) > 0 and "GGML_OP_OFFLOAD_MIN_BATCH=512" in out, f"launcher stock, {ncmoe(out)} CPU expert layers: GGML_OP_OFFLOAD_MIN_BATCH=512 set")
os.environ["GGML_OP_OFFLOAD_MIN_BATCH"] = "77"
rc, out = dry_nolib("--ram", FIT, "--vram", "0.3")
del os.environ["GGML_OP_OFFLOAD_MIN_BATCH"]
check(rc == 0 and "GGML_OP_OFFLOAD_MIN_BATCH=512" not in out, "launcher stock: the user's GGML_OP_OFFLOAD_MIN_BATCH is kept")
check("GGML_OP_OFFLOAD_MIN_BATCH" not in dry("--vram", "0.3"), "launcher plugin run: no GGML_OP_OFFLOAD_MIN_BATCH")
# DECODE-1168: the threshold was measured for MoE stock runs with CPU expert layers only; a dense layer split (Qwen3.8-27B, laptop, 8.9k-token prompt: 173 tok/s with 512, 300 unset) never gets it
sys.path.insert(0, os.path.join(HERE, "bin"))   # identity.yml runs this file alone (python3 tests/planner_test.py MODEL): bin/ must be on the path before this import (c78f61c imported first)
import types, moe_cache as _mc
_a = types.SimpleNamespace(stock=True, api_stock=None)
_env, _ = _mc.stock_env_stage(_a, [], True, "28", 10e9, 30e9, "plugin", dense=False)
check(("GGML_OP_OFFLOAD_MIN_BATCH", "512") in _env, "stock_env_stage: MoE with CPU expert layers -> GGML_OP_OFFLOAD_MIN_BATCH=512 (where it was measured)")
_env, _ = _mc.stock_env_stage(_a, [], True, "28", 10e9, 30e9, "plugin", dense=True)
check(not any(k == "GGML_OP_OFFLOAD_MIN_BATCH" for k, _ in _env), "stock_env_stage: dense layer split -> no GGML_OP_OFFLOAD_MIN_BATCH (DECODE-1168)")
# plugin_for_partial_offload (v0.3.8): the model fits in RAM, then (a) every expert fits the GPU -> stock; (b) some expert layers stay on the CPU -> the plugin;
# --stock, --cpu-only and MOE_CACHE_STOCK_WHEN_FITS=1 -> stock; the plugin library missing (above) -> stock without asking for it. Real plugin build, no --always-plugin.
sys.path.insert(0, os.path.join(HERE, "bin"))
def dry_lib(*extra, env_extra=None):
    env = dict(os.environ, MOE_CACHE_MAX_RAM_GB="0", **(env_extra or {}))
    env.setdefault("MOE_CACHE_LIB", os.path.join(HERE, "build", "libggml-moe-cache.so"))
    r = subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py"), "server", model, "--dry-run", "--ram", FIT, *extra],
                       capture_output=True, text=True, timeout=300, env=env)
    return r.returncode, r.stdout + r.stderr
PARTIAL = "some layers keep their experts on the CPU"
def runs_plugin(out): return "LD_PRELOAD" in out or "GGML_BACKEND_PATH" in out
rc, out = dry_lib("--vram", "64")
check(rc == 0 and PARTIAL not in out and not runs_plugin(out) and "running stock llama-server" in out, f"fits in RAM and every expert fits the GPU: stock (rc {rc})")
rc, out = dry_lib("--vram", "0.3")
check(rc == 0 and PARTIAL in out and runs_plugin(out) and (ncmoe(out) or 0) > 0, f"fits in RAM, {ncmoe(out)} expert layers on the CPU: the plugin runs")
rc, out = dry_lib("--vram", "0.3", "--stock")
check(rc == 0 and PARTIAL not in out and not runs_plugin(out), "partial offload with --stock: stock")
rc, out = dry_lib("--vram", "0.3", env_extra={"MOE_CACHE_STOCK_WHEN_FITS": "1"})
check(rc == 0 and PARTIAL not in out and not runs_plugin(out), "partial offload with NJAE_STOCK_WHEN_FITS=1: stock")
rc, out = dry_lib("--vram", "0.3", env_extra={"MOE_CACHE_STOCK_WHEN_FITS": "0"})
check(rc == 0 and PARTIAL in out and runs_plugin(out), "NJAE_STOCK_WHEN_FITS=0 is not the switch: the plugin still runs")
# NO GPU (owner decision 2026-11-08): the plugin-for-fits default is NOT limited to machines with a GPU. --vram takes only positive numbers, so 0.05 GiB stands for "no usable GPU
# memory": the planner puts every expert layer on the CPU and the plugin still runs (the unit checks below use the planner's own 0.0 answer)
rc, out = dry_lib("--vram", "0.05")
check(rc == 0 and PARTIAL in out and runs_plugin(out) and ncmoe(out) == lay["n_layers"], f"almost no GPU memory, fits in RAM: the plugin runs, all {ncmoe(out)} expert layers on the CPU (rc {rc})")
_nogpu = _mc.planner_answer(model, 8192, 32.0, 0.0)
check(_nogpu["n_cpu_moe"] == lay["n_layers"], f"planner with 0 GiB of GPU memory: every expert layer on the CPU ({_nogpu['n_cpu_moe']} of {lay['n_layers']})")
# the unit: a fake machine, each branch of the function
class _M:
    lib = "/x/libggml-moe-cache.so"
    def __init__(self, ncmoe_=5, exists=True, ls_api="3", lib_api="3", raises=False):
        self.n, self.ex, self.la, self.lb, self.rs = ncmoe_, exists, ls_api, lib_api, raises
    def pick_lib(self, ls): return self.lib
    def ls_api(self, ls): return self.la
    def lib_api(self, lib): return self.lb
    def lib_exists(self, lib): return self.ex
    def mem_cap(self): return None
    def mem_for_server(self, ram): return 32 * GIB
    def planner_answer(self, model, ctx, ram, vram):
        if self.rs: raise RuntimeError("no planner answer")
        return {"n_cpu_moe": self.n, "layers": lay["n_layers"]}
    def gpu_total_free_bytes(self): return None      # follow-up 9: the engine check counts the desk reserve like the plan (unknown here: none)
    def free_vram_source(self): return None
    def free_vram_bytes(self):          # since the planner map fix 1 the placement is gguf_plan.tune's (as stock runs it): a big card -> 0 on the CPU, a tiny one -> some
        return (64 if self.n == 0 else 0.3) * GIB
_A = lambda **kw: __import__("types").SimpleNamespace(**{**dict(stock=False, cpu_only=False, ram="32", vram=None, gpu_margin=None, leave_room=False), **kw})
_old_env = {k: os.environ.pop(k, None) for k in ("MOE_CACHE_STOCK_WHEN_FITS", "MOE_CACHE_LIB")}
try:
    f = lambda a, m: _mc.plugin_for_partial_offload(a, "llama-server", model, 8192, m)
    check(bool(f(_A(), _M(5))), "plugin_for_partial_offload: experts on the CPU -> the line (plugin)")
    check(f(_A(), _M(0)) is None, "plugin_for_partial_offload: every expert on the GPU (n_cpu_moe 0) -> None (stock)")
    check(f(_A(stock=True), _M(5)) is None and f(_A(cpu_only=True), _M(5)) is None, "plugin_for_partial_offload: --stock and --cpu-only -> None")
    os.environ["MOE_CACHE_STOCK_WHEN_FITS"] = "1"
    check(f(_A(), _M(5)) is None, "plugin_for_partial_offload: NJAE_STOCK_WHEN_FITS=1 -> None")
    del os.environ["MOE_CACHE_STOCK_WHEN_FITS"]
    check(f(_A(), _M(5, exists=False)) is None, "plugin_for_partial_offload: no plugin build -> None")
    check(f(_A(), _M(5, ls_api="2", lib_api="3")) is None, "plugin_for_partial_offload: plugin built for another backend API -> None")
    check(f(_A(), _M(5, raises=True)) is None, "plugin_for_partial_offload: planner fails -> None (stock)")
    os.environ["MOE_CACHE_LIB"] = os.path.join(HERE, "no-such-dir", "libggml-moe-cache.so")
    check(f(_A(), _M(5, exists=False)) is None, "plugin_for_partial_offload: NJAE_LIB names a missing file -> None (was: asked for the plugin because the default build existed)")
    del os.environ["MOE_CACHE_LIB"]
    # no GPU: the planner puts every expert layer on the CPU (--vram 0): the plugin is asked for, no GPU requirement (owner decision 2026-11-08)
    check(bool(f(_A(vram="0"), _M(lay["n_layers"]))), "plugin_for_partial_offload: no GPU (all expert layers on the CPU) -> the plugin, as on a GPU machine")
    # LAUNCHER-1303 critic (pick-3): the stock-or-plugin check cuts the long-prompt block room only where the plan will (cut_block of its plugin=True tune)
    import gguf_plan as _gp
    class _MC(_M):
        def __init__(self, cap, **k): super().__init__(**k); self.cap = cap
        def lib_has_block_cap(self, lib): return self.cap
    _seen_cut, _real_tune = [], _gp.tune
    def _spy(*a_, **k_):
        if k_.get("plugin"): _seen_cut.append(k_.get("cut_block"))
        return _real_tune(*a_, **k_)
    _gp.tune = _spy
    try:
        for _tag, _ea, _cap, _env, _want in (("current plugin", {}, True, None, True), ("plugin without the cap", {}, False, None, False), ("--exact", {"exact": True}, True, None, False),
                                              ("MOE_CACHE_GPU_CHUNKS=0", {}, True, "0", False)):
            if _env is not None: os.environ["MOE_CACHE_GPU_CHUNKS"] = _env
            _seen_cut.clear()
            f(_A(**_ea), _MC(_cap, ncmoe_=5))
            os.environ.pop("MOE_CACHE_GPU_CHUNKS", None)
            check(_seen_cut[:1] == [_want], f"plugin_for_partial_offload stock check: {_tag}: block-room cut {'on' if _want else 'off'} ({_seen_cut})")
    finally:
        _gp.tune = _real_tune
finally:
    for k, v in _old_env.items():
        if v is not None: os.environ[k] = v
rc, out = dry_nolib("--ram", "4", "--always-plugin")
check(rc != 0 and "NJAE_LIB points to a file that does not exist" in out, "launcher, plugin missing, --always-plugin: stops with the missing-file message")

# 128k+ context: LAUNCHER-1354 (owner 2026-12-03): the KV cache is f16 by default at every context; q8_0 only on --fast=kv or when f16 does not fit the GPU at all (tests/kv_f16_test.py has the fit cases)
_d = dry("--ctx", "131072", "--vram", "4")
check("q8_0 KV cache by default" not in _d and ("-ctk q8_0" not in _d or "does not fit the GPU at all" in _d), "launcher ctx 128k: no q8_0 KV 'by default' (f16, or q8_0 with the no-fit reason)")
check("-ctk q8_0" in dry("--ctx", "131072", "--vram", "4", "--fast=kv"), "launcher ctx 128k --fast=kv: q8_0 KV (opt-in)")
check("-ctk q8_0" not in dry("--ctx", "131072", "--vram", "4", "--exact"), "launcher ctx 128k --exact: f16 KV kept")
_d = dry("--ctx", "65536", "--vram", "4")      # LAUNCHER-1354: the same rule as at 128k above (granite at 64k does not fit 4 GiB with f16)
check("-ctk q8_0" not in _d or "does not fit the GPU at all" in _d, "launcher ctx 64k: f16 KV, or q8_0 only with the no-fit reason")
check("-ctk f16" in dry("--ctx", "131072", "--vram", "4", "--", "-ctk", "f16") and "q8_0 KV cache by default" not in dry("--ctx", "131072", "--vram", "4", "--", "-ctk", "f16"), "launcher ctx 128k with -ctk f16: the user's value wins")

# Windows core pinning (WINPIN): the launcher's parser of GetLogicalProcessorInformationEx records, on synthetic records (no Windows needed)
import importlib.util, struct  # noqa: E402
_sp = importlib.util.spec_from_file_location("moe_cache_launcher", os.path.join(HERE, "bin", "moe_cache.py"))
L = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(L)
sys.modules["moe_cache"] = L       # CLEANUP-812 (review F2/R6): the helpers split out of moe_cache.py read the launcher as `import moe_cache`; this makes that
                                    # the module this test patches (L.say, ...), as tests/heavy_background_test.py does
# the 128k+ q8_0 default skips --stock (plain llama.cpp to compare against) and machines without a GPU (q8_0 KV aborted on the CPU-only build)
check("-ctk q8_0" not in dry_nolib("--ctx", "131072", "--ram", "8", "--stock")[1], "launcher ctx 128k --stock: f16 KV")
if L.pick_gpu(L.list_devices(L.default_llama_server())) is None and not shutil.which("nvidia-smi"):          # CPU-only machine (CI); a machine whose nvidia-smi shows a card has a GPU plan (and 0.4 GiB free would make f16 not fit: q8_0 by the kv-fit rule)
    check("-ctk q8_0" not in dry("--ctx", "131072"), "launcher ctx 128k, no GPU listed and no --vram: f16 KV kept")
# AMD driver version for the checkpoint message (I44): fake winreg with two display adapters
_keys = {"": ["0000", "0001", "Properties"], "0000": {"DriverDesc": "AMD Radeon(TM) Graphics", "DriverVersion": "31.0.1.1"},
         "0001": {"DriverDesc": "AMD Radeon RX 9070 XT", "DriverVersion": "32.0.23034.4"}}
class _K:
    def __init__(self, n): self.n = n
    def __enter__(self): return self
    def __exit__(self, *a): return False
def _open(parent, sub):
    n = sub if sub in _keys else ""
    return _K(n)
def _query(k, v):
    if k.n not in _keys or not isinstance(_keys[k.n], dict) or v not in _keys[k.n]: raise OSError
    return (_keys[k.n][v], 1)
_fake = types.SimpleNamespace(HKEY_LOCAL_MACHINE=0, OpenKey=_open, QueryInfoKey=lambda k: (3, 0, 0), EnumKey=lambda k, i: _keys[""][i], QueryValueEx=_query)
_oldw, _oldm = L.WINDOWS, sys.modules.get("winreg")
L.WINDOWS = True; sys.modules["winreg"] = _fake
check(L.win_driver_version("AMD Radeon RX 9070 XT") == "32.0.23034.4", "win_driver_version: the discrete adapter's DriverVersion")
check(L.win_driver_version("AMD Radeon(TM) Graphics") == "31.0.1.1", "win_driver_version: the integrated adapter's own version")
check(L.win_driver_version("No such GPU") == "", "win_driver_version: unknown adapter gives ''")
check(L.driver_older("32.0.23034.4") and not L.driver_older("32.0.32015.7029") and not L.driver_older("32.0.32015.7030") and not L.driver_older("32.1.0.1")
      and L.driver_older("31.0.99999.9") and L.driver_older("32.0.32015.7028"), "driver_older: dotted integers compared (32.0.23034.4 old, 32.0.32015.7029 fixed)")
check(L.driver_older("") and L.driver_older("abc") and L.driver_older(None), "driver_older: unknown version counts as older (workaround stays)")
check(not L.driver_older("32.0.32015.7029.1") and not L.driver_older("33"), "driver_older: longer and shorter version strings")
L.WINDOWS = False
check(L.win_driver_version("AMD Radeon RX 9070 XT") == "", "win_driver_version: '' off Windows")
L.WINDOWS = _oldw
if _oldm is None: sys.modules.pop("winreg", None)
else: sys.modules["winreg"] = _oldm

# API key (option C): stable per-user key, 0600, not on the command line, hidden in the launcher's printout, CORS allow-list as environment
import tempfile  # noqa: E402
_kd = tempfile.mkdtemp()
L.CACHE_DIR = _kd; L.KEY_FILE = os.path.join(_kd, "sub", "api.key")
check(L.stored_key() == "", "api key: none until created")
k1 = L.stored_key(create=True); k2 = L.stored_key(create=True)
check(len(k1) >= 30 and k1 == k2 and L.stored_key() == k1, "api key: created once, stable, urlsafe")
if os.name != "nt":
    check(oct(os.stat(L.KEY_FILE).st_mode & 0o777) == "0o600", "api key: file mode 0600")
x = ["-c", "8192", "--api-key", "SECRET", "--alias", "m"]
check(L.take_api_key_from_args(x) == "SECRET" and x == ["-c", "8192", "--alias", "m"], "api key: --api-key KEY removed from llama-server's arguments")
x = ["--api-key=S2", "-c", "1"]
check(L.take_api_key_from_args(x) == "S2" and x == ["-c", "1"], "api key: --api-key=KEY form removed too")
check(L.take_api_key_from_args(["-c", "1"]) is None, "api key: none given -> None")
x = ["--api-key", "--x", "-c", "1"]       # words after `--`: the server's own parser always takes the next word as the key (TOOLS-1900 N6; the launcher's api_key_stage reads them this way)
check(L.take_api_key_from_args(x) == "--x" and x == ["-c", "1"], "api key: a key that starts with -- after -- is still taken and removed (llama-server reads it so)")
x = ["--api-key", "--x"]
check(L.take_api_key_from_args(x, launcher_words=True) is None and x == ["--api-key", "--x"], "api key: on the launcher's own words a next option is no key, both words are left for argparse")
check(L.key_for("http://127.0.0.1:1", "given") == "given", "api key: an explicit key wins (no request made)")
snip = L.agent_snippets(8080, "m", 65536, "TOPSECRET", hide_key=True)
check("TOPSECRET" not in snip and "bin/moe_cache.py key" in snip, "api key: the launcher's agent printout does not show the key")
check("TOPSECRET" in L.agent_snippets(None, "m", 65536, "TOPSECRET", base="http://x/v1", only="hermes"), "api key: connect's own printout still has the key")

def core(eff, mask, group=0):
    r = bytearray(48); struct.pack_into("<II", r, 0, 0, 48); r[9] = eff; struct.pack_into("<H", r, 30, 1); struct.pack_into("<QH", r, 32, mask, group)
    return bytes(r)
lunar = b"".join([core(1, 1 << i) for i in range(4)] + [core(0, 1 << i) for i in range(4, 8)])           # 4 P + 4 LPE, no hyper-threading
check(L.hybrid_masks(L.parse_core_records(lunar)) == (0xF, [4, 5, 6, 7]), "WINPIN: Lunar Lake 4P+4E -> -C 0xf, efficiency CPUs 4-7")
raptor = b"".join([core(1, 3 << (2 * i)) for i in range(6)] + [core(0, 1 << i) for i in range(12, 16)])    # 6 P with HT + 4 E
check(L.hybrid_masks(L.parse_core_records(raptor)) == (0x555, [12, 13, 14, 15]), "WINPIN: Raptor Lake 6P(HT)+4E -> -C 0x555 (one thread per P core)")
check(L.hybrid_masks(L.parse_core_records(b"".join(core(0, 1 << i) for i in range(8)))) is None, "WINPIN: one efficiency class -> no pinning")
check(L.parse_core_records(core(1, 1, group=1)) == [], "WINPIN: processor group 1 is ignored")
_g = set(); L.parse_core_records(lunar + core(1, 1, group=1), _g)
check(_g == {0, 1}, "WINPIN: the processor groups seen are reported (more than one: the launcher does not pin)")

# agent mode (AG1, I29): what --agent adds to the llama-server command, and the config snippets
ag = dry("--agent")
for want in ("-c 65536", "--jinja", "--ctx-checkpoints 8", "--alias ", "--slot-save-path ", "MOE_CACHE_HOST_RESERVE_MIB=1024"):
    check(want in ag, f"--agent: the command has '{want}'")
check("-c 32768" in dry("--agent", "--ctx", "32768"), "--agent --ctx 32768 keeps the given context")
check("--slot-save-path" not in dry("--agent", "--no-warm"), "--agent --no-warm: no warm-session slot directory")
if gguf_plan.mtp_layers(model)[0] == 0:
    check("--spec-type" not in ag and "MTP off: the model has no MTP head" not in ag, "--agent on a model without an MTP head: no --spec-type, and no MTP line (MTP is opt-in: nothing to say)")
else:
    check(("MTP on:" in ag) == ("--spec-type draft-mtp --spec-draft-n-max 2" in ag) and "MTP o" in ag, "--agent on a model with an MTP head: one line, args only when on")
check("--jinja" not in dry(), "no --agent: the command is unchanged (no --jinja added)")
check("MOE_CACHE_RAM_GIB=3.725" in dry(), "--ram 4 (GB) reaches the plugin as NJAE_RAM_GIB=3.725 (GiB), not 4 (B1)")
check("-ctk q8_0 -ctv q8_0" in dry("--fast") and "-ctk" not in dry("--vram", "8"), "--fast adds a q8_0 KV cache (I6); the default does not (f16 when it fits: --vram 8, whatever the machine's free GPU memory)")
check("-ctk q8_0 -ctv q8_0" in dry("--fast=kv") and "MOE_CACHE_ROUTE" not in dry("--fast=kv") and "NJAE_ROUTE" not in dry("--fast=kv"), "--fast=kv adds the q8_0 KV cache and no route skip")
check("MOE_CACHE_FEWER=2" in dry("--fast=fewer") and "MOE_CACHE_ROUTE=skip" in dry("--fast=fewer") and "MOE_CACHE_FEWER" not in dry("--fast") and "NJAE_FEWER" not in dry("--fast"), "--fast=fewer sets NJAE_FEWER=2 on top of --fast; --fast does not")
check(dry("--fast", "--", "-ctk", "f16").count("-ctk") == 1, "--fast keeps a -ctk given after the --")
check("MOE_CACHE_ROUTE_DROP=4" in dry("--fast=2") and "MOE_CACHE_ROUTE_DROP" not in dry("--fast") and "NJAE_ROUTE_DROP" not in dry("--fast"), "--fast=2 sets NJAE_ROUTE_DROP=4, --fast does not")
snip = L.agent_snippets(8099, "m1", 65536, None)
check("base_url: http://127.0.0.1:8099/v1" in snip and '"baseURL": "http://127.0.0.1:8099/v1"' in snip and "context_length: 65536" in snip,
      "agent snippets: Hermes and OpenCode blocks name the base URL and the context")

# starter profiles (I18): every shipped profile is a valid XUSE file without a fingerprint, named <arch>-<layers>x<experts>
import glob as _glob, re  # noqa: E402
k = gguf_plan.model_key(model)
check(k is not None and re.fullmatch(r"[A-Za-z0-9_.-]+-\d+x\d+", k or "") is not None, f"model_key: '{k}' has the form arch-LAYERSxEXPERTS")
# a synthetic .agent.usage file (none shipped yet): the same XUSE check and expert-count parse must hold for the name
_agent_sp = os.path.join(_TMP, "profiles", "qwen35moe-41x256.agent.usage")
os.makedirs(os.path.dirname(_agent_sp), exist_ok=True)
open(_agent_sp, "wb").write(b"XUSE" + struct.pack("<ii", 41, 256) + b"\0" * (4 * 41 * 256))
check("qwen35moe-41x256.agent.usage".rsplit("x", 1)[1].split(".")[0] == "256",
      "agent profile name: the expert count parse survives the .agent.usage suffix")
for sp in _glob.glob(os.path.join(HERE, "profiles", "*-*x*.usage")) + [_agent_sp]:
    d = open(sp, "rb").read()
    n_l, n_e = struct.unpack("<ii", d[4:12])
    check(d[:4] == b"XUSE" and len(d) == 12 + 4 * n_l * n_e and str(n_e) == sp.rsplit("x", 1)[1].split(".")[0],
          f"starter profile {os.path.basename(sp)}: XUSE, {n_l} x {n_e}, no fingerprint")

# starter profiles, agent mode (CACHE-146): the merged <key>.agent.usage starter, and the export of the replay prompts.
# A --agent run on a real GGUF is not needed here: merge_usage is pure and export-prompts only reads recordings.
sys.path.insert(0, os.path.join(HERE, "tools"))
import make_starter_profile as _msp  # noqa: E402  (import-safe: everything runs under __main__)
check(not _glob.glob(os.path.join(HERE, "profiles", "*.agent.usage")), "agent starter profiles: none shipped yet (the glob loop above covers the naming via a synthetic file)")
check(_msp.merge_usage([[4, 0, 0, 0], [0, 0, 2, 2]]) == [2, 0, 1, 1], "merge_usage: two sessions of equal sum -> each counts half, merged sum = mean of the sums")
check(_msp.merge_usage([[9, 0, 0, 0], [0, 0, 1, 1]]) == [2.75, 0, 1.375, 1.375], "merge_usage: a 4.5x longer session does not dominate (each scales to weight 1 first)")
check(_msp.merge_usage([[0, 0, 0, 0], [2, 2, 0, 0]]) == [2, 2, 0, 0], "merge_usage: a zero-sum session contributes nothing, does not divide by zero, and does not pull the merged weight down")
check(_msp.merge_usage([[5, 0, 3, 0]]) == [5, 0, 3, 0], "merge_usage: a single profile comes back unchanged (sum scaled to itself)")
_oc = os.path.join(_TMP, "opencode_stats.json"); _hm = os.path.join(_TMP, "hermes_stats.json")
shutil.copyfile(os.path.join(HERE, "tests", "agent_sessions", "opencode_stats.json"), _oc)
shutil.copyfile(os.path.join(HERE, "tests", "agent_sessions", "hermes_stats.json"), _hm)
_pout = os.path.join(_TMP, "starter_prompts.json")
_r = subprocess.run([sys.executable, os.path.join(HERE, "tools", "make_starter_profile.py"), "--export-prompts", _pout, _oc, _hm],
                    capture_output=True, text=True, timeout=120)
check(_r.returncode == 0 and os.path.isfile(_pout), f"export-prompts: runs clean on copies of the two recordings ({_r.stderr.strip()[-120:]})")
_pl = json.load(open(_pout))
_want = sum(1 for f in (_oc, _hm) for q in json.load(open(f)).get("requests", [])
            if q.get("method") == "POST" and q.get("path") == "/v1/chat/completions")
check(_pl.get("format") == "moe-cache starter prompts 1", "export-prompts: output names its format")
check(len(_pl.get("requests", [])) == _want, f"export-prompts: {_want} POST /v1/chat/completions in -> {_want} replay bodies out")
check(_pl.get("requests") and all(q.get("stream") is False for q in _pl["requests"]), "export-prompts: every replay body has stream forced false")

# CACHE-146 wiring: profile_stage copies <key>.agent.usage with --agent when it is shipped, else <key>.usage; --no-starter turns both off
_k = gguf_plan.model_key(model)
_fake_here, _fake_cache = os.path.join(_TMP, "ps_here"), os.path.join(_TMP, "ps_cache")
os.makedirs(os.path.join(_fake_here, "profiles"), exist_ok=True)
_n_l, _n_e = (int(x) for x in _k.rsplit("-", 1)[1].split("x"))
def _xuse(v): return b"XUSE" + struct.pack("<ii", _n_l, _n_e) + struct.pack("<f", v) * (_n_l * _n_e)
open(os.path.join(_fake_here, "profiles", _k + ".usage"), "wb").write(_xuse(1))
_src = os.path.join(_fake_here, "profiles", _k + ".usage")
open(_src, "wb").write(_xuse(0.25))
_msp.run_agent(model, [_src], _fake_here)
_out = os.path.join(_fake_here, _k + ".agent.usage")
check(open(_out, "rb").read() == _xuse(0.25), "agent profile preserves fractional float32 counts and int32 dimensions")
open(_src, "wb").write(_xuse(1))
def _stage(agent, no_starter=False, with_agent_file=True):
    af = os.path.join(_fake_here, "profiles", _k + ".agent.usage")
    if with_agent_file: open(af, "wb").write(_xuse(2))
    elif os.path.exists(af): os.remove(af)
    shutil.rmtree(_fake_cache, True)
    _old = (L.HERE, L.CACHE_DIR); L.HERE, L.CACHE_DIR = _fake_here, _fake_cache
    try:
        prof = L.profile_stage(types.SimpleNamespace(agent=agent, no_starter=no_starter), model, "m", False)
    finally:
        L.HERE, L.CACHE_DIR = _old
    return open(prof, "rb").read() if os.path.isfile(prof) else None
check(_stage(True) == _xuse(2), "profile_stage --agent: the shipped agent starter is copied")
check(_stage(False) == _xuse(1), "profile_stage without --agent: the plain shipped starter is copied")
check(_stage(True, with_agent_file=False) == _xuse(1), "profile_stage --agent with no agent starter shipped: falls back to the plain one")
check(_stage(True, no_starter=True) is None, "profile_stage --no-starter: nothing is copied, agent or not")

# MTP head (I43): header reader on synthetic GGUFs, the decision table, and the launcher's argparse defaults
def _gguf(path, declared, tensors):
    def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
    kv = [s("general.architecture") + struct.pack("<I", 8) + s("tst")]
    if declared is not None:
        kv.append(s("tst.nextn_predict_layers") + struct.pack("<II", 4, declared))
    ti = b"".join(s(n) + struct.pack("<IQIQ", 1, 8, 0, 32 * i) for i, n in enumerate(tensors))
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(kv) + ti
    open(path, "wb").write(head + b"\0" * (-len(head) % 32) + b"\0" * 32 * len(tensors))
_md = tempfile.mkdtemp()
for name, declared, tensors, want in [("head", 1, ["blk.0.attn_q.weight", "blk.1.nextn.eh_proj.weight", "blk.1.nextn.enorm.weight"], (1, 1)),
                                      ("dropped", 1, ["blk.0.attn_q.weight"], (0, 1)), ("none", None, ["blk.0.attn_q.weight"], (0, 0))]:
    _p = os.path.join(_md, name + ".gguf"); _gguf(_p, declared, tensors)
    got = gguf_plan.mtp_layers(_p)
    check(got == want, f"mtp_layers: '{name}' file -> {got} (want {want})")
# the tuner's line names the model's own layers apart from the MTP head's block (it has experts too: Qwen3.6 41 = 40 + 1)
_p = os.path.join(_md, "mtpexp.gguf"); _gguf(_p, 1, ["blk.0.ffn_up_exps.weight", "blk.1.ffn_up_exps.weight", "blk.1.nextn.eh_proj.weight"])
_l = gguf_plan.model_layout(_p)
_w = [w for w in gguf_plan.tune(_p, 4096, free=8 * 2**30, want_cache=False, mtp=True)["why"] if "stay on the GPU" in w]
check(_l["n_layers"] == 2 and _l["mtp_blocks"] == 1 and _w and _w[0].startswith("1 of 1 layers of experts, plus the MTP head's block"),
      f"tuner wording with an MTP block (MTP on): {_l.get('mtp_blocks')} block, {_w}")
# LAUNCHER-1577: MTP off (the default): the head's block is not in the model; it takes no GPU room and --n-cpu-moe counts the model's own layers only
_r = gguf_plan.tune(_p, 4096, free=8 * 2**30, want_cache=False)
check(_r["n_cpu_moe"] == 0 and any(w.startswith("1 layers of experts stay on the GPU") for w in _r["why"]), f"MTP off: the head's block is left out of the layer fit ({_r['n_cpu_moe']}, {[w for w in _r['why'] if 'stay on' in w]})")
# the head's block must not take a layer's room: 1 real layer of room + the head's share fits ONE layer with MTP on, ONE real layer with it off (never the head instead of a real one)
_by = _l["expert_bytes_by_layer"]
check(gguf_plan.gpu_layers_that_fit(dict(_l, n_layers=1, expert_bytes_by_layer={0: _by[0]}), _by[0]) == 1, "gpu_layers_that_fit on the model's own layers only")
_h, _d = gguf_plan.mtp_layers(model)
check(_h == 0 or _d >= 1, f"mtp_layers on the test model: {_h} head layer(s), header declares {_d} (a file with nextn tensors declares them)")
D = L.mtp_decide
check(D(None, True, 1, 1, True, False)[0] is True, "mtp: --agent + head + draft-mtp in llama-server -> on")
check(D(None, False, 1, 1, True, False)[0] is False and "--mtp" in D(None, False, 1, 1, True, False)[1], "mtp: plain server + head -> off with a --mtp hint")
# LAUNCHER-1641 (was LAUNCHER-1133's hard off): a dense model is on by default like a MoE model; the per-machine forecast after the GPU fit (mtp_dense_stage) keeps it or takes it off
check(D(None, True, 1, 1, True, False, dense=True)[0] is True and "per-machine rule" in D(None, True, 1, 1, True, False, dense=True)[1],
      "mtp: dense + --agent + head -> on, the line says the per-machine rule decides next")
check(D(None, False, 1, 1, True, False, dense=True)[0] is False, "mtp: dense, plain (the table row off for mtp_decide alone) -> off, as for MoE")
check(D(True, False, 1, 1, True, False, dense=True)[0] is True and D(True, True, 1, 1, True, False, dense=True)[0] is True, "mtp: dense + --mtp -> on")
check(D(False, True, 1, 1, True, False, dense=True) == (False, "njae: MTP off (--no-mtp)"), "mtp: dense + --no-mtp -> the --no-mtp line")
check(D(None, True, 1, 1, True, False, dense=False)[0] is True, "mtp: MoE (dense False) + --agent -> on, as before")
check(D(None, True, 1, 1, True, True, dense=True)[1].startswith("njae: MTP: speculative decoding set by your own arguments"), "mtp: dense + your own --spec-type -> your line first")
check(D(True, False, 1, 1, True, False)[0] is True, "mtp: --mtp + head -> on")
check(D(False, True, 1, 1, True, False) == (False, "njae: MTP off (--no-mtp)"), "mtp: --no-mtp wins over --agent")
check(D(None, True, 1, 1, False, False)[0] is False and "draft-mtp" in D(None, True, 1, 1, False, False)[1], "mtp: llama-server without draft-mtp -> off, says why")
check(D(None, True, 0, 0, True, False)[0] is False and D(None, False, 0, 0, True, False)[1] is None, "mtp: no head -> off; silent outside --agent")
check("dropped" in D(None, True, 0, 1, True, False)[1], "mtp: header declares a head the quant dropped -> says so")
check(D(None, True, 1, 1, True, True)[0] is False, "mtp: your own --spec-type is left alone")
for args in [(True, True, 0, 0, True, False), (True, True, 1, 1, False, False)]:
    try:
        D(*args); check(False, f"mtp: --mtp with {args} must stop")
    except SystemExit as e:
        check("--mtp:" in str(e), f"mtp: --mtp stops with a reason ({str(e)[:60]}...)")
_said = []; _say = L.say; L.say = lambda m, err=False: _said.append(m)
check(L.mtp_args(None, True, "llama-server", os.path.join(_md, "none.gguf"), []) == [] and len(_said) == 0, "mtp_args: no head, agent mode -> no args, no line (MTP is opt-in)")
check(L.mtp_args(None, False, "llama-server", os.path.join(_md, "none.gguf"), [], tier=True) == [] and len(_said) == 1, "mtp_args: no head, an --approx tier asked -> no args, one line why")
check(L.mtp_args(True, False, "llama-server", os.path.join(_md, "head.gguf"), ["--spec-type", "ngram-simple"]) == [], "mtp_args: --mtp keeps your own --spec-type")
# hermetic (CI 51162215400 on 0fec64fd: the runner's PATH has no llama-server with draft-mtp, the laptop's has): the server's --help is a fake that knows draft-mtp
_ls_help_saved = L.ls_help
L.ls_help = lambda ls, run=None: "--spec-type draft-mtp --spec-draft-n-max N -c, --ctx-size N"
try:
    import moe_cache_approx as _ax_mtp
    check(L.mtp_args(None, True, "llama-server", os.path.join(_md, "head.gguf"), [], dense=True) == [], "mtp_args: dense + --agent -> no MTP while its row is off (DECODE-1860 guard)")
    _ax_mtp.token_mode("mtp")["status"] = "kept"      # the default-on path, kept tested for when the gate passes (this process only)
    check(L.mtp_args(None, True, "llama-server", os.path.join(_md, "head.gguf"), [], dense=True)[:2] == ["--spec-type", "draft-mtp"], "mtp_args: dense + --agent -> the --spec-type args (LAUNCHER-1641: the forecast stage decides after the fit)")
finally:
    _ax_mtp.token_mode("mtp")["status"] = "lost"
    L.ls_help = _ls_help_saved
L.say = _say

# model-card sampling (I45): the decision table on header dicts, and the header reader on the synthetic GGUF
S = L.sampling_decide
_q = {"arch": "qwen35moe", "name": "", "basename": "", "sampling": {}}
_ON = ["--reasoning", "on"]          # LAUNCHER-1464: the full card values need the mode fixed on the server
_a, _w = S(_q, "m.gguf", _ON, False)
check(_a == ["--temp", "1", "--top-p", "0.95", "--top-k", "20", "--min-p", "0"] and "(thinking)" in _w, "sampling: Qwen3.6 with --reasoning on = card thinking values, one line")
_u, _uw = S(_q, "m.gguf", [], False)
check(_u == ["--top-k", "20", "--min-p", "0"] and "decided per request" in _uw and "temperature and top-p are left to llama.cpp" in _uw,
      f"sampling (LAUNCHER-1464): mode not fixed on the server -> only the values the card's modes share, temp/top-p left to llama.cpp [{_u}]")
check(S(_q, "m.gguf", [], True)[0] == ["--top-k", "20", "--min-p", "0"], "sampling (LAUNCHER-1464): --agent without a fixed mode follows the same rule")
check("answers differ from plain llama.cpp's" in _uw and "answers differ from plain llama.cpp's" in _w, "sampling (LAUNCHER-1464): the line says requests that leave a field out get different answers than plain llama.cpp")
check(S(_q, "m.gguf", ["--chat-template-kwargs", '{"enable_thinking": true}'], False)[0][:2] == ["--temp", "1"] and S(_q, "m.gguf", ["--reasoning-budget", "4096"], False)[0][:2] == ["--temp", "1"],
      "sampling (LAUNCHER-1464): enable_thinking true or a reasoning budget fixes thinking")
check("the card's presence penalty 1.5 is not set as a server default" in _w and "send presence_penalty 1.5 in the request" in _w and "--presence-penalty 1.5 after --" in _w,
      f"sampling (LAUNCHER-1462): the line names the card's presence penalty and how to set it [{_w}]")
check(all("--presence-penalty" not in S({"arch": _ar, "sampling": {}}, "m.gguf", _ex, _ag)[0]
          for _ar in L.SAMPLING_CARDS for _ex in ([], ["--reasoning", "off"]) for _ag in (False, True)),
      "sampling (LAUNCHER-1462): no family and no mode passes --presence-penalty as a server default (a temperature-0 request would inherit it)")
check(S(_q, "m.gguf", _ON, True)[0][:2] == ["--temp", "0.6"] and "--presence-penalty" not in S(_q, "m.gguf", _ON, True)[0] and "presence penalty" not in S(_q, "m.gguf", _ON, True)[1],
      "sampling: --agent uses the card's coding values (its presence penalty is 0: no flag, no note)")
check(S(_q, "m.gguf", ["--presence-penalty", "1.5"] + _ON, False)[0] == _a and "presence penalty" not in S(_q, "m.gguf", ["--presence-penalty", "1.5"] + _ON, False)[1],
      "sampling (LAUNCHER-1462): your own --presence-penalty is left to you: not repeated, no note")
check(S(_q, "m.gguf", ["--reasoning", "off"], False)[0][:4] == ["--temp", "0.7", "--top-p", "0.8"], "sampling: --reasoning off -> non-thinking values")
check(S(_q, "m.gguf", ["--chat-template-kwargs", '{"enable_thinking": false}'], False)[0][1] == "0.7", "sampling: enable_thinking false -> non-thinking")
check("--temp" not in S(_q, "m.gguf", ["--temp", "0.3"] + _ON, False)[0] and "--top-p" in S(_q, "m.gguf", ["--temp", "0.3"] + _ON, False)[0], "sampling: your --temp is kept, the rest set")
_g = dict(_q, sampling={"temp": 0.6, "top_p": 0.95, "top_k": 20})
_a, _w = S(_g, "m.gguf", _ON, False)
check(_a == ["--min-p", "0"] and "from the GGUF" in _w and "presence penalty 1.5 is not set" in _w, "sampling: values the GGUF carries are left to llama.cpp")
for _fl, _gone in ((["--temp=0.2"], "--temp"), (["--temperature=0.2"], "--temp"), (["--top-p=0.9"], "--top-p"), (["--top-k=5"], "--top-k"),
                   (["--min-p=0.1"], "--min-p"), (["--presence-penalty=0.5"], "--presence-penalty")):
    _r = S(_q, "m.gguf", _fl + _ON, False)[0]
    check(_gone not in _r and len(_r) == (8 if _gone == "--presence-penalty" else 6) and (_gone != "--temp" or "--temperature" not in _r),
          f"sampling: your {_fl[0]} (= form) is kept like the separate form ({_r})")
check("presence penalty" not in S(_q, "m.gguf", ["--presence-penalty=0.5"], False)[1], "sampling: your --presence-penalty=0.5 (= form) -> no note about the card's value")
check(S(_q, "m.gguf", ["--temp=0.2", "--top-p=0.9"] + _ON, False)[0] == ["--top-k", "20", "--min-p", "0"], "sampling: --temp=0.2 --top-p=0.9 both kept")
_r = S(_q, "m.gguf", ["--temp=0.2", "--top-p=0.9", "--top-k=5", "--min-p=0.1"], False)
check(_r[0] == [] and _r[1] and "the card's presence penalty 1.5 is not set as a server default" in _r[1] and "sampling from" not in _r[1],
      f"sampling (LAUNCHER-1462): all four values yours -> no args, but the presence penalty note is still said [{_r[1]}]")
_r = S(dict(_q, sampling={"temp": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}), "m.gguf", [], False)
check(_r[0] == [] and _r[1] and "presence penalty 1.5 is not set" in _r[1], "sampling (LAUNCHER-1462): all four values from the GGUF -> the note is still said")
check(S(_q, "m.gguf", ["--temp=0.2", "--top-p=0.9", "--top-k=5", "--min-p=0.1", "--presence-penalty=1"], False) == ([], None), "sampling: all five yours -> nothing, no line")
check(S(_q, "m.gguf", ["--temp=0.2", "--top-p=0.9", "--top-k=5", "--min-p=0.1"], True) == ([], None), "sampling: --agent (card presence 0), all four yours -> nothing, no line")
check("--top-p" in S(_q, "m.gguf", ["--top-pp=0.9", "--tempo", "1"] + _ON, False)[0], "sampling: a longer flag name that merely starts the same does not count")
check(S({"arch": "qwen4exp", "sampling": {}}, "m.gguf", [], False)[0][-2:] == ["--min-p", "0"] and "presence penalty" not in S({"arch": "qwen4exp", "sampling": {}}, "m.gguf", [], False)[1],
      "sampling: Qwen3.8 thinking has presence 0 (its card): no flag, no note")
check(S({"arch": "qwen3moe", "name": "Qwen3-30B-A3B-Instruct-2507", "sampling": {}}, "m.gguf", [], False)[0][1] == "0.7", "sampling: an Instruct name -> non-thinking")
check(S({"arch": "glm5-next", "sampling": {}}, "m.gguf", [], False)[0] == ["--temp", "1", "--top-p", "0.95"], "sampling: GLM gets only what its card states")
# LAUNCHER-1464 critic findings 2, 6, 10, 11
_iq = {"arch": "qwen3moe", "name": "Qwen3-30B-A3B-Instruct-2507", "sampling": {}}
check(S(_iq, "m.gguf", ["--reasoning", "on"], False)[0][1] == "0.6" and S(_iq, "m.gguf", ["-rea", "on"], False)[0][1] == "0.6",
      "sampling (critic 11): --reasoning on / -rea on wins over an Instruct name (thinking values)")
check("(top-k 40, min-p 0.05)" in _uw and "temperature 0.8)" not in _uw.split("differ from plain")[1],
      f"sampling (critic 6): mode not fixed -> the plain-llama.cpp list names only the fields set (no temperature) [{_uw.split('differ from plain')[1][:60]}]")
check("(temperature 0.8, top-p 0.95, top-k 40, min-p 0.05)" in S(_q, "m.gguf", _ON, False)[1], "sampling (critic 6): mode fixed -> all four plain values named")
check("--reasoning on gives the card's precise-coding values" in S(_q, "m.gguf", [], True)[1] and "precise-coding" not in _uw,
      "sampling (critic 10): --agent without a fixed mode says how to get the coding values")
_seen = []
_sd, _sm = L.sampling_decide, gguf_plan.sampling_meta
try:
    L.sampling_decide = lambda meta, fn, extra, agent: (_seen.append(list(extra)), ([], None))[1]
    _envk = {k: os.environ.get(k) for k in ("LLAMA_ARG_REASONING", "LLAMA_ARG_TEMPERATURE")}
    os.environ["LLAMA_ARG_REASONING"] = "on"; os.environ["LLAMA_ARG_TEMPERATURE"] = "0.3"
    L.sampling_args(False, False, os.path.join(_md, "head.gguf"), ["-rea", "off", "--temperature=0.5"])
    L.sampling_args(False, False, os.path.join(_md, "head.gguf"), [])
finally:
    L.sampling_decide = _sd
    for _k, _v in _envk.items():
        os.environ.pop(_k, None) if _v is None else os.environ.__setitem__(_k, _v)
check(_seen and _seen[0] == ["-rea", "off", "--temperature=0.5"], f"sampling_args (critic 2): -rea off / --temperature=0.5 of yours win over LLAMA_ARG_REASONING / LLAMA_ARG_TEMPERATURE [{_seen[:1]}]")
check(len(_seen) > 1 and _seen[1] == ["--reasoning", "on", "--temp", "0.3"], f"sampling_args: with no flag of yours the LLAMA_ARG_* values count [{_seen[1:]}]")
_u = S({"arch": "granitemoe", "sampling": {}}, "m.gguf", [], False)
check(_u[0] == [] and _u[1] and "no model card on file for architecture 'granitemoe'" in _u[1], "sampling: unknown family -> no flags, one line says llama.cpp's own defaults apply (R22)")
check(S({"arch": "granitemoe", "sampling": {}}, "m.gguf", ["--top-k", "5"], False) == ([], None), "sampling: unknown family with a sampling flag of yours -> nothing to say")
check(gguf_plan.sampling_meta(os.path.join(_md, "head.gguf"))["arch"] == "tst", "sampling_meta reads the architecture")
check(L.sampling_args(True, False, os.path.join(_md, "head.gguf"), []) == [], "sampling: --no-sampling-defaults -> nothing")

# connect opencode --write: the global file that wins (OpenCode merges opencode.json, then opencode.jsonc)
_od = tempfile.mkdtemp(); _oj = os.path.join(_od, "opencode.json"); _ojc = os.path.join(_od, "opencode.jsonc")
_env = os.environ.pop("OPENCODE_CONFIG", None)
check(L.opencode_config_target(_oj) == (_oj, []), "opencode target: no .jsonc -> opencode.json, no warning")
open(_ojc, "w").write('{"$schema": "https://opencode.ai/config.json"}')
check(L.opencode_config_target(_oj) == (_ojc, []), "opencode target: plain-JSON opencode.jsonc (made by OpenCode) is the file written")
open(_ojc, "w").write('// mine\n{"model": "x/y"}')
_t, _w = L.opencode_config_target(_oj)
check(_t == _oj and len(_w) == 1 and '"model"' in _w[0], "opencode target: .jsonc with comments and its own model -> opencode.json + a warning")
if _env is not None:
    os.environ["OPENCODE_CONFIG"] = _env

# a micro-batch the user chose is planned around (RESULTS 61: a chosen -ub skipped the tuner, so the long-prompt block found no VRAM)
_f = gguf_plan.tune(model, 40960, free=16 * GIB, want_cache=False, ub=4096)
_g = gguf_plan.tune(model, 40960, free=16 * GIB, want_cache=False, ub=512)
check(_f["ub"] == 4096 and any("as asked" in w for w in _f["why"]), "tune ub=4096: the asked micro-batch is kept")
check(_f["n_cpu_moe"] >= _g["n_cpu_moe"], f"tune: a bigger asked micro-batch keeps at least as many CPU expert layers ({_f['n_cpu_moe']} >= {_g['n_cpu_moe']})")
check(gguf_plan.compute_buffer_guess_mib(65536, 2048) >= gguf_plan.compute_buffer_mib(65536, 1024) and gguf_plan.compute_buffer_guess_mib(8192, 4096) > 0,
      "compute buffer guess: unmeasured pairs get an estimate that errs high")
check(gguf_plan.compute_buffer_guess_mib(524288, 512) >= 2 * gguf_plan.compute_buffer_mib(262144, 512),
      "compute buffer guess: past the largest measured context it grows with the context (T0a: a flat 0.55 GB at 256k starved the long-prompt block)")
for _c in sorted(gguf_plan._COMPUTE_MIB):      # audit 2026-10-29 L1: -ub 2048 at 128k/256k was guessed at a flat 990 MiB (3150 / 3979 measured)
    check(gguf_plan.compute_buffer_guess_mib(_c, 2048) >= gguf_plan.compute_buffer_guess_mib(_c, 1024) >= gguf_plan.compute_buffer_guess_mib(_c, 512),
          f"compute buffer guess at {_c}: 2048 >= 1024 >= 512 ({[gguf_plan.compute_buffer_guess_mib(_c, u) for u in (2048, 1024, 512)]})")
check(gguf_plan.compute_buffer_guess_mib(262144, 2048) >= 3979 and gguf_plan.compute_buffer_mib(262144, 2048) == 3979,
      "compute buffer: 2048 at 256k is a candidate with its measured size (picked since 2026-11-03: prompts +26 %)")
check(gguf_plan.compute_buffer_mib(65536, 2048) == 1750 and gguf_plan.compute_buffer_mib(32768, 2048) == 990 and gguf_plan.compute_buffer_mib(65536, 1024) == 920,
      "compute buffer table: 64k -ub 2048 stays 1750 MiB in the table (LAUNCHER-1920 A2 raises it only for shapes outside SCALABLE_SHAPES); the 32k row and the other 64k entries unchanged")
# LAUNCHER-1920 A2: Qwen3.8-Flash-Next IQ3_XXS measured 1779 MiB at 64k -ub 2048 (table 1750): a shape outside SCALABLE_SHAPES gets that cell raised to 1960 when nothing is
# recorded, said in the plan row; the two 35B shapes keep 1750 (on the PC stock llama.cpp ran --n-cpu-moe 3 for Qwen3.6-35B-A3B at 64k, which 1750 reproduces).
_ms_a2 = gguf_plan.model_shape
try:
    gguf_plan.model_shape = lambda p: ("qwen3next", 48, 2048, 512, 10)      # a Flash-Next-like shape, not in SCALABLE_SHAPES
    _a2 = gguf_plan.tune(model, 65536, free=16 * GIB, want_cache=False, ub=2048)
    _a2row = next(r for r in _a2["inputs"] if r["setting"] == "gpu_compute_mib")
    check(gguf_plan.table_raise_mib(65536, 2048, model) == 1960 and gguf_plan.table_raise_mib(49152, 2048, model) == 1960
          and gguf_plan.table_raise_mib(32768, 2048, model) is None and gguf_plan.table_raise_mib(65536, 1024, model) is None
          and abs(_a2["compute_mib"] - 1960) < 0.01 and "raised to 1960 MiB at this context for this model's shape" in _a2row["why"],
          f"A2: a shape outside SCALABLE_SHAPES (Flash-Next-like) gets the 64k -ub 2048 cell raised to 1960 when nothing is recorded, said in the plan row ({_a2['compute_mib']:.0f})")
    gguf_plan.model_shape = lambda p: gguf_plan.QWEN35B_SHAPE
    _a2q = gguf_plan.tune(model, 65536, free=16 * GIB, want_cache=False, ub=2048)
    check(gguf_plan.table_raise_mib(65536, 2048, model) is None and abs(_a2q["compute_mib"] - 1750) < 0.01,
          f"A2: the Qwen3.6-35B-A3B shape keeps the table's 1750 at 64k -ub 2048 on the table path ({_a2q['compute_mib']:.0f})")
finally:
    gguf_plan.model_shape = _ms_a2
# LAUNCHER-1920 A1: glm5-next (GLM-5.3-Flash) with no record of its own takes the Flash-Next table figure x1.30 (one load of GLM-5.3-Flash measured 1164 MiB at 16k
# -ub 2048 f16 where the table gives 990), said in the plan row; its own recorded load is used as it is, and another architecture keeps the table figure unchanged.
_ms1920 = gguf_plan.model_shape
try:
    gguf_plan.model_shape = lambda p: ("glm5-next", 46, 0, 0, 0)      # only the arch is read on this path (46 = GLM-5.3-Flash's layer count)
    _glm = gguf_plan.tune(model, 16384, free=16 * GIB, want_cache=False)
    _row = next(r for r in _glm["inputs"] if r["setting"] == "gpu_compute_mib")
    check(_glm["ub"] == 2048 and abs(_glm["compute_mib"] - 1287) < 0.01 and _row["source"] == "constant"
          and "x1.30 for this architecture (forecast: one load of GLM-5.3-Flash measured 1164 MiB at 16k where the table gives 990)" in _row["why"],
          f"glm5-next, nothing recorded: the table's 990 MiB x1.30 = 1287 at -ub {_glm['ub']} ({_glm['compute_mib']:.0f} reserved), said in the plan row")
    _glmr = gguf_plan.tune(model, 16384, free=16 * GIB, want_cache=False, measured={"buffers": {2048: {"compute_mib": 500}}})
    check(_glmr["compute_mib"] == 500, f"glm5-next with its own recorded load at -ub 2048: the measured 500 MiB as it is, no factor ({_glmr['compute_mib']})")
finally:
    gguf_plan.model_shape = _ms1920
_plain = gguf_plan.tune(model, 16384, free=16 * GIB, want_cache=False)
check(_plain["ub"] == 2048 and abs(_plain["compute_mib"] - 990) < 0.01, f"the same plan on another architecture keeps the table figure as it is ({_plain['compute_mib']:.0f} MiB, no factor)")
# -ub 4096 exists for ONE measured pair (Flash-Next IQ3_XXS at 64k: 4660 MiB); everything else is the extrapolation, pinned here so a change to it is a decision
_g4 = {c: gguf_plan.compute_buffer_guess_mib(c, 4096) for c in (8192, 32768, 65536, 131072, 262144, 524288)}
check(gguf_plan.compute_buffer_mib(65536, 4096) is None and _g4[65536] == 4660 and _g4[8192] == 4660 and _g4[32768] == 4660,
      f"-ub 4096 guess: up to 64k the single measured value (4660 MiB, Flash-Next IQ3_XXS at 64k) is reused ({_g4})")
check(_g4[131072] == 7958 and _g4[262144] == 7958 and _g4[524288] == 15916 and _g4[131072] >= _g4[65536],
      f"-ub 4096 guess: 128k/256k scale the 2048 rows x2 (7958), above 256k it grows with the context (15916) ({_g4})")
_run = gguf_plan.subprocess.run      # audit 2026-10-29 L4: two NVIDIA GPUs print two lines; the tuner read none
gguf_plan.subprocess.run = lambda *a, **k: types.SimpleNamespace(stdout="24564, 24264\n12288, 12188\n")
try:
    check(gguf_plan.free_vram_bytes() == (24564 - 300) * 1048576, "free VRAM with two NVIDIA GPUs: the first GPU's line")
finally:
    gguf_plan.subprocess.run = _run
# LAUNCHER-1313: the driver's own memory.free, not total - used (RTX 4060 laptop 2026-11-28: total 8188, used 117, reserved 331, memory.free 7742 MiB)
def _smi(_cmd_out):
    def run(cmd, **k):
        if "memory.free" in cmd[1]: return types.SimpleNamespace(stdout=_cmd_out[0])
        if _cmd_out[1] is None: raise OSError("no")
        return types.SimpleNamespace(stdout=_cmd_out[1])
    return run
gguf_plan.subprocess.run = _smi(("8188, 7742\n", "8188, 117\n"))
try:
    check(gguf_plan.free_vram_bytes() == 7742 * 1048576 and gguf_plan.gpu_total_free_bytes() == (8188 * 1048576, 7742 * 1048576),
          "LAUNCHER-1313: free VRAM is nvidia-smi memory.free (7742 MiB), not total - used (8071 MiB)")
    check(gguf_plan.LAST_FREE_SOURCE[0] == "nvidia-smi-free", "LAUNCHER-1313: the figure's source label is nvidia-smi-free (its own learned-gap key)")
    gguf_plan.subprocess.run = _smi(("", "8188, 117\n"))
    check(gguf_plan.free_vram_bytes() == (8188 - 117) * 1048576 and gguf_plan.LAST_FREE_SOURCE[0] == "nvidia-smi",
          "LAUNCHER-1313: memory.free unreadable -> the total - used fallback, labelled nvidia-smi")
finally:
    gguf_plan.subprocess.run = _run
check(gguf_plan.smi_gap_gib("nvidia-smi") == gguf_plan.SMI_GAP_GIB and gguf_plan.smi_gap_gib(None) == gguf_plan.SMI_GAP_GIB and gguf_plan.smi_gap_gib("nvidia-smi-free") == gguf_plan.SMI_FREE_GAP_GIB,
      "LAUNCHER-1313: the gap follows the figure's own source label (no global state)")
check(abs((7742 / 1024 - gguf_plan.SMI_FREE_GAP_GIB) - (8071 / 1024 - gguf_plan.SMI_GAP_GIB)) < 0.01, "LAUNCHER-1313: usable room with memory.free - 0.08 equals total - used - 0.40 (7.48 GiB) on the laptop")
_h = gguf_plan.tune(model, 524288, free=16 * GIB, want_cache=False)
check(_h["compute_mib"] and _h["compute_mib"] >= gguf_plan.compute_buffer_mib(262144, 512), f"tune past the table: compute buffer from the scaled guess ({_h['compute_mib']})")

# the launcher's "plugin disabled itself" warning: only the plugin's lines that say it is not caching, not its "Windows refused ..." warnings (F5, PC)
check(L.plugin_off_line(b"moe-cache: no experts found - plugin disabled, the model loads the normal way"), "plugin off: setup failure line")
check(L.plugin_off_line(b"moe-cache: this plugin was built for ggml backend API 3 but the server uses ggml 0.24.0 (API 2): not loaded, the model loads the normal way. x"),
      "plugin off: backend API mismatch line")
check(not L.plugin_off_line(b"moe-cache: MOE_CACHE_WIN_VIEW: Windows refused a working-set minimum of 21.97 GiB (error 1314): resident experts may be trimmed"),
      "plugin off: a refused working-set minimum is a warning, the plugin keeps running")
check(not L.plugin_off_line(b"moe-cache: warning: Windows refused memory for an expert (error 1455): the cache gives experts back and shrinks"),
      "plugin off: a refused expert commit is a warning")
# drive probe (N8): unbuffered random reads of the model file; None for a file too small to probe
_small = os.path.join(_od, "small.bin"); open(_small, "wb").write(b"\0" * 4096)
check(L.drive_read_speed(_small, seconds=0.2) is None, "drive probe: a file under 64 MiB is not probed")
if len(sys.argv) > 1 and os.path.getsize(sys.argv[1]) >= 64 << 20:
    _g = L.drive_read_speed(sys.argv[1], seconds=0.5)
    check(_g is None or _g > 0, f"drive probe on the model: {_g if _g is None else round(_g, 2)} GB/s (None = no unbuffered reads on this file system)")

# T5: --gpu-cache on Vulkan is capped so each of llama.cpp's cache banks fits in one device tensor. Synthetic sparse GGUF with Flash-Next IQ2_XS's
# expert layout (three groups: 34, 11 and 3 layers): at a 2 GiB limit the cap is 7712 MiB (7709 on the real file, its tensors are padded; 8909 aborted on the PC, 5900 loaded)
def _gguf_sized(path, tensors):
    def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
    kv = [s("general.architecture") + struct.pack("<I", 8) + s("tst")]
    offs, o = [], 0
    for _, size in tensors:
        offs.append(o); o += size
    ti = b"".join(s(n) + struct.pack("<IQIQ", 1, 8, 0, off) for (n, _), off in zip(tensors, offs))
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(kv) + ti
    with open(path, "wb") as f:
        f.write(head + b"\0" * (-len(head) % 32)); sparsefile.truncate(f, len(head) + (-len(head) % 32) + o)     # sparse: no data written
_MB = 1 << 20
_lay = [(256, 256, 225)] * 34 + [(206, 206, 225)] * 11 + [(175, 175, 225)] * 3
_t = [("token_embd.weight", 300 * _MB)]
for _i, (_gt, _up, _dn) in enumerate(_lay):
    _t += [(f"blk.{_i}.ffn_gate_exps.weight", _gt * _MB), (f"blk.{_i}.ffn_up_exps.weight", _up * _MB), (f"blk.{_i}.ffn_down_exps.weight", _dn * _MB),
           (f"blk.{_i}.attn_q.weight", 4 * _MB)]
_p = os.path.join(_md, "banks.gguf"); _gguf_sized(_p, _t)
_c2, _c4, _c64 = (gguf_plan.gpu_cache_cap_mib(_p, b) for b in (2 << 30, 4 << 30, 64 << 30))
check(_c2 == 7712 and _c4 == 15424 and _c64 is None, f"gpu_cache_cap_mib: 2 GiB -> {_c2} (want 7712), 4 GiB -> {_c4} (want 15424), 64 GiB -> {_c64} (want None)")
_cm = gguf_plan.gpu_cache_cap_mib(model, 2 << 30)
check(_cm is None or _cm > 0, f"gpu_cache_cap_mib on the test model: {_cm}")
_lim = L.vk_tensor_limits()
check(isinstance(_lim, list) and all(isinstance(n, str) and b > 0 for n, b in _lim), f"vk_tensor_limits runs: {_lim}")
_run = L.subprocess.run
L.subprocess.run = lambda *a, **k: types.SimpleNamespace(stdout=json.dumps([["AMD Radeon(TM) Graphics", 4 << 30], ["AMD Radeon RX 9070 XT", 2 << 30]]) + "\n")
_vk = "Available devices:\n  Vulkan0: AMD Radeon(TM) Graphics (24000 MiB, 20000 MiB free)\n  Vulkan1: AMD Radeon RX 9070 XT (16304 MiB, 15600 MiB free)\n"
_cu = "Available devices:\n  CUDA0: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, 7000 MiB free)\n"
_a, _b = L.vk_cache_cap("ls", _p, _vk), L.vk_cache_cap("ls", _p, _cu)
L.subprocess.run = _run
check(_a == (7712, 2 << 30) and _b == (None, None), f"vk_cache_cap: Vulkan listing -> {_a} (smallest listed limit), CUDA listing -> {_b} (no cap)")

# N26: KV + recurrent state from the header (Flash-Next-like hybrid), and the flat fallback for MLA (GLM-like)
def _meta_gguf(path, kv):
    def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
    body = b""
    for k, v in kv:
        body += s(k) + (struct.pack("<I", 8) + s(v) if isinstance(v, str) else struct.pack("<II", 4, v))
    head = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + body
    open(path, "wb").write(head + b"\0" * (-len(head) % 32))
_fx = os.path.join(_md, "fnx_kv.gguf")
_meta_gguf(_fx, [("general.architecture", "qwen4exp"), ("qwen4exp.block_count", 48), ("qwen4exp.attention.head_count", 24),
                 ("qwen4exp.attention.head_count_kv", 2), ("qwen4exp.attention.key_length", 256), ("qwen4exp.attention.value_length", 256),
                 ("qwen4exp.full_attention_interval", 4), ("qwen4exp.attention.indexer.key_length", 128), ("qwen4exp.ssm.inner_size", 6144),
                 ("qwen4exp.ssm.state_size", 128), ("qwen4exp.ssm.group_count", 16), ("qwen4exp.ssm.time_step_rank", 48), ("qwen4exp.ssm.conv_kernel", 4)])
_k = gguf_plan.kv_bytes(_fx, 65536)
_k256 = gguf_plan.kv_bytes(_fx, 262144)
check(_k256 is not None and abs(_k256 / 2**20 - (6144 + 1536 + 450.28)) < 5, f"kv_bytes: Flash-Next layout at 256k = {(_k256 or 0) / 2**20:.0f} MiB (PC llama-server: 6144 + 1536 + 450 MiB)")
_kq = gguf_plan.kv_bytes(_fx, 65536, kv_q8=True)
check(_kq is not None and _kq < _k, f"kv_bytes: q8_0 KV is smaller ({(_kq or 0) / 2**30:.3f} GiB)")
_gl = os.path.join(_md, "glm_kv.gguf")
_meta_gguf(_gl, [("general.architecture", "glm5-next"), ("glm5-next.block_count", 46), ("glm5-next.attention.head_count", 64),
                 ("glm5-next.attention.key_length_mla", 256)])
check(gguf_plan.kv_bytes(_gl, 65536) is None, "kv_bytes: MLA layout -> None (the flat 40 KB per token stays)")

# LAUNCHER-741 (b): a plain Llama-like 32B is sized from the header (about 256 KB per token f16, the flat 40 KB would be 6x too little); a per-layer KV head list is summed
_ll = os.path.join(_md, "llama32_kv.gguf")
_meta_gguf(_ll, [("general.architecture", "llama"), ("llama.block_count", 64), ("llama.attention.head_count", 64), ("llama.attention.head_count_kv", 8),
                 ("llama.embedding_length", 8192)])
_kl = gguf_plan.kv_bytes(_ll, 1000)
check(_kl == 1000 * 64 * 8 * 256 * 2, f"kv_bytes: Llama-like 32B (64 layers, 8 KV heads, head 128) = {(_kl or 0) / 1000 / 1024:.0f} KiB per token (want 256)")
def _meta_arr_gguf(path, kv, arrays):
    def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
    body = b""
    for k, v in kv:
        body += s(k) + (struct.pack("<I", 8) + s(v) if isinstance(v, str) else struct.pack("<II", 4, v))
    for k, vals in arrays:
        body += s(k) + struct.pack("<IIQ", 9, 4, len(vals)) + b"".join(struct.pack("<I", x) for x in vals)
    head = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv) + len(arrays)) + body
    open(path, "wb").write(head + b"\0" * (-len(head) % 32))
_pl = os.path.join(_md, "perlayer_kv.gguf")
_meta_arr_gguf(_pl, [("general.architecture", "llama"), ("llama.block_count", 4), ("llama.attention.key_length", 128), ("llama.attention.value_length", 128)],
               [("llama.attention.head_count", [32, 32, 32, 32]), ("llama.attention.head_count_kv", [8, 0, 4, 8])])
_kp = gguf_plan.kv_bytes(_pl, 1000)
check(_kp == 1000 * (8 + 0 + 4 + 8) * 256 * 2, f"kv_bytes: per-layer KV head list [8, 0, 4, 8] is summed ({_kp})")

# N28: at 128k+ in exact mode, one line suggesting --fast (q8_0 KV) when it frees 2+ GPU expert layers; nothing below 128k
def _full_gguf(path, kv, tensors):
    def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
    body = b"".join(s(k) + (struct.pack("<I", 8) + s(v) if isinstance(v, str) else struct.pack("<II", 4, v)) for k, v in kv)
    offs, o = [], 0
    for _, size in tensors:
        offs.append(o); o += size
    ti = b"".join(s(n) + struct.pack("<IQIQ", 1, 8, 0, off) for (n, _), off in zip(tensors, offs))
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + body + ti
    with open(path, "wb") as f:
        f.write(head + b"\0" * (-len(head) % 32)); sparsefile.truncate(f, len(head) + (-len(head) % 32) + o)
_fkv = [("general.architecture", "qwen4exp"), ("qwen4exp.block_count", 48), ("qwen4exp.attention.head_count", 24), ("qwen4exp.attention.head_count_kv", 2),
        ("qwen4exp.attention.key_length", 256), ("qwen4exp.attention.value_length", 256), ("qwen4exp.full_attention_interval", 4),
        ("qwen4exp.attention.indexer.key_length", 128), ("qwen4exp.ssm.inner_size", 6144), ("qwen4exp.ssm.state_size", 128),
        ("qwen4exp.ssm.group_count", 16), ("qwen4exp.ssm.time_step_rank", 48), ("qwen4exp.ssm.conv_kernel", 4)]
_ft = [("token_embd.weight", 3 << 30)] + [(f"blk.{i}.ffn_down_exps.weight", 700 << 20) for i in range(48)]
_fp = os.path.join(_md, "fnx_full.gguf"); _full_gguf(_fp, _fkv, _ft)
_h256, _h64 = gguf_plan.fast_kv_hint(_fp, 262144, free=15.06 * 2**30), gguf_plan.fast_kv_hint(_fp, 65536, free=15.06 * 2**30)
check(_h256 and "--fast" in _h256 and ("more layers of experts on the GPU" in _h256 or "prompt chunk of 2048" in _h256) and _h64 is None, f"fast_kv_hint: 256k -> {_h256}; 64k -> {_h64}")

# LAUNCHER-1182 (c): the one free-memory calculation (plan, plan-time hint, out-of-memory re-plan)
G = 2**30
check(gguf_plan.plan_free_bytes(14.65 * G, 13.08) == (13.08 * G, True), "plan_free_bytes: the measured room wins when it is the smaller figure")
check(gguf_plan.plan_free_bytes(13.0 * G, 13.08) == (13.0 * G, False), "plan_free_bytes: the fresh figure wins when the desktop gave memory back")
check(gguf_plan.plan_free_bytes(10 * G, None) == (10 * G, False), "plan_free_bytes: no room figure -> the fresh figure as it is")
check(gguf_plan.plan_free_bytes(10 * G, 0.0) == (0.0, True), "plan_free_bytes: a room of 0.0 is a figure (others hold the card), not unknown (critic-2 N1 on 8789da7a)")
check(gguf_plan.plan_free_bytes(10 * G, None, 300 * 2**20) == (10 * G - 300 * 2**20, False) and gguf_plan.plan_free_bytes(14.65 * G, 13.08, G) == (12.08 * G, True),
      "plan_free_bytes: the projector's share comes off the figure used")
check(gguf_plan.plan_free_bytes(None, None) == (None, False) and gguf_plan.plan_free_bytes(None, 13.0) == (None, False), "plan_free_bytes: no reading -> None (the caller keeps its own fallback)")

# hard memory cap (owner 2026-10-29): physical RAM minus max(4 GiB, 12.5 %), MOE_CACHE_MAX_RAM_GB overrides (0 = off), --ram cannot exceed it
_mt, _env = L.mem_total, os.environ.pop("MOE_CACHE_MAX_RAM_GB", None)
_caps = {}
for _gib in (16, 32, 64):
    L.mem_total = lambda g=_gib: g * 2**30
    _caps[_gib] = L.mem_cap() / 2**30
check(_caps == {16: 12.0, 32: 28.0, 64: 56.0}, f"mem_cap: 16/32/64 GiB machines -> {_caps} (want 12/28/56 GiB)")
L.mem_total = lambda: 32 * 2**30
os.environ["MOE_CACHE_MAX_RAM_GB"] = "20"
check(L.mem_cap() == 20e9 and L.mem_for_server("40") == 20e9 and L.mem_for_server("10") == 10e9,
      f"mem_cap: override 20 GB; --ram 40 capped to it, --ram 10 kept ({L.mem_cap()}, {L.mem_for_server('40')}, {L.mem_for_server('10')})")
os.environ["MOE_CACHE_MAX_RAM_GB"] = "0"
check(L.mem_cap() is None and L.mem_for_server("40") == 40e9, "mem_cap: NJAE_MAX_RAM_GB=0 turns the cap off")
for _bad in ("abc", "nan", "-5"):       # audit 2026-10-29 L6: a typo dropped the cap; now the default cap stays (as in the plugin)
    os.environ["MOE_CACHE_MAX_RAM_GB"] = _bad
    check(L.mem_cap() == _caps[32] * 2**30 if L.mem_total() == 32 * 2**30 else L.mem_cap() is not None, f"mem_cap: NJAE_MAX_RAM_GB={_bad} keeps the default cap ({L.mem_cap()})")
os.environ.pop("MOE_CACHE_MAX_RAM_GB")
if _env is not None:
    os.environ["MOE_CACHE_MAX_RAM_GB"] = _env
L.mem_total = _mt

# --- plan.py: error messages for a malformed header, and the shard-name reading ---
os.environ["MOE_PLAN_MINI"] = "1"      # the built-in reader: the synthetic headers below, not the gguf package
sys.path.insert(0, os.path.join(HERE, "planner"))
import plan as _plan  # noqa: E402
import shutil, struct as _struct  # noqa: E402

def _gg_str(x):
    b = x.encode(); return _struct.pack("<Q", len(b)) + b

def _write_gguf(path, kv):
    infos, off = [], 0
    def add(name, dims, ty, nbytes):
        nonlocal off
        infos.append((name, dims, ty, off)); off += (nbytes + 31) // 32 * 32
    add("token_embd.weight", [256, 128], 1, 256 * 128 * 2)
    for l in range(4):
        add(f"blk.{l}.ffn_gate_inp.weight", [256, 8], 0, 256 * 8 * 4)
        for nm in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            add(f"blk.{l}.{nm}.weight", [256, 64, 8], 12, 256 * 64 * 8)
    head = b"GGUF" + _struct.pack("<IQQ", 3, len(infos), len(kv))
    for k, t, v in kv:
        head += _gg_str(k) + _struct.pack("<I", t) + v
    for name, dims, ty, o in infos:
        head += _gg_str(name) + _struct.pack("<I", len(dims)) + b"".join(_struct.pack("<Q", d) for d in dims) + _struct.pack("<IQ", ty, o)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head); sparsefile.truncate(f, len(head) + off)      # sparse: the tensor data is never written

_ARCH = "qwen3moe"
def _kv(with_used=True, with_heads=True):
    kv = [(_ARCH + ".block_count", 4, _struct.pack("<I", 4)), (_ARCH + ".expert_count", 4, _struct.pack("<I", 8)),
          (_ARCH + ".embedding_length", 4, _struct.pack("<I", 256)), ("general.architecture", 8, _gg_str(_ARCH))]
    if with_used:
        kv.append((_ARCH + ".expert_used_count", 4, _struct.pack("<I", 2)))
    if with_heads:
        kv.append((_ARCH + ".attention.head_count", 4, _struct.pack("<I", 16)))
        kv.append((_ARCH + ".attention.head_count_kv", 4, _struct.pack("<I", 2)))
    return kv

def _plan_ns(model):
    return types.SimpleNamespace(model=model, ctx=4096, kv="f16", mtp=False, vram_gib=0, ram_gib=16,
                                 profile=os.path.join(_TMP, "usage"), check=None)

_m6 = os.path.join(_TMP, "no-heads.gguf"); _write_gguf(_m6, _kv(with_heads=False))
try:
    _plan._compute(_plan_ns(_m6)); check(False, "a header without the attention keys raises PlanError")
except _plan.PlanError as e:
    check("head_count" in str(e), f"missing attention keys give a message, not a TypeError ({e})")
except TypeError:
    check(False, "missing attention keys still raise a raw TypeError")
_m6b = os.path.join(_TMP, "no-used.gguf"); _write_gguf(_m6b, _kv(with_used=False))
try:
    _plan._compute(_plan_ns(_m6b)); check(False, "a header without expert_used_count raises PlanError")
except _plan.PlanError as e:
    check("expert_used_count" in str(e), f"a missing expert_used_count gives a message ({e})")
except TypeError:
    check(False, "a missing expert_used_count still raises a raw TypeError")

# LAUNCHER-1966: a number key that is missing or not a number gives a PlanError naming the key, never a raw TypeError / ValueError
for _key, _t, _v, _what in [("block_count", None, None, "has no"), ("block_count", 8, _gg_str("x4"), "not a whole number"),
                            ("expert_used_count", 8, _gg_str("two"), "not a whole number"), ("embedding_length", None, None, "has no"),
                            ("embedding_length", 6, _struct.pack("<f", float("nan")), "not a whole number"),
                            ("attention.head_count", 8, _gg_str("16x"), "not a whole number"), ("nextn_predict_layers", 8, _gg_str("one"), "not a whole number"),
                            ("block_count", 6, _struct.pack("<f", 3.5), "is 3.5, not a whole number"), ("expert_count", 12, _struct.pack("<d", 8.25), "is 8.25,"),
                            ("block_count", 8, _gg_str("x" * 500), "...")]:
    _kvs = [x for x in _kv() if x[0] != _ARCH + "." + _key]
    if _t is not None:
        _kvs.append((_ARCH + "." + _key, _t, _v))
    _mb = os.path.join(_TMP, f"bad-{_key}-{_t}.gguf"); _write_gguf(_mb, _kvs)
    try:
        _plan._compute(_plan_ns(_mb)); check(False, f"LAUNCHER-1966: a bad {_key} raises PlanError")
    except _plan.PlanError as e:
        check(_key in str(e) and _what in str(e), f"LAUNCHER-1966: a bad {_key} names the key ({e})")
    except (TypeError, ValueError) as e:
        check(False, f"LAUNCHER-1966: a bad {_key} still raises a raw {type(e).__name__}: {e}")

# a whole float is the number (block_count 4.0 plans as 4); a long value is cut at 200 characters; a value from head_count (no head_count_kv) names head_count
_mw = os.path.join(_TMP, "whole-float.gguf"); _write_gguf(_mw, [x for x in _kv() if x[0] != _ARCH + ".block_count"] + [(_ARCH + ".block_count", 6, _struct.pack("<f", 4.0))])
check(_plan._compute(_plan_ns(_mw))[0]["layers"] == 4, "LAUNCHER-1966: block_count 4.0 (a float) plans as 4 layers")
_ml = os.path.join(_TMP, "long-value.gguf"); _write_gguf(_ml, [x for x in _kv() if x[0] != _ARCH + ".block_count"] + [(_ARCH + ".block_count", 8, _gg_str("x" * 500))])
try:
    _plan._compute(_plan_ns(_ml)); check(False, "LAUNCHER-1966: a 500-character block_count is refused")
except _plan.PlanError as e:
    check(len(str(e)) < 200 + len(_ml) + 120 and "'" + "x" * 199 + "..." in str(e), f"LAUNCHER-1966: a 500-character value is cut at 200 ({len(str(e))} characters)")
_mk = os.path.join(_TMP, "kv-from-heads.gguf")
_write_gguf(_mk, [x for x in _kv() if x[0] not in (_ARCH + ".attention.head_count", _ARCH + ".attention.head_count_kv")] + [(_ARCH + ".attention.head_count", 8, _gg_str("x16"))])
try:
    _plan._compute(_plan_ns(_mk)); check(False, "LAUNCHER-1966: head_count 'x16' with no head_count_kv raises PlanError")
except _plan.PlanError as e:
    check(".attention.head_count is 'x16'" in str(e) and "head_count_kv" not in str(e), f"LAUNCHER-1966: the KV head count's message names head_count, the key it came from ({e})")
# LAUNCHER-1968: a count larger than the file can hold is refused at once, naming the key (a 21-digit block_count ran for ever). Each case runs plan.py
# in its own process with a 30 s cap, so a hang fails this test instead of holding the machine. The 5000 case needs a fixture of fewer than 5000
# tensors (this one has 17); a bigger fixture plans it and fails the case, safely.
for _key, _n in [("block_count", 10 ** 21), ("block_count", 5000), ("nextn_predict_layers", 10 ** 21), ("nextn_predict_layers", 5), ("expert_count", 10 ** 30), ("attention.head_count", 10 ** 30),
                 ("attention.head_count_kv", 10 ** 30), ("embedding_length", 10 ** 30)]:
    _kvs = [x for x in _kv() if x[0] != _ARCH + "." + _key] + [(_ARCH + "." + _key, 8, _gg_str(str(_n)))]
    _mh = os.path.join(_TMP, f"huge-{_key}-{len(str(_n))}.gguf"); _write_gguf(_mh, _kvs)
    try:
        _r = subprocess.run([sys.executable, os.path.join(HERE, "planner", "plan.py"), _mh, "--ctx", "4096", "--vram-gib", "0", "--ram-gib", "16", "--json"],
                            capture_output=True, text=True, timeout=30)
        _msg = _r.stdout + _r.stderr
        check(_r.returncode != 0 and f"{_key} is {str(_n)[:200]}" in _msg and ("outside 0.." if "nextn" in _key else "more than") in _msg and "Traceback" not in _msg,
              f"LAUNCHER-1968: {_key} = {str(_n)[:12]}... is refused at once, naming the key ({_msg.strip()[-160:]})")
    except subprocess.TimeoutExpired:
        check(False, f"LAUNCHER-1968: {_key} = {str(_n)[:12]}... still runs past 30 s")

# LAUNCHER-2043: a KV size stored as text, a number stored as text, a list or a flag: the user sees the planner's plain message naming the key (the launcher
# prints it as "planner failed (...)" and goes on to gguf_plan.tune), and the KV sizes the launcher runs next answer 'not modelled' instead of a raw TypeError
def _gg_arr(vals): return _struct.pack("<IQ", 4, len(vals)) + b"".join(_struct.pack("<I", x) for x in vals)
for _key in _plan.SCALAR_KV_KEYS + ("attention.head_count_kv",):
    _n = 1 if _key == "nextn_predict_layers" else 16     # a NextN count past the fixture's 4 blocks gets the range message first
    _cases = [(8, _gg_str("x16"), "not a whole number"), (8, _gg_str(str(_n)), "a number stored as text"), (7, b"\x01", "is True, not a whole number")]
    if _key in _plan.SCALAR_KV_KEYS:
        _cases.append((9, _gg_arr([_n, _n]), "is a list"))
    for _t, _v, _what in _cases:
        _kvs = [x for x in _kv() if x[0] != _ARCH + "." + _key] + [(_ARCH + "." + _key, _t, _v)]
        if _key.startswith("ssm.") and _key != "ssm.inner_size":
            _kvs.append((_ARCH + ".ssm.inner_size", 4, _struct.pack("<I", 64)))
        _mb = os.path.join(_TMP, f"kv2043-{_key}-{_t}-{len(_v)}.gguf"); _write_gguf(_mb, _kvs)
        _tag = f"LAUNCHER-2043: {_key} = {_what.split()[-1]} ({_t})"
        try:
            _plan._compute(_plan_ns(_mb)); check(False, f"{_tag}: the planner refuses it by name")
        except _plan.PlanError as e:
            check(_key in str(e) and _what in str(e), f"{_tag}: the planner names the key ({e})")
        except Exception as e:
            check(False, f"{_tag}: the planner raises a raw {type(e).__name__}: {e}")
        try:
            gguf_plan.kv_bytes(_mb, 4096); gguf_plan.tune(_mb, 4096, free=8 * GIB, want_cache=False)
            gguf_plan.mtp_draft_estimate_mib(_mb, 4096, 512)
            check(True, f"{_tag}: the KV sizes after it answer without a raw error")
        except Exception as e:
            check(False, f"{_tag}: the KV sizes after it raise {type(e).__name__}: {e}")

# Review N2: the built-in reader's own counts (key/value pairs, tensors) past what the file holds are named at once, not read until the file ends.
for _nt, _nkv, _what in [(0, 2 ** 60, "key/value pairs"), (2 ** 60, 1, "tensors")]:
    _mh = os.path.join(_TMP, f"count-{_nt}-{_nkv}.gguf")
    with open(_mh, "wb") as _f:
        _a = b"general.architecture"; _v = b"qwen3moe"
        _f.write(b"GGUF" + _struct.pack("<IQQ", 3, _nt, _nkv) + _struct.pack("<Q", len(_a)) + _a + _struct.pack("<I", 8) + _struct.pack("<Q", len(_v)) + _v + bytes(64))
    _code = "import sys; sys.path.insert(0, sys.argv[1]); import plan\ntry: plan.MiniGGUF(sys.argv[2])\nexcept ValueError as e: print(e)"
    try:
        _r = subprocess.run([sys.executable, "-c", _code, os.path.join(HERE, "planner"), _mh], capture_output=True, text=True, timeout=30)
        check(f"it says {_nt or _nkv} {_what}, more than" in _r.stdout, f"review N2: a reader count of {_nt or _nkv} {_what} is named ({_r.stdout.strip()[-120:]})")
    except subprocess.TimeoutExpired:
        check(False, f"review N2: a reader count of {_nt or _nkv} {_what} still runs past 30 s")

# general.alignment (the built-in reader): not a number, or a fractional float, is a reader ValueError naming the key, not a raw int() error
_mini = os.environ.get("MOE_PLAN_MINI"); os.environ["MOE_PLAN_MINI"] = "1"
for _t, _v in [(8, _gg_str("x32")), (6, _struct.pack("<f", 32.5))]:
    _ma = os.path.join(_TMP, f"align-{_t}.gguf"); _write_gguf(_ma, _kv() + [("general.alignment", _t, _v)])
    try:
        _plan._compute(_plan_ns(_ma)); check(False, "LAUNCHER-1966: a bad general.alignment is refused")
    except ValueError as e:
        check("general.alignment" in str(e) and "not a whole number" in str(e) and not isinstance(e, _plan.PlanError), f"LAUNCHER-1966: a bad general.alignment names the key ({e})")
_ma = os.path.join(_TMP, "align-whole.gguf"); _write_gguf(_ma, _kv() + [("general.alignment", 6, _struct.pack("<f", 32.0))])
check(_plan._compute(_plan_ns(_ma))[0]["layers"] == 4, "LAUNCHER-1966: general.alignment 32.0 (a float) reads as 32")
if _mini is None: os.environ.pop("MOE_PLAN_MINI")
else: os.environ["MOE_PLAN_MINI"] = _mini

_m1 = os.path.join(_TMP, "moe-full.gguf"); _write_gguf(_m1, _kv())
s1 = _plan._compute(_plan_ns(_m1))[1]
_sh = os.path.join(_TMP, "moe-1-of-3.gguf")
for i in (1, 2, 3):
    shutil.copy(_m1, os.path.join(_TMP, f"moe-{i}-of-3.gguf"))
s3 = _plan._compute(_plan_ns(_sh))[1]
check(abs(s3["per_layer"] - 3 * s1["per_layer"]) < 0.05 * s1["per_layer"],
      f"a -1-of-3 name is read as all 3 shards (experts per layer {s3['per_layer'] / 1e9:.1f} GB vs 3 x {s1['per_layer'] / 1e9:.1f} GB)")
# LAUNCHER-1984: a part missing is a refusal that names it, not a plan over the parts that are there
os.remove(os.path.join(_TMP, "moe-2-of-3.gguf"))
try:
    _plan._compute(_plan_ns(_sh)); _gone = None
except _plan.PlanError as e:
    _gone = str(e)
check(_gone is not None and "moe-2-of-3.gguf" in _gone and "moe-1-of-3" not in _gone.split("not found next to it:")[-1], f"a split model with part 2 missing is refused, naming the part ({_gone})")
# LAUNCHER-2023 (Codex review b501df42 #7): plan.py takes gguf_plan.shards, the one bounded list: an unpadded -1-of-10 name reads all 10 parts in part order,
# and a count past 10,000 is refused before any name is built (model_parts built every expected name and then a missing-name list first)
for i in range(1, 11):
    shutil.copy(_m1, os.path.join(_TMP, f"ten-{i}-of-10.gguf"))
s10 = _plan._compute(_plan_ns(os.path.join(_TMP, "ten-1-of-10.gguf")))[1]
check(abs(s10["per_layer"] - 10 * s1["per_layer"]) < 0.05 * s1["per_layer"], f"LAUNCHER-2023: a -1-of-10 name is read as all 10 parts ({s10['per_layer'] / 1e9:.1f} GB vs 10 x {s1['per_layer'] / 1e9:.1f})")
for _big in ("10001", "4000000000"):
    shutil.copy(_m1, os.path.join(_TMP, f"big-1-of-{_big}.gguf"))
    _t0 = time.monotonic()
    try:
        _plan._compute(_plan_ns(os.path.join(_TMP, f"big-1-of-{_big}.gguf"))); _big_e = None
    except _plan.PlanError as e:
        _big_e = str(e)
    check(_big_e is not None and f"{_big} parts (not a real count)" in _big_e and time.monotonic() - _t0 < 10,
          f"LAUNCHER-2023: a split count of {_big} is refused at once, before any part name is built ({_big_e}, {time.monotonic() - _t0:.1f} s)")
os.environ.pop("MOE_PLAN_MINI")

# LAUNCHER-1462: the start line that names the hooked plugin file and both API numbers; an unreadable side is said (a reporter's logs could not tell which build ran)
_env_lib = os.environ.pop("MOE_CACHE_LIB", None)
_l = _mc.plugin_file_line("/x/llama-server", "/k/ggml-moe-cache-api4.dll", "4", "4")
check(_l == "njae: plugin file: /k/ggml-moe-cache-api4.dll (picked by the launcher; build api4); /x/llama-server needs build api4", f"plugin file line, both known [{_l}]")
_l = _mc.plugin_file_line("/x/llama-server", "/k/ggml-moe-cache-api3.dll", None, "3")
check("/x/llama-server needs build api not readable" in _l and "could not check that the two match" in _l and "/k/ggml-moe-cache-api3.dll" in _l,
      f"plugin file line: an engine whose ggml version cannot be read is said, with the missing match check [{_l}]")
check("build api not readable" in _mc.plugin_file_line("/x/ls", "/k/old.so", "3", None), "plugin file line: a build with no API string is said")
os.environ["MOE_CACHE_LIB"] = "/k/mine.so"
check("(set by NJAE_LIB;" in _mc.plugin_file_line("/x/ls", "/k/mine.so", "3", "3") and "(picked by the launcher;" in _mc.plugin_file_line("/x/ls", "/k/other.so", "3", "3"),
      "plugin file line: says whether the file came from NJAE_LIB or the launcher's pick (an env value that gave way is not called yours)")
os.environ.pop("MOE_CACHE_LIB")


class _M1462:          # plugin_lib_stage prints the line whenever the plugin is used, and not for a stock run
    def ls_api(self, ls): return None
    def lib_api(self, lib): return "3"
    def pick_lib(self, ls): return "/k/lib.so"
    def ls_found_line(self, ls): return None
    def lib_exists(self, lib): return True


import io, contextlib  # noqa: E402
_o, _e = io.StringIO(), io.StringIO()
with contextlib.redirect_stdout(_o), contextlib.redirect_stderr(_e):
    _r1 = _mc.plugin_lib_stage("/x/ls", True, False, False, _M1462())
    _mid = len(_o.getvalue() + _e.getvalue())
    _mc.plugin_lib_stage("/x/ls", True, True, False, _M1462())
_t = _o.getvalue() + _e.getvalue()
check(_r1 == "/k/lib.so" and "plugin file: /k/lib.so" in _t[:_mid] and "could not check" in _t[:_mid] and "plugin file" not in _t[_mid:],
      f"plugin_lib_stage: an unreadable engine version is no longer silent; a stock run prints no plugin line [{_t.strip()}]")

if _env_lib is not None:
    os.environ["MOE_CACHE_LIB"] = _env_lib

# LAUNCHER-741 (g): KV of MLA and plain sliding-window headers is counted from the header, not the flat 40 KB per token
_orig_meta, _orig_shards = gguf_plan.read_meta, gguf_plan.shards
try:
    gguf_plan.shards = lambda p: [p]
    _GLM = {"general.architecture": "glm", "glm.block_count": 48, "glm.nextn_predict_layers": 1, "glm.attention.head_count": 32, "glm.attention.kv_lora_rank": 512,
            "glm.attention.key_length_mla": 192, "glm.rope.dimension_count": 64}
    gguf_plan.read_meta = lambda p: _GLM
    check(abs(gguf_plan.kv_bytes("g.gguf", 65536) - 47 * (512 + 64) * 2 * 65536) < 1, "MLA header: latent + rope per token and layer (47 layers, f16), not the flat 40 KB")
    check(gguf_plan.kv_bytes("g.gguf", 65536, True) < gguf_plan.kv_bytes("g.gguf", 65536), "MLA: q8_0 KV is smaller than f16")
    _r = gguf_plan.tune(_p, 4096, free=8 * 2**30, want_cache=False)
    _kvn = [n for n in _r.get("inputs", []) if n.get("setting") == "gpu_kv_mib"]
    check(gguf_plan.kv_is_mla("g.gguf") and _kvn and "ASSUMED" in str(_kvn[0]) and "has_v = !is_mla" in str(_kvn[0]), f"MLA KV is labelled assumed in the plan note ({str(_kvn[:1])[:140]})")
    gguf_plan.read_meta = lambda p: dict(_GLM, **{"glm.rope.dimension_count": None})
    check(gguf_plan.kv_bytes("g.gguf", 65536) is None, "MLA header without the rope size: None (the flat figure stays, said by the callers)")
    # (plain sliding-window models: swa-slots-1 on experimental owns swa_kv_bytes and its tests; the 741 g version of it was dropped in the merge)
finally:
    gguf_plan.read_meta, gguf_plan.shards = _orig_meta, _orig_shards


# LAUNCHER-741 (c): the Flash-Next table figure says it is not measured for a shape that has no row of its own (and says nothing of the kind for the two shapes that have one)
_r_unknown = gguf_plan.tune(_p, 4096, free=8 * 2**30, want_cache=False)
_cn = [n for n in _r_unknown.get("inputs", []) if n.get("setting") == "gpu_compute_mib"]
check(_cn and "NOT measured for this model's shape" in str(_cn[0]), f"table fallback for an unknown shape is labelled ({str(_cn[:1])[:160]})")


# LAUNCHER-1585: free=None with reread=False (the launcher's call) never looks at this host's GPU; the default call (standalone planner, tests) still does
_orig_fv = gguf_plan.free_vram_bytes
try:
    gguf_plan.free_vram_bytes = lambda: 24 * 2**30          # "this host has an NVIDIA card with 24 GiB free"
    _no = gguf_plan.tune(_p, 4096, free=None, want_cache=False, reread=False)
    check(_no["n_cpu_moe"] == 999 and any("no GPU memory information" in w for w in _no["why"]), f"1585: the launcher found no GPU figure: the plan does not borrow this host's card ({_no['n_cpu_moe']})")
    _yes = gguf_plan.tune(_p, 4096, free=None, want_cache=False)
    check(_yes["n_cpu_moe"] != 999, "1585: the standalone call (reread default) still reads the machine")
finally:
    gguf_plan.free_vram_bytes = _orig_fv


# LAUNCHER-1592: the load recorder and tune() use ONE layout of the model as llama-server loads it. With MTP off the head's layer (experts and non-expert tensors) is not in
# memory: the stored 'weights' (model buffer minus the experts placed on the GPU) must come out as the real non-expert weights, not that figure minus the head's experts.
_p = os.path.join(_md, "mtpexp2.gguf"); _gguf(_p, 1, ["blk.0.ffn_up_exps.weight", "blk.1.ffn_up_exps.weight", "blk.1.nextn.eh_proj.weight"])
_l = gguf_plan.model_layout(_p)                         # layers 0 and 1, layer 1 is the MTP head (blk.1.nextn.*)
_lo = gguf_plan.loaded_layout(_l, False, True)
_lh = gguf_plan.loaded_layout(_l, False, False)
check(_lo is _l and gguf_plan.loaded_layout(_l, True, False) is _l, "1592: head loaded (an older server) or MTP on: the layout is the file's own")
check(_lh["n_layers"] == 1 and _lh["mtp_blocks"] == 0 and 1 not in _lh["expert_bytes_by_layer"] and 0 in _lh["expert_bytes_by_layer"],
      f"1592: MTP off, a server that skips the head: the head's layer is gone from the layout ({_lh['n_layers']} layers, {sorted(_lh['expert_bytes_by_layer'])})")
_exp = gguf_plan.gpu_expert_bytes(_l, 0); _exp_ld = gguf_plan.gpu_expert_bytes(_lh, 0)
check(_exp_ld < _exp, "1592: the experts counted on the GPU for the recorder shrink by the head layer's experts")
_real_model_mib = (gguf_plan.gpu_fixed_weights_bytes(_l, skip_mtp=True) + _exp_ld) / 2**20       # what llama-server would report as the model buffer
_stored = _real_model_mib - _exp_ld / 2**20
_probe = gguf_plan.gpu_fixed_weights_bytes(_l, skip_mtp=True) / 2**20
check(abs(_stored - _probe) < 0.3 * 1024, f"1592: stored 'measured' weights {_stored:.1f} MiB vs probe {_probe:.1f} MiB are within 0.3 GiB (before the fix the stored figure was {_real_model_mib - _exp / 2**20:.1f})")

print(f"planner checks: {len(fails)} failed")
sys.exit(1 if fails else 0)
