#!/usr/bin/env python3
"""LAUNCHER-1323 and LAUNCHER-1519 (bugrows-1, 2026-12-14). Laptop only; synthetic sparse GGUF (only the tensor sizes are real).

1323 (R19, a measured loss of our default): the stock engine at 64k used the Flash-Next compute table (1750 MiB) for the Qwen3.6-35B-A3B shape although the PC's own stock load of
that file measured 676 MiB (b12651, 2026-11-28) and the laptop's 714 MiB (b12969): about 900 MiB of reserve = 2 expert layers left on the CPU. The shape row (845 MiB at 64k) now also
serves the stock engine only at that measured point (Qwen3.6-35B layout, f16 KV, context 65536, -ub 2048, build >= 12651, 6 GB or more free, stock_row_ok from the launcher: not the prompt-offload prototype); nothing else changes.
1519 (R19): Linux with no nvidia-smi and no readable amdgpu sysfs (a ROCm / HIP build, Intel Arc, ...) planned every expert layer on the CPU; the server's own device list now gives the
figure when it names exactly one discrete GPU and the user chose no device, and the plan line says where every GPU memory figure came from. (Windows already read it from the device list; checked here with a ROCm listing.)"""
import contextlib, io, os, stat, struct, sys, tempfile, types
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "planner")); sys.path.insert(0, os.path.join(R, "bin")); sys.path.insert(0, os.path.join(R, "tests"))
import gguf_plan
import moe_cache as mc
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
from no_core_dump import PRELUDE  # fakes that kill themselves write no core dump: tests/no_core_dump.py
bad = 0
MiB = 1 << 20


def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)


def write_gguf(path, meta, tensors):
    def s(x):
        b = x.encode(); return struct.pack("<Q", len(b)) + b
    kv = [s(k) + (struct.pack("<I", 8) + s(v) if isinstance(v, str) else struct.pack("<I", 4) + struct.pack("<I", v)) for k, v in meta.items()]
    infos, off = [], 0
    for name, size in tensors:
        infos.append(s(name) + struct.pack("<I", 1) + struct.pack("<Q", 1) + struct.pack("<IQ", 0, off)); off += size
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv)) + b"".join(kv) + b"".join(infos)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head); f.seek(len(head) + off + 63); f.write(b"\0")


def qwen36(path, exps=100):
    """Qwen3.6-35B-A3B shape (qwen35moe, 40 layers, 2048, 256 experts, 8 used); exps MiB per expert tensor: 100 is the size class of the UD-IQ3_XXS file (13.7 GB)."""
    meta = {"general.architecture": "qwen35moe", "qwen35moe.block_count": 40, "qwen35moe.nextn_predict_layers": 0, "qwen35moe.context_length": 262144,
            "qwen35moe.embedding_length": 2048, "qwen35moe.attention.head_count": 16, "qwen35moe.attention.head_count_kv": 2, "qwen35moe.attention.key_length": 256,
            "qwen35moe.attention.value_length": 256, "qwen35moe.expert_count": 256, "qwen35moe.expert_used_count": 8, "qwen35moe.expert_feed_forward_length": 512,
            "qwen35moe.full_attention_interval": 4}
    t = [("token_embd.weight", 250 * MiB), ("output.weight", 300 * MiB)]
    for b in range(40):
        t += [(f"blk.{b}.attn_q.weight", 12 * MiB), (f"blk.{b}.ffn_gate_exps.weight", exps * MiB), (f"blk.{b}.ffn_up_exps.weight", exps * MiB), (f"blk.{b}.ffn_down_exps.weight", exps * MiB)]
    write_gguf(path, meta, t)
    return path


T = tempfile.mkdtemp()
p = qwen36(os.path.join(T, "q36.gguf"))


def plan(ctx, plugin, build=12969, kv_q8=False, free=14.9e9):
    return gguf_plan.tune(p, ctx=ctx, free=free, want_cache=True, ub=2048, plugin=plugin, free_source="test", llama_build=build, kv_q8=kv_q8, stock_row_ok=True)


# ---- LAUNCHER-1323
old = plan(65536, False, build=None)            # the table path, as every build before the shape rows
new = plan(65536, False)
plg = plan(65536, True)
check(old["compute_mib"] == 1960, f"before: the stock engine at 64k reserved the Flash-Next row, {old['compute_mib']} MiB")
check(new["compute_mib"] == 845 and plg["compute_mib"] == 845, f"after: the stock engine reserves the shape row, {new['compute_mib']} MiB (the plugin plan keeps {plg['compute_mib']})")
check(new["compute_mib"] >= 714 * 1.1, "the row stays above the stock loads measured on both machines (PC 676, laptop 714 MiB) with a margin")
check(old["static_n_cpu_moe"] - new["static_n_cpu_moe"] >= 2, f"the plan keeps at least 2 more expert layers on the GPU: CPU layers {old['static_n_cpu_moe']} -> {new['static_n_cpu_moe']} (synthetic header, forecast)")
src = [i for i in new["inputs"] if i["setting"] == "gpu_compute_mib"][0]
check(src["source"] == "constant" and "shape" in src["why"], f"the plan row names the source: {src['source']} / {src['why'][:70]}")
check(plan(131072, False)["compute_mib"] == plan(131072, False, build=None)["compute_mib"], "stock at 128k: unchanged (no stock figure measured there)")
check(plan(32768, False)["compute_mib"] == plan(32768, False, build=None)["compute_mib"], "stock at 32k: unchanged (no stock load measured there)")
check(plan(65536, False, kv_q8=True)["compute_mib"] == plan(65536, False, build=None, kv_q8=True)["compute_mib"], "stock with a q8_0 KV cache: unchanged (the rows were measured with f16)")
check(plan(49152, False)["compute_mib"] == plan(49152, False, build=None)["compute_mib"], "stock at 48k: unchanged (only the measured 64k point; critic ea87ab03)")
check(plan(65536, False, free=4e9)["compute_mib"] == 1960, "stock at 64k on a card with under 6 GB free: the old table")
check(plan(65536, False)["compute_mib"] == 845, "stock at 64k -ub 2048: the row")
check(gguf_plan.tune(p, ctx=65536, free=14.9e9, want_cache=True, ub=2048, plugin=False, free_source="test", llama_build=12969)["compute_mib"] == 1960, "stock without the launcher's stock_row_ok (the prompt-offload prototype, any other caller): the old table")
_d = os.path.join(T, "wide.gguf")
_m = {"general.architecture": "qwen35moe", "qwen35moe.block_count": 40, "qwen35moe.nextn_predict_layers": 0, "qwen35moe.context_length": 262144, "qwen35moe.embedding_length": 2048,
      "qwen35moe.attention.head_count": 32, "qwen35moe.attention.head_count_kv": 2, "qwen35moe.attention.key_length": 256, "qwen35moe.attention.value_length": 256, "qwen35moe.expert_count": 256,
      "qwen35moe.expert_used_count": 8, "qwen35moe.expert_feed_forward_length": 512, "qwen35moe.full_attention_interval": 4}
write_gguf(_d, _m, [("token_embd.weight", 250 * MiB)] + [(f"blk.{b}.ffn_gate_exps.weight", 100 * MiB) for b in range(40)])
check(gguf_plan.model_shape(_d) == gguf_plan.QWEN35B_SHAPE and not gguf_plan.qwen35b_dims_ok(_d) and gguf_plan.qwen35b_dims_ok(p), "same five shape fields but other attention widths: not the measured layout, no stock row")
_u = gguf_plan.tune(p, ctx=65536, free=14.9e9, want_cache=True, ub=1024, plugin=False, free_source="test", llama_build=12969, stock_row_ok=True)
check(_u["compute_mib"] == gguf_plan.tune(p, ctx=65536, free=14.9e9, want_cache=True, ub=1024, plugin=False, free_source="test", llama_build=None)["compute_mib"], "stock at -ub 1024: unchanged (no scaling on the stock path)")
_rec = {"buffers": {4096: {"compute_mib": 900}}}
_r1 = gguf_plan.tune(p, ctx=65536, free=14.9e9, want_cache=True, ub=2048, plugin=False, free_source="test", llama_build=12969, kv_q8=True, measured=_rec, stock_row_ok=True)
_r0 = gguf_plan.tune(p, ctx=65536, free=14.9e9, want_cache=True, ub=2048, plugin=False, free_source="test", llama_build=None, kv_q8=True, measured=_rec)
check(_r1["compute_mib"] == 900,
      f"stock + q8_0 KV + this engine's own record at the larger -ub 4096: that figure as it is, never scaled down off a measured-shape path (LAUNCHER-1784, critic 7bd1c042 F4) ({_r1['compute_mib']})")
_rl = gguf_plan.tune(p, ctx=65536, free=14.9e9, want_cache=True, ub=2048, plugin=False, free_source="test", llama_build=12969, kv_q8=True,
                     measured={"buffers": {4096: {"compute_mib": 900, "buffer_legacy": True}}}, stock_row_ok=True)
check(_rl["compute_mib"] == _r0["compute_mib"], "stock + q8_0 KV + a record from before the engines were kept apart: not scaled (whose load it was is not known)")
_q4 = gguf_plan.model_shape; gguf_plan.model_shape = lambda _p: gguf_plan.QWEN4_35B_SHAPE
check(plan(65536, False)["compute_mib"] == plan(65536, False, build=None)["compute_mib"], "stock with the Qwen4-35B shape: unchanged (no stock figure for it)")
gguf_plan.model_shape = _q4
check(plan(65536, False, build=12000)["compute_mib"] == 1960, "a llama.cpp build older than the one the figures come from: unchanged")
other = p
check(gguf_plan.model_shape(other) == gguf_plan.QWEN35B_SHAPE, "test file has the Qwen3.6-35B shape")


# ---- the cold default launch path (critic ea87ab03 blocker): launch_plan -> tune_launch must pass the build on the stock path too
import launch_plan_test as lpt
tmp = tempfile.mkdtemp()
mdl = os.path.join(tmp, "q36.gguf"); qwen36(mdl)
open(os.path.join(tmp, "libggml-moe-cache.so"), "w").close()
mc.CACHE_DIR = os.path.join(tmp, "cache"); mc.KEY_FILE = os.path.join(mc.CACHE_DIR, "api.key"); mc.WINDOWS = False


def fake_server(build):
    f = os.path.join(tmp, f"ls{build}")
    open(f, "w").write(f"#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'version: {build} (abcdef0)'; fi\n")
    os.chmod(f, 0o755)
    return f


def cold_plan(build, extra_args=()):
    mc._LS_BUILD.clear()
    a, ex, argv = mc.parse_server([mdl, "--llama-server", fake_server(build), "--ctx", "65536", "--ram", "24", *extra_args])
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        plan = mc.launch_plan(a, ex, argv, machine=lpt.FakeMachine(tmp, 16304, 15400), quiet=True)
    return plan, int(plan.cmd[plan.cmd.index("--n-cpu-moe") + 1])


pl_old, n_old = cold_plan(12000)
pl_new, n_new = cold_plan(12969)
check("--moe-cache-mib" not in pl_new.cmd and "--always-plugin" not in pl_new.cmd, "the 64k default for this 13.7 GB file on 24 GB of RAM is the stock engine (no plugin flags)")
check(n_old - n_new >= 2, f"cold default stock launch at 64k: --n-cpu-moe {n_old} (build 12000, the old table) -> {n_new} (build 12969, the shape row)")

# the final plan (plan.tuned): reserve, context and micro-batch, not only the layer count
check(pl_new.tuned and pl_new.tuned.get("compute_mib") == 845 and pl_old.tuned.get("compute_mib") == 1960 and pl_new.tuned.get("ub") == 2048,
      f"plan.tuned: compute reserve {pl_old.tuned.get('compute_mib')} -> {pl_new.tuned.get('compute_mib')} MiB at -ub {pl_new.tuned.get('ub')}")
check(n_new == 1 and n_old == 4, f"the cold default launch gives exactly --n-cpu-moe {n_old} -> {n_new} on this synthetic header and 15.4 GiB free (forecast, built not measured)")
_po, _ = None, None
mc._LS_BUILD.clear()
a_, ex_, argv_ = mc.parse_server([mdl, "--llama-server", fake_server(12969), "--ctx", "65536", "--ram", "24"])
os.environ["MOE_CACHE_PROMPT_OFFLOAD"] = "1"
_p, _err = None, None
_pos = mc.prompt_offload_stage
def _po_on(a, env, stock, gcache="off"):
    a.prompt_offload = True; return None
mc.prompt_offload_stage = _po_on          # the stage that decides it, forced on: the plan must not take the stock row
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    try:
        _p = mc.launch_plan(a_, ex_, argv_, machine=lpt.FakeMachine(tmp, 16304, 15400), quiet=True)
    except SystemExit as e:
        _err = e
check(_p is not None, f"prompt-offload launch planned ({_err})")
if _p is not None:
    check(getattr(a_, "prompt_offload", None) is True and _p.tuned.get("compute_mib") != 845, f"the prompt-offload prototype (prompt_offload={getattr(a_, 'prompt_offload', None)}) does not take the stock row: {_p.tuned.get('compute_mib')} MiB")
mc.prompt_offload_stage = _pos
os.environ.pop("MOE_CACHE_PROMPT_OFFLOAD", None)

# ---- LAUNCHER-1519
ROCM = "Available devices:\n  ROCm0: AMD Radeon(TM) Graphics (2048 MiB, 2000 MiB free)\n  ROCm1: AMD Radeon RX 9070 XT (16304 MiB, 15900 MiB free)\n"
VULK = ROCM.replace("ROCm", "Vulkan")
said = []
mc.say = lambda x, *k, **kw: said.append(x)


class M(mc.Machine):
    def __init__(self, listing, win, free=None, src=None):
        self.l, self._w, self.f, self.s = listing, win, free, src
    @property
    def windows(self): return self._w
    def list_devices(self, ls): return self.l
    def nvidia_reports(self): return False
    def win_dedicated_vram(self): return {"AMD Radeon RX 9070 XT": 16304 << 20, "AMD Radeon(TM) Graphics": 512 << 20}
    def free_vram_bytes(self): return self.f
    def free_vram_source(self): return self.s
    def gpu_process_text(self): return ""


def stage(machine, win, vram=None):
    said.clear()
    a = types.SimpleNamespace(vram=vram, cpu_only=False)
    mc.gpu_stage(a, "llama-server", win, machine)
    return a, list(said)


a, s = stage(M(ROCM, False), False)
check(a.vram == "15.53" and any("ROCm1" in x and "15.53 GiB free" in x and "--list-devices" in x for x in s), f"Linux, ROCm build, no nvidia-smi / sysfs: plans with {a.vram} GiB from the device list (line: {s[:1]})")
a, s = stage(M(ROCM.replace("(16304 MiB, 15900 MiB free)", "(16304 MiB, 0 MiB free)"), False), False)
check(a.vram is None and any("planning without GPU memory" in x for x in s), "a device list with 0 MiB free: no figure, said so")
a, s = stage(M("Available devices:\n  ROCm0: AMD Radeon(TM) Graphics (2048 MiB, 2000 MiB free)\n", False), False)
check(a.vram is None, "only an integrated GPU in the list: not counted (its memory is shared system RAM)")
a, s = stage(M("", False), False)
check(a.vram is None and any("planning without GPU memory" in x for x in s), "no device list at all: planning without GPU memory, said so")
a, s = stage(M(ROCM, False, free=15 * 2**30, src="amd-sysfs"), False)
check(a.vram is None and any("the AMD GPU's sysfs (mem_info_vram_total - used)" in x for x in s), f"sysfs gave a figure: it is used and named as the source, no device-list call: {s[:1]}")
a, s = stage(M(ROCM, False, free=15 * 2**30, src="nvidia-smi-free"), False)
check(any("nvidia-smi (memory.free)" in x for x in s), "nvidia-smi figure: named as the source")
a, s = stage(M(ROCM, False), False, vram="12")
check(a.vram == "12" and any("as you gave with --vram" in x for x in s), "--vram given: kept, said so")
a, s = stage(M(ROCM, True), True)
check(a.vram == "15.53" and any("ROCm1" in x and "llama-server --list-devices" in x for x in s), f"Windows, ROCm build: the figure comes from the device list as it does for Vulkan: {a.vram}")
a, s = stage(M(VULK, True), True)
check(a.vram == "15.53", "Windows, Vulkan build: unchanged")


# ---- critic ea87ab03: device pinning, several GPUs, impossible figures, iGPU names, a failed probe, a replaced server
TWO = "Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15900 MiB free)\n  Vulkan1: AMD Radeon RX 7600 (8176 MiB, 8000 MiB free)\n"


def stage_x(machine, extra):
    said.clear()
    a = types.SimpleNamespace(vram=None, cpu_only=False)
    mc.gpu_stage(a, "llama-server", False, machine, extra)
    return a, list(said)


a, s = stage_x(M(TWO, False), [])
check(a.vram is None and any("2 discrete GPUs" in x for x in s), f"two discrete GPUs, nothing pinned: no guess, said why: {s[:1]}")
a, s = stage_x(M(ROCM, False), ["--device", "ROCm1"])
check(a.vram is None and any("--device" in x and "not guessed" in x for x in s), "--device given: the device list is not used to guess a budget, said why")
a, s = stage_x(M(ROCM, False), ["-ts", "1,1"])
check(a.vram is None, "--tensor-split given: no guess")
a, s = stage_x(M(ROCM, False), [])
check(a.vram == "15.53", "one discrete card and an integrated GPU, nothing pinned: the card's figure")
BAD = "Available devices:\n  ROCm1: AMD Radeon RX 9070 XT (4096 MiB, 8192 MiB free)\n"
check(mc.pick_gpu_full(BAD) is not None and mc.pick_gpu_full(BAD)[2] == 0, "free above total is no figure (the row is kept as a device without memory figures)")
a, s = stage_x(M(BAD, False), [])
check(a.vram is None, "Linux: free above total: no figure")
check(mc.is_igpu_name("AMD Radeon 8060S (RADV GFX1151)") and mc.is_igpu_name("AMD Radeon 8050S Graphics") and not mc.is_igpu_name("AMD Radeon RX 9070 XT (RADV GFX1201)"), "Strix Halo names are integrated, a card is not")
a, s = stage_x(M(ROCM, False, free=15 * 2**30, src="amd-sysfs"), [])
check(a.gpu_probe == (15 * 2**30, "amd-sysfs") and any("amdgpu" in x or "sysfs" in x for x in s), "one probe: the source printed is the source of the figure used")
# a failed server probe with an error text and no device row is not a device list
bad_ls = os.path.join(tmp, "badls"); open(bad_ls, "w").write("#!/bin/sh\necho 'error: backend init failed' >&2\nexit 1\n"); os.chmod(bad_ls, 0o755)
mc._LIST_DEVICES_CACHE.pop(bad_ls, None)
check(mc.list_devices(bad_ls) == "" and bad_ls not in mc._LIST_DEVICES_CACHE, "a failed probe with only an error text: not a device list, not cached")
# the server replaced after the stage (a plugin build that fits): the figure of the first server must not stay
first = M(ROCM, False); second = M("Available devices:\n  ROCm0: AMD Radeon RX 7600 (8176 MiB, 8000 MiB free)\n", False)
a, s = stage_x(first, [])
check(a.vram == "15.53" and a.vram_from_list, "first server: figure from its list, marked as read from the list")
a.vram = None                                                  # what launch_plan does before it asks the replacement server (vram_user is the user's own --vram: none)
mc.gpu_stage(a, "llama-server2", False, second, [])
check(a.vram == "7.81", f"the replacement server's own list gives the figure ({a.vram})")

# ---- critic 5d329e56 round 2
SECOND_BAD = "Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15900 MiB free)\n  Vulkan1: AMD Radeon RX 7600\n"
a, s = stage_x(M(SECOND_BAD, False), [])
check(a.vram is None and any("2 discrete GPUs" in x for x in s), "a second discrete GPU WITHOUT memory figures still counts: no guess")
a, s = stage_x(M(ROCM.replace("Vulkan", "ROCm") + "  ROCm2: AMD Radeon RX 7600 (4096 MiB, 8192 MiB free)\n", False), [])
check(a.vram is None and any("2 discrete GPUs" in x for x in s), "a second discrete GPU with an impossible figure still counts: no guess")
for k in ("LLAMA_ARG_DEVICE", "LLAMA_ARG_MAIN_GPU", "LLAMA_ARG_SPLIT_MODE", "LLAMA_ARG_TENSOR_SPLIT"):
    os.environ[k] = "none" if k == "LLAMA_ARG_DEVICE" else "1"
    a, s = stage_x(M(ROCM, False), [])
    check(a.vram is None and any("LLAMA_ARG_DEVICE" in x for x in s), f"{k} set: not guessed")
    del os.environ[k]
os.environ["LLAMA_ARG_DEVICE"] = "ROCm1"
check(mc.auto_gpu_device([], ROCM + "", False, False) is None, "auto_gpu_device honours LLAMA_ARG_DEVICE")
del os.environ["LLAMA_ARG_DEVICE"]
# a failed probe (non-zero exit) with a partial list is unknown, a complete list followed by a crash at exit is kept
part_ls = os.path.join(tmp, "partls"); open(part_ls, "w").write("#!/bin/sh\necho 'Available devices:'\necho '  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15900 MiB free)'\nexit 3\n"); os.chmod(part_ls, 0o755)
mc._LIST_DEVICES_CACHE.pop(part_ls, None)
check(mc.list_devices(part_ls) == "" and part_ls not in mc._LIST_DEVICES_CACHE, "a probe that exited with an error (even with a device row printed) is unknown, not cached")
crash_ls = os.path.join(tmp, "crashls"); open(crash_ls, "w").write(f"#!{sys.executable}\n" + PRELUDE + "import os, signal\nprint('Available devices:')\nprint('  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15900 MiB free)', flush=True)\nos.kill(os.getpid(), signal.SIGSEGV)\n"); os.chmod(crash_ls, 0o755)
mc._LIST_DEVICES_CACHE.pop(crash_ls, None)
check("15900 MiB free" in mc.list_devices(crash_ls), "a complete list followed by a crash at exit is kept (LAUNCHER-1471)")

# the replacement server through the real launch path: the first server's list is unusable, the replacement's is fine
class Swap(lpt.FakeMachine):
    def __init__(self, tmp, first, second):
        super().__init__(tmp); self.first, self.second = first, second
    def nvidia_reports(self): return False
    def free_vram_bytes(self): return None
    def free_vram_source(self): return None
    def gpu_total_free_bytes(self): return None
    def ls_api(self, ls): return "4" if ls == self.first else "3"
    def llama_candidates(self): return [self.first, self.second]
    def lib_exists(self, lib): return True
    def list_devices(self, ls): return "" if ls == self.first else ROCM
mc._LS_BUILD.clear()
f1, f2 = fake_server(12968), fake_server(12969)
_dls = mc.default_llama_server; mc.default_llama_server = lambda refresh=False: f1          # found by the launcher's own search, not named by the user: it may switch
mc._LS["source"] = "search"
a_, ex_, argv_ = mc.parse_server([mdl, "--ctx", "65536", "--always-plugin", "--ram", "24"])
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    try:
        mc.launch_plan(a_, ex_, argv_, machine=Swap(tmp, f1, f2), quiet=True)
    except SystemExit as e:
        print("   (launch_plan stopped: %s)" % e)
mc.default_llama_server = _dls
check(a_.llama_server == f2 and a_.vram == "15.53", f"launch_plan swapped to the matching server ({os.path.basename(a_.llama_server)}) and took ITS list's figure: {a_.vram}")

# ---- critic 8b06a8f6
mc._LIST_DEVICES_RC["llama-server"] = 139
a, s = stage_x(M(ROCM, False), [])
check(a.vram is None and any("did not exit cleanly" in x for x in s), f"1. a probe that died (exit 139) after printing a row: not a list to trust: {s[:1]}")
mc._LIST_DEVICES_RC["llama-server"] = 0
a, s = stage_x(M(ROCM, False), [])
check(a.vram == "15.53", "1. the same list from a probe that exited 0: used")
UNK = "Available devices:\n  ROCm1: AMD Radeon RX 9070 XT (16304 MiB, 15900 MiB free)\n  GPUOpenCL0: Some Accelerator\n"
a, s = stage_x(M(UNK, False), [])
check(a.vram is None and any("2 discrete GPUs" in x for x in s), "2. an unknown backend name (GPUOpenCL0) counts as a GPU: no guess")
CPUROW = ROCM + "  CPU: AMD Ryzen 9 7950X (32768 MiB, 32000 MiB free)\n"
a, s = stage_x(M(CPUROW, False), [])
check(a.vram == "15.53", "2. a CPU row is not a GPU")
check(mc.fa_on_in([]) and mc.fa_on_in(["-fa", "on"]) and not mc.fa_on_in(["-fa", "off"]) and not mc.fa_on_in(["--flash-attn=auto"]) and not mc.fa_on_in(["-fa", "on", "--flash-attn", "off"]) and mc.fa_on_in(["--flash-attn", "on"]),
      "3. fa_on_in: the launcher's -fa on stays unless the user's last -fa is not on")
mc._LS_BUILD.clear()
a_, ex_, argv_ = mc.parse_server([mdl, "--llama-server", fake_server(12969), "--ctx", "65536", "--ram", "24", "--", "-fa", "off"])
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    _pf = mc.launch_plan(a_, ex_, argv_, machine=lpt.FakeMachine(tmp, 16304, 15400), quiet=True)
check(_pf.tuned.get("compute_mib") == 1960, f"3. the cold launch with the user's -fa off takes the old row: {_pf.tuned.get('compute_mib')} MiB")

# ---- B1: critic c3fb324a lows
BLASL = ROCM + "  BLAS: OpenBLAS (0 MiB, 0 MiB free)\n"
a, s_ = stage_x(M(BLASL, False), [])
check(a.vram == "15.53", "L1: a BLAS row next to one card is no second GPU")
RPCL = ROCM + "  RPC[192.168.1.5:50052]: RPC[192.168.1.5:50052] (8000 MiB, 7900 MiB free)\n"
a, s_ = stage_x(M(RPCL, False), [])
check(a.vram is None and any("2 discrete GPUs" in x for x in s_), "L4: an RPC device counts as a GPU: no guess")
a, s_ = stage_x(M(ROCM, False), ["--rpc", "host:50052"])
check(a.vram is None, "L4: --rpc is a pin: no guess")
NOISE = "warning: something: odd (1 MiB, 1 MiB free)\n" + ROCM
a, s_ = stage_x(M(NOISE, False), [])
check(a.vram == "15.53", "L5: an indented-looking line before the header is not a device")
# L2: the crash note says the fallback is stricter
import subprocess as _sp
_note = mc.list_devices_crash_note("llama-server", 139, ROCM)
check(_note is not None and "stricter" in _note, "L2: the crash-at-exit note says the Linux fallback does not use that list")
# L3: a real crashing probe through Machine.list_devices into gpu_stage
_cd = tempfile.mkdtemp(); _cs = os.path.join(_cd, "crash_server")
open(_cs, "w").write(f"#!{sys.executable}\n" + PRELUDE + "import os, signal, sys\nif sys.argv[1:2] == ['--list-devices']:\n    print('Available devices:')\n    print('  ROCm0: AMD Radeon RX 9070 XT (16304 MiB, 15900 MiB free)', flush=True)\n    os.kill(os.getpid(), signal.SIGSEGV)\n")
os.chmod(_cs, 0o755)
mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_RC.clear()
_mach = mc.Machine() if hasattr(mc, "Machine") else None
_txt = _mach.list_devices(_cs) if _mach else ""
check(mc._LIST_DEVICES_RC.get(_cs) not in (0, None), f"L3: list_devices records the crashing probe's exit code ({mc._LIST_DEVICES_RC.get(_cs)})")
# L6: --exact keeps the old row
a_, ex_, argv_ = mc.parse_server([mdl, "--llama-server", fake_server(12969), "--ctx", "65536", "--ram", "24", "--exact"])
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    _pe = mc.launch_plan(a_, ex_, argv_, machine=lpt.FakeMachine(tmp, 16304, 15400), quiet=True)
check(_pe.tuned.get("compute_mib") == 1960, f"L6: --exact takes the old 1960 MiB row ({_pe.tuned.get('compute_mib')})")
# L7: tune() on the wide-attention file keeps the old table row even with stock_row_ok
_w = gguf_plan.tune(_d, ctx=65536, free=14.9e9, want_cache=True, ub=2048, plugin=False, free_source="test", llama_build=12969, stock_row_ok=True)
check(_w["compute_mib"] == 1960, f"L7: tune() on a file with other attention widths: 1960 ({_w['compute_mib']})")
# L8: one flash-attention reader
check(mc.fa_value(["--no-flash-attn"]) == "off" and mc.flash_attn_off(["--no-flash-attn"]) and not mc.fa_on_in(["--no-flash-attn"]) and not mc.flash_attn_off(["-fa", "auto"]) and not mc.fa_on_in(["-fa", "auto"]) and mc.fa_on_in([]),
      "L8: fa_on_in and flash_attn_off read the flag the same way")

# ---- B2: lows of critic 4547f36d (L-A, L-C, L-D, L-E)
class M2(M):
    """a machine whose probe has device rows on stdout and an indented `word: text` line on stderr (a driver warning)"""
    def __init__(self, out, err):
        M.__init__(self, out + err, False)
        self.out = out
    def list_devices_stdout(self, ls): return self.out
a, s_ = stage_x(M2(ROCM, "  note: something odd from a driver\n"), [])
check(a.vram == "15.53", "L-A: an indented `word: text` line on stderr is not a device (the rows come from stdout only)")
a, s_ = stage_x(M2(ROCM, ""), ["--rpc", "host:50052"])
check(a.vram is None and any("--rpc" in x and "LLAMA_ARG_RPC" in x for x in s_), "L-C: the pin reason names --rpc and LLAMA_ARG_RPC")
# L-D: the exact figure of the list (MiB) is what the plan compares with the 6 GB cutoff (5722 MiB is 5.59 GiB as text: 5.59 * 2**30 = 6002 MB would pass 6e9, the exact 5722 MiB = 6000 MB must not be rounded up)
_pm = types.SimpleNamespace(vram=None, cpu_only=False)
mc.gpu_stage(_pm, "llama-server", False, M("Available devices:\n  ROCm0: AMD Radeon RX 9070 XT (16304 MiB, 5722 MiB free)\n", False), [])
check(getattr(_pm, "vram_mib", None) == 5722, f"L-D: the list's exact free figure is kept next to the rounded text ({getattr(_pm, 'vram_mib', None)} MiB, text {_pm.vram})")
check(mc.plan_vram_bytes(_pm, M("", False)) == 5722 * 2**20 and mc.plan_vram_bytes(_pm, M("", False)) != float(_pm.vram) * 2**30,
      "L-D: the plan starts from the exact MiB, not from the rounded GiB text")
_pm.gpu_margin = None; _pm.leave_room = False
check(mc.gpu_room_inputs(_pm, M("", False), None, 0)["free"] == 5722 * 2**20, "L-D (critic dc358b25 N1): gpu_room_inputs, the one place the placement's free figure is made, starts from the exact 5722 MiB")
_pm.vram = "5.6"          # a --vram you set afterwards is used as given
check(mc.plan_vram_bytes(_pm, M("", False)) == 5.6 * 2**30, "L-D: --vram given by the user is used as given")
# L-A, through the real Machine.list_devices_stdout: a real probe script prints rows on stdout and an indented line on stderr
_sd = tempfile.mkdtemp(); _ps = os.path.join(_sd, "probe")
open(_ps, "w").write("#!/bin/sh\nif [ \"$1\" = --list-devices ]; then printf 'Available devices:\\n  ROCm0: AMD Radeon RX 9070 XT (16304 MiB, 15900 MiB free)\\n'; printf '  note: odd driver line\\n' >&2; fi\nexit 0\n")
os.chmod(_ps, 0o755)
class M3(M):
    def list_devices(self, ls): return mc.list_devices(ls)
mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_RC.clear(); mc._LIST_DEVICES_STDOUT.clear()
_a3 = types.SimpleNamespace(vram=None, cpu_only=False)
mc.gpu_stage(_a3, _ps, False, M3("", False), [])
check("note:" not in M3("", False).list_devices_stdout(_ps) and "note:" in M3("", False).list_devices(_ps) and _a3.vram == "15.53", "L-A: the real probe's stderr line is not a device row (real Machine.list_devices_stdout)")
# L-E: exact numbers
check(old["static_n_cpu_moe"] == 7 and new["static_n_cpu_moe"] == 4, f"L-E: planner CPU layers exactly 7 -> 4 ({old['static_n_cpu_moe']} -> {new['static_n_cpu_moe']})")
check(pl_new.ctx == 65536 and pl_old.ctx == 65536, f"L-E: the final plans are at context 65536 ({pl_old.ctx}, {pl_new.ctx})")

print("FAILED" if bad else "ALL PASSED", bad)
sys.exit(1 if bad else 0)
