#!/usr/bin/env python3
"""LAUNCHER-1323 and LAUNCHER-1519 (bugrows-1, 2026-12-14). Laptop only; synthetic sparse GGUF (only the tensor sizes are real).

1323 (R19, a measured loss of our default): the stock engine at 64k used the Flash-Next compute table (1750 MiB) for the Qwen3.6-35B-A3B shape although the PC's own stock load of
that file measured 676 MiB (b12651, 2026-11-28) and the laptop's 714 MiB (b12969): about 900 MiB of reserve = 2 expert layers left on the CPU. The shape row (845 MiB at 64k) now also
serves the stock engine above 32k up to 64k; nothing else changes.
1519 (R19): Linux with no nvidia-smi and no readable amdgpu sysfs (a ROCm / HIP build, Intel Arc, ...) planned every expert layer on the CPU; the server's own device list now gives the
figure, and the plan line says where every GPU memory figure came from. (Windows already read it from the device list; checked here with a ROCm listing.)"""
import contextlib, io, os, stat, struct, sys, tempfile, types
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "planner")); sys.path.insert(0, os.path.join(R, "bin")); sys.path.insert(0, os.path.join(R, "tests"))
import gguf_plan
import moe_cache as mc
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
    return gguf_plan.tune(p, ctx=ctx, free=free, want_cache=True, ub=2048, plugin=plugin, free_source="test", llama_build=build, kv_q8=kv_q8)


# ---- LAUNCHER-1323
old = plan(65536, False, build=None)            # the table path, as every build before the shape rows
new = plan(65536, False)
plg = plan(65536, True)
check(old["compute_mib"] == 1750, f"before: the stock engine at 64k reserved the Flash-Next row, {old['compute_mib']} MiB")
check(new["compute_mib"] == 845 and plg["compute_mib"] == 845, f"after: the stock engine reserves the shape row, {new['compute_mib']} MiB (the plugin plan keeps {plg['compute_mib']})")
check(new["compute_mib"] >= 714 * 1.1, "the row stays above the stock loads measured on both machines (PC 676, laptop 714 MiB) with a margin")
check(old["static_n_cpu_moe"] - new["static_n_cpu_moe"] >= 2, f"the plan keeps at least 2 more expert layers on the GPU: CPU layers {old['static_n_cpu_moe']} -> {new['static_n_cpu_moe']} (synthetic header, forecast)")
src = [i for i in new["inputs"] if i["setting"] == "gpu_compute_mib"][0]
check(src["source"] == "constant" and "shape" in src["why"], f"the plan row names the source: {src['source']} / {src['why'][:70]}")
check(plan(131072, False)["compute_mib"] == plan(131072, False, build=None)["compute_mib"], "stock at 128k: unchanged (no stock figure measured there)")
check(plan(32768, False)["compute_mib"] == plan(32768, False, build=None)["compute_mib"], "stock at 32k: unchanged (no stock load measured there)")
check(plan(65536, False, kv_q8=True)["compute_mib"] == plan(65536, False, build=None, kv_q8=True)["compute_mib"], "stock with a q8_0 KV cache: unchanged (the rows were measured with f16)")
check(plan(49152, False)["compute_mib"] == plan(49152, False, build=None)["compute_mib"], "stock at 48k: unchanged (only the measured 64k point; critic ea87ab03)")
check(plan(65536, False, free=4e9)["compute_mib"] == 845, "stock at 64k -ub 2048: the row")
_u = gguf_plan.tune(p, ctx=65536, free=14.9e9, want_cache=True, ub=1024, plugin=False, free_source="test", llama_build=12969)
check(_u["compute_mib"] == gguf_plan.tune(p, ctx=65536, free=14.9e9, want_cache=True, ub=1024, plugin=False, free_source="test", llama_build=None)["compute_mib"], "stock at -ub 1024: unchanged (no scaling on the stock path)")
_rec = {"buffers": {4096: {"compute_mib": 900}}}
_r1 = gguf_plan.tune(p, ctx=65536, free=14.9e9, want_cache=True, ub=2048, plugin=False, free_source="test", llama_build=12969, kv_q8=True, measured=_rec)
_r0 = gguf_plan.tune(p, ctx=65536, free=14.9e9, want_cache=True, ub=2048, plugin=False, free_source="test", llama_build=None, kv_q8=True, measured=_rec)
check(_r1["compute_mib"] == _r0["compute_mib"], "stock + q8_0 KV + a record at another -ub: unchanged")
_q4 = gguf_plan.model_shape; gguf_plan.model_shape = lambda _p: gguf_plan.QWEN4_35B_SHAPE
check(plan(65536, False)["compute_mib"] == plan(65536, False, build=None)["compute_mib"], "stock with the Qwen4-35B shape: unchanged (no stock figure for it)")
gguf_plan.model_shape = _q4
check(plan(65536, False, build=12000)["compute_mib"] == 1750, "a llama.cpp build older than the one the figures come from: unchanged")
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

print("FAILED" if bad else "ALL PASSED", bad)
sys.exit(1 if bad else 0)
