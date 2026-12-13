#!/usr/bin/env python3
"""LAUNCHER-1323 and LAUNCHER-1519 (bugrows-1, 2026-12-14). Laptop only; synthetic sparse GGUF (only the tensor sizes are real).

1323 (R19, a measured loss of our default): the stock engine at 64k used the Flash-Next compute table (1750 MiB) for the Qwen3.6-35B-A3B shape although the PC's own stock load of
that file measured 676 MiB (b12651, 2026-11-28) and the laptop's 714 MiB (b12969): about 900 MiB of reserve = 2 expert layers left on the CPU. The shape row (845 MiB at 64k) now also
serves the stock engine above 32k up to 64k; nothing else changes.
1519 (R19): Linux with no nvidia-smi and no readable amdgpu sysfs (a ROCm / HIP build, Intel Arc, ...) planned every expert layer on the CPU; the server's own device list now gives the
figure, and the plan line says where every GPU memory figure came from. (Windows already read it from the device list; checked here with a ROCm listing.)"""
import os, struct, sys, tempfile, types
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "planner")); sys.path.insert(0, os.path.join(R, "bin"))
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
check(plan(65536, False, build=12000)["compute_mib"] == 1750, "a llama.cpp build older than the one the figures come from: unchanged")
other = p
check(gguf_plan.model_shape(other) == gguf_plan.QWEN35B_SHAPE, "test file has the Qwen3.6-35B shape")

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

print("FAILED" if bad else "ALL PASSED", bad)
sys.exit(1 if bad else 0)
