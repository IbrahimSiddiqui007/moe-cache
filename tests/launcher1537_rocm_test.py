#!/usr/bin/env python3
"""LAUNCHER-1537 (rocm-1, 2026-12-15): a HIP / ROCm build must give the launcher a GPU memory figure, so the plan puts expert layers on the GPU.
Laptop only. The device line is BUILT from the PC's own ROCm server log (chain31 records rocm_1214: `llama_prepare_model_devices: using device ROCm1 (AMD Radeon RX 9070 XT) - 16152 MiB free`
and `common_memory_breakdown_print: ROCm1 (RX 9070 XT) | 16304 = 16140 + ...`) in llama.cpp's --list-devices row format; no raw `--list-devices` capture of a ROCm build exists in the PC records
(R9: the format is the one the Vulkan rows of the same build print and the one tests/hip_hint_test.py uses; a raw capture is still missing. Staged (not run) PC spec, outside this repo: the chainkit spec n1215rocmid.yaml and its generator; binary C:\\dl\\hip_b12969\\bin\\llama-server.exe (official b12969 HIP). Capture command, owner's PC yes first (R1), PC idle: `C:\\dl\\hip_b12969\\bin\\llama-server.exe --list-devices > rocm_list_devices.txt`; the file replaces LIST here. Spec pass criteria: plugin log + ROCm1 and no Vulkan device; greedy B == A and A == A2; A != A2 is inconclusive (WINDOWS-1529), never a plugin pass). Checks: Windows and Linux pick the
discrete card (ROCm1) over the iGPU (ROCm0), the figure is the FREE column, the plan line names the source, the planner puts experts on the GPU with that figure (not all on the CPU), a missing
figure plans on the CPU and says why."""
import contextlib, io, os, struct, sys, tempfile, types
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "planner"), os.path.join(R, "bin"), os.path.join(R, "tests")]
import gguf_plan
import moe_cache as mc
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
import sparsefile                       # the big fake GGUF stays sparse on Windows too
bad = 0
MiB = 1 << 20
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)

LIST = ("Available devices:\n  ROCm0: AMD Radeon(TM) Graphics (2048 MiB, 2000 MiB free)\n"
        "  ROCm1: AMD Radeon RX 9070 XT (16304 MiB, 16152 MiB free)\n")
said = []
mc.say = lambda x, *k, **kw: said.append(x)

class M(mc.Machine):
    def __init__(self, listing, win, free=None):
        self.l, self._w, self.f = listing, win, free
    @property
    def windows(self): return self._w
    def list_devices(self, ls): return self.l
    def nvidia_reports(self): return False
    def win_dedicated_vram(self): return {"AMD Radeon RX 9070 XT": 16304 << 20, "AMD Radeon(TM) Graphics": 512 << 20}
    def free_vram_bytes(self): return self.f
    def free_vram_source(self): return None
    def gpu_process_text(self): return ""

def stage(machine, win, extra=()):
    said.clear()
    a = types.SimpleNamespace(vram=None, cpu_only=False)
    mc.gpu_stage(a, "llama-server", win, machine, list(extra)) if not win else mc.gpu_stage(a, "llama-server", win, machine)
    return a, list(said)

# the row itself
g = mc.pick_gpu_full(LIST)
check(g == ("ROCm1", "AMD Radeon RX 9070 XT", 16152, 16304), f"pick_gpu_full: the discrete ROCm1 card, FREE 16152 MiB of 16304 (got {g})")
check(mc.pick_gpu_full(LIST.replace("ROCm", "HIP"))[0] == "HIP1", "the older HIP prefix is read the same way")
check(mc.cpu_only_decision(False, [], LIST) == (False, None), "a ROCm list is a GPU list: not switched to CPU-only")
check(mc.auto_gpu_device([], LIST, False, False) is not None and "ROCm1" in mc.auto_gpu_device([], LIST, False, False)[0], f"auto device leaves the iGPU out: {mc.auto_gpu_device([], LIST, False, False)}")
# Windows and Linux (no nvidia-smi, no sysfs figure)
a, s = stage(M(LIST, True), True)
check(a.vram == "15.77" and any("ROCm1" in x and "15.77 GiB free" in x and "--list-devices" in x for x in s), f"Windows: {a.vram} GiB from the list; plan line: {s[:1]}")
a, s = stage(M(LIST, False), False)
check(a.vram == "15.77" and any("ROCm1" in x and "read from the server's --list-devices" in x for x in s), f"Linux without sysfs: {a.vram} GiB from the list, source named: {s[:1]}")
a, s = stage(M("Available devices:\n  ROCm1: AMD Radeon RX 9070 XT\n", True), True)
check(a.vram is None, "a ROCm row with no memory figures: no figure (plans without GPU memory, does not invent one)")
a, s = stage(M("Available devices:\n  ROCm1: AMD Radeon RX 9070 XT\n", False), False)
check(a.vram is None and any("planning without GPU memory" in x for x in s), f"Linux, row with no memory figures: the printed reason says planning without GPU memory ({s[:1]})")

# the plan uses the figure: 40 layers, ~13.7 GB experts file class (as launcher1323_1519_test): not all experts on the CPU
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
        f.write(head); sparsefile.truncate(f, len(head) + off + 64)
meta = {"general.architecture": "qwen35moe", "qwen35moe.block_count": 40, "qwen35moe.nextn_predict_layers": 0, "qwen35moe.context_length": 262144,
        "qwen35moe.embedding_length": 2048, "qwen35moe.attention.head_count": 16, "qwen35moe.attention.head_count_kv": 2, "qwen35moe.attention.key_length": 256,
        "qwen35moe.attention.value_length": 256, "qwen35moe.expert_count": 256, "qwen35moe.expert_used_count": 8, "qwen35moe.expert_feed_forward_length": 512,
        "qwen35moe.full_attention_interval": 4}
t = [("token_embd.weight", 250 * MiB), ("output.weight", 300 * MiB)]
for b in range(40):
    t += [(f"blk.{b}.attn_q.weight", 12 * MiB)] + [(f"blk.{b}.ffn_{n}_exps.weight", 100 * MiB) for n in ("gate", "up", "down")]
_tmpdir = tempfile.TemporaryDirectory()          # Codex a69f7901 (low): removed at exit, with the fake server
p = os.path.join(_tmpdir.name, "q36.gguf"); write_gguf(p, meta, t)
mc.CACHE_DIR = os.path.join(_tmpdir.name, "cache"); mc.KEY_FILE = os.path.join(mc.CACHE_DIR, "api.key")   # the launch below must not read this machine's own load records
gguf_plan.free_vram_bytes = lambda: None    # nor this machine's own nvidia-smi: tune(free=None) reads it itself (a laptop's RTX 4060 gave 26 layers instead of 40; CI has no GPU)
free = g[2] * MiB
with_fig = gguf_plan.tune(p, ctx=65536, free=free, want_cache=True, ub=2048, plugin=False, free_source="test")
no_fig = gguf_plan.tune(p, ctx=65536, free=0, want_cache=True, ub=2048, plugin=False, free_source="test")
nc = lambda r: r["static_n_cpu_moe"]
check(nc(with_fig) is not None and nc(no_fig) is not None and nc(with_fig) == 1 and nc(no_fig) == 40,
      f"planner: with the 16152 MiB figure {nc(with_fig)} layers keep experts on the CPU; with no figure {nc(no_fig)} (all 40): the bug, now avoided")

# the normal launch path (parse_server + launch_plan, Linux, no nvidia-smi / sysfs): the detected figure reaches the placement
import launch_plan_test as lpt
mc.say = lambda x, *k, **kw: said.append(x)
class Rocm(lpt.FakeMachine):
    def __init__(self, tmp, listing):
        super().__init__(tmp); self.lst = listing
    def nvidia_reports(self): return False
    def free_vram_bytes(self): return None
    def free_vram_source(self): return None
    def gpu_total_free_bytes(self): return None
    def list_devices(self, ls): return self.lst
    def list_devices_stdout(self, ls): return self.lst
fs = os.path.join(os.path.dirname(p), "ls12969"); open(fs, "w").write("#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'version: 12969 (abcdef0)'; fi\n"); os.chmod(fs, 0o755)
def launch(listing):
    mc._LS_BUILD.clear(); mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_RC.clear(); said.clear()
    a_, ex_, argv_ = mc.parse_server([p, "--llama-server", fs, "--ctx", "65536", "--ram", "24"])
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        pl = mc.launch_plan(a_, ex_, argv_, machine=Rocm(os.path.dirname(p), listing), quiet=True)
    return a_, pl, list(said)
a_, pl, s = launch(LIST)
n = int(pl.cmd[pl.cmd.index("--n-cpu-moe") + 1]) if "--n-cpu-moe" in pl.cmd else None
check(a_.vram == "15.77" and getattr(a_, "vram_from_list", False) and any("ROCm1" in x and "read from the server's --list-devices" in x for x in s), f"launch_plan: the figure {a_.vram} GiB comes from the ROCm list and its source is printed")
check(n == 0, f"launch_plan on the ROCm list: --n-cpu-moe {n} (synthetic 40-layer header on 24 GB RAM, forecast)")
a2, pl2, s2 = launch("Available devices:\n  ROCm1: AMD Radeon RX 9070 XT\n")
n2 = int(pl2.cmd[pl2.cmd.index("--n-cpu-moe") + 1]) if "--n-cpu-moe" in pl2.cmd else None
check(a2.vram is None and any("planning without GPU memory" in x for x in s2) and n2 in (40, 999),
      f"launch_plan on a row with no figure: reason printed, --n-cpu-moe {n2} = every expert layer on the CPU (40, or the launcher's 999 for all), given on the command (Codex a69f7901: all of them, not 'missing or >= 38')")
print("ALL PASSED" if not bad else f"{bad} FAILED"); sys.exit(1 if bad else 0)
