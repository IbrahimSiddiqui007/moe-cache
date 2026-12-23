#!/usr/bin/env python3
"""ENGINE-1652: the expert-scale guard on the real launch path (critic 51fc0c3b, S1 / B1 / B2 / S2 / S3 / S5 / S7 / S8). launch_plan runs on synthetic GGUF headers
(tests/loop_plan_test.py's Inkling facts) with per-expert `_exps.scale` tensors of shape [128], through tests/launch_plan_test.py's FakeMachine: no model, no GPU.
Fails when the guard call in _launch_plan is removed or moved before a stage that sets MOE_CACHE_GPU_MIN_TOKENS, when a plugin start builds its load
environment without plugin_load_env, or when the start lines contradict the guard."""
import contextlib, io, os, re, struct, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "planner"), os.path.join(ROOT, "bin")]
fails = 0


def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what)
    fails += 0 if ok else 1


import sparsefile  # noqa: E402

src = open(os.path.join(HERE, "loop_plan_test.py"), encoding="utf-8").read()
a0, a1 = src.index("MiB, GiB = "), src.index('tmp = tempfile.mkdtemp(prefix="loop-plan-")')
ns = {"sparsefile": sparsefile, "struct": struct, "os": os}
exec(src[a0:a1], ns)
_s, _val = ns["_s"], ns["_val"]
SCALES = [False]


def write_gguf(path, meta, tensors):
    """loop_plan_test's writer, with real shapes: a scale tensor is [128] F32 (512 bytes), the rest keep their 1-value shape and their byte size."""
    if SCALES[0]:
        tensors = list(tensors) + [(f"blk.{i}.ffn_{k}_exps.scale", 512) for i in range(20) for k in ("down", "gate")]
    kv = [_s(k) + _val(v) for k, v in meta.items()]
    infos, off = [], 0
    for name, size in tensors:
        dim = 128 if name.endswith(".scale") else 1
        infos.append(_s(name) + struct.pack("<I", 1) + struct.pack("<Q", dim) + struct.pack("<IQ", 0, off))
        off += size
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv)) + b"".join(kv) + b"".join(infos)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head)
        sparsefile.truncate(f, len(head) + off)


ns["write_gguf"] = write_gguf
with contextlib.redirect_stdout(io.StringIO()):
    import launch_plan_test as lpt  # noqa: E402
import moe_cache as mc  # noqa: E402

tmp = tempfile.mkdtemp(prefix="scale-guard-")
SCALES[0] = True
INK = os.path.join(tmp, "inkling-loop.gguf"); ns["inkling"](INK)
PLAINSC = os.path.join(tmp, "plain-scaled.gguf"); ns["inkling"](PLAINSC, looped=False)
SCALES[0] = False
LOOPNS = os.path.join(tmp, "loop-noscale.gguf"); ns["inkling"](LOOPNS)
PLAIN = os.path.join(tmp, "plain.gguf"); ns["inkling"](PLAIN, looped=False)
LIB = os.path.join(tmp, "libggml-moe-cache.so"); open(LIB, "w").close()
mc.CACHE_DIR = os.path.join(tmp, "cache"); mc.KEY_FILE = os.path.join(mc.CACHE_DIR, "api.key"); mc.WINDOWS = False
LS = os.path.join(tmp, "ls"); open(LS, "w").write("#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'version: 12969 (abcdef0)'; fi\n"); os.chmod(LS, 0o755)


class VK(lpt.FakeMachine):
    def list_devices(self, ls): return f"Available devices:\n  Vulkan0: Fake GPU ({self.vram_mib} MiB, {self.free_mib} MiB free)\n"
    def nvidia_reports(self): return False


def run(model, args, envset=None, M=lpt.FakeMachine, vram=(8188, 7600), ram="16"):
    for k in ("MOE_CACHE_GPU_MIN_TOKENS", "MOE_CACHE_PROMPT_OFFLOAD", "MOE_CACHE_LOOP_FIT", "MOE_CACHE_GPU_PACK"):
        os.environ.pop(k, None)
    os.environ.update(envset or {})
    mc._LS_BUILD.clear()
    a, ex, argv = mc.parse_server([model, "--llama-server", LS, "--ram", ram, *args])
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        plan = mc.launch_plan(a, ex, argv, machine=M(tmp, *vram), quiet=True)
    env = dict(plan.env)
    notes = [t for t, _ in plan.notes]
    return env.get("MOE_CACHE_GPU_MIN_TOKENS"), [n for n in notes if "ENGINE-1652" in n], notes, plan


# 0. the detector reads shapes (D2)
check(mc.expert_scale_tensors(INK) == 40 and mc.expert_scale_tensors(PLAINSC) == 40, "the detector counts the 40 [128] scale tensors of the synthetic files")
check(mc.expert_scale_tensors(PLAIN) == 0 and mc.expert_scale_tensors(LOOPNS) == 0, "files without scales count 0")

for M in (lpt.FakeMachine, VK):
    nm = M.__name__
    # S1: every plugin launch of a scaled model ends with 0 and one line, whatever earlier stage set the variable
    for label, model, args in (("looped default 8k", INK, ["--ctx", "8192"]), ("looped --always-plugin 64k", INK, ["--ctx", "65536", "--always-plugin"]),
                               ("looped --fast", INK, ["--ctx", "8192", "--fast", "--always-plugin"]), ("looped --exact", INK, ["--ctx", "8192", "--exact", "--always-plugin"]),
                               ("plain scaled --fast (its 64 replaced)", PLAINSC, ["--ctx", "8192", "--fast"]), ("plain scaled 64k", PLAINSC, ["--ctx", "65536"])):
        v, g, notes, plan = run(model, args, M=M)
        if plan.engine.startswith("stock"):
            check(v is None and not g, f"{nm} {label}: the engine went stock: no plugin variable, no line")
            continue
        check(v == "0" and len(g) == 1, f"{nm} {label}: MOE_CACHE_GPU_MIN_TOKENS=0 and one guard line [got {v}, {len(g)} lines]")
        check(not any("still runs" in n and "GPU block" in n for n in notes), f"{nm} {label}: no line says the block still runs")
        check("MOE_CACHE_GPU_BLOCK_CAP_MIB" not in dict(plan.env), f"{nm} {label}: S4: no block room is capped for a block that is off")
    # B2: with your -ub the long-prompt line no longer says the block still runs
    v, g, notes, plan = run(INK, ["--ctx", "65536", "--always-plugin", "--ub", "512"], M=M)
    check(v == "0" and not any("still runs at -ub" in n for n in notes), f"{nm} B2: -ub 512 on a scaled model: no 'still runs at -ub 512' next to the guard")
    # S8: your --no-op-offload: one line, not two
    v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin", "--", "--no-op-offload"], M=M)
    check(v == "0" and len(g) == 1 and not any("set MOE_CACHE_GPU_MIN_TOKENS yourself to keep the block" in n for n in notes),
          f"{nm} S8: your --no-op-offload on a scaled model: one line, and no invitation to switch the block back on")
    # S3: --hybrid's bank is named
    v, g, notes, plan = run(PLAINSC, ["--ctx", "8192", "--hybrid"], M=M)
    check(v == "0" and len(g) == 1 and "--hybrid" in g[0], f"{nm} S3: --hybrid on a scaled model: the line says the bank is off too [{g}]")
    # S5: --cpu-only: no GPU, no line
    v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin", "--cpu-only"], M=M)
    check(not g, f"{nm} S5: --cpu-only: no guard line [{g}]")
    # S2: your value wins, with a WARNING; with MOE_CACHE_GPU_PACK=0 no warning
    v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"], {"MOE_CACHE_GPU_MIN_TOKENS": "32"}, M=M)
    check(v is None and len(g) == 1 and "WARNING" in g[0], f"{nm} S2: your MOE_CACHE_GPU_MIN_TOKENS=32 wins, with one WARNING [{g}]")
    v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"], {"MOE_CACHE_GPU_MIN_TOKENS": "32", "MOE_CACHE_GPU_PACK": "0"}, M=M)
    check(not g, f"{nm} S2: with MOE_CACHE_GPU_PACK=0 too (whole uploads, right answers) no warning")
    v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"], {"MOE_CACHE_GPU_MIN_TOKENS": "0"}, M=M)
    check(not g, f"{nm} S2: your own 0: nothing to warn about")
    # not touched: stock, models without scales
    v, g, notes, plan = run(INK, ["--ctx", "8192", "--stock"], M=M)
    check(v is None and not g, f"{nm} --stock: untouched")
    v, g, notes, plan = run(LOOPNS, ["--ctx", "8192", "--always-plugin"], M=M)
    check(v != "0" and not g, f"{nm} looped model without scales: untouched [{v}]")
    v, g, notes, plan = run(PLAIN, ["--ctx", "8192", "--always-plugin"], M=M)
    check(v != "0" and not g, f"{nm} plain model without scales: untouched [{v}]")

# S7: a plugin build that packs the scales switches the guard off
with open(LIB, "wb") as f:
    f.write(b"\0moe-cache: active: expert_scales=packed\0")
mc._SCALE_PACK_CACHE.clear()
v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"])
check(v != "0" and not g, f"S7: a plugin with expert_scales=packed: no guard [{v}, {g}]")
v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"], {"MOE_CACHE_GPU_MIN_TOKENS": "32"})
check(not g, "S7: no warning either")
open(LIB, "w").close(); mc._SCALE_PACK_CACHE.clear()
for k in ("MOE_CACHE_GPU_MIN_TOKENS", "MOE_CACHE_GPU_PACK"):
    os.environ.pop(k, None)

# B1: every plugin start builds its load environment through plugin_load_env (so none misses the guard)
for f in ("moe_cache.py", "moe_cache_subcmds.py", "moe_cache_bench.py", "moe_cache_ui.py"):
    path = os.path.join(ROOT, "bin", f)
    if not os.path.isfile(path):
        continue
    txt = open(path, encoding="utf-8").read()
    calls = [m.start() for m in re.finditer(r"(?<![\w.])(?:_mc\.|machine\.)?load_env\(", txt)]
    bad = []
    for pos in calls:
        line = txt[txt.rfind("\n", 0, pos) + 1: txt.find("\n", pos)]
        if re.match(r"\s*def (plugin_)?load_env\(", line) or "def load_env(self" in line or "plugin_load_env" in line or "(machine.load_env if machine" in line:
            continue
        bad.append(line.strip()[:120])
    check(not bad, f"B1: {f}: no plugin start calls load_env past plugin_load_env {bad}")

# B1: learn and diffusion get the guard
import moe_cache_subcmds as sub  # noqa: E402
_le = mc.load_env
mc.load_env = lambda ls, lib, method="auto": ([("LD_PRELOAD", lib), ("MOE_CACHE_PRELOAD", "1")], "preload")
said = []; _say = mc.say; mc.say = lambda m, *x, **k: said.append(m)
load, method = mc.plugin_load_env(LS, LIB, "auto", INK)
check(dict(load).get("MOE_CACHE_GPU_MIN_TOKENS") == "0" and len([s_ for s_ in said if "ENGINE-1652" in s_]) == 1, "plugin_load_env: a scaled model gets 0 and the line")
said.clear()
load, method = mc.plugin_load_env(LS, LIB, "auto", PLAIN)
check("MOE_CACHE_GPU_MIN_TOKENS" not in dict(load) and not said, "plugin_load_env: a model without scales: untouched")
load, method = mc.plugin_load_env(LS, LIB, "auto", None)
check("MOE_CACHE_GPU_MIN_TOKENS" not in dict(load), "plugin_load_env: no model (a device probe): untouched")
mc.say = _say; mc.load_env = _le
check("plugin_load_env(" in open(os.path.join(ROOT, "bin", "moe_cache_subcmds.py"), encoding="utf-8").read().split("def learn(", 1)[1].split("\ndef ", 1)[0],
      "B1: learn loads through plugin_load_env")
check("plugin_load_env(" in open(os.path.join(ROOT, "bin", "moe_cache_subcmds.py"), encoding="utf-8").read().split("def diffusion_plan(", 1)[1].split("\ndef ", 1)[0],
      "B1: diffusion loads through plugin_load_env")

for k in ("MOE_CACHE_GPU_MIN_TOKENS", "MOE_CACHE_GPU_PACK"):
    os.environ.pop(k, None)
print("scale_guard_plan_test: " + ("all passed" if not fails else f"{fails} FAILED"))
sys.exit(1 if fails else 0)
