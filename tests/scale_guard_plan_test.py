#!/usr/bin/env python3
"""ENGINE-1652: the expert-scale guard on the real launch path (critic 51fc0c3b, S1 / B1 / B2 / S2 / S3 / S5 / S7 / S8). launch_plan runs on synthetic GGUF headers
(tests/loop_plan_test.py's Inkling facts) with per-expert `_exps.scale` tensors of shape [128], through tests/launch_plan_test.py's FakeMachine: no model, no GPU.
Fails when the guard call in _launch_plan is removed or moved before a stage that sets MOE_CACHE_GPU_MIN_TOKENS, when a plugin start builds its load
environment without plugin_load_env, or when the start lines contradict the guard."""
import contextlib, io, os, re, struct, sys, tempfile
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)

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
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)

tmp = tempfile.mkdtemp(prefix="scale-guard-")
SCALES[0] = True
INK = os.path.join(tmp, "inkling-loop.gguf"); ns["inkling"](INK)
PLAINSC = os.path.join(tmp, "plain-scaled.gguf"); ns["inkling"](PLAINSC, looped=False)
SCALES[0] = False
LOOPNS = os.path.join(tmp, "loop-noscale.gguf"); ns["inkling"](LOOPNS)
PLAIN = os.path.join(tmp, "plain.gguf"); ns["inkling"](PLAIN, looped=False)
LIB = os.path.join(tmp, "libggml-moe-cache.so"); open(LIB, "w").close()
open(os.path.join(tmp, "libmoe-cache-exit.so"), "w").close()      # ENGINE-1863 round 3: a kit ships the exit library next to the plugin, so exit_preload adds no line here (it would on a machine with the NVIDIA driver)
mc.CACHE_DIR = os.path.join(tmp, "cache"); mc.KEY_FILE = os.path.join(mc.CACHE_DIR, "api.key"); mc.WINDOWS = False
LS = os.path.join(tmp, "ls"); open(LS, "w").write("#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'version: 12969 (abcdef0)'; fi\n"); os.chmod(LS, 0o755)


class VK(lpt.FakeMachine):
    def list_devices(self, ls): return f"Available devices:\n  Vulkan0: Fake GPU ({self.vram_mib} MiB, {self.free_mib} MiB free)\n"
    def nvidia_reports(self): return False


EXL = "moe-cache: the plugin's CPU executor is off for this model"
GUARD_PREFIXES = ("moe-cache: long-prompt GPU block off for this model", "moe-cache: the plugin's CPU executor is off for this model", "moe-cache: WARNING: your MOE_CACHE_")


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
    # LAUNCHER-1646: the floor's own block lines (block off where llama.cpp's GPU layers leave under the block headroom; its WARNING on your MOE_CACHE_GPU_MIN_TOKENS
    # there) are not the guard's: they are left out of the guard's lines, and a 0 the floor set (plan.floor block_off) is the floor's, not the guard's
    return env.get("MOE_CACHE_GPU_MIN_TOKENS"), [n for n in notes if n.startswith(GUARD_PREFIXES) and "block headroom" not in n], notes, plan


def floor_off(plan):
    return bool((getattr(plan, "floor", None) or {}).get("block_off"))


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
        check(dict(plan.env).get("MOE_CACHE_EXEC") == "0" and "MOE_CACHE_EXEC=0" in (g[0] if g else ""), f"{nm} {label}: B1 (critic 8ac795f5): the executor is off too, and the line says so")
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
    # S5 / E3: --cpu-only: no block line, but the executor's own one line
    v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin", "--cpu-only"], M=M)
    check(len(g) == 1 and g[0].startswith(EXL) and dict(plan.env).get("MOE_CACHE_EXEC") == "0", f"{nm} E3: --cpu-only: one line, the executor's [{g}]")
    # S2: your value wins, with a WARNING; with MOE_CACHE_GPU_PACK=0 no warning
    # S2 / E1: your MOE_CACHE_GPU_MIN_TOKENS decides the block only; the executor is off whatever it says (one executor line each)
    for envv, warn in (({"MOE_CACHE_GPU_MIN_TOKENS": "32"}, True), ({"MOE_CACHE_GPU_MIN_TOKENS": "32", "MOE_CACHE_GPU_PACK": "0"}, False),
                       ({"MOE_CACHE_GPU_MIN_TOKENS": "0"}, False), ({"MOE_CACHE_GPU_MIN_TOKENS": "-1"}, False)):
        v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"], envv, M=M)
        ex = [l for l in g if l.startswith(EXL)]; wn = [l for l in g if "WARNING" in l]
        check(dict(plan.env).get("MOE_CACHE_EXEC") == "0" and len(ex) == 1 and len(wn) == (1 if warn else 0) and len(g) == 1 + warn and v is None,
              f"{nm} E1 {envv}: your block value kept, executor off with its own line, WARNING {'yes' if warn else 'no'} [{v}, {g}]")
        os.environ.pop("MOE_CACHE_GPU_PACK", None)
    # E2: your MOE_CACHE_EXEC=1 / 2 is kept, with a WARNING; your 0 is kept, no warning
    for ev, warn in (("1", True), ("2", True), ("0", False), ("-1", False), ("00", False), ("off", False), ("on", True)):
        v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"], {"MOE_CACHE_EXEC": ev}, M=M)
        wn = [l for l in g if "WARNING: your MOE_CACHE_EXEC" in l]
        check(len(wn) == (1 if warn else 0) and v == "0" and "MOE_CACHE_EXEC=0" not in [l for l in g if not l.startswith("moe-cache: WARNING")][0],
              f"{nm} E2 MOE_CACHE_EXEC={ev}: kept, WARNING {'yes' if warn else 'no'}, the block line does not claim the executor off [{g}]")
    os.environ.pop("MOE_CACHE_EXEC", None)
    # E4: --fast on a scaled model: no routing env, and its line does not claim a skip
    v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin", "--fast"], M=M)
    check("MOE_CACHE_ROUTE" not in dict(plan.env) and any("--fast: no expert is skipped for this model" in n for n in notes)
          and not any("low-ranked experts that are not in RAM are skipped" in n for n in notes), f"{nm} E4: --fast: no skip claimed, none set")
    # not touched: stock, models without scales
    v, g, notes, plan = run(INK, ["--ctx", "8192", "--stock"], M=M)
    check(v is None and not g, f"{nm} --stock: untouched")
    v, g, notes, plan = run(LOOPNS, ["--ctx", "8192", "--always-plugin"], M=M)
    check((v != "0" or floor_off(plan)) and not g, f"{nm} looped model without scales: untouched by the guard [{v}, floor block off {floor_off(plan)}]")
    v, g, notes, plan = run(PLAIN, ["--ctx", "8192", "--always-plugin"], M=M)
    check((v != "0" or floor_off(plan)) and not g, f"{nm} plain model without scales: untouched by the guard [{v}, floor block off {floor_off(plan)}]")

# S7: a plugin build that packs the scales switches the guard off
with open(LIB, "wb") as f:
    f.write(b"\0moe-cache: active: expert_scales=packed2\0")
mc._SCALE_PACK_CACHE.clear()
v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"])
check((v != "0" or floor_off(plan)) and not g, f"S7: a plugin with expert_scales=packed2: no guard [{v}, {g}, floor block off {floor_off(plan)}]")
# L2 (ENGINE-1652): with a fixed (packed2) plugin the looped note never says the executor runs the scaled layers (--no-floor reaches the note)
_ln = [n for n in run(INK, ["--ctx", "65536", "--no-floor"])[2] if "looped model:" in n]
check(len(_ln) == 1 and "leaves the expert layers with per-expert scales to llama.cpp" in _ln[0] and "expert executor runs it" not in _ln[0],
      f"L2: packed2 + scaled looped model: the note says the executor leaves the scaled layers [{_ln[:1]}]")
_ln = [n for n in run(LOOPNS, ["--ctx", "65536", "--no-floor"])[2] if "looped model:" in n]
check(all("per-expert scales" not in n for n in _ln), f"L2: a looped model without scales: no scale wording [{_ln[:1]}]")
os.environ["MOE_CACHE_EXEC"] = "0"      # W3: your MOE_CACHE_EXEC=0: the note says the executor is off, not that it leaves the scaled layers
_ln = [n for n in run(INK, ["--ctx", "65536", "--no-floor"])[2] if "looped model:" in n]
check(len(_ln) == 1 and "its CPU executor is off: your MOE_CACHE_EXEC" in _ln[0] and "leaves the expert layers" not in _ln[0],
      f"W3: packed2 + MOE_CACHE_EXEC=0: the note says the executor is off [{_ln[:1]}]")
os.environ["MOE_CACHE_EXEC"] = "1"
_ln = [n for n in run(INK, ["--ctx", "65536", "--no-floor"])[2] if "looped model:" in n]
check(len(_ln) == 1 and "leaves the expert layers with per-expert scales" in _ln[0], f"W3: packed2 + MOE_CACHE_EXEC=1: the scaled-layer wording stays [{_ln[:1]}]")
os.environ.pop("MOE_CACHE_EXEC", None)
# F1 (critic e6b7fc42, ENGINE-1652 2.1): a build whose executor applies the scales (exec_scales=applied) runs the scaled layers: the note says so
with open(LIB, "wb") as f:
    f.write(b"\0moe-cache: active: expert_scales=packed2 exec_scales=applied\0")
mc._SCALE_PACK_CACHE.clear()
_ln = [n for n in run(INK, ["--ctx", "65536", "--no-floor"])[2] if "looped model:" in n]
check(len(_ln) == 1 and "the plugin's expert executor runs it" in _ln[0] and "leaves the expert layers" not in _ln[0],
      f"F1: packed2 + exec_scales=applied: the note says the executor runs it [{_ln[:1]}]")
v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"])
check(dict(plan.env).get("MOE_CACHE_EXEC") != "0" and not g, f"F1: exec_scales=applied: no executor guard [{dict(plan.env).get('MOE_CACHE_EXEC')}, {g}]")
with open(LIB, "wb") as f:
    f.write(b"\0moe-cache: active: expert_scales=packed2\0")
mc._SCALE_PACK_CACHE.clear()
v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"], {"MOE_CACHE_GPU_MIN_TOKENS": "32", "MOE_CACHE_EXEC": "1"})
check(not g and "MOE_CACHE_EXEC" not in dict(plan.env) or dict(plan.env).get("MOE_CACHE_EXEC") == "1", "S7: no warning either, the executor untouched")
os.environ.pop("MOE_CACHE_EXEC", None)
# E7: an older build marked only "expert_scales=packed" (packing, no executor gate) is not taken as fixed
with open(LIB, "wb") as f:
    f.write(b"\0moe-cache: active: expert_scales=packed\0")
mc._SCALE_PACK_CACHE.clear()
v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"])
check(v == "0" and dict(plan.env).get("MOE_CACHE_EXEC") == "0" and len(g) == 1, f"E7: an expert_scales=packed build keeps both guards [{v}, {g}]")
open(LIB, "w").close(); mc._SCALE_PACK_CACHE.clear()
for k in ("MOE_CACHE_GPU_MIN_TOKENS", "MOE_CACHE_GPU_PACK"):
    os.environ.pop(k, None)

# B1 / N3: every load_env( call in any bin/*.py file, any spelling (mc., _mc., m., self., machine., bare), goes through plugin_load_env
import glob as _glob  # noqa: E402
for path in sorted(_glob.glob(os.path.join(ROOT, "bin", "*.py"))):
    txt = open(path, encoding="utf-8").read()
    bad = []
    for m in re.finditer(r"(?<![\w])(?:[A-Za-z_][\w]*\.)*load_env\(", txt):
        line = txt[txt.rfind("\n", 0, m.start()) + 1: txt.find("\n", m.start())]
        if m.group(0).startswith("plugin_") or "plugin_load_env" in m.group(0):
            continue
        if re.match(r"\s*def load_env\(", line) or "def load_env(self" in line or "(machine.load_env if machine is not None else load_env)" in line:
            continue
        bad.append(line.strip()[:120])
    check(not bad, f"B1/N3: {os.path.basename(path)}: no load_env( call past plugin_load_env {bad}")

# B1: learn and diffusion get the guard
import moe_cache_subcmds as sub  # noqa: E402
_le = mc.load_env
mc.load_env = lambda ls, lib, method="auto": ([("LD_PRELOAD", lib), ("MOE_CACHE_PRELOAD", "1")], "preload")
said = []; _say = mc.say; mc.say = lambda m, *x, **k: said.append(m)
load, method = mc.plugin_load_env(LS, LIB, "auto", INK)
check(dict(load).get("MOE_CACHE_GPU_MIN_TOKENS") == "0" and dict(load).get("MOE_CACHE_EXEC") == "0" and len([s_ for s_ in said if s_.startswith(GUARD_PREFIXES)]) == 1,
      "plugin_load_env: a scaled model gets the block and the executor off, and the line")
os.environ["MOE_CACHE_GPU_MIN_TOKENS"] = "0"; said.clear()
load, method = mc.plugin_load_env(LS, LIB, "auto", INK)
check(dict(load).get("MOE_CACHE_EXEC") == "0" and len(said) == 1 and said[0].startswith(EXL), f"E1: plugin_load_env with your MIN_TOKENS=0: executor off, its line [{said}]")
os.environ.pop("MOE_CACHE_GPU_MIN_TOKENS", None)
os.environ["MOE_CACHE_EXEC"] = "1"; said.clear()
load, method = mc.plugin_load_env(LS, LIB, "auto", INK)
check("MOE_CACHE_EXEC" not in dict(load) and "MOE_CACHE_EXEC=0" not in (said[0] if said else "") and any("WARNING: your MOE_CACHE_EXEC=1" in x for x in said),
      f"plugin_load_env: a MOE_CACHE_EXEC of yours is kept, the line does not claim it off, E2 WARNING [{said}]")
os.environ.pop("MOE_CACHE_EXEC", None); said.clear()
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


# N1: the cost half of the line follows the real placement: Inkling's normal plugin launch puts expert layers on the CPU with an -ot and --n-cpu-moe 0
for M in (lpt.FakeMachine, VK):
    v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"], M=M)
    ot = mc.arg_after(plan.cmd, "-ot", "--override-tensor") or ""
    if "=CPU" in ot:
        check(len(g) == 1 and "are slower" in g[0] and "nothing is slower" not in g[0], f"{M.__name__} N1: experts on the CPU by -ot: the line says prompts are slower [{g}]")
    else:
        check(False, f"{M.__name__} N1: the synthetic Inkling plan should carry an -ot ...=CPU [{ot}]")
check(mc.cpu_side_experts("0", ["-ot", "blk\\.(0|1)\\.ffn_(up|down)_exps\\.weight=CPU"]) and not mc.cpu_side_experts("0", ["-ot", "blk\\.0\\.attn_q\\.weight=CPU"])
      and mc.cpu_side_experts("12", []) and mc.cpu_side_experts("0", ["--cpu-moe"]) and not mc.cpu_side_experts("0", []), "N1: cpu_side_experts reads --n-cpu-moe, --cpu-moe and expert -ot =CPU")

# N2: the variable is read as the plugin reads it: spaces = unset (guard on), +32 = 32 (your value, with the WARNING)
v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"], {"MOE_CACHE_GPU_MIN_TOKENS": "   "})
check(v == "0" and len(g) == 1 and "WARNING" not in g[0], f"N2: MOE_CACHE_GPU_MIN_TOKENS of spaces counts as unset: the guard applies [{v}, {g}]")
v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"], {"MOE_CACHE_GPU_MIN_TOKENS": "+32"})
check(len(g) == 2 and "WARNING" in g[1] and g[0].startswith(EXL), f"N2: +32 is your 32 (the plugin's strtol): it wins, with the WARNING [{g}]")
for k in ("MOE_CACHE_GPU_MIN_TOKENS",):
    os.environ.pop(k, None)

# N5: an unreadable tensor table: the guard on, and the line says the scales are unknown
_ets = mc.expert_scale_tensors
mc.expert_scale_tensors = lambda m: None
said = []; _say2 = mc.say; mc.say = lambda m, *x, **k: said.append(m)
_le2 = mc.load_env
mc.load_env = lambda ls, lib, method="auto": ([("LD_PRELOAD", lib)], "preload")
load, method = mc.plugin_load_env(LS, LIB, "auto", INK)
check(dict(load).get("MOE_CACHE_GPU_MIN_TOKENS") == "0" and len(said) == 1 and "could not be read" in said[0] and "unknown" in said[0],
      f"N5: unreadable table: guard on, the line says the scales are unknown [{said}]")
mc.expert_scale_tensors = _ets

# N6: diffusion_plan puts the line in its notes and says nothing
said.clear()
notes_ = []
load, method = mc.plugin_load_env(LS, LIB, "auto", INK, notes=notes_)
check(len(notes_) == 1 and "per-expert scales" in notes_[0] and not said, "N6: with notes=, the line goes into the notes, nothing is said")
_src2 = launcher_src.read_launcher_src() + "".join(open(os.path.join(ROOT, "bin", f_), encoding="utf-8").read() for f_ in ("moe_cache_subcmds.py",) if os.path.isfile(os.path.join(ROOT, "bin", f_)))
check("notes=notes" in _src2.split("def diffusion_plan(", 1)[1].split("\ndef ", 1)[0], "N6: diffusion_plan hands its notes to plugin_load_env")
# N7: check / doctor says the line (once: run_check reuses that load)
_chk = [l for l in _src2.splitlines() if 'plugin_load_env(lsp, lib, "auto", a.model' in l]
check(len(_chk) == 1 and "say_line=False" not in _chk[0], f"N7: check / doctor says the guard line [{_chk}]")

# D5a: your draft model (-md) with scaled experts brings the guard to a model without scales
mc.say = _say2; mc.load_env = _le2
v, g, notes, plan = run(PLAIN, ["--ctx", "8192", "--always-plugin", "--", "-md", INK])
check(v == "0" and len(g) == 1, f"D5a: a draft file with per-expert scales: the guard applies [{v}, {g}]")
check(len(mc.guard_models(PLAIN, ["-md", INK])) == 2 and mc.guard_models(PLAIN, ["-md", "/no/such.gguf"]) == [PLAIN], "D5a: guard_models: the model and an existing draft file")
mc.say = _say2; mc.load_env = _le2
# F2: MOE_CACHE_EXEC read as the plugin's flag_value reads it
check([mc.exec_value_on(x) for x in ("0", "00", "-1", "+0", " off ", "FALSE", "no", "1", "+2", "on", "yes", "x")] == [False] * 7 + [True] * 5, "F2: exec_value_on follows flag_value")
# E5: the looped-model note does not say the executor runs it when the guard turned it off
_lp = launcher_src.read_launcher_src()
_lp = _lp[_lp.index("def _loop_switch_plan("):]
_lp = _lp[:_lp.index("\ndef ")]
check('if getattr(a, "exec_guard", False):\n            who = "the plugin runs it (its CPU executor is off for this model)"' in _lp, "E5: the looped note follows the executor guard")
for k in ("MOE_CACHE_GPU_MIN_TOKENS", "MOE_CACHE_GPU_PACK"):
    os.environ.pop(k, None)
print("scale_guard_plan_test: " + ("all passed" if not fails else f"{fails} FAILED"))
sys.exit(1 if fails else 0)
