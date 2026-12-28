#!/usr/bin/env python3
"""LAUNCHER-1236: a MoE model that nearly fits the GPU gets at least stock llama-server's plan.

PC evidence (RX 9070 XT 16 GB, Qwen3.6-35B-A3B UD-IQ3_XXS, 64k, 6-turn replay, b12207, apps closed, n=1 per arm = forecast): stock --n-cpu-moe 3 / -ub 2048 / f16 KV decoded
98.2 tok/s and read prompts at 2603 tok/s; the launcher's plugin plan (--n-cpu-moe 6, -ub 4096, q8_0 KV) 92.5 / 1859. Two causes, both fixed: (1) for a model that fits in RAM
the plugin ran and kept room for its long-prompt GPU block (3 more expert layers on the CPU on that card); (2) the long-prompt mode (-ub 4096 + q8_0 KV) was on by default
although it was measured only on a model far bigger than RAM (Flash-Next). Model-free: a header twin (sparse file), fake machines, dry-runs only. Linux / macOS only (sparse file)."""
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(HERE, "tests"), os.path.join(HERE, "planner"), os.path.join(HERE, "bin")]
import launch_plan_test as lp   # noqa: E402
from twin35b import make_twin   # noqa: E402

fails = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        fails.append(msg)


if os.name == "nt":
    print("nearly-fits checks: the header twin is a 13 GB sparse file; these checks run on Linux and macOS only")
    sys.exit(0)

with tempfile.TemporaryDirectory() as tmp:
    twin = os.path.join(tmp, "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf")
    make_twin(twin)

    def plan(machine, opts, ctx=65536):
        r = lp.run_case(machine, ["--ctx", str(ctx)] + opts, [], twin, tmp)
        out = r["stdout"] + r["stderr"]
        cmd = next((ln for ln in out.splitlines() if "llama-server -m" in ln), "")
        g = lambda f: (cmd.split(f, 1)[1].split()[0] if f in cmd else None)     # noqa: E731
        return dict(ncmoe=g("--n-cpu-moe "), ub=g("-ub "), ctk=g("-ctk "), plugin="LD_PRELOAD" in cmd or "MOE_CACHE_GGUF" in cmd, out=out, cmd=cmd)

    def floor_room(p):
        """LAUNCHER-1728 fix 1: (our CPU layers, llama.cpp's, the block's room in layers) from the floor line; the plan may keep the block's room on top of llama.cpp's
        placement, never more, and the floor line then names it."""
        m = re.search(r"floor: .*?layers (\d+) vs (\d+) on the CPU", p["out"])
        r = re.search(r"the long-prompt block's room \((\d+) layers", p["out"])
        return (int(m.group(1)), int(m.group(2)), int(r.group(1)) if r else 0) if m else (None, None, 0)

    def at_floor(p):
        n_o, n_s, room = floor_room(p)
        return n_o is not None and p["ncmoe"] is not None and int(p["ncmoe"]) == n_o and n_s <= n_o <= n_s + room and (n_o == n_s or room > 0)

    # the PC: 16 GB RX 9070 XT, apps closed (about 15 GiB free); Windows fake machine with --vram
    p = plan("win", ["--vram", "15"])
    check(floor_room(p)[1] == 3 and at_floor(p) and p["ub"] == "2048" and p["ctk"] is None and p["plugin"] and "nearly fits the GPU" in p["out"] and "llama.cpp's placement" in p["out"],
          f"PC card, 35B at 64k: llama.cpp's placement plus at most the long-prompt block's room, plugin running (LAUNCHER-1646 floor, LAUNCHER-1728 fix 1/1a; --n-cpu-moe {p['ncmoe']}, floor {floor_room(p)}, -ub {p['ub']}, KV {p['ctk'] or 'f16'}, plugin {p['plugin']}; stock ran 3 / 2048 / f16)")
    p = plan("win", ["--vram", "15", "--no-floor"])
    check(p["ncmoe"] == "3" and p["ub"] == "2048" and not p["plugin"] and "plain llama-server runs it" in p["out"], f"--no-floor: the old rule, plain llama-server (plugin {p['plugin']})")
    p = plan("linux", ["--vram", "15"])
    check(floor_room(p)[1] == 3 and at_floor(p) and p["ub"] == "2048" and p["ctk"] is None and p["plugin"],
          f"the same on Linux: llama.cpp's 3 CPU layers plus at most the long-prompt block's room (--n-cpu-moe {p['ncmoe']}, floor {floor_room(p)}, -ub {p['ub']}, KV {p['ctk'] or 'f16'})")
    nf = next((ln for ln in p["out"].splitlines() if "nearly fits the GPU" in ln), "")
    check("plus at most the layers its long-prompt block's room costs" in nf and "keeps every GPU layer plain llama.cpp keeps" not in nf,
          "LAUNCHER-1728 fix 1: the nearly-fits line says the plugin may keep its block's room, not that it keeps every GPU layer llama.cpp keeps")
    def off(c=None):
        os.environ["MOE_CACHE_FLOOR_KEEPS_BLOCK"] = "0"
    r = lp.run_case("linux", ["--ctx", "65536", "--vram", "15"], [], twin, tmp, call=off)
    out = r["stdout"] + r["stderr"]
    nf0 = next((ln for ln in out.splitlines() if "nearly fits the GPU" in ln), "")
    n0 = re.search(r"--n-cpu-moe (\d+)", next((ln for ln in out.splitlines() if "llama-server -m" in ln), ""))
    check("keeps every GPU layer plain llama.cpp keeps" in nf0 and n0 is not None and n0.group(1) == "3",
          f"MOE_CACHE_FLOOR_KEEPS_BLOCK=0: llama.cpp's placement (--n-cpu-moe {n0.group(1) if n0 else None}) and the old nearly-fits line")
    p = plan("linux", ["--vram", "14"])
    check(p["ub"] == "2048" and p["ctk"] is None and p["plugin"] and floor_room(p)[1] is not None and floor_room(p)[1] <= 7 and at_floor(p),
          f"--vram 14 (the brief's laptop check): llama.cpp's placement (7 or fewer) plus at most the block's room, plugin, --n-cpu-moe {p['ncmoe']}, floor {floor_room(p)}, -ub {p['ub']}, KV {p['ctk'] or 'f16'}")
    p = plan("linux", ["--vram", "15", "--always-plugin"])
    check(p["plugin"] and "nearly fits the GPU" not in p["out"],
          f"--always-plugin keeps the plugin (--n-cpu-moe {p['ncmoe']}, -ub {p['ub']}, KV {p['ctk'] or 'f16'})")
    p = plan("linux", ["--vram", "15", "--long-prompt", "--always-plugin"])
    check(p["ub"] == "4096" and p["ctk"] is None, f"--long-prompt asked for still gives -ub 4096, with the f16 KV cache since LAUNCHER-1354 (-ub {p['ub']}, KV {p['ctk']})")
    # a model far over the card (8 GiB): the plugin rule is unchanged (10 of 40 layers fit the GPU either way: within the executor's best measured gain)
    p = plan("linux", ["--vram", "8"])
    check(p["plugin"] and "nearly fits the GPU" not in p["out"], f"8 GiB card: the plugin still runs (--n-cpu-moe {p['ncmoe']} of 40 on the CPU)")
    p = plan("linux", ["--vram", "8"], ctx=32768)
    check(p["plugin"] and p["ub"] == "2048" and p["ctk"] is None,
          f"8 GiB card at 32k, model fits in RAM: no long-prompt default (-ub {p['ub']}, KV {p['ctk'] or 'f16'}, --n-cpu-moe {p['ncmoe']}; was 40 / 4096 / q8_0)")

print("nearly-fits checks: " + (f"{len(fails)} failed" if fails else "all passed"))
sys.exit(1 if fails else 0)
