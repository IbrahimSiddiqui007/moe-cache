#!/usr/bin/env python3
"""LAUNCHER-1650 fix 1 (rule 8): the launcher keeps host RAM free for llama-server's context checkpoints before the expert cache is sized.
PC 030 (2026-12-23, Inkling-2-Mini UD-IQ4_XS, 8k, --ram 12, agent mode, 8 checkpoints): each checkpoint grew to 163.670 MiB inside the same memory limit
as the expert cache, whose budget fell 9.36 -> 7.61 GiB with no word. A header-only GGUF with Inkling-2-Mini's attention keys; standard library only.
   python3 tests/ckpt_reserve_test.py"""
import contextlib, io, os, struct, sys, tempfile, types
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import moe_cache as mc
import gguf_plan

fails = []
def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)

def string(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b

def u32(v): return 4, struct.pack("<I", v)
def arr_u32(xs): return 9, struct.pack("<IQ", 4, len(xs)) + b"".join(struct.pack("<I", x) for x in xs)
def arr_bool(xs): return 9, struct.pack("<IQ", 7, len(xs)) + b"".join(struct.pack("<B", 1 if x else 0) for x in xs)

def write_header(path, arch, keys):
    kv = [("general.architecture", 8, string(arch))] + [(f"{arch}.{k}", t, v) for k, (t, v) in keys.items()]
    head = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv))
    for k, t, v in kv:
        head += string(k) + struct.pack("<I", t) + v
    with open(path, "wb") as f:
        f.write(head + b"\0" * ((-len(head)) % 32))

PAT = [i % 6 != 5 for i in range(24)]          # Inkling-2-Mini: every 6th layer full, the rest a 1024-token window
INKLING = {"block_count": u32(24), "embedding_length": u32(2304), "attention.head_count": arr_u32([24] * 24), "attention.head_count_kv": arr_u32([8] * 24),
           "attention.key_length": u32(128), "attention.value_length": u32(128), "attention.key_length_swa": u32(128), "attention.value_length_swa": u32(128),
           "attention.sliding_window": u32(1024), "attention.sliding_window_pattern": arr_bool(PAT), "loop.start": u32(6), "loop.end": u32(18), "loop.count": u32(3),
           "shortconv.l_cache": u32(4), "expert_count": u32(128), "expert_used_count": u32(8)}
FULL = {"block_count": u32(28), "embedding_length": u32(2048), "attention.head_count": u32(16), "attention.head_count_kv": u32(8), "attention.key_length": u32(128),
        "attention.value_length": u32(128)}

with tempfile.TemporaryDirectory() as tmp:
    ink = os.path.join(tmp, "inkling.gguf"); write_header(ink, "inkling2_loop", INKLING)
    full = os.path.join(tmp, "full.gguf"); write_header(full, "qwen3", FULL)
    MiB = 2 ** 20
    # one checkpoint's size against PC 030's log lines ('erasing old context checkpoint ... size = ...')
    for tokens, pc in ((30, 8.346), (522, 85.227), (1202, 163.670), (None, 163.670)):
        v = (gguf_plan.ckpt_bytes(ink, tokens=tokens) or 0.0) / MiB      # None (a layout not modelled) fails the size check below, not with a TypeError
        check(abs(v - pc) <= max(0.2, pc * 0.02), f"one Inkling checkpoint at {tokens or 'a long conversation (window full)'} tokens: {v:.1f} MiB (PC 030: {pc} MiB)")
    check(gguf_plan.ckpt_bytes(full) == 0.0, "a model with no window layers and no recurrent state: 0 (the server makes no checkpoints)")
    q8 = gguf_plan.ckpt_bytes(ink, kv_q8=True) / MiB
    check(q8 < 100, f"q8_0 KV makes the checkpoint smaller ({q8:.1f} MiB)")

    # the reserve: 8 checkpoints in agent mode (the launcher's --ctx-checkpoints 8), llama-server's default 32 otherwise
    r8 = mc.ckpt_reserve_mib(ink, 8192, False, ["--ctx-checkpoints", "8"])
    check(r8 is not None and r8[1] == 8 and 1300 <= r8[0] <= 1320, f"8 checkpoints at 8k: {r8 and r8[0]} MiB (8 x 163.8)")
    r32 = mc.ckpt_reserve_mib(ink, 8192, False, [])
    check(r32 is not None and r32[1] == mc.CKPT_DEFAULT and r32[0] >= 4 * 1300, f"no --ctx-checkpoints: llama-server's default {mc.CKPT_DEFAULT} ({r32 and r32[0]} MiB)")
    r_short = mc.ckpt_reserve_mib(ink, 512, False, ["--ctx-checkpoints", "8"])
    check(r_short is not None and r_short[0] < r8[0], f"a 512-token context: each checkpoint holds at most 512 cells ({r_short and r_short[0]} MiB)")
    check(mc.ckpt_reserve_mib(ink, 8192, False, ["--ctx-checkpoints", "0"]) is None, "--ctx-checkpoints 0: nothing kept")
    check(mc.ckpt_reserve_mib(full, 8192, False, []) is None, "a full-attention model: nothing kept")

    # what the plugin is told (MOE_CACHE_HOST_RESERVE_MIB): the prompt cache plus the larger of the agent's 1 GiB and the checkpoints
    check(mc.host_reserve_mib("0", True, 1311) == 1311, "agent, PC 030: 1311 MiB (was 1024, under the 1.28 GiB the checkpoints reached)")
    check(mc.host_reserve_mib("0", True, 503) == 1024, "agent, checkpoints under 1 GiB (Qwen3.6-35B-A3B: 8 x 62.8): the 1 GiB stays")
    check(mc.host_reserve_mib("2048", False, 2010) == 4058, "no agent: the prompt cache plus the checkpoints")
    check(mc.host_reserve_mib("2048", False) == 2048, "no checkpoint size known: as before")

    # the stage: the line and the environment, plugin runs only
    def stage(stock, agent=True, extra=("--cache-ram", "0", "--ctx-checkpoints", "8"), off=False):
        a = types.SimpleNamespace(agent=agent, ram=None, no_ckpt_reserve=off)
        env, ex = [], list(extra)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            mc.prompt_cache_stage(a, ex, env, "llama-server", None, False, True, state_parts=None, ctx=8192,
                                  ckpt=mc.ckpt_reserve_mib(ink, 8192, False, ex), stock=stock)
        return dict(env), out.getvalue()
    env, said = stage(False)
    check(env.get("MOE_CACHE_HOST_RESERVE_MIB") == str(r8[0]), f"plugin: NJAE_HOST_RESERVE_MIB={env.get('MOE_CACHE_HOST_RESERVE_MIB')} (the checkpoints)")
    check("context checkpoints: up to 8 per conversation" in said and "kept free for them before the expert cache is sized" in said, "plugin: the start line says the reservation")
    env, said = stage(True)
    check("context checkpoints: up to" not in said, "stock: no reservation line (no expert cache)")
    env, said = stage(False, agent=False, extra=("--ctx-checkpoints", "8"))
    check(env.get("MOE_CACHE_HOST_RESERVE_MIB") in (None, "0") and "context checkpoints: up to" not in said,
          "no agent: no checkpoint reserve (agent mode only, main 12-23 after critic d76e9601 N1: outside it the reserve is the owner's default change)")

    # LAUNCHER-1650 (rule 6): the reserve's own off flag puts agent mode back to its old 1 GiB and says so at start
    env, said = stage(False, off=True)
    check(env.get("MOE_CACHE_HOST_RESERVE_MIB") == "1024", f"--no-ckpt-reserve, agent: the old 1 GiB (NJAE_HOST_RESERVE_MIB={env.get('MOE_CACHE_HOST_RESERVE_MIB')})")
    check("no host RAM kept free for them (--no-ckpt-reserve)" in said and "kept free for them before" not in said, "--no-ckpt-reserve: its own start line, no reservation line")
    env, said = stage(True, off=True)
    check("--no-ckpt-reserve" not in said, "--no-ckpt-reserve with stock: no line (nothing to turn off)")
    import subprocess
    h = subprocess.run([sys.executable, mc.__file__, "server", "--help"], capture_output=True, text=True, timeout=60)
    check("--no-ckpt-reserve" in (h.stdout + h.stderr), "--no-ckpt-reserve has a help line (server --help)")

print("ckpt reserve: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
