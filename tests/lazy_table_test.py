#!/usr/bin/env python3
"""LAUNCHER-1010: a big sparse embedding table (Flash-Next's 28.8 GB per_layer_token_embd n-gram table) is never read into RAM at start. Model-free.
   python3 tests/lazy_table_test.py
llama.cpp b13565 reads such a table lazily (above 4 GiB in --lazy-mode auto) and leaves it out of its whole-file prefetch, with or without patch 0097
(src/llama-mmap.cpp: WILLNEED / PrefetchVirtualMemory cover only the other ranges, no MAP_POPULATE). Lazy reads are off only with --lazy-mode off, or with a
load that has no mmap (none, mlock, auto) when the GPU is integrated (no mmap support). The launcher keeps mmap where its own rule would pick none there, and
says so; a user's choice is kept with a note. Pure rules + the launcher path on fake machines (sparse GGUF headers, nothing downloaded)."""
import os, struct, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests"))
import launch_plan_test as lp         # noqa: E402
import moe_cache as mc                # noqa: E402
import sparsefile                     # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

T = 28_800_138_240          # Flash-Next Q2_0 shard 2: per_layer_token_embd.weight, IQ4_NL [160, 320001536]

# --- the pure rule ---
check(mc.lazy_table_plan(0, "none", True, True, None) == (None, None), "no table: nothing to do, no line")
new, line = mc.lazy_table_plan(T, "mmap", False, True, None)
check(new is None and "stays in the file" in line and "28.8 GB" in line, "mmap (the launcher's default): lazy, one line naming the size")
new, line = mc.lazy_table_plan(T, "none", True, False, None)
check(new is None and "stays in the file" in line, "--load-mode none on a discrete GPU: llama.cpp still maps the table lazily, nothing changed")
new, line = mc.lazy_table_plan(T, "none", True, True, None)
check(new == "mmap" and "kept" in line, "the launcher's own none on an integrated GPU: back to mmap, and it says why")
new, line = mc.lazy_table_plan(T, "none", False, True, None)
check(new is None and line.startswith("moe-cache: note:") and "read into RAM" in line, "your own --load-mode none on an integrated GPU: kept, with a note")
new, line = mc.lazy_table_plan(T, "auto", False, True, None)
check(new is None and "read into RAM" in line, "--load-mode auto on an integrated GPU (llama.cpp drops mmap there): a note")
new, line = mc.lazy_table_plan(T, "mmap", False, False, "off")
check(new is None and "--lazy-mode off" in line, "your --lazy-mode off: a note that the table is read into RAM")

# --- the header reader and the launcher path ---
with tempfile.TemporaryDirectory() as tmp:
    d = os.path.join(tmp, "m"); os.makedirs(d)
    a1 = os.path.join(d, "fn-00001-of-00002.gguf")
    lp.make_synthetic_model(a1)
    # shard 2: only the table (F32 [160, rows] so the size is exact from the header: 160 * rows * 4 bytes)
    rows = 45_000_000                               # 160 * 45e6 * 4 = 28.8 GB
    def string(x):
        b = x.encode(); return struct.pack("<Q", len(b)) + b
    kv = [("general.architecture", 8, string("qwen35moe"))]
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kv))
    for k, t, v in kv:
        head += string(k) + struct.pack("<I", t) + v
    head += string("per_layer_token_embd.weight") + struct.pack("<I", 2) + struct.pack("<QQ", 160, rows) + struct.pack("<IQ", 0, 0)
    head += b"\0" * ((-len(head)) % 32)
    a2 = os.path.join(d, "fn-00002-of-00002.gguf")
    with open(a2, "wb") as f:
        f.write(head); sparsefile.truncate(f, len(head) + 160 * rows * 4)
    got = mc.lazy_table_bytes(a1)
    check(got == 160 * rows * 4, f"lazy_table_bytes reads the table from the other shard ({got} bytes)")
    plain = os.path.join(tmp, "plain.gguf"); lp.make_synthetic_model(plain)
    check(mc.lazy_table_bytes(plain) == 0, "a model with no table: 0")

    r = lp.run_case("linux", ["--ram", "24"], [], a1, tmp)
    check("per-layer embedding table stays in the file" in r["stdout"], "launcher, split model with the table: the start line says the table stays in the file")
    check(" --lazy-mode" not in r["stdout"], "the launcher passes no --lazy-mode of its own (llama.cpp's auto is the lazy one)")
    r = lp.run_case("linux", ["--ram", "24"], [], plain, tmp)
    check("per-layer embedding table" not in r["stdout"], "a model with no table: no line (the goldens are unchanged)")

    # the launcher path on an integrated GPU, and the user's own none
    said = []
    real_say = mc.say
    mc.say = lambda m, err=False: said.append(m)
    try:
        class M:
            def __init__(self, listing): self.listing = listing
            def list_devices(self, ls): return self.listing
        igpu = "Available devices:\n  Vulkan0: AMD Radeon(TM) 8060S Graphics (RADV STRIX_HALO) (98304 MiB, 96000 MiB free)\n"
        card = "Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (RADV GFX1201) (16304 MiB, 15000 MiB free)\n"
        cmd = ["llama-server", "-m", a1, "--load-mode", "none"]
        mc.lazy_table_stage(cmd, [], a1, M(igpu), "llama-server", by_rule=True)
        check(cmd[cmd.index("--load-mode") + 1] == "mmap" and any("kept" in s for s in said), "the launcher's none on an integrated GPU (Strix Halo): mmap again, one line")
        said.clear(); cmd = ["llama-server", "-m", a1, "--load-mode", "none"]
        mc.lazy_table_stage(cmd, [], a1, M(card), "llama-server", by_rule=True)
        check(cmd[cmd.index("--load-mode") + 1] == "none", "the launcher's none on a discrete card: unchanged (the table is lazy there anyway)")
        said.clear(); cmd = ["llama-server", "-m", a1, "--load-mode", "mmap"]
        mc.lazy_table_stage(cmd, ["--load-mode", "none"], a1, M(igpu), "llama-server", by_rule=False)
        check(cmd[cmd.index("--load-mode") + 1] == "mmap" and any(s.startswith("moe-cache: note:") for s in said), "your -- --load-mode none on an integrated GPU: yours stays (it comes last), a note")
    finally:
        mc.say = real_say

print("FAILED: " + "; ".join(fails) if fails else "all ok")
sys.exit(1 if fails else 0)
