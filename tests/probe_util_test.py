#!/usr/bin/env python3
"""Tests for bin/moe_cache_probe_util.py:
- MULTIGPU-1120 desktop VRAM occupancy warning
- LAUNCHER-1618 server architecture / pre-tokenizer compatibility check & auto-switch
- Re-export parity in bin/moe_cache.py
Run: python3 tests/probe_util_test.py"""

import os
import struct
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc  # noqa: E402
import moe_cache_probe_util as pu  # noqa: E402

fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


# 1. Re-export parity
for sym in ("PROBE_CACHE_NAME", "PROBE_CACHE_KEEP", "PROBE_HELP_MIN_LEN", "help_cacheable", "FailedHelp",
            "server_ggml_dir", "VK_DEVICE_RE", "note_backend_line", "_selected_vk_devs",
            "nvidia_exit_crash_line", "nvidia_driver_version", "desktop_vram_warning",
            "server_missing_model_features"):
    check(getattr(mc, sym) is getattr(pu, sym), f"moe_cache re-exports {sym} from moe_cache_probe_util")

# 2. MULTIGPU-1120 desktop_vram_warning
check(pu.desktop_vram_warning("RTX 4060", 7800, 8188) is None, "desktop_vram_warning: 388 MiB used -> None")
check(pu.desktop_vram_warning("RTX 4060", 7421, 8188) is None, "desktop_vram_warning: 767 MiB used -> None")
w = pu.desktop_vram_warning("RX 9070 XT", 14200, 16304)
check(w is not None and "2.05 GiB" in w and "RX 9070 XT" in w and "iGPU" in w,
      f"desktop_vram_warning: 2104 MiB used -> actionable notice ({w})")
check(pu.desktop_vram_warning("RX 9070 XT", 0, 16304) is None, "desktop_vram_warning: 0 free -> None (handled elsewhere)")
check(pu.desktop_vram_warning("RX 9070 XT", 17000, 16304) is None, "desktop_vram_warning: free > total -> None")
check(pu.desktop_vram_warning("", 14000, 16304) is None, "desktop_vram_warning: empty name -> None")

# 3. LAUNCHER-1618 server_missing_model_features
def write_minimal_gguf(path, kvs):
    """Write a valid GGUF v3 header with string metadata entries."""
    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 0, len(kvs)))
        for k, v in kvs.items():
            kb, vb = k.encode("utf-8"), v.encode("utf-8")
            f.write(struct.pack("<Q", len(kb)) + kb)
            f.write(struct.pack("<I", 8))  # string
            f.write(struct.pack("<Q", len(vb)) + vb)


with tempfile.TemporaryDirectory(prefix="mc-probe-util-") as td:
    # Fake shell script llama-server -> returns None (never false-positive on test stubs)
    stub = os.path.join(td, "stub-server")
    open(stub, "w").write("#!/bin/sh\necho ok\n")
    os.chmod(stub, 0o755)
    check(pu.server_missing_model_features(stub, "qwen4exp", "qwen4") is None,
          "shell script stub -> None (never false-positive)")

    # Old compiled ELF + libllama.so: has llama, deepseek-r1-qwen2 (tail-merged qwen2!), qwen4exp, lacks qwen4
    old_dir = os.path.join(td, "old")
    os.makedirs(old_dir)
    old_ls = os.path.join(old_dir, "llama-server")
    old_lib = os.path.join(old_dir, "libllama.so.0")
    open(old_ls, "wb").write(b"\x7fELF" + b"\x00" * 64)
    open(old_lib, "wb").write(b"\x7fELF\x00llama\x00deepseek-r1-qwen2\x00qwen4exp\x00")

    # New compiled ELF + libllama.so: has qwen4exp AND qwen4
    new_dir = os.path.join(td, "new")
    os.makedirs(new_dir)
    new_ls = os.path.join(new_dir, "llama-server")
    new_lib = os.path.join(new_dir, "libllama.so.1.2.0")
    open(new_ls, "wb").write(b"\x7fELF" + b"\x00" * 64)
    open(new_lib, "wb").write(b"\x7fELF\x00llama\x00deepseek-r1-qwen2\x00qwen4exp\x00qwen4\x00")

    # Packed/obfuscated binary without "llama\0" anchor -> None
    pack_dir = os.path.join(td, "packed")
    os.makedirs(pack_dir)
    pack_ls = os.path.join(pack_dir, "llama-server")
    pack_lib = os.path.join(pack_dir, "libllama.so")
    open(pack_ls, "wb").write(b"\x7fELF" + b"\x00" * 64)
    open(pack_lib, "wb").write(b"\x7fELF\x00UPX!compressed\x00")

    check(pu.server_missing_model_features(old_ls, "qwen4exp", "qwen2") == [],
          "tail-merged qwen2 inside deepseek-r1-qwen2 -> supported ([])")
    check(pu.server_missing_model_features(old_ls, "qwen4exp", "qwen4") == ["pre-tokenizer 'qwen4'"],
          "old libllama missing qwen4 pre-tokenizer -> reported")
    check(pu.server_missing_model_features(old_ls, "futurearch", "qwen4") == ["architecture 'futurearch'", "pre-tokenizer 'qwen4'"],
          "old libllama missing both arch and pretok -> both reported")
    check(pu.server_missing_model_features(old_ls, "qwen4exp", "default") == [],
          "'default' pre-tokenizer ignored -> supported ([])")
    check(pu.server_missing_model_features(new_ls, "qwen4exp", "qwen4") == [],
          "new libllama with qwen4exp + qwen4 -> supported ([])")
    check(pu.server_missing_model_features(pack_ls, "qwen4exp", "qwen4") is None,
          "binary without llama anchor -> None (no false positive)")

    original = open(old_lib, "rb").read()
    with open(old_lib, "wb") as f:
        f.write(original.ljust(256 * 1024 - 2, b"\0") + b"qwen4\0")
    check(pu.server_missing_model_features(old_ls, "qwen4exp", "qwen4") == [],
          "a library-only upgrade invalidates the result and a marker may cross a read boundary")
    open(old_lib, "wb").write(original)

    # 4. model_compat_stage auto-switch (auto-found old PATH server -> switches to compatible candidate)
    gguf = os.path.join(td, "qwen4-test.gguf")
    write_minimal_gguf(gguf, {"general.architecture": "qwen4exp", "tokenizer.ggml.pre": "qwen4"})

    notes = []
    orig_say, orig_cands, orig_apis, orig_ls_api, orig_ls_build = (
        mc.say, mc.llama_candidates, mc.shipped_apis, mc.ls_api, mc.ls_build
    )
    orig_LS = dict(mc._LS)
    try:
        mc.say = lambda msg, err=False: notes.append((err, msg))
        mc.llama_candidates = lambda: [old_ls, new_ls]
        mc.shipped_apis = lambda: {"4"}
        mc.ls_api = lambda p: "4"
        mc.ls_build = lambda p, **kw: 13565 if p == new_ls else None
        mc._LS.clear()
        mc._LS.update({"path": old_ls, "source": "PATH", "done": True})

        a = types.SimpleNamespace(llama_server=old_ls)
        picked = mc.model_compat_stage(a, old_ls, gguf, argv=[gguf])
        check(picked == new_ls and a.llama_server == new_ls,
              f"model_compat_stage: auto-found old server switches to compatible candidate ({picked})")
        check(any("pre-tokenizer 'qwen4'" in m and new_ls in m for _, m in notes),
              f"model_compat_stage: explains the switch ({notes})")

        # Explicit --llama-server is NOT overridden, prints WARNING to stderr
        notes.clear()
        a2 = types.SimpleNamespace(llama_server=old_ls)
        picked2 = mc.model_compat_stage(a2, old_ls, gguf, argv=[gguf, "--llama-server", old_ls])
        check(picked2 == old_ls and a2.llama_server == old_ls,
              "model_compat_stage: explicit --llama-server is respected (not overridden)")
        check(any(err and "WARNING:" in m and "pre-tokenizer 'qwen4'" in m for err, m in notes),
              f"model_compat_stage: explicit old server emits stderr WARNING ({notes})")

        # Auto-found old server with NO compatible candidate -> keeps old_ls, emits WARNING
        notes.clear()
        mc.llama_candidates = lambda: [old_ls]
        a3 = types.SimpleNamespace(llama_server=old_ls)
        picked3 = mc.model_compat_stage(a3, old_ls, gguf, argv=[gguf])
        check(picked3 == old_ls and any(err and "WARNING:" in m for err, m in notes),
              "model_compat_stage: no compatible candidate emits stderr WARNING")
    finally:
        mc.say, mc.llama_candidates, mc.shipped_apis, mc.ls_api, mc.ls_build = (
            orig_say, orig_cands, orig_apis, orig_ls_api, orig_ls_build
        )
        mc._LS.clear()
        mc._LS.update(orig_LS)

print("FAILED: " + "; ".join(fails) if fails else "probe_util_test: all passed")
sys.exit(1 if fails else 0)
