#!/usr/bin/env python3
"""Launcher bug batch 2026-12-13 (R22): one section per ledger row, model-free (fake runners, temp folders).
   python3 tests/launcher_fixes_1213_test.py"""
import contextlib, io, os, sys, tempfile, types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402

TMP = tempfile.mkdtemp(prefix="moe-fixes1213-")
mc.CACHE_DIR = os.path.join(TMP, "cache")
bad = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        bad.append(what)
def quiet(fn, *a, **k):
    o, e = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(o), contextlib.redirect_stderr(e):
        r = fn(*a, **k)
    return r, o.getvalue() + e.getvalue()

# ---- LAUNCHER-1471: a --list-devices probe that crashes at exit after listing its devices ----
DEVS = "Available devices:\n  Vulkan0: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, 7001 MiB free)\n"
def fake_run(rc, text=DEVS):
    return lambda cmd, **kw: types.SimpleNamespace(returncode=rc, stdout=text, stderr="")
saved = mc.subprocess.run
try:
    mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_CRASH_SHOWN.clear()
    mc.subprocess.run = fake_run(-11)
    t, out = quiet(mc.list_devices, "/x/llama-server")
    check("Vulkan0" in t and "crashed while exiting (signal 11)" in out and "list is complete and is used" in out, "1471: a probe killed by SIGSEGV after the list: the list is used and one line says why")
    mc._LIST_DEVICES_CACHE.clear()
    t, out = quiet(mc.list_devices, "/x/llama-server")
    check("crashed while exiting" not in out, "1471: the line is printed once per llama-server, not at every stage")
    for rc in (0, 1):
        mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_CRASH_SHOWN.clear(); mc.subprocess.run = fake_run(rc)
        t, out = quiet(mc.list_devices, "/x/ls")
        check("crashed" not in out, f"1471: exit code {rc} is not a crash")
    mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_CRASH_SHOWN.clear(); mc.subprocess.run = fake_run(3221225477)
    t, out = quiet(mc.list_devices, "/x/ls")
    check("exit code 3221225477" in out, "1471: a Windows access violation code is named")
    mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_CRASH_SHOWN.clear(); mc.subprocess.run = fake_run(-11, "ggml_vulkan: no devices\n")
    t, out = quiet(mc.list_devices, "/x/ls")
    check("crashed" not in out, "1471: a crash with no device line printed is a different problem: no claim that the list is complete")
finally:
    mc.subprocess.run = saved

print("FAIL" if bad else "ok")
sys.exit(1 if bad else 0)
