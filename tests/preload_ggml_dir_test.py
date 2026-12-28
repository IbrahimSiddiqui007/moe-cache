#!/usr/bin/env python3
"""preload_ggml_dir_test: LD_PRELOAD loads put the directory of the server's own libggml-base first on LD_LIBRARY_PATH, so the plugin's libggml-base resolves to the
server's copy, not /usr/lib's (two ggml versions in one process: SIGSEGV exit 139 with a distro llama-server in /usr/lib/llama.cpp-cuda, 2026-11-23). Fake ldd output, no model.
ENGINE-1863 round 3: exit_preload puts libmoe-cache-exit.so on LD_PRELOAD in both load modes (fake files, explicit environ dicts: no driver, no machine state)."""
import os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
FAILS = []


def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c:
        FAILS.append(w)


with tempfile.TemporaryDirectory() as t:
    real = os.path.join(t, "libggml-base.so.0.25.1")
    open(real, "w").close()
    link = os.path.join(t, "libggml-base.so.0")
    os.symlink(real, link)
    ldd = f"\tlibggml.so.0 => {t}/libggml.so.0 (0x1)\n\tlibggml-base.so.0 => {link} (0x2)\n\tlibc.so.6 => /usr/lib/libc.so.6 (0x3)\n"
    check(mc.server_ggml_dir(ldd) == os.path.realpath(t), "directory of the server's libggml-base (symlink resolved)")
    check(mc.server_ggml_dir("\tlibc.so.6 => /usr/lib/libc.so.6 (0x3)\n") is None, "no libggml-base in ldd: None")
    check(mc.server_ggml_dir("\tlibggml-base.so.0 => not found\n") is None, "'not found' gives None")
    if not mc.WINDOWS:
        mc.ldd = lambda p: ldd
        mc.which = lambda p: p
        old = os.environ.pop("LD_LIBRARY_PATH", None)
        env, method = mc.load_env("llama-server", "/x/lib.so", "preload")
        d = dict(env)
        check(method == "preload" and d.get("LD_PRELOAD") == "/x/lib.so", "preload keeps LD_PRELOAD")
        check(d.get("LD_LIBRARY_PATH") == os.path.realpath(t), "LD_LIBRARY_PATH = server's ggml dir")
        os.environ["LD_LIBRARY_PATH"] = "/opt/a"
        d = dict(mc.load_env("llama-server", "/x/lib.so", "preload")[0])
        check(d.get("LD_LIBRARY_PATH") == os.path.realpath(t) + ":/opt/a", "user's LD_LIBRARY_PATH kept after it")
        mc.ldd = lambda p: "\tlibggml-base.so.0 => /usr/lib/libggml-base.so.0 (0x2)\n"
        d = dict(mc.load_env("llama-server", "/x/lib.so", "preload")[0])
        check("LD_LIBRARY_PATH" not in d or "/usr/lib" not in d["LD_LIBRARY_PATH"].split(":")[:1], "server ggml in a system dir: no LD_LIBRARY_PATH added")
        if old is None:
            os.environ.pop("LD_LIBRARY_PATH", None)
        else:
            os.environ["LD_LIBRARY_PATH"] = old
    # ENGINE-1863 round 3: the exit library (the __libc_start_main wrapper) on LD_PRELOAD, in both load modes
    plug = os.path.join(t, "libggml-moe-cache.so")
    open(plug, "w").close()
    ex = os.path.join(t, "libmoe-cache-exit.so")
    open(ex, "w").close()
    on = {"nvidia": True, "windows": False}
    l1, line1 = mc.exit_preload([("GGML_BACKEND_PATH", plug)], plug, environ={}, **on)
    d1 = dict(l1)
    check(line1 is None and d1.get("LD_PRELOAD") == ex and d1.get("GGML_BACKEND_PATH") == plug, "path mode: LD_PRELOAD = the exit library, GGML_BACKEND_PATH kept")
    l2, line2 = mc.exit_preload([("LD_PRELOAD", plug), ("MOE_CACHE_PRELOAD", "1")], plug, environ={}, **on)
    d2 = dict(l2)
    check(line2 is None and d2.get("LD_PRELOAD") == plug + ":" + ex and d2.get("MOE_CACHE_PRELOAD") == "1" and [k for k, _ in l2] == ["LD_PRELOAD", "MOE_CACHE_PRELOAD"],
          "preload mode: plugin first, then the exit library; the other pairs keep their order")
    # your own LD_PRELOAD is kept, not replaced, and ours comes last
    l3, _ = mc.exit_preload([("GGML_BACKEND_PATH", plug)], plug, environ={"LD_PRELOAD": "/opt/u.so"}, **on)
    check(dict(l3).get("LD_PRELOAD") == "/opt/u.so:" + ex, "path mode: your LD_PRELOAD kept, the exit library last")
    l4, _ = mc.exit_preload([("LD_PRELOAD", plug), ("MOE_CACHE_PRELOAD", "1")], plug, environ={"LD_PRELOAD": "/opt/u.so"}, **on)
    check(dict(l4).get("LD_PRELOAD") == plug + ":/opt/u.so:" + ex, "preload mode: plugin, your LD_PRELOAD, the exit library")
    # the off switches: nothing changes, no line
    base = [("LD_PRELOAD", plug), ("MOE_CACHE_PRELOAD", "1")]
    for name, kw, env in (("--exact", {"exact": True}, {}), ("MOE_CACHE_FAST_EXIT=0", {}, {"MOE_CACHE_FAST_EXIT": "0"}), ("MOE_CACHE_FAST_EXIT=no", {}, {"MOE_CACHE_FAST_EXIT": "no"}),
                          ("no NVIDIA driver", {"nvidia": False}, {}), ("Windows", {"windows": True}, {})):
        out, line = mc.exit_preload(base, plug, environ=env, **{"nvidia": True, "windows": False, **kw})
        check(out == base and line is None, f"{name}: load unchanged, no line")
    # critic de6b9feb N1: your LD_PRELOAD is kept in preload mode on every machine, also with no driver (no exit library then)
    l6, line6 = mc.exit_preload([("LD_PRELOAD", plug), ("MOE_CACHE_PRELOAD", "1")], plug, environ={"LD_PRELOAD": "/opt/u.so"}, nvidia=False, windows=False)
    check(line6 is None and dict(l6).get("LD_PRELOAD") == plug + ":/opt/u.so", "preload mode, no NVIDIA driver: plugin, then your LD_PRELOAD (no exit library)")
    l7, _ = mc.exit_preload([("GGML_BACKEND_PATH", plug)], plug, environ={"LD_PRELOAD": "/opt/u.so"}, nvidia=False, windows=False)
    check(l7 == [("GGML_BACKEND_PATH", plug)], "path mode, no NVIDIA driver: nothing added (your LD_PRELOAD is inherited as it is)")
    # the exit library is already in your LD_PRELOAD: not added twice
    l5, line5 = mc.exit_preload([("GGML_BACKEND_PATH", plug)], plug, environ={"LD_PRELOAD": "/opt/u.so:" + ex}, **on)
    check(line5 is None and dict(l5).get("LD_PRELOAD") == "/opt/u.so:" + ex, "the exit library already in your LD_PRELOAD: no duplicate")
    # the exit library missing next to the plugin: the load is unchanged and the line names it
    os.remove(ex)
    out, line = mc.exit_preload([("GGML_BACKEND_PATH", plug)], plug, environ={}, **on)
    check(out == [("GGML_BACKEND_PATH", plug)] and line is not None and "libmoe-cache-exit.so" in line, "no exit library next to the plugin: load unchanged, the line names it")
sys.exit(1 if FAILS else 0)
