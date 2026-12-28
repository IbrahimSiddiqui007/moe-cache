#!/usr/bin/env python3
"""Track 3 crash fix (quick CI 51181301488, kv_keys_test SIGSEGV at exit on Python 3.12): the lazy HTTP openers make an SSL context and read the CA certificates
when first built. Built first inside the launcher's background threads (--agent snippets, warm keeper, project restore), that OpenSSL work could still run while
the process exited, and OpenSSL's exit cleanup crashed it. Checked here: preload_lazy() builds the openers (and loads the lazy modules) in the calling thread;
the launcher calls it before it starts those threads; daemon threads that keep calling http() while the main thread exits leave the process exiting 0.
   python3 tests/lazy_import_exit_test.py"""
import os, re, subprocess, sys, textwrap
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

mc.preload_lazy()
lazy = [mc.argparse, mc.functools, mc.glob, mc.json, mc.shlex, mc.shutil, mc.socket, mc.subprocess, mc.tempfile, mc.threading]
check(all(object.__getattribute__(m, "_mod") is not None for m in lazy), "preload_lazy loads every lazy module")
check("moe_cache_connect" in sys.modules and "moe_cache_subcmds" in sys.modules and "moe_cache_draft" in sys.modules,
      "preload_lazy imports the split-out moe_cache_connect, moe_cache_subcmds and moe_cache_draft modules (critic 1e4f7362 N1)")
check(mc._HTTP_OPENERS is not None and mc._http_opener(True) is mc._HTTP_OPENERS[1] and mc._http_opener(False) is mc._HTTP_OPENERS[0],
      "preload_lazy builds both HTTP openers once (direct for this machine, proxied for remote URLs)")

# the launcher: preload_lazy() runs before the first background thread that calls http()
src = launcher_src.read_launcher_src()
pre = src.find("\n    preload_lazy()")
starts = [m.start() for m in re.finditer(r"threading\.Thread\(target=(restore|warm_keeper|snippets|opener)\b", src)]
check(pre > 0 and len(starts) == 4 and all(pre < s for s in starts),
      f"the launcher calls preload_lazy() before it starts the restore / warm-keeper / snippets / opener threads ({pre}, {starts})")

# critic eb637984 (should fix): the other commands whose threads call mc.http() build the openers at import, in the main thread
for name in ("moe_cache_ui", "moe_cache_on_demand", "moe_cache_bench"):
    text = open(os.path.join(HERE, "bin", name + ".py"), encoding="utf-8").read()
    imp = text.find("import moe_cache as mc")
    pre = text.find("mc.preload_lazy()", imp)
    first_thread = text.find("threading.Thread(")
    check(0 <= imp < pre and (first_thread < 0 or pre < first_thread), f"{name}: mc.preload_lazy() right after `import moe_cache as mc`, before any thread ({imp}, {pre}, {first_thread})")

# a child interpreter: daemon threads call http() on a closed port in a loop; the main thread exits while they run
child = textwrap.dedent("""
    import sys, threading
    sys.path.insert(0, %r)
    import moe_cache as mc
    mc.preload_lazy()
    def poll():
        while True:
            mc.http("http://127.0.0.1:9/health", timeout=0.2)
    for _ in range(4):
        threading.Thread(target=poll, daemon=True).start()
    print("main thread ends", flush=True)
""") % os.path.join(HERE, "bin")
rcs = []
for _ in range(5):
    r = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True, timeout=60)
    rcs.append(r.returncode)
check(all(rc == 0 for rc in rcs), f"daemon threads calling http() while the process exits: it exits 0 every time ({rcs})")
sys.exit(1 if fails else 0)
