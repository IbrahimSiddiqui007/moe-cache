#!/usr/bin/env python3
"""LAUNCHER-1429 #13 end to end (critic 644ebfd7 M3): the real launcher (`server --agent`, default path, no test-only env overrides except an isolated HOME / cache) is
started with a stand-in llama-server against a cache folder holding old saves. Checks what is deleted and printed: old saves of another model go (one line each + a total),
a new one stays; a `--slot-save-path` of yours stays unpruned even when it lies under the cache's slots/ folder; MOE_CACHE_SLOT_SAVE_DAYS=0 and --exact keep everything.
Linux only (skips elsewhere)."""
import os, signal, subprocess, sys, tempfile, time
import atexit as _ae, shutil as _sh, tempfile as _tf
_mk, _made = _tf.mkdtemp, []
_tf.mkdtemp = lambda *a, **k: (_made.append(_mk(*a, **k)) or _made[-1])      # every temp folder this test makes is removed when it ends
_ae.register(lambda: [_sh.rmtree(d, ignore_errors=True) for d in _made])
if not sys.platform.startswith("linux"):
    print("skip: Linux only"); sys.exit(0)
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
bad = 0
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)
def mk(d, name, days_old):
    os.makedirs(d, exist_ok=True); f = os.path.join(d, name); open(f, "wb").write(b"x" * 2048)
    t = time.time() - days_old * 86400; os.utime(f, (t, t)); return f
def launch(extra_args, env_extra, folders, port):
    T = tempfile.mkdtemp()
    fake = os.path.join(T, "llama-server"); open(fake, "w").write("#!/bin/bash\ncase \"$*\" in *--version*) echo \"version: 12969 (abcdef0)\"; exit 0;; *--list-devices*) echo \"Available devices:\"; exit 0;; esac\nexec sleep 40\n"); os.chmod(fake, 0o755)
    gg = os.path.join(T, "m.gguf"); open(gg, "wb").write(b"GGUF" + b"\0" * 64)
    env = dict(os.environ, HOME=T, XDG_CACHE_HOME=os.path.join(T, "c"), XDG_CONFIG_HOME=os.path.join(T, "cfg"), PYTHONUNBUFFERED="1", **env_extra)
    env.pop("MOE_CACHE_SLOT_SAVE_DAYS", None) if "MOE_CACHE_SLOT_SAVE_DAYS" not in env_extra else None
    made = {k: [mk(os.path.join(T, "c", "moe-cache", "slots", sub) if not sub.startswith("/") else sub.replace("@T", T), n, d) for n, d in fl] for k, (sub, fl) in folders.items()}
    p = subprocess.Popen([sys.executable, os.path.join(R, "bin", "moe_cache.py"), "server", gg, "--llama-server", fake, "--agent", "--stock", "--port", str(port)] + [x.replace("@T", T) for x in extra_args],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True, start_new_session=True)
    lines = []
    def reader():
        for l in p.stdout: lines.append(l)
    import threading; threading.Thread(target=reader, daemon=True).start()
    t0 = time.time()
    while time.time() - t0 < 90 and not any("moe-cache: loading" in l for l in lines) and p.poll() is None:
        time.sleep(0.5)
    time.sleep(3)         # the helper that prunes runs right after the "loading" line
    try: os.killpg(p.pid, signal.SIGKILL)
    except OSError: pass
    out = "".join(lines)
    return T, made, out
OLD, NEW = ("zzz-other-aaa-s0.bin", 40), ("zzz-other-bbb-s0.bin", 3)
import concurrent.futures as cf
cases = {1: ([], {}, 8531), 2: (["--", "--slot-save-path", "@T/c/moe-cache/slots/mine"], {}, 8532), 3: ([], {"MOE_CACHE_SLOT_SAVE_DAYS": "0"}, 8533), 4: (["--exact"], {}, 8534)}
sub = {1: "agent", 2: "mine", 3: "agent", 4: "agent"}
with cf.ThreadPoolExecutor(4) as ex:         # four launches at once (each plans for ~20 s)
    fut = {k: ex.submit(launch, a, e, {"d": (sub[k], [OLD, NEW] if k == 1 else [OLD])}, port) for k, (a, e, port) in cases.items()}
    res = {k: f.result() for k, f in fut.items()}
T, made, out = res[1]; o, n = made["d"]
check(not os.path.exists(o) and os.path.exists(n), "default path: the old save is deleted, the new one stays")
check("slot saves: deleted zzz-other-aaa-s0.bin" in out and "another model or other context / KV settings" in out and "1 file(s)" in out, "default path: one line for the file (with the honest wording) and a total are printed")
T, made, out = res[2]
check(os.path.exists(made["d"][0]) and "slot saves: deleted" not in out, "your --slot-save-path under slots/ is never pruned")
T, made, out = res[3]
check(os.path.exists(made["d"][0]) and "slot saves: deleted" not in out, "MOE_CACHE_SLOT_SAVE_DAYS=0: kept")
T, made, out = res[4]
check(os.path.exists(made["d"][0]) and "slot saves: deleted" not in out, "--exact: kept")
check(all("moe-cache: loading" in res[k][2] for k in res), "every launch got as far as the server start (so the negative checks mean something); missing: " + str([k for k in res if "moe-cache: loading" not in res[k][2]]))
print("FAIL" if bad else "ok"); sys.exit(1 if bad else 0)
