#!/usr/bin/env python3
"""ENGINE-1822 emergency guard (rule 8): a qwen4exp model (Qwen3.8-Flash-Next / Qwen4) never loads a saved sequence state back through the launcher:
the prompt cache is off (--cache-ram 0) with a start line that says why and what it costs, a --cache-ram of yours is kept with a warning, --project
restore and the agent warm states are skipped with a line each, and MOE_CACHE_QWEN4EXP_RESTORE=1 turns the guard off. Other architectures are not touched.
Through the real launch path (lp.run_case, fake machine probes, no model weights).   python3 tests/restore_guard_1822_test.py"""
import os, sys, tempfile
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import launch_plan_test as lp   # noqa: E402
import floor_test as ft   # noqa: E402
import gguf_plan   # noqa: E402
mc = lp.mc

fails = []
def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)

tmp = tempfile.mkdtemp(prefix="restore-guard-")
model = os.path.join(tmp, "Flash-Next-twin.gguf"); ft.make_looped_model(model)
real_key = gguf_plan.model_key
box = {"key": "qwen4exp"}
gguf_plan.model_key = lambda path: box["key"] if path == model else real_key(path)


def go(extra=()):
    r = lp.run_case("linux", ["--ctx", "8192"], list(extra), model, tmp)
    return (r.get("stdout") or "") + "\n" + (r.get("stderr") or "")


def cram_in(text):
    for line in text.splitlines():
        if "llama-server" in line and " -m " in line:
            parts = line.split()
            if "--cache-ram" in parts:
                return parts[parts.index("--cache-ram") + 1]
    return None


box["key"] = "qwen4exp"
t = go()
check(cram_in(t) == "0", f"qwen4exp: the command has --cache-ram 0 (got {cram_in(t)})")
check("prompt cache off (--cache-ram 0)" in t and "keeps no 2D position" in t and "slower prefill on repeats" in t and "MOE_CACHE_QWEN4EXP_RESTORE=1" in t,
      "qwen4exp: the start line says the prompt cache is off, why, what it costs and how to turn it back on")
t = go(["--cache-ram", "4096"])
check(cram_in(t) == "4096" and "WARNING: your --cache-ram 4096 keeps the prompt cache on" in t, "qwen4exp: your --cache-ram is kept, with a warning")
t = go(["--cache-ram", "0"])
check(cram_in(t) == "0" and "WARNING: your --cache-ram" not in t, "qwen4exp: your --cache-ram 0 gets no warning")

box["key"] = "qwen35moe"
t = go()
check(cram_in(t) not in (None, "0") and "keeps no 2D position" not in t, f"another architecture: the prompt cache is as before (--cache-ram {cram_in(t)}), no guard line")

# the switch and the unreadable-model case, on the function itself (run_case clears MOE_CACHE_* from the environment)
box["key"] = "qwen4exp"
os.environ.pop(mc.RESTORE_GUARD_ENV, None)
check(mc.seq_restore_guard(model) is True, "seq_restore_guard: on for qwen4exp")
os.environ[mc.RESTORE_GUARD_ENV] = "1"
check(mc.seq_restore_guard(model) is False, "MOE_CACHE_QWEN4EXP_RESTORE=1 turns the guard off")
os.environ[mc.RESTORE_GUARD_ENV] = "0"
check(mc.seq_restore_guard(model) is True, "MOE_CACHE_QWEN4EXP_RESTORE=0 keeps it on (only 1 turns it off)")
os.environ.pop(mc.RESTORE_GUARD_ENV, None)
check(mc.seq_restore_guard(os.path.join(tmp, "missing.gguf")) is False, "an unreadable model counts as not qwen4exp")

# critic_835d422558d2 F3: a real header (no faked model_key): a minimal GGUF with the three keys model_key reads, qwen4exp and another arch
import struct
def header(path, arch):
    st = lambda x: struct.pack("<Q", len(x.encode())) + x.encode()
    kv = [("general.architecture", 8, st(arch)), (f"{arch}.block_count", 4, struct.pack("<I", 48)), (f"{arch}.expert_count", 4, struct.pack("<I", 512))]
    h = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(st(k) + struct.pack("<I", t) + v for k, t, v in kv)
    open(path, "wb").write(h + b"\0" * ((-len(h)) % 32))
gguf_plan.model_key = real_key
q4 = os.path.join(tmp, "Qwen3.8-Flash-Next-hdr.gguf"); header(q4, "qwen4exp")
q35 = os.path.join(tmp, "Qwen3.6-35B-hdr.gguf"); header(q35, "qwen35moe")
check(real_key(q4) == "qwen4exp-48x512" and mc.seq_restore_guard(q4) is True, f"a real qwen4exp header turns the guard on ({real_key(q4)})")
check(mc.seq_restore_guard(q35) is False, "a real qwen35moe header leaves it off")

# the project folder marker and `moe_cache.py project restore` (another process): refused while the marker is there, with no request sent
sd = os.path.join(tmp, "slots-p"); os.makedirs(sd)
mc.write_restore_guard(sd, q4)
check(os.path.isfile(os.path.join(sd, mc.RESTORE_GUARD_FILE)), "a guarded model leaves the marker in its project folder")
mc.write_restore_guard(sd, q35)
check(not os.path.exists(os.path.join(sd, mc.RESTORE_GUARD_FILE)), "another model's server removes it")
saved_cache, saved_http = mc.CACHE_DIR, mc.http
mc.CACHE_DIR = tmp
pd = os.path.join(tmp, "slots", "p1"); os.makedirs(pd)
open(os.path.join(pd, "p1.bin"), "wb").write(b"x")
mc.write_restore_guard(pd, q4)
sent = []
mc.http = lambda *x, **k: (sent.append(x), (200, "ok"))[1]
try:
    mc.project(["restore", "p1"])
    refused = ""
except SystemExit as e:
    refused = str(e.code)
check("restore refused" in refused and "keeps no 2D position" in refused and not sent, f"project restore: refused with the reason, no request sent ({refused[:80]})")
os.environ[mc.RESTORE_GUARD_ENV] = "1"
try:
    mc.project(["restore", "p1"])
    went = "no exit"
except SystemExit as e:
    went = str(e.code)
check("keeps no 2D position" not in went, f"project restore with MOE_CACHE_QWEN4EXP_RESTORE=1: the guard lets it through to the old checks ({went[:80]})")
os.environ.pop(mc.RESTORE_GUARD_ENV, None)
mc.CACHE_DIR, mc.http = saved_cache, saved_http

# the two restore paths that run after the server is up (threads; a dry run never reaches them): the guard is checked before each
src = launcher_src.read_launcher_src()
check(src.count('a.project and os.path.isfile(os.path.join(slotdir, a.project + ".bin")) and seq_restore_guard(model):') == 1
      and src.index("seq_restore_guard(model):\n        say(f\"moe-cache: not restoring the saved state of project") < src.index('action=restore", {"filename": a.project'),
      "--project: the guard comes before the restore request")
check(src.count("if ident and seq_restore_guard(model):") == 1 and src.index("if ident and seq_restore_guard(model):") < src.index("elif ident: threading.Thread(target=warm_keeper"),
      "agent warm states: the guard comes before warm_keeper starts")

print("restore guard 1822 test: " + ("PASS" if not fails else f"FAIL ({len(fails)})"))
sys.exit(1 if fails else 0)
