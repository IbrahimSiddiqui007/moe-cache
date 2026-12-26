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
check("prompt cache off (--cache-ram 0)" in t and "ENGINE-1822" in t and "slower prefill on repeats" in t and "MOE_CACHE_QWEN4EXP_RESTORE=1" in t,
      "qwen4exp: the start line says the prompt cache is off, why, what it costs and how to turn it back on")
t = go(["--cache-ram", "4096"])
check(cram_in(t) == "4096" and "WARNING: your --cache-ram 4096 keeps the prompt cache on" in t, "qwen4exp: your --cache-ram is kept, with a warning")
t = go(["--cache-ram", "0"])
check(cram_in(t) == "0" and "WARNING: your --cache-ram" not in t, "qwen4exp: your --cache-ram 0 gets no warning")

box["key"] = "qwen35moe"
t = go()
check(cram_in(t) not in (None, "0") and "ENGINE-1822" not in t, f"another architecture: the prompt cache is as before (--cache-ram {cram_in(t)}), no guard line")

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

# the two restore paths that run after the server is up (threads; a dry run never reaches them): the guard is checked before each
src = launcher_src.read_launcher_src()
check(src.count('a.project and os.path.isfile(os.path.join(slotdir, a.project + ".bin")) and seq_restore_guard(model):') == 1
      and src.index("seq_restore_guard(model):\n        say(f\"moe-cache: not restoring the saved state of project") < src.index('action=restore", {"filename": a.project'),
      "--project: the guard comes before the restore request")
check(src.count("if ident and seq_restore_guard(model):") == 1 and src.index("if ident and seq_restore_guard(model):") < src.index("elif ident: threading.Thread(target=warm_keeper"),
      "agent warm states: the guard comes before warm_keeper starts")

gguf_plan.model_key = real_key
print("restore guard 1822 test: " + ("PASS" if not fails else f"FAIL ({len(fails)})"))
sys.exit(1 if fails else 0)
