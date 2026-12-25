#!/usr/bin/env python3
"""Rule 8 fixes (prefill-1 12-24, main's go):
1. A launcher started as a background job of a non-interactive bash inherits SIGINT as ignored; Ctrl-C / kill -INT did nothing (the server, in its own
   session, only hears the SIGINT the launcher passes on). restore_sigint() gives it back, so one SIGINT stops launcher and server, as with plain
   llama-server. The test starts the driver from `bash -c '... &'` (SIGINT really ignored there), checks the control without the fix still hangs, and
   that with it one SIGINT ends both within seconds.
2. llama-server flags placed before the bare -- get a hint that says to put them after it."""
import os, signal, subprocess, sys, time
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)

HERE = os.path.dirname(os.path.abspath(__file__))
MC = os.path.join(HERE, "..", "bin", "moe_cache.py")
FAILS = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


sys.path.insert(0, os.path.join(HERE, "..", "bin"))
import moe_cache as mc  # noqa: E402

# 1a. unit: restore_sigint turns an ignored SIGINT back into KeyboardInterrupt, and leaves a set handler alone
if not mc.WINDOWS:
    before = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    check(mc.restore_sigint() is True and signal.getsignal(signal.SIGINT) is signal.default_int_handler, "restore_sigint: an ignored SIGINT gets the default handler")
    mine = lambda s, f: None
    signal.signal(signal.SIGINT, mine)
    check(mc.restore_sigint() is False and signal.getsignal(signal.SIGINT) is mine, "restore_sigint: a handler someone set is left alone")
    signal.signal(signal.SIGINT, before)
    import ast                                                   # critic F3: read main()'s first statement from the parse tree, not a fixed source line
    fn = next(n for n in ast.parse(launcher_src.read_launcher_src()).body if isinstance(n, ast.FunctionDef) and n.name == "main")
    stmts = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]     # a docstring does not count
    first = stmts[0]
    check(isinstance(first, ast.Expr) and isinstance(first.value, ast.Call) and getattr(first.value.func, "id", "") == "restore_sigint",
          "main() calls restore_sigint() first, before any subcommand")

# 1b. end to end from a non-interactive bash background job (Linux: the server child is in its own session, as in run_child_once)
if sys.platform.startswith("linux"):
    child = ("import signal,sys,time,os; print('CHILD', os.getpid(), flush=True); "
             "signal.signal(signal.SIGINT, lambda s,f: (print('CHILD-INT', flush=True), sys.exit(0))); time.sleep(120)")

    def drive(fix, tag):
        # fix: False = control, True = restore_sigint() called by hand, "main" = the real main() of moe_cache.py with argv `server`
        # (critic F3: the entry point itself, not a call the test makes); only `server` is swapped, for one that runs the same child
        head = ("import sys, os, signal, importlib.util as u\n"
                "s = u.spec_from_file_location('mc', %r); m = u.module_from_spec(s); s.loader.exec_module(m)\n"
                "print('IGNORED', signal.getsignal(signal.SIGINT) is signal.SIG_IGN, flush=True)\n" % MC)
        run = "m.run_child_once([sys.executable, '-u', '-c', %r], dict(os.environ))\nprint('LAUNCHER-DONE', flush=True)\n" % child
        if fix == "main":
            body = ("def fake(argv):\n" + "".join("    " + x + "\n" for x in run.splitlines()) + "    return 0\n"
                    "m.server = fake\nsys.argv = ['moe_cache.py', 'server']\nsys.exit(m.main())\n")
        else:
            body = ("m.restore_sigint()\n" if fix else "") + run
        drv = head + body
        out = f"/tmp/sigint_hint_test_{os.getpid()}_{tag}.out"
        # the bash prints the driver's pid; the driver is a background job of a non-interactive shell, so it starts with SIGINT ignored
        sh = subprocess.run(["bash", "-c", f'{sys.executable} -u -c "$0" > {out} 2>&1 & echo $!', drv], capture_output=True, text=True, timeout=20)
        pid = int(sh.stdout.strip())
        end = time.monotonic() + 15
        txt = ""
        while time.monotonic() < end and "CHILD " not in txt:
            time.sleep(0.05)
            txt = open(out).read() if os.path.exists(out) else ""
        cpid = int(txt.split("CHILD ", 1)[1].split()[0]) if "CHILD " in txt else None
        time.sleep(0.5)                                      # into the wait loop
        os.kill(pid, signal.SIGINT)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 6:
            try:
                os.kill(pid, 0)
            except OSError:
                break
            if open(f"/proc/{pid}/stat").read().split()[2] == "Z":
                break
            time.sleep(0.05)
        dt = time.monotonic() - t0
        alive = lambda p: p is not None and os.path.exists(f"/proc/{p}") and open(f"/proc/{p}/stat").read().split()[2] != "Z"
        drv_alive, child_alive = alive(pid), alive(cpid)
        for p in (pid, cpid):                               # cleanup by our own pids only
            if alive(p):
                os.kill(p, signal.SIGKILL)
        txt = open(out).read()
        os.remove(out)
        return txt, dt, drv_alive, child_alive

    txt, dt, da, ca = drive(False, "control")
    check("IGNORED True" in txt, "control: the background job really starts with SIGINT ignored")
    check(da and ca, f"control (no fix): one SIGINT does nothing, launcher and server still run after {dt:.1f} s (the bug this guards)")
    txt, dt, da, ca = drive(True, "fixed")
    check("IGNORED True" in txt, "fixed: the background job starts with SIGINT ignored")
    check(not da and not ca and dt < 5, f"fixed: one SIGINT stops launcher and server in {dt:.1f} s")
    check("CHILD-INT" in txt and "LAUNCHER-DONE" in txt, "fixed: the server got the SIGINT passed on and the launcher ran to its end")
    txt, dt, da, ca = drive("main", "main")
    check("IGNORED True" in txt and not da and not ca and dt < 5 and "CHILD-INT" in txt and "LAUNCHER-DONE" in txt,
          f"the real main() (moe_cache.py server, started with SIGINT ignored): one SIGINT stops launcher and server in {dt:.1f} s")

# 2. the hint for llama-server flags before --. Critic R1 on 56784b9e: the server's own --help decides what is its flag, so the test gives the
# launcher a FAKE llama-server with a fixed help (its cache goes to a temporary folder), and a missing one for the fallback
import tempfile                                                          # noqa: E402
TMPH = tempfile.mkdtemp(prefix="sigint-hint-test-")
FAKE = os.path.join(TMPH, "llama-server")
with open(FAKE, "w") as f:
    f.write("#!" + sys.executable + "\nprint('''----- common params -----\n\n"
            "-h,    --help, --usage                  print usage and exit\n"
            "-dev,  --device <dev1,dev2,..>          devices to use\n"
            "-c,    --ctx-size N                     size of the prompt context\n"
            "-lv,   --verbosity, --log-verbosity N   log level\n"
            "-hf,   -hfr, --hf-repo <user>/<model>   Hugging Face repo\n"
            "--spec-draft-ngl, -ngld N               draft GPU layers\n"
            "--no-mmproj                             no multimodal projector\n''')\n")
os.chmod(FAKE, 0o755)
ENV = dict(os.environ, XDG_CACHE_HOME=os.path.join(TMPH, "cache"))
def run(args, ls=FAKE):
    return subprocess.run([sys.executable, MC, "server", "--llama-server", ls] + args, capture_output=True, text=True, timeout=60, env=ENV)
check(mc.help_flags(open(FAKE).read().split("print('''")[1]) >= {"-dev", "--device", "-c", "--ctx-size", "-lv", "--log-verbosity", "-hf", "-hfr", "--hf-repo", "--spec-draft-ngl", "-ngld"},
      "help_flags: every name of each flag line, a value with commas (<dev1,dev2,..>) does not end it")

r = run(["/nonexistent/m.gguf", "--dry-run", "--device", "none", "-c", "4096"])
check(r.returncode == 2 and "unrecognized arguments: --device none -c 4096" in r.stderr, "flags before --: still refused (exit 2), the words named")
check("These are llama-server flags: put them after a bare --" in r.stderr and "-- --device none -c 4096" in r.stderr and "Did you mean" not in r.stderr, "server flags (in its --help) before --: the -- way, the same words after --")
r = run(["/nonexistent/m.gguf", "--dry-run", "--cpu-onyl"])     # critic F1: a mistyped launcher option is not called a llama-server flag
check(r.returncode == 2 and "Did you mean --cpu-only (for --cpu-onyl)?" in r.stderr and "after a bare --" not in r.stderr,
      "a mistyped launcher option (not in the server's help): 'did you mean --cpu-only', no -- advice")
r = run(["/nonexistent/m.gguf", "--dry-run", "--ctxx=4096"])
check(r.returncode == 2 and "Did you mean --ctx (for --ctxx=4096)?" in r.stderr, "a mistyped option in the = form: 'did you mean --ctx'")
for flag, words in (("-hf", ["-hf", "x/y"]), ("--spec-draft-ngl", ["--spec-draft-ngl", "99"]), ("--no-mmproj", ["--no-mmproj"])):   # critic R1, main's ruling
    r = run(["/nonexistent/m.gguf", "--dry-run"] + words)
    check(r.returncode == 2 and "This is a llama-server flag: put it after a bare --" in r.stderr and "-- " + " ".join(words) + "`" in r.stderr
          and ("Did you mean" in r.stderr) == (flag != "-hf"),
          f"{flag} (in the server's help): always the -- way" + (", plus 'did you mean' (close to a launcher option)" if flag != "-hf" else ""))
r = run(["/nonexistent/m.gguf", "--dry-run", "--cpu-onyl", "-lv", "4"])
check("Did you mean --cpu-only (for --cpu-onyl)?" in r.stderr and "-lv: this is a llama-server flag: put it after a bare --" in r.stderr and "-- -lv 4`" in r.stderr,
      "a typo and a server flag together: each gets its own advice, the example holds only the server flag")
r = run(["/nonexistent/m.gguf", "--dry-run", "--zzz"])
check(r.returncode == 2 and "--zzz: not an option of this command, and not in llama-server --help either" in r.stderr and "after a bare --" not in r.stderr,
      "a flag known to neither: named as unknown to both")
r = run(["/nonexistent/m.gguf", "--dry-run", "--cpu-onyl"], ls=os.path.join(TMPH, "missing-llama-server"))
check(r.returncode == 2 and "Did you mean --cpu-only (for --cpu-onyl)?" in r.stderr and "If they are llama-server flags" in r.stderr,
      "server help not readable: a close match names both ways, as a possibility")
r = run(["/nonexistent/m.gguf", "--dry-run", "--device", "none"], ls=os.path.join(TMPH, "missing-llama-server"))
check(r.returncode == 2 and "These look like llama-server flags" in r.stderr, "server help not readable, nothing close: 'these look like' (not a claim)")
r = run(["/nonexistent/m.gguf", "--dry-run", "stray"])
check(r.returncode == 2 and "unrecognized arguments: stray" in r.stderr and "after a bare --" not in r.stderr, "a stray word (not a flag): plain message, no flag hint")
r = run(["/nonexistent/m.gguf", "--dry-run", "--", "--device", "none", "-c", "4096"])
check("unrecognized arguments" not in r.stderr, "the same flags after --: no parse error")
r = run(["/nonexistent/m.gguf", "--dry-run", "--cpu-only", "--ctx", "4096"])
check("unrecognized arguments" not in r.stderr, "launcher options alone: no parse error")

# 3. the same hint in the other two commands with a -- passthrough (main 12-24: rule 8, same misleading message)
r = subprocess.run([sys.executable, MC, "diffusion", "/nonexistent/m.gguf", "--dry-run", "--cli", os.path.join(TMPH, "missing-cli"), "-lv", "4"],
                   capture_output=True, text=True, timeout=60, env=ENV)
check(r.returncode == 2 and "These look like llama-diffusion-cli flags" in r.stderr and "`moe_cache.py diffusion MODEL.gguf -p PROMPT [options] -- -lv 4`" in r.stderr,
      "diffusion: flags before -- get the hint with the diffusion form")
with tempfile.TemporaryDirectory() as home:                              # on-demand checks its options with a dry run of the launcher; nothing is remembered on a refusal
    open(os.path.join(home, "m.gguf"), "w").close()
    env = dict(os.environ, HOME=home, XDG_CONFIG_HOME=home, APPDATA=home)
    r = subprocess.run([sys.executable, MC, "on-demand", os.path.join(home, "m.gguf"), "-lv", "4", "--remember-only"], capture_output=True, text=True, timeout=120, env=env)
    out = r.stdout + r.stderr
    check(r.returncode != 0 and "`moe_cache.py on-demand MODEL.gguf [options] -- -lv 4`" in out and "moe_cache.py server MODEL.gguf" not in out
          and "[--leave-room]" not in out, "on-demand: flags before -- get the hint in the on-demand form, without the server's usage block")
    check(sorted(x for x in os.listdir(home) if not x.startswith(".")) == ["m.gguf"], "on-demand: nothing remembered on the refusal (hidden caches of llama-server --help may appear)")

import shutil  # noqa: E402
shutil.rmtree(TMPH, ignore_errors=True)
print(f"launcher_sigint_hint_test: {'FAIL' if FAILS else 'PASS'} ({len(FAILS)} failed)")
sys.exit(1 if FAILS else 0)
