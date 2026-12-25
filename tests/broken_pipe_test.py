#!/usr/bin/env python3
"""LAUNCHER-1710: launcher output piped into a reader that closes early (`moe_cache.py --version | head -1`) must not print a BrokenPipeError traceback,
and the guard (bin/moe_cache.py run_cli) must not change any other exit. Cases (critic compact-1 on 1bea4f58, F1-F5):
  stdout on a pipe whose reader is gone: --version, --help, server --help -> exit 141 exactly (1 on Windows), stderr silent;
  stdout closed (`>&-`, a daemon): --version -> 0, server --bogus-flag -> 2 with its argparse text on stderr (F1);
  stdout and stderr on a gone reader (`2>&1 | head -0`): server --bogus-flag keeps 2, nosuchcmd keeps 1, never 120 (F3);
  normal runs and error exits keep their codes and text;
  run_cli() called from an import (the way bin/moe_cache_entry.py and the wrappers run it): same 141 (F2);
  a BrokenPipeError that is not the reader going away still shows its traceback (F5);
  no bin/*.py calls moe_cache.main() itself: every entry goes through run_cli() (F2).
   python3 tests/broken_pipe_test.py"""
import glob, os, re, subprocess, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MC = os.path.join(HERE, "bin", "moe_cache.py")
WIN = os.name == "nt"
GONE = 1 if WIN else 141
bad = []


def gone_pipe():
    r, w = os.pipe()
    os.close(r)                                   # the reader is gone before the launcher writes
    return w


def run(cmd, stdout=None, stderr=None, close_stdout=False):
    pre = (lambda: os.close(1)) if close_stdout and not WIN else None
    p = subprocess.run(cmd, stdout=stdout if stdout is not None else subprocess.PIPE, stderr=stderr if stderr is not None else subprocess.PIPE,
                       timeout=120, preexec_fn=pre)
    out = p.stdout.decode(errors="replace") if isinstance(p.stdout, bytes) else ""
    err = p.stderr.decode(errors="replace") if isinstance(p.stderr, bytes) else ""
    return p.returncode, out, err


def noisy(err):
    return any(k in err for k in ("Traceback", "BrokenPipe", "Exception ignored", "AttributeError"))


# 1. stdout on a gone reader, buffered and unbuffered (CI quick 51825838867: with unbuffered output argparse swallowed the write error of
#    server --help's 20 kB text and the launcher said 0)
for args in (["--version"], ["--help"], ["server", "--help"]):
  for py in ([sys.executable], [sys.executable, "-u"]):
    w = gone_pipe()
    rc, _, err = run(py + [MC] + args, stdout=w)
    os.close(w)
    tag = " (python -u)" if "-u" in py else ""
    if noisy(err):
        bad.append(f"{' '.join(args)} | (gone reader){tag}: stderr shows {err.strip().splitlines()[-1][:120]!r}")
    if rc != GONE and not (WIN and "-u" in py):
        bad.append(f"{' '.join(args)} | (gone reader){tag}: exit {rc}, expected {GONE}")
for args in (["--version"], ["--help"], ["server", "--help"]):
    rc, out, _ = run([sys.executable, MC] + args)
    if rc != 0 or not out.strip():
        bad.append(f"{' '.join(args)}: the normal run changed (rc {rc})")

# 2. error exits keep their codes and text
for args, want in ((["nosuchcmd"], 1), (["server", "--bogus-flag"], 2)):
    rc, out, err = run([sys.executable, MC] + args)
    if rc != want or not (err.strip() or out.strip()) or noisy(err):
        bad.append(f"{' '.join(args)}: rc {rc} (want {want}), stderr {err.strip()[-120:]!r}")

if not WIN:
    # 3. stdout closed (F1): sys.stdout is None in the child
    for args, want, need_err in ((["--version"], 0, False), (["server", "--bogus-flag"], 2, True)):
        rc, _, err = run([sys.executable, MC] + args, close_stdout=True)
        if rc != want or noisy(err) or (need_err and "bogus" not in err):
            bad.append(f"{' '.join(args)} >&-: rc {rc} (want {want}), stderr {err.strip()[-160:]!r}")
    # 4. stdout and stderr on a gone reader (F3): the error code stays, never 120
    # argparse swallows its own stderr write error, so --bogus-flag keeps 2; nosuchcmd writes its usage to stdout before it returns 1,
    # so that write meets the gone reader first: 141, as for any program a SIGPIPE ends
    for args, want in ((["server", "--bogus-flag"], 2), (["nosuchcmd"], GONE)):
        w = gone_pipe()
        rc, _, _ = run([sys.executable, MC] + args, stdout=w, stderr=w)
        os.close(w)
        if rc != want:
            bad.append(f"{' '.join(args)} 2>&1 | (gone reader): exit {rc}, expected {want} (120 = the exit flush failed)")

# 5. run_cli() from an import, the way bin/moe_cache_entry.py runs it (F2)
ENTRY = ("import sys; sys.path.insert(0, %r); sys.argv = ['moe-cache'] + sys.argv[1:]; import moe_cache; sys.exit(moe_cache.run_cli())"
         % os.path.join(HERE, "bin"))
w = gone_pipe()
rc, _, err = run([sys.executable, "-c", ENTRY, "--version"], stdout=w)
os.close(w)
if rc != GONE or noisy(err):
    bad.append(f"run_cli() from an import, gone reader: exit {rc} (want {GONE}), stderr {err.strip()[-120:]!r}")

# 6. a BrokenPipeError that is not the reader going away keeps its traceback (F5)
OTHER = ("import sys; sys.path.insert(0, %r); sys.argv = ['moe-cache', '--version']; import moe_cache\n"
         "def boom():\n    raise BrokenPipeError(32, 'a socket, not stdout')\n"
         "moe_cache.main = boom; sys.exit(moe_cache.run_cli())" % os.path.join(HERE, "bin"))
if not WIN:
    rc, _, err = run([sys.executable, "-c", OTHER])
    if "Traceback" not in err or "a socket, not stdout" not in err or rc == 0:
        bad.append(f"a BrokenPipeError with both readers alive was hidden: rc {rc}, stderr {err.strip()[-160:]!r}")

# 6b. Windows (forced here, so it runs on every OS): an EINVAL out of main() is a real error and keeps its traceback; only our own flush's
#     EINVAL is a closed pipe (critic W1 on d4732697/addeb39a)
BIN = os.path.join(HERE, "bin")
EINVAL_MAIN = ("import sys; sys.path.insert(0, %r); sys.argv = ['moe-cache', '--version']; import moe_cache\n"
               "moe_cache.WINDOWS = True\n"
               "def boom():\n    raise OSError(22, 'a bad handle, not a pipe')\n"
               "moe_cache.main = boom; sys.exit(moe_cache.run_cli())" % BIN)
rc, _, err = run([sys.executable, "-c", EINVAL_MAIN])
if "Traceback" not in err or "a bad handle, not a pipe" not in err or rc == 0:
    bad.append(f"Windows: an EINVAL out of main() was taken for a broken pipe: rc {rc}, stderr {err.strip()[-160:]!r}")
EINVAL_FLUSH = ("import sys; sys.path.insert(0, %r); sys.argv = ['moe-cache', '--version']; import moe_cache\n"
                "moe_cache.WINDOWS = True\n"
                "moe_cache.main = lambda: 0\n"
                "def fl():\n    raise OSError(22, 'Invalid argument')\n"
                "moe_cache._flush_std = fl; sys.exit(moe_cache.run_cli())" % BIN)
rc, _, err = run([sys.executable, "-c", EINVAL_FLUSH])
if rc != 1 or "Traceback" in err:
    bad.append(f"Windows: the flush's EINVAL (a closed pipe) did not exit 1 quietly: rc {rc}, stderr {err.strip()[-160:]!r}")

# 7. every entry goes through run_cli (F2): no bin/*.py calls moe_cache.main() itself
for p in glob.glob(os.path.join(HERE, "bin", "*.py")):
    if os.path.basename(p) == "moe_cache.py":
        continue
    for n, line in enumerate(open(p, encoding="utf-8"), 1):
        if re.search(r"\bmoe_cache\.main\(\)|\bmc\.main\(\)", line):
            bad.append(f"{os.path.relpath(p, HERE)}:{n}: calls moe_cache.main() itself; call moe_cache.run_cli() (the broken-pipe and exit-code guard)")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
src = launcher_src.read_launcher_src()
if not re.search(r'^if __name__ == "__main__":\n    sys\.exit\(run_cli\(\)\)\s*$', src, re.M):
    bad.append("bin/moe_cache.py: the __main__ block does not end in sys.exit(run_cli())")

for b in bad:
    print("  FAIL " + b)
print(("  ok   " if not bad else "  FAIL ") + "broken pipe: a gone reader exits quietly (141), closed or broken stdio keeps every other exit code, every entry uses run_cli()")
sys.exit(1 if bad else 0)
