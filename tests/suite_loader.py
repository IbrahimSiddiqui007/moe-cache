#!/usr/bin/env python3
"""suite_loader: runs one case of a test suite file (CLEANUP-1882, owner E-566: fewer test files, same tests).

A suite file tests/<domain>_test.py is a stub line `__import__("suite_loader").run(__file__)` followed by cases. A case is the text of a former
tests/<name>.py, byte for byte, between two marker lines:

    # ==== case: <name> ====
    ...the old file, unchanged...
    # ==== end: <name> ====

Nothing between the markers is indented or edited, so strings, line order and `__file__`-relative paths mean what they meant before. The case runs
as `__main__` of a fresh interpreter (module scope, `global`, globals(), unittest.main() and `if __name__ == "__main__"` behave as in the old file),
with line numbers padded so a traceback shows the suite's real line numbers.

    python3 tests/<domain>_test.py --list                  the case names, one per line
    python3 tests/<domain>_test.py --case NAME [-- ARGS]   one case; sys.argv = [suite path] + ARGS (what the old file saw)
    python3 tests/<domain>_test.py --case NAME --guard-env [-- ARGS]   the same with the setting-name guard on (see env_guard below; off by default)
    python3 tests/<domain>_test.py                         every case, each in its own interpreter; exit 1 if any failed
"""
import os
import re
import subprocess
import sys

_BEGIN = re.compile(r"^# ==== case: (\S+) ====\r?\n$")     # \r?: a Windows checkout with CRLF line ends still finds its markers
_END = re.compile(r"^# ==== end: (\S+) ====\r?\n$")


def cases(path):
    """[(name, first body line number (1-based), body text)] in file order; a malformed marker pair is an error."""
    out, name, start, body = [], None, 0, []
    with open(path, encoding="utf-8", newline="") as f:
        for no, line in enumerate(f, 1):
            b, e = _BEGIN.match(line), _END.match(line)
            if name is None:
                if e:
                    raise SystemExit(f"{path}:{no}: end marker without a case")
                if b:
                    name, start, body = b.group(1), no + 1, []
            elif e and e.group(1) == name:
                out.append((name, start, "".join(body)))
                name = None
            elif b or e:
                raise SystemExit(f"{path}:{no}: marker inside case {name}")
            else:
                body.append(line)
    if name is not None:
        raise SystemExit(f"{path}: case {name} has no end marker")
    names = [c[0] for c in out]
    if len(set(names)) != len(names):
        raise SystemExit(f"{path}: a case name is used twice")
    return out


_GUARD_PREFIXES = ("MOE_CACHE_", "NJAE_")


class EnvGuardError(RuntimeError):
    """A setting of this project was read or written by name outside bin/njae_env.py (RELEASE-2063 R0g)."""


def _consts(code):
    """Every string constant of a code object, tuples and frozensets of strings (name tables) included."""
    for c in code.co_consts:
        if isinstance(c, str):
            yield c
        elif isinstance(c, (tuple, frozenset)):
            yield from (x for x in c if isinstance(x, str))


def env_guard():
    """os.environ replaced by a copy of itself that raises EnvGuardError when code OTHER than bin/njae_env.py reads, sets, deletes or tests a setting of this project
    (a name starting MOE_CACHE_ or NJAE_) BY NAME: the name, or a prefix such as "MOE_CACHE_" it is built from, is a string constant of the calling code. Iterating, copying
    (dict(os.environ), os.environ.copy()) and every other variable stay allowed. Off unless a case is run with --guard-env: it is the tool that finds a reader that sees one
    spelling only, once the library reads both. Child processes are not guarded. KNOWN LIMIT: a name held in a MODULE-LEVEL constant and read through it is not caught (the constant is not in the calling function's code
    object); what it does catch is a literal, a prefix the name is built from, and two literals the compiler joins. -> the guarded mapping (also installed as os.environ)."""
    base = os.environ

    class Guarded(type(base)):
        def _check(self, key):
            if not (isinstance(key, str) and key.startswith(_GUARD_PREFIXES)):
                return
            f = sys._getframe(1)
            while f is not None and (os.path.abspath(f.f_code.co_filename) == os.path.abspath(__file__) or "_collections_abc" in f.f_code.co_filename or f.f_code.co_filename.endswith(("/os.py", "\\os.py"))
                                     or f.f_code.co_filename.startswith("<frozen")):
                f = f.f_back
            if f is None or os.path.abspath(f.f_code.co_filename).replace("\\", "/").endswith("/njae_env.py"):
                return
            if any(c == key or (c in _GUARD_PREFIXES and key.startswith(c)) for c in _consts(f.f_code)):
                raise EnvGuardError("%s:%d reads or writes %s by name; use njae_env (getenv / set / pop)" % (f.f_code.co_filename, f.f_lineno, key))

        def __getitem__(self, key):
            self._check(key)
            return super().__getitem__(key)

        def __setitem__(self, key, value):
            self._check(key)
            return super().__setitem__(key, value)

        def __delitem__(self, key):
            self._check(key)
            return super().__delitem__(key)

    g = Guarded(base._data, base.encodekey, base.decodekey, base.encodevalue, base.decodevalue)
    os.environ = g
    return g


def run(path):
    path = os.path.abspath(path)
    args = sys.argv[1:]
    todo = cases(path)
    if args[:1] == ["--list"]:
        print("\n".join(c[0] for c in todo))
        raise SystemExit(0)
    if args[:1] == ["--case"] and len(args) >= 2:
        want, rest = args[1], args[2:]
        if rest[:1] == ["--guard-env"]:
            env_guard()
            rest = rest[1:]
        if rest[:1] == ["--"]:
            rest = rest[1:]
        hit = [c for c in todo if c[0] == want]
        if not hit:
            raise SystemExit(f"{path}: no case {want} (--list shows them)")
        _, start, body = hit[0]
        sys.argv = [path] + rest
        code = compile("\n" * (start - 1) + body, path, "exec")
        exec(code, sys.modules["__main__"].__dict__)
        raise SystemExit(0)
    if args:
        raise SystemExit("usage: <suite> [--list | --case NAME [-- ARGS]]")
    bad = []
    for name, _, _ in todo:
        print(f"::group::{name}", flush=True)
        rc = subprocess.call([sys.executable, path, "--case", name])
        print("::endgroup::", flush=True)
        if rc != 0:
            bad.append(name)
            print(f"FAIL: case {name} (exit {rc})", flush=True)
    print(f"{os.path.basename(path)}: {len(todo) - len(bad)}/{len(todo)} cases passed" + (f"; FAILED: {' '.join(bad)}" if bad else ""))
    raise SystemExit(1 if bad else 0)
