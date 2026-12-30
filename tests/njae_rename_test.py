#!/usr/bin/env python3
"""RELEASE-1853 (NJAE rename, Tier 1): the rename tool's rules, the NJAE_* <-> MOE_CACHE_* alias, the `njae` command, and that the OLD spellings still work. No model, no network.
   python3 tests/njae_rename_test.py"""
import importlib.util
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
spec = importlib.util.spec_from_file_location("njae_rename", os.path.join(HERE, "tools", "njae_rename.py"))
nr = importlib.util.module_from_spec(spec)
sys.modules["njae_rename"] = nr
spec.loader.exec_module(nr)
import njae_env  # noqa: E402

fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


# ---- the tool: prose
t = nr.rewrite_text
check(t("run moe-cache launch, then moe-cache-server") == "run njae launch, then njae-server", "docs: command words")
check(t("set MOE_CACHE_SIZE_GIB=8 and $MOE_CACHE_X") == "set NJAE_SIZE_GIB=8 and $NJAE_X", "docs: env names (incl. $VAR) are renamed")
check(t("moe_cache.py launch --yes") == "njae launch --yes", "docs: moe_cache.py <sub> is the njae command")
for keep in ("github.com/IbrahimSiddiqui007/moe-cache/releases", "moe-cache-v0.4.0-linux.tar.gz", "ggml-moe-cache-api4.dll", "bin/moe-cache-server", "~/.cache/moe-cache",
             "--moe-cache-mib 512", "moe_cache_launch.py", "moe-cache.exe", "LLAMA_MOE_CACHE_WARMUP", "MOE_CACHE_WARM_PROFILE=1", "MOE_CACHE_DECODE_STATS=1"):
    check(t(keep) == keep, "kept: " + keep)
# ---- the tool: code literals
L = nr.rewrite_literal
check(L("moe-cache") == "moe-cache" and L("MOE_CACHE_X") == "MOE_CACHE_X", "code: a bare single-word string (key, folder, arm, env name) is data and stays")
check(L("moe-cache: plugin v1") == "njae: plugin v1" and L("\nmoe-cache: x") == "\nnjae: x", "code: a printed line prefix changes")
check(L("see MOE_CACHE_X for $MOE_CACHE_Y") == "see NJAE_X for $MOE_CACHE_Y", "code: a message names NJAE_ but a $variable it reads stays")
check(L("moe-cache: active:", raw=True) == "(?:moe-cache|njae): active:" and L("(?:moe-cache|njae): a", raw=True) == "(?:moe-cache|njae): a", "code: a parsing regex learns the new prefix once")
check(L("# >>> moe-cache block") == "# >>> moe-cache block" and L("moe-cache command written by install.sh") == "moe-cache command written by install.sh", "code: markers written to disk stay")
check(L("moe-cache 0.4.0") == "moe-cache 0.4.0" and L("moe-cache 0.4.0 is out") == "njae 0.4.0 is out", "code: the --version first line stays; a message with a version changes")
src = 'x = "moe-cache"\nprint("moe-cache: hi")\nf = f"moe-cache {v} ready"\nr = re.compile(r"moe-cache: active:")\n# moe-cache comment\n'
out = nr.py_transform(src)
check(out == 'x = "moe-cache"\nprint("njae: hi")\nf = f"njae {v} ready"\nr = re.compile(r"(?:moe-cache|njae): active:")\n# moe-cache comment\n', "python source: only message literals change, comments and bare strings do not")
check(nr.py_transform(nr.py_transform(src)) == out, "python source: a second run changes nothing")
# ---- the alias
env = {"NJAE_A": "1", "MOE_CACHE_B": "2", "NJAE_C": "new", "MOE_CACHE_C": "old"}
moved = njae_env.apply_aliases(env)
check(env == {"MOE_CACHE_A": "1", "MOE_CACHE_B": "2", "MOE_CACHE_C": "new"} and moved == ["NJAE_A", "NJAE_C"], "alias: NJAE_X moves to MOE_CACHE_X, NJAE wins when both are set, old names stay")
env.pop("MOE_CACHE_A")
check("NJAE_A" not in env and "MOE_CACHE_A" not in env, "alias: removing the setting removes it (no twin is left behind)")
check(njae_env.getenv("NJAE_B", environ={"MOE_CACHE_B": "2"}) == "2" and njae_env.getenv("MOE_CACHE_B", environ={"NJAE_B": "3", "MOE_CACHE_B": "2"}) == "3", "alias: getenv reads either name, NJAE first")
# ---- the commands: the old and the new name both run, and the old --version line is kept
def run(cmd, env_extra=None):
    e = dict(os.environ); e.update(env_extra or {})
    return subprocess.run(cmd, capture_output=True, text=True, env=e, cwd=HERE)


a = run([sys.executable, "bin/moe_cache_entry.py", "--version"])
check(a.returncode == 0 and a.stdout.splitlines()[0].startswith("moe-cache "), "old updaters: `--version` line 1 is still 'moe-cache X.Y.Z'")
if os.name == "posix":
    b = run(["sh", "bin/njae", "--version"], {"NJAE_PYTHON": sys.executable})
    check(b.returncode == 0 and b.stdout == a.stdout, "the `njae` command runs (NJAE_PYTHON picks the Python) and prints the same")
    c = run(["sh", "bin/moe-cache-server", "--help"], {"MOE_CACHE_PYTHON": sys.executable})
    d = run(["sh", "bin/njae-server", "--help"], {"NJAE_PYTHON": sys.executable})
    check(c.returncode == 0 and c.stdout and c.stdout == d.stdout, "the old moe-cache-server (MOE_CACHE_PYTHON) and the new njae-server (NJAE_PYTHON) print the same help")
# ---- (b) the compat lines the installers write and run (critic-3 B1-B3: a tool re-run once made them no-ops and nothing ran them)
def src(name):
    return open(os.path.join(HERE, name), encoding="utf-8").read()


if os.name == "posix":
    import tempfile
    for sh in ("install.sh", "build.sh"):
        line = [l for l in src(sh).splitlines() if l.startswith("for _v in $(env | sed")]
        check(len(line) == 1, "%s: one NJAE_ -> MOE_CACHE_ mirror line" % sh)
        if line:
            for env, want, what in (({"NJAE_REF": "v9"}, "v9", "only NJAE_REF set"), ({"NJAE_REF": "v9", "MOE_CACHE_REF": "old"}, "v9", "both set: NJAE wins"), ({"MOE_CACHE_REF": "old"}, "old", "only the old name set")):
                r = subprocess.run(["bash", "-c", line[0].split("   #")[0] + '; printf %s "${MOE_CACHE_REF:-}"'], capture_output=True, text=True, env=dict(os.environ, **env))
                check(r.stdout == want, "%s mirror: %s -> MOE_CACHE_REF=%s (got %r)" % (sh, what, want, r.stdout))
    ins = src("install.sh")
    pf = [l for l in ins.splitlines() if l.lstrip().startswith("printf '#!/bin/sh\\n%s\\nif [ -f %s ]")]
    check(len(pf) == 1, "install.sh: one line writes the Linux release shim")
    if pf:
        with tempfile.TemporaryDirectory() as td:
            shim = os.path.join(td, "shim")
            r = subprocess.run(["bash", "-c", 'REL_MARK="# m"; QENTRY="\'/nonexistent/entry.py\'"; QPY="\'/py/moe_cache.py\'"; NEWSHIM="%s"; %s' % (shim, pf[0].strip())], capture_output=True, text=True)
            check(r.returncode == 0 and os.path.exists(shim), "the Linux release shim is written")
            for env, ok, what in (({"NJAE_PYTHON": "/bin/echo"}, True, "NJAE_PYTHON picks the Python"), ({"MOE_CACHE_PYTHON": "/bin/echo"}, True, "the old MOE_CACHE_PYTHON still does"),
                                  ({"NJAE_PYTHON": "/bin/echo", "MOE_CACHE_PYTHON": "/bin/false"}, True, "both set: NJAE_PYTHON wins")):
                r = subprocess.run(["sh", shim], capture_output=True, text=True, env=dict(os.environ, **env))
                check((r.returncode == 0 and "moe_cache.py" in r.stdout) == ok, "Linux release shim: %s" % what)
ps = src("install.ps1")
i_set, i_py = ps.find("'if defined NJAE_PYTHON set \"MOE_CACHE_PYTHON=%NJAE_PYTHON%\"',"), ps.find("'set \"PY=%MOE_CACHE_PYTHON%\"',")
check(0 < i_set < i_py, "install.ps1: the written .cmd maps NJAE_PYTHON to MOE_CACHE_PYTHON before it reads MOE_CACHE_PYTHON")
check("or the old MOE_CACHE_PYTHON" in ps, "install.ps1: the .cmd comment names the old name correctly")
# ---- the patch-read names: exactly the MOE_CACHE_ names the patches read (critic-3 F1), the same in the three lists
import re as _re  # noqa: E402
pnames = set()
for dp, _d, fs in os.walk(os.path.join(HERE, "patches")):
    for fn in fs:
        if fn.endswith((".patch", ".py", ".cpp", ".tmpl")):
            pnames |= set(_re.findall(r"MOE_CACHE_([A-Z0-9_]*[A-Z0-9])", open(os.path.join(dp, fn), encoding="utf-8", errors="replace").read()))
hnames = set(_re.findall(r'"([A-Z_]+)"', _re.search(r"names\[\] = \{([^}]*)\}", src("src/njae_getenv.h")).group(1)))
check(pnames == set(njae_env.PATCH_READ) == set(nr.PATCH_READ) == hnames, "the patch-read names are the MOE_CACHE_ names the patches read, in njae_env.py, the tool and njae_getenv.h (patches: %s)" % sorted(pnames))
# ---- install.ps1 removes only pwsh 7's PSModulePath entries (S1)
m = _re.search(r"\$_ -notmatch '([^']*)'", ps)
check(bool(m), "install.ps1: the PSModulePath filter is there")
if m:
    rx = _re.compile(m.group(1).replace("(?i)", ""), _re.I)
    for p, hit in ((r"C:\Program Files\PowerShell\7\Modules", True), (r"C:\Users\u\Documents\PowerShell\Modules", True), (r"C:\Program Files\PowerShell\Modules", True),
                   (r"C:\Users\u\Documents\WindowsPowerShell\Modules", False), (r"C:\Windows\System32\WindowsPowerShell\v1.0\Modules", False), (r"C:\Program Files\WindowsPowerShell\Modules", False)):
        check(bool(rx.search(p)) == hit, "install.ps1 PSModulePath filter %s %s" % ("removes" if hit else "keeps", p))
import moe_cache_update  # noqa: E402
res = [moe_cache_update.verify_new({"kind": "linux", "prefix": "/nonexistent"}, "v0.4.0", "cmd", run=(lambda f: lambda *x, **k: type("R", (), {"returncode": 0, "stdout": f + "\n", "stderr": ""})())(f)) for f in ("moe-cache 0.4.0", "njae 0.4.0", "other 0.4.0")]
check("--version" not in res[0] and "--version" not in res[1] and "--version" in res[2], "update: verify_new accepts 'moe-cache X' and 'njae X' as line 1 and refuses another name")
# ---- the tool refuses where it must
r = subprocess.run([sys.executable, "tools/njae_rename.py", "apply", "--root", HERE], capture_output=True, text=True, cwd=HERE)
check(("changed: 0 files" in r.stdout) if r.returncode == 0 else bool(r.stderr.strip() or r.stdout.strip()), "apply on the finished tree changes nothing (or refuses with a message on a protected branch / dirty tree)")
print("FAIL: %d" % len(fails) if fails else "all ok")
sys.exit(1 if fails else 0)
