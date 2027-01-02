#!/usr/bin/env python3
"""RELEASE-1853 (NJAE rename, Tier 1): the rename tool's rules, the NJAE_* <-> MOE_CACHE_* alias, the `njae` command, and that the OLD spellings still work. No model, no network.
   python3 tests/njae_rename_test.py"""
import importlib.util
import os
import sys
if sys.argv[1:2] == ["--win-junction"]:      # LAUNCHER-1949: windows.yml runs this on a real Windows runner: a real junction, no mock
    import tempfile as _tf
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin"))
    import njae_migrate as _nm
    with _tf.TemporaryDirectory() as _d:
        _real = os.path.join(_d, "moe-cache"); os.makedirs(_real); open(os.path.join(_real, "api.key"), "w").write("k")
        _o = []
        _ok = _nm.make_link(_real, _o.append) == 0 and open(os.path.join(_d, "njae", "api.key")).read() == "k" and _nm.make_link(_real, _o.append) == 0 and _nm.remove_link(_real, _o.append) == 0 and os.path.isfile(os.path.join(_real, "api.key")) and not os.path.lexists(os.path.join(_d, "njae"))
        print("\n".join(_o)); print("junction: " + ("PASS" if _ok else "FAIL")); sys.exit(0 if _ok else 1)
import os
import subprocess
import sys

sys.dont_write_bytecode = True      # TOOLS-2017: the test must leave no file in the real tree, not even a __pycache__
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
             "--moe-cache-mib 512", "moe_cache_launch.py", "moe-cache.exe", "LLAMA_MOE_CACHE_WARMUP", "MOE_CACHE_DECODE_STATS=1"):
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
    e = dict(os.environ); e.update(env_extra or {}); e["PYTHONDONTWRITEBYTECODE"] = "1"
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
    pf = [l for l in ins.splitlines() if l.lstrip().startswith("printf '#!/bin/sh\\n%s\\nNJAE_INVOKED_AS=%s; export NJAE_INVOKED_AS\\nif [ -f %s ]") and l.rstrip().endswith('> "$NEWSHIM"')]
    check(len(pf) == 1, "install.sh: one line writes the Linux release shim")
    if pf:
        with tempfile.TemporaryDirectory() as td:
            shim = os.path.join(td, "shim")
            r = subprocess.run(["bash", "-c", 'REL_MARK="# m"; OLD_CMD=moe-cache; QENTRY="\'/nonexistent/entry.py\'"; QPY="\'/py/moe_cache.py\'"; NEWSHIM="%s"; %s' % (shim, pf[0].strip())], capture_output=True, text=True)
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
            pnames |= set(_re.findall(r"(?<![A-Za-z0-9_])MOE_CACHE_([A-Z0-9_]*[A-Z0-9])", open(os.path.join(dp, fn), encoding="utf-8", errors="replace").read()))
hnames = set(_re.findall(r'"([A-Z_]+)"', _re.search(r"names\[\] = \{([^}]*)\}", src("src/njae_getenv.h")).group(1)))
check(pnames == set(njae_env.PATCH_READ) == set(nr.PATCH_READ) == hnames, "the patch-read names are the MOE_CACHE_ names the patches read (left boundary: LLAMA_MOE_CACHE_* is llama.cpp's own), the same in njae_env.py, the tool and njae_getenv.h (patches: %s)" % sorted(pnames))
# ---- RELEASE-2063 C-bugs: a tool run on its own applies the NJAE_ aliases before it reads anything (the launcher does it at start; these entries never import it)
qg, gp = src("tools/quality_gate.py"), src("planner/gguf_plan.py")
i_m = qg.index("def main():")
check(0 < qg.index("njae_env.apply_aliases()", i_m) < qg.index("ap = argparse.ArgumentParser", i_m), "tools/quality_gate.py: main() applies the NJAE_ aliases before it parses arguments and reads the environment")
i_g = gp.index('if __name__ == "__main__":')
check(0 < gp.index("njae_env.apply_aliases()", i_g) < gp.index("fit_n_cpu_moe(p)", i_g), "planner/gguf_plan.py: the debugging CLI applies the NJAE_ aliases before it runs")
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
# TOOLS-2017: a test never rewrites the real tree. The real tree gets the read-only plan; apply runs on throwaway copies, and the real tree is compared before and after
# (status with the ignored files, and the hash of the diff, so a write to a file that was already modified is caught too).
import hashlib
import shutil
import tempfile as _tf
_NOBC = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
def _tree_state(root):
    st = subprocess.run(["git", "status", "--porcelain", "--ignored"], capture_output=True, text=True, cwd=root).stdout
    df = subprocess.run(["git", "diff"], capture_output=True, text=True, cwd=root).stdout
    return st, hashlib.sha256(df.encode("utf-8", "replace")).hexdigest()
_before = _tree_state(HERE)
def _rm(path):
    """Remove a throwaway copy. On Windows the files git writes under .git are read-only and a plain rmtree leaves the copy behind: each one is made writable and removed again,
    and a path that still cannot be removed is tried a few times before it is left, with the last error the system gave for it."""
    import stat
    import time
    last = {}
    def _force(func, p, *exc):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except OSError as e:
            last[p] = e
    for _try in range(4):
        last.clear()
        if sys.version_info >= (3, 12):
            shutil.rmtree(path, onexc=_force)
        else:
            shutil.rmtree(path, onerror=_force)
        if not os.path.exists(path):
            return
        time.sleep(0.5)
    print("  note: could not remove the throwaway copy " + path + "; it is left behind. Last errors: " + "; ".join(f"{p}: {e}" for p, e in list(last.items())[:3]))
r = subprocess.run([sys.executable, "tools/njae_rename.py", "plan", "--root", HERE], capture_output=True, text=True, cwd=HERE, env=_NOBC)
check(r.returncode == 0 and "would change: 0 files" in r.stdout, "plan on the real tree: nothing left to rename (read-only)")
_clone = _tf.mkdtemp(prefix="njae-rename-")
try:
    subprocess.run(["git", "clone", "-q", "--no-hardlinks", HERE, _clone], capture_output=True, text=True, check=True)
    r = subprocess.run([sys.executable, "tools/njae_rename.py", "apply", "--root", _clone, "--allow-protected"], capture_output=True, text=True, cwd=HERE, env=_NOBC)
    check(r.returncode == 0 and "changed: 0 files" in r.stdout, "apply on a throwaway clone of the finished tree changes nothing (" + (r.stdout.strip().splitlines() or [r.stderr.strip()])[-1][:80] + ")")
finally:
    _rm(_clone)
# apply on a small throwaway repo that still has the old names: they change there, the protected-branch refusal and --allow-protected work, the real tree stays
_old = _tf.mkdtemp(prefix="njae-rename-old-")
try:
    def _g(*a):
        return subprocess.run(["git"] + list(a), capture_output=True, text=True, cwd=_old)
    _g("init", "-q", "-b", "work"); _g("config", "user.email", "t@example.com"); _g("config", "user.name", "t"); _g("config", "core.autocrlf", "false")
    _readme = os.path.join(_old, "README.md")
    open(_readme, "w", newline="\n").write("Run: moe-cache launch m.gguf\nexport MOE_CACHE_SIZE_GIB=8\n")
    _g("add", "."); _g("commit", "-q", "-m", "x")
    _tool = [sys.executable, os.path.join(HERE, "tools", "njae_rename.py"), "apply", "--root", _old]
    r = subprocess.run(_tool, capture_output=True, text=True, env=_NOBC)
    check(r.returncode == 0 and "changed: 1 files" in r.stdout and open(_readme, newline="").read() == "Run: njae launch m.gguf\nexport NJAE_SIZE_GIB=8\n",
          "apply on a copy with old names: the command and the setting names change there")
    _g("checkout", "-q", "."); _g("checkout", "-q", "-b", "main")
    r = subprocess.run(_tool, capture_output=True, text=True, env=_NOBC)
    check(r.returncode != 0 and "protected" in (r.stdout + r.stderr) and "moe-cache launch" in open(_readme, newline="").read(), "apply on a protected branch (main) refuses and writes nothing")
    r = subprocess.run(_tool + ["--allow-protected"], capture_output=True, text=True, env=_NOBC)
    check(r.returncode == 0 and "NJAE_SIZE_GIB" in open(_readme, newline="").read(), "apply on a protected branch with --allow-protected goes through")
finally:
    _rm(_old)
check(_before == _tree_state(HERE), "the test left the real tree as it found it (status with ignored files, and the diff hash)")
# ---- LAUNCHER-1946: njae migrate is a report: classes, the stay list, and not one byte written
import hashlib
import tempfile
import njae_migrate as nm
OLDW, OLDE = "moe-cache", "MOE_CACHE_"      # bare words: the rename tool leaves them
sh = "#!/bin/sh\n" + OLDW + " launch m.gguf\ncd x && " + OLDW + "-server m.gguf\necho " + OLDW + " is fine\nexport " + OLDE + "SIZE_GIB=8\nexport " + OLDE + "DECODE_STATS=1\n" + "python3 /opt/" + OLDW + "/bin/moe_cache.py launch m.gguf\nexport " + OLDE + "API_KEY=x\n"
hs = {n: (o, w, c) for n, o, w, c, y in nm.scan_text(sh, shell=True, njae=True)}
check(hs[2] == (OLDW, "njae", "SAFE") and hs[3] == (OLDW + "-server", "njae-server", "SAFE"), "migrate: a command word at the start of a command (and after &&) is SAFE")
check(hs[4][2] == "CHECK" and hs[5][1] == "NJAE_SIZE_GIB" and hs[5][2] == "CHECK", "migrate: a word inside text and an env name are CHECK (both spellings work, others read the old one)")
check(hs[6][2] == "STAYS" and hs[6][1] == OLDE + "DECODE_STATS", "migrate: the one setting the patched llama-server reads under this prefix stays")
check([c for n, o, w, c, y in nm.scan_text(sh, shell=True, njae=True) if n == 7][0] == "CHECK" and hs[8][1] == "NJAE_API_KEY" and hs[8][2] == "CHECK", "migrate: a moe_cache.py call and the API key name are CHECK")
check(all(c != "SAFE" for n, o, w, c, y in nm.scan_text(sh, shell=True, njae=False)), "migrate: with no njae command on this machine nothing is SAFE")
check(all(c != "SAFE" for n, o, w, c, y in nm.scan_text(OLDW + " launch\n", shell=False, njae=True)), "migrate: a compose / yml / Dockerfile word is never SAFE")
check(not nm.scan_text("see github.com/IbrahimSiddiqui007/" + OLDW + "/releases and ~/.cache/" + OLDW + "/ui.json and " + OLDW + "-v0.4.0.tar.gz and " + OLDW + ".exe\n", shell=True, njae=True), "migrate: URLs, folders, file names and asset names are not hits")
def tree_hash(root):
    h = hashlib.sha256()
    for d, ds, fs in os.walk(root):
        ds.sort()
        for f in sorted(fs):
            p_ = os.path.join(d, f)
            h.update(p_.encode() + (os.readlink(p_).encode() if os.path.islink(p_) else open(p_, "rb").read()))
    return h.hexdigest()
f1 = ('echo "run; ' + OLDW + ' server"\n' + OLDW + ' launch a \\\n  ' + OLDW + '\ncat <<EOF\n' + OLDW + ' server\nEOF\n' + OLDW + '.conf\ncat ' + OLDW + '.conf\n' + OLDW + ' launch\n')
f1h = {n: c for n, o, w, c, y in nm.scan_text(f1, shell=True, njae=True)}
f2 = OLDW + " a <<A 3<<B\n" + OLDW + " first\nA\n" + OLDW + " second\nB\n" + OLDW + " after\n"
f2h = {n: c for n, o, w, c, y in nm.scan_text(f2, shell=True, njae=True)}
check(f2h.get(2) == "CHECK" and f2h.get(4) == "CHECK" and f2h.get(6) == "SAFE", "migrate: two here-documents on one line: both bodies are CHECK, the line after is SAFE (critic F2)")
f3 = "$s = @'\n" + OLDW + " server\n'@\n" + OLDW + " launch\n"
f3h = {n: c for n, o, w, c, y in nm.scan_text(f3, shell=True, njae=True)}
check(f3h.get(2) == "CHECK" and f3h.get(4) == "SAFE", "migrate: a PowerShell here-string body is CHECK (critic F2)")
check(f1h.get(1) == "CHECK" and f1h.get(3) == "CHECK" and f1h.get(5) == "CHECK" and 7 not in f1h and 8 not in f1h and f1h.get(9) == "SAFE" and f1h.get(2) == "SAFE",
      "migrate: inside quotes, a continued line and a here-document are CHECK; a file name (.conf) is no hit; a real command stays SAFE (critic F1)")
with tempfile.TemporaryDirectory() as tmp:
    proj, home = os.path.join(tmp, "proj"), os.path.join(tmp, "home")
    os.makedirs(os.path.join(proj, "sub")); os.makedirs(os.path.join(proj, "node_modules")); os.makedirs(os.path.join(home, ".config", "systemd", "user")); os.makedirs(os.path.join(home, ".cache", OLDW))
    open(os.path.join(proj, "run.sh"), "w").write(sh)
    open(os.path.join(proj, "sub", ".env"), "w").write(OLDE + "SIZE_GIB=4\n")
    open(os.path.join(proj, "node_modules", "x.sh"), "w").write(OLDW + " launch\n")          # skipped folder
    open(os.path.join(proj, "bin.sh"), "wb").write(b"\0\0" + OLDW.encode())                     # binary: skipped
    open(os.path.join(proj, "big.sh"), "w").write(("# " + OLDW + "\n") * 200000)                 # over 1 MiB: skipped
    os.symlink(os.path.join(proj, "run.sh"), os.path.join(proj, "link.sh"))                      # a symlink is not followed
    open(os.path.join(home, ".bashrc"), "w").write('export PATH="$HOME/.local/share/' + OLDW + '/current/bin:$PATH"\nexport ' + OLDE + 'SIZE_GIB=8\n')
    open(os.path.join(home, ".config", "systemd", "user", OLDW + "-on-demand.service"), "w").write("[Service]\n")
    shim = os.path.join(tmp, "bin", "njae"); os.makedirs(os.path.dirname(shim)); open(shim, "w").write("#!/bin/sh\n# " + OLDW + " command written by install.sh\nexec x\n"); os.chmod(shim, 0o755)
    before = tree_hash(tmp)
    lines = []
    env = {"HOME": home}
    real_home = os.environ.get("HOME"); os.environ["HOME"] = home
    try:
        rc = nm.run(["--dir", proj], environ=env, out=lines.append, which=lambda n: shim if n == "njae" else None)
    finally:
        os.environ["HOME"] = real_home
    txt = "\n".join(lines)
    check(rc == 0 and tree_hash(tmp) == before, "migrate: a run changes nothing (the whole tree hashes the same)")
    check("run.sh:2" in txt and "SAFE" in txt and "sub/.env:1" in txt.replace(os.sep, "/"), "migrate --dir: finds the script and the .env with file:line")
    check("node_modules" not in txt and "bin.sh" not in txt and "big.sh" not in txt and "link.sh" not in txt, "migrate --dir: skips node_modules, binaries, files over 1 MiB and symlinks")
    check(".bashrc:2" in txt and "PATH folder" in txt and "login item" in txt and "STAYS" in txt, "migrate: own places: the rc export is CHECK, the PATH folder, the login unit and the cache folder STAY")
    import json as _j
    jl = []
    nm.run(["--dir", proj, "--json"], environ=env, out=jl.append, which=lambda n: shim if n == "njae" else None)
    doc = _j.loads("\n".join(jl))
    check(doc["writes"] == 0 and doc["counts"]["SAFE"] >= 2 and doc["files_looked_at"] == 2, "migrate --json: counts, 2 project files looked at, writes: 0")
    # a start-up file that is a link (stow, chezmoi) is read through the link
    os.rename(os.path.join(home, ".bashrc"), os.path.join(tmp, "dot-bashrc")); os.symlink(os.path.join(tmp, "dot-bashrc"), os.path.join(home, ".bashrc"))
    ln = []
    os.environ["HOME"] = home
    try:
        nm.run([], environ=env, out=ln.append, which=lambda n: shim if n == "njae" else None)
    finally:
        os.environ["HOME"] = real_home
    check(any(".bashrc:2" in x for x in ln), "migrate: a symlinked ~/.bashrc is read through the link")
    check(nm.run(["--dir", os.path.join(tmp, "nope")], environ=env, out=lines.append) == 2 and nm.run(["--apply"], environ=env, out=lines.append) == 2, "migrate: a missing folder and an unknown option (--apply is not in this version) exit 2")
# ---- LAUNCHER-1947: the once-a-day notice
import io as _io
class _Tty(_io.StringIO):
    def isatty(self): return True
class _NoTty(_io.StringIO):
    def isatty(self): return False
with tempfile.TemporaryDirectory() as cd_:
    cdir = os.path.join(cd_, "cache"); os.makedirs(cdir)
    def note(args, out=None, err=None, env=None, cache=cdir, now=None, which=lambda n: "/x/njae"):
        e = _io.StringIO() if err is None else err
        r = nm.maybe_notice(args, cache, environ=env or {}, stdout=_Tty() if out is None else out, stderr=e, which=which, now=now)
        return r, e.getvalue()
    r, txt = note(["launch", "m.gguf"])
    check(r and txt.startswith("njae: " + OLDW + " is now njae; run `njae migrate`") and "NJAE_NO_NOTICE=1" in txt and os.path.isfile(os.path.join(cdir, "njae-notice")), "notice: shown on a terminal for a person's command, and the marker is written")
    r, txt = note(["launch"])
    check(not r and not txt, "notice: not again within 24 hours")
    import time as _t
    r, txt = note(["launch"], now=_t.time() + 25 * 3600)
    check(r, "notice: again after 24 hours")
    os.remove(os.path.join(cdir, "njae-notice"))
    check(not note(["launch"], out=_NoTty())[0], "notice: never when stdout is not a terminal (a pipe, a script)")
    check(not note(["launch"], env={"NJAE_NO_NOTICE": "1"})[0], "notice: NJAE_NO_NOTICE=1 silences it")
    for a in (["key"], ["server", "m"], ["on-demand"], ["ui"], ["--version"], ["launch", "--json"], []):
        check(not note(a)[0], "notice: not for %r (a script reads it, or it is not a command a person runs)" % (a,))
    check(not nm.maybe_notice(["launch"], cdir, environ={}, stdout=None, stderr=_io.StringIO()) and not nm.maybe_notice(["launch"], cdir, environ={}, stdout=_Tty(), stderr=None), "notice: no stdout or stderr (pythonw, a daemon): nothing, no error")
    check(not os.path.isfile(os.path.join(cdir, "njae-notice")) and not note(["launch"], cache=os.path.join(cd_, "none"))[0] and not os.path.exists(os.path.join(cd_, "none")), "notice: a missing cache folder is never created")
    r, txt = note(["launch"], which=lambda n: None)
    check(r and "`" + OLDW + " migrate`" in txt, "notice: without an njae command it names the old command's migrate (an install with no njae on PATH)")
    out_ = []
    check(nm.run(["--no-notice"], cache_dir=cdir, out=out_.append) == 0 and open(os.path.join(cdir, "njae-notice")).read().strip() == "off" and not note(["launch"], now=_t.time() + 99 * 3600)[0], "notice: `njae migrate --no-notice` remembers off for good")
    out_ = []
    check(nm.run(["--no-notice"], cache_dir=os.path.join(cd_, "none"), out=out_.append) == 0 and not os.path.exists(os.path.join(cd_, "none")) and "NJAE_NO_NOTICE=1" in out_[0], "notice: --no-notice with no cache folder creates nothing and names the environment switch")
# ---- LAUNCHER-1948: --apply changes only the SAFE words, keeps a copy of every file, and --undo puts them back
with tempfile.TemporaryDirectory() as ap:
    proj, cache = os.path.join(ap, "proj"), os.path.join(ap, "cache")
    os.makedirs(proj); os.makedirs(cache)
    shim_ = os.path.join(ap, "njae"); open(shim_, "w").write("#!/bin/sh\n# " + OLDW + " command written by install.sh\n"); os.chmod(shim_, 0o755)
    wh = lambda n: shim_ if n == "njae" else None
    def put(name, data, mode=None):
        pth = os.path.join(proj, name); open(pth, "wb").write(data)
        if mode: os.chmod(pth, mode)
        return pth
    run_sh = put("run.sh", ("#!/bin/sh\n" + OLDW + " launch m.gguf\necho " + OLDW + " is fine\nexport " + OLDE + "SIZE_GIB=8\n").encode(), 0o755)
    bat = put("go.bat", ("@echo off\r\ncall " + OLDW + " launch\r\necho " + OLDW + " done\r\n").encode())
    env_f = put(".env", (OLDE + "SIZE_GIB=8\n" + OLDW + " launch\n").encode())
    badu = put("latin.sh", b"\xe9 " + OLDW.encode() + b" launch\n")
    hl_a = put("hl.sh", (OLDW + " launch\n").encode()); os.link(hl_a, os.path.join(proj, "hl2.sh"))
    orig = {k: open(k, "rb").read() for k in (run_sh, bat, env_f, badu, hl_a)}
    lines = []
    rc = nm.run(["--dir", proj, "--apply", "--yes"], environ={}, out=lines.append, which=wh, cache_dir=cache)
    txt = "\n".join(lines)
    check(rc == 0 and open(run_sh).read() == "#!/bin/sh\nnjae launch m.gguf\necho " + OLDW + " is fine\nexport " + OLDE + "SIZE_GIB=8\n", "apply: only the command word at the start of a command changed (the text word and the env name did not)")
    check(os.stat(run_sh).st_mode & 0o777 == 0o755, "apply: the +x bit is kept")
    check(open(bat, "rb").read() == b"@echo off\r\ncall njae launch\r\necho " + OLDW.encode() + b" done\r\n", "apply: a .bat keeps its CRLF line endings")
    check(open(env_f, "rb").read() == orig[env_f] and open(badu, "rb").read() == orig[badu], "apply: a .env and a file that is not UTF-8 are not touched")
    check(open(hl_a, "rb").read() == orig[hl_a] and "hard link" in txt, "apply: a hard-linked file is skipped and named")
    import re as _re2
    m_ = _re2.search(r"njae migrate --undo (\S+)", txt)
    rid = m_.group(1) if m_ else ""
    rdir = os.path.join(cache, "njae-migrate", rid)
    check(bool(rid) and os.path.isfile(os.path.join(rdir, "journal.json")) and os.stat(os.path.join(rdir, "0.orig")).st_mode & 0o077 == 0, "apply: the run has a journal and a private copy of each file in the cache folder")
    check(not [f for f in os.listdir(proj) if f.endswith((".bak", ".bak-njae", ".orig"))], "apply: no backup file is left beside the project's files")
    lines2 = []
    check(nm.run(["--dir", proj, "--apply", "--yes"], environ={}, out=lines2.append, which=wh, cache_dir=cache) == 0 and "nothing to change" in "\n".join(lines2), "apply: a second run finds nothing left to change")
    lines3 = []
    check(nm.run(["--undo", rid], environ={}, out=lines3.append, cache_dir=cache) == 0 and open(run_sh, "rb").read() == orig[run_sh] and open(bat, "rb").read() == orig[bat] and os.stat(run_sh).st_mode & 0o777 == 0o755, "undo: the files are byte-identical again, the mode too")
    nm.run(["--dir", proj, "--apply", "--yes"], environ={}, out=lambda x: None, which=wh, cache_dir=cache)
    rid2 = sorted(os.listdir(os.path.join(cache, "njae-migrate")))[-1]
    open(run_sh, "a").write("# my own edit\n")
    lines4 = []
    rc4 = nm.run(["--undo", rid2], environ={}, out=lines4.append, cache_dir=cache)
    check(rc4 == 1 and open(run_sh).read().endswith("# my own edit\n") and "changed after this run" in "\n".join(lines4) and open(bat, "rb").read() == orig[bat], "undo: a file you changed since is left alone and named; the others are restored")
    check(nm.run(["--undo", "nope"], environ={}, out=lines4.append, cache_dir=cache) == 2, "undo: an unknown run exits 2")
    l5 = []
    check(nm.run(["--dir", proj, "--apply", "--yes"], environ={}, out=l5.append, which=lambda n: None, cache_dir=cache) == 2, "apply: with no njae command on this machine nothing is applied")
    check(nm.run(["--dir", proj, "--apply", "--yes"], environ={}, out=l5.append, which=wh, cache_dir=os.path.join(ap, "none")) == 2 and not os.path.exists(os.path.join(ap, "none")), "apply: with no cache folder it refuses and creates nothing")
    check(nm.run(["--dir", proj, "--apply"], environ={}, out=l5.append, which=wh, cache_dir=cache, tty=False) == 2 and nm.run(["--apply", "--yes"], environ={}, out=l5.append, which=wh, cache_dir=cache) == 2, "apply: no --yes and no terminal, or no --dir: refused")
    ans = []
    check(nm.run(["--dir", proj, "--apply"], environ={}, out=l5.append, which=wh, cache_dir=cache, tty=True, ask=lambda q: ans.append(q) or "n") == 0 and ans, "apply: answering n changes nothing")
# critic-3 on M4: njae's own folders are never walked; one failing file does not stop the run; a journal that is not ours is refused; a forged path outside the roots is refused
with tempfile.TemporaryDirectory() as bp:
    home_, cache_ = os.path.join(bp, "home"), os.path.join(bp, "home", ".cache", OLDW)
    pfx_ = os.path.join(home_, "share", "pfx"); os.makedirs(os.path.join(pfx_, "versions", "k", "tools")); os.makedirs(cache_); os.makedirs(os.path.join(home_, "proj"))
    open(os.path.join(pfx_, ".installed"), "w").write("version=1\nprefix=" + pfx_ + "\n")
    open(os.path.join(pfx_, "versions", "k", "tools", "x.sh"), "w").write(OLDW + " launch\n")
    open(os.path.join(cache_, "y.sh"), "w").write(OLDW + " launch\n")
    open(os.path.join(home_, "proj", "z.sh"), "w").write(OLDW + " launch\n")
    shim2 = os.path.join(bp, "njae"); open(shim2, "w").write("#!/bin/sh\n# " + OLDW + " command written by install.sh\n"); os.chmod(shim2, 0o755)
    wh2 = lambda n: shim2 if n == "njae" else None
    l_ = []
    nm.run(["--dir", home_, "--apply", "--yes"], environ={}, out=l_.append, which=wh2, cache_dir=cache_)
    check(open(os.path.join(pfx_, "versions", "k", "tools", "x.sh")).read().startswith(OLDW) and open(os.path.join(cache_, "y.sh")).read().startswith(OLDW) and open(os.path.join(home_, "proj", "z.sh")).read().startswith("njae"), "apply: --dir above njae's install prefix and cache folder edits the project only, never njae's own files")
    lr = []
    nm.run(["--dir", home_], environ={}, out=lr.append, which=wh2, cache_dir=cache_)
    check("x.sh" not in "\n".join(lr) and "y.sh" not in "\n".join(lr), "report: njae's own folders are not walked either")
    rid3 = sorted(os.listdir(os.path.join(cache_, "njae-migrate")))[-1]
    jf = os.path.join(cache_, "njae-migrate", rid3, "journal.json")
    import json as _j2
    doc_ = _j2.load(open(jf)); doc_["files"][0]["file"] = os.path.join(bp, "elsewhere.sh"); open(os.path.join(bp, "elsewhere.sh"), "w").write("x\n")
    _j2.dump(doc_, open(jf, "w")); lf = []
    check(nm.run(["--undo", rid3], environ={}, out=lf.append, cache_dir=cache_) == 1 and "outside the folders" in "\n".join(lf) and open(os.path.join(bp, "elsewhere.sh")).read() == "x\n", "undo: a journal naming a file outside the run's folders is refused for that file")
    os.chmod(os.path.dirname(jf), 0o777); lf = []
    check(nm.run(["--undo", rid3], environ={}, out=lf.append, cache_dir=cache_) == 2 and "not yours alone" in "\n".join(lf), "undo: a run folder that others can write is refused")
    os.chmod(os.path.dirname(jf), 0o700)
    ro = os.path.join(home_, "proj2"); os.makedirs(ro); open(os.path.join(ro, "a.sh"), "w").write(OLDW + " launch\n"); open(os.path.join(ro, "b.sh"), "w").write(OLDW + " launch\n")
    import unittest.mock as _mk
    real_replace = os.replace
    def flaky(a_, b_):
        if str(b_).endswith("a.sh"):
            raise PermissionError("locked")
        return real_replace(a_, b_)
    lf = []
    with _mk.patch("os.replace", flaky):
        rcf = nm.run(["--dir", ro, "--apply", "--yes"], environ={}, out=lf.append, which=wh2, cache_dir=cache_)
    tf = "\n".join(lf)
    check(rcf == 1 and "could not be written" in tf and "njae migrate --undo" in tf and open(os.path.join(ro, "b.sh")).read().startswith("njae") and open(os.path.join(ro, "a.sh")).read().startswith(OLDW), "apply: one file that cannot be written is named and skipped; the others are edited and the undo line is printed")
# critic-3 F3/F4 on M4
with tempfile.TemporaryDirectory() as qp:
    cache3 = os.path.join(qp, "cache"); os.makedirs(cache3)
    prj = os.path.join(qp, "proj"); os.makedirs(os.path.join(prj, "sub")); open(os.path.join(prj, "sub", ".installed"), "w").write("")     # a Makefile stamp, not njae's record
    open(os.path.join(prj, "sub", "a.sh"), "w").write(OLDW + " launch\n")
    pfx3 = os.path.join(prj, "pfx"); os.makedirs(os.path.join(pfx3, "versions")); open(os.path.join(pfx3, ".installed"), "w").write("version=1\nprefix=" + pfx3 + "\n"); open(os.path.join(pfx3, "b.sh"), "w").write(OLDW + " launch\n")
    sh3 = os.path.join(qp, "njae"); open(sh3, "w").write("#!/bin/sh\n# " + OLDW + " command written by install.sh\n"); os.chmod(sh3, 0o755)
    wh3 = lambda n: sh3 if n == "njae" else None
    l3 = []
    nm.run(["--dir", prj, "--apply", "--yes"], environ={}, out=l3.append, which=wh3, cache_dir=cache3)
    check(open(os.path.join(prj, "sub", "a.sh")).read().startswith("njae") and open(os.path.join(pfx3, "b.sh")).read().startswith(OLDW) and "skipped " + pfx3 in "\n".join(l3), "apply: a bare .installed stamp does not hide a project folder; a real install prefix is left out and named")
    lr3 = []
    nm.run(["--dir", prj], environ={}, out=lr3.append, which=wh3, cache_dir=cache3)
    check("skipped " + pfx3 in "\n".join(lr3) and "b.sh" not in "\n".join(lr3), "report: the real install prefix is left out and named, its files are not listed")
    open(os.path.join(prj, "sub", "c.sh"), "w").write(OLDW + " launch\n")
    import unittest.mock as _mk3
    real3 = os.replace
    l4 = []
    with _mk3.patch("os.replace", lambda a_, b_: (_ for _ in ()).throw(PermissionError("locked")) if str(b_).endswith(".sh") else real3(a_, b_)):
        rc4 = nm.run(["--dir", os.path.join(prj, "sub"), "--apply", "--yes"], environ={}, out=l4.append, which=wh3, cache_dir=cache3)
    check(rc4 == 1 and "could not be written; nothing was changed" in "\n".join(l4), "apply: when every write fails it says so and exits 1 (not 'nothing to change')")
# ---- LAUNCHER-1949: the njae folder is a link to the real folder
with tempfile.TemporaryDirectory() as lk:
    base = os.path.join(lk, "cache"); real = os.path.join(base, OLDW); os.makedirs(real)
    open(os.path.join(real, "api.key"), "w").write("k\n"); ll = []
    check(nm.make_link(os.path.join(base, "nope"), ll.append) == 0 and not os.path.exists(os.path.join(base, "njae")) and "nothing to link" in ll[0], "link: with no cache folder nothing is made")
    ll = []
    check(nm.make_link(real, ll.append) == 0 and os.path.islink(os.path.join(base, "njae")) and os.readlink(os.path.join(base, "njae")) == OLDW and open(os.path.join(base, "njae", "api.key")).read() == "k\n", "link: njae is a relative link to the real folder and reaches its files")
    check(os.path.isdir(real) and not os.path.islink(real) and os.listdir(real) == ["api.key"], "link: the real folder is not renamed, moved or changed")
    ll = []
    check(nm.make_link(real, ll.append) == 0 and "already points" in ll[0], "link: a second run is a no-op")
    ll = []
    check(nm.run(["--dir", lk], environ={"XDG_CACHE_HOME": base}, out=ll.append, cache_dir=real, which=lambda n: None) == 0, "link: the report still runs")
    ll = []
    check(nm.remove_link(real, ll.append) == 0 and not os.path.lexists(os.path.join(base, "njae")) and os.path.isdir(real), "unlink: removes the link, the folder stays")
    os.makedirs(os.path.join(base, "njae")); open(os.path.join(base, "njae", "mine"), "w").write("x")
    ll = []
    check(nm.make_link(real, ll.append) == 1 and nm.remove_link(real, ll.append) == 1 and open(os.path.join(base, "njae", "mine")).read() == "x", "link / unlink: a real folder called njae is named and never touched")
    import shutil as _sh
    _sh.rmtree(os.path.join(base, "njae")); os.symlink("elsewhere", os.path.join(base, "njae"))
    check(nm.make_link(real, ll.append) == 1 and nm.remove_link(real, ll.append) == 1 and os.readlink(os.path.join(base, "njae")) == "elsewhere", "link / unlink: another link called njae is left alone")
    os.unlink(os.path.join(base, "njae"))
    # a junction reads back with a \\?\ or \??\ prefix and Windows realpath keeps it: both must match the plain path, either side, and a different path must not
    _orig_link_target = nm.link_target
    for pre in ("\\\\?\\", "\\??\\"):
        for a_pre, b_pre in ((pre, ""), ("", pre)):
            nm.link_target = lambda p, _t=a_pre + "/u/moe-cache": _t
            check(nm._same("/u/njae", b_pre + "/u/moe-cache", real=lambda x: x), "link: the prefix %r on the %s side still matches the plain path" % (pre, "link" if a_pre else "folder"))
        nm.link_target = lambda p, _t=pre + "/u/other": _t
        check(not nm._same("/u/njae", "/u/moe-cache", real=lambda x: x), "link: the prefix %r with a different path does not match" % pre)
    # agy 29960530: ntpath.realpath prepends a drive letter to a string that still carries the NT prefix, so the prefix goes off BEFORE realpath; and the UNC form
    # \\?\UNC\srv\share (what a junction on a share reads back as) is the plain \\srv\share
    _drive = lambda x: ("C:" + x) if x.startswith(("\\\\?\\", "\\??\\")) else x
    for pre in ("\\\\?\\", "\\??\\"):
        nm.link_target = lambda p, _t=pre + "/u/moe-cache": _t
        check(nm._same("/u/njae", "/u/moe-cache", real=_drive), "link: a realpath that puts a drive in front of a prefixed path (ntpath) still matches: the prefix goes first (%r)" % pre)
        nm.link_target = lambda p, _t=pre + "UNC\\srv\\share\\moe-cache": _t
        check(nm._same("/u/njae", "\\\\srv\\share\\moe-cache", real=lambda x: x), "link: %rUNC\\... is the plain \\\\srv\\... path" % pre)
        check(not nm._same("/u/njae", "\\\\srv\\share\\other", real=lambda x: x), "link: %rUNC\\... with another share folder does not match" % pre)
    # agy follow-up N1: a junction to a \\?\Volume{GUID}\ target (a volume with no drive letter) must keep its prefix: stripped, it would read as a relative path
    for pre in ("\\\\?\\", "\\??\\"):
        vol = pre + "Volume{1b2c3d4e-0000-0000-0000-100000000000}\\u\\moe-cache"
        check(nm._strip_nt_prefix(vol) == vol, "link: a %rVolume{...} target keeps its prefix (stripped it would lose its root)" % pre)
        nm.link_target = lambda p, _t=vol: _t
        check(nm._same("/u/njae", vol, real=lambda x: x), "link: the same Volume{...} folder on both sides matches (%r)" % pre)
        check(not nm._same("/u/njae", "/u/moe-cache", real=lambda x: x), "link: a Volume{...} target does not match a plain folder (%r)" % pre)
        check(not nm._same("/u/njae", vol.replace("1b2c", "ffff"), real=lambda x: x), "link: another volume's folder does not match (%r)" % pre)
    check(nm._strip_nt_prefix("\\\\?\\C:\\u") == "C:\\u", "link: a drive-letter target still loses its prefix")
    nm.link_target = _orig_link_target      # put the module's own function back (the loop shadowed it with lambdas)
    check(nm.link_target is _orig_link_target, "link: the module's own link_target is restored after the prefix checks")
    calls = []
    class _R:
        returncode = 0; stdout = ""; stderr = ""
    nm.make_link(real, lambda x: None, windows=True, run=lambda cmd, **k: calls.append(cmd) or _R())
    check(calls and calls[0][0].replace("\\", "/").lower().endswith("system32/cmd.exe") and calls[0][1:5] == ["/d", "/c", "mklink", "/J"] and calls[0][5] == os.path.join(base, "njae") and calls[0][6] == real, "link on Windows: mklink /J through cmd.exe by full path, link name then the real folder")
# ---- RELEASE-2063 R0a: the Tier-2 tool works on the syntax tree: whole names and messages are rewritten, the rest is listed, nothing else moves
T2SRC = '''import os
a = os.environ.get("MOE_CACHE_A_ONE", "")
b = os.environ["MOE_CACHE_B_TWO"]
TABLE = (("MOE_CACHE_C_THREE", "1"), {"MOE_CACHE_D_FOUR": 2})
print("njae: set MOE_CACHE_E_FIVE to 1 or MOE_CACHE_DECODE_STATS=1")
KEEP = ("MOE_CACHE_DECODE_STATS", "MOE_CACHE_CXXFLAGS", "MOE_CACHE_TEST_MUTANT_X", "LLAMA_MOE_CACHE_WARMUP", "XMOE_CACHE_GLUED")
f1 = f"{a} MOE_CACHE_F_SIX={b}"
rx = r"MOE_CACHE_G_(\\d+)"
sh = "echo $MOE_CACHE_H_EIGHT done"
pre = [k for k in os.environ if k.startswith("MOE_CACHE_")]
'''
new_src, n_edits, hand_sites = nr.env_transform(T2SRC)
check(n_edits == 5 and 'os.environ.get("NJAE_A_ONE", "")' in new_src and 'os.environ["NJAE_B_TWO"]' in new_src and '(("NJAE_C_THREE", "1"), {"NJAE_D_FOUR": 2})' in new_src,
      "env-apply: whole-string names (a read, a subscript, a table, a dict key) become NJAE_ (%d edits)" % n_edits)
check('"njae: set NJAE_E_FIVE to 1 or MOE_CACHE_DECODE_STATS=1"' in new_src, "env-apply: a message gets the new words and keeps the one name the patched llama-server reads")
check('KEEP = ("MOE_CACHE_DECODE_STATS", "MOE_CACHE_CXXFLAGS", "MOE_CACHE_TEST_MUTANT_X", "LLAMA_MOE_CACHE_WARMUP", "XMOE_CACHE_GLUED")' in new_src,
      "env-apply: build names, test macros, llama.cpp's LLAMA_MOE_CACHE_* and a glued name stay")
check('f"{a} MOE_CACHE_F_SIX={b}"' in new_src and 'r"MOE_CACHE_G_(\\d+)"' in new_src and "$MOE_CACHE_H_EIGHT" in new_src and 'startswith("MOE_CACHE_")' in new_src,
      "env-apply: an f-string, a raw regex, a shell variable and a prefix matcher are left as they are")
check(sorted(t for _l, t in hand_sites if "F_SIX" in t or "G_" in t or "H_EIGHT" in t) != [] and len(hand_sites) == 4, "env-plan: exactly the f-string, the raw regex, the shell variable and the prefix matcher are listed for a hand check (%d)" % len(hand_sites))
check(nr.env_transform(new_src)[1] == 0 and compile(new_src, "t2.py", "exec") is not None, "env-apply: a second run changes nothing and the result compiles")
u_src = 'x = os.environ.get("MOE_CACHE_ÄÖ_X", "é")  # ünï\ny = "MOE_CACHE_U_SEVEN"\n'
check(nr.env_transform(u_src)[0] == 'x = os.environ.get("MOE_CACHE_ÄÖ_X", "é")  # ünï\ny = "NJAE_U_SEVEN"\n', "env-apply: non-ASCII text on the same lines is not shifted (byte offsets)")
import subprocess as _sp, tempfile as _tf
with _tf.TemporaryDirectory() as _d:
    _sp.run(["git", "init", "-q", _d], check=True)
    os.makedirs(os.path.join(_d, "bin"))
    open(os.path.join(_d, "bin", "t.py"), "w", encoding="utf-8", newline="").write(T2SRC.replace('startswith("MOE_CACHE_")', 'startswith(("NJAE_", "MOE_CACHE_"))'))
    open(os.path.join(_d, "bin", "bad.py"), "w", encoding="utf-8").write('x = "MOE_CACHE_Z_X"\n  def(\n')
    _sp.run(["git", "-C", _d, "add", "."], check=True)
    _ch, _hd, _nm, _fl, _pr, _up = nr.env_run(_d, write=True)
    check(_ch == {"bin/t.py": 5} and _up == ["bin/bad.py"] and "does not parse" in _hd["bin/bad.py"][0][1] and "MOE_CACHE_" in open(os.path.join(_d, "bin", "t.py"), encoding="utf-8").read(),
          "env-apply: a file that does not parse is listed and NOTHING is written, not even the other file (%s)" % _ch)
check(nr.main(["env-plan"]) == 0, "env-plan runs on this tree (nothing written)")
# ---- RELEASE-2063 R0g: the test harness can guard the setting names (off by default: the guard is tried in a CHILD interpreter, this suite's own os.environ is never replaced)
_G_CHILD = r"""
import os, sys
sys.path.insert(0, os.path.abspath(sys.argv[1])); sys.path.insert(0, os.path.abspath(sys.argv[2]))
import suite_loader as sl, njae_env
MOD_NAME = "MOE_CACHE_R0G_MODLEVEL"
g = sl.env_guard()
def lit_get(): return os.environ.get("MOE_CACHE_R0G_X")
def lit_set(): os.environ["NJAE_R0G_Y"] = "1"
def lit_in(): return "MOE_CACHE_R0G_Z" in os.environ
def built():
    p = "MOE_CACHE_"
    return os.environ.get(p + "R0G_W")
def split(): return os.environ.get("MOE_" "CACHE_R0G_V")
def via_module_constant(): return os.environ.get(MOD_NAME)
def copy(): return bool(dict(os.environ)) and bool(list(os.environ)) and os.environ.copy() is not None and os.environ.get("PATH") is not None
def raised(f):
    try:
        f(); return False
    except sl.EnvGuardError:
        return True
print([raised(f) for f in (lit_get, lit_set, lit_in, built, split)])
print(copy())
print(njae_env.getenv("MOE_CACHE_R0G_X", "d") == "d" and njae_env.getenv("NJAE_R0G_X", "d") == "d")
print(os.environ is g and os.environ.get("PATH") is not None)
print(raised(via_module_constant))      # the known limit: a name held in a module-level constant is not a constant of the calling function
"""
import subprocess as _sp3
_r = _sp3.run([sys.executable, "-c", _G_CHILD, os.path.join(os.path.abspath(HERE), "tests"), os.path.join(os.path.abspath(HERE), "bin")], capture_output=True, text=True, timeout=120)
_lines = _r.stdout.strip().splitlines()
check(_r.returncode == 0 and _lines[:1] == ["[True, True, True, True, True]"], "env guard: a read, a write, a test, a name built from the prefix constant and a name split by the compiler raise (%s %s)" % (_lines[:1], _r.stderr[-200:]))
check(_lines[1:2] == ["True"], "env guard: dict(os.environ), iteration, copy() and a plain variable stay allowed")
check(_lines[2:3] == ["True"], "env guard: bin/njae_env.py itself may read either spelling")
check(_lines[3:4] == ["True"], "env guard: it is a copy of the real environment installed as os.environ")
check(_lines[4:5] == ["False"], "env guard: the known limit holds (a name read through a module-level constant is NOT caught); if this turns True the docstring and the notes change")
check(not hasattr(os.environ, "_check"), "env guard: this suite's own os.environ is the real one (the guard is off unless a case asks for it)")
# ---- RELEASE-2063 R0a, critic eb046177: a name built from the prefix or split in the source is listed; a name coupled to a pattern is not rewritten alone; two-phase write; refusals; env-verify
_cat = 'a = os.environ.get("MOE_CACHE_" "SPLIT_ONE")\nb = "MOE_CACHE_" + "PLUS_TWO"\nc = [k for k in os.environ if k.startswith("MOE_CACHE_")]\n'
_cat_new, _cat_n, _cat_hand = nr.env_transform(_cat)
check(_cat_new == _cat and _cat_n == 0 and [h[0] for h in _cat_hand] == [1, 2, 3], "env-plan: a split literal, a name built with + and a prefix matcher are listed (lines %s) and nothing is rewritten" % [h[0] for h in _cat_hand])
_prod = 'import re\ndef env_in_line(line):\n    return dict(re.findall(r"(?:MOE_CACHE|GGML)_([A-Z_]+)=(\\S+)", line))\n'
_prod_ok = 'import re\ndef env_in_line(line):\n    return dict(re.findall(r"(?:NJAE|MOE_CACHE|GGML)_([A-Z_]+)=(\\S+)", line))\n'
check([x[0] for x in nr.env_scan(_prod)[2]] == [3] and nr.env_scan(_prod_ok)[2] == [] and nr.env_scan('ENV_PREFIX = ("MOE_CACHE_", "GGML_")\n')[2] != [] and nr.env_scan('ENV_PREFIX = ("NJAE_", "MOE_CACHE_")\n')[2] == [],
      "env-plan: a statement holding the prefix (regex, tuple) is a producer to update until it also names NJAE")
# every consumer form the critic named (a two-step lookup, a subscript of a wrapped call, `in`, a comprehension, a dict literal compared with the output) is covered by ONE rule: apply is refused while a producer is left
_forms = {"two-step": 'e = env_in_line(line)\nsize = e.get("MOE_CACHE_SIZE_GIB")\n', "wrapped subscript": 'size = dict(env_in_line(line))["MOE_CACHE_SIZE_GIB"]\n', "in": 'ok = "MOE_CACHE_SIZE_GIB" in env_in_line(line)\n',
          "comprehension": 'v = [env_in_line(l).get("MOE_CACHE_SIZE_GIB") for l in lines]\n', "dict literal": 'assert env_in_line(line) == {"MOE_CACHE_SIZE_GIB": "auto"}\n'}
def _mkrepo(d, files, branch="work"):
    _sp2.run(["git", "init", "-q", "-b", branch, d], check=True)
    for nm, tx in files.items():
        os.makedirs(os.path.dirname(os.path.join(d, nm)) or d, exist_ok=True)
        open(os.path.join(d, nm), "w", encoding="utf-8", newline="").write(tx)
    _sp2.run(["git", "add", "."], cwd=d, check=True)
    _sp2.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"], cwd=d, check=True)
import subprocess as _sp2, tempfile as _tf2
for _nm_, _src_ in _forms.items():
    with _tf2.TemporaryDirectory() as _d:
        _mkrepo(_d, {"bin/p.py": _prod, "bin/c.py": _src_})
        _r = nr.env_run(_d, write=True)
        check(_r[4] != {} and open(os.path.join(_d, "bin", "c.py"), encoding="utf-8").read() == _src_ and open(os.path.join(_d, "bin", "p.py"), encoding="utf-8").read() == _prod,
              "env-apply: with the producer not updated nothing is written; consumer form '%s' stays as it was" % _nm_)
        _rc = nr.main(["env-apply", "--root", _d])
        check(_rc == 1, "env-apply: exit 1 and a 'refused' list while a producer is left (%s)" % _nm_)
    with _tf2.TemporaryDirectory() as _d:
        _mkrepo(_d, {"bin/p.py": _prod_ok, "bin/c.py": _src_})
        _r = nr.env_run(_d, write=True)
        check(_r[4] == {} and "NJAE_SIZE_GIB" in open(os.path.join(_d, "bin", "c.py"), encoding="utf-8").read(), "env-apply: with the producer updated the consumer form '%s' is renamed" % _nm_)
with _tf2.TemporaryDirectory() as _d:
    _mkrepo(_d, {"bin/a.py": 'x = os.environ.get("MOE_CACHE_A")\n', "bin/b.py": 'y = os.environ.get("MOE_CACHE_B")\n'})
    _real_compile = nr.__dict__.get("compile")
    nr.compile = lambda src, name, mode: (_ for _ in ()).throw(SyntaxError("forced")) if name == "bin/b.py" else compile(src, name, mode)
    try:
        _ch3, _hd3, _nm3, _fl3, _pr3, _up3 = nr.env_run(_d, write=True)
    finally:
        del nr.compile
    _ta, _tb = open(os.path.join(_d, "bin", "a.py")).read(), open(os.path.join(_d, "bin", "b.py")).read()
    check(len(_fl3) == 1 and "MOE_CACHE_A" in _ta and "MOE_CACHE_B" in _tb, "env-apply: one file that would not compile stops the run before ANY file is written (%s)" % _fl3)
with _tf2.TemporaryDirectory() as _d:
    _mkrepo(_d, {"bin/a.py": 'x = os.environ.get("MOE_CACHE_A")\n'}, branch="main")
    try:
        nr.main(["env-apply", "--root", _d]); _msg = ""
    except SystemExit as e:
        _msg = str(e)
    check("protected" in _msg and "MOE_CACHE_A" in open(os.path.join(_d, "bin", "a.py")).read(), "env-apply: refused on a protected branch, nothing written")
with _tf2.TemporaryDirectory() as _d:
    _mkrepo(_d, {"bin/a.py": 'x = os.environ.get("MOE_CACHE_A")\n'})
    open(os.path.join(_d, "bin", "a.py"), "a").write("# dirty\n")
    try:
        nr.main(["env-apply", "--root", _d]); _msg = ""
    except SystemExit as e:
        _msg = str(e)
    check("not clean" in _msg, "env-apply: refused on a dirty working tree")
with _tf2.TemporaryDirectory() as _d:
    _mkrepo(_d, {"bin/a.py": 'x = os.environ.get("MOE_CACHE_A")\n'})
    _rc_before = nr.main(["env-verify", "--root", _d])
    _rc_apply = nr.main(["env-apply", "--root", _d])
    _sp2.run(["git", "-C", _d, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "applied"], check=True)
    _rc_after = nr.main(["env-verify", "--root", _d])
    check((_rc_before, _rc_apply, _rc_after) == (1, 0, 0), "env-verify: fails before the apply (a run would still change files), passes after it (%s)" % ((_rc_before, _rc_apply, _rc_after),))
with _tf2.TemporaryDirectory() as _d:
    _mkrepo(_d, {"bin/a.py": 'x = os.environ.get("MOE_CACHE_A")\n', "bin/bad.py": "def (:\n"})
    _rc = nr.main(["env-apply", "--root", _d])
    check(_rc == 1 and "MOE_CACHE_A" in open(os.path.join(_d, "bin", "a.py")).read(), "env-apply: an unparseable tracked .py makes it refuse (exit 1), nothing written")
    check(nr.main(["env-plan", "--root", _d]) == 0, "env-plan: still lists and exits 0 with an unparseable file")
with _tf2.TemporaryDirectory() as _d:
    _mkrepo(_d, {"bin/a.py": 'x = os.environ.get("MOE_CACHE_A")\n'})
    open(os.path.join(_d, "bin", "latin.py"), "wb").write(b'# caf\xe9\nx = 1\n')
    _sp2.run(["git", "add", "."], cwd=_d, check=True)
    _sp2.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "y"], cwd=_d, check=True)
    _rc = nr.main(["env-apply", "--root", _d])
    check(_rc == 1 and "MOE_CACHE_A" in open(os.path.join(_d, "bin", "a.py")).read(), "env-apply: a tracked .py that is not UTF-8 counts as unparsed: refused, nothing written")
for _frag in ("MOE", "MOE_", "_CACHE", "CACHE_", "MOE_CA"):
    _fs = 'k = "%s" + "X"\n' % _frag
    check([x[0] for x in nr.env_scan(_fs)[2]] == [1], "env-plan: a string that is a piece of the prefix (%r) is listed and a producer, so env-apply refuses" % _frag)
check(nr.env_scan('d = "MOE_CACHE"\ne = "NJAE_"\nf = "CACHED"\n')[2] == [], "env-plan: the bare device name, NJAE_ and CACHED are not pieces")
_sp_src = 'k = "MOE_CACHE" + "_SPLIT_US"\nq = "MOE_CACHE" + suffix\n'
_sp_new, _sp_n, _sp_hand = nr.env_transform(_sp_src)
check(_sp_new == _sp_src and [h[0] for h in _sp_hand] == [1] and [x[0] for x in nr.env_scan(_sp_src)[2]] == [1], "env-plan: \"MOE_CACHE\" + \"_X\" (split at the underscore) is listed and a producer; nothing rewritten")
# the installers map every NJAE_X to MOE_CACHE_X before they read any setting (the attestation refusal depends on the order: critic eb046177 item 2, checked at the source)
_ips, _ish = src("install.ps1"), src("install.sh")
check(0 < _ips.index("Set-Item -Path ('Env:MOE_CACHE_'") < _ips.index("$env:MOE_CACHE_REQUIRE_ATTESTATION -eq"), "install.ps1: the NJAE_ -> MOE_CACHE_ mapping comes before the attestation check")
check(0 < _ish.index("s/^NJAE_") < _ish.index("${MOE_CACHE_REQUIRE_ATTESTATION"), "install.sh: the NJAE_ -> MOE_CACHE_ mapping comes before the attestation check")
# ---- RELEASE-2063 R1-P1: the library for the flip: canonical=NEW, setenv / pop / child_env / items (nothing calls canonical=NEW yet; R1-P2 switches the launcher)
_O, _A = njae_env.OLD, njae_env.NEW
_e = {_O + "A_ONE": "old", _A + "A_ONE": "new", _O + "B_TWO": "oldonly", _A + "C_THREE": "newonly", _O + "DECODE_STATS": "p", _A + "DECODE_STATS": "pn"}
_d = dict(_e); _mv = njae_env.apply_aliases(_d, canonical=_A)
check(_d == {_A + "A_ONE": "new", _A + "B_TWO": "oldonly", _A + "C_THREE": "newonly", _O + "DECODE_STATS": "pn"} and _mv == [_O + "A_ONE", _O + "B_TWO", _A + "DECODE_STATS"],
      "R1-P1 apply_aliases(canonical=NEW): every setting under NJAE_ (NJAE wins), the patch-read name under the old spelling only (%s)" % sorted(_d.items()))
_d = dict(_e); njae_env.apply_aliases(_d)
check(_d == {_O + "A_ONE": "new", _O + "B_TWO": "oldonly", _O + "C_THREE": "newonly", _O + "DECODE_STATS": "pn"}, "R1-P1 apply_aliases(default): today's direction is unchanged")
_c = njae_env.child_env({_A + "A_ONE": "n", _O + "B_TWO": "o", _O + "DECODE_STATS": "p", _A + "DECODE_STATS": "pn", "PATH": "/x"})
check(_c == {_A + "A_ONE": "n", _O + "A_ONE": "n", _A + "B_TWO": "o", _O + "B_TWO": "o", _O + "DECODE_STATS": "pn", "PATH": "/x"}, "R1-P1 child_env: every setting under both spellings, the patch-read name old-only, other variables untouched (%s)" % sorted(_c))
_d = {_A + "A_ONE": "n", _O + "A_ONE": "o"}
check(njae_env.pop(_O + "A_ONE", "dflt", _d) == "n" and _d == {} and njae_env.pop(_A + "A_ONE", "dflt", _d) == "dflt", "R1-P1 pop: removes both spellings, returns NJAE's value first")
_d = {_O + "A_ONE": "o"}; njae_env.setenv(_O + "A_ONE", "v", _d, canonical=_A)
check(_d == {_A + "A_ONE": "v"}, "R1-P1 setenv(canonical=NEW): one spelling left, the canonical one")
_d = {_A + "A_ONE": "o"}; njae_env.setenv(_A + "A_ONE", "v", _d)
check(_d == {_O + "A_ONE": "v"}, "R1-P1 setenv (default direction): the old spelling is the one kept")
_d = {_A + "DECODE_STATS": "x"}; njae_env.setenv(_A + "DECODE_STATS", "v", _d, canonical=_A)
check(_d == {_O + "DECODE_STATS": "v"}, "R1-P1 setenv: a patch-read name is always written old-only")
check(njae_env.items({_O + "A_ONE": "o", _A + "A_ONE": "n", _O + "B_TWO": "t", _O + "DECODE_STATS": "p", "PATH": "x"}) == {_A + "A_ONE": "n", _A + "B_TWO": "t", _O + "DECODE_STATS": "p"}, "R1-P1 items: each setting once, under the NJAE_ name (the patch-read one under its only name)")
check(njae_env.is_patch_read(_A + "DECODE_STATS") and njae_env.is_patch_read(_O + "DECODE_STATS") and not njae_env.is_patch_read(_O + "WARMUP"), "R1-P1 is_patch_read: either spelling, only the listed names")
print("FAIL: %d" % len(fails) if fails else "all ok")
sys.exit(1 if fails else 0)
