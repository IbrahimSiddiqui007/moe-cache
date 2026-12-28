#!/usr/bin/env python3
"""PACKAGING-1753 P1: the Windows kit's own Python (tools/win_kit_python.py, tools/win_python_pin.txt, tools/make_windows_kit.sh). Linux, no download:
a fake embeddable zip stands in for python.org's. The real zip and its ._pth isolation are proven in Windows CI (P3)."""
import os
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
sys.path.insert(0, os.path.join(HERE, "tests"))
import launcher_src as _LS  # noqa: E402  (CLEANUP-1709)
import win_kit_python as wk  # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what)
    fails += 0 if ok else 1


def fake_zip(path, t="315", extra=(), drop=()):
    names = ["python.exe", "pythonw.exe", f"python{t}.dll", f"python{t}.zip", "LICENSE.txt", f"python{t}._pth", *extra]
    with zipfile.ZipFile(path, "w") as z:
        for n in names:
            if n not in drop:
                z.writestr(n, "import site\n" if n.endswith("._pth") else "x")


def raises(fn, text):
    try:
        fn()
    except wk.KitError as e:
        return text in str(e)
    return False


# the committed pin
ver, url, sha = wk.read_pin()
check(url == f"https://www.python.org/ftp/python/{ver}/python-{ver}-embed-amd64.zip" and len(sha) == 64, f"the pin file is VERSION URL SHA256 of python.org's embeddable zip ({ver})")
with tempfile.TemporaryDirectory() as d:
    def pin(text):
        p = os.path.join(d, "pin.txt"); open(p, "w").write(text); return p
    check(raises(lambda: wk.read_pin(pin("# c\n")), "exactly one pin line"), "a pin file with no line is refused")
    check(raises(lambda: wk.read_pin(pin("3.15.3 https://example.com/x.zip " + "a" * 64 + "\n")), "the URL must be"), "a pin URL that is not python.org's zip of that version is refused")
    check(raises(lambda: wk.read_pin(pin("3.15.0rc1 https://www.python.org/ftp/python/3.15.0rc1/python-3.15.0rc1-embed-amd64.zip " + "a" * 64 + "\n")), "final CPython"), "a pre-release is refused")
    check(raises(lambda: wk.read_pin(pin(f"{ver} {url} abc\n")), "not a sha256"), "a short sha256 is refused")

    # unpack: layout, ._pth replaced (no 'import site'), isolation lines
    z = os.path.join(d, "py.zip"); fake_zip(z)
    kit = os.path.join(d, "kit"); os.makedirs(kit)
    pydir = wk.unpack(z, kit, "3.15.3")
    pth = open(os.path.join(pydir, "python315._pth"), encoding="utf-8", newline="").read()
    lines = [l for l in pth.split("\r\n") if l and not l.startswith("#")]
    check(lines == ["python315.zip", ".", "..\\bin", "..\\planner"], f"._pth: stdlib zip, python\\, ..\\bin, ..\\planner ({lines})")
    check("import site" not in pth and "\r\n" in pth, "._pth: no 'import site' (no site-packages, no user site), Windows line ends")
    check(wk.layout_problems(pydir, "3.15.3") == [], "a complete python\\ has no layout problem")
    check(open(os.path.join(pydir, "VERSION"), encoding="utf-8").read().strip() == "3.15.3", "python\\VERSION names the pinned version (the finders read it)")
    check(raises(lambda: wk.unpack(z, kit, "3.15.3"), "already exists"), "unpacking twice into one kit is refused")

    k2 = os.path.join(d, "k2"); os.makedirs(k2); z2 = os.path.join(d, "nolic.zip"); fake_zip(z2, drop=("LICENSE.txt",))
    check(raises(lambda: wk.unpack(z2, k2, "3.15.3"), "LICENSE.txt missing"), "a zip without the PSF LICENSE.txt is refused")
    k3 = os.path.join(d, "k3"); os.makedirs(k3); z3 = os.path.join(d, "old.zip"); fake_zip(z3, t="314")
    check(raises(lambda: wk.unpack(z3, k3, "3.15.3"), "python315.dll missing"), "a zip of another version than the pin is refused")
    k4 = os.path.join(d, "k4"); os.makedirs(k4); z4 = os.path.join(d, "evil.zip")
    with zipfile.ZipFile(z4, "w") as zz:
        zz.writestr("../escape.txt", "x")
    check(raises(lambda: wk.unpack(z4, k4, "3.15.3"), "unsafe member"), "a zip member outside python\\ is refused")
    check(not os.path.exists(os.path.join(d, "escape.txt")), "nothing was written outside the kit")

# make_windows_kit.sh calls it, checks the sha256, and has the opt-out; the pin is not repeated anywhere else
sh = open(os.path.join(HERE, "tools", "make_windows_kit.sh"), encoding="utf-8").read()
check('tools/win_kit_python.py" pin' in sh and 'tools/win_kit_python.py" unpack "$PZ" "$K"' in sh, "make_windows_kit.sh reads the pin and unpacks through tools/win_kit_python.py")
check('fetch.sh" "$PY_URL" "$PZ" "$PY_SHA"' in sh and 'sha256sum -c' in sh.split("PACKAGING-1753")[1], "make_windows_kit.sh fetches the zip with its sha256 and checks it again")
check("MOE_CACHE_KIT_NO_PYTHON" in sh, "MOE_CACHE_KIT_NO_PYTHON=1 builds a kit without python\\ (the old path)")
check(sh.index("tools/win_kit_python.py\" unpack") < sh.index("find \"$K\" -name __pycache__"), "python\\ is in place before the kit is zipped")
check(sha not in sh, "the sha256 lives only in tools/win_python_pin.txt")

# P2: every Windows finder takes MOE_CACHE_PYTHON, then the installed copy (<root>\python\<VERSION>, complete), then the kit's python\, then the system Python
bat = open(os.path.join(HERE, "bin", "moe-cache-ui.bat"), encoding="utf-8").read()
order = [bat.index(s) for s in ('set "PY=%MOE_CACHE_PYTHON%"', '..\\..\\python\\%PYV%\\.moe-cache-complete', '"%HERE%..\\python\\python.exe"', "$PATH:py.exe", "$PATH:python.exe")]
check(order == sorted(order), "moe-cache-ui.bat: MOE_CACHE_PYTHON, installed kit Python, kit python\\, py, python.exe (in that order)")
check(bat.index('cd /d "%USERPROFILE%"') < bat.index('%PY% "%HERE%moe_cache.py" ui'), "moe-cache-ui.bat: the working folder leaves the kit before Python starts")
ps = open(os.path.join(HERE, "install.ps1"), encoding="utf-8").read()
s0 = ps.index("$cmd = @("); shim = ps[s0:ps.index(") -join", s0)]
order = [shim.index(s) for s in ('%MOE_CACHE_PYTHON%', '..\\python\\%PYV%\\.moe-cache-complete', '"%KIT%\\python\\python.exe"', "$PATH:py.exe", "$PATH:python.exe")]
check(order == sorted(order), "install.ps1 shim: the same finder order")
f = ps[ps.index("function Install-KitPython"):ps.index("function Get-File")]
check(f.index("Copy-Item") < f.index("python$tag._pth") < f.index("python.exe') -c") < f.index("[IO.Directory]::Move($part, $dst)") < f.index(".moe-cache-complete'), \"$v"),
      "install.ps1: copy, absolute ._pth, run check, rename, complete marker last")
check("'..\\..\\kit\\bin', '..\\..\\kit\\planner'" in f and "Join-Path $root 'kit\\bin'" not in f,
      "install.ps1: the installed ._pth names the kit's bin\\ and planner\\ relative to itself (critic 9435bc08 F1: no absolute, non-ASCII path in an ASCII file)")
check("-or -not (Test-Path -LiteralPath (Join-Path $dst 'python.exe'))" in f, "install.ps1: a complete copy whose python.exe is gone is copied again, not reused")
check(all(b < 128 for b in open(os.path.join(HERE, "install.ps1"), "rb").read()), "install.ps1 is pure ASCII (no BOM: Windows PowerShell 5.1 reads it as ANSI)")
check("import sys, gguf_plan, moe_cache_preset;" in f, "install.ps1: the installed copy's proof run imports from kit\\bin and kit\\planner, not only the version")
check("Say-NoPython; throw 'REFUSED: this release brings no Python" in ps and "python\\VERSION'))) { Remove-Tree $stage" in ps, "install.ps1: an older kit without python\\ and no system Python is refused after the unpack, nothing installed")
check("$pyU = Join-Path $Root 'python'" in ps, "install.ps1 -Uninstall removes the kit's own Python")
od = _LS.read_bin("moe_cache_on_demand.py")      # CLEANUP-1709: the module and its include files as one text
check("k = installed_kit_python()" in od and "cwd=outside_kit()" in od and "$s.WorkingDirectory = $env:MC_CWD" in od, "on-demand autostart: the installed kit Python, started outside the kit")
sys.path.insert(0, os.path.join(HERE, "bin"))
with tempfile.TemporaryDirectory() as d:
    import moe_cache_on_demand as od_  # noqa: E402
    kit = os.path.join(d, "kit"); os.makedirs(os.path.join(kit, "python"))
    open(os.path.join(kit, "python", "VERSION"), "w").write("3.15.3\r\n")
    check(od_.installed_kit_python(kit) is None, "installed_kit_python: no copy yet -> None (the running Python is used)")
    inst = os.path.join(d, "python", "3.15.3"); os.makedirs(inst); open(os.path.join(inst, "pythonw.exe"), "w").write("x")
    check(od_.installed_kit_python(kit) is None, "installed_kit_python: a copy without its complete marker is not used")
    open(os.path.join(inst, ".moe-cache-complete"), "w").write("3.15.3")
    check(od_.installed_kit_python(kit) == inst, "installed_kit_python: the complete copy of the kit's version")
    open(os.path.join(kit, "python", "VERSION"), "w").write("..\\..\\x\r\n")
    check(od_.installed_kit_python(kit) is None, "installed_kit_python: a VERSION that is not a Python version is not used (no path from it)")

bat = open(os.path.join(HERE, "bin", "moe-cache-ui.bat"), encoding="utf-8").read()
for name, txt in (("the shim", ps), ("moe-cache-ui.bat", bat)):
    i = txt.index('set "PY=%MOE_CACHE_PYTHON%"')
    check('if defined PY set "PY=%PY:"=%"' in txt[i:i + 400] and 'if defined PY set "PY="%PY%""' in txt[i:i + 400],
          f"{name}: MOE_CACHE_PYTHON is unquoted then quoted (a path with a space runs; critic a72f8541 F1)")
check(".Trim().Trim('\"')" in ps[ps.index("function Find-Python"):ps.index("function Find-Python") + 1500], "install.ps1 Find-Python: quotes typed into MOE_CACHE_PYTHON are taken off")
import moe_cache_update as up_  # noqa: E402
with tempfile.TemporaryDirectory() as d:
    lay = {"kind": "windows", "root": d}
    check(up_.new_python(lay) == sys.executable, "update: a kit without python\\ is checked with the running Python")
    os.makedirs(os.path.join(d, "kit", "python")); open(os.path.join(d, "kit", "python", "VERSION"), "w").write("3.15.3\r\n")
    inst = os.path.join(d, "python", "3.15.3"); os.makedirs(inst); open(os.path.join(inst, "python.exe"), "w").write("x")
    check(up_.new_python(lay) == sys.executable, "update: an installed copy without its complete marker is not used")
    open(os.path.join(inst, ".moe-cache-complete"), "w").write("3.15.3")
    check(up_.new_python(lay) == os.path.join(inst, "python.exe"), "update: the new kit's modules are imported with the new kit's own Python")
    check(up_.new_python({"kind": "linux"}) == sys.executable, "update: Linux keeps the running Python")
    os.environ["MOE_CACHE_PYTHON"] = '"C:\\Program Files\\Py\\python.exe"'
    check(up_.new_python(lay) == "C:\\Program Files\\Py\\python.exe", "update: with MOE_CACHE_PYTHON set the check runs on that Python (typed quotes off), as the command does")
    del os.environ["MOE_CACHE_PYTHON"]

print("win_kit_python tests: all passed" if not fails else f"win_kit_python tests: {fails} FAILED")
sys.exit(1 if fails else 0)
