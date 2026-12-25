#!/usr/bin/env python3
"""PACKAGING-1753 P1: put python.org's Windows embeddable Python into the Windows kit (tools/make_windows_kit.sh calls this).
   python3 tools/win_kit_python.py pin                    print "VERSION URL SHA256" from tools/win_python_pin.txt (checked)
   python3 tools/win_kit_python.py unpack ZIP KIT_DIR     unpack ZIP into KIT_DIR/python, write its ._pth, check the layout
The ._pth makes the kit's python.exe isolated (like -I): only its own stdlib zip, its folder and the kit's bin\\ and planner\\ are on sys.path,
no site-packages, no PYTHONPATH and no user site (no "import site" line). Standard library only; runs on Linux (no Windows needed)."""
import os
import re
import sys
import zipfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIN = os.path.join(HERE, "tools", "win_python_pin.txt")


class KitError(Exception):
    pass


def read_pin(path=PIN):
    """-> (version, url, sha256). The one non-comment line of the pin file; the URL must be python.org's embeddable zip of that version."""
    lines = [l.strip() for l in open(path, encoding="utf-8") if l.strip() and not l.lstrip().startswith("#")]
    if len(lines) != 1:
        raise KitError(f"{path}: want exactly one pin line, found {len(lines)}")
    parts = lines[0].split()
    if len(parts) != 3:
        raise KitError(f"{path}: the pin line is VERSION URL SHA256, got {lines[0]!r}")
    ver, url, sha = parts
    if not re.fullmatch(r"3\.\d+\.\d+", ver):
        raise KitError(f"{path}: version {ver!r} is not a final CPython release (3.X.Y)")
    want = f"https://www.python.org/ftp/python/{ver}/python-{ver}-embed-amd64.zip"
    if url != want:
        raise KitError(f"{path}: the URL must be {want} (got {url})")
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise KitError(f"{path}: {sha!r} is not a sha256")
    return ver, url, sha


def tag(version):
    """3.15.3 -> '315' (python315.zip, python315._pth)."""
    major, minor = version.split(".")[:2]
    return major + minor


def pth_lines(version):
    """The kit's ._pth: the stdlib zip, the python folder, then the kit's bin\\ and planner\\ (one folder up). No 'import site'."""
    return [f"python{tag(version)}.zip", ".", "..\\bin", "..\\planner"]


def layout_problems(pydir, version):
    """What a finished kit\\python folder lacks ([] = good)."""
    t = tag(version)
    out = [f"python\\{n} missing" for n in ("python.exe", "pythonw.exe", f"python{t}.dll", f"python{t}.zip", "LICENSE.txt", f"python{t}._pth", "VERSION")
           if not os.path.isfile(os.path.join(pydir, n))]
    pth = os.path.join(pydir, f"python{t}._pth")
    if os.path.isfile(pth):
        got = [l.strip() for l in open(pth, encoding="utf-8") if l.strip() and not l.lstrip().startswith("#")]
        if got != pth_lines(version):
            out.append(f"python\\python{t}._pth is {got}, want {pth_lines(version)}")
    vf = os.path.join(pydir, "VERSION")
    if os.path.isfile(vf) and open(vf, encoding="utf-8").read().strip() != version:
        out.append(f"python\\VERSION is not {version}")
    others = [n for n in os.listdir(pydir) if n.endswith("._pth") and n != f"python{t}._pth"] if os.path.isdir(pydir) else []
    if others:
        out.append(f"python\\ holds another ._pth ({', '.join(others)}): the zip is not the pinned version")
    return out


def unpack(zip_path, kit_dir, version):
    """Unpack the embeddable zip into kit_dir/python, write the ._pth, and check the layout. Raises KitError."""
    pydir = os.path.join(kit_dir, "python")
    if os.path.exists(pydir):
        raise KitError(f"{pydir} already exists")
    with zipfile.ZipFile(zip_path) as z:
        for n in z.namelist():           # no absolute paths, no '..': the zip is pinned by sha256, but the unpack stays inside python\
            if n.startswith(("/", "\\")) or ".." in n.replace("\\", "/").split("/"):
                raise KitError(f"{zip_path}: unsafe member {n!r}")
        z.extractall(pydir)
    t = tag(version)
    with open(os.path.join(pydir, f"python{t}._pth"), "w", encoding="utf-8", newline="\r\n") as f:
        f.write("# moe-cache kit: isolated (no site-packages, no PYTHONPATH); the launcher is in ..\\bin (tools/win_kit_python.py)\n")
        f.write("\n".join(pth_lines(version)) + "\n")
    with open(os.path.join(pydir, "VERSION"), "w", encoding="utf-8", newline="\r\n") as f:
        f.write(version + "\n")         # P2: install.ps1 copies python\ to <root>\python\<VERSION>\ and every finder reads this file
    bad = layout_problems(pydir, version)
    if bad:
        raise KitError("the kit's python\\ is not complete: " + "; ".join(bad))
    return pydir


def main(argv):
    try:
        if argv[:1] == ["pin"]:
            print(" ".join(read_pin()))
            return 0
        if argv[:1] == ["unpack"] and len(argv) == 3:
            ver = read_pin()[0]
            print("win_kit_python: python " + ver + " in " + unpack(argv[1], argv[2], ver))
            return 0
    except KitError as e:
        print("FAIL: " + str(e), file=sys.stderr)
        return 1
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
