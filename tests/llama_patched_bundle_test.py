#!/usr/bin/env python3
"""The kits' PATCHED llama.cpp (tools/bundle_llama_patched.sh, the PATCHES-moe-cache.txt note, the launcher's start-up line): fake CI builds, no network, no model,
no compiler. Linux only (the bundle script is bash).
   python3 tests/llama_patched_bundle_test.py"""
import glob, os, re, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-patchbundle-")
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

if not sys.platform.startswith("linux"):
    print("::warning::patched bundle test SKIPPED (Linux only): nothing was checked"); sys.exit(0)

script = os.path.join(HERE, "tools", "bundle_llama_patched.sh")
lic = os.path.join(HERE, "LICENSE")
env = dict(os.environ, LLAMA_LICENSE_FILE=lic)
nums = ",".join(re.match(r"\d+", os.path.basename(p)).group(0) for p in sorted(glob.glob(os.path.join(HERE, "patches", "llama.cpp", "[0-9]*.patch"))))
want = f"llama.cpp b13565 + moe-cache patches {nums} built in, switches off except 0108,0111,0117,0118,0119,0131 (on by default)"      # PREFILL-093 critic N3: the default-on patches are named
check(nums == "0004,0020,0030,0040,0091,0092,0093,0097,0098,0099,0101,0106,0107,0108,0109,0110,0111,0112,0113,0114,0115,0116,0117,0118,0119,0120,0126,0127,0128,0131,0132", f"the patch set is 0004,0020,0030,0040,0091,0092,0093,0097,0098,0099,0101,0106,0107,0108,0109,0110,0111,0112,0113,0114,0115,0116,0117,0118,0119,0120,0126,0127,0128,0131,0132 (got {nums}); update the docs and this test when it changes")

for patch in sorted(glob.glob(os.path.join(HERE, "patches", "*", "*.patch"))):
    subprocess.run(["git", "apply", "--numstat", patch], cwd=HERE, check=True, stdout=subprocess.DEVNULL)

def write(path, data=b"x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "wb").write(data)

# ---- Linux: llama-server + a versioned library with its symlinks ----
src = os.path.join(TMP, "lin_src")
write(os.path.join(src, "llama-server"), b"#!/bin/sh\necho 'version: 12064 (51fe42c5d)'\n"); os.chmod(os.path.join(src, "llama-server"), 0o644)
write(os.path.join(src, "llama-fit-params"), b"#!/bin/sh\nexit 0\n"); os.chmod(os.path.join(src, "llama-fit-params"), 0o644)
write(os.path.join(src, "libggml-base.so.0.28.0"))
import hashlib
_z = glob.glob(os.path.join(HERE, "patches", "llama.cpp", "0108-*.patch"))
D0108 = hashlib.sha256(open(_z[0], "rb").read()).hexdigest()[:16] if _z else ""
L3 = ("patch 0108 content " + D0108 + "\n") if D0108 else ""
_ho = [glob.glob(os.path.join(HERE, "patches", "llama.cpp", n + "-*.patch")) for n in ("0099", "0101", "0107")]
DHO = hashlib.sha256(b"".join(open(f[0], "rb").read() for f in _ho)).hexdigest()[:16] if all(_ho) else ""      # the hand-over default's digest of the three patches (same recipe as the scripts)
L3 += ("patch handover content " + DHO + "\n") if DHO else ""
CONT = hashlib.sha256(b"".join(open(f, "rb").read() for f in sorted(glob.glob(os.path.join(HERE, "patches", "llama.cpp", "[0-9]*.patch"))) if not os.path.basename(f).startswith("0108-"))).hexdigest()[:16]
write(os.path.join(src, "PATCHES-applied.txt"), (nums + "\npatch content " + CONT + "\n" + L3).encode())      # LAUNCHER-1608: what the CI build applied, beside the server
SHADERC = True   # llama.cpp (the pin b13565) links Shaderc statically into the Vulkan backend: a build without its licence is refused
if SHADERC:
    r0 = subprocess.run(["bash", script, os.path.join(TMP, "nolic_dest"), src, "linux"], capture_output=True, text=True, env=env)
    check(r0.returncode != 0 and "LICENSE-shaderc.txt" in r0.stdout, "linux bundle without LICENSE-shaderc.txt is refused (statically linked Shaderc)")
    write(os.path.join(src, "LICENSE-shaderc.txt"), b"Shaderc and SPIRV-Tools\n")
os.symlink("libggml-base.so.0.28.0", os.path.join(src, "libggml-base.so.0"))
dest = os.path.join(TMP, "lin_dest")
r = subprocess.run(["bash", script, dest, src, "linux"], capture_output=True, text=True, env=env)
check(r.returncode == 0, "linux bundle succeeds: " + (r.stderr or r.stdout)[-200:])
L = os.path.join(dest, "llama")
check(os.access(os.path.join(L, "llama-server"), os.X_OK), "llama-server is executable")
check(os.path.isfile(os.path.join(L, "llama-fit-params")) and os.access(os.path.join(L, "llama-fit-params"), os.X_OK), "llama-fit-params is next to the server and executable")
check(os.path.islink(os.path.join(L, "libggml-base.so.0")), "library symlinks are kept")
check(open(os.path.join(L, "PATCHES-moe-cache.txt")).read() == want + "\npatch content " + CONT + "\n" + L3, "PATCHES-moe-cache.txt holds the note, the content line and the 0108 digest line")
readme = open(os.path.join(L, "README-moe-cache.txt")).read()
check("OFF" in readme and "LLAMA_SERVER" in readme and "official" in readme.lower(), "README says patches are off and how to use the official build")
check(os.path.isfile(os.path.join(L, "LICENSE-llama.cpp.txt")), "licence is next to the server")
if SHADERC:
    check(os.path.isfile(os.path.join(L, "LICENSE-shaderc.txt")), "linux: the shaderc licence ships next to the server (statically linked Shaderc)")
    check("LICENSE-shaderc.txt" in readme and "statically" in readme, "README names the statically linked Shaderc / glslang / SPIRV-Tools and their licence file")

# ---- Windows: needs ggml-vulkan.dll ----
wsrc = os.path.join(TMP, "win_src"); write(os.path.join(wsrc, "llama-server.exe")); write(os.path.join(wsrc, "llama-fit-params.exe")); write(os.path.join(wsrc, "llama-perplexity.exe")); write(os.path.join(wsrc, "ggml-base.dll"))
r = subprocess.run(["bash", script, os.path.join(TMP, "win_dest"), wsrc, "win"], capture_output=True, text=True, env=env)
check(r.returncode != 0 and "ggml-vulkan.dll" in r.stdout, "windows bundle without ggml-vulkan.dll is refused")
write(os.path.join(wsrc, "ggml-vulkan.dll"))
if SHADERC:
    r0 = subprocess.run(["bash", script, os.path.join(TMP, "win_nolic_dest"), wsrc, "win"], capture_output=True, text=True, env=env)
    check(r0.returncode != 0 and "LICENSE-shaderc.txt" in r0.stdout, "windows bundle without LICENSE-shaderc.txt is refused (statically linked Shaderc)")
    write(os.path.join(wsrc, "LICENSE-shaderc.txt"), b"Shaderc and SPIRV-Tools\r\n")
write(os.path.join(wsrc, "PATCHES-applied.txt"), (nums + "\r\npatch content " + CONT + "\r\n" + L3.replace("\n", "\r\n")).encode())      # LAUNCHER-1608 (the Windows CI writes LF; a CRLF copy must pass too)
wman = open(os.path.join(wsrc, "PATCHES-applied.txt"), "rb").read()
r = subprocess.run(["bash", script, os.path.join(TMP, "win_novk_dest"), wsrc, "win"], capture_output=True, text=True, env=env)
check(r.returncode != 0 and "PATCHES-applied-vulkan.txt" in r.stdout, "windows bundle without the Vulkan artifact's own manifest and DLL digest is refused (Codex ac112b91 (5))")
write(os.path.join(wsrc, "PATCHES-applied-vulkan.txt"), wman)
write(os.path.join(wsrc, "ggml-vulkan.dll.sha256"), (hashlib.sha256(open(os.path.join(wsrc, "ggml-vulkan.dll"), "rb").read()).hexdigest() + "\n").encode())
mixed = os.path.join(TMP, "win_mixed_src"); shutil.copytree(wsrc, mixed)
write(os.path.join(mixed, "PATCHES-applied-vulkan.txt"), wman.replace(b"patch content ", b"patch content 0"))
r = subprocess.run(["bash", script, os.path.join(TMP, "win_mixed_dest"), mixed, "win"], capture_output=True, text=True, env=env)
check(r.returncode != 0 and "mixed artifacts" in r.stdout, "a Vulkan DLL built from another manifest (mixed artifacts) is refused")
altdll = os.path.join(TMP, "win_altdll_src"); shutil.copytree(wsrc, altdll); write(os.path.join(altdll, "ggml-vulkan.dll"), b"other dll")
r = subprocess.run(["bash", script, os.path.join(TMP, "win_altdll_dest"), altdll, "win"], capture_output=True, text=True, env=env)
check(r.returncode != 0 and "does not match the sha256" in r.stdout, "an altered ggml-vulkan.dll (digest differs from its build job's) is refused")
wdest = os.path.join(TMP, "win_dest")
r = subprocess.run(["bash", script, wdest, wsrc, "win"], capture_output=True, text=True, env=env)
check(r.returncode == 0, "windows bundle succeeds: " + (r.stderr or r.stdout)[-200:])
check(open(os.path.join(wdest, "llama", "PATCHES-moe-cache.txt"), "rb").read() == (want + "\r\npatch content " + CONT + "\r\n" + L3.replace("\n", "\r\n")).encode(), "windows note ends in CRLF")
check(os.path.isfile(os.path.join(wdest, "llama", "ggml-vulkan.dll")), "ggml-vulkan.dll is in llama\\")
check(os.path.isfile(os.path.join(wdest, "llama", "llama-fit-params.exe")), "llama-fit-params.exe is in llama\\")
if SHADERC:
    check(os.path.isfile(os.path.join(wdest, "llama", "LICENSE-shaderc.txt")), "windows: the shaderc licence ships in llama\\ (statically linked Shaderc)")

# ---- a src without llama-fit-params is refused (the planner measures the compute buffer with it; LAUNCHER-1236) ----
for p in ("linux", "win"):
    nosrc = os.path.join(TMP, f"no_fit_{p}_src"); shutil.copytree(src if p == "linux" else wsrc, nosrc)
    os.remove(os.path.join(nosrc, "llama-fit-params" if p == "linux" else "llama-fit-params.exe"))
    r = subprocess.run(["bash", script, os.path.join(TMP, f"no_fit_{p}_dest"), nosrc, p], capture_output=True, text=True, env=env)
    check(r.returncode != 0 and "llama-fit-params" in r.stdout, f"{p} bundle without llama-fit-params is refused: " + (r.stderr or r.stdout)[-200:])
# ---- TOOLS-1504: a Windows src without llama-perplexity.exe is refused (the quality gate and the --approx canary need the kit's own build) ----
nosrc = os.path.join(TMP, "no_ppl_win_src"); shutil.copytree(wsrc, nosrc); os.remove(os.path.join(nosrc, "llama-perplexity.exe"))
r = subprocess.run(["bash", script, os.path.join(TMP, "no_ppl_win_dest"), nosrc, "win"], capture_output=True, text=True, env=env)
check(r.returncode != 0 and "llama-perplexity.exe" in r.stdout, "win bundle without llama-perplexity.exe is refused (TOOLS-1504)")
check(os.path.isfile(os.path.join(wdest, "llama", "llama-perplexity.exe")), "llama-perplexity.exe is in llama\\ of the Windows bundle")
r = subprocess.run(["bash", script, os.path.join(TMP, "x"), os.path.join(TMP, "nothing"), "linux"], capture_output=True, text=True, env=env)
check(r.returncode != 0, "a missing source folder is refused")

# ---- LAUNCHER-1608: the kit's patch list is bound to the build's own manifest ----
chg = os.path.join(TMP, "man_content_src"); shutil.copytree(src, chg, symlinks=True)
write(os.path.join(chg, "PATCHES-applied.txt"), (nums + "\npatch content 0123456789abcdef\n" + L3).encode())
r = subprocess.run(["bash", script, os.path.join(TMP, "man_content_dest"), chg, "linux"], capture_output=True, text=True, env=env)
check(r.returncode != 0 and "patch content" in r.stdout and "differs" in r.stdout, "same numbers, changed patch content: refused")
if D0108:
    alt = os.path.join(TMP, "man_0108_src"); shutil.copytree(src, alt, symlinks=True)
    write(os.path.join(alt, "PATCHES-applied.txt"), (nums + "\npatch content " + CONT + "\npatch 0108 content 0123456789abcdef\n").encode())
    r = subprocess.run(["bash", script, os.path.join(TMP, "man_0108_dest"), alt, "linux"], capture_output=True, text=True, env=env)
    check(r.returncode != 0 and "0108" in r.stdout and "differs" in r.stdout, "an altered 0108 (digest differs from the checkout's): refused")
if DHO:
    hoalt = os.path.join(TMP, "man_ho_src"); shutil.copytree(src, hoalt, symlinks=True)
    write(os.path.join(hoalt, "PATCHES-applied.txt"), (nums + "\npatch content " + CONT + "\n" + L3.replace(DHO, "0123456789abcdef")).encode())
    r = subprocess.run(["bash", script, os.path.join(TMP, "man_ho_dest"), hoalt, "linux"], capture_output=True, text=True, env=env)
    check(r.returncode != 0 and "hand-over" in r.stdout and "differs" in r.stdout, "an altered hand-over digest line in the build's manifest: refused")
    hono = os.path.join(TMP, "man_ho_none_src"); shutil.copytree(src, hono, symlinks=True)
    write(os.path.join(hono, "PATCHES-applied.txt"), (nums + "\npatch content " + CONT + "\n" + (("patch 0108 content " + D0108 + "\n") if D0108 else "")).encode())
    r = subprocess.run(["bash", script, os.path.join(TMP, "man_ho_none_dest"), hono, "linux"], capture_output=True, text=True, env=env)
    check(r.returncode != 0 and "hand-over" in r.stdout, "a build manifest with no hand-over digest line (the checkout has the patches): refused")
mis = os.path.join(TMP, "man_mismatch_src"); shutil.copytree(src, mis, symlinks=True)
write(os.path.join(mis, "PATCHES-applied.txt"), (nums.rsplit(",", 1)[0] + "\npatch content " + CONT + "\n" + L3).encode())
r = subprocess.run(["bash", script, os.path.join(TMP, "man_mismatch_dest"), mis, "linux"], capture_output=True, text=True, env=env)
check(r.returncode != 0 and "differs from patches/llama.cpp" in r.stdout and not os.path.exists(os.path.join(TMP, "man_mismatch_dest", "llama", "PATCHES-moe-cache.txt")), "a build whose applied-patches manifest disagrees with the checkout is refused, no note written")
nom = os.path.join(TMP, "man_missing_src"); shutil.copytree(src, nom, symlinks=True); os.remove(os.path.join(nom, "PATCHES-applied.txt"))
r = subprocess.run(["bash", script, os.path.join(TMP, "man_missing_dest"), nom, "linux"], capture_output=True, text=True, env=env)
check(r.returncode != 0 and "no PATCHES-applied.txt" in r.stdout, "a build with no manifest is refused")
r = subprocess.run(["bash", script, os.path.join(TMP, "man_allow_dest"), nom, "linux"], capture_output=True, text=True, env=dict(env, LLAMA_BUNDLE_ALLOW_NO_MANIFEST="1"))
check(r.returncode == 0 and "WARNING: no PATCHES-applied.txt" in r.stderr, "LLAMA_BUNDLE_ALLOW_NO_MANIFEST=1 bundles an older build with a warning")
check(os.path.isfile(os.path.join(L, "PATCHES-applied.txt")), "the manifest ships in the kit's llama folder")
# apply_llama_patches.sh writes the manifest of what it applied (a throwaway git checkout, two tiny patches)
ap = os.path.join(TMP, "apply_co"); os.makedirs(ap)
def git(*a, cwd=ap): return subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *a], cwd=cwd, capture_output=True, text=True)
git("init", "-q"); open(os.path.join(ap, "f.txt"), "w").write("a\n"); open(os.path.join(ap, "g.txt"), "w").write("b\n"); git("add", "."); git("commit", "-qm", "x")
base = git("rev-parse", "HEAD").stdout.strip()
pd = os.path.join(TMP, "apply_patches"); os.makedirs(pd)
for nm, fn, new_ in (("0001-first.patch", "f.txt", "A\n"), ("0002-second.patch", "g.txt", "B\n")):
    open(os.path.join(ap, fn), "w").write(new_); open(os.path.join(pd, nm), "w").write(git("diff").stdout); git("checkout", "--", fn)
r = subprocess.run(["bash", os.path.join(HERE, "tools", "apply_llama_patches.sh"), ap], capture_output=True, text=True, env=dict(env, LLAMA_PATCH_DIR=pd, LLAMA_BASE_COMMIT=base))
check(r.returncode == 0 and open(os.path.join(ap, "PATCHES-applied.txt")).read().startswith("0001,0002\npatch content ") and "built from " in open(os.path.join(ap, "PATCHES-applied.txt")).read(), "apply_llama_patches.sh writes the numbers of the patches it applied: " + (r.stdout + r.stderr)[-160:])

# ---- the launcher reads the note ----
sys.path.insert(0, os.path.join(HERE, "bin"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(TMP, "xdg"))
import moe_cache
check(moe_cache.llama_patch_line(os.path.join(L, "llama-server")) == want, "launcher: llama_patch_line reads the note")
off = os.path.join(TMP, "official"); write(os.path.join(off, "llama-server"))
check(moe_cache.llama_patch_line(os.path.join(off, "llama-server")) is None, "launcher: an official build (no note) prints nothing")
write(os.path.join(off, "PATCHES-moe-cache.txt"), b"not a note\n")
check(moe_cache.llama_patch_line(os.path.join(off, "llama-server")) is None, "launcher: a file that is not a note is ignored")

# ---- the release scripts use it, and keep the official path ----
mr = open(os.path.join(HERE, "tools", "make_release.sh")).read()
mk = open(os.path.join(HERE, "tools", "make_windows_kit.sh")).read()
check("LLAMA_PATCHED_LINUX_DIR" in mr and "bundle_llama_linux.sh" in mr, "make_release.sh: patched build when LLAMA_PATCHED_LINUX_DIR is set, official otherwise")
check("LLAMA_PATCHED_WIN_DIR" in mk and "llama-$LLAMA_TAG-bin-win-vulkan-x64.zip" in mk, "make_windows_kit.sh: patched build when LLAMA_PATCHED_WIN_DIR is set, official otherwise")
shutil.rmtree(TMP, ignore_errors=True)
print("llama_patched_bundle_test:", "FAIL" if fails else "PASS")
sys.exit(1 if fails else 0)
