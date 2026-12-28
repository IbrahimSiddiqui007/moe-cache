#!/usr/bin/env python3
"""The kit's patched-build line has ONE source, tools/kit_patch_line.sh (critic e1a1ee3f F1, 12-23: the release and kit workflows grepped a copy of the
old "switches all off" text, so a changed line would have failed the release). Model-free:
  - the helper prints the line for the patch folder, naming the default-on patches 0108, 0111, 0117, 0118 and 0119 (and every patch whose README section title says "on by default" is in that list);
  - the launcher parses that line (bin/moe_cache.py llama_patch_codes) to the same numbers;
  - tools/bundle_llama_patched.sh writes the line through the helper, and no workflow or script keeps its own copy of the text;
  - each workflow check of the line (release.yml x2, kit_patched.yml x1) builds the expected text with the helper.
   python3 tests/kit_patch_line_test.py"""
import glob, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

helper = os.path.join(HERE, "tools", "kit_patch_line.sh")
check(os.access(helper, os.X_OK), "tools/kit_patch_line.sh is executable (the workflows run it directly)")
nums = ",".join(re.match(r"\d+", os.path.basename(p)).group(0) for p in sorted(glob.glob(os.path.join(HERE, "patches", "llama.cpp", "[0-9]*.patch"))))
line = subprocess.run(["bash", helper, "b13565"], capture_output=True, text=True).stdout.strip()
on = ",".join(n for n in nums.split(",") if n in ("0108", "0111", "0117", "0118", "0119", "0131"))
# critic 2ff4abca F2: the list above must not miss a patch whose README section says it is on by default
readme = open(os.path.join(HERE, "patches", "llama.cpp", "README.md"), encoding="utf-8").read()
said_on = sorted(set(re.findall(r"^## (\d{4})-[^\n]*\(on by default", readme, re.M)))
check(set(said_on) <= {"0108", "0111", "0117", "0118", "0119", "0131"}, f"every patch the README calls on by default is named in the kit line ({said_on})")
check(line == f"llama.cpp b13565 + moe-cache patches {nums} built in, switches off except {on} (on by default)", f"the helper's line for the patch folder ({line})")
check(subprocess.run(["bash", helper, "b1", "0004,0097"], capture_output=True, text=True).stdout.strip() == "llama.cpp b1 + moe-cache patches 0004,0097 built in, switches all off",
      "with neither default-on patch: the old 'switches all off' line")

with tempfile.TemporaryDirectory() as d:
    open(os.path.join(d, "PATCHES-moe-cache.txt"), "w").write(line + "\n")
    got = mc.llama_patch_codes(os.path.join(d, "llama-server"))
    check(got == nums.split(","), f"the launcher reads the helper's line back to the same numbers ({got})")

# critic 8912fa1b: llama_patch_line() cuts the line at KIT_LINE_MAX; a cut patch list would hide 0111 / 0108 / 0097 from the start lines
more = nums + "".join(f",{9000 + i}" for i in range(20))
long_line = subprocess.run(["bash", helper, "b13565", more], capture_output=True, text=True).stdout.strip()
check(len(long_line) < mc.KIT_LINE_MAX, f"the line with 20 more patches ({len(long_line)} characters) is under the launcher's cut ({mc.KIT_LINE_MAX})")
with tempfile.TemporaryDirectory() as d:
    open(os.path.join(d, "PATCHES-moe-cache.txt"), "w").write(long_line + "\n")
    got = mc.llama_patch_line(os.path.join(d, "llama-server"))
    check(got == long_line, "llama_patch_line returns the whole long line (the start lines search its patch list)")

bundle = open(os.path.join(HERE, "tools", "bundle_llama_patched.sh"), encoding="utf-8").read()
check('LINE="$("$HERE/tools/kit_patch_line.sh" "$TAG" "$NUMS")"' in bundle, "the bundler writes the line through the helper")
copies = []
for f in glob.glob(os.path.join(HERE, ".github", "workflows", "*.yml")) + glob.glob(os.path.join(HERE, "tools", "*.sh")) + glob.glob(os.path.join(HERE, "tools", "*.ps1")):
    if os.path.basename(f) == "kit_patch_line.sh":
        continue
    if re.search(r"built in, switches (all off|off except)", open(f, encoding="utf-8", errors="replace").read()):
        copies.append(os.path.relpath(f, HERE))
check(not copies, f"no workflow or tool keeps its own copy of the line text ({copies})")
for wf, n in (("release.yml", 2), ("kit_patched.yml", 1)):
    t = open(os.path.join(HERE, ".github", "workflows", wf), encoding="utf-8").read()
    check(len(re.findall(r'grep -F[xq] "\$\(tools/kit_patch_line\.sh b13565[^)]*\)"', t)) == n, f"{wf}: its {n} check(s) of the line build the expected text with the helper")
print("all ok" if not fails else f"{len(fails)} failed")
sys.exit(1 if fails else 0)
