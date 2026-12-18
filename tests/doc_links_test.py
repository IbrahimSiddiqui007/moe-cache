#!/usr/bin/env python3
"""Every relative link in the repository's Markdown files points at a file or folder that exists (tools/check_doc_links.py), and the README stays short.
   python3 tests/doc_links_test.py"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
r = subprocess.run([sys.executable, os.path.join(HERE, "tools", "check_doc_links.py")], capture_output=True, text=True)
print(r.stdout.strip())
m = __import__("re").search(r"link check: (\d+) files", r.stdout)
if not m or int(m.group(1)) < 10:      # audit row 16: an empty file list used to print "0 files, 0 broken" and pass
    print("FAIL: the link check saw fewer than 10 Markdown files"); sys.exit(1)
n = len(open(os.path.join(HERE, "README.md"), encoding="utf-8").read().split("\n"))
print(f"README.md: {n} lines (limit: under 200)")
# audit row 16: outside a git checkout the check walks the folder (a copy of the tool in a temp tree with one good and one broken link), and an empty tree is an error
import shutil, tempfile
T = tempfile.mkdtemp(prefix="moe-doclinks-")
os.makedirs(os.path.join(T, "tools")); shutil.copy(os.path.join(HERE, "tools", "check_doc_links.py"), os.path.join(T, "tools"))
open(os.path.join(T, "A.md"), "w").write("[ok](B.md) [bad](nope.md)\n"); open(os.path.join(T, "B.md"), "w").write("x\n"); open(os.path.join(T, "C.md"), "w").write("see `docs/gone.md` and `tools/check_doc_links.py` and `docs/*.md`\n")
r2 = subprocess.run([sys.executable, os.path.join(T, "tools", "check_doc_links.py")], capture_output=True, text=True, env=dict(os.environ, GIT_DIR=os.path.join(T, "no-such")))
ok2 = r2.returncode == 1 and "nope.md" in r2.stdout and "3 files" in r2.stdout and "docs/gone.md" in r2.stdout and "*.md" not in r2.stdout.replace("check", "")
print(("  ok   " if ok2 else "  FAIL ") + f"no git: the folder is walked and the broken link is found ({r2.returncode}, {r2.stdout.strip()[:80]})")
shutil.rmtree(T, ignore_errors=True)
# DOCS-1546: anchors are checked the way GitHub spells headings (the README's old "#get-started" link went unnoticed)
T = tempfile.mkdtemp(prefix="moe-doclinks-")
os.makedirs(os.path.join(T, "tools")); shutil.copy(os.path.join(HERE, "tools", "check_doc_links.py"), os.path.join(T, "tools"))
open(os.path.join(T, "A.md"), "w").write("[ok](B.md#quick-start) [ok2](B.md#modes-that-change-tokens-on-by-default-when-measured-as-a-win---exact-turns-all-off) [ok3](B.md#faq-1) [ok4](E.md#faq-2)\n[bad](B.md#get-started)\n")
open(os.path.join(T, "B.md"), "w").write("## Quick start\n## Modes that change tokens: on by default when measured as a win, `--exact` turns all off\n## FAQ\n## FAQ\n")
open(os.path.join(T, "C.md"), "w").write("# A title\n[self](#a-title) [self-bad](#nothing)\n")
open(os.path.join(T, "D.md"), "w").write("# x\n")
open(os.path.join(T, "E.md"), "w").write("## FAQ\n## FAQ-1\n## FAQ\n")      # GitHub: faq, faq-1, faq-2 (a repeat skips a slug that is taken)
r3 = subprocess.run([sys.executable, os.path.join(T, "tools", "check_doc_links.py"), "A.md", "C.md"], capture_output=True, text=True, cwd=T)
ok3 = r3.returncode == 1 and "B.md#get-started" in r3.stdout and "#nothing" in r3.stdout and "2 broken" in r3.stdout and "quick-start" not in r3.stdout and "faq-1" not in r3.stdout and "faq-2" not in r3.stdout
print(("  ok   " if ok3 else "  FAIL ") + f"a missing heading anchor is reported, real ones (punctuation, repeats, a repeat that meets a taken slug, same file) pass ({r3.stdout.strip()[-60:]})")
shutil.rmtree(T, ignore_errors=True)
# a release kit has no .git and ships only part of the docs: its links into benchmarks/ and archive/ are not there, so outside a checkout only "files were seen" counts
in_checkout = os.path.exists(os.path.join(HERE, ".git"))
if not in_checkout and r.returncode != 0:
    print("  note: no git checkout (a release kit): broken links to folders that are not shipped are not an error here")
sys.exit(0 if (r.returncode == 0 or not in_checkout) and n < 200 and ok2 and ok3 else 1)
