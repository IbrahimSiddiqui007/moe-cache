#!/usr/bin/env python3
"""Tests for bytecode-cached CLI entry (bin/moe_cache_entry.py), never_list mtime cache, and hidden-tab monitor pause."""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENTRY = os.path.join(HERE, "bin", "moe_cache_entry.py")
MAIN = os.path.join(HERE, "bin", "moe_cache.py")
sys.path.insert(0, os.path.join(HERE, "planner"))
import never_list  # noqa: E402


def check(cond, msg):
    if not cond:
        print("FAIL:", msg)
        sys.exit(1)
    print("  ok ", msg)


# 1. --version matches moe_cache.py identically
r_main = subprocess.run([sys.executable, MAIN, "--version"], capture_output=True, text=True, check=True)
r_entry = subprocess.run([sys.executable, ENTRY, "--version"], capture_output=True, text=True, check=True)
check(r_entry.stdout == r_main.stdout and r_entry.stdout.strip(), f"entry --version matches main ({r_entry.stdout.strip()})")

# 2. Signal exit code (-9 -> 137 on POSIX) preserved via exit_status()
if os.name != "nt":
    code = (
        f"import sys; sys.path.insert(0, {os.path.join(HERE, 'bin')!r}); "
        "import moe_cache; moe_cache.main = lambda: -9; "
        "sys.exit(moe_cache.exit_status(moe_cache.main()))"
    )
    r_sig = subprocess.run([sys.executable, "-c", code])
    check(r_sig.returncode == 137, f"negative signal exit -9 becomes 137 (got {r_sig.returncode})")
    # critic F12: run the entry file itself (not a copy of its last line), with the launcher's main() faked to report a signal death
    code = (
        f"import runpy, sys; sys.path.insert(0, {os.path.join(HERE, 'bin')!r}); "
        "import moe_cache; moe_cache.main = lambda: -9; "
        f"sys.argv = [{ENTRY!r}]; runpy.run_path({ENTRY!r}, run_name='__main__')"
    )
    r_sig = subprocess.run([sys.executable, "-c", code])
    check(r_sig.returncode == 137, f"bin/moe_cache_entry.py itself turns a signal death (-9) into 137 (got {r_sig.returncode})")
# 2b. an error exit and its message are the same through the entry file and moe_cache.py
r_main = subprocess.run([sys.executable, MAIN, "no-such-command"], capture_output=True, text=True)
r_entry = subprocess.run([sys.executable, ENTRY, "no-such-command"], capture_output=True, text=True)
check(r_main.returncode != 0 and r_entry.returncode == r_main.returncode and r_entry.stderr == r_main.stderr and r_entry.stdout == r_main.stdout,
      f"an unknown command exits the same way through the entry file (rc {r_entry.returncode} vs {r_main.returncode}, same output)")

# 3. never_list.rows() caches by (path, mtime_ns, size) and reloads on change
with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "nl.json")
    open(p, "w", encoding="utf-8").write(json.dumps({"rows": [{"id": "R1", "kind": "flag", "name": "-ub", "value": "8192"}]}))
    r1 = never_list.rows(p)
    check(len(r1) == 1 and r1[0]["id"] == "R1", "never_list initial load")
    r2 = never_list.rows(p)
    check(r2 is r1, "never_list returns cached list on unchanged file")
    open(p, "w", encoding="utf-8").write(json.dumps({"rows": [
        {"id": "R1", "kind": "flag", "name": "-ub", "value": "8192"},
        {"id": "R2", "kind": "env", "name": "FOO", "value": "1"},
    ]}))
    r3 = never_list.rows(p)
    check(len(r3) == 2 and r3[1]["id"] == "R2", "never_list reloads when file changes")

# 4. ui/index.html pauses monitor polling on hidden tab and resumes on visibilitychange
ui_src = open(os.path.join(HERE, "ui", "index.html"), encoding="utf-8").read()
# critic F12: not just the two words somewhere in the page: monPoll's first statement returns while the tab is hidden, and the
# visibilitychange listener polls again when the tab shows (only for an open, unpaused monitor)
import re  # noqa: E402
m = re.search(r"function monPoll\([^)]*\)\s*\{\s*([^\n]*)", ui_src) or re.search(r"monPoll\s*=\s*(?:async\s*)?\([^)]*\)\s*=>\s*\{\s*([^\n]*)", ui_src)
check(m and "document.hidden" in m.group(1) and m.group(1).rstrip().endswith("return;"), "monPoll returns at once while the tab is hidden (its first line)")
check('document.addEventListener("visibilitychange", () => { if (!document.hidden && M.open && !M.paused) monPoll(); });' in ui_src,
      "a visible tab polls again, only for an open, unpaused monitor")

print("cli_entry_test: PASS")
