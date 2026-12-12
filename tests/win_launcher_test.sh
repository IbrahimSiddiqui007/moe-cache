#!/usr/bin/env bash
# Model-free check of tools/win_launcher.c (AUD-003): moe-cache.exe must hand its own redirected/piped stdin, stdout and stderr to the batch file.
# Needs x86_64-w64-mingw32-gcc to compile; needs wine to run. Without mingw it SKIPS (exit 0, visible message); with mingw but no wine it only compiles.
# On the Windows PC the same check by hand: `moe-cache.exe --version > f.txt` must put the version in f.txt, `echo y | moe-cache.exe ...` must see stdin.
set -u
cd "$(dirname "$0")/.."
CC="${MINGW_CC:-x86_64-w64-mingw32-gcc}"
# source check that does not need mingw: the three std handles must be passed on (wine passes them through even without this, real Windows does not)
for w in STARTF_USESTDHANDLES hStdInput hStdOutput hStdError GetStdHandle HANDLE_FLAG_INHERIT; do
  grep -q "$w" tools/win_launcher.c || { echo "FAIL: tools/win_launcher.c does not use $w (std handles are not passed to cmd.exe)"; exit 1; }
done
echo "ok: win_launcher.c passes the std handles on"
# the argument rules (tools/win_launcher_args.h) run natively: no Windows, no wine (the PC smoke saw --version fall through to the control page)
NCC="${CC_NATIVE:-cc}"
if command -v "$NCC" >/dev/null 2>&1; then
  "$NCC" -std=c11 -Wall -Wextra -Werror -Itools tests/win_launcher_args_test.c -o /tmp/win_launcher_args_test.$$ && /tmp/win_launcher_args_test.$$ || { rm -f /tmp/win_launcher_args_test.$$; echo "FAIL: win_launcher_args_test"; exit 1; }
  rm -f /tmp/win_launcher_args_test.$$
else echo "SKIP: no native C compiler for win_launcher_args_test"; fi
# the batch file: no pause for a scripted call (arguments given), and --version / -V reach moe_cache.py itself
grep -qF 'if errorlevel 1 if [%1]==[] pause' bin/moe-cache-ui.bat || { echo "FAIL: moe-cache-ui.bat pauses after an error even when arguments were given"; exit 1; }
grep -q 'moe_cache.py" --version' bin/moe-cache-ui.bat || { echo "FAIL: moe-cache-ui.bat does not answer --version"; exit 1; }
# L7 (critic 644ebfd7): no %~1 test left (an argument with an embedded quote broke the if lines); the bracket forms are used, also for the quoted spelling
grep -q '%~1' bin/moe-cache-ui.bat && { echo "FAIL: moe-cache-ui.bat still tests %~1"; exit 1; }
grep -qF 'if /i [%1]==["--version"] goto version' bin/moe-cache-ui.bat || { echo "FAIL: the quoted --version spelling is not handled"; exit 1; }
echo "ok: moe-cache-ui.bat pauses only for a double-click and answers --version"
if ! command -v "$CC" >/dev/null 2>&1; then echo "SKIP: win_launcher_test needs $CC (mingw-w64); nothing checked"; exit 0; fi
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
"$CC" -x c -O2 -Wall -Werror -municode -static -DMC_VERSION='"9.9.9"' -o "$T/moe-cache.exe" tools/win_launcher.c || { echo "FAIL: win_launcher.c does not compile"; exit 1; }
echo "ok: win_launcher.c compiles"
if ! command -v wine >/dev/null 2>&1; then echo "SKIP: wine not found, redirect behaviour not run (compile only)"; exit 0; fi
# a stand-in kit: the batch file prints a line to stdout, a line to stderr, and echoes what it reads from stdin
printf '@echo off\r\necho OUT-%%1\r\necho ERR-%%1 1>&2\r\nset /p L=\r\necho IN-%%L%%\r\n' > "$T/moe-cache.bat"
export WINEPREFIX="$T/prefix" WINEDEBUG=-all WINEDLLOVERRIDES="mscoree,mshtml="
# stop this throwaway prefix's wineserver and services at exit, they stay running otherwise (TOOLS-1275). Only set after WINEPREFIX: -k acts on that prefix.
trap 'wineserver -k >/dev/null 2>&1; wineserver -w >/dev/null 2>&1; rm -rf "$T"' EXIT
cd "$T"
# WINDOWS-675: --version and --help print and exit without starting the batch file
wine ./moe-cache.exe --version 2>/dev/null | tr -d '\r' | grep -q '^moe-cache 9.9.9$' || { echo "FAIL: moe-cache.exe --version"; exit 1; }
for a in "--version " " --version" "-V" "--VERSION"; do
  wine ./moe-cache.exe $a 2>/dev/null | tr -d '\r' | grep -q '^moe-cache 9.9.9$' || { echo "FAIL: moe-cache.exe [$a] did not print the version"; exit 1; }
done
wine ./moe-cache.exe "--version " 2>/dev/null | tr -d '\r' | grep -q '^moe-cache 9.9.9$' || { echo "FAIL: moe-cache.exe with a trailing blank did not print the version"; exit 1; }
echo "ok: moe-cache.exe --version prints and exits (also with blanks and in capitals)"
echo hello | wine ./moe-cache.exe xyz > out.txt 2> err.txt
rc=$?
fail=0
grep -q 'OUT-xyz' out.txt || { echo "FAIL: stdout redirect lost (out.txt: $(tr -d '\r' < out.txt | head -c 200))"; fail=1; }
grep -q 'IN-hello' out.txt || { echo "FAIL: piped stdin not seen by the batch file"; fail=1; }
grep -q 'ERR-xyz' err.txt || { echo "FAIL: stderr redirect lost"; fail=1; }
[ "$rc" = 0 ] || { echo "FAIL: exit code $rc"; fail=1; }
[ "$fail" = 0 ] && echo "ok: stdin, stdout and stderr reach moe-cache.bat"
exit $fail
