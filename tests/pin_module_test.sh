#!/bin/bash
# PLUGIN-1416: plat::pin_module keeps a Windows module loaded through FreeLibrary (so the plugin's static state guard never joins threads under the loader
# lock on an explicit unload). Cross-builds a tiny DLL that includes src/platform.h with mingw and runs it under wine; skips (exit 0, says so) without them.
set -u
cd "$(dirname "$0")/.."
M=x86_64-w64-mingw32-g++
command -v $M >/dev/null && command -v wine >/dev/null || { echo "skip: mingw g++ or wine missing"; exit 0; }
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
$M -shared -static -O1 -Isrc -o "$T/pindll.dll" tests/pin_module_dll.cpp || { echo "FAIL: dll build"; exit 1; }
$M -static -o "$T/t.exe" tests/pin_module_main.cpp || { echo "FAIL: exe build"; exit 1; }
out=$(cd "$T" && WINEDEBUG=-all timeout 120 wine t.exe 2>/dev/null | tr -d "\r"); echo "$out"
echo "$out" | grep -q "^unpinned: .*unloaded" && echo "$out" | grep -q "^pinned: .*still loaded" && echo "$out" | grep -qx "ok" && { echo "pin_module: ok"; exit 0; }
echo "pin_module: FAIL"; exit 1
