#!/bin/bash
# PLUGIN-1455: one forced crash on a preload install must show a backtrace. A program linked to the pinned ggml calls ggml_abort (which starts gdb, as a real llama.cpp crash does)
# with the plugin preloaded; with the plugin's own LD_PRELOAD entry left in the environment gdb dies on "undefined symbol: ggml_backend_dev_by_name" and prints no frames.
# Local only (needs gdb, a built llama.cpp with ggml/include and build*/bin/libggml*.so, and a C++ compiler); not in the quick suite.
#   LL=/path/to/llama.cpp BIN=$LL/build-vk/bin tests/preload_crash_test.sh [plugin.so]      (no argument: the plugin is built here with GGML_API=4)
set -e
cd "$(dirname "$0")/.."
: "${LL:?set LL to the llama.cpp tree}"; : "${BIN:?set BIN to the directory with libggml.so and libggml-base.so}"
command -v gdb >/dev/null || { echo "preload crash test: no gdb, skipped"; exit 0; }
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
LIB="${1:-}"
if [ -z "$LIB" ]; then BUILD_DIR="$T/lib" GGML_API=4 GGML_LIB_DIR="$BIN" ./build.sh >/dev/null; LIB="$T/lib/libggml-moe-cache.so"; fi
g++ -std=c++17 -I"$LL/ggml/include" tests/preload_crash.cpp -o "$T/crash" -L"$BIN" -lggml -lggml-base -Wl,-rpath,"$BIN"
# `env` sets the variables for the crash program only: a preloaded plugin makes every other program in the shell fail the same way
timeout 120 env LD_PRELOAD="$LIB" MOE_CACHE_PRELOAD=1 "$T/crash" > "$T/out" 2>&1 || true
if grep -qi "undefined symbol" "$T/out"; then echo "FAIL: gdb died on an undefined symbol (the plugin is still in the children's LD_PRELOAD)"; cat "$T/out"; exit 1; fi
n=$(grep -cE '^#[0-9]+ ' "$T/out" || true)
[ "$n" -ge 3 ] || { echo "FAIL: no backtrace frames from gdb ($n)"; cat "$T/out"; exit 1; }
echo "preload crash test: PASS ($n frames)"
