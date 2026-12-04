#!/bin/bash
# Build the plugin. It needs a C++17 compiler and the directory that contains libggml-base.so (it comes with your llama.cpp install).
#   GGML_LIB_DIR   directory with libggml-base.so (default: searched in common places and next to llama-server)
#   --portable     build a library for the prebuilt release: no link to libggml-base (symbols come from the llama-server that loads it) and no glibc 2.38 symbols.
#   --windows      cross-compile ggml-moe-cache.dll with mingw-w64 (x86_64-w64-mingw32-g++, dlltool). Load it with GGML_BACKEND_PATH.
#                  Output: build/win/ or BUILD_DIR (e.g. BUILD_DIR=build/win-api3 GGML_API=3 keeps an API 2 and an API 3 DLL side by side). Tested on Windows 11 + AMD (llama.cpp b11669, API 3) and on the MSI Claw.
# The ggml headers are included in third_party/, so no llama.cpp source is needed. They match ggml 0.25.1 (llama.cpp commit 7fe450e19).
#   GGML_API=3     build against the ggml 0.26 headers (backend API 3, llama.cpp commit 23b0202a1) instead of 0.25.1 (API 2)
#   GGML_API=4     build against the ggml 1.x headers (llama.cpp b12969, ggml 1.1.1; backend API still 3, but the op numbers moved at 1.0: separate build, tagged moe-cache-api=4; needed for Inkling 2 and other new architectures)
#   BUILD_DIR      output directory (default build; use another one to keep an API 2 and an API 3 build side by side)
set -e
cd "$(dirname "$0")"
HDR=third_party/ggml; OUT="${BUILD_DIR:-build}"
# GGML_API must be 2, 3 or 4 (or unset = 2): any other value (GGML_API=4, a typo) used to build silently against the API 2 headers
case "${GGML_API:-2}" in 2) ;; 3) HDR=third_party/ggml-v3 ;; 4) HDR=third_party/ggml-v4; MOE_CACHE_CXXFLAGS="-DMC_API_TAG=4 ${MOE_CACHE_CXXFLAGS:-}" ;; *) echo "build.sh: GGML_API must be 2, 3 or 4 (got '$GGML_API'); unset means 2" >&2; exit 1 ;; esac
# the git commit goes into the plugin's start-up line (log text only). A source tree without .git (a release) uses its BUILD_COMMIT file; none = "unknown" (LAUNCHER-1281)
MC_COMMIT=""; if [ -e .git ]; then MC_COMMIT="$(git rev-parse --short=9 HEAD 2>/dev/null || true)"; fi     # git only for a checkout of its own: a kit unpacked inside another repo must not name that repo's commit
if [ -n "$MC_COMMIT" ] && [ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]; then MC_COMMIT="$MC_COMMIT-dirty"; fi
[ -n "$MC_COMMIT" ] || MC_COMMIT="$(head -c 40 BUILD_COMMIT 2>/dev/null | tr -cd 'a-f0-9-dirty')"
case "$MC_COMMIT" in *[!a-z0-9-]*|"") MC_COMMIT=unknown ;; esac
MOE_CACHE_CXXFLAGS="-DMC_BUILD_COMMIT=$MC_COMMIT ${MOE_CACHE_CXXFLAGS:-}"
if [ "$1" = "--windows" ]; then
  # MINGW_CXX: the compiler (default x86_64-w64-mingw32-g++; a UCRT one such as x86_64-w64-mingw32ucrt-g++ matches official llama.cpp's C runtime)
  W="${BUILD_DIR:-build/win}"; M=x86_64-w64-mingw32; CXX="${MINGW_CXX:-$M-g++}"; mkdir -p "$W"
  $CXX -O2 ${MOE_CACHE_CXXFLAGS:-} -std=c++17 -Wall -Wno-unused-function -I$HDR/include -I$HDR/src -c src/moe_cache_plugin.cpp -o $W/plugin.o
  # ggml's functions live in two DLLs: the backend registry (ggml-backend-reg.cpp) in ggml.dll, everything else in ggml-base.dll. Importing all of
  # them from ggml-base.dll made Windows refuse to load the plugin (found on the MSI Claw, 2026-10-15). Same 16 names in ggml 0.25.1 and 0.26.0.
  REG=" ggml_backend_dev_by_name ggml_backend_dev_by_type ggml_backend_dev_count ggml_backend_dev_get ggml_backend_device_register ggml_backend_init_best ggml_backend_init_by_name ggml_backend_init_by_type ggml_backend_load ggml_backend_load_all ggml_backend_load_all_from_path ggml_backend_reg_by_name ggml_backend_reg_count ggml_backend_reg_get ggml_backend_register ggml_backend_unload "
  $M-nm -u $W/plugin.o | awk '$1=="U" && ($2 ~ /^ggml_/ || $2 ~ /^gguf_/) {print $2}' | sort -u > $W/imports.txt
  ( echo "LIBRARY ggml-base.dll"; echo EXPORTS; while read -r f; do case "$REG" in *" $f "*) ;; *) echo "$f";; esac; done < $W/imports.txt ) > $W/ggml-base.def
  ( echo "LIBRARY ggml.dll"; echo EXPORTS; while read -r f; do case "$REG" in *" $f "*) echo "$f";; esac; done < $W/imports.txt ) > $W/ggml.def
  $M-dlltool -d $W/ggml-base.def -l $W/libggml-base.dll.a -D ggml-base.dll
  $M-dlltool -d $W/ggml.def -l $W/libggml.dll.a -D ggml.dll
  # -static links the mingw threads runtime in: a DLL that needs libwinpthread-1.dll does not load on a normal Windows machine (found on the Claw)
  $CXX -shared ${MOE_CACHE_CXXFLAGS:-} -o $W/ggml-moe-cache.dll $W/plugin.o $W/libggml-base.dll.a $W/libggml.dll.a -static -static-libgcc -static-libstdc++ -Wl,--exclude-all-symbols -Wl,--no-insert-timestamp
  echo "built $W/ggml-moe-cache.dll (tested on Windows 11 + AMD, llama.cpp b11669, b11966, b12064, b12207 and, in CI, b12651, b12931 and b12969)"
  exit 0
fi
# MOE_CACHE_CXXFLAGS: extra compiler flags (CI uses it for a test-only mutant build)
HARDEN="-U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2 -fstack-protector-strong"   # same on every compiler, not only on distros that turn it on
LDHARDEN="-Wl,-z,relro,-z,now"
if [ "$1" = "--portable" ]; then
  mkdir -p $OUT
  gcc -O2 -fPIC -std=gnu99 -U_GNU_SOURCE -c src/compat_glibc.c -o $OUT/compat_glibc.o 2>/dev/null || gcc -O2 -fPIC -std=c99 -c src/compat_glibc.c -o $OUT/compat_glibc.o
  g++ -O2 $HARDEN ${MOE_CACHE_CXXFLAGS:-} -fPIC -shared -std=c++17 -Wall -Wno-unused-function -I$HDR/include -I$HDR/src src/moe_cache_plugin.cpp $OUT/compat_glibc.o \
      -o $OUT/libggml-moe-cache.so -lpthread -ldl -Wl,-z,undefs -Wl,--as-needed $LDHARDEN
  echo "built portable $OUT/libggml-moe-cache.so"
  exit 0
fi
LIBS="${GGML_LIB_DIR:-}"
if [ -z "$LIBS" ]; then
  LS="$(command -v "${LLAMA_SERVER:-llama-server}" 2>/dev/null || true)"
  for d in ${LS:+"$(dirname "$(readlink -f "$LS")")"} ${LS:+"$(dirname "$(readlink -f "$LS")")/../lib"} /usr/lib/llama.cpp-cuda /usr/local/lib /usr/lib /usr/lib64 /usr/lib/x86_64-linux-gnu; do
    if ls "$d"/libggml-base.so* >/dev/null 2>&1; then LIBS="$d"; break; fi
  done
fi
[ -n "$LIBS" ] || { echo "libggml-base.so not found. Set GGML_LIB_DIR to the directory of your llama.cpp libraries."; exit 1; }
LIBS="$(cd "$LIBS" && pwd)"      # absolute: the rpath written into the plugin must not depend on the directory it is loaded from (AUD-064)
BASE="$(ls "$LIBS"/libggml-base.so "$LIBS"/libggml-base.so.* 2>/dev/null | head -1)"
mkdir -p $OUT
echo "using libggml-base from $LIBS"
g++ -O2 $HARDEN ${MOE_CACHE_CXXFLAGS:-} -fPIC -shared -std=c++17 -Wall -Wno-unused-function -I$HDR/include -I$HDR/src src/moe_cache_plugin.cpp -o $OUT/libggml-moe-cache.so -lpthread -ldl "$BASE" -Wl,-rpath,"$LIBS" $LDHARDEN
echo "built $OUT/libggml-moe-cache.so"
