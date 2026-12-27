#!/bin/bash
# TOOLS-1826: fetch the pinned LLVM installer with retries (tools/ci/fetch.sh) and put the three files llama.cpp's GGML_OPENMP_FETCH wants (libomp.lib,
# libomp.dll, omp.h) in its cache folder BEFORE CMake configures, so the configure skips its own download. llama.cpp (ggml/src/CMakeLists.txt,
# GGML_OPENMP_FETCH block, at b13565) downloads LLVM-<version>-win64.exe from GitHub releases once, with no retry, whenever one of the three is missing.
#   tools/ci/prefetch_openmp.sh LLAMA_DIR BUILD_DIR [ARCH]      e.g. llama.cpp llama.cpp/build x64
# It reads the version, the installer name and sha256 and the cache paths from LLAMA_DIR/ggml/src/CMakeLists.txt and fails with a line that says what
# to update when any of them is not found there (the pin moved and the block changed); it never falls back quietly. 7-Zip is found as CMake finds it
# (7z, 7zz, 7za). Tests: PREFETCH_OPENMP_7Z replaces the 7-Zip found on PATH, CI_FETCH replaces tools/ci/fetch.sh.
set -u
LLAMA="${1:-}"; BUILD="${2:-}"; ARCH="${3:-x64}"
[ -n "$LLAMA" ] && [ -n "$BUILD" ] || { sed -n 2,8p "$0"; exit 2; }
case "$ARCH" in x64|arm64) ;; *) echo "::error::prefetch_openmp: bad arch '$ARCH' (x64 or arm64)"; exit 2 ;; esac
HERE="$(cd "$(dirname "$0")" && pwd)"
FETCH="${CI_FETCH:-$HERE/fetch.sh}"
CM="$LLAMA/ggml/src/CMakeLists.txt"
err() { echo "::error::prefetch_openmp: $*"; exit 1; }
[ -f "$CM" ] || err "no $CM"
want() {   # want LINE: the line must be in the CMakeLists, as written at b13565
  grep -qF -- "$1" "$CM" || err "$CM no longer has the line '$1': the GGML_OPENMP_FETCH block changed at this pin; check how it gets libomp and update this script"
}
VER="$(sed -n 's/^ *set(GGML_OPENMP_LLVM_VERSION "\([0-9][0-9.]*\)")$/\1/p' "$CM" | head -1)"
[ -n "$VER" ] || err "no set(GGML_OPENMP_LLVM_VERSION \"...\") in $CM"
# the installer suffix and sha256 of ARCH: inside its own branch only, from set(GGML_OPENMP_ARCH "<ARCH>") to the next elseif / else / endif
# (never the next architecture's lines)
BRANCH="$(sed -n "/^ *set(GGML_OPENMP_ARCH \"$ARCH\")\$/,\$p" "$CM" | sed '/^ *\(elseif\|else\|endif\) *(/q' )"
[ -n "$BRANCH" ] || err "no set(GGML_OPENMP_ARCH \"$ARCH\") in $CM"
SUF="$(printf '%s\n' "$BRANCH" | sed -n 's/^ *set(GGML_OPENMP_INSTALLER_SUFFIX "\([a-z0-9]*\)")$/\1/p' | head -1)"
SHA="$(printf '%s\n' "$BRANCH" | sed -n 's/^ *set(GGML_OPENMP_INSTALLER_SHA256 "\([0-9a-f]\{64\}\)")$/\1/p' | head -1)"
[ -n "$SUF" ] || err "no set(GGML_OPENMP_INSTALLER_SUFFIX \"...\") after set(GGML_OPENMP_ARCH \"$ARCH\") in $CM"
[ -n "$SHA" ] || err "no set(GGML_OPENMP_INSTALLER_SHA256 \"...\") after set(GGML_OPENMP_ARCH \"$ARCH\") in $CM"
want 'set(GGML_OPENMP_CACHE_DIR "${CMAKE_BINARY_DIR}/_deps")'
want 'set(GGML_OPENMP_ROOT "${GGML_OPENMP_CACHE_DIR}/llvm-openmp-${GGML_OPENMP_LLVM_VERSION}-${GGML_OPENMP_ARCH}")'
want 'set(GGML_OPENMP_LIBRARY "${GGML_OPENMP_ROOT}/lib/libomp.lib")'
want 'set(GGML_OPENMP_RUNTIME "${GGML_OPENMP_ROOT}/bin/libomp.dll")'
want 'set(GGML_OPENMP_HEADER "${GGML_OPENMP_ROOT}/include/omp.h")'
want 'set(GGML_OPENMP_INSTALLER_URL "https://github.com/llvm/llvm-project/releases/download/llvmorg-${GGML_OPENMP_LLVM_VERSION}/LLVM-${GGML_OPENMP_LLVM_VERSION}-${GGML_OPENMP_INSTALLER_SUFFIX}.exe")'
ROOT="$BUILD/_deps/llvm-openmp-$VER-$ARCH"
if [ -f "$ROOT/lib/libomp.lib" ] && [ -f "$ROOT/bin/libomp.dll" ] && [ -f "$ROOT/include/omp.h" ]; then
  echo "prefetch_openmp: libomp.lib, libomp.dll and omp.h are already in $ROOT; nothing to fetch"; exit 0
fi
URL="https://github.com/llvm/llvm-project/releases/download/llvmorg-$VER/LLVM-$VER-$SUF.exe"
INST="$ROOT/LLVM-$VER-$SUF.exe"
X="$ROOT/extract"
mkdir -p "$ROOT" || err "cannot make $ROOT"
"$FETCH" "$URL" "$INST" "$SHA" || err "the LLVM $VER installer ($URL, sha256 $SHA) could not be fetched"
Z="${PREFETCH_OPENMP_7Z:-}"
if [ -z "$Z" ]; then for n in 7z 7zz 7za; do Z="$(command -v "$n" 2>/dev/null)" && [ -n "$Z" ] && break; Z=""; done; fi
[ -n "$Z" ] || err "no 7-Zip (7z, 7zz or 7za) on PATH to extract $INST"
rm -rf "$X" && mkdir -p "$X" || err "cannot make $X"
"$Z" e -y "-o$X" "$INST" -r libomp.lib libomp.dll omp.h > /dev/null || err "7-Zip ($Z) failed on $INST"
for f in libomp.lib libomp.dll omp.h; do [ -f "$X/$f" ] || err "$f is not in $INST"; done
mkdir -p "$ROOT/lib" "$ROOT/bin" "$ROOT/include" &&
  cp "$X/libomp.lib" "$ROOT/lib/" && cp "$X/libomp.dll" "$ROOT/bin/" && cp "$X/omp.h" "$ROOT/include/" || err "cannot copy libomp into $ROOT"
rm -rf "$INST" "$X"
echo "prefetch_openmp: LLVM OpenMP $VER $ARCH libomp.lib, libomp.dll, omp.h put in $ROOT; CMake will not download the installer"
