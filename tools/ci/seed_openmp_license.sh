#!/bin/bash
# TOOLS-1825: put LLVM OpenMP's LICENSE.TXT where llama.cpp's GGML_OPENMP_FETCH looks for it, BEFORE CMake configures, so the configure does not
# download it. llama.cpp (ggml/src/CMakeLists.txt, GGML_OPENMP_FETCH block, line 306 at b13565) downloads
# https://raw.githubusercontent.com/llvm/llvm-project/llvmorg-<version>/openmp/LICENSE.TXT once, with no retry, whenever the file in its cache folder
# is missing or has another sha256; that one download failed the Windows server job twice in a row (run 52001774949). There is no CMake option that
# skips it: the file ships next to libomp.dll. The copy here (tools/ci/llvm-openmp-LICENSE.TXT) is that file, byte for byte.
#   tools/ci/seed_openmp_license.sh LLAMA_DIR BUILD_DIR [ARCH]      e.g. llama.cpp llama.cpp/build x64
# It reads the LLVM version, the licence sha256 and the cache path from LLAMA_DIR/ggml/src/CMakeLists.txt. If any of them is not found there (the pin
# moved and the block changed), or the pinned sha256 is not the copy's, it fails with a line that says what to update; it never falls back quietly.
set -u
LLAMA="${1:-}"; BUILD="${2:-}"; ARCH="${3:-x64}"
[ -n "$LLAMA" ] && [ -n "$BUILD" ] || { sed -n 2,9p "$0"; exit 2; }
case "$ARCH" in x64|arm64) ;; *) echo "::error::seed_openmp_license: bad arch '$ARCH' (x64 or arm64)"; exit 2 ;; esac
HERE="$(cd "$(dirname "$0")" && pwd)"
COPY="$HERE/llvm-openmp-LICENSE.TXT"
CM="$LLAMA/ggml/src/CMakeLists.txt"
err() { echo "::error::seed_openmp_license: $*"; exit 1; }
[ -f "$CM" ] || err "no $CM"
want() {   # want LINE: the line must be in the CMakeLists, as written at b13565
  grep -qF -- "$1" "$CM" || err "$CM no longer has the line '$1': the GGML_OPENMP_FETCH block changed at this pin; check where it keeps the licence and update this script"
}
VER="$(sed -n 's/^ *set(GGML_OPENMP_LLVM_VERSION "\([0-9][0-9.]*\)")$/\1/p' "$CM" | head -1)"
SHA="$(sed -n 's/^ *set(GGML_OPENMP_LICENSE_SHA256 "\([0-9a-f]\{64\}\)")$/\1/p' "$CM" | head -1)"
[ -n "$VER" ] || err "no set(GGML_OPENMP_LLVM_VERSION \"...\") in $CM"
[ -n "$SHA" ] || err "no set(GGML_OPENMP_LICENSE_SHA256 \"...\") in $CM"
want 'set(GGML_OPENMP_CACHE_DIR "${CMAKE_BINARY_DIR}/_deps")'
want 'set(GGML_OPENMP_ROOT "${GGML_OPENMP_CACHE_DIR}/llvm-openmp-${GGML_OPENMP_LLVM_VERSION}-${GGML_OPENMP_ARCH}")'
want 'set(GGML_OPENMP_LICENSE "${GGML_OPENMP_ROOT}/LICENSE.TXT")'
HAVE="$(sha256sum "$COPY" 2>/dev/null | cut -d' ' -f1)"
[ "$HAVE" = "$SHA" ] || err "the pin wants LLVM OpenMP $VER's licence with sha256 $SHA, but $COPY has sha256 ${HAVE:-none}: replace it with openmp/LICENSE.TXT of llvmorg-$VER"
DEST="$BUILD/_deps/llvm-openmp-$VER-$ARCH/LICENSE.TXT"
mkdir -p "$(dirname "$DEST")" && cp "$COPY" "$DEST" || err "cannot write $DEST"
[ "$(sha256sum "$DEST" | cut -d' ' -f1)" = "$SHA" ] || err "$DEST does not match sha256 $SHA after the copy"
echo "seed_openmp_license: LLVM OpenMP $VER licence (sha256 $SHA) put at $DEST; CMake will not download it"
