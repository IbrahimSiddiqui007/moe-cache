#!/bin/bash
# TOOLS-1825: tools/ci/seed_openmp_license.sh puts LLVM OpenMP's licence where llama.cpp's GGML_OPENMP_FETCH looks for it, so CMake does not download
# it; it reads version, sha256 and cache path from the pinned CMakeLists and fails loudly when any of them changed. No network.
#   bash tests/seed_openmp_license_test.sh
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
S="$HERE/tools/ci/seed_openmp_license.sh"
COPY="$HERE/tools/ci/llvm-openmp-LICENSE.TXT"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
fails=0
check() { if eval "$1"; then echo "  ok   $2"; else echo "  FAIL $2"; fails=$((fails + 1)); fi; }
SHA="$(sha256sum "$COPY" | cut -d' ' -f1)"

mkcm() {   # mkcm DIR VERSION SHA [drop-line]: the GGML_OPENMP_FETCH lines of ggml/src/CMakeLists.txt as at b13565
  mkdir -p "$1/ggml/src"
  {
    echo 'if (GGML_OPENMP_FETCH)'
    echo "    set(GGML_OPENMP_LLVM_VERSION \"$2\")"
    echo '    set(GGML_OPENMP_CACHE_DIR "${CMAKE_BINARY_DIR}/_deps")'
    echo '    set(GGML_OPENMP_ROOT "${GGML_OPENMP_CACHE_DIR}/llvm-openmp-${GGML_OPENMP_LLVM_VERSION}-${GGML_OPENMP_ARCH}")'
    echo '    set(GGML_OPENMP_LICENSE "${GGML_OPENMP_ROOT}/LICENSE.TXT")'
    echo "    set(GGML_OPENMP_LICENSE_SHA256 \"$3\")"
    echo 'endif()'
  } | grep -vF -- "${4:-@@none@@}" > "$1/ggml/src/CMakeLists.txt"
}

echo "== the copy is the pinned licence (b13565: LLVM 22.1.8)"
check '[ "$SHA" = fdad1758a9e1f9d5a81e18879b3406772115edc92c24bfa36b70c654f325e8e4 ]' "tools/ci/llvm-openmp-LICENSE.TXT has the sha256 llama.cpp b13565 expects"
check '! grep -q $'"'"'\r'"'"' "$COPY"' "the copy has LF line ends (a CRLF copy would not match)"

echo "== seeds the cache folder"
mkcm "$T/a" 22.1.8 "$SHA"
out="$(bash "$S" "$T/a" "$T/a/build" 2>&1)"; rc=$?
check '[ $rc = 0 ]' "exit 0 ($out)"
check 'cmp -s "$COPY" "$T/a/build/_deps/llvm-openmp-22.1.8-x64/LICENSE.TXT"' "the licence is at build/_deps/llvm-openmp-22.1.8-x64/LICENSE.TXT"
out="$(bash "$S" "$T/a" "$T/a/build" arm64 2>&1)"; rc=$?
check '[ $rc = 0 ] && [ -f "$T/a/build/_deps/llvm-openmp-22.1.8-arm64/LICENSE.TXT" ]' "arm64 goes to the -arm64 folder"
out="$(bash "$S" "$T/a" "$T/a/build" x86 2>&1)"; rc=$?
check '[ $rc = 2 ]' "a bad arch is refused"

echo "== fails loudly when the pin changed"
mkcm "$T/b" 23.1.0 0000000000000000000000000000000000000000000000000000000000000000
out="$(bash "$S" "$T/b" "$T/b/build" 2>&1)"; rc=$?
check '[ $rc = 1 ] && printf "%s" "$out" | grep -q "replace it with openmp/LICENSE.TXT of llvmorg-23.1.0"' "another sha256 says which licence to put in"
check '[ ! -e "$T/b/build/_deps" ]' "and seeds nothing"
for drop in GGML_OPENMP_LLVM_VERSION GGML_OPENMP_LICENSE_SHA256 'GGML_OPENMP_CACHE_DIR "' 'set(GGML_OPENMP_ROOT' 'set(GGML_OPENMP_LICENSE "'; do
  rm -rf "$T/c"; mkcm "$T/c" 22.1.8 "$SHA" "$drop"
  out="$(bash "$S" "$T/c" "$T/c/build" 2>&1)"; rc=$?
  check '[ $rc = 1 ] && printf "%s" "$out" | grep -q "::error::seed_openmp_license"' "a CMakeLists without the '$drop' line fails"
done
out="$(bash "$S" "$T/none" "$T/none/build" 2>&1)"; rc=$?
check '[ $rc = 1 ]' "no CMakeLists fails"
out="$(bash "$S" 2>&1)"; rc=$?
check '[ $rc = 2 ]' "no arguments prints the usage"

echo "== the Windows server build seeds it before its configure"
W="$HERE/.github/workflows/llama_patched.yml"
check 'awk "/seed_openmp_license.sh llama.cpp llama.cpp\/build/{s=NR} /GGML_OPENMP_FETCH=ON/{if(!f)f=NR} END{exit !(s && f && s < f)}" "$W"' "llama_patched.yml runs the seed step before the configure that sets GGML_OPENMP_FETCH=ON"
check '[ "$(grep -c GGML_OPENMP_FETCH=ON "$W")" = "$(grep -c "seed_openmp_license.sh llama.cpp llama.cpp/build" "$W")" ]' "one seed step per GGML_OPENMP_FETCH configure"

[ $fails = 0 ] && echo "seed_openmp_license test: PASS" || { echo "seed_openmp_license test: $fails FAIL"; exit 1; }
