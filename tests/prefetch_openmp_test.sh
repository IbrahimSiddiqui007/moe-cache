#!/bin/bash
# TOOLS-1826: tools/ci/prefetch_openmp.sh fetches the pinned LLVM installer with retries and puts libomp.lib, libomp.dll and omp.h where llama.cpp's
# GGML_OPENMP_FETCH looks for them, so CMake does not download the installer; it reads everything from the pinned CMakeLists and fails loudly when
# the block changed. No network: stand-ins for fetch.sh and 7-Zip.
#   bash tests/prefetch_openmp_test.sh
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
S="$HERE/tools/ci/prefetch_openmp.sh"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
fails=0
check() { if eval "$1"; then echo "  ok   $2"; else echo "  FAIL $2"; fails=$((fails + 1)); fi; }
X64=16e5709785fef73c854646241c4a92c5cd574318d1b33c63330dd7721903e55c
ARM=76f44ef1ba6eeb5a65904e9500f042f588fade49952778ce48f0374daa934396

LINES=(
'    set(GGML_OPENMP_LLVM_VERSION "22.1.8")'
'    if (GGML_OPENMP_SYSTEM_PROCESSOR MATCHES "^(amd64|x86_64)$")'
'        set(GGML_OPENMP_ARCH "x64")'
'        set(GGML_OPENMP_INSTALLER_SUFFIX "win64")'
"        set(GGML_OPENMP_INSTALLER_SHA256 \"$X64\")"
'    elseif (GGML_OPENMP_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")'
'        set(GGML_OPENMP_ARCH "arm64")'
'        set(GGML_OPENMP_INSTALLER_SUFFIX "woa64")'
"        set(GGML_OPENMP_INSTALLER_SHA256 \"$ARM\")"
'    endif()'
'    set(GGML_OPENMP_CACHE_DIR "${CMAKE_BINARY_DIR}/_deps")'
'    set(GGML_OPENMP_ROOT "${GGML_OPENMP_CACHE_DIR}/llvm-openmp-${GGML_OPENMP_LLVM_VERSION}-${GGML_OPENMP_ARCH}")'
'    set(GGML_OPENMP_LIBRARY "${GGML_OPENMP_ROOT}/lib/libomp.lib")'
'    set(GGML_OPENMP_RUNTIME "${GGML_OPENMP_ROOT}/bin/libomp.dll")'
'    set(GGML_OPENMP_HEADER "${GGML_OPENMP_ROOT}/include/omp.h")'
'        set(GGML_OPENMP_INSTALLER_URL "https://github.com/llvm/llvm-project/releases/download/llvmorg-${GGML_OPENMP_LLVM_VERSION}/LLVM-${GGML_OPENMP_LLVM_VERSION}-${GGML_OPENMP_INSTALLER_SUFFIX}.exe")'
)
mkcm() {   # mkcm DIR [drop-line]: the GGML_OPENMP_FETCH lines of ggml/src/CMakeLists.txt as at b13565
  mkdir -p "$1/ggml/src"
  printf '%s\n' "${LINES[@]}" | grep -vF -- "${2:-@@none@@}" > "$1/ggml/src/CMakeLists.txt"
}
# stand-ins: fetch records "URL OUT SHA" and writes a dummy installer; 7z writes the three files into its -o folder
cat > "$T/fetch" <<'EOF'
#!/bin/bash
echo "$1 $2 $3" >> "$FETCH_LOG"; [ "${FETCH_FAIL:-}" = 1 ] && exit 1; echo exe > "$2"
EOF
cat > "$T/7z" <<'EOF'
#!/bin/bash
o=""; for a in "$@"; do case "$a" in -o*) o="${a#-o}" ;; esac; done
[ "${Z_EMPTY:-}" = 1 ] && exit 0
for f in libomp.lib libomp.dll omp.h; do echo "$f" > "$o/$f"; done
EOF
chmod +x "$T/fetch" "$T/7z"
export CI_FETCH="$T/fetch" PREFETCH_OPENMP_7Z="$T/7z" FETCH_LOG="$T/fetch.log"
run() { : > "$FETCH_LOG"; out="$(bash "$S" "$@" 2>&1)"; rc=$?; }

echo "== x64: fetches the win64 installer and puts the three files in place"
mkcm "$T/a"
run "$T/a" "$T/a/build"
R="$T/a/build/_deps/llvm-openmp-22.1.8-x64"
check '[ $rc = 0 ]' "exit 0 ($out)"
check 'grep -qxF "https://github.com/llvm/llvm-project/releases/download/llvmorg-22.1.8/LLVM-22.1.8-win64.exe $R/LLVM-22.1.8-win64.exe $X64" "$FETCH_LOG"' "fetch gets the win64 URL, the installer path in the cache folder and the x64 sha256"
check '[ -f "$R/lib/libomp.lib" ] && [ -f "$R/bin/libomp.dll" ] && [ -f "$R/include/omp.h" ]' "libomp.lib in lib/, libomp.dll in bin/, omp.h in include/"
check '[ ! -e "$R/LLVM-22.1.8-win64.exe" ] && [ ! -e "$R/extract" ]' "the installer and the extract folder are removed"
run "$T/a" "$T/a/build"
check '[ $rc = 0 ] && [ ! -s "$FETCH_LOG" ]' "a second run with the files there fetches nothing"

echo "== arm64"
run "$T/a" "$T/a/build" arm64
check '[ $rc = 0 ] && grep -q "LLVM-22.1.8-woa64.exe .*llvm-openmp-22.1.8-arm64/LLVM-22.1.8-woa64.exe $ARM\$" "$FETCH_LOG"' "arm64 gets the woa64 installer and the arm64 sha256"
check '[ -f "$T/a/build/_deps/llvm-openmp-22.1.8-arm64/bin/libomp.dll" ]' "into the -arm64 folder"

echo "== fails loudly"
mkcm "$T/b"
FETCH_FAIL=1 run "$T/b" "$T/b/build"
check '[ $rc = 1 ] && printf "%s" "$out" | grep -q "::error::prefetch_openmp: the LLVM 22.1.8 installer"' "a failed fetch fails the step"
Z_EMPTY=1 run "$T/b" "$T/b/build"
check '[ $rc = 1 ] && printf "%s" "$out" | grep -q "is not in"' "an installer without libomp fails"
check '[ ! -e "$T/b/build/_deps/llvm-openmp-22.1.8-x64/lib/libomp.lib" ]' "and puts nothing in lib/"
for i in "${!LINES[@]}"; do
  l="${LINES[$i]}"; case "$l" in *'if ('*|*'endif()'*|*'"arm64"'*|*woa64*|*"$ARM"*) continue ;; esac
  rm -rf "$T/c"; mkcm "$T/c" "$(printf '%s' "$l" | sed 's/^ *//')"
  run "$T/c" "$T/c/build"
  check '[ $rc = 1 ] && printf "%s" "$out" | grep -q "::error::prefetch_openmp"' "a CMakeLists without '$(printf '%s' "$l" | sed 's/^ *//' | cut -c1-60)' fails"
done
run "$T/none" "$T/none/build"
check '[ $rc = 1 ]' "no CMakeLists fails"
run "$T/a" "$T/a/build" x86
check '[ $rc = 2 ]' "a bad arch is refused"
run
check '[ $rc = 2 ]' "no arguments prints the usage"

echo "== the Windows server build runs it before its configure"
W="$HERE/.github/workflows/llama_patched.yml"
check 'awk "/prefetch_openmp.sh llama.cpp llama.cpp\/build x64/{s=NR} /GGML_OPENMP_FETCH=ON/{if(!f)f=NR} END{exit !(s && f && s < f)}" "$W"' "llama_patched.yml runs prefetch_openmp.sh before the configure that sets GGML_OPENMP_FETCH=ON"
check '[ "$(grep -c GGML_OPENMP_FETCH=ON "$W")" = "$(grep -c "prefetch_openmp.sh llama.cpp llama.cpp/build x64" "$W")" ]' "one prefetch step per GGML_OPENMP_FETCH configure"
check 'grep -A4 "prefetch_openmp.sh\|TOOLS-1826" "$W" | grep -q "GITHUB_TOKEN"' "the step passes the job token (fetch.sh's GitHub API route)"

[ $fails = 0 ] && echo "prefetch_openmp test: PASS" || { echo "prefetch_openmp test: $fails FAIL"; exit 1; }
