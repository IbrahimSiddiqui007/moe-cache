#!/bin/bash
# Put moe-cache's PATCHED llama.cpp build (CI artifacts of .github/workflows/llama_patched.yml) into a kit folder: DEST/llama/.
#   tools/bundle_llama_patched.sh DEST SRC_DIR linux|win [TAG]
#     DEST    the kit's folder; the build goes to DEST/llama/
#     SRC_DIR the unpacked CI build: linux = llama-server + llama-fit-params + the .so files (symlinks kept); win = llama-server.exe, llama-fit-params.exe, llama-perplexity.exe, the CPU/ggml DLLs and ggml-vulkan.dll
#     TAG     the llama.cpp base the patches apply to (default b13565)
# Writes next to the server: PATCHES-moe-cache.txt (one line, read by the launcher and printed at start-up), README-moe-cache.txt, LICENSE-llama.cpp.txt.
# The source folder must hold LICENSE-shaderc.txt (copied as is with the build): llama.cpp links Shaderc statically into the Vulkan backend.
# Every patch in patches/llama.cpp/ is built in and OFF; each has its own environment switch (patches/llama.cpp/README.md).
# LLAMA_LICENSE_FILE=PATH copies that licence file instead of fetching llama.cpp's from GitHub (tests, offline builds).
set -e
HERE="$(cd "$(dirname "$0")/.." && pwd)"
D="$1"; S="$2"; P="$3"; TAG="${4:-b13565}"
[ -n "$D" ] && [ -d "$S" ] && { [ "$P" = linux ] || [ "$P" = win ]; } || { sed -n 2,9p "$0"; exit 1; }
EXE=llama-server; [ "$P" = win ] && EXE=llama-server.exe
[ -f "$S/$EXE" ] || { echo "FAIL: no $EXE in $S"; exit 1; }
FIT=llama-fit-params; [ "$P" = win ] && FIT=llama-fit-params.exe
[ -f "$S/$FIT" ] || { echo "FAIL: no $FIT in $S (the planner measures the compute buffer with it; LAUNCHER-1236)"; exit 1; }
[ "$P" = linux ] || [ -f "$S/llama-perplexity.exe" ] || { echo "FAIL: no llama-perplexity.exe in $S (the quality gate and the --approx canary need the kit's own build; TOOLS-1504)"; exit 1; }
[ "$P" = linux ] || [ -f "$S/ggml-vulkan.dll" ] || { echo "FAIL: no ggml-vulkan.dll in $S (the Vulkan artifact was not unpacked next to the server)"; exit 1; }
NUMS="$(cd "$HERE/patches/llama.cpp" && ls -1 [0-9]*.patch | sed 's/-.*//' | paste -sd, -)"
# llama.cpp (since b13565, the pin; it replaced our patch 0096) links Shaderc, glslang and SPIRV-Tools into the Vulkan backend statically: their licence must ship with the build (llama_patched.yml copies it)
SHADERC=yes
[ "$SHADERC" = no ] || [ -f "$S/LICENSE-shaderc.txt" ] || { echo "FAIL: no LICENSE-shaderc.txt in $S (llama.cpp links Shaderc statically into the Vulkan backend; its licence ships with the build)"; exit 1; }
[ -n "$NUMS" ] || { echo "FAIL: no patches in patches/llama.cpp"; exit 1; }
N0108="$(cd "$HERE/patches/llama.cpp" && for p in 0108-*.patch; do [ -f "$p" ] && sha256sum "$p" | cut -c1-16; done)"
HOF=""; HOALL=yes
for n in 0099 0101 0107; do
  f=""; for g in "$HERE"/patches/llama.cpp/$n-*.patch; do [ -f "$g" ] && f="$g"; done
  if [ -n "$f" ]; then HOF="$HOF $f"; else HOALL=no; fi
done
HODIG=""; [ "$HOALL" = yes ] && HODIG="$(cat $HOF | sha256sum | cut -c1-16)"     # the hand-over patches together (same recipe as tools/apply_llama_patches.sh)
CONTENT="$(export LC_ALL=C; cd "$HERE/patches/llama.cpp" && for p in [0-9]*.patch; do case "$p" in 0108-*) ;; *) cat "$p";; esac; done | sha256sum | cut -c1-16)"
# LAUNCHER-1608: the list in the kit's PATCHES-moe-cache.txt must be what the CI build APPLIED (tools/apply_llama_patches.sh writes PATCHES-applied.txt, the build copies it beside llama-server), not only
# the patch files of the checkout the kit is assembled in. A build without the manifest, or one that disagrees, is refused; LLAMA_BUNDLE_ALLOW_NO_MANIFEST=1 (offline tests, an older artifact) bundles it with a
# WARNING: the launcher cannot then tell the list from the binary and the note stays unverified.
if [ -f "$S/PATCHES-applied.txt" ]; then
  APPLIED="$(head -n1 "$S/PATCHES-applied.txt" | tr -d '\r\n ')"
  APPLIED_CONTENT="$(sed -n 2p "$S/PATCHES-applied.txt" | tr -d '\r\n')"
  APPLIED_0108="$(grep '^patch 0108 content' "$S/PATCHES-applied.txt" | tr -d '\r\n')"
  [ "$APPLIED_0108" = "${N0108:+patch 0108 content $N0108}" ] || { echo "FAIL: the build's 0108 digest line ($APPLIED_0108) differs from the checkout's 0108 ($N0108): the compute-neutral patch is not the one that was built"; exit 1; }
  APPLIED_HO="$(grep '^patch handover content' "$S/PATCHES-applied.txt" | tr -d '\r\n')"
  [ "$APPLIED_HO" = "${HODIG:+patch handover content $HODIG}" ] || { echo "FAIL: the build's hand-over digest line ($APPLIED_HO) differs from the checkout's ($HODIG): the hand-over patches are not the ones that were built"; exit 1; }
  [ "$APPLIED_CONTENT" = "patch content $CONTENT" ] || { echo "FAIL: the build's patch content ($APPLIED_CONTENT) differs from the checkout's ($CONTENT): a patch file was edited after the build"; exit 1; }
  [ "$APPLIED" = "$NUMS" ] || { echo "FAIL: the build's own PATCHES-applied.txt ($APPLIED) differs from patches/llama.cpp ($NUMS): the kit is assembled from another checkout than the one the build was made from"; exit 1; }
  # Codex ac112b91 (5): the Windows Vulkan DLL comes from its own CI job: its manifest must be the same as the server's, and its sha256 the one that job recorded
  if [ "$P" = win ]; then
    [ -f "$S/PATCHES-applied-vulkan.txt" ] && [ -f "$S/ggml-vulkan.dll.sha256" ] || { echo "FAIL: the Vulkan artifact has no PATCHES-applied-vulkan.txt / ggml-vulkan.dll.sha256 in $S (LAUNCHER-1608): the DLL is not bound to a manifest"; exit 1; }
    cmp -s <(tr -d '\r' < "$S/PATCHES-applied.txt") <(tr -d '\r' < "$S/PATCHES-applied-vulkan.txt") || { echo "FAIL: the server's and the Vulkan DLL's applied-patches manifests differ: artifacts of different builds (mixed artifacts)"; exit 1; }
    [ "$(tr -d '\r\n ' < "$S/ggml-vulkan.dll.sha256")" = "$(sha256sum "$S/ggml-vulkan.dll" | cut -d' ' -f1)" ] || { echo "FAIL: ggml-vulkan.dll does not match the sha256 its build job recorded (a different or altered DLL)"; exit 1; }
  fi
elif [ "$LLAMA_BUNDLE_ALLOW_NO_MANIFEST" = 1 ]; then
  echo "WARNING: no PATCHES-applied.txt in $S: the patch list is taken from the checkout's patch files, not from the build (LLAMA_BUNDLE_ALLOW_NO_MANIFEST=1)" >&2
else
  echo "FAIL: no PATCHES-applied.txt in $S (the CI build writes it beside the server: LAUNCHER-1608); LLAMA_BUNDLE_ALLOW_NO_MANIFEST=1 bundles an older build anyway"; exit 1
fi
# the patches that are ON in the build by default (PREFILL-093 critic N3 12-23: "switches all off" was no longer true with 0111); the launcher reads both forms
ONNUMS=$(echo "$NUMS" | tr ',' '\n' | grep -xE '0108|0111' | paste -sd, -)
if [ -n "$ONNUMS" ]; then LINE="llama.cpp $TAG + moe-cache patches $NUMS built in, switches off except $ONNUMS (on by default)"
else LINE="llama.cpp $TAG + moe-cache patches $NUMS built in, switches all off"; fi
rm -rf "$D/llama"; mkdir -p "$D/llama"
cp -a "$S"/. "$D/llama/"
[ "$P" = linux ] && chmod +x "$D/llama/llama-server" && chmod +x "$D/llama/llama-fit-params"
if [ -n "$LLAMA_LICENSE_FILE" ]; then cp "$LLAMA_LICENSE_FILE" "$D/llama/LICENSE-llama.cpp.txt"
else "$HERE/tools/ci/fetch.sh" "https://raw.githubusercontent.com/ggml-org/llama.cpp/$TAG/LICENSE" "$D/llama/LICENSE-llama.cpp.txt" || exit 1; fi    # retried with backoff
NL='\n'; [ "$P" = win ] && NL='\r\n'
[ -f "$S/PATCHES-applied.txt" ] && printf '%s%b%s%b%b%b' "$LINE" "$NL" "patch content $CONTENT" "$NL" "${N0108:+patch 0108 content $N0108$NL}" "${HODIG:+patch handover content $HODIG$NL}" > "$D/llama/PATCHES-moe-cache.txt" || printf '%s%b' "$LINE" "$NL" > "$D/llama/PATCHES-moe-cache.txt"
{
  printf 'llama.cpp %s with moe-cache patches (%s), built from the official source by GitHub Actions (.github/workflows/llama_patched.yml).%b' "$TAG" "$NUMS" "$NL"
  printf 'The patches are in patches/llama.cpp/ of the moe-cache repository; the build is otherwise unmodified. Licence: MIT (LICENSE-llama.cpp.txt).%b' "$NL"
  if [ "$SHADERC" = yes ]; then printf 'The Vulkan backend has Shaderc, glslang and SPIRV-Tools linked in statically (runtime shader generation in llama.cpp): their licences (Apache-2.0 and others) are in LICENSE-shaderc.txt.%b' "$NL"; fi
  printf 'Every patch that changes behaviour is built in but OFF: each has its own environment switch and does nothing until it is set (patches/llama.cpp/README.md). One error-path fix (0093) has no switch: it only acts when a Vulkan allocation fails. With no switch set the server answers as the official build.%b' "$NL"
  printf 'To use the official build instead, download it from https://github.com/ggml-org/llama.cpp/releases/tag/%s and point LLAMA_SERVER at its llama-server. moe-cache finds this one here otherwise.%b' "$TAG" "$NL"
  if [ "$P" = linux ]; then printf 'The Vulkan build needs the system Vulkan loader and a driver: sudo apt install libvulkan1 mesa-vulkan-drivers (Ubuntu / Debian). Without a GPU it runs on the CPU.\n'; fi
} > "$D/llama/README-moe-cache.txt"
echo "bundled patched llama.cpp ($LINE) in $D/llama"
