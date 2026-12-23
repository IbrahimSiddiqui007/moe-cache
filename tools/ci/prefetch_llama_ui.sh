#!/bin/bash
# TOOLS-1663: fetch the prebuilt web UI of one llama.cpp release BEFORE CMake builds llama-server, with the retries of tools/ci/fetch.sh.
# llama.cpp's own fetch (scripts/ui-assets.cmake, at build time) tries each URL once with a 30 s timeout and then builds with no UI; one
# huggingface.co timeout made patch-check red on an unchanged tree (run 51326271440, 2026-12-23).
#   tools/ci/prefetch_llama_ui.sh BUILD_DIR VERSION        e.g. llama.cpp/build b13565
# It gets dist.tar.gz.sha256 and dist.tar.gz of VERSION (the archive is checked against that sha256), extracts it to
# BUILD_DIR/ui/apps/chat/dist and writes the stamp llama.cpp's script reads (BUILD_DIR/ui/apps/chat/.ui-stamp = "<bucket>|<version>"), so CMake
# says "UI: HF stamp matches '<bucket>|<version>', skipping HF fetch" and embeds these files. An archive with no index.html at its top writes no
# stamp (CMake then fetches by itself, as before). A host that stays down fails this step with fetch.sh's "download host down" line.
# LLAMA_UI_BASE replaces https://huggingface.co/buckets/<bucket>/resolve (tests: a file:// folder); LLAMA_UI_HF_BUCKET as in llama.cpp.
set -u
BUILD="${1:-}"; VER="${2:-}"
[ -n "$BUILD" ] && [ -n "$VER" ] || { sed -n 2,10p "$0"; exit 2; }
case "$VER" in *[!A-Za-z0-9._-]*) echo "::error::prefetch_llama_ui: bad version '$VER'"; exit 2 ;; esac
HERE="$(cd "$(dirname "$0")" && pwd)"
BUCKET="${LLAMA_UI_HF_BUCKET:-ggml-org/llama-ui}"
BASE="${LLAMA_UI_BASE:-https://huggingface.co/buckets/$BUCKET/resolve}/$VER"
D="$BUILD/ui/apps/chat"
mkdir -p "$D" || exit 1
Q=""; case "$BASE" in http*) Q="?download=true" ;; esac
"$HERE/fetch.sh" "$BASE/dist.tar.gz.sha256$Q" "$D/dist.tar.gz.sha256.part" || exit 1
SHA="$(grep -oE '^[0-9a-fA-F]{64}' "$D/dist.tar.gz.sha256.part" | head -1 | tr 'A-F' 'a-f')"
rm -f "$D/dist.tar.gz.sha256.part"
[ "${#SHA}" = 64 ] || { echo "::error::prefetch_llama_ui: $BASE/dist.tar.gz.sha256 is not a sha256 (the release has no prebuilt UI, or the file changed)"; exit 1; }
"$HERE/fetch.sh" "$BASE/dist.tar.gz$Q" "$D/dist.tar.gz" "$SHA" || exit 1
rm -rf "$D/dist" "$D/.ui-stamp"
mkdir -p "$D/dist" && tar -xzf "$D/dist.tar.gz" -C "$D/dist" || { echo "::error::prefetch_llama_ui: dist.tar.gz (sha256 $SHA) does not extract"; exit 1; }
if [ ! -f "$D/dist/index.html" ]; then
  echo "::warning::prefetch_llama_ui: the archive has no index.html at its top: no stamp written, llama.cpp fetches the UI itself"
  rm -rf "$D/dist"; exit 0
fi
printf '%s|%s' "$BUCKET" "$VER" > "$D/.ui-stamp"
echo "prefetch_llama_ui: UI $VER (sha256 $SHA, $(find "$D/dist" -type f | wc -l | tr -d ' ') files) in $D/dist, stamp $BUCKET|$VER written"
