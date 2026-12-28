#!/usr/bin/env bash
# The first line of the kit's llama/PATCHES-moe-cache.txt, the one place it is built (critic e1a1ee3f F1: the release and kit workflows
# grepped a copy of the old text). tools/bundle_llama_patched.sh writes it; .github/workflows/release.yml and kit_patched.yml check for it;
# bin/moe_cache.py llama_patch_codes() parses it (both forms). tests/kit_patch_line_test.py ties them together.
#   tools/kit_patch_line.sh [TAG] [NUMS]     TAG default b13565; NUMS default: the patch numbers in patches/llama.cpp, comma-separated
# The patches that are ON in the build by default (0108, 0111, 0117, 0118, 0119, 0131) are named; with none, the old "switches all off" line.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
TAG="${1:-b13565}"
NUMS="${2:-$(cd "$HERE/patches/llama.cpp" && ls -1 [0-9]*.patch | sed 's/-.*//' | paste -sd, -)}"
ON="$(echo "$NUMS" | tr ',' '\n' | grep -xE '0108|0111|0117|0118|0119|0131' | paste -sd, - || true)"
if [ -n "$ON" ]; then
  echo "llama.cpp $TAG + moe-cache patches $NUMS built in, switches off except $ON (on by default)"
else
  echo "llama.cpp $TAG + moe-cache patches $NUMS built in, switches all off"
fi
