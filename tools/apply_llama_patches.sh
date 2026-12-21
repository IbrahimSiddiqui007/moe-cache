#!/bin/bash
# Apply patches/llama.cpp/*.patch, in name order, to a llama.cpp checkout pinned at the base commit.
#   tools/apply_llama_patches.sh LLAMA_CPP_DIR
# Env: LLAMA_PATCH_DIR (default patches/llama.cpp), LLAMA_BASE_COMMIT (default b13565).
set -e
HERE="$(cd "$(dirname "$0")/.." && pwd)"
DIR="${1:?usage: apply_llama_patches.sh LLAMA_CPP_DIR}"
PDIR="${LLAMA_PATCH_DIR:-$HERE/patches/llama.cpp}"
BASE="${LLAMA_BASE_COMMIT:-223a76a1f31bb95728a96ea5278a11c5f469a9c3}"   # release b13565 (ggml 1.3.0, our API 4 tag; PATCH-1336)
git -C "$DIR" rev-parse --git-dir >/dev/null 2>&1 || { echo "FAIL: $DIR is not a git checkout"; exit 1; }
HEAD_SHA="$(git -C "$DIR" rev-parse HEAD)"
[ "$HEAD_SHA" = "$BASE" ] || { echo "FAIL: $DIR is at $HEAD_SHA, the patches need $BASE"; exit 1; }
git -C "$DIR" diff --quiet HEAD || { echo "FAIL: $DIR has uncommitted changes"; exit 1; }
n=0
APPLIED=""
shopt -s nullglob
export LC_ALL=C       # glob order = name order whatever the locale; no word splitting, so a path with spaces works (AUD-064)
for p in "$PDIR"/*.patch; do
  echo "check $(basename "$p")"
  git -C "$DIR" apply --check "$p" || { echo "FAIL: $(basename "$p") does not apply to $BASE"; exit 1; }
  git -C "$DIR" apply "$p" || { echo "FAIL: applying $(basename "$p")"; exit 1; }
  n=$((n+1))
  APPLIED="${APPLIED:+$APPLIED,}$(basename "$p" | sed 's/-.*//')"
done
# LAUNCHER-1608: what was really applied, one line of patch numbers, written next to the checkout (untracked); the CI build copies it beside llama-server and tools/bundle_llama_patched.sh builds the kit's
# PATCHES-moe-cache.txt from it, so the list the launcher reads names the patches of THIS build, not the files of whatever checkout the kit is assembled in
# critic-fable-1 L1: line 4 (written last below) = the base commit and the CI run, so a DLL of another run with the same patches does not pass "mixed artifacts"
# critic-opus-20 M1: line 2 = hash of the CONTENT of every applied patch except the compute-neutral 0108 (patch files are edited in place, so numbers alone do not say what was built)
CONTENT="$(for p in "$PDIR"/*.patch; do case "$(basename "$p")" in 0108-*) ;; *) cat "$p";; esac; done | sha256sum | cut -c1-16)"
printf '%s\npatch content %s\n' "$APPLIED" "$CONTENT" > "$DIR/PATCHES-applied.txt"
# Codex ac112b91 (4): the digest of the compute-neutral 0108 itself (the exemption holds only for the reviewed content: planner/load_record.py NEUTRAL_PATCH_DIGESTS)
for p in "$PDIR"/0108-*.patch; do printf 'patch 0108 content %s\n' "$(sha256sum "$p" | cut -c1-16)" >> "$DIR/PATCHES-applied.txt"; done
# LAUNCHER hand-over default (R21 F7/F10, 12-20): the digest of the three hand-over patches together (0099 the hand-over, 0101 its cap + engage counter, 0107 the NaN fix), so the launcher turns the
# default on only for a kit that carries exactly the reviewed content of them (a rebase that breaks 0107 must not pass on the numbers alone). Same recipe in tools/bundle_llama_patched.sh and the launcher's constant.
HOF=""; HOALL=yes
for hn in 0099 0101 0107; do
  f=""; for g in "$PDIR"/$hn-*.patch; do [ -f "$g" ] && f="$g"; done          # one file per number; nothing matched (also with nullglob) = the set is not complete
  if [ -n "$f" ]; then HOF="$HOF $f"; else HOALL=no; fi
done
if [ "$HOALL" = yes ]; then
  printf 'patch handover content %s\n' "$(cat $HOF | sha256sum | cut -c1-16)" >> "$DIR/PATCHES-applied.txt"
fi
printf 'built from %s in run %s attempt %s\n' "$BASE" "${GITHUB_RUN_ID:-local}" "${GITHUB_RUN_ATTEMPT:-1}" >> "$DIR/PATCHES-applied.txt"
echo "OK: $n patch(es) applied to $BASE"
