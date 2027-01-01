#!/bin/bash
# Smoke the assets of a release DRAFT before it is published (role_release.md step 10; TOOLS-2021 A07): tools/release_smoke.sh vX.Y.Z
# Downloads the assets into a new empty folder, checks SHA256SUMS and SHA256SUMS-windows, verifies each file's attestation (gh attestation verify,
# not the two checksum lists), unpacks the linux tarball and runs its launcher --version and `server --help`. On success it writes the stamp
# $(git rev-parse --git-dir)/release_smoke_<tag> holding the sha256 of the draft's SHA256SUMS; tools/publish_release.sh refuses without a stamp that matches.
# Needs `gh` logged in. Changes nothing on GitHub. Exit 0 = PASS, 1 = a check failed.
set -uo pipefail
TAG="${1:-}"; REPO="${GITHUB_REPOSITORY:-IbrahimSiddiqui007/moe-cache}"
[[ "$TAG" =~ ^v[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?$ ]] || { echo "usage: tools/release_smoke.sh vX.Y.Z"; exit 1; }
V="${TAG#v}"; GD="$(git rev-parse --git-dir)" || exit 1
W="$(mktemp -d)"; trap 'rm -rf "$W"' EXIT
fails=0; ok() { echo "  ok   $1"; }; bad() { echo "  FAIL $1"; fails=$((fails+1)); }
gh release download "$TAG" -R "$REPO" -D "$W" >/dev/null 2>&1 || { echo "FAIL: cannot download the assets of $TAG (draft or published) from $REPO"; exit 1; }
for f in SHA256SUMS SHA256SUMS-windows; do
  [ -f "$W/$f" ] || { bad "$f is not among the assets"; continue; }
  if (cd "$W" && sha256sum -c "$f" --ignore-missing >/dev/null 2>&1) && [ -n "$(cd "$W" && sha256sum -c "$f" --ignore-missing 2>/dev/null)" ]; then ok "$f matches its files"; else bad "$f does not match its files (or names none of them)"; fi
done
for f in "$W"/*; do
  n="$(basename "$f")"; case "$n" in SHA256SUMS|SHA256SUMS-windows) continue;; esac
  if gh attestation verify "$f" -R "$REPO" >/dev/null 2>&1; then ok "attestation: $n"; else bad "attestation: $n"; fi
done
T="$W/moe-cache-v$V-linux-x86_64.tar.gz"
if [ -f "$T" ]; then
  mkdir -p "$W/x" && tar -xzf "$T" -C "$W/x" || bad "the linux tarball does not unpack"
  L="$(find "$W/x" -maxdepth 3 -name moe_cache.py | head -1)"
  if [ -n "$L" ]; then
    python3 "$L" --version >/dev/null 2>&1 && ok "launcher --version" || bad "launcher --version"
    python3 "$L" server --help >/dev/null 2>&1 && ok "launcher server --help" || bad "launcher server --help"
  else bad "no bin/moe_cache.py in the linux tarball"; fi
else bad "moe-cache-v$V-linux-x86_64.tar.gz is not among the assets"; fi
if [ "$fails" = 0 ]; then
  sha256sum "$W/SHA256SUMS" | cut -d' ' -f1 > "$GD/release_smoke_$TAG"; echo "smoke: PASS ($TAG); stamp $GD/release_smoke_$TAG"; exit 0
fi
rm -f "$GD/release_smoke_$TAG"; echo "smoke: FAIL ($fails check(s)); nothing is stamped, publish_release.sh will refuse"; exit 1
