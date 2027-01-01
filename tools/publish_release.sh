#!/bin/bash
# Publish a release draft after its own files were smoke-tested: tools/publish_release.sh vX.Y.Z
# The release workflow leaves a DRAFT (since v0.3.7); this checks that all ten files are attached (seven, and the njae twins of the three packages), then makes it public: "latest" for a stable tag,
# a pre-release (never latest) for a tag with a suffix (-beta1, -rc1). Needs `gh` logged in with write access. Does not touch tags or branches.
set -euo pipefail
TAG="${1:-}"; REPO="${GITHUB_REPOSITORY:-IbrahimSiddiqui007/moe-cache}"
[[ "$TAG" =~ ^v[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?$ ]] || { echo "usage: tools/publish_release.sh vX.Y.Z"; exit 1; }
V="${TAG#v}"
[ "$(gh release view "$TAG" -R "$REPO" --json isDraft --jq .isDraft)" = true ] || { echo "$TAG is not a draft (already published?)"; exit 1; }
# TOOLS-2021 A07: the draft's files were smoke-tested by tools/release_smoke.sh (its stamp holds the sha256 of this draft's SHA256SUMS)
SD="$(mktemp -d)"; trap 'rm -rf "$SD"' EXIT
gh release download "$TAG" -R "$REPO" -p SHA256SUMS -D "$SD" >/dev/null 2>&1 || { echo "FAIL: cannot read SHA256SUMS of $TAG"; exit 1; }
[ -f "$(git rev-parse --git-dir)/release_smoke_$TAG" ] && [ "$(cat "$(git rev-parse --git-dir)/release_smoke_$TAG")" = "$(sha256sum "$SD/SHA256SUMS" | cut -d' ' -f1)" ] \
  || { echo "FAIL: no passing smoke for this draft: run tools/release_smoke.sh $TAG first (role_release.md step 10); not publishing"; exit 1; }
assets=$(gh release view "$TAG" -R "$REPO" --json assets --jq '.assets[].name')
for pat in "moe-cache-v$V-linux-x86_64.tar.gz" "moe-cache-v$V-ggml0.26-linux-x86_64.tar.gz" "SHA256SUMS" "install.sh" "install.ps1" "moe-cache-v$V-windows-x64.zip" "SHA256SUMS-windows" "njae-v$V-linux-x86_64.tar.gz" "njae-v$V-ggml0.26-linux-x86_64.tar.gz" "njae-v$V-windows-x64.zip"; do
  echo "$assets" | grep -Fxq "$pat" || { echo "FAIL: $pat is not attached to $TAG; not publishing"; exit 1; }
done
case "$V" in
  *-*) gh release edit "$TAG" -R "$REPO" --draft=false --prerelease --latest=false ;;
  *)   gh release edit "$TAG" -R "$REPO" --draft=false --prerelease=false --latest ;;
esac
gh release view "$TAG" -R "$REPO" --json isDraft,isPrerelease,name --jq '"published: draft=\(.isDraft) prerelease=\(.isPrerelease) title=\(.name)"'
echo "next: run the packages workflow by hand for $TAG (it does not run on a draft): gh workflow run packages.yml -f tag=$TAG"
