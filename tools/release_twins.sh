#!/bin/bash
# LAUNCHER-1945 (v0.4.1): tools/release_twins.sh DIST VERSION
# Every release file that carries the old name moe-cache-v<V>... gets a byte-identical twin njae-v<V>... (old updaters and installers keep the old name for a
# few releases; the new installers prefer the njae name). The twin's line is appended to SHA256SUMS (tar.gz) or SHA256SUMS-windows (zip) with the SAME hash,
# and the script fails when a file has no line to copy from or the copy differs. The build attestation is by digest, so the original's attestation covers the twin.
# Safe to run twice. Run it AFTER make_release.sh / make_windows_kit.sh and before the files are uploaded.
set -euo pipefail
D="${1:-}"; V="${2:-}"
[ -d "$D" ] && [ -n "$V" ] || { echo "usage: tools/release_twins.sh DIST VERSION"; exit 1; }
n=0
for f in "$D"/moe-cache-v"$V"-linux-x86_64.tar.gz "$D"/moe-cache-v"$V"-ggml0.26-linux-x86_64.tar.gz "$D"/moe-cache-v"$V"-windows-x64.zip; do
  [ -f "$f" ] || continue
  base="$(basename "$f")"; twin="njae-v${base#moe-cache-v}"
  case "$base" in *.zip) sums="$D/SHA256SUMS-windows";; *) sums="$D/SHA256SUMS";; esac
  want="$(awk -v n="$base" '$2 == n || $2 == "*" n {print $1}' "$sums" | head -1)"
  [ -n "$want" ] || { echo "FAIL: $sums has no line for $base"; exit 1; }
  cp -p "$f" "$D/$twin"
  got="$(sha256sum "$D/$twin" | cut -d' ' -f1)"
  [ "$got" = "$want" ] || { echo "FAIL: $twin differs from $base ($got vs $want)"; exit 1; }
  grep -q "^$want  $twin\$" "$sums" || echo "$want  $twin" >> "$sums"
  n=$((n+1)); echo "twin: $twin = $base ($want)"
done
[ "$n" -gt 0 ] || { echo "FAIL: no moe-cache-v$V* release file in $D"; exit 1; }
