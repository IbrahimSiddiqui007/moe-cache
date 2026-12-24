#!/bin/bash
# TOOLS-1663: tools/ci/prefetch_llama_ui.sh fetches the pinned web UI before the build (file:// stand-in for huggingface.co, no network) and writes
# the stamp llama.cpp's scripts/ui-assets.cmake reads; the patch-check jobs run it before their Build step and accept the stamp line.
#   bash tests/prefetch_llama_ui_test.sh
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
S="$HERE/tools/ci/prefetch_llama_ui.sh"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
fails=0
check() { if eval "$1"; then echo "  ok   $2"; else echo "  FAIL $2"; fails=$((fails + 1)); fi; }
export CI_FETCH_WAIT=0 CI_FETCH_TRIES=2

mkrel() {   # mkrel DIR VERSION [nested]: a release folder with dist.tar.gz and its .sha256
  local d="$1/$2" src="$T/src-$2"
  mkdir -p "$d" "$src/x"
  if [ "${3:-}" = nested ]; then echo "<html>" > "$src/x/index.html"; tar -czf "$d/dist.tar.gz" -C "$src" x; else
    echo "<html>" > "$src/x/index.html"
    case "${3:-}" in
      indexonly) ;;
      split) mkdir -p "$src/x/_app/immutable/entry" "$src/x/_app/immutable/assets"
             for f in manifest.webmanifest sw.js service-worker.js build.json version.json _app/immutable/entry/start.Ab1.js _app/immutable/assets/0.Cd2.css; do echo x > "$src/x/$f"; done ;;
      *) for f in manifest.webmanifest sw.js workbox-3f2a.js build.json version.json bundle.9a.js bundle.9a.css; do echo x > "$src/x/$f"; done ;;
    esac
    tar -czf "$d/dist.tar.gz" -C "$src/x" .; fi
  (cd "$d" && sha256sum dist.tar.gz | cut -d' ' -f1 > dist.tar.gz.sha256)
}
mkrel "$T/bucket" b13565
mkrel "$T/bucket" b2 nested
mkrel "$T/bucket" b3 indexonly
mkrel "$T/bucket" b4 split

# 1. a good release: files in BUILD/ui/apps/chat/dist, the stamp llama.cpp reads
out=$(LLAMA_UI_BASE="file://$T/bucket" "$S" "$T/build" b13565 2>&1); rc=$?
check '[ $rc = 0 ]' "a good release: exit 0 ($out)"
check '[ -f "$T/build/ui/apps/chat/dist/index.html" ] && [ -f "$T/build/ui/apps/chat/dist/bundle.9a.js" ]' "the files are extracted to ui/apps/chat/dist"
check '[ "$(cat "$T/build/ui/apps/chat/.ui-stamp")" = "ggml-org/llama-ui|b13565" ]' "the stamp is <bucket>|<version> (scripts/ui-assets.cmake stamp_key)"
# 2. a second run with the archive already there (a re-run): kept, still ok
out=$(LLAMA_UI_BASE="file://$T/bucket" "$S" "$T/build" b13565 2>&1); rc=$?
check '[ $rc = 0 ] && echo "$out" | grep -q "already here (sha256 ok)"' "a re-run keeps the checked archive"
# 3. a damaged archive: refused, no stamp
cp -r "$T/bucket/b13565" "$T/bucket/bad"; echo junk >> "$T/bucket/bad/dist.tar.gz"
out=$(LLAMA_UI_BASE="file://$T/bucket" "$S" "$T/build3" bad 2>&1); rc=$?
check '[ $rc != 0 ] && [ ! -f "$T/build3/ui/apps/chat/.ui-stamp" ] && echo "$out" | grep -q "not the pinned one"' "a wrong sha256: the step fails, no stamp"
# 4. a host that is down: the step fails with the host-down line
out=$(LLAMA_UI_BASE="file://$T/nowhere" "$S" "$T/build4" b13565 2>&1); rc=$?
check '[ $rc != 0 ] && echo "$out" | grep -q "download host down" && [ ! -f "$T/build4/ui/apps/chat/.ui-stamp" ]' "a host that stays down: fails, says host down"
# 5. an archive with no index.html at its top: no stamp, llama.cpp fetches by itself
out=$(LLAMA_UI_BASE="file://$T/bucket" "$S" "$T/build5" b2 2>&1); rc=$?
check '[ $rc = 0 ] && [ ! -f "$T/build5/ui/apps/chat/.ui-stamp" ] && echo "$out" | grep -q "no stamp written"' "no index.html at the top: no stamp (fallback to llama.cpp's own fetch)"
# 5b. TOOLS-1663 N3: index.html alone (llama.cpp's ui_missing_assets would refuse it): no stamp, a warning naming every missing file
out=$(LLAMA_UI_BASE="file://$T/bucket" "$S" "$T/build5b" b3 2>&1); rc=$?
check '[ $rc = 0 ] && [ ! -f "$T/build5b/ui/apps/chat/.ui-stamp" ] && [ ! -d "$T/build5b/ui/apps/chat/dist" ]' "index.html only: no stamp, dist removed"
for m in manifest.webmanifest "sw.js" "service-worker.js (or workbox" build.json version.json "_app/immutable/entry/start[hash].js" "_app/immutable/assets/[name][hash].css"; do
  check 'echo "$out" | grep -F "missing required assets" | grep -qF "$m"' "index.html only: the warning names $m"
done
# 5c. a full split-build archive (SvelteKit _app/immutable layout): stamp written
out=$(LLAMA_UI_BASE="file://$T/bucket" "$S" "$T/build5c" b4 2>&1); rc=$?
check '[ $rc = 0 ] && [ "$(cat "$T/build5c/ui/apps/chat/.ui-stamp" 2>/dev/null)" = "ggml-org/llama-ui|b4" ]' "a full split-build archive: stamp written ($out)"
# 5d. the list matches the pin's ui_missing_assets (same eight items), when the pin tree is here
if [ -n "${LLAMA_PIN_TREE:-}" ] && [ -f "$LLAMA_PIN_TREE/scripts/ui-assets.cmake" ]; then
  check '[ "$(sed -n "/^function(ui_missing_assets/,/^endfunction/p" "$LLAMA_PIN_TREE/scripts/ui-assets.cmake" | grep -c "list(APPEND missing")" = 8 ]' "the pin's ui_missing_assets has the same eight items"
fi
# 6. a bad version string is refused
LLAMA_UI_BASE="file://$T/bucket" "$S" "$T/build6" 'b1;rm' >/dev/null 2>&1; rc=$?
check '[ $rc = 2 ]' "a version with odd characters is refused"
# 7. the stamp key matches the pin's script (its stamp_key line), when the pin tree is here
if [ -n "${LLAMA_PIN_TREE:-}" ] && [ -f "$LLAMA_PIN_TREE/scripts/ui-assets.cmake" ]; then
  check 'grep -q "set(stamp_key \"\${HF_BUCKET}|\${VERSION}\")" "$LLAMA_PIN_TREE/scripts/ui-assets.cmake" && grep -q "HF stamp matches" "$LLAMA_PIN_TREE/scripts/ui-assets.cmake"' "the pin's ui-assets.cmake reads the same stamp"
fi
# 8. wiring: both jobs that check the UI run the prefetch before their Build step and accept the stamp line
W="$HERE/.github/workflows/llama_patched.yml"
check '[ "$(grep -c "run: tools/ci/prefetch_llama_ui.sh llama.cpp/build \"\$HF_UI_VERSION\"" "$W")" = 2 ]' "the windows-server and linux jobs run the prefetch"
check '[ "$(grep -c "UI: HF stamp matches '"'"'ggml-org/llama-ui\[|\]\$HF_UI_VERSION'"'"'" "$W")" = 2 ]' "both UI checks accept the stamp line"
check 'python3 - "$W" <<"EOF"
import sys, yaml
w = yaml.safe_load(open(sys.argv[1]))
for job in ("windows-server", "linux"):
    names = [s.get("name") or s.get("run", "") for s in w["jobs"][job]["steps"]]
    p = next(i for i, n in enumerate(names) if "prefetch" in str(n) or "fetched with retries" in str(n))
    b = names.index("Build")
    assert p < b, job
EOF' "the prefetch runs before Build in both jobs"
[ $fails = 0 ] || { echo "prefetch_llama_ui_test: $fails FAILED"; exit 1; }
echo "prefetch_llama_ui_test: PASS"
