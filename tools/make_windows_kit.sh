#!/bin/bash
# Build the Windows kit: tools/make_windows_kit.sh VERSION   (e.g. 0.2.3.6). Needs mingw-w64 (x86_64-w64-mingw32-g++, posix threads) and python3.
# Output: dist/moe-cache-vVERSION-windows-x64.zip + dist/SHA256SUMS-windows. Nothing is published (the windows workflow keeps it as an artifact).
# Like make_release.sh, it is built from a clean export of the last commit (git archive HEAD), never from the working tree.
# Kit layout (the launcher's HERE is the kit folder, so it finds the DLLs there; the .bat looks one folder up from bin\):
#   moe-cache.bat                 one click: the control page (moe-cache.bat --shortcut adds it to the Start menu)
#   moe-cache.ico                 the app icon (concept D, the curled dragon); also the icon of moe-cache.exe and of the Start menu shortcut
#   moe-cache.exe                 the same as a program (for winget/scoop; it runs moe-cache.bat from its own folder, also through a symlink)
#   README_WINDOWS.txt            what to install and the first commands
#   ggml-moe-cache-api3.dll       for llama.cpp with ggml 0.26 - 0.29 (b11669 to b12207, the older kits); -api4.dll for ggml 1.0 (Inkling 2 pin); -api2.dll for ggml 0.25
#   bin\ planner\ ui\ tools\ profiles\ docs\ LICENSE   the launcher, the page and what they read (Python 3.8+, standard library only)
#   python\                       python.org's Windows embeddable Python (pinned in tools/win_python_pin.txt; PACKAGING-1753): no Python install needed
#   llama\                        the llama.cpp Vulkan build (b13565, MIT) so a friend downloads one zip: our patched build (patches built in, all off) when LLAMA_PATCHED_WIN_DIR is set, else the official one
set -e
cd "$(dirname "$0")/.."
V="$1"; [ -n "$V" ] || { echo "usage: tools/make_windows_kit.sh VERSION"; exit 1; }
[[ "$V" =~ ^[0-9]+\.[0-9]+\.[0-9]+(\.[0-9]+)?([.-][A-Za-z0-9]+)?$ ]] || { echo "VERSION must look like 0.2.3.6 (got '$V')"; exit 1; }
git rev-parse --git-dir >/dev/null 2>&1 || { echo "not a git checkout: cannot build a clean export"; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || echo "warning: uncommitted changes are NOT part of the kit (only the last commit is)"
X="$(mktemp -d)"; trap 'rm -rf "$X"' EXIT
git archive HEAD | tar -x -C "$X"
git rev-parse --short=9 HEAD > "$X/BUILD_COMMIT"     # no .git in the export: build.sh and the launcher read this (LAUNCHER-1281)
N=moe-cache-v$V-windows-x64; K="$X/kit/$N"; mkdir -p "$K"
( cd "$X" && BUILD_DIR=build/win-api2 ./build.sh --windows && GGML_API=3 BUILD_DIR=build/win-api3 ./build.sh --windows && GGML_API=4 BUILD_DIR=build/win-api4 ./build.sh --windows )
cp "$X/build/win-api2/ggml-moe-cache.dll" "$K/ggml-moe-cache-api2.dll"
cp "$X/build/win-api3/ggml-moe-cache.dll" "$K/ggml-moe-cache-api3.dll"
cp "$X/build/win-api4/ggml-moe-cache.dll" "$K/ggml-moe-cache-api4.dll"
# moe-cache.exe: runs moe-cache.bat from its own real folder (winget's portable installs need an .exe and start it through a symlink)
# the app icon (concept D, packaging/moe-cache.ico) is the exe's icon (windres resource) and sits beside it as moe-cache.ico for the Start menu shortcut (moe-cache.bat --shortcut)
cp "$X/packaging/moe-cache.ico" "$K/moe-cache.ico"
MCXX="${MINGW_CXX:-x86_64-w64-mingw32-g++}"; WRES="${MCXX%g++}windres"; command -v "$WRES" >/dev/null || WRES=x86_64-w64-mingw32-windres
printf '1 ICON "%s"\n' "$K/moe-cache.ico" > "$X/win_launcher.rc"
"$WRES" -i "$X/win_launcher.rc" -o "$X/win_launcher_res.o" || { echo "FAIL: windres could not embed the icon"; exit 1; }
"$MCXX" -x c -O2 -Wall -municode -static -DMC_VERSION="\"$V\"" -Wl,--no-insert-timestamp -o "$K/moe-cache.exe" "$X/tools/win_launcher.c" -x none "$X/win_launcher_res.o"   # MINGW_CXX as build.sh
# only system DLLs and llama.cpp's own ggml DLLs may be imported (libwinpthread-1.dll kept it from loading on the Claw)
for d in "$K"/ggml-moe-cache-api*.dll "$K/moe-cache.exe"; do
  i=$(x86_64-w64-mingw32-objdump -p "$d" | grep "DLL Name") || { echo "FAIL: no import list for $d"; exit 1; }
  if echo "$i" | grep -v -i -E "KERNEL32|api-ms-win-crt|msvcrt|ggml-base.dll|ggml.dll|USER32|ADVAPI32"; then echo "FAIL: $d imports a non-system DLL"; exit 1; fi
done
mkdir -p "$K/bin" "$K/tools" "$K/docs"
cp "$X"/bin/*.py "$X"/bin/moe-cache-ui.bat "$X"/bin/njae-ui.bat "$K/bin/"     # every launcher module (v0.3.0 left out moe_cache_pick.py: the control page did not start)
cp -r "$X/planner" "$X/ui" "$X/profiles" "$K/"
cp "$X/BUILD_COMMIT" "$K/"
cp "$X"/tools/*.ps1 "$X"/tools/learn_prompts.txt "$X"/tools/agent_bench.py "$X"/tools/conversation_bench.py "$X"/tools/drafting_probe.py "$X"/tools/loop_check.py "$X"/tools/long_prompt_ub_check.py "$K/tools/"
(cd "$X" && cp --parents docs/guides/install.md docs/guides/build-from-source.md docs/guides/gui.md docs/guides/agents.md docs/reference/platforms.md docs/guides/share-your-numbers.md docs/guides/troubleshooting.md docs/reference/exactness.md docs/reference/benchmark-template.md docs/reference/bench-record.schema.json docs/reference/configuration.md docs/reference/quality-gate.md docs/reference/conversation-bench.md docs/reference/moe-cache-server.service "$K/")   # keeps docs/guides, docs/reference: the pages link to each other by folder; WINDOWS carries the identity test; the other kit docs link CONFIGURATION, QUALITY_GATE, RESULTS and the systemd unit (PACKAGING-032)
mkdir -p "$K/docs/img" && cp "$X"/docs/img/gui-3pane-desktop.png "$K/docs/img/"      # GUI.md shows it
cp "$X/LICENSE" "$X/CHANGELOG.md" "$X/models.json" "$K/"     # the model catalogue (bin/moe_cache_catalogue.py reads it from the folder above bin)
# one download for friends: the official, unmodified llama.cpp Vulkan build in llama\ (MIT; its licence is copied next to it). Pinned and checked
# against the release asset's sha256; MOE_CACHE_KIT_NO_LLAMA=1 builds the kit without it (the launcher then searches C:\llama and the rest as before)
LLAMA_TAG=b13565; LLAMA_ZIP=llama-$LLAMA_TAG-bin-win-vulkan-x64.zip; LLAMA_SHA=141fe621d5164669c005e69847c32497a2e28096147ff9dd48277046f7eb0c3f
LLAMA_LICENSE_SHA=94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d     # sha256 of the LICENSE file at that tag (update with LLAMA_TAG)
# LLAMA_PATCHED_WIN_DIR=DIR (the release workflow sets it: the unpacked llama_patched.yml server + ggml-vulkan.dll) bundles OUR patched build of the same pin
# instead, every patch built in and off (tools/bundle_llama_patched.sh). Unset = the official build as below.
if [ "${MOE_CACHE_KIT_NO_LLAMA:-0}" != 1 ] && [ -n "${LLAMA_PATCHED_WIN_DIR:-}" ]; then
  tools/bundle_llama_patched.sh "$K" "$LLAMA_PATCHED_WIN_DIR" win b13565   # the label of our build of the pinned commit (LLAMA_TAG above is the official b13565 FALLBACK only)
elif [ "${MOE_CACHE_KIT_NO_LLAMA:-0}" != 1 ]; then
  Z="${LLAMA_ZIP_CACHE:-$X}/$LLAMA_ZIP"
  # retried with backoff, and skipped when the zip is already in the cache folder with the right sha256 (CI restores LLAMA_ZIP_CACHE with actions/cache)
  # a shared, predictable cache folder lets another user on a build host plant the zip between the download, the hash check and the unpacking (as in bundle_llama_linux.sh, AUD-064)
  CD="$(dirname "$Z")"; mkdir -p "$CD"; [ -O "$CD" ] && [ ! -L "$CD" ] || { echo "FAIL: $CD is not a folder you own (set LLAMA_ZIP_CACHE to one)"; exit 1; }
  chmod go-w "$CD"; "$X/tools/ci/fetch.sh" "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_TAG/$LLAMA_ZIP" "$Z" "$LLAMA_SHA" || exit 1
  echo "$LLAMA_SHA  $Z" | sha256sum -c - >/dev/null || { echo "FAIL: $LLAMA_ZIP sha256 does not match the release asset"; exit 1; }
  mkdir -p "$K/llama"
  python3 -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$Z" "$K/llama"
  [ -f "$K/llama/llama-server.exe" ] || { echo "FAIL: no llama-server.exe in $LLAMA_ZIP"; exit 1; }
  [ -f "$K/llama/llama-perplexity.exe" ] || { echo "FAIL: no llama-perplexity.exe in $LLAMA_ZIP (the --approx canary needs it)"; exit 1; }
  "$X/tools/ci/fetch.sh" "https://raw.githubusercontent.com/ggml-org/llama.cpp/$LLAMA_TAG/LICENSE" "$CD/LICENSE-llama.cpp-$LLAMA_TAG.txt" "$LLAMA_LICENSE_SHA" || exit 1   # pinned by the tag and by its sha256; cached next to the zip
  cp "$CD/LICENSE-llama.cpp-$LLAMA_TAG.txt" "$K/llama/LICENSE-llama.cpp.txt"
  printf 'Official llama.cpp %s Vulkan build for Windows x64, unmodified (%s, sha256 %s), from\r\nhttps://github.com/ggml-org/llama.cpp/releases/tag/%s\r\nLicence: MIT (LICENSE-llama.cpp.txt). njae finds it here; set LLAMA_SERVER to use another build.\r\n' \
    "$LLAMA_TAG" "$LLAMA_ZIP" "$LLAMA_SHA" "$LLAMA_TAG" > "$K/llama/README-moe-cache.txt"
fi
# PACKAGING-1753: the kit brings its own Python (python.org's Windows embeddable zip, pinned in tools/win_python_pin.txt with its sha256) in python\,
# isolated by its ._pth (tools/win_kit_python.py); MOE_CACHE_KIT_NO_PYTHON=1 builds the kit without it (a system Python is then needed, as before)
if [ "${MOE_CACHE_KIT_NO_PYTHON:-0}" != 1 ]; then
  read -r PY_VER PY_URL PY_SHA <<<"$(python3 "$X/tools/win_kit_python.py" pin)" && [ -n "$PY_SHA" ] || { echo "FAIL: tools/win_python_pin.txt"; exit 1; }
  PC="${LLAMA_ZIP_CACHE:-$X}"; mkdir -p "$PC"; [ -O "$PC" ] && [ ! -L "$PC" ] || { echo "FAIL: $PC is not a folder you own (set LLAMA_ZIP_CACHE to one)"; exit 1; }
  chmod go-w "$PC"; PZ="$PC/python-$PY_VER-embed-amd64.zip"
  "$X/tools/ci/fetch.sh" "$PY_URL" "$PZ" "$PY_SHA" || exit 1
  echo "$PY_SHA  $PZ" | sha256sum -c - >/dev/null || { echo "FAIL: the Python embeddable zip's sha256 does not match tools/win_python_pin.txt"; exit 1; }
  python3 "$X/tools/win_kit_python.py" unpack "$PZ" "$K" || exit 1
fi
# every module of the kit's bin\ imports from there alone (nothing from the repository): catches a launcher file left out of the copy above
( cd "$K/bin" && XDG_CACHE_HOME="$X/xdg" python3 -I -c "import sys; sys.path.insert(0, '.'); import moe_cache, moe_cache_logclass, moe_cache_ui, moe_cache_on_demand, moe_cache_pick, moe_cache_pack, moe_cache_model, moe_cache_launch, njae_migrate" ) \
  || { echo "FAIL: a launcher module does not import from the kit's bin\\ (a file missing from the copy?)"; exit 1; }
for m in "$K"/bin/*.py; do grep -oE "^\s*(import|from) moe_cache[a-z_]*" "$m"; done | awk '{print $NF}' | sort -u | while read -r mod; do
  [ -f "$K/bin/$mod.py" ] || { echo "FAIL: $mod.py is imported but not in the kit"; exit 1; }
done
sed "s/@VERSION@/$V/g; s/@COMMIT@/$(git rev-parse --short HEAD)/g" "$X/tools/README_WINDOWS.txt" | sed 's/$/\r/' > "$K/README_WINDOWS.txt"
git rev-parse --short HEAD > "$K/REVISION"     # the kit has no .git: the benchmark record reads its commit from here
printf '@echo off\r\nrem njae control page: double-click. "moe-cache.bat --shortcut" adds it to the Start menu.\r\ncall "%%~dp0bin\\moe-cache-ui.bat" %%*\r\n' > "$K/moe-cache.bat"
find "$K" -name __pycache__ -prune -exec rm -rf {} +
mkdir -p dist
SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-$(git log -1 --format=%ct)}" python3 tools/reproducible_zip.py "$X/kit" "$N" "$PWD/dist/$N.zip"     # reproducible archive layout (PACKAGING-828)
( cd dist && sha256sum "$N.zip" > SHA256SUMS-windows && cat SHA256SUMS-windows )
echo "built from commit $(git rev-parse --short HEAD) -> dist/$N.zip"
