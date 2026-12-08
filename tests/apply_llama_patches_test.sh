#!/bin/bash
# Runs tools/apply_llama_patches.sh against a tiny temporary git repo (no llama.cpp needed).
set -e
HERE="$(cd "$(dirname "$0")/.." && pwd)"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
S="$HERE/tools/apply_llama_patches.sh"
R="$T/repo"; mkdir "$R"; cd "$R"
git init -q; git config user.email t@t; git config user.name t
echo one > f.txt; git add f.txt; git commit -qm base
BASE="$(git rev-parse HEAD)"
export LLAMA_BASE_COMMIT="$BASE"
fail() { echo "FAIL: $*"; exit 1; }

mkdir "$T/none"; LLAMA_PATCH_DIR="$T/none" "$S" "$R" | grep -q "0 patch" || fail "zero patches should succeed"

mkdir "$T/good"; echo two > f.txt; git diff > "$T/good/0001-a.patch"; git checkout -q f.txt
echo three > g.txt; git add -N g.txt; git diff > "$T/good/0002-b.patch"; git rm -q --cached g.txt; rm g.txt
LLAMA_PATCH_DIR="$T/good" "$S" "$R" | grep -q "2 patch" || fail "good patches should apply"
[ "$(cat f.txt)" = two ] && [ -f g.txt ] || fail "files not patched"
git checkout -q f.txt; rm -f g.txt

mkdir "$T/bad"; cp "$T/good/0001-a.patch" "$T/bad/"; sed 's/^-one/-zzz/' "$T/good/0001-a.patch" > "$T/bad/0002-bad.patch"
if LLAMA_PATCH_DIR="$T/bad" "$S" "$R" >"$T/out" 2>&1; then fail "bad patch should stop"; fi
grep -q "0002-bad.patch" "$T/out" || fail "failure should name the patch"

echo x > h.txt; git add h.txt; git commit -qm other
if LLAMA_PATCH_DIR="$T/good" "$S" "$R" >"$T/out" 2>&1; then fail "wrong base should stop"; fi
grep -q "need" "$T/out" || fail "wrong-base message"
# AUD-018: the async slot-save writer must use a temp name that is unique per task (two saves of one filename wrote the same NAME.tmp)
P20="$HERE/patches/llama.cpp/0020-server-slot-save-async.patch"
grep -q 'const std::string tmp = filepath + "." + std::to_string(id_task) + ".tmp"' "$P20" || fail "0020: temp file name must be unique per task"
if grep -q 'filepath + ".tmp"' "$P20"; then fail "0020: shared NAME.tmp temp name"; fi
# AUD-064: a patch directory with spaces in its path (the old `for p in $(ls ...)` split it)
git checkout -q -f "$BASE"; git clean -qfd
mkdir "$T/with space"; cp "$T/good/"*.patch "$T/with space/"
LLAMA_PATCH_DIR="$T/with space" "$S" "$R" | grep -q "2 patch" || fail "patch dir with spaces should apply"
# PATCH-834/835: the Vulkan error-path patches keep their guards (model-free; the real apply + build is llama_patched.yml)
P93="$HERE/patches/llama.cpp/0093-vulkan-oom-catch.patch"; P94="$HERE/patches/llama.cpp/0094-vulkan-buffer-leak.patch"
grep -q 'return ggml_backend_vk_graph_compute_impl(backend, cgraph);' "$P93" || fail "0093: compute must run inside the try"
# 0093 behaviour: cut the two functions the patch adds out of the patch text, compile them against stand-ins for the Vulkan types, throw through them
awk '/^\+\/\/ moe-cache patch 0093/{on=1} on&&/^\+/{print substr($0,2)} on&&!/^\+/{exit}' "$P93" > "$T/vk_oom_body.inc"
[ -s "$T/vk_oom_body.inc" ] || fail "0093: could not cut the wrapper out of the patch"
g++ -std=c++17 -Wall -DVK_OOM_BODY="\"$T/vk_oom_body.inc\"" -o "$T/vk_oom_wrapper" "$HERE/tests/vk_oom_wrapper_stub.cpp" 2>"$T/vk_oom.err" || { cat "$T/vk_oom.err"; fail "0093: the wrapper does not compile against the stand-ins"; }
"$T/vk_oom_wrapper" 2>/dev/null | grep -q "vk_oom_wrapper: PASS" || fail "0093: the wrapper test failed (status mapping or state reset)"
grep -q 'device->device.freeMemory(buf->device_memory);' "$P94" || fail "0094: failure path must free the device memory"
grep -q 'device->device.destroyBuffer(buf->buffer);' "$P94" || fail "0094: failure path must destroy the buffer"
grep -q '^+        throw;' "$P94" || fail "0094: failure path must rethrow"
# 0095: the perf-logger assert on an open compute context is gone (an async copy before the graph aborted llama-server)
P95="$HERE/patches/llama.cpp/0095-vulkan-perf-logger-open-ctx.patch"
grep -q '^-        GGML_ASSERT(ctx->compute_ctx.expired());' "$P95" || fail "0095: must drop the compute_ctx assert"
# 0096 (DECODE-969): codegen stays OFF unless GGML_VK_CODEGEN is a non-zero number (unset, empty, 0, 00, false = off), and a run that has it on says so on stderr (the PC arm check reads that line)
P96="$HERE/patches/llama.cpp/0096-vulkan-generated-epilogue-fusion.patch"
grep -q 'return v != nullptr && atoi(v) != 0 && getenv("GGML_VK_DISABLE_CODEGEN") == nullptr;' "$P96" || fail "0096: codegen must be off unless GGML_VK_CODEGEN is a non-zero number (atoi, like 0004)"
grep -q 'codegen ON: %zu epilogue pipelines generated' "$P96" || fail "0096: the runtime line the arm checks read (codegen ON: N epilogue pipelines generated) is missing"
# 0097 (MEM-1387): the whole-file mmap prefetch is dropped only when LLAMA_NO_MMAP_PREFETCH is a non-zero number (unset, empty, 0 = stock -1)
P97="$HERE/patches/llama.cpp/0097-no-mmap-prefetch.patch"
grep -q 'no_prefetch_env != nullptr && atoi(no_prefetch_env) != 0;' "$P97" || fail "0097: the switch must be off unless LLAMA_NO_MMAP_PREFETCH is a non-zero number"
grep -q 'prefetch && use_mmap && !no_prefetch ? -1 : 0' "$P97" || fail "0097: prefetch_size must stay stock (-1) when the switch is off"
# 0098 (CACHE-1421): the scheduler hand-over is off unless GGML_SCHED_HANDOVER is a non-zero number, and the Vulkan side only acts while a gate is set
P98="$HERE/patches/llama.cpp/0098-sched-handover.patch"
grep -q 'sched->ho_env = (e && atoi(e) != 0) ? 1 : 0;' "$P98" || fail "0098: the hand-over must be off unless GGML_SCHED_HANDOVER is a non-zero number"
grep -q 'const bool retire = subctx && ctx->handover_wait.s;' "$P98" || fail "0098: the prealloc resize must keep its synchronize when no gate is set"
grep -q '!ctx->handover_wait.s; // 0098' "$P98" || fail "0098: the idle CPU-copy fast path must be unchanged when no gate is set"
grep -q 'ho_host_ptr_ok(gb, host->data, ggml_nbytes(host))' "$P98" || fail "0098: a crossing host range the GPU cannot reach without staging must keep the stock path (a staging read would wait on a gated submission)"
! grep -q '^+.*vk::MemoryBarrier ' "$P98" || fail "0098: do not name vk::MemoryBarrier: <windows.h> defines MemoryBarrier as a macro and MSVC fails (kit CI 48033932016); brace-initialize it as upstream's ggml_vk_sync_buffers does"
# 0097 applies on its own to the pinned base (0004-0096 touch other files; the full-series apply is llama_patched.yml)
if [ -n "${LLAMA_PIN_TREE:-}" ] && [ -d "$LLAMA_PIN_TREE/.git" ]; then
  W="$T/pin"; git clone -q -s "$LLAMA_PIN_TREE" "$W"; git -C "$W" checkout -q 74e7f44650e264c311e777cd894e24f9847dc050 || fail "0097: cannot check out the pin"
  git -C "$W" apply --check "$P97" || fail "0097 does not apply to the pinned b12969 tree"
fi
echo "apply_llama_patches_test: PASS"
