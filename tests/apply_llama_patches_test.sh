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
# PREFILL-093: 0111 keeps an idle slot that is not in the prompt cache (stock cleared it even when the save was skipped as too big: the conversation was read again in full)
P111="$HERE/patches/llama.cpp/0111-idle-slot-keep-uncached.patch"
[ -f "$P111" ] || fail "0111 patch missing"
grep -q '^+.*getenv("LLAMA_IDLE_KEEP_UNCACHED")' "$P111" || fail "0111: the off switch LLAMA_IDLE_KEEP_UNCACHED"
grep -q "^+.*params_base.kv_unified && keep_uncached && !force_clear && slot.prompt.n_tokens() > 0" "$P111" || fail "0111: only unified KV, only a non-empty slot, never when force_clear"
# critic F1 (12-23): the restore retry in update_prompt_cache() must clear kept slots too, or it fails the same way and the cached conversation is read from token 0
grep -q "^+.*void cache_idle_slots(int32_t id_slot_keep = -1, bool force_clear = false)" "$P111" || fail "0111: cache_idle_slots takes force_clear"
grep -q "^+.*cache_idle_slots(slot.id, /\*force_clear=\*/true);" "$P111" || fail "0111: the restore retry calls cache_idle_slots with force_clear"
grep -q "^-.*cache_idle_slots(slot.id);" "$P111" || fail "0111: the stock retry call (without force_clear) is replaced"
# critic N1/N2 (12-23): a kept slot is saved (and warned about) once per prompt, not on every request
grep -q "^+.*static std::vector<uint64_t> kept_key;" "$P111" || fail "0111: per-slot key of the prompt it was kept at"
grep -q "^+.*!force_clear && slot.prompt.n_tokens() > 0 && kept_key\[slot.id\] == key_of(slot)) {" "$P111" || fail "0111: a slot kept at the same prompt is skipped (no second save, no second line)"
awk '/^\+ *if \(!cached\) \{/{c=1} c&&/^\+ *kept_key\[slot.id\] = key_of\(slot\);/{ok=1; exit} END{exit !ok}' "$P111" || fail "0111: the key is set when a slot is kept"
grep -q "^+ *kept_key\[slot.id\] = 0;" "$P111" || fail "0111: the key is cleared when the slot is cleared"
grep -q "^+.*for (const auto & st : prompt_cache->states)" "$P111" || fail "0111: the slot is looked up in the prompt cache after the save"
awk '/^\+ *if \(!cached\) \{/{c=1} c&&/^\+ *continue;/{ok=1; exit} END{exit !ok}' "$P111" || fail "0111: an uncached idle slot skips the clear (continue)"
grep -q "^ *slot.prompt_clear();" "$P111" || fail "0111: the stock clear (context line) is still below the new check"
# DECODE-1424 (critic 274f85dd F4): 0112's integer mat-vec stays off unless GGML_VK_MMVQ_IQ is exactly 1, and off means the stock path (model-free; the real build is llama_patched.yml)
P112="$HERE/patches/llama.cpp/0112-vk-mmvq-iq-intdot.patch"
[ -f "$P112" ] || fail "0112 patch missing"
grep -q '^+ *bool mmvq_iq = false;' "$P112" || fail "0112: the device flag starts off"
grep -q '^+ *device->mmvq_iq = false;' "$P112" && grep -q '^+ *if (e != nullptr && strcmp(e, "1") == 0) {' "$P112" || fail "0112: only GGML_VK_MMVQ_IQ=1 turns it on"
[ "$(grep -c '^+ *device->mmvq_iq = true;' "$P112")" = 1 ] || fail "0112: exactly one place turns it on"
# DECODE-1424 start line (rule 6: one line at start per feature; 5c server log 12-24 had none): every outcome of GGML_VK_MMVQ_IQ=1 and a value other than 0/1 prints one warning-level line
[ "$(grep -c '^+ *GGML_LOG_WARN("ggml_vulkan: %s: IQ2/IQ3 integer-dot mat-vec \(on\|off\)' "$P112")" = 4 ] || fail "0112: on and each reason for off (no signed int dot, GGML_VK_DISABLE_MMVQ, Arm) print one line"
grep -q 'is not 0 or 1: IQ2/IQ3 integer-dot mat-vec stays off' "$P112" || fail "0112: a value other than 0 or 1 must be said, not ignored (rule 8)"
[ "$(grep -c '^+ *if (!ctx->device->mmvq_iq) {' "$P112")" = 2 ] || fail "0112: both q8_1 pipeline getters return no pipeline when it is off"
grep -q '^+ *if (device->mmvq_iq && (src0_type == GGML_TYPE_IQ2_S' "$P112" || fail "0112: should_use_mmvq picks the IQ types only when it is on"
# AUD-064: a patch directory with spaces in its path (the old `for p in $(ls ...)` split it)
git checkout -q -f "$BASE"; git clean -qfd
mkdir "$T/with space"; cp "$T/good/"*.patch "$T/with space/"
LLAMA_PATCH_DIR="$T/with space" "$S" "$R" | grep -q "2 patch" || fail "patch dir with spaces should apply"
# PATCH-834: the Vulkan error-path patch keeps their guards (model-free; the real apply + build is llama_patched.yml)
P93="$HERE/patches/llama.cpp/0093-vulkan-oom-catch.patch"
grep -q 'return ggml_backend_vk_graph_compute_impl(backend, cgraph);' "$P93" || fail "0093: compute must run inside the try"
# 0093 behaviour: cut the two functions the patch adds out of the patch text, compile them against stand-ins for the Vulkan types, throw through them
awk '/^\+\/\/ moe-cache patch 0093/{on=1} on&&/^\+/{print substr($0,2)} on&&!/^\+/{exit}' "$P93" > "$T/vk_oom_body.inc"
[ -s "$T/vk_oom_body.inc" ] || fail "0093: could not cut the wrapper out of the patch"
g++ -std=c++17 -Wall -DVK_OOM_BODY="\"$T/vk_oom_body.inc\"" -o "$T/vk_oom_wrapper" "$HERE/tests/vk_oom_wrapper_stub.cpp" 2>"$T/vk_oom.err" || { cat "$T/vk_oom.err"; fail "0093: the wrapper does not compile against the stand-ins"; }
"$T/vk_oom_wrapper" 2>/dev/null | grep -q "vk_oom_wrapper: PASS" || fail "0093: the wrapper test failed (status mapping or state reset)"
# 0094, 0095, 0096: covered upstream at b13565 and archived (docs/reference/archive-index.md, PATCH-1336)
# 0097 (MEM-1387): the whole-file mmap prefetch is dropped only when LLAMA_NO_MMAP_PREFETCH is a non-zero number (unset, empty, 0 = stock -1)
P97="$HERE/patches/llama.cpp/0097-no-mmap-prefetch.patch"
grep -q 'no_prefetch_env != nullptr && atoi(no_prefetch_env) != 0;' "$P97" || fail "0097: the switch must be off unless LLAMA_NO_MMAP_PREFETCH is a non-zero number"
grep -q 'prefetch && use_mmap && !no_prefetch ? -1 : 0' "$P97" || fail "0097: prefetch_size must stay stock (-1) when the switch is off"
# 0097 applies on its own to the pinned base (0004-0093 touch other files; the full-series apply is llama_patched.yml)
# DECODE-1662 P1 (critic_fa19feab6a86): a LLAMA_PIN_TREE that is set but is not a git checkout (a worktree's .git is a file) fails, never skips silently
PIN_TREE=""
if [ -n "${LLAMA_PIN_TREE:-}" ]; then
  git -C "$LLAMA_PIN_TREE" rev-parse --git-dir >/dev/null 2>&1 || fail "LLAMA_PIN_TREE=$LLAMA_PIN_TREE is not a git checkout"
  git -C "$LLAMA_PIN_TREE" cat-file -e "223a76a1f31bb95728a96ea5278a11c5f469a9c3^{commit}" 2>/dev/null || fail "LLAMA_PIN_TREE=$LLAMA_PIN_TREE does not have the pinned commit"
  PIN_TREE="$LLAMA_PIN_TREE"
else
  echo "apply_llama_patches_test: LLAMA_PIN_TREE not set: the pin-tree checks are skipped"
fi
if [ -n "$PIN_TREE" ]; then
  # a temporary index of the pinned tree, so no clone or checkout is needed (a shallow pin repo cannot be cloned with -s)
  GIT_INDEX_FILE="$T/pin.index" git -C "$PIN_TREE" read-tree 223a76a1f31bb95728a96ea5278a11c5f469a9c3 || fail "0097: cannot read the pinned tree"
  GIT_INDEX_FILE="$T/pin.index" git -C "$PIN_TREE" apply --cached --check "$P97" || fail "0097 does not apply to the pinned b13565 tree"
fi
# 0110 (DECODE-1385): the Vulkan pipeline cache is opt-in (GGML_VK_PIPELINE_CACHE_DIR unset or empty = stock), every compute pipeline is created through it,
# the folder is checked (private, not shared), a file reaches the driver only when our frame (length + checksum) and its header for this device and driver
# match, both save paths use the one writer (temporary file per process and call, created exclusive, renamed), and a failed save warns once
P110="$HERE/patches/llama.cpp/0110-vk-pipeline-cache.patch"
grep -q 'if (dir == nullptr || \*dir == .\\0.) {' "$P110" || fail "0110: the cache must be off unless GGML_VK_PIPELINE_CACHE_DIR is set and not empty"
grep -q 'createComputePipeline(device->pipeline_cache, compute_pipeline_create_info)' "$P110" || fail "0110: pipelines must be created through the cache"
grep -q 'const std::string why = ggml_vk_pipeline_cache_dir_check(dir);' "$P110" || fail "0110: the folder must be checked before use"
grep -q 'const bool framed = !too_big && ggml_vk_pipeline_cache_unwrap(file, data);' "$P110" || fail "0110: the frame must be checked before the data reaches the driver"
grep -q 'const bool usable = framed && ggml_vk_pipeline_cache_header_ok(data, device->properties);' "$P110" || fail "0110: the header must be checked before the data reaches the driver"
grep -q 'err = ggml_vk_pipeline_cache_write(d.pipeline_cache_path, data);' "$P110" || fail "0110: the save must go through the one writer"
grep -q '^+        ggml_vk_pipeline_cache_save(\*this);' "$P110" || fail "0110: the exit save must go through the same save"
grep -q 'ggml_vk_pipeline_cache_save(\*((ggml_backend_vk_context \*) backend->context)->device);' "$P110" || fail "0110: the graph save must go through the same save"
grep -q 'GGML_LOG_WARN("ggml_vulkan: pipeline cache %s (%s; GGML_VK_PIPELINE_CACHE_DIR)' "$P110" || fail "0110: the state line must be a warning so it shows at llama-server's default log level (prefill-1 12-23)"
[ "$(grep -c 'ggml_fopen(.*"wb")\|\.exit\.tmp\|std::remove(' "$P110")" = 0 ] || fail "0110: a writer outside ggml_vk_pipeline_cache_write (fixed temporary name or non-exclusive open) is back"
grep -q '!d.pipeline_cache_warned.exchange(true)' "$P110" || fail "0110: a failed save must warn once"
grep -q 'ggml_vk_pipeline_cache_sweep(dir, std::chrono::hours(1))' "$P110" || fail "0110 (DECODE-1662): the open must remove our own temporary files older than 1 h"
# PREFILL-1068 P1b (0114): QSA sparse attention for qwen35 is opt-in (LLAMA_QSA exactly 1), acts only on a GGUF with an indexer and a hybrid idx memory,
# norms each token's indexer key with k_norm.pre_weight BEFORE it is cached (PR 32003 / the reference; qwen4exp caches the raw key), and says its state at load
P114="$HERE/patches/llama.cpp/0114-qwen35-qsa-sparse-graph.patch"
[ -f "$P114" ] || fail "0114 patch missing"
grep -q '^+    if (e != nullptr && strcmp(e, "1") == 0) {' "$P114" && [ "$(grep -c '^+        return true;' "$P114")" -ge 1 ] || fail "0114: only LLAMA_QSA=1 turns it on"
grep -q 'is not 0 or 1: QSA sparse attention stays off' "$P114" || fail "0114: a value other than 0 or 1 must be said, not ignored (rule 8)"
grep -q '^+    const auto \* mctx_hyb = hparams.indexer_head_size > 0 ? dynamic_cast<const llama_memory_hybrid_idx_context \*>(inp->mctx) : nullptr;' "$P114" || fail "0114: a dense GGUF (no indexer) must never take the QSA path"
awk '/indexer_k_normed/{n=NR} /mctx_idx->cpy_k\(ctx0, packed/{c=NR} END{exit !(n && c && n < c)}' "$P114" || fail "0114: the token key must be pre-normed before it is cached"
grep -q 'k_tok = build_norm(k_tok, model.layers\[il\].index_k_pre_norm' "$P114" || fail "0114: the pre-norm uses k_norm.pre_weight"
grep -q 'QSA sparse attention %s: %u indexer heads of %u, top-%u tokens in blocks of %u' "$P114" || fail "0114: the load line says on/off and the indexer shape"
! grep -q '^+++ b/src/models/qwen4exp.cpp' "$P114" || fail "0114: qwen4exp must stay untouched (the QSA code is copied, not moved)"
# PREFILL-1068 K1f (critic_be79b0f39c55 F1, F2): after a state restore the re-pooled block key takes its 2D position from the attention cache
# (the indexer cache keeps none); set_input_kpool is shared with qwen4exp, so a cell the attention cache does not mirror falls back with a warning, never aborts
grep -q '^+                    const auto &   e     = same ? cattn.ext_get(c) : mem->get_mem_idx()->get_cells(s).ext_get(c);' "$P114" || fail "0114: the block key's 2D position must come from the attention cache"
! grep -q '^+.*GGML_ASSERT(cattn.pos_get' "$P114" || fail "0114: the shared qwen4exp path must not abort on an unmirrored cell"
grep -q 'is not mirrored by the attention cache' "$P114" || fail "0114: the fallback must be said (rule 8)"
grep -q 'getenv("LLAMA_TOP_K_MASK_DISABLE"); e != nullptr && strcmp(e, "1") == 0' "$P114" || fail "0114: only LLAMA_TOP_K_MASK_DISABLE=1 disables the fused top-k mask"
# DECODE-1662 N2 (critic_b09ee3e380fc, critic_888c46d14422 B1): a patch that adds std::chrono code must get <chrono> by a direct include: its own
# "+#include <chrono>", or one that a file it names has at the pin OUTSIDE any #if (ggml-vulkan-types.h:8 at b13565 is under
# #if GGML_VULKAN_RUN_TESTS || GGML_VULKAN_CHECK_RESULTS, so it does not count; 0110 adds its own). libstdc++ pulls <chrono> in through
# <thread>/<future>/<filesystem>, so a Linux compile cannot catch a missing one. A tripwire on the text, not a compiler check.
CHRONO_AT_PIN="0020:tools/server/server-common.h"   # patch:file with an unconditional #include <chrono> at b13565 (server-context.cpp includes server-common.h)
for p in "$HERE"/patches/llama.cpp/*.patch; do
  pn="$(basename "$p" | cut -c1-4)"
  grep -q '^+.*std::chrono' "$p" || continue
  grep -q '^+#include <chrono>' "$p" && continue
  pinf=""; for e in $CHRONO_AT_PIN; do [ "${e%%:*}" = "$pn" ] && pinf="${e#*:}"; done
  [ -n "$pinf" ] || fail "$(basename "$p") uses std::chrono but adds no #include <chrono> and names no pinned file that has it (DECODE-1662 N2)"
  if [ -n "$PIN_TREE" ]; then
    git -C "$PIN_TREE" show "223a76a1f31bb95728a96ea5278a11c5f469a9c3:$pinf" | awk '/^[ \t]*#[ \t]*if/{d++} /^[ \t]*#[ \t]*endif/{d--} d==0 && /^#include <chrono>/{f=1} END{exit !f}' \
      || fail "$(basename "$p"): $pinf has no #include <chrono> outside an #if at the pin (DECODE-1662 N2)"
  fi
done
awk '/^\+static std::string ggml_vk_pipeline_cache_name/{on=1} /^\+static void ggml_vk_pipeline_cache_open/{exit} on&&/^\+/{print substr($0,2)}' "$P110" > "$T/vk_pc_body.inc"
[ -s "$T/vk_pc_body.inc" ] || fail "0110: could not cut the helpers out of the patch"
g++ -std=c++17 -O1 -Wall -Wextra -DVK_PC_BODY="\"$T/vk_pc_body.inc\"" -o "$T/vk_pc" "$HERE/tests/vk_pipeline_cache_stub.cpp" 2>"$T/vk_pc.err" || { cat "$T/vk_pc.err"; fail "0110: the helpers do not compile against the stand-ins"; }
"$T/vk_pc" > "$T/vk_pc.out" 2>&1; cat "$T/vk_pc.out"
grep -q "vk_pipeline_cache: PASS" "$T/vk_pc.out" || fail "0110: the helper test failed (name, header, frame, writer, two writers, folder check or temp sweep)"
# ENGINE-1757 (0118): the AVX-512 K-quant / IQ4_XS / MXFP4 kernels: own off switch, bit check before any use, the 5 % rule, all four types wired
P118="$HERE/patches/llama.cpp/0118-cpu-k-avx512.patch"
[ -f "$P118" ] || fail "0118 patch missing"
grep -q 'getenv("GGML_K_AVX512")' "$P118" || fail "0118: GGML_K_AVX512 switch missing"
grep -q 'if (memcmp(&ref, &got, sizeof(float)) != 0 || memcmp(&ref_short, &got_short, sizeof(float)) != 0) bad\[c\]++;' "$P118" || fail "0118: the bit check before use is missing"
grep -q 'pick = bad\[mode\] ? 0 : mode;' "$P118" || fail "0118: a forced kernel must still pass the bit check"
grep -q 'med\[0\] \* 1.05 <= med\[best\]' "$P118" || fail "0118: the 5 % rule (AVX2 kept only when at least 5 % faster) is missing"
for T in K512_MXFP4 K512_Q4_K K512_Q6_K K512_IQ4_XS; do grep -q "^+    K512_DISPATCH($T," "$P118" || fail "0118: $T not wired into its vec_dot"; done
grep -q 'k512_note_unavailable();' "$P118" || fail "0118: builds without the kernels must say so when GGML_K_AVX512 asks for them"
# PLUGIN-1869 (0131): the VRAM-only buffer type and the memory-flags query the plugin looks up by name, with its off switch
P131="$HERE/patches/llama.cpp/0131-vk-block-device-local.patch"
[ -f "$P131" ] || fail "0131 patch missing"
grep -q '^+    if (strcmp(name, "ggml_backend_vk_device_local_buffer_type") == 0) {' "$P131" || fail "0131: the buffer type is not exported by name"
grep -q '^+    if (strcmp(name, "ggml_backend_vk_buffer_memory_flags") == 0) {' "$P131" || fail "0131: the memory-flags query is not exported by name"
grep -q 'getenv("GGML_VK_DISABLE_DEVICE_LOCAL_BUFT")' "$P131" || fail "0131: off switch missing"
grep -q 'return !(mem_props->memoryTypes\[i\].propertyFlags & vk::MemoryPropertyFlagBits::eHostVisible);' "$P131" || fail "0131: memory types without HOST_VISIBLE must come first"
grep -q '^+        return ggml_vk_create_buffer_device(device, size);' "$P131" || fail "0131: UMA and out-of-VRAM must fall back to the normal allocation"
grep -q '^+static bool ggml_backend_vk_buft_is_device(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {' "$P131" || fail "0131: the async copy paths must accept the VRAM-only buffer type (critic 215dd428 F1)"
grep -c '^+.*ggml_backend_vk_buft_is_device(backend, tensor->buffer->buft)' "$P131" | grep -qx 2 || fail "0131: set_tensor_2d_async and get_tensor_2d_async must both accept the VRAM-only buffer type"
grep -q '^+    if (!ggml_backend_vk_buft_is_device(backend_dst, dst->buffer->buft)) {' "$P131" || fail "0131: cpy_tensor_async must accept the VRAM-only buffer type"
# ENGINE-1936 (0132): the AMX buffer is freed with ggml_aligned_free (it comes from ggml_aligned_malloc; free() corrupts the Windows heap)
P132="$HERE/patches/llama.cpp/0132-cpu-amx-aligned-free.patch"
[ -f "$P132" ] || fail "0132 patch missing"
grep -q '^-    free(buffer->context);' "$P132" && grep -q '^+    ggml_aligned_free(buffer->context, buffer->size);' "$P132" || fail "0132: the AMX buffer must be freed with ggml_aligned_free"
# ENGINE-1876 (review item 7): every worker thread calls k512_note_unavailable on its first dot products: an atomic once flag, never a plain static int
! grep -q '^+    static int done = 0;' "$P118" || fail "0118: k512_note_unavailable must not use a plain static flag (a data race between worker threads)"
grep -q '^+    if (K512_NOTE_DONE() || !K512_NOTE_CLAIM()) return;' "$P118" || fail "0118: k512_note_unavailable claims its one line with an atomic compare-exchange"
grep -q '^+#define K512_NOTE_CLAIM()   (_InterlockedCompareExchange(&k512_note_done, 1, 0) == 0)' "$P118" && grep -q '^+#define K512_NOTE_CLAIM()   __extension__ ({ int k512_note_exp = 0; __atomic_compare_exchange_n(&k512_note_done' "$P118" || fail "0118: the claim exists for MSVC and for gcc / clang"
# ENGINE-1876 (review item 13): the QSA warn-once flags are shared by every context: atomic exchanges, never plain static bools
! grep -q '^+ *static bool \(warned\|said\) = false;' "$P114" || fail "0114: a plain static bool warn-once flag races between contexts"
[ "$(grep -c '^+ *static std::atomic<bool> \(warned\|said\){false};' "$P114")" = 2 ] || fail "0114: both warn-once flags (unmirrored cell, bad LLAMA_QSA) are std::atomic<bool>"
[ "$(grep -c '\.exchange(true, std::memory_order_relaxed)) {' "$P114")" = 2 ] || fail "0114: each warning is claimed by one exchange"
# ENGINE-1876 (review item 17): the QSA block width is bounded at load; the derived row-list width is checked
P113="$HERE/patches/llama.cpp/0113-qwen35-sparse-indexer-load.patch"
grep -q '^+        constexpr uint32_t qsa_max_kpool = 128;' "$P113" && grep -q '^+        if (hparams.indexer_kpool > qsa_max_kpool || hparams.indexer_top_k > qsa_max_top_k) {' "$P113" || fail "0113: the compress ratio and top-k are capped at load"
grep -q 'QSA supports a compress ratio up to %u and a top-k up to %u' "$P113" || fail "0113: an unsupported block width is a model-load error that says the limit"
[ "$(grep -c '^+        if (hparams.indexer_kpool > qsa_max_kpool || hparams.indexer_top_k > qsa_max_top_k) {' "$P113")" = 2 ] && grep -q '^+++ b/src/models/qwen4exp.cpp' "$P113" || fail "0113: qwen4exp (the other QSA model with per-member pooling) gets the same cap"
grep -q '^+    GGML_ASSERT(n_sel64 <= (uint64_t) INT32_MAX' "$P114" || fail "0114: the row-list width is computed in 64 bits and checked"
# DECODE-1345 (0115): device-to-host input reads of a host split are queued and waited for once per split, behind GGML_SCHED_BATCH_READS (default off)
P115="$HERE/patches/llama.cpp/0115-sched-batch-host-reads.patch"
[ -f "$P115" ] || fail "0115 patch missing"
grep -q '^+    sched->batch_reads = GGML_SCHED_BATCH_READS ? atoi(GGML_SCHED_BATCH_READS) != 0 : false;' "$P115" || fail "0115: GGML_SCHED_BATCH_READS must default to off"
grep -q '^+        if (sched->batch_reads && input_backend->iface.get_tensor_async != NULL' "$P115" || fail "0115: the new path must be behind the switch"
grep -q '^+            ggml_backend_tensor_get_async(input_backend, input, input_cpy->data, 0, ggml_nbytes(input));' "$P115" || fail "0115: the read must be queued async"
grep -q '^+                ggml_backend_synchronize(sched->backends\[b\]);' "$P115" || fail "0115: one synchronize per backend with queued reads"
grep -q '^+        GGML_ASSERT(sched->batch_reads_pending == 0' "$P115" || fail "0115: host weights must never leave a queued read"
awk '/batch_reads_pending & \(1u << b\)/{s=NR} /after the copies above, which may read host memory/{p=NR} END{exit !(s && p && s < p)}' "$P115" || fail "0115: the wait must come before the prefetch and the weight copies (the copy callback reads the other inputs)"
# CACHE-1835 (0116): the MoE cache lends a size-limited compute buffer only behind LLAMA_MOE_CACHE_BORROW_LIMITED (default off); banks are known by buffer id
P116="$HERE/patches/llama.cpp/0116-moe-cache-borrow-limited.patch"
[ -f "$P116" ] || fail "0116 patch missing"
grep -q '^+        uint64_t id;' "$P116" || fail "0116: the buffer id field"
grep -q '^+    static std::atomic<uint64_t> next_id{1};' "$P116" || fail "0116: ids come from one process-wide counter, never reused"
grep -q '^+            const bool res = env != nullptr && atoi(env) != 0;' "$P116" || fail "0116: LLAMA_MOE_CACHE_BORROW_LIMITED must default to off"
grep -q '^+            if (ggml_backend_buft_get_max_size(devices\[id\].buft) != SIZE_MAX && !borrow_limited()) {' "$P116" || fail "0116: a size-limited device lends only behind the switch"
grep -q '^+                    ggml_backend_buffer_get_size(first->buffer) == b.buf_size && same_where) {' "$P116" || fail "0116: every bank's buffer id and address are checked"
grep -q '^+                        b.where.add(id_of(scale_bank), scale_bank->data);' "$P116" || fail "0116: the scale banks are in the checked list"
grep -q '^+            v.resize(n); // keeps the capacity' "$P116" || fail "0116: a miss rewrites the bank list in its own storage (Codex cfc5c2fa #14)"
grep -q 'borrow_where: %s' "$P116" || fail "0116: the host test of the bank list is in test-moe-cache-ops"
# CACHE-1836 (0120): the warm profile acts only when LLAMA_MOE_CACHE_WARM_PROFILE is set, and falls back to front to back when it does not fit
P120="$HERE/patches/llama.cpp/0120-moe-cache-warm-profile.patch"
[ -f "$P120" ] || fail "0120 patch missing"
grep -q 'getenv("LLAMA_MOE_CACHE_WARM_PROFILE"); path != nullptr' "$P120" || fail "0120: the profile only from its variable"
grep -q '^+        if (profile_fits(g)) {' "$P120" || fail "0120: a profile that does not fit is not used"
# U4 (0133): dynamic cpu_share is off unless LLAMA_MOE_CACHE_DYN_CPU_SHARE=1
P133="$HERE/patches/llama.cpp/0133-moe-cache-dynamic-cpu-share.patch"
[ -f "$P133" ] || fail "0133 patch missing"
grep -q 'getenv("LLAMA_MOE_CACHE_DYN_CPU_SHARE")' "$P133" || fail "0133: switch must be LLAMA_MOE_CACHE_DYN_CPU_SHARE"
grep -q '^+    bool     dyn_cpu_share = false;' "$P133" || fail "0133: LLAMA_MOE_CACHE_DYN_CPU_SHARE must default to off"
# SERVER-1743 (0119): a checkpoint may also start at a TOOL message, behind LLAMA_CKPT_TOOL_TURNS (default on, 0 turns it off), at least max(min step, ub, 1024) past the last one
P119="$HERE/patches/llama.cpp/0119-ckpt-tool-turns.patch"
[ -f "$P119" ] || fail "0119 patch missing"
grep -q '^+        const char \* e = getenv("LLAMA_CKPT_TOOL_TURNS");' "$P119" || fail "0119: the switch must be LLAMA_CKPT_TOOL_TURNS"
grep -q '^+        return !(e && strcmp(e, "0") == 0);' "$P119" || fail "0119: on unless LLAMA_CKPT_TOOL_TURNS=0"
grep -q '^+        if (sp.role == COMMON_CHAT_ROLE_TOOL && pos == (int32_t) sp.pos) {' "$P119" || fail "0119: only a TOOL message start is added"
grep -q '^+                            const int32_t gap  = std::max({ params_base.checkpoint_min_step, (int32_t) n_ubatch, (int32_t) 1024 });' "$P119" || fail "0119: a tool turn breaks only max(min step, ub, 1024) past the last checkpoint"
grep -q '^+            SRV_INF("%s", mc_ckpt_tool_turns_on()' "$P119" || fail "0119: one start line"
grep -q '^+    if (spans.is_user_start(pos)) {' "$P119" || fail "0119: USER starts still count"
[ "$(grep -c '^+.*mc_ckpt_turn_start(spans' "$P119")" = 2 ] || fail "0119: both batch-break sites use the helper"
# ENGINE-2067 (0135): pinned host memory on the device that uses it; device 0's type stays the public one; an off switch
P135="$HERE/patches/llama.cpp/0135-vk-host-buft-per-device.patch"
[ -f "$P135" ] || fail "0135 patch missing"
grep -q '^+void \* ggml_vk_host_malloc_dev(size_t size, size_t idx) {' "$P135" || fail "0135: ggml_vk_host_malloc_dev"
grep -q '^+    return ggml_vk_host_malloc_dev(size, 0);' "$P135" || fail "0135: ggml_vk_host_malloc stays device 0"
grep -q '^+    vk_device dev0 = ggml_vk_get_device(idx);' "$P135" || fail "0135: the buffer is made on device idx"
grep -q '^+    return ggml_backend_vk_host_buffer_type_dev(0);' "$P135" || fail "0135: the public host type is device 0's"
grep -q 'GGML_VK_NAME "_Host"' "$P135" || fail "0135: device 0 keeps the name Vulkan_Host"
grep -q '^+    std::lock_guard<std::mutex> lock(mtx);' "$P135" || fail "0135: the per-device types are made under a lock"
grep -q 'getenv("GGML_VK_HOST_DEV0")' "$P135" || fail "0135: the off switch is GGML_VK_HOST_DEV0"
grep -q '^+    return ggml_backend_vk_host_buffer_type_dev(dev0 || ctx == nullptr ? 0 : ctx->device);' "$P135" || fail "0135: the device's own host type"
[ "$(grep -c '^+.*ggml_backend_vk_buft_is_vk_host(tensor->buffer->buft))' "$P135")" = 2 ] || fail "0135: both asserts accept any Vulkan host type"
[ "$(grep -c '^-.*tensor->buffer->buft == ggml_backend_vk_host_buffer_type())' "$P135")" = 2 ] || fail "0135: both device-0 comparisons are gone"
# DECODE-1881 (0134): the speculative verify trace is off unless LLAMA_SPEC_TRACE names a file, only reads, and writes one line per verify step
P134="$HERE/patches/llama.cpp/0134-server-spec-trace.patch"
[ -f "$P134" ] || fail "0134 patch missing"
grep -q 'getenv("LLAMA_SPEC_TRACE")' "$P134" || fail "0134: the switch must be LLAMA_SPEC_TRACE"
grep -q '^+        if (path && \*path) {' "$P134" || fail "0134: off when LLAMA_SPEC_TRACE is unset or empty"
grep -q '^+                if (server_spec_trace_file()) {' "$P134" || fail "0134: the verify step does the trace work only when the file is open"
[ "$(grep -c '^+.*common_sampler_' "$P134")" = 0 ] || fail "0134: the trace must not call the sampler (it only reads logits)"
[ "$(grep -c '^-' "$P134" | tr -d ' ')" = "$(grep -c '^--- ' "$P134" | tr -d ' ')" ] || fail "0134: the trace adds lines only, it removes none"
T134="$(mktemp -d)"
awk '/^\+\+\+ b\/tools\/server\/server-spec-trace.h/{on=1; next} on && /^diff --git/{exit} on && /^@@/{next} on {print substr($0, 2)}' "$P134" > "$T134/server-spec-trace.h"
grep -q "server_spec_trace_line" "$T134/server-spec-trace.h" || fail "0134: could not take server-spec-trace.h out of the patch"
cat > "$T134/t.cpp" <<'EOF'
#include "server-spec-trace.h"
#include <cstdio>
#include <cstring>
#include <limits>
int main(int argc, char ** argv) {
    int fails = 0;
    // top 5: highest first, a tie keeps the lower id first, NaN never ranks
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float lg[8] = { 1.0f, 3.0f, nan, 3.0f, -2.0f, 7.5f, 0.5f, 2.0f };
    server_spec_trace_pos p = server_spec_trace_top(lg, 8, SERVER_SPEC_TRACE_TOP);
    const int32_t want[5] = { 5, 1, 3, 7, 0 };
    if (p.n_top != 5) { printf("FAIL n_top %d\n", p.n_top); fails++; }
    for (int i = 0; i < 5; ++i) if (p.top_id[i] != want[i]) { printf("FAIL top %d is %d, want %d\n", i, p.top_id[i], want[i]); fails++; }
    server_spec_trace_pos q = server_spec_trace_top(lg, 2, SERVER_SPEC_TRACE_TOP);
    if (q.n_top != 2 || q.top_id[0] != 1 || q.top_id[1] != 0) { printf("FAIL short vocab\n"); fails++; }
    if (argc > 1 && strcmp(argv[1], "off") == 0) {          // run with LLAMA_SPEC_TRACE unset: off
        if (server_spec_trace_file() != nullptr) { printf("FAIL on without LLAMA_SPEC_TRACE\n"); fails++; }
        return fails ? 1 : 0;
    }
    // one step: draft [5, 9], position 0 accepted 5, position 1 rejected 9 (the target picked 1), position 2 past the accepted ones
    server_spec_trace_in in;
    in.task = 7; in.n_gen = 12; in.n_prompt = 300; in.rule = "match"; in.temp = 0.0f; in.ckpt = true;
    in.draft = { 5, 9 }; in.accepted = { 5, 1 };
    server_spec_trace_pos a = p; a.has_draft = true; a.draft_logit = 7.5f;
    server_spec_trace_pos b = p; b.top_id[0] = 1; b.has_draft = true; b.draft_logit = -1.25f;
    server_spec_trace_pos c = p; c.top_logit[1] = std::numeric_limits<float>::infinity();
    in.pos = { a, b, c };
    server_spec_trace_write(in);
    return fails ? 1 : 0;
}
EOF
g++ -std=c++17 -Wall -Wextra -Werror -I"$T134" "$T134/t.cpp" -o "$T134/t" || fail "0134: the trace header does not compile on its own"
env -u LLAMA_SPEC_TRACE "$T134/t" off || fail "0134: the trace must be off without LLAMA_SPEC_TRACE"
LLAMA_SPEC_TRACE= "$T134/t" off || fail "0134: an empty LLAMA_SPEC_TRACE must be off"
LLAMA_SPEC_TRACE="$T134/trace.jsonl" "$T134/t" 2>"$T134/err.txt" || fail "0134: the driver failed"
grep -q "spec trace: one line per verify step is appended to" "$T134/err.txt" || fail "0134: no start line when the trace is on"
python3 - "$T134/trace.jsonl" <<'EOF' || fail "0134: the trace line is wrong"
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
assert len(rows) == 1, rows
r = rows[0]
assert (r["task"], r["n_gen"], r["n_prompt"], r["rule"], r["temp"], r["ckpt"]) == (7, 12, 300, "match", 0, True), r
assert r["draft"] == [5, 9] and r["accepted"] == [5, 1], r
p0, p1, p2 = r["pos"]
assert [t[0] for t in p0["top"]] == [5, 1, 3, 7, 0] and p0["top"][0][1] == 7.5 and p0["draft_logit"] == 7.5, p0
assert p0["emitted"] == 5 and p0["argmax_is_emitted"] is True, p0
assert p1["emitted"] == 1 and p1["argmax_is_emitted"] is True and p1["draft_logit"] == -1.25, p1
assert p2["emitted"] == -1 and p2["argmax_is_emitted"] is False and p2["draft_logit"] is None, p2
assert p2["top"][1][1] is None, p2          # a non-finite logit is written as null, so the line stays valid JSON
EOF
rm -rf "$T134"
echo "apply_llama_patches_test: PASS"
