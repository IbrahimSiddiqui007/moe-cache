#!/bin/bash
# ENGINE-1673 / ENGINE-1705 (patches 0126, 0127, 0128): checks in the patch text that the hand-over fixes keep the parts their correctness rests on.
# No GPU, no llama.cpp checkout: the GPU halves are tests/handover_hold_gpu_test.py (0126, the NVIDIA hang) and tests/handover_scratch_gpu_test.py (0127 + 0128, the HTTP 500), run on a machine with a Vulkan card.
#   bash tests/handover_patches_test.sh
set -e
HERE="$(cd "$(dirname "$0")/.." && pwd)"
D="$HERE/patches/llama.cpp"
fail() { echo "FAIL: $*"; exit 1; }
one() { local f; f=$(ls "$D"/$1-*.patch 2>/dev/null | head -1); [ -n "$f" ] || fail "patch $1 missing"; echo "$f"; }
P26=$(one 0126); P27=$(one 0127); P28=$(one 0128)
has() { grep -qF -- "$2" "$1" || fail "$(basename "$1"): '$2' is missing ($3)"; }

# 0126: held submissions, its switch, the fallback flushes
has "$P26" 'GGML_VK_HANDOVER_HOLD' "the off switch"
has "$P26" 'handover_held' "the held list"
# every place that must give held submissions to the driver: the split's event record, the gate signal, a synchronize, the compute-failure drain
has "$P26" '+        ggml_vk_handover_flush(ctx);' "the flush when the split's event is recorded"
has "$P26" '+    ggml_vk_handover_flush(ctx);   // ENGINE-1673 (F1b): nothing may stay held behind a wait' "the flush at ggml_vk_synchronize"
has "$P26" '+    // ENGINE-1673 (F1b): a gated split that ended without an event record' "the flush at the gate signal"
has "$P26" '+        try { ggml_vk_handover_flush(ctx); } catch (...) { ctx->handover_held.clear(); }' "the flush before the compute-failure drain"
awk '/^@@.*ggml_backend_vk_event_record/{h=1;next} /^@@/{h=0} h && /^\+        ggml_vk_handover_flush\(ctx\);/{ok=1} END{exit !ok}' "$P26" || fail "0126: the flush is not in ggml_backend_vk_event_record"

# 0127: the retire fence goes with the submit, the batch is registered before any create can throw, reap does not wait, the cleanup frees everything
has "$P27" 'GGML_VK_HANDOVER_REAP' "the off switch"
has "$P27" '+        ggml_vk_submit(subctx, retire_fence);' "the retired buffers are tied to the fence of the submission made right before they are replaced"
has "$P27" '+        ctx->handover_retired_batches.push_back({ retire_fence, {} });' "the fence is registered before the submit and the creates below can throw (no leak)"
# critic F2 (17cc472b): the registration comes before the submit, so a submit that throws cannot leak the fence
awk '/handover_retired_batches.push_back\(\{ retire_fence/{r=NR} /ggml_vk_submit\(subctx, retire_fence\);/{s=NR} END{exit !(r && s && r < s)}' "$P27" \
  || fail "0127: the retire fence is registered after the submit (a throwing submit leaks it)"
has "$P27" 'getFenceStatus(v[i].fence) == vk::Result::eSuccess' "a batch is freed only after its fence signalled, without a wait"
has "$P27" '+            ctx->device->device.destroyFence(v[i].fence);' "the fence is destroyed with its batch"
has "$P27" '+    ggml_vk_handover_reap(ctx, true);' "the graph cleanup frees every batch"
# the reap-all call sits in ggml_vk_graph_cleanup (every caller has synchronized or waited idle); the hunk header names the function
awk '/^@@.*ggml_vk_graph_retire|^@@.*ggml_vk_graph_cleanup/{h=1} /^@@/{if(!($0 ~ /ggml_vk_graph_retire|ggml_vk_graph_cleanup/))h=0} h && /\+    ggml_vk_handover_reap\(ctx, true\);/{ok=1} END{exit !ok}' "$P27" \
  || fail "0127: the reap of every batch is not in ggml_vk_graph_cleanup"
# the move of the replaced buffers happens after the creates (so a throw leaves them in handover_retired, freed at the cleanup)
awk '/handover_retired_batches.back\(\).bufs = std::move\(ctx->handover_retired\);/{m=NR} /prealloc_add_rms_partials = ggml_vk_create_buffer_device/{c=NR} END{exit !(m && c && m > c)}' "$P27" \
  || fail "0127: the retired buffers are moved to their batch before the last create"
has "$P27" 'GGML_VK_HANDOVER_LOG' "the log file switch"

# 0128: only under the gate, only with row lists and no dequant cache, the cache length from the view's source, the same limits as the current size
has "$P28" 'GGML_VK_HANDOVER_PRESIZE' "the off switch"
has "$P28" 'ctx->handover_wait.s && kv_rows && !dequant_cache && cache_rows > kv_scratch_rows' "presize only for a gated growth with row lists"
has "$P28" 'k->view_src ? k->view_src : k' "the cache length comes from the tensor the view is cut from (not the grown view)"
has "$P28" 'ggml_nbytes(k_src) / k->nb[1] / src_streams' "cache rows = bytes over the row stride, per stream (k_sz already counts the streams; critic F1)"
has "$P28" 'std::max<int64_t>(1, k_src->ne[2] * k_src->ne[3])' "the streams of the cache tensor [n_embd, kv_size, n_stream]"
has "$P28" 'full <= kv_scratch_limit' "the full size must still be a valid scratch"
has "$P28" 'maxStorageBufferRange' "each part must fit one storage buffer range"
has "$P28" 'std::min(ROUNDUP_POW2(want, step), kv_scratch_limit)' "the size stays capped and rounded as before"

# order: 0126 before 0127 before 0128 (0127's fence rides on 0126's held submit; 0128 sits in 0127's growth path)
ls "$D"/*.patch | LC_ALL=C sort | grep -E '/01(26|27|28)-' | tr '\n' ' ' | grep -qE '0126-.* .*0127-.* .*0128-' || fail "the patch order is not 0126, 0127, 0128"
# the README has a section for each
for n in 0126 0127 0128; do grep -q "^## $n-" "$D/README.md" || fail "README.md has no section for $n"; done
# the GPU test's verdict on canned logs (no GPU): retire lines are gated growths, presize is required only after a flash-attention one (PC 12-29)
python3 "$HERE/tests/handover_scratch_gpu_test.py" --selftest >/dev/null || fail "handover_scratch_gpu_test.py --selftest failed (run it for the case)"
echo "PASS handover_patches_test"
