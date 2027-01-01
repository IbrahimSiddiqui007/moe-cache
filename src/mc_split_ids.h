// PLUGIN-1377: the ids of one part of a split long-prompt block. A part holds the experts [lo, hi) of the block's packed list; the (token, slot) rows
// whose expert is in another part still go through the part's graph (the same shape for every part) and are thrown away afterwards. They used to point
// at the part's expert 0, so a token named one expert in several of its slots. Router top-k never does that, and CUDA's MUL_MAT_ID (the dedup
// path that quantizes a token once and scatters it to its slots, ggml 1.x) wrote out of bounds on such ids: an illegal memory access on a
// 17113-token prompt at -ub 2048 (laptop, RTX 4060, Qwen3.6-35B and Flash-Next). Now every thrown-away slot gets a part-local expert that the token
// does not use in any other slot, so a token's ids stay distinct. The part's weight tensor has at least n_ids expert slots (min_part_slots); slots past
// the part's real experts are never uploaded, and only thrown-away rows read them. Header-only, no ggml: tests/split_ids_test.cpp.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <utility>
#include <vector>

namespace mcsplit {

// expert slots the part's weight tensor needs so that every token can get distinct ids: the part's experts, and at least one per id slot
inline size_t min_part_slots(size_t part_experts, size_t n_ids) {
    return part_experts > n_ids ? part_experts : n_ids;
}

// one token's ids for one part. v[u]: the slot's index in the block's packed list (0 .. used-1); [lo, hi): the part; n_slots: the expert slots of the
// part's tensor (>= n_ids, see min_part_slots). Writes out[u]: v[u] - lo for the part's own slots, and for the others the smallest part-local
// expert not used by this token yet. Returns false only when n_slots < n_ids (no distinct choice exists); out is then filled the old way (0).
inline bool part_ids(const int32_t * v, int n_ids, size_t lo, size_t hi, size_t n_slots, int32_t * out) {
    for (int u = 0; u < n_ids; u++) {
        out[u] = (size_t) v[u] >= lo && (size_t) v[u] < hi ? (int32_t) ((size_t) v[u] - lo) : -1;
    }
    if (n_slots < (size_t) n_ids) {
        for (int u = 0; u < n_ids; u++) {
            if (out[u] < 0) {
                out[u] = 0;
            }
        }
        return false;
    }
    int32_t next = 0;
    for (int u = 0; u < n_ids; u++) {
        if (out[u] >= 0) {
            continue;
        }
        for (;; next++) {          // at most n_ids taken values, n_slots >= n_ids: a free one exists below n_slots
            bool taken = false;
            for (int w = 0; w < n_ids && !taken; w++) {
                taken = out[w] == next;
            }
            if (!taken) {
                break;
            }
        }
        out[u] = next++;
    }
    return true;
}


// ENGINE-1923 (PREFILL-1786 follow-up, 12-28): a split block re-reads its inputs from host memory for every part and used to write each part's output
// rows into `out` between parts. llama.cpp's graph allocator frees an input after its last reader and may put a later node there: in a gate, up,
// GLU, down block the input x is last read by the gate and up multiplies, so the down output (`out`) can start at x's own address (CPU check with
// the real allocator: 9 of 28 such layouts). Part 2 then read x rows part 1 had overwritten. When `out` overlaps any memory the parts read, the parts
// write into a staging copy of `out` and it is copied into `out` once, after the last part. reads: (address, bytes) of every tensor the parts read.
inline bool stage_out_needed(uintptr_t out_at, size_t out_bytes, const std::vector<std::pair<uintptr_t, size_t>> & reads) {
    for (const auto & r : reads) {
        if (r.second && out_bytes && out_at < r.first + r.second && r.first < out_at + out_bytes) {
            return true;
        }
    }
    return false;
}

// PREFILL-2046 (PC 01-01 n0102gchk: with the output check and its copy off, prompt was 8.5 % faster at the same block size; answers the same): the
// staging copy of `out` was a new heap array for every long-prompt block (hundreds of MiB each, dozens per turn), so every block paid a fresh
// allocation and the first-touch page faults of all its pages, then a free. The copy now lives in one buffer per plugin context, kept between blocks
// and grown only when a block needs more: the same bytes are written, checked and copied as before (the wrong-output guard is unchanged).
// -> the buffer (at least n bytes), or nullptr when it could not be grown (no host memory: the caller keeps the block on the CPU). A failed growth
// keeps nothing, so the next block tries again.
inline uint8_t * stage_take(std::unique_ptr<uint8_t[]> & buf, size_t & cap, size_t n) {
    if (!buf || cap < n) {
        buf.reset();
        cap = 0;
        buf.reset(new (std::nothrow) uint8_t[n ? n : 1]);
        if (!buf) {
            return nullptr;
        }
        cap = n;
    }
    return buf.get();
}

}  // namespace mcsplit
