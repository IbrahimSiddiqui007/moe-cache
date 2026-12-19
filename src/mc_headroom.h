// CACHE-1523 (R21 review a759214f, finding 2): the long-prompt block asked for a fixed 256 MiB of free GPU memory on top of what it allocates ("pool
// buffers, graph, fragmentation"). After a spill (PC 12-14: 327 MiB free) that constant was 78 % of the room, so no expert split could fit and every block
// ran on the CPU (22 s instead of 9 s). Now the headroom scales with what the block (or block part) allocates: a quarter of it, at least 128 MiB, at most the
// old 256 MiB. A rule of ours, NOT measured: the T3 squeeze test (tests/gpu_squeeze_test.sh) and a PC run check it; an allocation that still fails is
// caught (PLUGIN-1454) and the block goes to the CPU as before. Whole blocks that were fine keep at most the old headroom, so they are not affected.
#pragma once
#include <cstddef>

namespace mchead {

constexpr size_t MIN = (size_t) 128 << 20;
constexpr size_t MAX = (size_t) 256 << 20;

inline size_t for_need(size_t need) {
    const size_t q = need / 4;
    return q < MIN ? MIN : (q > MAX ? MAX : q);
}

}  // namespace mchead
