// LAUNCHER-1650 fix 2 (rule 8): the auto budget's first shrink under the experts this cache serves is said once.
// PC 030 (2026-12-23, Inkling-2-Mini UD-IQ4_XS, 8k, --ram 12): llama-server's context checkpoints grew inside the same memory limit and the budget fell
// 9.36 -> 7.61 GiB in 9 shrinks, under the ~10 GB of CPU-held experts, with no word (the older warning waits for half of the peak); decode lost about 9 %.
#pragma once
#include <cstddef>

namespace mcshrink {

constexpr size_t MIN_DROP = (size_t) 256 << 20;   // a shrink this far under the largest budget so far counts (smaller ones are the target's own jitter)

// true when a shrink from the largest budget so far (peak) to nb leaves the budget under the experts this cache serves (expert_set: every registered expert
// byte, the CPU layers' experts) by a drop of at least MIN_DROP, and it was not said before
inline bool under_set(size_t nb, size_t peak, size_t expert_set, bool warned) {
    return !warned && expert_set > 0 && nb < expert_set && peak >= nb + MIN_DROP;
}

}  // namespace mcshrink
