// moe-cache plugin part: cold expert reads with O_DIRECT (LINUX-002). Plain C++, so tests/dio_test.cpp checks it alone.
//
// Two costs made private direct reads slower than page-cache read-ahead:
//   1. Each expert was read with up to three synchronous calls: its first partial page (into the bounce buffer: that page is shared with the
//      neighbouring expert), the whole pages in the middle (straight into place), its last partial page (bounce buffer again). The two 4 KiB
//      reads are each a full device round trip with O_DIRECT (no read-ahead), one after the other. plan() lays the same three pieces out as one
//      preadv: the file range is contiguous, only the destinations differ, so the kernel issues it as one request set.
//   2. The executor's background reads (decode misses, async) were queued one expert each: the merge of neighbouring experts (idea I01; the
//      reader already clears a merged read's `more` nodes) was only done on the synchronous path. coalesce() merges for both.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mcdio {

struct piece_t { char * buf; size_t len; };

// One read of an expert at dst[0, nb2) whose bytes start at file offset `off` (dst and off share their position inside a page, as for every
// direct expert). Pieces in file order: head page into bounce, whole pages into dst, tail page into bounce + page. `need` = bytes that must
// arrive (the file can end inside the tail page). ok = false when there are no whole pages (the caller reads it all through the bounce buffer).
struct plan_t {
    bool ok = false;
    uint64_t foff = 0;
    piece_t p[3] = {};
    int n = 0;
    size_t total = 0, need = 0;
    char * head_src = nullptr; size_t head_len = 0;     // copy head_len bytes from head_src to dst after the read
    char * tail_src = nullptr; size_t tail_len = 0;     // copy tail_len bytes from tail_src to dst + nb2 - tail_len
};

inline plan_t plan(char * dst, size_t nb2, uint64_t off, char * bounce, size_t page) {
    plan_t r;
    char * const lo = dst, * const hi = dst + nb2;
    char * const in0 = (char *) (((uintptr_t) lo + page - 1) / page * page);
    char * const in1 = (char *) ((uintptr_t) hi / page * page);
    if (!(in1 > in0)) { return r; }
    const uint64_t mid_off = off + (uint64_t) (in0 - lo);
    r.foff = in0 > lo ? mid_off - page : mid_off;
    if (in0 > lo) {
        r.p[r.n++] = { bounce, page };
        r.head_src = bounce + (page - (size_t) (in0 - lo));
        r.head_len = (size_t) (in0 - lo);
    }
    r.p[r.n++] = { in0, (size_t) (in1 - in0) };
    if (hi > in1) {
        r.p[r.n++] = { bounce + page, page };
        r.tail_src = bounce + page;
        r.tail_len = (size_t) (hi - in1);
    }
    for (int i = 0; i < r.n; i++) { r.total += r.p[i].len; }
    r.need = r.total - (r.tail_len ? page - r.tail_len : 0);
    r.ok = true;
    return r;
}

// Merge neighbouring reads (same file, contiguous in the file and in memory, both direct, no repack) up to `cap` bytes. J needs the io_job_t
// fields dst, off, nb2, fdi, direct, rtensor, node, more. With keep_nodes, a merged read lists the nodes it took over in `more` (the async
// reader clears their loading flags; it owns and deletes the vector). Sorted by file and offset. Returns how many reads were folded in.
template <class J>
size_t coalesce(std::vector<J> & jobs, size_t cap, bool keep_nodes) {
    if (!cap || jobs.size() < 2) { return 0; }
    std::sort(jobs.begin(), jobs.end(), [](const J & a, const J & b) { return a.fdi != b.fdi ? a.fdi < b.fdi : a.off < b.off; });
    std::vector<J> merged;
    merged.reserve(jobs.size());
    size_t folded = 0;
    for (const auto & j : jobs) {
        if (!merged.empty()) {
            J & m = merged.back();
            if (m.direct && j.direct && !m.rtensor && !j.rtensor && m.fdi == j.fdi && m.off + m.nb2 == j.off && m.dst + m.nb2 == j.dst &&
                m.nb2 + j.nb2 <= cap) {
                m.nb2 += j.nb2;
                if (keep_nodes) {
                    if (!m.more) { m.more = new std::vector<int>(); }
                    m.more->push_back(j.node);
                }
                folded++;
                continue;
            }
        }
        merged.push_back(j);
    }
    jobs.swap(merged);
    return folded;
}

// Scans (long prompts): merge neighbouring file-view reads of one group, in queue order (not sorted: decode keeps its first ready expert),
// up to `cap` bytes; is_view(j) says the read lands in a file view. A merged read KEEPS the `more` list coalesce() gave it and takes over
// the merged read's node and that read's own `more` (then deleted): the reader clears every loading flag a queued read stands for.
// (2fbbca74 set `more` to a fresh list here and dropped coalesce()'s: those experts stayed "loading" and the first graph waited for them
// forever, CI identity poisoned-reads step, MOE_CACHE_DIRECT=1.) Returns how many reads were folded in.
template <class J, class IsView>
size_t merge_views(std::vector<J> & jobs, size_t cap, IsView is_view) {
    if (!cap || jobs.size() < 2) { return 0; }
    std::vector<J> out;
    out.reserve(jobs.size());
    size_t folded = 0;
    for (size_t i = 0; i < jobs.size();) {
        J j = jobs[i++];
        if (!j.rtensor && is_view(j)) {
            while (i < jobs.size()) {
                const J & next = jobs[i];
                if (next.rtensor || next.fdi != j.fdi || j.nb2 >= cap || next.nb2 > cap - j.nb2 ||
                    j.off + j.nb2 != next.off || j.dst + j.nb2 != next.dst || !is_view(next)) { break; }
                if (!j.more) { j.more = new std::vector<int>(); }
                j.more->push_back(next.node);
                if (next.more) {
                    j.more->insert(j.more->end(), next.more->begin(), next.more->end());
                    delete next.more;
                }
                j.nb2 += next.nb2;
                folded++;
                ++i;
            }
        }
        out.push_back(j);
    }
    jobs.swap(out);
    return folded;
}

}   // namespace mcdio
