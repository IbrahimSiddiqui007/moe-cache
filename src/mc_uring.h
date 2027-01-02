#pragma once
// v0.4.3 foundation: Zero-dependency Linux io_uring batched direct reader (NJAE_IO_URING=1).
// Uses raw __NR_io_uring_setup / __NR_io_uring_enter syscalls with <linux/io_uring.h> so no
// liburing link dependency is needed. Gracefully falls back to pread() if the kernel or seccomp
// policy declines io_uring_setup().
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__linux__) && __has_include(<linux/io_uring.h>)
#include <errno.h>
#include <linux/io_uring.h>
#include <sched.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#define MCURING_POSIX 1
// ENGINE-2062 B4: IORING_OP_READ (an enum, so not testable here) came with the Linux 5.6 headers, the same ones that added the
// IORING_FEAT_RW_CUR_POS macro; older headers, or a libc without the syscall numbers, build the pread() fallback only
#if defined(IORING_FEAT_RW_CUR_POS) && defined(IORING_FEAT_SINGLE_MMAP) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
#define MCURING_LINUX 1
#else
#define MCURING_LINUX 0
#endif
#elif defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#define MCURING_LINUX 0
#define MCURING_POSIX 1
#else
#define MCURING_LINUX 0
#define MCURING_POSIX 0
#endif

namespace mcuring {

// ENGINE-2062 (main, after critic-commit-1 on ba3205f2): set once a ring is abandoned after a stall; io_uring is then off for the rest of the run on every
// thread (each ring_t checks it in ready()), so every later read takes the standard reader. Tests reset it.
inline std::atomic<bool> & uring_off() {
    static std::atomic<bool> off{false};
    return off;
}
// ENGINE-2062 (critic-commit-1 on 5e7b9f39): every thread that reads has its own ring and bounce buffer; their sum is capped here, so the RAM the
// plan does not count stays at most kBounceTotal. A ring that would go over reads that call with pread instead.
constexpr size_t kBounceTotal = (size_t) 256 << 20;
inline std::atomic<size_t> & bounce_total() {
    static std::atomic<size_t> t{0};
    return t;
}

struct req_t {
    void *   dst = nullptr;
    size_t   len = 0;
    uint64_t off = 0;
    int64_t  res = -1;
};

struct ring_t {
#if MCURING_LINUX
    int fd = -1;
    void * sq_ptr = nullptr;
    size_t sq_sz  = 0;
    void * cq_ptr = nullptr;
    size_t cq_sz  = 0;
    struct io_uring_sqe * sqes = nullptr;
    size_t sqes_sz = 0;
    uint32_t * sq_head = nullptr;
    uint32_t * sq_tail = nullptr;
    uint32_t * sq_mask = nullptr;
    uint32_t * sq_array = nullptr;
    uint32_t * cq_head = nullptr;
    uint32_t * cq_tail = nullptr;
    uint32_t * cq_mask = nullptr;
    struct io_uring_cqe * cqes = nullptr;
    uint32_t sq_entries = 0;
    // ENGINE-2062: the kernel reads into this ring-owned buffer, never into the caller's memory; a finished read is copied to its req_t::dst. After a stall
    // the ring is abandoned: this buffer, the ring's fd and its mappings are kept and never freed or reused (the kernel may still write into the buffer)
    char * bounce = nullptr;
    size_t bounce_cap = 0;
    bool abandoned = false;
    double stall_s = 10.0;                         // how long an accepted read may stay unreaped after an io_uring error before the ring is abandoned
                                                   // (main: long enough for a slow disk; abandoning is only the fallback)
    static constexpr size_t kBounceMax = (size_t) 64 << 20;
    // test hook (ENGINE-2062 critic-3 finding 1): replaces the io_uring_enter syscall when set; tests inject a failing enter with it
    int (*enter_hook)(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) = nullptr;
    int enter(unsigned to_submit, unsigned min_complete, unsigned flags) {
        return enter_hook ? enter_hook(fd, to_submit, min_complete, flags)
                          : (int) syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0);
    }
#endif

    ring_t() = default;
    ring_t(const ring_t &) = delete;
    ring_t & operator=(const ring_t &) = delete;

    ~ring_t() {
        close_ring();
#if MCURING_LINUX
        if (!abandoned && bounce) {
            free(bounce);
            bounce_total().fetch_sub(bounce_cap);
        }
        bounce = nullptr;
        bounce_cap = 0;
#endif
    }

    void close_ring() {
#if MCURING_LINUX
        if (abandoned) { return; }                 // abandoned: the kernel may still own reads into `bounce`, so the ring is never torn down
        if (sqes) { munmap(sqes, sqes_sz); sqes = nullptr; }
        if (cq_ptr && cq_ptr != sq_ptr) { munmap(cq_ptr, cq_sz); }
        if (sq_ptr) { munmap(sq_ptr, sq_sz); }
        sq_ptr = cq_ptr = nullptr;
        if (fd >= 0) { ::close(fd); fd = -1; }
        sq_entries = 0;
#endif
    }

    bool ready() const {
#if MCURING_LINUX
        return fd >= 0 && sqes != nullptr && !abandoned && !uring_off().load(std::memory_order_relaxed);
#else
        return false;
#endif
    }

    bool init(unsigned entries = 32) {
        close_ring();
#if MCURING_LINUX
        struct io_uring_params p;
        std::memset(&p, 0, sizeof(p));
        int rfd = (int) syscall(__NR_io_uring_setup, entries, &p);
        if (rfd < 0) {
            return false;
        }
        fd = rfd;
        sq_entries = p.sq_entries;
        sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_sz > sq_sz) { sq_sz = cq_sz; }
            cq_sz = sq_sz;
        }
        sq_ptr = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) { sq_ptr = nullptr; close_ring(); return false; }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) { cq_ptr = nullptr; close_ring(); return false; }
        }
        sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes = (struct io_uring_sqe *) mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
        if (sqes == MAP_FAILED) { sqes = nullptr; close_ring(); return false; }

        char * sb = (char *) sq_ptr;
        char * cb = (char *) cq_ptr;
        sq_head  = (uint32_t *) (sb + p.sq_off.head);
        sq_tail  = (uint32_t *) (sb + p.sq_off.tail);
        sq_mask  = (uint32_t *) (sb + p.sq_off.ring_mask);
        sq_array = (uint32_t *) (sb + p.sq_off.array);
        cq_head  = (uint32_t *) (cb + p.cq_off.head);
        cq_tail  = (uint32_t *) (cb + p.cq_off.tail);
        cq_mask  = (uint32_t *) (cb + p.cq_off.ring_mask);
        cqes     = (struct io_uring_cqe *) (cb + p.cq_off.cqes);
        return true;
#else
        (void) entries;
        return false;
#endif
    }

    // Explicit pread() fallback path (also used for unit testing fallback parity).
    static int read_batch_pread(int file_fd, req_t * reqs, int n) {
        if (!reqs || n <= 0) { return 0; }
#if MCURING_POSIX
        int ok = 0;
        for (int i = 0; i < n; i++) {
            reqs[i].res = (int64_t) ::pread(file_fd, reqs[i].dst, reqs[i].len, (off_t) reqs[i].off);
            if (reqs[i].res >= 0) { ok++; }
        }
        return ok;
#else
        (void) file_fd;
        for (int i = 0; i < n; i++) { reqs[i].res = -1; }
        return 0;
#endif
    }

#if MCURING_LINUX
    // ENGINE-2062: a read the kernel accepted did not complete stall_s after an io_uring error. Its target is this ring's bounce buffer, so nothing the
    // caller owns is at risk; the ring, its mappings and the buffer are kept for the rest of the run and never reused, and io_uring is turned off on every
    // thread (one line). The caller reads the unfinished jobs with the standard reader.
    void abandon(int pending) {
        abandoned = true;
        if (!uring_off().exchange(true)) {
            fprintf(stderr, "njae: NJAE_IO_URING=1: %d read(s) did not complete %.1f s after an io_uring error; io_uring is off for the rest of this run and "
                            "every read uses the standard reader (the ring and its %.1f MiB read buffer are left to the kernel, never reused)\n",
                    pending, stall_s, (double) bounce_cap / (1 << 20));
        }
    }
#endif

    // Batched pread via io_uring when ready(), else plain pread() fallback.
    // Returns number of requests that completed with res >= 0.
    // On permanent submission/wait errors, drains accepted completions and closes the ring
    // so no unaccepted or stale descriptors can ever be reused by a later call.
    int read_batch(int file_fd, req_t * reqs, int n) {
        if (!reqs || n <= 0) { return 0; }
        for (int i = 0; i < n; i++) { reqs[i].res = -1; }
#if MCURING_LINUX
        if (ready()) {
            // the bounce buffer: big enough for this call's reads (at most kBounceMax); a read larger than it goes through pread straight into place
            size_t want = 0;
            for (int i = 0; i < n; i++) { if (reqs[i].len <= kBounceMax) { want = want + reqs[i].len > kBounceMax ? kBounceMax : want + reqs[i].len; } }
            if (want > bounce_cap) {                   // nothing is in flight between calls, so the old buffer may go
                void * nb = nullptr;
                const size_t cap = (want + 4095) / 4096 * 4096;
                const size_t grow = cap - bounce_cap;
                if (bounce_total().fetch_add(grow) + grow > kBounceTotal) {     // over the cap across threads: this call reads with pread
                    bounce_total().fetch_sub(grow);
                    return read_batch_pread(file_fd, reqs, n);
                }
                if (posix_memalign(&nb, 4096, cap) != 0) {
                    bounce_total().fetch_sub(grow);
                    return read_batch_pread(file_fd, reqs, n);
                }
                free(bounce);
                bounce = (char *) nb;
                bounce_cap = cap;
            }
            std::vector<size_t> boff((size_t) n, 0);
            int ok = 0;
            int pos = 0;
            bool ring_err = false;
            while (pos < n && !ring_err) {
                const uint32_t head_s = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
                uint32_t tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
                const uint32_t free_sq = sq_entries - (tail - head_s);
                if (free_sq == 0) {
                    ring_err = true;
                    break;
                }
                // this round: the next reads that fit in the SQ and in the bounce buffer (a read larger than the whole buffer: pread into place)
                int batch = 0;
                size_t used = 0;
                while (pos + batch < n && batch < (int) free_sq) {
                    req_t & q = reqs[pos + batch];
                    if (q.len > bounce_cap) {
                        if (batch > 0) { break; }
                        q.res = (int64_t) ::pread(file_fd, q.dst, q.len, (off_t) q.off);
                        if (q.res >= 0) { ok++; }
                        pos++;
                        continue;
                    }
                    if (used + q.len > bounce_cap) { break; }
                    boff[(size_t) (pos + batch)] = used;
                    used += (q.len + 63) / 64 * 64;
                    batch++;
                }
                if (batch == 0) { continue; }
                const uint32_t smask = *sq_mask;
                for (int i = 0; i < batch; i++) {
                    const uint32_t idx = (tail + (uint32_t) i) & smask;
                    struct io_uring_sqe & sqe = sqes[idx];
                    std::memset(&sqe, 0, sizeof(sqe));
                    sqe.opcode    = IORING_OP_READ;
                    sqe.fd        = file_fd;
                    sqe.off       = reqs[pos + i].off;
                    sqe.addr      = (uint64_t) (uintptr_t) (bounce + boff[(size_t) (pos + i)]);
                    sqe.len       = (uint32_t) reqs[pos + i].len;
                    sqe.user_data = (uint64_t) (pos + i);
                    sq_array[idx] = idx;
                }
                const uint32_t published_tail = tail + (uint32_t) batch;
                __atomic_store_n(sq_tail, published_tail, __ATOMIC_RELEASE);

                int accepted = 0;
                while (accepted < batch) {
                    const unsigned rem = (unsigned) (batch - accepted);
                    const int r = enter(rem, rem, IORING_ENTER_GETEVENTS);
                    if (r < 0) {
                        if (errno == EINTR) { continue; }
                        ring_err = true;
                        break;
                    }
                    if (r == 0) {
                        ring_err = true;
                        break;
                    }
                    accepted += r;
                }
                // Reap every accepted completion. The kernel reads into `bounce`, never into req_t::dst, so the caller may read a failed or unreaped job
                // again into its own memory at any time. After an io_uring_enter error the CQ ring is polled (a no-wait enter runs task_work
                // completions); a read still unreaped stall_s later abandons the ring (ENGINE-2062, main: no stop, no reuse of memory the kernel owns).
                int reaped = 0;
                const uint32_t cmask = *cq_mask;
                bool poll_cq = false;
                std::chrono::steady_clock::time_point poll_t0{};
                bool poll_started = false;
                while (reaped < accepted) {
                    const uint32_t chead = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
                    const uint32_t ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                    if (chead == ctail) {
                        if (!poll_cq) {
                            const int r = enter(0u, (unsigned) (accepted - reaped), IORING_ENTER_GETEVENTS);
                            if (r < 0 && errno != EINTR) {
                                ring_err = true;        // the ring is closed after this batch, once every accepted read is reaped
                                poll_cq = true;
                            }
                        } else {
                            (void) enter(0u, 0u, IORING_ENTER_GETEVENTS);
                            const auto now = std::chrono::steady_clock::now();
                            if (!poll_started) { poll_t0 = now; poll_started = true; }
                            if (std::chrono::duration<double>(now - poll_t0).count() >= stall_s) {
                                abandon(accepted - reaped);
                                return ok;               // unreaped and unsent reads keep res -1: the caller reads them into place itself
                            }
                            sched_yield();
                        }
                        continue;
                    }
                    const struct io_uring_cqe & cqe = cqes[chead & cmask];
                    const int ri = (int) cqe.user_data;
                    if (ri >= pos && ri < pos + batch) {
                        if (cqe.res > 0) {
                            const size_t got = (size_t) cqe.res < reqs[ri].len ? (size_t) cqe.res : reqs[ri].len;
                            std::memcpy(reqs[ri].dst, bounce + boff[(size_t) ri], got);
                        }
                        reqs[ri].res = cqe.res;
                        if (cqe.res >= 0) { ok++; }
                    }
                    __atomic_store_n(cq_head, chead + 1u, __ATOMIC_RELEASE);
                    reaped++;
                }
                if (accepted < batch) {
                    ring_err = true;
                }
                pos += accepted;
            }
            if (ring_err) {
                // Quarantine/teardown broken ring so no unaccepted SQEs can ever be reused.
                close_ring();
            }
            return ok;
        }
#endif
        return read_batch_pread(file_fd, reqs, n);
    }
};

} // namespace mcuring
