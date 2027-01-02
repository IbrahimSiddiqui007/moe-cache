#pragma once
// v0.4.3 foundation: Zero-dependency Linux io_uring batched direct reader (NJAE_IO_URING=1).
// Uses raw __NR_io_uring_setup / __NR_io_uring_enter syscalls with <linux/io_uring.h> so no
// liburing link dependency is needed. Gracefully falls back to pread() if the kernel or seccomp
// policy declines io_uring_setup().
#include <cstddef>
#include <cstdint>
#include <cstring>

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

    ~ring_t() { close_ring(); }

    void close_ring() {
#if MCURING_LINUX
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
        return fd >= 0 && sqes != nullptr;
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

    // Batched pread via io_uring when ready(), else plain pread() fallback.
    // Returns number of requests that completed with res >= 0.
    // On permanent submission/wait errors, drains accepted completions and closes the ring
    // so no unaccepted or stale descriptors can ever be reused by a later call.
    int read_batch(int file_fd, req_t * reqs, int n) {
        if (!reqs || n <= 0) { return 0; }
        for (int i = 0; i < n; i++) { reqs[i].res = -1; }
#if MCURING_LINUX
        if (ready()) {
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
                int batch = (n - pos) < (int) free_sq ? (n - pos) : (int) free_sq;
                const uint32_t smask = *sq_mask;
                for (int i = 0; i < batch; i++) {
                    const uint32_t idx = (tail + (uint32_t) i) & smask;
                    struct io_uring_sqe & sqe = sqes[idx];
                    std::memset(&sqe, 0, sizeof(sqe));
                    sqe.opcode    = IORING_OP_READ;
                    sqe.fd        = file_fd;
                    sqe.off       = reqs[pos + i].off;
                    sqe.addr      = (uint64_t) (uintptr_t) reqs[pos + i].dst;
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
                // Reap every accepted completion before returning (never leave accepted buffers in-flight).
                // ENGINE-2062 critic-3 finding 1 (rule 8): an accepted read is still owned by the kernel until its completion is reaped; the caller reads
                // a failed job again into the same buffer, so returning (or closing the ring) with one in flight would let two writers race on it. So a
                // failing io_uring_enter here never ends the reap: the kernel still posts each completion to the shared CQ ring, which is then polled.
                int reaped = 0;
                const uint32_t cmask = *cq_mask;
                bool poll_cq = false;
                std::chrono::steady_clock::time_point poll_t0{};
                int poll_said = 0;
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
                            // critic-3 re-check on be4d6556: some completions are posted as task_work, which runs only when this task enters the
                            // kernel, so a CQ poll with sched_yield alone could wait for ever: enter with nothing to submit and no wait (it returns at
                            // once, running the task_work), then look at the CQ again
                            (void) enter(0u, 0u, IORING_ENTER_GETEVENTS);
                            const auto now = std::chrono::steady_clock::now();
                            if (poll_said == 0) { poll_t0 = now; poll_said = 1; }
                            const double waited = std::chrono::duration<double>(now - poll_t0).count();
                            if (waited >= 10.0 * poll_said) {       // a line every 10 s: why the reader waits (it must not hand the buffers back early)
                                fprintf(stderr, "njae: NJAE_IO_URING=1: waiting %.0f s for %d accepted reads to complete after an io_uring error\n",
                                        waited, accepted - reaped);
                                poll_said++;
                            }
                            if (waited >= 120.0) {                  // the cap: reads the kernel still owns cannot be given back to a reader that would
                                                                    // write the same memory, so stop with a clear line instead of a silent race
                                fprintf(stderr, "njae: NJAE_IO_URING=1: %d reads did not complete within 120 s of an io_uring error; stopping, because "
                                                "their buffers still belong to the kernel (unset NJAE_IO_URING to use the standard reader, and please report this with the server log)\n", accepted - reaped);
                                fflush(stderr);
                                abort();
                            }
                            sched_yield();
                        }
                        continue;
                    }
                    const struct io_uring_cqe & cqe = cqes[chead & cmask];
                    const int ri = (int) cqe.user_data;
                    if (ri >= pos && ri < pos + batch) {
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
