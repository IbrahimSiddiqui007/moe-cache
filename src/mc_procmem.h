// moe-cache plugin part: the auto-mode memory probe off the hot path (PACKAGING-011). Plain C++ (POSIX on Linux), so tests/procmem_test.cpp checks it alone.
//
// tune() ran every 4 groups (async) under the cache lock and opened, read and closed /proc/self/status each time (RssAnon; about 10 times per decode token
// on a 40-layer model), plus /proc/meminfo every 250 ms when the live RAM line is on. Now:
//   - the files stay open (one descriptor each, O_CLOEXEC) and are read with pread at offset 0 (the kernel renders /proc files afresh on each read at 0);
//   - a sample is taken at most every 250 ms (steady clock), by the one caller that wins the time slot, before the cache lock is taken;
//   - tune() reads the last sample and adds what the cache itself has loaded or dropped (private bytes) since that sample was first used, so a burst of
//     reads between two samples is still counted at once. Anything else in the process (llama.cpp's own buffers) is seen at the next sample, <= 250 ms later.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace mcproc {

inline uint64_t now_ms() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// "Key:   123 kB" anywhere in buf (one line per key, as /proc/self/status and /proc/meminfo print them): bytes, or false
inline bool parse_kb(const char * buf, const char * key, size_t & out) {
    const size_t kl = strlen(key);
    for (const char * p = buf; p && *p; ) {
        if (strncmp(p, key, kl) == 0 && p[kl] == ':') {
            char * end = nullptr;
            const unsigned long long kb = strtoull(p + kl + 1, &end, 10);
            if (end == p + kl + 1) { return false; }
            out = (size_t) kb * 1024;
            return true;
        }
        p = strchr(p, '\n');
        if (p) { p++; }
    }
    return false;
}

#if !defined(_WIN32)
// one file kept open, read whole from offset 0 each time
struct kept_file_t {
    int fd = -1;
    explicit kept_file_t(const char * path) : fd(open(path, O_RDONLY | O_CLOEXEC)) {}
    ~kept_file_t() { if (fd >= 0) { close(fd); } }
    kept_file_t(const kept_file_t &) = delete;
    kept_file_t & operator=(const kept_file_t &) = delete;
    // the key's value in bytes; false when the file is not open or the key is missing
    bool read_kb(const char * key, size_t & out) const {
        if (fd < 0) { return false; }
        char buf[8192];
        size_t got = 0;
        while (got < sizeof(buf) - 1) {            // a /proc file can come in more than one piece
            const ssize_t r = pread(fd, buf + got, sizeof(buf) - 1 - got, (off_t) got);
            if (r < 0) { return false; }
            if (r == 0) { break; }
            got += (size_t) r;
        }
        buf[got] = 0;
        return parse_kb(buf, key, out);
    }
};
#endif

// true for the one caller that should take a sample now: the first call, then at most once per period_ms (several threads may ask at once)
struct throttle_t {
    std::atomic<uint64_t> last{0};
    uint64_t period_ms;
    explicit throttle_t(uint64_t p = 250) : period_ms(p) {}
    bool due(uint64_t now) {
        uint64_t l = last.load(std::memory_order_relaxed);
        if (l && now < l + period_ms) { return false; }
        return last.compare_exchange_strong(l, now ? now : 1, std::memory_order_relaxed);
    }
};

// the process's private RAM now = the last sample, plus the cache's own private growth since the sample was first used (both can shrink)
inline size_t estimate(size_t sample, size_t priv_at_use, size_t priv_now) {
    if (priv_now >= priv_at_use) { return sample + (priv_now - priv_at_use); }
    const size_t d = priv_at_use - priv_now;
    return sample > d ? sample - d : 0;
}

// the samples: written by the throttle winner (no lock), read by tune() under the cache lock. gen counts samples, so tune() sees a new one.
struct probe_t {
    throttle_t thr;
    std::atomic<size_t> rss{0}, avail{0};
    std::atomic<uint64_t> gen{0}, reads{0};
    explicit probe_t(uint64_t period_ms = 250) : thr(period_ms) {}
    // rss_fn / avail_fn take the readings (the kept files on Linux); avail only when want_avail. Returns true when it sampled.
    template <class R, class A>
    bool refresh(uint64_t now, bool want_avail, R && rss_fn, A && avail_fn) {
        if (!thr.due(now)) { return false; }
        const size_t r = rss_fn();
        if (want_avail) { avail.store(avail_fn(), std::memory_order_relaxed); }
        rss.store(r, std::memory_order_relaxed);
        reads.fetch_add(1, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        return true;
    }
};

}   // namespace mcproc
