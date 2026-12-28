// CACHE-1874 F13: how fast the drive serves the plugin's expert reads. Unbuffered (Windows FILE_FLAG_NO_BUFFERING, Linux O_DIRECT) reads of one expert's size at
// random 4 KiB-aligned offsets of a model file, from 1..N threads (the plugin reads misses with MOE_CACHE_IO_THREADS, 6 by default), plus a sequential reference.
// The file must be bigger than RAM (or not recently read) for the figure to be a drive figure: unbuffered reads skip the OS cache either way.
// usage: ssd_read_bench FILE [expert_bytes=1580000] [seconds=10] [threads=1,4,6]
// prints one line per config: "SSD read: <kind> <size> x <threads> threads: <MB/s> MB/s, <us> us per read (<n> reads)"
// A microbench of this machine's drive: it bounds the miss cost, it is not a decode result.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

static const uint64_t kAlign = 4096;

struct file_t {
#ifdef _WIN32
    HANDLE h = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
    uint64_t size = 0;
};

static bool open_unbuffered(const char * path, file_t & f) {
#ifdef _WIN32
    f.h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
    if (f.h == INVALID_HANDLE_VALUE) {
        return false;
    }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(f.h, &sz)) {
        return false;
    }
    f.size = (uint64_t) sz.QuadPart;
    return true;
#else
    f.fd = open(path, O_RDONLY | O_DIRECT);
    if (f.fd < 0) {
        return false;
    }
    struct stat st;
    if (fstat(f.fd, &st) != 0) {
        return false;
    }
    f.size = (uint64_t) st.st_size;
    return true;
#endif
}

static void * alloc_aligned(size_t n) {
#ifdef _WIN32
    return VirtualAlloc(nullptr, n, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
    void * p = nullptr;
    return posix_memalign(&p, kAlign, n) == 0 ? p : nullptr;
#endif
}

// one read of n bytes at off (both aligned); returns false on an error or a short read
static bool read_at(const file_t & f, void * buf, uint64_t off, uint64_t n) {
#ifdef _WIN32
    OVERLAPPED ov{};
    ov.Offset = (DWORD) (off & 0xffffffffu);
    ov.OffsetHigh = (DWORD) (off >> 32);
    DWORD got = 0;
    return ReadFile(f.h, buf, (DWORD) n, &got, &ov) && got == n;
#else
    return pread(f.fd, buf, n, (off_t) off) == (ssize_t) n;
#endif
}

struct result_t {
    double mbps = 0, us_per_read = 0;
    uint64_t reads = 0;
    bool ok = true;
};

static result_t run(const file_t & f, uint64_t bytes, int threads, double seconds, bool sequential) {
    std::atomic<uint64_t> n_reads{0}, n_bytes{0};
    std::atomic<bool> bad{false};
    const uint64_t lo = f.size / 16, hi = f.size - bytes - kAlign;      // skip the header part of the file
    const auto t0 = std::chrono::steady_clock::now();
    const auto end = t0 + std::chrono::duration<double>(seconds);
    std::vector<std::thread> ts;
    for (int t = 0; t < threads; t++) {
        ts.emplace_back([&, t] {
            void * buf = alloc_aligned(bytes);
            if (!buf) { bad = true; return; }
            std::mt19937_64 rng(0x5eed + t);
            uint64_t seq = lo + (hi - lo) / threads * t;
            seq -= seq % kAlign;
            while (std::chrono::steady_clock::now() < end) {
                uint64_t off;
                if (sequential) {
                    off = seq;
                    seq += bytes;
                    if (seq > hi) { seq = lo - lo % kAlign; }
                } else {
                    off = lo + rng() % (hi - lo);
                    off -= off % kAlign;
                }
                if (!read_at(f, buf, off, bytes)) { bad = true; return; }
                n_reads++;
                n_bytes += bytes;
            }
        });
    }
    for (auto & th : ts) {
        th.join();
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    result_t r;
    r.ok = !bad;
    r.reads = n_reads;
    r.mbps = n_bytes / dt / 1e6;
    r.us_per_read = r.reads ? dt * 1e6 * threads / r.reads : 0;
    return r;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: ssd_read_bench FILE [expert_bytes=1580000] [seconds=10] [threads=1,4,6]\n");
        return 2;
    }
    uint64_t bytes = argc > 2 ? strtoull(argv[2], nullptr, 10) : 1580000;
    bytes = (bytes + kAlign - 1) / kAlign * kAlign;
    const double seconds = argc > 3 ? atof(argv[3]) : 10.0;
    std::vector<int> threads;
    std::string tl = argc > 4 ? argv[4] : "1,4,6";
    for (size_t p = 0; p < tl.size();) {
        size_t q = tl.find(',', p);
        threads.push_back(atoi(tl.substr(p, q - p).c_str()));
        p = q == std::string::npos ? tl.size() : q + 1;
    }
    file_t f;
    if (!open_unbuffered(argv[1], f) || f.size < 64ull * bytes) {
        fprintf(stderr, "ssd_read_bench: cannot open %s unbuffered (or it is under 64 reads long)\n", argv[1]);
        return 1;
    }
    printf("SSD read: file %s, %.1f GB, read size %llu bytes (4 KiB-aligned), %.0f s per config, unbuffered\n", argv[1], f.size / 1e9,
           (unsigned long long) bytes, seconds);
    int rc = 0;
    for (int t : threads) {
        result_t r = run(f, bytes, t, seconds, false);
        printf("SSD read: random %llu x %d threads: %.0f MB/s, %.0f us per read (%llu reads)%s\n", (unsigned long long) bytes, t, r.mbps, r.us_per_read,
               (unsigned long long) r.reads, r.ok ? "" : " READ ERROR");
        rc |= !r.ok;
    }
    const uint64_t seq_bytes = 64ull << 20;
    result_t r = run(f, seq_bytes, 1, seconds, true);
    printf("SSD read: sequential %llu x 1 thread: %.0f MB/s (%llu reads)%s\n", (unsigned long long) seq_bytes, r.mbps, (unsigned long long) r.reads, r.ok ? "" : " READ ERROR");
    rc |= !r.ok;
    printf("SUMMARY ssd_read %s\n", rc ? "FAIL" : "ok");
    return rc;
}
