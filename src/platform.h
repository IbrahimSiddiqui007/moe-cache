// Operating-system layer of moe-cache: everything that differs between Linux and Windows lives here.
//  Linux  : mmap / madvise / O_DIRECT pread / cgroups
//  Windows: VirtualAlloc (reserve + commit) / FILE_FLAG_NO_BUFFERING overlapped reads / job object + GlobalMemoryStatusEx
// A reserved range has no memory behind it. "commit" gives pages to the range, "decommit" gives the physical pages back.
// On Linux commit is a no-op (pages appear when touched) and decommit is madvise(DONTNEED).
#pragma once
#include <atomic>
#include <cerrno>
#include "mc_ramguard.h"
#include "mc_env.h"
#ifndef _WIN32
#include <sys/resource.h>
#endif
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <psapi.h>
#  include <direct.h>
#  define MOE_CACHE_EXPORT __declspec(dllexport)
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <signal.h>
#  include <setjmp.h>
#  include <unistd.h>
#  define MOE_CACHE_EXPORT __attribute__((visibility("default")))
#endif

namespace plat {

constexpr bool is_windows =
#ifdef _WIN32
    true;
#else
    false;
#endif

struct file_t {
#ifdef _WIN32
    HANDLE h = INVALID_HANDLE_VALUE;
    bool ok() const { return h != INVALID_HANDLE_VALUE; }
#else
    int fd = -1;
    bool ok() const { return fd >= 0; }
#endif
};

inline std::string last_error() {
#ifdef _WIN32
    return "Windows error " + std::to_string((unsigned long) GetLastError());
#else
    return strerror(errno);
#endif
}

// ---- text: paths are UTF-8 everywhere in the plugin (ggml's gguf reader takes UTF-8 too); Windows converts at the system call ----
#ifdef _WIN32
inline std::wstring widen(const char * s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    std::wstring w((size_t) std::max(n, 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, &w[0], n);
    w.resize(wcslen(w.c_str()));
    return w;
}
inline std::string narrow(const wchar_t * w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s((size_t) std::max(n, 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], n, nullptr, nullptr);
    s.resize(strlen(s.c_str()));
    return s;
}
#endif

// environment variable as UTF-8, false if unset. Use it for paths: Windows getenv() gives the ANSI code page, so MOE_CACHE_GGUF=C:\Users\José\...
// reached the UTF-8 file functions mangled and the model did not open. Linux: getenv.
inline bool env_utf8_one(const char * name, std::string & out) {
#ifdef _WIN32
    const std::wstring wn = widen(name);
    const DWORD n = GetEnvironmentVariableW(wn.c_str(), nullptr, 0);
    if (n == 0) {
        return false;
    }
    std::vector<wchar_t> b(n + 1, L'\0');
    GetEnvironmentVariableW(wn.c_str(), b.data(), n + 1);
    out = narrow(b.data());
    return true;
#else
    const char * v = std::getenv(name);
    if (!v) {
        return false;
    }
    out = v;
    return true;
#endif
}

// NJAE_X first, then the old MOE_CACHE_X (njae_getenv.h)
inline bool env_utf8(const char * name, std::string & out) {
    const std::string a = njae_alias_of(name);
    if (!a.empty() && env_utf8_one(a.c_str(), out)) {
        return true;
    }
    return env_utf8_one(name, out);
}

// this process's command line (UTF-8 words): Linux /proc/self/cmdline; Windows GetCommandLineW split at blanks, double quotes group (as the C runtime
// does for argv; backslash escapes are not needed for the flags the plugin looks for); empty elsewhere
// Windows command line -> arguments (also built on Linux, for tests/platform_test.cpp)
inline std::vector<std::wstring> split_windows_args(const wchar_t * c) {
    std::vector<std::wstring> out;
    while (c && *c) {
        while (*c == L' ' || *c == L'\t') { c++; }
        if (!*c) {
            break;
        }
        // the C runtime's rules (as CommandLineToArgvW, without linking shell32): 2n backslashes + quote -> n backslashes and the quote toggles
        // quoting; 2n+1 backslashes + quote -> n backslashes and a literal quote; "" inside quotes -> a literal quote; other backslashes are literal
        std::wstring a;
        bool q = false;
        while (*c && (q || (*c != L' ' && *c != L'\t'))) {
            size_t bs = 0;
            while (*c == L'\\') { bs++; c++; }
            if (*c == L'"') {
                a.append(bs / 2, L'\\');
                if (bs % 2) {
                    a += L'"';
                    c++;
                } else if (q && c[1] == L'"') {
                    a += L'"';
                    c += 2;
                } else {
                    q = !q;
                    c++;
                }
            } else {
                a.append(bs, L'\\');
                if (*c && (q || (*c != L' ' && *c != L'\t'))) {
                    a += *c;
                    c++;
                }
            }
        }
        out.push_back(a);
    }
    return out;
}

inline std::vector<std::string> command_line() {
    std::vector<std::string> out;
#if defined(__linux__)
    if (FILE * cf = fopen("/proc/self/cmdline", "rb")) {
        std::string cmd;
        char buf[4096];
        size_t nr;
        while ((nr = fread(buf, 1, sizeof(buf), cf)) > 0) {
            cmd.append(buf, nr);
        }
        fclose(cf);
        for (size_t b = 0; b < cmd.size();) {
            const size_t e = cmd.find('\0', b);
            out.push_back(cmd.substr(b, e == std::string::npos ? std::string::npos : e - b));
            if (e == std::string::npos) {
                break;
            }
            b = e + 1;
        }
    }
#elif defined(_WIN32)
    for (const std::wstring & a : split_windows_args(GetCommandLineW())) {
        out.push_back(narrow(a.c_str()));
    }
#endif
    return out;
}

// fopen with a UTF-8 path (Windows: _wfopen)
inline FILE * fopen_utf8(const char * path, const char * mode) {
#ifdef _WIN32
    return _wfopen(widen(path).c_str(), widen(mode).c_str());
#else
    return fopen(path, mode);
#endif
}

// ENGINE-2024: modification time of a file in ns since 1970, the same number Python's os.stat(path).st_mtime_ns gives (bin/moe_cache_pack.py records it in the
// pack header). Windows: the last-write FILETIME (100 ns steps since 1601), as CPython converts it. false: the file cannot be asked.
// size and last-write time (ns since 1970, the value Python's os.stat gives as st_mtime_ns) of an OPEN file: the handle the plugin reads from, so a
// symlinked model (a download cache snapshot) is measured at its target, as os.stat does, and the file cannot be swapped between the check and the reads
inline bool file_size_mtime(const file_t & f, uint64_t & size, uint64_t & mtime_ns) {
#ifdef _WIN32
    BY_HANDLE_FILE_INFORMATION d;
    if (!f.ok() || !GetFileInformationByHandle(f.h, &d)) {
        return false;
    }
    size = ((uint64_t) d.nFileSizeHigh << 32) | d.nFileSizeLow;
    const uint64_t ft = ((uint64_t) d.ftLastWriteTime.dwHighDateTime << 32) | d.ftLastWriteTime.dwLowDateTime;
    const uint64_t epoch = 116444736000000000ull;       // 1601-01-01 to 1970-01-01 in 100 ns steps
    mtime_ns = ft > epoch ? (ft - epoch) * 100 : 0;
    return true;
#else
    struct stat st;
    if (!f.ok() || fstat(f.fd, &st) != 0) {
        return false;
    }
    size = st.st_size > 0 ? (uint64_t) st.st_size : 0;
#  if defined(__APPLE__)
    const int64_t ns = (int64_t) st.st_mtimespec.tv_sec * 1000000000ll + st.st_mtimespec.tv_nsec;
#  else
    const int64_t ns = (int64_t) st.st_mtim.tv_sec * 1000000000ll + st.st_mtim.tv_nsec;
#  endif
    mtime_ns = ns > 0 ? (uint64_t) ns : 0;
    return true;
#endif
}

// 64-bit seek / tell of a FILE (the pack file and the model shards are far over 2 GiB)
inline int fseek64(FILE * f, long long off, int whence) {
#ifdef _WIN32
    return _fseeki64(f, off, whence);
#else
    return fseeko(f, (off_t) off, whence);
#endif
}
inline long long ftell64(FILE * f) {
#ifdef _WIN32
    return _ftelli64(f);
#else
    return (long long) ftello(f);
#endif
}

// ---- files ----
// direct = bypass the OS page cache (O_DIRECT / FILE_FLAG_NO_BUFFERING). Offsets, lengths and buffers must then be 4096-aligned.
// random = Windows, buffered: FILE_FLAG_RANDOM_ACCESS (no read-ahead around each read); ignored elsewhere
inline file_t file_open(const char * path, bool direct, bool random = false) {
    (void) random;
    file_t f;
#ifdef _WIN32
    f.h = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                      FILE_FLAG_OVERLAPPED | (direct ? FILE_FLAG_NO_BUFFERING : 0) | (!direct && random ? FILE_FLAG_RANDOM_ACCESS : 0), nullptr);
#else
    f.fd = open(path, O_RDONLY | O_CLOEXEC | (direct ? O_DIRECT : 0));
#endif
    return f;
}

// read len bytes at offset off; returns the number of bytes read, 0 at end of file, -1 on error (retry is up to the caller)
inline ptrdiff_t file_pread(const file_t & f, void * buf, size_t len, uint64_t off) {
#ifdef _WIN32
    static thread_local HANDLE ev = nullptr;
    if (!ev) {
        // without an event GetOverlappedResult would wait on the file handle, which all readers share: another thread's completion could end
        // this wait while the read is still running, and the read would later write into a buffer and an OVERLAPPED that are gone
        ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!ev) {
            return -1;          // nothing issued; the caller retries, then falls back to a buffered read, then stops with the error
        }
    }
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = (DWORD) (off & 0xffffffffu);
    ov.OffsetHigh = (DWORD) (off >> 32);
    ov.hEvent = ev;
    ResetEvent(ev);
    DWORD got = 0;
    const DWORD want = (DWORD) std::min<size_t>(len, 0x40000000);
    if (!ReadFile(f.h, buf, want, nullptr, &ov)) {
        const DWORD e = GetLastError();
        if (e == ERROR_HANDLE_EOF) {
            return 0;
        }
        if (e != ERROR_IO_PENDING) {
            return -1;
        }
        if (!GetOverlappedResult(f.h, &ov, &got, TRUE)) {
            return GetLastError() == ERROR_HANDLE_EOF ? 0 : -1;
        }
        return (ptrdiff_t) got;
    }
    GetOverlappedResult(f.h, &ov, &got, TRUE);
    return (ptrdiff_t) got;
#else
    for (;;) {
        const ssize_t r = pread(f.fd, buf, len, (off_t) off);
        if (r < 0 && errno == EINTR) {
            continue;
        }
        return (ptrdiff_t) r;
    }
#endif
}

// ---- memory ----
// ENGINE-1873 P6b (MOE_CACHE_LARGE_PAGES=1, opt-in, default off) + v0.4.3 NJAE_HUGEPAGES=off|thp|2m|1g|auto:
// - mem_reserve() supports per-expert MADV_DONTNEED eviction, so on Linux it uses THP (madvise MADV_HUGEPAGE).
// - mem_alloc_huge() allocates fixed/pinned arenas (hot-expert slabs, repacked caches, NUMA replicas, KV pools) using
//   explicit 1 GiB / 2 MiB hugetlbfs pages (MAP_HUGETLB | MAP_HUGE_1GB / MAP_HUGE_2MB) on Linux with automatic fallback
//   to THP (MADV_HUGEPAGE), and MEM_LARGE_PAGES on Windows with automatic fallback to standard VirtualAlloc.
enum class hugepage_mode_t { OFF = 0, THP = 1, HUGETLB_2M = 2, HUGETLB_1G = 3, AUTO = 4 };

inline hugepage_mode_t parse_hugepage_mode(const char * v, bool legacy_large_pages, bool * bad_val = nullptr) {
    if (bad_val) { *bad_val = false; }
    if (v && *v) {
        std::string s = mcenv::trimmed(v);
        for (char & ch : s) { ch = (char) tolower((unsigned char) ch); }
        if (s == "0" || s == "off" || s == "false" || s == "no") { return hugepage_mode_t::OFF; }
        if (s == "thp" || s == "madvise") { return hugepage_mode_t::THP; }
        if (s == "2m" || s == "2mb" || s == "2mib") { return hugepage_mode_t::HUGETLB_2M; }
        if (s == "1g" || s == "1gb" || s == "1gib") { return hugepage_mode_t::HUGETLB_1G; }
        if (s == "auto" || s == "1" || s == "on" || s == "true" || s == "yes") { return hugepage_mode_t::AUTO; }
        if (bad_val) { *bad_val = true; }
    }
    return legacy_large_pages ? hugepage_mode_t::THP : hugepage_mode_t::OFF;
}

inline const char * hugepage_mode_name(hugepage_mode_t m) {
    switch (m) {
        case hugepage_mode_t::OFF:        return "off";
        case hugepage_mode_t::THP:        return "thp";
        case hugepage_mode_t::HUGETLB_2M: return "2m";
        case hugepage_mode_t::HUGETLB_1G: return "1g";
        case hugepage_mode_t::AUTO:       return "auto";
    }
    return "off";
}

inline hugepage_mode_t hugepage_mode() {
    static const hugepage_mode_t m = [] {
        if (mcenv::env_on("MOE_CACHE_GUARD")) { return hugepage_mode_t::OFF; }
        // NJAE_HUGEPAGES was born with the new name and has no MOE_CACHE_ spelling: a plain read on purpose (njae_getenv maps MOE_CACHE_ names only)
        return parse_hugepage_mode(njae_getenv("NJAE_HUGEPAGES"), mcenv::env_flag("MOE_CACHE_LARGE_PAGES", false));
    }();
    return m;
}

inline bool large_pages_on() {
    return hugepage_mode() != hugepage_mode_t::OFF;
}

#ifndef _WIN32
inline size_t read_linux_free_hugepages(size_t kb) {
    char path[128];
    snprintf(path, sizeof(path), "/sys/kernel/mm/hugepages/hugepages-%zukB/free_hugepages", kb);
    FILE * f = fopen(path, "r");
    if (!f) { return 0; }
    unsigned long long n = 0;
    const bool ok = fscanf(f, "%llu", &n) == 1;
    fclose(f);
    return ok ? (size_t) n : 0;
}
#endif

struct huge_alloc_t {
    void * ptr = nullptr;
    size_t req_bytes = 0;
    size_t alloc_bytes = 0;
    size_t page_bytes = 4096;
    bool   is_hugetlb = false;
    bool   is_thp = false;
};

inline huge_alloc_t mem_alloc_huge(size_t size, hugepage_mode_t mode = hugepage_mode()) {
    huge_alloc_t out;
    out.req_bytes = size;
    if (size == 0) { return out; }
#ifdef _WIN32
    if (mode != hugepage_mode_t::OFF) {
        const SIZE_T lp = GetLargePageMinimum();
        if (lp > 0) {
            const size_t aligned = ((size + lp - 1) / lp) * lp;
            if (void * p = VirtualAlloc(nullptr, aligned, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE)) {
                out.ptr = p;
                out.alloc_bytes = aligned;
                out.page_bytes = (size_t) lp;
                out.is_hugetlb = true;
                return out;
            }
        }
    }
    const size_t aligned = ((size + 4095) / 4096) * 4096;
    if (void * p = VirtualAlloc(nullptr, aligned, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)) {
        out.ptr = p;
        out.alloc_bytes = aligned;
        out.page_bytes = 4096;
    }
    return out;
#else
    auto align_up = [](size_t n, size_t a) { return ((n + a - 1) / a) * a; };
#ifdef MAP_HUGETLB
    const bool try_1g = (mode == hugepage_mode_t::HUGETLB_1G) ||
                        (mode == hugepage_mode_t::AUTO && size >= (512ull << 20));
    const bool try_2m = (mode == hugepage_mode_t::HUGETLB_2M || mode == hugepage_mode_t::HUGETLB_1G ||
                         mode == hugepage_mode_t::AUTO) && size >= (2ull << 20);
#ifdef MAP_HUGE_1GB
    if (try_1g) {
        const size_t a1g = align_up(size, 1ull << 30);
        void * p = mmap(nullptr, a1g, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_1GB, -1, 0);
        if (p != MAP_FAILED) {
            out.ptr = p;
            out.alloc_bytes = a1g;
            out.page_bytes = 1ull << 30;
            out.is_hugetlb = true;
            return out;
        }
    }
#else
    (void) try_1g;
#endif
#ifdef MAP_HUGE_2MB
    if (try_2m) {
        const size_t a2m = align_up(size, 2ull << 20);
        void * p = mmap(nullptr, a2m, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_2MB, -1, 0);
        if (p != MAP_FAILED) {
            out.ptr = p;
            out.alloc_bytes = a2m;
            out.page_bytes = 2ull << 20;
            out.is_hugetlb = true;
            return out;
        }
    }
#else
    (void) try_2m;
#endif
#endif
    const size_t a4k = align_up(size, 4096);
    void * p = mmap(nullptr, a4k, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p != MAP_FAILED) {
        out.ptr = p;
        out.alloc_bytes = a4k;
        out.page_bytes = 4096;
#ifdef MADV_HUGEPAGE
        if (mode != hugepage_mode_t::OFF && madvise(p, a4k, MADV_HUGEPAGE) == 0) {
            out.is_thp = true;
        }
#endif
    }
    return out;
#endif
}

inline void mem_free_huge(huge_alloc_t & a) {
    if (!a.ptr) { return; }
#ifdef _WIN32
    VirtualFree(a.ptr, 0, MEM_RELEASE);
#else
    munmap(a.ptr, a.alloc_bytes);
#endif
    a = huge_alloc_t{};
}

inline void * mem_reserve(size_t size) {
#ifdef _WIN32
    return VirtualAlloc(nullptr, size, MEM_RESERVE, PAGE_READWRITE);
#else
    void * p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p != MAP_FAILED && large_pages_on()) {
#ifdef MADV_HUGEPAGE
        madvise(p, size, MADV_HUGEPAGE);         // a hint: the kernel may refuse (THP "never"); the start line names the THP mode
#endif
    }
    return p == MAP_FAILED ? nullptr : p;
#endif
}
// the start line for MOE_CACHE_LARGE_PAGES=1 / NJAE_HUGEPAGES=... (empty when off)
inline std::string large_pages_line() {
    bool bad = false;
    const char * raw_hp = njae_getenv("NJAE_HUGEPAGES");
    const hugepage_mode_t parsed = parse_hugepage_mode(raw_hp, mcenv::env_flag("MOE_CACHE_LARGE_PAGES", false), &bad);
    if (!large_pages_on()) {
        if (bad && raw_hp) {
            return std::string("njae: unrecognized NJAE_HUGEPAGES='") + raw_hp + "' (valid: off|thp|2m|1g|auto); hugepages off";
        }
        return parsed != hugepage_mode_t::OFF
                   ? "njae: large pages (NJAE_LARGE_PAGES / NJAE_HUGEPAGES) not used: NJAE_GUARD protects parts of pages, which splits huge pages"
                   : std::string();
    }
#ifdef _WIN32
    return std::string("njae: large pages (NJAE_HUGEPAGES=") + hugepage_mode_name(hugepage_mode()) +
           ") not used on Windows evicting expert cache (per-expert decommit requires 4 KiB pages)";
#else
    std::string thp = "not reported";
    if (FILE * f = fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r")) {
        char b[128] = {};
        if (fgets(b, sizeof b, f)) { thp = b; }
        fclose(f);
        while (!thp.empty() && (thp.back() == '\n' || thp.back() == ' ')) { thp.pop_back(); }
    }
    const size_t f2m = read_linux_free_hugepages(2048);
    const size_t f1g = read_linux_free_hugepages(1048576);
    return std::string("njae: large pages on (mode=") + hugepage_mode_name(hugepage_mode()) +
           ", opt-in): expert cache uses MADV_HUGEPAGE (THP) whatever the mode; 2m / 1g hugetlbfs pages are not used yet (THP: " + thp +
           (thp.find("[never]") != std::string::npos ? "; with [never] kernel gives no THP" : "") +
           "; host hugetlbfs free: " + std::to_string(f1g) + "x1GiB, " + std::to_string(f2m) + "x2MiB)";
#endif
}
inline void mem_release(void * p, size_t size) {
#ifdef _WIN32
    (void) size;
    VirtualFree(p, 0, MEM_RELEASE);
#else
    munmap(p, size);
#endif
}
// MOE_CACHE_GUARD=1 (tests only): evicted pages become PROT_NONE, so a read the plugin did not intercept crashes instead of seeing zeros.
// Each protected range is its own mapping, so keep it to small models (vm.max_map_count, default 65530). Windows decommit already faults.
inline bool mem_guard() {
    static const bool on = mcenv::env_on("MOE_CACHE_GUARD");       // TRAPS-D: off / false / no are off too (only "0" was)
    return on;
}
// p and size are rounded outwards to whole pages; committing an already committed page keeps its content.
// Returns false when Windows refuses the commit (ERROR_COMMITMENT_LIMIT 1455: RAM + page file are full); the pages are then NOT usable and must
// not be written (a read into them fails with 998, a memcpy faults). The error code is in commit_error(). A range that runs past the end of its
// reservation (error 487, e.g. the extra page after the last expert of a buffer) is clamped to the reservation; that part counts as success.
inline unsigned long & commit_error() {
    static thread_local unsigned long e = 0;
    return e;
}
inline bool mem_commit(void * p, size_t size) {
#ifdef _WIN32
    const uintptr_t a = (uintptr_t) p / 4096 * 4096, b = ((uintptr_t) p + size + 4095) / 4096 * 4096;
    if (VirtualAlloc((void *) a, b - a, MEM_COMMIT, PAGE_READWRITE)) {
        return true;
    }
    DWORD err = GetLastError();
    if (err == ERROR_INVALID_ADDRESS) {
        // one call fails as a whole when the range leaves its reservation (Windows CI, RESULTS 50): commit up to the reservation's end
        MEMORY_BASIC_INFORMATION mi;
        if (VirtualQuery((void *) a, &mi, sizeof(mi)) && mi.State != MEM_FREE) {
            void * const base = mi.AllocationBase;
            uintptr_t end = a;
            while (end < b && VirtualQuery((void *) end, &mi, sizeof(mi)) && mi.State != MEM_FREE && mi.AllocationBase == base) {
                end = (uintptr_t) mi.BaseAddress + mi.RegionSize;
            }
            end = std::min(end, b);
            if (end > a && VirtualAlloc((void *) a, end - a, MEM_COMMIT, PAGE_READWRITE)) {
                return true;
            }
            err = GetLastError();
        }
    }
    commit_error() = err;
    return false;
#else
    if (mem_guard()) {
        const uintptr_t a = (uintptr_t) p / 4096 * 4096, b = ((uintptr_t) p + size + 4095) / 4096 * 4096;
        mprotect((void *) a, b - a, PROT_READ | PROT_WRITE);
    }
    mcram::lock_range(p, size);      // MOE_CACHE_RAM_LOCK=1 (CACHE-153): keep these pages out of swap; false and ignored when off or refused
    return true;
#endif
}
// p and size must be page aligned
inline void mem_decommit(void * p, size_t size) {
#ifdef _WIN32
    VirtualFree(p, size, MEM_DECOMMIT);
#else
    mcram::unlock_range(p, size);    // locked pages cannot be given back with MADV_DONTNEED
    madvise(p, size, MADV_DONTNEED);
    if (mem_guard()) {
        mprotect(p, size, PROT_NONE);
    }
#endif
}
// Maps the file range [off, off + size) over p (copy-on-write, the way llama.cpp's own mmap loading sees the weights): the pages come from the
// system's file cache, which the system can reclaim. p and off must be page aligned and equal modulo the page size. Linux only; false elsewhere.
inline bool mem_map_file(void * p, size_t size, const file_t & f, uint64_t off) {
#if defined(__linux__)
    void * r = mmap(p, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_FIXED, f.fd, (off_t) off);
    if (r == MAP_FAILED) {
        // a failed MAP_FIXED may already have unmapped the range (ENOMEM from vm.max_map_count): put the reservation back, or a later
        // allocation could land inside our buffer and the next expert read would write over it
        void * back = mmap(p, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0);
#ifdef MADV_HUGEPAGE
        if (back != MAP_FAILED && large_pages_on()) { madvise(p, size, MADV_HUGEPAGE); }     // critic cda1cb92: the restored range keeps the hint
#endif
        if (back == MAP_FAILED) {
            // the reservation is gone; nothing below this point is safe to continue with (silent buffer overlap = wrong tokens)
            fprintf(stderr, "njae: FATAL: file mmap failed and the reservation at %p (%zu bytes) could not be restored; stopping, because going on would let two buffers overlap (wrong tokens). Cause: the system refused the mapping (vm.max_map_count or out of memory). Free memory or raise vm.max_map_count, then start again; --stock runs without the plugin\n", p, size);
            abort();
        }
        return false;
    }
    madvise(p, size, MADV_WILLNEED);
    return true;
#else
    (void) p; (void) size; (void) f; (void) off;
    return false;
#endif
}
// ---- Windows file-view cache (idea I47) ----
// The whole model file mapped read-only. Its pages are file-backed, so keeping them in RAM costs no commit (RAM + page file), unlike private
// memory; Vulkan's GPU allocations are charged to commit too, which squeezed the private cache to 8-11 GiB on the PC (RESULTS 59). PC test
// 2026-10-27: 15 GB of model-file pages held by a hard working-set minimum, system commit +0 (VirtualLock: +15 GB). Every address always shows
// the file's bytes: a page that is not in RAM is read again on access, never garbage. Linux: not used (nullptr).
inline void file_view_unmap(const char * p, size_t size) {
#ifdef _WIN32
    (void) size;
    UnmapViewOfFile(p);
#else
    munmap((void *) p, size);
#endif
}

#ifdef __linux__
// A file that is cut short, replaced in place or on a network share that drops, while it is mapped, kills the process with SIGBUS at the first page past
// the new end and no message (audit A1-04). llama.cpp's own loader already refuses a file that is short at load time. This handler only says what
// probably happened, then lets the default action run (SA_RESETHAND: the faulting instruction runs again and the process dies as before, core dump
// included). Not installed when something else (a debugger helper, a sanitizer) already handles SIGBUS.
// A scoped guard (CACHE-685): file_view_load runs its page touches inside one, so a read error or a cut-short file on THAT path returns false instead of
// killing the server. Per thread; any SIGBUS outside a guard still prints the message below and dies.
inline sigjmp_buf *& sigbus_guard() {
    static thread_local sigjmp_buf * g = nullptr;
    return g;
}
inline void install_sigbus_message() {
    static bool done = false;
    if (done) {
        return;
    }
    done = true;
    struct sigaction old;
    if (sigaction(SIGBUS, nullptr, &old) != 0 || old.sa_handler != SIG_DFL) {
        return;
    }
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = [](int) {
        if (sigbus_guard()) {
            siglongjmp(*sigbus_guard(), 1);        // guarded: back to the sigsetjmp in file_view_load
        }
        static const char msg[] = "njae: bus error while reading the model file: the file was probably cut short, replaced or deleted while the server "
                                  "was running, or the disk / network share holding it dropped. Check the file and start again.\n";
        const ssize_t r = write(2, msg, sizeof(msg) - 1);       // async-signal-safe
        (void) r;
        signal(SIGBUS, SIG_DFL);                                // the faulting instruction runs again and the process dies as before (core dump included)
    };
    sa.sa_flags = SA_NODEFER;
    sigaction(SIGBUS, &sa, nullptr);
}
#endif
// WINDOWS-672 (an A/B switch, default off): the read-ahead hint the file view's file handle is opened with. 0 = none: FILE_ATTRIBUTE_NORMAL only, exactly as
// before (the default); 1 = FILE_FLAG_SEQUENTIAL_SCAN; 2 = FILE_FLAG_RANDOM_ACCESS. MOE_CACHE_WIN_OPEN_HINT=sequential|random; anything else is off. The flag
// changes the cache manager's read-ahead for the file object behind the section, not the bytes read. Written without Windows headers so Linux can test it.
inline int file_open_hint(const char * v) {
    if (v && strcmp(v, "sequential") == 0) {
        return 1;
    }
    if (v && strcmp(v, "random") == 0) {
        return 2;
    }
    return 0;
}
inline unsigned file_view_open_flags(int hint) {
    return 0x00000080u /* FILE_ATTRIBUTE_NORMAL */ | (hint == 1 ? 0x08000000u /* FILE_FLAG_SEQUENTIAL_SCAN */ : hint == 2 ? 0x10000000u /* FILE_FLAG_RANDOM_ACCESS */ : 0u);
}
inline const char * file_view_map(const char * path, size_t * size) {
#ifdef _WIN32
    static const int hint = [] {
        const int h = file_open_hint(njae_getenv("MOE_CACHE_WIN_OPEN_HINT"));
        if (h) {
            fprintf(stderr, "njae: NJAE_WIN_OPEN_HINT=%s: the model file view is opened with FILE_FLAG_%s (A/B switch)\n", h == 1 ? "sequential" : "random", h == 1 ? "SEQUENTIAL_SCAN" : "RANDOM_ACCESS");
        }
        return h;
    }();
    HANDLE f = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, file_view_open_flags(hint), nullptr);
    if (f == INVALID_HANDLE_VALUE) {
        return nullptr;
    }
    LARGE_INTEGER sz;
    HANDLE m = GetFileSizeEx(f, &sz) ? CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
    CloseHandle(f);        // the mapping keeps the file open
    if (!m) {
        return nullptr;
    }
    void * v = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(m);        // the view keeps the mapping
    if (v) {
        *size = (size_t) sz.QuadPart;
    }
    return (const char *) v;
#elif defined(__linux__)
    // Linux (the default; MOE_CACHE_LINUX_VIEW=0 turns it off): a shared read-only mapping. Not MADV_RANDOM: since Linux 6.3 reclaim ignores the accessed
    // bits of VM_RAND_READ mappings (vma_has_recency), so the resident experts looked unused and were reclaimed at the cgroup limit (laptop
    // 2026-10-27, Qwen3.6 at 10 GB: 2.97 M major faults during compute, 3.4-4.0 vs 11.5 tok/s)
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return nullptr;
    }
    struct stat st;
    void * v = fstat(fd, &st) == 0 && st.st_size > 0 ? mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
    close(fd);             // the mapping keeps the file open
    if (v == MAP_FAILED) {
        return nullptr;
    }
    if (mcenv::env_on("MOE_CACHE_LINUX_VIEW_RANDOM")) {      // TRAPS-D: =0 used to turn it on
        madvise(v, (size_t) st.st_size, MADV_RANDOM);      // A/B only: the first prototype's setting
    }
    install_sigbus_message();
    *size = (size_t) st.st_size;
    return (const char *) v;
#else
    (void) path; (void) size;
    return nullptr;
#endif
}
// LAUNCHER-1396: only ask the system to read [p, p + n) of a file view into the file cache (no copy, no touch, no working set, no wait): Windows
// PrefetchVirtualMemory, Linux MADV_WILLNEED. A hint: failure is ignored, the pages are read on first use as before. Safe from any thread.
// Windows: PrefetchVirtualMemory is looked up (GetModuleHandleW + GetProcAddress, which can need the loader lock) by file_prefetch_init(), called once on the thread
// that starts the read-ahead, never in the worker: the worker only calls the resolved pointer, so it never waits for the loader lock and a join under the lock
// (explicit DLL unload) cannot deadlock on it.
#ifdef _WIN32
typedef BOOL (WINAPI * prefetch_virtual_fn)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
inline prefetch_virtual_fn file_prefetch_fn() {
    static const prefetch_virtual_fn f = (prefetch_virtual_fn) (void *) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory");
    return f;
}
#endif
inline void file_prefetch_init() {
#ifdef _WIN32
    (void) file_prefetch_fn();
#endif
}
inline void file_prefetch(const char * p, size_t n) {
    if (n == 0) {
        return;
    }
#ifdef _WIN32
    if (prefetch_virtual_fn prefetch = file_prefetch_fn()) {
        const uintptr_t a = (uintptr_t) p / 4096 * 4096;
        WIN32_MEMORY_RANGE_ENTRY r = { (void *) a, (size_t) ((uintptr_t) p + n - a) };
        prefetch(GetCurrentProcess(), 1, &r, 0);
    }
#elif defined(__linux__)
    static const uintptr_t pg = [] { const long v = sysconf(_SC_PAGESIZE); return (uintptr_t) (v > 0 ? v : 4096); }();   // madvise needs the system page size (Codex 0d29a820)
    const uintptr_t a = (uintptr_t) p / pg * pg, b = ((uintptr_t) p + n + pg - 1) / pg * pg;
    madvise((void *) a, b - a, MADV_WILLNEED);
#else
    (void) p;
#endif
}
#ifdef _WIN32
// the jump buffer of the file_view_load running on this thread (null: none), for its in-page-error handler
inline void **& inpage_guard_buf() {
    static thread_local void ** g = nullptr;
    return g;
}
#endif
// bring [p, p + n) of a file view into this process's working set: one large read-ahead (PrefetchVirtualMemory), then a touch per page.
// false: Linux could not read the pages (the file is cut short past this range, or a disk read error); the caller reports it. Windows: always true.
inline bool file_view_load(const char * p, size_t n) {
#ifdef _WIN32
    typedef BOOL (WINAPI * prefetch_fn)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static const prefetch_fn prefetch = (prefetch_fn) (void *) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory");
    if (n == 0) {
        return true;
    }
    if (prefetch) {
        WIN32_MEMORY_RANGE_ENTRY r = { (void *) p, n };
        prefetch(GetCurrentProcess(), 1, &r, 0);
    }
    // CACHE-685: a read error under the view (a disk or share that dropped) raises EXCEPTION_IN_PAGE_ERROR in the touching thread. Windows does not let a
    // mapped file be cut short, so this is the one way the touch fails. A vectored handler (mingw has no __try) jumps back here while the guard is set.
    static const PVOID veh = AddVectoredExceptionHandler(1, [](EXCEPTION_POINTERS * ep) -> LONG {
        if (inpage_guard_buf() && ep->ExceptionRecord->ExceptionCode == 0xC0000006u /* EXCEPTION_IN_PAGE_ERROR */) {
            __builtin_longjmp(inpage_guard_buf(), 1);
        }
        return EXCEPTION_CONTINUE_SEARCH;
    });
    (void) veh;
    void * jb[5];
    void ** const outer = inpage_guard_buf();
    if (__builtin_setjmp(jb) != 0) {
        inpage_guard_buf() = outer;
        return false;
    }
    inpage_guard_buf() = jb;
    volatile unsigned sum = 0;
    for (size_t o = (4096 - (uintptr_t) p % 4096) % 4096; o < n; o += 4096) {
#ifdef MOE_CACHE_TEST_INPAGE_ERROR      // CI only: the second page of a range raises the in-page error a dropped disk would
        if (o >= 4096) {
            RaiseException(0xC0000006u, 0, 0, nullptr);
        }
#endif
        sum = sum + (unsigned char) *(volatile const char *) (p + o);
    }
    sum = sum + (unsigned char) *(volatile const char *) p + (unsigned char) *(volatile const char *) (p + n - 1);
    inpage_guard_buf() = outer;
    return true;
#elif defined(__linux__)
    if (n == 0) {
        return true;
    }
    // one large read-ahead of the whole expert (MADV_WILLNEED), then map every page into this process (MADV_POPULATE_READ waits for the reads;
    // a touch per page where the kernel lacks it)
    const uintptr_t a = (uintptr_t) p / 4096 * 4096, b = ((uintptr_t) p + n + 4095) / 4096 * 4096;
    madvise((void *) a, b - a, MADV_WILLNEED);
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif
#ifndef MOE_CACHE_TEST_NO_POPULATE      // CI only: -DMOE_CACHE_TEST_NO_POPULATE tests the guarded touch below, which a kernel without MADV_POPULATE_READ takes
    if (madvise((void *) a, b - a, MADV_POPULATE_READ) == 0) {
        return true;
    }
    if (errno == EFAULT || errno == EIO) {
        return false;          // CACHE-685: past the end of a cut-short file, or a read error: touching the pages would be a SIGBUS
    }
#endif
    // the kernel lacks MADV_POPULATE_READ (EINVAL) or could not for another reason: a touch per page, inside a guard, so a SIGBUS is a failure, not a crash
    install_sigbus_message();
    sigjmp_buf jb;
    sigjmp_buf * const outer = sigbus_guard();
    if (sigsetjmp(jb, 1) != 0) {
        sigbus_guard() = outer;
        return false;
    }
    sigbus_guard() = &jb;
    unsigned sum = 0;
    for (uintptr_t o = a; o < b; o += 4096) {
        sum += (unsigned char) *(volatile const char *) o;
    }
    (void) sum;
    sigbus_guard() = outer;
    return true;
#else
    (void) p; (void) n;
    return true;
#endif
}
struct view_drop_stats_t { std::atomic<uint64_t> calls{0}, bytes{0}, failed{0}; };
inline view_drop_stats_t & view_drop_stats() { static view_drop_stats_t v; return v; }
// take whole pages of a file view out of the working set: they move to the standby list (still in RAM until the system needs the memory)
inline void file_view_drop(const void * p, size_t n) {
#ifdef _WIN32
    if (n) {
        VirtualUnlock((void *) p, n);      // on pages that are not locked this releases them from the working set (fails with ERROR_NOT_LOCKED: intended)
    }
#elif defined(__linux__)
    // Linux: unmap the pages from this process (they stay in the page cache, clean, first in line for reclaim: MADV_COLD moves them to the
    // inactive list before the unmap). MOE_CACHE_LINUX_VIEW_DROP=pageout drops them from the page cache at once instead
    if (n) {
        static const bool pageout = njae_getenv("MOE_CACHE_LINUX_VIEW_DROP") && strcmp(njae_getenv("MOE_CACHE_LINUX_VIEW_DROP"), "pageout") == 0;
        view_drop_stats().calls++;      // CACHE-972: counted, so a log says whether the page-out ever ran and whether the kernel took it
        view_drop_stats().bytes += n;
        if (madvise((void *) p, n, pageout ? MADV_PAGEOUT : MADV_COLD) != 0) {
            view_drop_stats().failed++;
        }
        madvise((void *) p, n, MADV_DONTNEED);
    }
#else
    (void) p; (void) n;
#endif
}
// true while the process is exiting and the system has already ended every other thread (Windows: DLL detach inside ExitProcess). Linux runs
// static destructors at exit while the threads are still alive, so there it is always false
inline bool process_exiting() {
#ifdef _WIN32
    typedef BOOLEAN (WINAPI * fn_t)(void);
    static const fn_t f = (fn_t) (void *) GetProcAddress(GetModuleHandleA("ntdll.dll"), "RtlDllShutdownInProgress");
    return f && f();
#else
    return false;
#endif
}
// PLUGIN-1416: keep this module loaded for the life of the process (Windows). An explicit FreeLibrary of the plugin would run the static state guard's
// destructor under the loader lock, where joining the reader, stats, save, idle and read-ahead threads can hang the unload when a thread needs the lock
// to exit. Pinned, FreeLibrary does nothing to the module (its reference count no longer unloads it); the process exit path (process_exiting, which
// leaves the threads to the system) is the only teardown. addr = any address inside the module. Returns true when the module is pinned. No-op on Linux.
inline bool pin_module(const void * addr) {
#ifdef _WIN32
    HMODULE h = nullptr;
    return GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN, (LPCSTR) addr, &h) != 0;
#else
    (void) addr;
    return false;
#endif
}
// idle release (N3): drop the hard working-set minimum and empty the working set; file-view pages move to the standby list (still in RAM).
// The same two calls as the PC measurement (the PC measurement script); no-op on Linux
inline void ws_release() {
#ifdef _WIN32
    SetProcessWorkingSetSizeEx(GetCurrentProcess(), (size_t) 200 << 20, (size_t) 1 << 30, QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE);
    SetProcessWorkingSetSizeEx(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1, 0);
#endif
}
// hard working-set minimum: the system does not trim this process below `bytes` (file-backed pages included). Returns false when refused
// (more than the system can guarantee); the error code is in commit_error().
inline bool ws_min_set(size_t bytes) {
#ifdef _WIN32
    const SIZE_T mx = bytes + ((size_t) 1 << 30);
    if (SetProcessWorkingSetSizeEx(GetCurrentProcess(), bytes, mx, QUOTA_LIMITS_HARDWS_MIN_ENABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE)) {
        return true;
    }
    commit_error() = GetLastError();
    return false;
#else
    (void) bytes;
    return true;
#endif
}
inline void * aligned_alloc_page(size_t size) {
#ifdef _WIN32
    return VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void * p = nullptr;
    return posix_memalign(&p, 4096, size) == 0 ? p : nullptr;
#endif
}
inline void aligned_free_page(void * p) {
#ifdef _WIN32
    if (p) { VirtualFree(p, 0, MEM_RELEASE); }
#else
    free(p);
#endif
}
inline unsigned long process_id() {
#ifdef _WIN32
    return (unsigned long) GetCurrentProcessId();
#else
    return (unsigned long) getpid();
#endif
}
#ifdef __linux__
// AUD-012: the pipes that carry SIGUSR1/SIGUSR2 to their threads. close-on-exec, so a child process (a tool the server starts) does not keep the write end
// open; and the exit wakes the reader with one byte instead of relying on the close alone (a still-open copy of the write end would keep the join waiting)
inline bool wake_pipe_create(int fds[2]) {
    return pipe2(fds, O_CLOEXEC) == 0;
}
inline void wake_pipe_finish(int fd) {
    const char c = 1;
    const ssize_t r = write(fd, &c, 1);
    (void) r;
    close(fd);
}
#endif
inline void sleep_ms(int ms) {
#ifdef _WIN32
    Sleep((DWORD) ms);
#else
    usleep((useconds_t) ms * 1000);
#endif
}

// ---- memory accounting ----
// Windows: bytes in the system file cache working set: file data read through the cache that Windows keeps mapped. It trims it to the standby
// list as soon as memory is needed, so it is as good as available, but GlobalMemoryStatusEx counts it as in use. 0 elsewhere or if unknown.
inline size_t file_cache_ws() {
#ifdef _WIN32
    struct {    // SYSTEM_FILECACHE_INFORMATION (NtQuerySystemInformation class 21)
        SIZE_T CurrentSize, PeakSize;
        ULONG  PageFaultCount;
        SIZE_T MinimumWorkingSet, MaximumWorkingSet, CurrentSizeIncludingTransitionInPages, PeakSizeIncludingTransitionInPages;
        ULONG  TransitionRePurposeCount, Flags;
    } info;
    typedef LONG (WINAPI * nqsi_t)(int, void *, ULONG, ULONG *);
    static const nqsi_t fn = (nqsi_t) (void *) GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQuerySystemInformation");   // no import: looked up
    memset(&info, 0, sizeof(info));
    if (fn && fn(21, &info, (ULONG) sizeof(info), nullptr) == 0) {
        return (size_t) info.CurrentSize;
    }
#endif
    return 0;
}
// set by the plugin when it reads the model through the Windows file cache (MOE_CACHE_WIN_BUFFERED): that cache is then counted as available,
// else a warm start found the model's cached pages "in use" and started with a smaller budget (PC, Qwen3.5-122B: 9.1 instead of 12 GiB)
inline bool & count_file_cache() {
    static bool on = false;
    return on;
}

// memory this process may use: Linux = smallest cgroup memory.max on the path, else MemAvailable; Windows = job limit, else available physical memory
inline size_t mem_limit() {
    size_t lim = (size_t) -1;
#ifdef _WIN32
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION ji;
    memset(&ji, 0, sizeof(ji));
    if (QueryInformationJobObject(nullptr, JobObjectExtendedLimitInformation, &ji, sizeof(ji), nullptr)) {
        if (ji.BasicLimitInformation.LimitFlags & JOB_OBJECT_LIMIT_JOB_MEMORY) { lim = std::min<size_t>(lim, ji.JobMemoryLimit); }
        if (ji.BasicLimitInformation.LimitFlags & JOB_OBJECT_LIMIT_PROCESS_MEMORY) { lim = std::min<size_t>(lim, ji.ProcessMemoryLimit); }
    }
    if (lim == (size_t) -1) {
        MEMORYSTATUSEX ms;
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) { lim = (size_t) ms.ullAvailPhys + (count_file_cache() ? file_cache_ws() : 0); }
    }
#else
    std::string path;
    if (FILE * f = fopen("/proc/self/cgroup", "r")) {
        char line[1024];
        while (fgets(line, sizeof(line), f)) {
            if (strncmp(line, "0::", 3) == 0) {
                path = line + 3;
                while (!path.empty() && (path.back() == '\n' || path.back() == '\r')) { path.pop_back(); }
            }
        }
        fclose(f);
    }
    std::string p = path;
    for (;;) {
        const std::string fn = "/sys/fs/cgroup" + p + "/memory.max";
        if (FILE * g = fopen(fn.c_str(), "r")) {
            char b[64] = { 0 };
            if (fgets(b, sizeof(b), g) && strncmp(b, "max", 3) != 0) {
                lim = std::min<size_t>(lim, (size_t) strtoull(b, nullptr, 10));
            }
            fclose(g);
        }
        if (p.empty() || p == "/") {
            break;
        }
        const size_t sl = p.rfind('/');
        p = sl == std::string::npos ? std::string() : p.substr(0, sl);
    }
    if (lim == (size_t) -1) {
        if (FILE * f = fopen("/proc/meminfo", "r")) {
            char line[256];
            while (fgets(line, sizeof(line), f)) {
                unsigned long long kb = 0;
                if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                    lim = (size_t) kb * 1024;
                }
            }
            fclose(f);
        }
    }
#endif
    return lim;
}

// physical RAM of the machine; 0 if unknown
inline size_t mem_total() {
    size_t r = 0;
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) { r = (size_t) ms.ullTotalPhys; }
#else
    if (FILE * f = fopen("/proc/meminfo", "r")) {
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0;
            if (sscanf(line, "MemTotal: %llu kB", &kb) == 1) { r = (size_t) kb * 1024; }
        }
        fclose(f);
    }
#endif
    return r;
}

// memory the system could still give out right now (Linux MemAvailable, Windows available physical memory); 0 if unknown
inline size_t mem_available() {
    size_t r = 0;
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) { r = (size_t) ms.ullAvailPhys + (count_file_cache() ? file_cache_ws() : 0); }
#else
    if (FILE * f = fopen("/proc/meminfo", "r")) {
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0;
            if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) { r = (size_t) kb * 1024; }
        }
        fclose(f);
    }
#endif
    return r;
}

// private memory of this process in RAM (Linux RssAnon; Windows the private working set).
// Windows used PrivateUsage (commit charge) before: with GPU layers llama-server's commit stays ~15 GB even when its working set is empty and
// the system has the RAM free (AMD driver allocations are charged, not resident; PC, Flash-Next, 12 GPU expert layers), so the cache was
// shrunk from 18.4 to 6.5 GiB for memory that was not in use. The commit limit is watched separately (commit_available()).
inline size_t rss_private() {
    size_t r = 0;
#ifdef _WIN32
    struct {    // PROCESS_MEMORY_COUNTERS_EX2 (Windows 10 1809+; older systems reject its size and the counters below are used)
        DWORD  cb, PageFaultCount;
        SIZE_T PeakWorkingSetSize, WorkingSetSize, QuotaPeakPagedPoolUsage, QuotaPagedPoolUsage, QuotaPeakNonPagedPoolUsage, QuotaNonPagedPoolUsage,
               PagefileUsage, PeakPagefileUsage, PrivateUsage, PrivateWorkingSetSize;
        ULONG64 SharedCommitUsage;
    } ex2;
    memset(&ex2, 0, sizeof(ex2));
    ex2.cb = sizeof(ex2);
    if (GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *) &ex2, sizeof(ex2)) && ex2.PrivateWorkingSetSize > 0) {
        return (size_t) ex2.PrivateWorkingSetSize;
    }
    PROCESS_MEMORY_COUNTERS_EX pmc;
    memset(&pmc, 0, sizeof(pmc));
    if (GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *) &pmc, sizeof(pmc))) {
        r = (size_t) pmc.PrivateUsage;
        if (r == 0) {
            r = (size_t) std::max<SIZE_T>(pmc.PagefileUsage, pmc.WorkingSetSize);   // some environments (Wine) leave PrivateUsage empty
        }
    }
#else
    if (FILE * f = fopen("/proc/self/status", "r")) {
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0;
            if (sscanf(line, "RssAnon: %llu kB", &kb) == 1) {
                r = (size_t) kb * 1024;
                break;
            }
        }
        fclose(f);
    }
#endif
    return r;
}

// RAM-LIVE logging: what the process holds in RAM, split: total working set (Linux VmRSS), its private part (RssAnon / PrivateWorkingSetSize) and the mapped-file part
// (Linux RssFile + RssShmem; Windows: total minus private). All 0 when unknown. Only for the status line: no decision reads it.
struct proc_mem_t { size_t total = 0, priv = 0, mapped = 0; };
inline proc_mem_t proc_mem() {
    proc_mem_t m;
#ifdef _WIN32
    struct {
        DWORD  cb, PageFaultCount;
        SIZE_T PeakWorkingSetSize, WorkingSetSize, QuotaPeakPagedPoolUsage, QuotaPagedPoolUsage, QuotaPeakNonPagedPoolUsage, QuotaNonPagedPoolUsage,
               PagefileUsage, PeakPagefileUsage, PrivateUsage, PrivateWorkingSetSize;
        ULONG64 SharedCommitUsage;
    } ex2;
    memset(&ex2, 0, sizeof(ex2));
    ex2.cb = sizeof(ex2);
    if (GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *) &ex2, sizeof(ex2))) {
        m.total = (size_t) ex2.WorkingSetSize;
        m.priv = (size_t) ex2.PrivateWorkingSetSize;
        m.mapped = m.total > m.priv ? m.total - m.priv : 0;
    }
#else
    if (FILE * f = fopen("/proc/self/status", "r")) {
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0;
            if (sscanf(line, "VmRSS: %llu kB", &kb) == 1) { m.total = (size_t) kb * 1024; }
            else if (sscanf(line, "RssAnon: %llu kB", &kb) == 1) { m.priv = (size_t) kb * 1024; }
            else if (sscanf(line, "RssFile: %llu kB", &kb) == 1 || sscanf(line, "RssShmem: %llu kB", &kb) == 1) { m.mapped += (size_t) kb * 1024; }
        }
        fclose(f);
    }
#endif
    return m;
}

// Windows: take the pages of this process's views of the given files out of its working set (VirtualUnlock on a range that is not locked does
// exactly that; the pages stay in the standby list, so a later touch is a soft fault). Only views mapped from these files are touched, never private
// memory. Returns the working-set bytes released; *views = how many mapped views matched. Elsewhere: 0.
// Why (I37, PC 2026-10-27): llama.cpp's Windows loader reads the GPU tensors through its mapping of the model file and never unmaps those pages,
// so ~13 GB of model file stayed in llama-server's working set (counted as in use) after loading; the plugin's cache then got that much less.
inline size_t trim_file_pages(const std::vector<std::string> & paths, size_t * views, const std::vector<const char *> & keep = {}) {
    (void) keep;
    *views = 0;
#ifdef _WIN32
    for (const std::string & a : command_line()) {
        if (a == "--mlock") {
            return 0;          // VirtualUnlock would also undo the locking the user asked for
        }
    }
    std::vector<std::wstring> names;
    for (const std::string & p : paths) {
        std::wstring w = widen(p.c_str());
        const size_t sl = w.find_last_of(L"\\/");
        w = sl == std::wstring::npos ? w : w.substr(sl + 1);
        for (auto & ch : w) { ch = (wchar_t) towlower(ch); }
        names.push_back(w);
    }
    PROCESS_MEMORY_COUNTERS pmc;
    memset(&pmc, 0, sizeof(pmc));
    GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc));
    const size_t ws0 = (size_t) pmc.WorkingSetSize;
    MEMORY_BASIC_INFORMATION mbi;
    const char * q = nullptr;
    while (VirtualQuery(q, &mbi, sizeof(mbi)) == sizeof(mbi)) {
        if (mbi.State == MEM_COMMIT && mbi.Type == MEM_MAPPED) {
            wchar_t fn[2048];
            const DWORD n = GetMappedFileNameW(GetCurrentProcess(), mbi.BaseAddress, fn, 2048);
            if (n > 0 && n < 2048) {
                std::wstring f(fn, n);
                const size_t sl = f.find_last_of(L"\\/");
                f = sl == std::wstring::npos ? f : f.substr(sl + 1);
                for (auto & ch : f) { ch = (wchar_t) towlower(ch); }
                const bool own = std::find(keep.begin(), keep.end(), (const char *) mbi.AllocationBase) != keep.end();   // the file-view cache
                if (!own && std::find(names.begin(), names.end(), f) != names.end()) {
                    VirtualUnlock(mbi.BaseAddress, mbi.RegionSize);   // fails with ERROR_NOT_LOCKED, and releases the pages: intended
                    (*views)++;
                }
            }
        }
        const char * next = (const char *) mbi.BaseAddress + mbi.RegionSize;
        if (next <= q) {
            break;
        }
        q = next;
    }
    memset(&pmc, 0, sizeof(pmc));
    GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc));
    return ws0 > (size_t) pmc.WorkingSetSize ? ws0 - (size_t) pmc.WorkingSetSize : 0;
#else
    (void) paths;
    return 0;
#endif
}

// commit the system can still give out (Windows: commit limit minus commit charge, ullAvailPageFile); SIZE_MAX elsewhere (Linux overcommits)
inline size_t commit_available() {
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return (size_t) ms.ullAvailPageFile;
    }
#endif
    return SIZE_MAX;
}

// commit the cache must leave free for everything else (llama.cpp's later allocations such as an MTP draft context, other programs): max(2 GiB,
// 8 % of the commit limit). PC 2026-10-27: GLM + MTP with a 14 GB page file took the whole system to zero commit ("the paging file is too
// small" in an unrelated PowerShell) while the plugin itself never saw a refused commit. 0 elsewhere (Linux overcommits).
inline size_t commit_keep() {
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return std::max<size_t>((size_t) 2 << 30, (size_t) (ms.ullTotalPageFile / 100 * 8));
    }
    return (size_t) 2 << 30;
#else
    return 0;
#endif
}

// ---- small file helpers (UTF-8 paths) ----
inline void make_dir(const char * path) {
#ifdef _WIN32
    _wmkdir(widen(path).c_str());
#else
    mkdir(path, 0700);
#endif
}
// rename tmp over dst (replaces an existing file on both systems); false (with a message) if it could not
inline bool replace_file(const char * tmp, const char * dst) {
#ifdef _WIN32
    if (!MoveFileExW(widen(tmp).c_str(), widen(dst).c_str(), MOVEFILE_REPLACE_EXISTING)) {     // e.g. a virus scanner holding dst open
        fprintf(stderr, "njae: cannot replace %s (Windows error %lu); the new data is in %s\n", dst, (unsigned long) GetLastError(), tmp);
        return false;
    }
#else
    if (rename(tmp, dst) != 0) {
        fprintf(stderr, "njae: cannot replace %s (%s); the new data is in %s\n", dst, strerror(errno), tmp);
        return false;
    }
#endif
    return true;
}
inline void remove_file(const char * path) {
#ifdef _WIN32
    _wremove(widen(path).c_str());
#else
    std::remove(path);
#endif
}

}  // namespace plat
