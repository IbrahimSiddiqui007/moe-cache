// ENGINE-1873 P8 (MOE_CACHE_L3_CAT=1, opt-in, default off; Linux with resctrl, needs root): L3 cache allocation (Intel CAT / AMD L3 QoS).
// Two resctrl groups per executor pool: the executor threads get a fixed share of the L3 ways (MOE_CACHE_L3_CAT_FRAC, default 0.80, the high ways),
// every other thread of this process the rest (the low ways), so llama.cpp's own streams (attention, KV, activations) cannot push the hot experts
// out of L3. The root group (every other process on the machine) is NOT changed: it keeps all ways, so the share only holds against this
// process's own threads (review F30: stated in the start line). Each L3 domain (one per CCD) gets the same masks.
// Pure part (tested in tests/resctrl_test.cpp): mask parsing, way split, schemata lines, group names. Thin OS part: cat_t::setup / join_exec /
// cleanup, which take the resctrl root as an argument so the test can run them on a fake tree. Groups carry the pid; a start removes the
// groups of dead pids (a crash leaves them behind). Placement only: nothing here touches the arithmetic.
#pragma once

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__linux__)
#  include <dirent.h>
#  include <fcntl.h>
#  include <signal.h>
#  include <sys/stat.h>
#  include <sys/syscall.h>
#  include <sys/types.h>
#  include <unistd.h>
#endif

namespace mcresctrl {

// info/L3/cbm_mask ("fff" / "ffff\n"): the number of ways, -1 when it is not one run of ones from bit 0
inline int cbm_bits(const std::string & hex) {
    uint64_t v = 0;
    int digits = 0;
    for (char c : hex) {
        int d;
        if (c >= '0' && c <= '9') { d = c - '0'; }
        else if (c >= 'a' && c <= 'f') { d = c - 'a' + 10; }
        else if (c >= 'A' && c <= 'F') { d = c - 'A' + 10; }
        else if (c == '\n' || c == ' ' || c == '\r') { continue; }
        else { return -1; }
        if (++digits > 16) { return -1; }
        v = (v << 4) | (uint64_t) d;
    }
    if (v == 0 || (v & (v + 1)) != 0) { return -1; }      // not 2^n - 1
    int n = 0;
    while (v) { n++; v >>= 1; }
    return n;
}

// the L3 domain ids of a schemata file ("    L3:0=ffff;1=ffff\n MB:0=100"): only the "L3:" line (L3CODE / L3DATA = CDP mode: not handled, empty)
inline std::vector<int> l3_domains(const std::string & schemata) {
    std::vector<int> ids;
    size_t pos = 0;
    while (pos < schemata.size()) {
        size_t end = schemata.find('\n', pos);
        if (end == std::string::npos) { end = schemata.size(); }
        std::string line = schemata.substr(pos, end - pos);
        pos = end + 1;
        const size_t b = line.find_first_not_of(" \t");
        if (b == std::string::npos) { continue; }
        line = line.substr(b);
        if (line.compare(0, 3, "L3:") != 0) { continue; }
        size_t p = 3;
        while (p < line.size()) {
            size_t q = line.find(';', p);
            if (q == std::string::npos) { q = line.size(); }
            const std::string item = line.substr(p, q - p);
            const size_t eq = item.find('=');
            if (eq == std::string::npos || eq == 0) { return {}; }
            char * e = nullptr;
            const long id = strtol(item.c_str(), &e, 10);
            if (e != item.c_str() + eq || id < 0) { return {}; }
            ids.push_back((int) id);
            p = q + 1;
        }
        break;
    }
    return ids;
}

struct split_t {
    uint64_t exec = 0, rest = 0;
    int exec_bits = 0, rest_bits = 0;
};

// the executor gets round(frac x ways) of the high ways, the rest the low ways; both at least min_bits; contiguous and apart (Intel CAT needs
// contiguous masks). false when the cache has fewer than 2 x min_bits ways.
inline bool split_ways(int nbits, double frac, int min_bits, split_t & out) {
    if (min_bits < 1) { min_bits = 1; }
    if (nbits < 2 * min_bits || nbits > 64) { return false; }
    int e = (int) std::lround(frac * nbits);
    if (e < min_bits) { e = min_bits; }
    if (e > nbits - min_bits) { e = nbits - min_bits; }
    const int r = nbits - e;
    auto ones = [](int k) { return k >= 64 ? ~(uint64_t) 0 : (((uint64_t) 1 << k) - 1); };
    out.exec_bits = e;
    out.rest_bits = r;
    out.rest = ones(r);
    out.exec = ones(e) << r;
    return true;
}

inline std::string schemata_line(const std::vector<int> & domains, uint64_t mask) {
    std::string s = "L3:";
    char buf[48];
    for (size_t i = 0; i < domains.size(); i++) {
        snprintf(buf, sizeof buf, "%s%d=%llx", i ? ";" : "", domains[i], (unsigned long long) mask);
        s += buf;
    }
    return s + "\n";
}

inline const char * prefix() { return "moecache_"; }

// "moecache_<pid namespace>_<pid>_<n>_exec" / "_rest" (critic cda1cb92: a pid is only meaningful inside its pid namespace; a container's
// server must never remove a live group of a server in another namespace, so stale removal matches the namespace first)
inline std::string group_name(unsigned long ns, long pid, int n, bool exec) {
    return std::string(prefix()) + std::to_string(ns) + "_" + std::to_string(pid) + "_" + std::to_string(n) + (exec ? "_exec" : "_rest");
}

// the namespace and pid in a group name of ours; false for any other name
inline bool group_owner(const std::string & name, unsigned long & ns, long & pid) {
    const size_t pl = strlen(prefix());
    if (name.compare(0, pl, prefix()) != 0) { return false; }
    const char * s = name.c_str() + pl;
    char * e = nullptr;
    const unsigned long n = strtoul(s, &e, 10);
    if (e == s || *e != '_') { return false; }
    s = e + 1;
    const long p = strtol(s, &e, 10);
    if (e == s || *e != '_' || p <= 0) { return false; }
    ns = n;
    pid = p;
    return true;
}

// the inode of "pid:[4026531836]" (readlink of /proc/self/ns/pid); 0 = unknown
inline unsigned long parse_ns(const std::string & link) {
    const size_t a = link.find('['), b = link.find(']');
    if (link.compare(0, 4, "pid:") != 0 || a == std::string::npos || b == std::string::npos || b <= a + 1) { return 0; }
    return strtoul(link.substr(a + 1, b - a - 1).c_str(), nullptr, 10);
}

// MOE_CACHE_L3_CAT_FRAC: 0.10 .. 0.90, default 0.80; *bad = a value that is not a number
inline double cat_frac(const char * v, bool * bad) {
    if (bad) { *bad = false; }
    if (!v || !*v) { return 0.80; }
    char * e = nullptr;
    const double f = strtod(v, &e);
    if (e == v || *e || !std::isfinite(f)) {
        if (bad) { *bad = true; }
        return 0.80;
    }
    return f < 0.10 ? 0.10 : f > 0.90 ? 0.90 : f;
}

#if defined(__linux__)
inline bool read_file(const std::string & path, std::string & out) {
    FILE * f = fopen(path.c_str(), "r");
    if (!f) { return false; }
    char buf[4096];
    out.clear();
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) { out.append(buf, n); }
    fclose(f);
    return true;
}

// one write() per call, as resctrl wants (a tid or a schemata line); errno kept on failure
inline bool write_file(const std::string & path, const std::string & s) {
    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) { return false; }
    const ssize_t w = write(fd, s.data(), s.size());
    const int err = errno;
    close(fd);
    errno = err;
    return w == (ssize_t) s.size();
}
#endif

struct cat_t {
    bool on = false;
    std::string exec_dir, rest_dir;
    split_t split;

    cat_t() = default;
    cat_t(const cat_t &) = delete;
    cat_t & operator=(const cat_t &) = delete;

    // the start line ("on (...)" / "not used: ..."); on success every thread of this process is in the rest group and join_exec() moves a thread
    // to the executor group
    std::string setup(const std::string & root, double frac, int n) {
#if defined(__linux__)
        std::string mask, sch;
        if (!read_file(root + "/info/L3/cbm_mask", mask)) {
            return "not used: " + root + " is not mounted or has no L3 allocation (mount -t resctrl resctrl /sys/fs/resctrl, as root)";
        }
        const int nbits = cbm_bits(mask);
        std::string mb;
        const int min_bits = read_file(root + "/info/L3/min_cbm_bits", mb) ? atoi(mb.c_str()) : 1;
        if (nbits < 0) { return "not used: " + root + "/info/L3/cbm_mask is not a mask (\"" + mask.substr(0, 20) + "\")"; }
        if (!read_file(root + "/schemata", sch)) { return "not used: " + root + "/schemata cannot be read"; }
        const std::vector<int> dom = l3_domains(sch);
        if (dom.empty()) { return "not used: no \"L3:\" line in " + root + "/schemata (code / data split mode is not handled)"; }
        if (!split_ways(nbits, frac, min_bits, split)) { return "not used: the L3 has only " + std::to_string(nbits) + " ways"; }
        const unsigned long ns = own_ns();
        remove_stale(root, ns);
        const long pid = (long) getpid();
        exec_dir = root + "/" + group_name(ns, pid, n, true);
        rest_dir = root + "/" + group_name(ns, pid, n, false);
        for (const std::string * d : { &exec_dir, &rest_dir }) {
            if (mkdir(d->c_str(), 0755) != 0) {
                const int err = errno;
                cleanup();
                return std::string("not used: cannot make a resctrl group (") + strerror(err) + (err == EACCES || err == EPERM ? "; needs root" :
                       err == ENOSPC ? "; no free class of service" : "") + ")";
            }
        }
        if (!write_file(exec_dir + "/schemata", schemata_line(dom, split.exec)) || !write_file(rest_dir + "/schemata", schemata_line(dom, split.rest))) {
            const int err = errno;
            cleanup();
            return std::string("not used: the kernel refused the way masks (") + strerror(err) + ")";
        }
        int moved = 0, failed = 0;
        if (DIR * d = opendir("/proc/self/task")) {
            while (const dirent * e = readdir(d)) {
                if (e->d_name[0] < '1' || e->d_name[0] > '9') { continue; }
                (write_file(rest_dir + "/tasks", std::string(e->d_name) + "\n") ? moved : failed)++;
            }
            closedir(d);
        }
        if (moved == 0) {
            cleanup();
            return "not used: this process's threads could not be put in a resctrl group";
        }
        on = true;
        char buf[480];
        snprintf(buf, sizeof buf, "on (MOE_CACHE_L3_CAT=1, opt-in, not measured): executor threads %d of %d L3 ways, the other threads of this process "
                                  "%d (the calling thread too: it also runs llama.cpp's own work), in %zu L3 domain%s%s; other processes keep every way; MOE_CACHE_L3_CAT_FRAC changes the share",
                 split.exec_bits, nbits, split.rest_bits, dom.size(), dom.size() == 1 ? "" : "s", failed ? " (some threads could not be moved)" : "");
        return buf;
#else
        (void) root; (void) frac; (void) n;
        return "not used: Linux only (resctrl); Windows has no equivalent";
#endif
    }

    // the calling thread into the executor group
    bool join_exec() const {
#if defined(__linux__)
        return on && write_file(exec_dir + "/tasks", std::to_string((long) syscall(SYS_gettid)) + "\n");
#else
        return false;
#endif
    }

    // the groups go (their threads fall back to the root group)
    void cleanup() {
#if defined(__linux__)
        for (std::string * d : { &exec_dir, &rest_dir }) {
            if (!d->empty()) { rmdir(d->c_str()); }
            d->clear();
        }
#endif
        on = false;
    }

#if defined(__linux__)
    static unsigned long own_ns() {
        char b[64] = {};
        const ssize_t r = readlink("/proc/self/ns/pid", b, sizeof b - 1);
        return r > 0 ? parse_ns(std::string(b, (size_t) r)) : 0;
    }

    // groups of ours (same pid namespace, known) whose process is gone
    static int remove_stale(const std::string & root, unsigned long ns) {
        int n = 0;
        if (ns == 0) { return 0; }
        if (DIR * d = opendir(root.c_str())) {
            while (const dirent * e = readdir(d)) {
                unsigned long gns = 0;
                long pid = 0;
                if (group_owner(e->d_name, gns, pid) && gns == ns && kill((pid_t) pid, 0) != 0 && errno == ESRCH) {
                    n += rmdir((root + "/" + e->d_name).c_str()) == 0;
                }
            }
            closedir(d);
        }
        return n;
    }
#endif

    ~cat_t() { cleanup(); }
};

}  // namespace mcresctrl
