// moe-cache plugin part: overflow-safe size checks for the layer table of a pack file (.njaepack, or an older .moepack) (AUD-019). The numbers come from the file, so a damaged or
// hostile one must not wrap a 64-bit sum around into a value that passes. Plain C++, tested by tests/pack_check_test.cpp.
#pragma once
#include <atomic>
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <cstring>
#include <functional>

namespace mcpack {

// a * b <= limit, without overflow
inline bool product_le(uint64_t a, uint64_t b, uint64_t limit) {
    return a == 0 || b <= limit / a;
}

// the layer's block [base, base + stride * n_exp) lies inside a pack of pack_size bytes
inline bool layer_fits(uint64_t base, uint64_t stride, uint64_t n_exp, uint64_t pack_size) {
    return base <= pack_size && product_le(stride, n_exp, pack_size - base);
}

// a tensor's slice [in_off, in_off + nb2) lies inside one expert stride
inline bool slice_fits(uint64_t in_off, uint64_t nb2, uint64_t stride) {
    return in_off <= stride && nb2 <= stride - in_off;
}

// ---- payload hash (CACHE-695, opt-in) ----
// `moe_cache.py pack --hash` stores one CRC-32 per layer over the layer's payload bytes [base, base + stride * n_expert) of the pack: header bytes 28..31 = 1
// (HASH_FLAG) and bytes 12..15 of each layer record = that CRC. MOE_CACHE_PACK_VERIFY=1 makes the plugin re-read the payload once at load and compare.
constexpr uint32_t HASH_FLAG = 1;

// CRC-32 (zlib polynomial), continuing from `crc` (start with 0); the same value as zlib.crc32 and crc32_update in mc_common.inl
// slice-by-8: processes 8 bytes per step through 8 tables (T[0] = the plain byte-at-a-time table); the byte-by-byte loads below make it endian-independent
inline uint32_t crc32_bytes(uint32_t crc, const void * data, size_t n) {
    struct tables_t {
        uint32_t t[8][256];
        tables_t() {
            for (uint32_t i = 0; i < 256; i++) {
                uint32_t c = i;
                for (int k = 0; k < 8; k++) { c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1; }
                t[0][i] = c;
            }
            for (uint32_t i = 0; i < 256; i++) {
                for (int k = 1; k < 8; k++) { t[k][i] = (t[k - 1][i] >> 8) ^ t[0][t[k - 1][i] & 0xff]; }
            }
        }
    };
    static const tables_t tab;    // thread-safe: C++11 magic static, built exactly once
    uint32_t c = crc ^ 0xffffffffu;
    const unsigned char * p = (const unsigned char *) data;
    while (n >= 8) {
        uint32_t one  = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
        uint32_t two  = (uint32_t) p[4] | ((uint32_t) p[5] << 8) | ((uint32_t) p[6] << 16) | ((uint32_t) p[7] << 24);
        one ^= c;
        c = tab.t[7][one & 0xff] ^ tab.t[6][(one >> 8) & 0xff] ^ tab.t[5][(one >> 16) & 0xff] ^ tab.t[4][one >> 24] ^
            tab.t[3][two & 0xff] ^ tab.t[2][(two >> 8) & 0xff] ^ tab.t[1][(two >> 16) & 0xff] ^ tab.t[0][two >> 24];
        p += 8;
        n -= 8;
    }
    for (size_t i = 0; i < n; i++) { c = tab.t[0][(c ^ p[i]) & 0xff] ^ (c >> 8); }
    return c ^ 0xffffffffu;
}

// Check one layer's payload: `read(off, buf, n)` returns the bytes it could read at pack offset `off` (n_read < n = short or failed read).
// Returns true when the CRC-32 of [base, base + len) equals `want`; false with `why` filled otherwise.
inline bool payload_crc_ok(const std::function<size_t(uint64_t, void *, size_t)> & read, uint64_t base, uint64_t len, uint32_t want,
                           void * buf, size_t buf_size, std::string & why) {
    uint32_t crc = 0;
    uint64_t done = 0;
    while (done < len) {
        const size_t n = (size_t) (len - done < buf_size ? len - done : buf_size);
        if (read(base + done, buf, n) != n) {
            why = "cannot read the pack payload to check it";
            return false;
        }
        crc = crc32_bytes(crc, buf, n);
        done += n;
    }
    if (crc != want) {
        why = "payload bytes differ from the hash stored in the pack";
        return false;
    }
    return true;
}

// The whole MOE_CACHE_PACK_VERIFY=1 record loop (CACHE-695, TEST-1296): the plugin (src/mc_state_pack.inl) and tests/pack_verify_joint.cpp both call this one function,
// so the joint test cannot drift from the plugin. `rec` = the layer table, 512 bytes per record: layer u32 at 0, n_expert u32 at 4, payload CRC-32 at 12,
// base u64 at 16, stride u64 at 24. Returns true when every layer's payload matches; false with the failing layer number in `layer_no` and `why`.
inline bool verify_records(const std::function<size_t(uint64_t, void *, size_t)> & read, const unsigned char * rec, uint32_t n_rec,
                           void * buf, size_t buf_size, uint32_t & layer_no, std::string & why) {
    for (uint32_t r = 0; r < n_rec; r++) {
        const unsigned char * b = rec + (size_t) r * 512;
        uint32_t n_exp, want;
        uint64_t base, stride;
        memcpy(&layer_no, b, 4); memcpy(&n_exp, b + 4, 4); memcpy(&want, b + 12, 4);
        memcpy(&base, b + 16, 8); memcpy(&stride, b + 24, 8);
        if (!payload_crc_ok(read, base, stride * (uint64_t) n_exp, want, buf, buf_size, why)) {
            return false;
        }
    }
    return true;
}

// ---- the pack's model file check (ENGINE-2024, Codex b501df42 #1) ----
// Format 2 records each model file's size and modification time (ns since 1970, st_mtime_ns) and samples 64 pages per file; format 1 had no times and 16
// samples, so a model changed between its samples kept its old pack. Returns "" when the pack may be used for this file, else the reason to refuse it.
constexpr uint32_t FORMAT = 2;
constexpr uint64_t SAMPLES = 64;
inline std::string source_mismatch(uint32_t version, uint64_t want_size, uint64_t want_mtime, uint64_t size, bool have_mtime, uint64_t mtime, const std::string & file) {
    if (version == 1) {
        return "it was made by an older njae pack that did not record the model file's time, so a changed model file could not be told apart; rebuild it with: njae pack --force " + file;
    }
    if (version != FORMAT) {
        return "another format version (" + std::to_string(version) + "); rebuild it with: njae pack --force " + file;
    }
    if (!have_mtime) {                                   // the open handle could not be asked: say so, never "another size"
        return "cannot read the size and time of the model file " + file + " to check the pack";
    }
    if (size == 0 || size != want_size) {
        return "pack built from a different model file (" + file + " has another size); rebuild it with: njae pack --force " + file;
    }
    if (mtime != want_mtime) {
        return "pack built from a different model file (" + file + " was changed, replaced or copied without its time since the pack was made); rebuild it with: njae pack --force " + file;
    }
    return "";
}

// critic-2 c8e904b2 N1: a model file handle opened again by path after the check, against the values the check read (src[si] = size, time):
// "" when it is the same file (or no value was recorded for that shard), else the pack check's own reason
inline std::string reopen_mismatch(const std::vector<std::pair<uint64_t, uint64_t>> & src, size_t si, bool have, uint64_t size, uint64_t mtime, const std::string & file) {
    if (si >= src.size()) {
        return "";
    }
    return source_mismatch(FORMAT, src[si].first, src[si].second, size, have, mtime, file);
}

// critic-2 d7b66295 N1: the reason for a line about the model file itself (the lazy refusal), without the pack's rebuild advice: "" when it is the same
inline std::string reopen_short(const std::vector<std::pair<uint64_t, uint64_t>> & src, size_t si, bool have, uint64_t size, uint64_t mtime) {
    if (si >= src.size()) {
        return "";
    }
    if (!have) {
        return "its size and time cannot be read";
    }
    if (size != src[si].first) {
        return "its size is now " + std::to_string(size) + " bytes, it was " + std::to_string(src[si].first);
    }
    if (mtime != src[si].second) {
        return "it was changed or replaced after it was loaded";
    }
    return "";
}

// critic-2 9c737474 N1/N2: the model files opened again by path after the pack check (the Windows buffered reopen, the lazy buffered handle).
// record() holds each shard's size and time as the check read them from its handle; check() compares a new handle with them. A mismatch stops the pack
// (stale(): no new pack jobs) and says so once (say_pack); a lazy handle that names another file is refused and remembered per shard (refuse()), so the
// file is not opened, compared and reported again for every later read. Thread use: record() before any reader; check()/refuse()/refused() of lazy
// handles under the caller's lock of the buffered handles; stale() from any thread.
class reopen_guard_t {
public:
    void record(uint64_t size, uint64_t mtime) {
        src_.push_back({size, mtime});
        refused_.push_back(0);
    }
    size_t size() const { return src_.size(); }
    // "" = the same file (or nothing recorded for this shard: no pack); else the pack check's own reason. say_pack: true for the first mismatch only
    std::string check(size_t si, bool have, uint64_t size, uint64_t mtime, const std::string & file, bool & say_pack) {
        say_pack = false;
        const std::string why = reopen_mismatch(src_, si, have, size, mtime, file);
        if (!why.empty()) {
            say_pack = !stale_.exchange(true);
        }
        return why;
    }
    // every shard of a set of new handles is the checked file: stat(si, size, mtime) reads shard si's new handle (false: cannot); stops at the first
    // mismatch (why, say_pack as check()). The Windows buffered reopen swaps its handles only when this is true.
    template <class Stat> bool all_same(size_t n, Stat stat, const std::vector<std::string> & files, std::string & why, bool & say_pack) {
        say_pack = false;
        for (size_t si = 0; si < n; si++) {
            uint64_t sz = 0, mt = 0;
            const bool have = stat(si, sz, mt);
            why = check(si, have, sz, mt, si < files.size() ? files[si] : std::string(), say_pack);
            if (!why.empty()) {
                return false;
            }
        }
        return true;
    }
    // critic-2 d7b66295 N1: the short reason of check()'s mismatch, for the lazy refusal's own line
    std::string short_reason(size_t si, bool have, uint64_t size, uint64_t mtime) const { return reopen_short(src_, si, have, size, mtime); }
    // lazy handle of shard si refused: true the first time (say the shard's own line once); later calls false
    bool refuse(size_t si) {
        if (si >= refused_.size() || refused_[si]) {
            return false;
        }
        refused_[si] = 1;
        return true;
    }
    bool refused(size_t si) const { return si < refused_.size() && refused_[si]; }
    bool stale() const { return stale_.load(std::memory_order_relaxed); }
    // pack_extract's gate: a pack in use, not stale, and at least two slices to read
    static bool extract_on(bool pack_on, bool stale, size_t n_jobs) { return pack_on && !stale && n_jobs >= 2; }

private:
    std::vector<std::pair<uint64_t, uint64_t>> src_;
    std::vector<char> refused_;
    std::atomic<bool> stale_{false};
};

// offset of sample k (1..SAMPLES) of a file of `size` bytes: round_down(size * k / (SAMPLES + 1), page), the last page clamped to the file (bin/moe_cache_pack.py sample_offsets)
inline uint64_t sample_offset(uint64_t size, uint64_t k, uint64_t page) {
    const uint64_t last = size > page ? (size - page) / page * page : 0;
    const uint64_t off = size * k / (SAMPLES + 1) / page * page;       // size * 64 fits in 64 bits for any file under 2^58 bytes
    return off < last ? off : last;
}

}   // namespace mcpack
