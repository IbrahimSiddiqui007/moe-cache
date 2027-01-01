// AUD-019: the pack layer table checks do not wrap around at 2^64.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/pack_check_test.cpp -o /tmp/pack_check_test && /tmp/pack_check_test
#include "mc_pack_check.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

int main() {
    const uint64_t P = 4096;
    using namespace mcpack;
    CHECK(layer_fits(P, P, 8, 9 * P));                      // exactly full
    CHECK(!layer_fits(P, P, 8, 9 * P - 1));
    CHECK(!layer_fits(P, P, 9, 9 * P));
    CHECK(layer_fits(0, 0, 8, 0));
    CHECK(!layer_fits(10 * P, P, 1, 5 * P));                // base beyond the file
    // hostile: stride * n_exp wraps to a small number (2^63 * 2 = 0 mod 2^64); the old sum base + stride * n_exp passed
    CHECK((P + (1ull << 63) * 2ull) <= 16 * P);             // what the unchecked arithmetic saw
    CHECK(!layer_fits(P, 1ull << 63, 2, 16 * P));
    CHECK(!layer_fits(P, ~0ull, 65536, ~0ull));
    CHECK(!layer_fits(~0ull - 10, P, 4, ~0ull));            // base + ... wraps
    CHECK(slice_fits(0, P, P));
    CHECK(slice_fits(P / 2, P / 2, P));
    CHECK(!slice_fits(P / 2, P, P));
    CHECK(!slice_fits(~0ull - 5, 10, P));                   // in_off + nb2 wraps to 4: the old sum passed
    CHECK(!slice_fits(10, ~0ull, P));
    CHECK(product_le(0, ~0ull, 0));
    CHECK(!product_le(1ull << 40, 1ull << 40, ~0ull));
    // CACHE-695: payload hash. CRC-32 matches the zlib value ("123456789" -> 0xCBF43926), and chunked == one piece
    CHECK(crc32_bytes(0, "123456789", 9) == 0xCBF43926u);
    CHECK(crc32_bytes(crc32_bytes(0, "1234", 4), "56789", 5) == 0xCBF43926u);
    CHECK(HASH_FLAG == 1u);
    {   // slice-by-8 against a bit-by-bit reference: every length 0..80 at every start offset 0..8 (unaligned), and a long buffer split at odd places
        const auto ref = [](uint32_t crc, const unsigned char * p, size_t n) {
            uint32_t c = crc ^ 0xffffffffu;
            for (size_t i = 0; i < n; i++) { c ^= p[i]; for (int k = 0; k < 8; k++) { c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1; } }
            return c ^ 0xffffffffu;
        };
        std::vector<unsigned char> buf(20000);
        uint32_t x = 12345;
        for (auto & b : buf) { x = x * 1664525u + 1013904223u; b = (unsigned char) (x >> 24); }
        bool same = true;
        for (size_t off = 0; off <= 8; off++) {
            for (size_t n = 0; n <= 80; n++) { same = same && crc32_bytes(0, buf.data() + off, n) == ref(0, buf.data() + off, n); }
        }
        CHECK(same);
        CHECK(crc32_bytes(0, buf.data() + 3, buf.size() - 3) == ref(0, buf.data() + 3, buf.size() - 3));
        uint32_t c = 0;
        const size_t cuts[] = {1, 7, 8, 9, 4093, 4096, 11111, 11112, buf.size() - 3};     // continuing from the previous value, pieces of any size
        size_t at = 0;
        for (size_t cut : cuts) { c = crc32_bytes(c, buf.data() + 3 + at, cut - at); at = cut; }
        CHECK(c == ref(0, buf.data() + 3, buf.size() - 3));
    }
    {
        std::vector<unsigned char> pack(5 * 4096);
        for (size_t i = 0; i < pack.size(); i++) { pack[i] = (unsigned char) (i * 131 + (i >> 8)); }
        const auto rd = [&](uint64_t off, void * b, size_t n) -> size_t {
            if (off >= pack.size()) { return 0; }
            const size_t k = (size_t) std::min<uint64_t>(n, pack.size() - off);
            memcpy(b, pack.data() + off, k);
            return k;
        };
        const std::function<size_t(uint64_t, void *, size_t)> fn = rd;
        const uint32_t want = crc32_bytes(0, pack.data() + P, 3 * P);
        std::vector<char> buf(P + 100);                     // chunk size that does not divide the layer: the loop must still cover every byte
        std::string why;
        CHECK(payload_crc_ok(fn, P, 3 * P, want, buf.data(), buf.size(), why));           // good pack
        pack[P + 2 * P + 7] ^= 1;                                                          // one corrupted byte inside the layer
        CHECK(!payload_crc_ok(fn, P, 3 * P, want, buf.data(), buf.size(), why));
        CHECK(why.find("differ") != std::string::npos);
        pack[P + 2 * P + 7] ^= 1;
        pack[0] ^= 1;                                                                      // a byte outside the layer does not matter for it
        CHECK(payload_crc_ok(fn, P, 3 * P, want, buf.data(), buf.size(), why));
        why.clear();
        CHECK(!payload_crc_ok(fn, 3 * P, 3 * P, want, buf.data(), buf.size(), why));      // layer runs past the end: short read, no crash
        CHECK(why.find("cannot read") != std::string::npos);
        CHECK(!payload_crc_ok(fn, P, 3 * P, 0u, buf.data(), buf.size(), why));            // a missing hash (0 in an old pack) never matches by accident
    }
    {   // ENGINE-2024: the model file check of format 2 (size + file time), and format 1 refused with the rebuild line
        const std::string f = "m.gguf";
        CHECK(source_mismatch(2, 100, 7, 100, true, 7, f).empty());
        const std::string old = source_mismatch(1, 100, 0, 100, true, 7, f);
        CHECK(old.find("older njae pack") != std::string::npos && old.find("njae pack --force m.gguf") != std::string::npos);
        CHECK(source_mismatch(3, 100, 7, 100, true, 7, f).find("another format version (3)") != std::string::npos);
        const std::string t = source_mismatch(2, 100, 7, 100, true, 8, f);           // same size, another time: changed between the samples, or replaced
        CHECK(t.find("pack built from a different model file") == 0 && t.find("rebuild it with: njae pack --force m.gguf") != std::string::npos);
        CHECK(source_mismatch(2, 100, 7, 101, true, 7, f).find("another size") != std::string::npos);
        CHECK(!source_mismatch(2, 0, 7, 0, true, 7, f).empty());                     // a missing or empty model file never matches
        CHECK(source_mismatch(2, 100, 7, 100, false, 7, f).find("cannot read the size and time") != std::string::npos);
        CHECK(source_mismatch(2, 100, 7, 0, false, 0, f).find("cannot read the size and time") != std::string::npos);
        // critic-2 c8e904b2 N1: a handle opened again by path (Windows buffered reopen, the lazy buffered handle) against the checked values
        const std::vector<std::pair<uint64_t, uint64_t>> src = {{100, 7}, {200, 9}};
        CHECK(reopen_mismatch(src, 0, true, 100, 7, f).empty());                                          // the same file
        CHECK(reopen_mismatch(src, 1, true, 200, 10, f).find("pack built from a different model file") != std::string::npos);   // replaced or touched since the check
        CHECK(reopen_mismatch(src, 1, true, 201, 9, f).find("another size") != std::string::npos);
        CHECK(reopen_mismatch(src, 0, false, 0, 0, f).find("cannot read the size and time") != std::string::npos);
        CHECK(reopen_mismatch(src, 2, true, 1, 1, f).empty());                                            // no value recorded for that shard (no pack)   // a failed handle query is not "another size"
        CHECK(!source_mismatch(2, 100, 0, 100, true, 7, f).empty());                 // a time of 0 in the header (unused slot) never passes for a real file
        // critic-2 9c737474 N2: the reopen guard the plugin uses (src/mc_state.inl Windows buffered reopen, src/mc_state_io.inl lazy buffered handle,
        // src/mc_state_pack.inl pack_extract)
        {
            reopen_guard_t g;
            g.record(100, 7);
            g.record(200, 9);
            const std::vector<std::string> files = {"a.gguf", "b.gguf"};
            std::string why;
            bool say = true;
            // Windows reopen, every shard the same file: the handles may be swapped, nothing said, the pack stays on
            CHECK(g.all_same(2, [](size_t si, uint64_t & sz, uint64_t & mt) { sz = si ? 200 : 100; mt = si ? 9 : 7; return true; }, files, why, say));
            CHECK(why.empty() && !say && !g.stale());
            CHECK(reopen_guard_t::extract_on(true, g.stale(), 2));
            // Windows reopen, shard 1 touched since the check: not swapped, the pack line is said (first mismatch), the pack stops new pack jobs
            int asked = 0;
            CHECK(!g.all_same(2, [&](size_t si, uint64_t & sz, uint64_t & mt) { asked++; sz = si ? 200 : 100; mt = si ? 10 : 7; return true; }, files, why, say));
            CHECK(asked == 2 && say && why.find("pack built from a different model file") != std::string::npos && why.find("b.gguf") != std::string::npos);
            CHECK(g.stale());
            CHECK(!reopen_guard_t::extract_on(true, g.stale(), 5));       // pack_stale stops pack_extract
            // a second mismatch (the lazy handle of shard 0 later): refused, but the pack line is not said again
            bool have_reason = !g.check(0, true, 101, 7, "a.gguf", say).empty();
            CHECK(have_reason && !say);
            // the lazy refusal is remembered per shard and its own line is said once
            CHECK(!g.refused(0));
            CHECK(g.refuse(0));
            CHECK(g.refused(0) && !g.refused(1));
            CHECK(!g.refuse(0));                                          // second refusal of the same shard: not said again
            CHECK(g.refuse(1) && g.refused(1));                           // another shard has its own line
            CHECK(!g.refuse(7) && !g.refused(7));                         // no such shard
            // a failed handle query counts as a mismatch (fail closed)
            reopen_guard_t h;
            h.record(100, 7);
            CHECK(!h.all_same(1, [](size_t, uint64_t &, uint64_t &) { return false; }, {"a.gguf"}, why, say));
            CHECK(say && why.find("cannot read the size and time") != std::string::npos);
            // no pack: nothing recorded, every handle passes and pack_extract stays off
            reopen_guard_t none;
            CHECK(none.all_same(2, [](size_t, uint64_t & sz, uint64_t & mt) { sz = 1; mt = 1; return true; }, files, why, say) && !say && !none.stale());
            CHECK(!reopen_guard_t::extract_on(false, none.stale(), 5));
            CHECK(!reopen_guard_t::extract_on(true, false, 1));             // a lone slice is cheaper from the model file
            // critic-2 d7b66295 N1: the lazy refusal's own line gets the short reason, with no pack advice
            CHECK(g.short_reason(1, true, 200, 10) == "it was changed or replaced after it was loaded");
            CHECK(g.short_reason(1, true, 201, 9) == "its size is now 201 bytes, it was 200");
            CHECK(g.short_reason(0, false, 0, 0) == "its size and time cannot be read");
            CHECK(g.short_reason(0, true, 100, 7).empty() && g.short_reason(9, true, 1, 1).empty());
            CHECK(g.short_reason(1, true, 200, 10).find("pack") == std::string::npos);
        }
        // sample offsets: the values bin/moe_cache_pack.py sample_offsets gives (samples 1, 32 and 64)
        CHECK(SAMPLES == 64);
        CHECK(sample_offset(10000000, 1, P) == 151552 && sample_offset(10000000, 32, P) == 4919296 && sample_offset(10000000, 64, P) == 9842688);
        CHECK(sample_offset(5000, 1, P) == 0 && sample_offset(5000, 64, P) == 0 && sample_offset(4096, 64, P) == 0);
        CHECK(sample_offset(1ull << 40, 1, P) == 16915562496ull && sample_offset(1ull << 40, 32, P) == 541298028544ull && sample_offset(1ull << 40, 64, P) == 1082596061184ull);
    }
    if (fails) return 1;
    printf("pack_check_test: ok\n");
    return 0;
}
