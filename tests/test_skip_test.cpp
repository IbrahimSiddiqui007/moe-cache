// TEST-1170: src/mc_test_skip.h (MOE_CACHE_TEST_SKIP_PCT): parse, determinism, share.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/test_skip_test.cpp -o /tmp/test_skip_test && /tmp/test_skip_test
#include "mc_test_skip.h"
#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

int main() {
    using namespace mctestskip;
    CHECK(parse_pct(nullptr) == -1 && parse_pct("") == -1 && parse_pct("abc") == -1 && parse_pct("-1") == -1 && parse_pct("101") == -1 && parse_pct("5x") == -1);
    CHECK(parse_pct("0") == 0 && parse_pct("30") == 30 && parse_pct("50") == 50 && parse_pct("100") == 100);
    CHECK(layer_of("blk.17.ffn_gate_exps.weight") == 17 && layer_of("blk.0.ffn_down_exps.weight") == 0 && layer_of("output.weight") == -1);
    // 0 skips nothing, 100 everything; the same (layer, expert) always gives the same answer
    for (int l = 0; l < 48; l++) for (int e = 0; e < 512; e++) {
        CHECK(!skip_pick(l, e, 0) && skip_pick(l, e, 100));
        CHECK(skip_pick(l, e, 50) == skip_pick(l, e, 50));
        if (skip_pick(l, e, 30)) CHECK(skip_pick(l, e, 50));      // nested: a larger share contains the smaller one
    }
    // the share is close to the request (48 layers x 512 experts)
    for (int pct : { 30, 50 }) {
        int n = 0;
        for (int l = 0; l < 48; l++) for (int e = 0; e < 512; e++) n += skip_pick(l, e, pct);
        const double f = 100.0 * n / (48 * 512);
        CHECK(f > pct - 2 && f < pct + 2);
    }
    // CACHE-1271: MOE_CACHE_TEST_SKIP_SET=<profile>:<MiB>
    {
        set_spec sp;
        CHECK(!parse_set(nullptr, sp) && !parse_set("", sp) && !parse_set("prof", sp) && !parse_set("prof:", sp) && !parse_set(":10", sp));
        CHECK(!parse_set("prof:0", sp) && !parse_set("prof:-5", sp) && !parse_set("prof:12x", sp));
        CHECK(parse_set("prof.xuse:3000", sp) && sp.path == "prof.xuse" && sp.mib == 3000.0);
        CHECK(parse_set("C:\\p\\prof:2500.5", sp) && sp.path == "C:\\p\\prof" && sp.mib == 2500.5);   // last ':' splits
    }
    {
        // a profile file round trip: 3 layers x 4 experts
        const char * path = "/tmp/test_skip_test.xuse";
        FILE * f = fopen(path, "wb");
        const int32_t h[2] = { 3, 4 };
        const float c[12] = { 9, 0, 1, 5,   8, 7, 0, 0,   100, 100, 100, 100 };
        const uint64_t fp = 42;
        fwrite("XUSE", 1, 4, f); fwrite(h, 4, 2, f); fwrite(c, 4, 12, f); fwrite(&fp, 8, 1, f); fclose(f);
        int nl = 0, ne = 0; std::vector<float> cnt; std::string err;
        CHECK(read_xuse(path, nl, ne, cnt, err) && nl == 3 && ne == 4 && cnt.size() == 12 && cnt[3] == 5.0f);
        CHECK(!read_xuse("/nonexistent/x.xuse", nl, ne, cnt, err) && !err.empty());
        f = fopen(path, "wb"); fwrite("XUSE", 1, 4, f); fwrite(h, 4, 2, f); fwrite(c, 4, 5, f); fclose(f);   // cut short
        CHECK(!read_xuse(path, nl, ne, cnt, err));
        f = fopen(path, "wb"); fwrite("XUSX", 1, 4, f); fclose(f);
        CHECK(!read_xuse(path, nl, ne, cnt, err));
        remove(path);
        // layer 2 is on the GPU (0 bytes): never chosen though it is the hottest; 10 bytes per expert, budget 35 = 3 experts
        const std::vector<float> cc(c, c + 12);
        double used = 0, cov = 0; size_t n = 0;
        auto bits = choose(3, 4, cc, { 10, 10, 0 }, 35.0, used, n, cov);
        CHECK(n == 3 && used == 30.0);
        CHECK(bits[0] && bits[4] && bits[5] && !bits[3] && !bits[8] && !bits[9]);     // 9, 8, 7 chosen; 5 left out
        CHECK(cov > 0.79 && cov < 0.81);      // (9 + 8 + 7) / 30
        // a pair that does not fit is passed over, a smaller one later still fits; zero counts never chosen
        bits = choose(3, 4, cc, { 20, 10, 0 }, 30.0, used, n, cov);
        CHECK(bits[0] && bits[4] && !bits[5] && n == 2 && used == 30.0);   // 9 (20 B) + 8 (10 B); 7 would need 40
        bits = choose(3, 4, cc, { 10, 10, 0 }, 1e9, used, n, cov);
        CHECK(n == 5 && !bits[1] && !bits[6] && !bits[7] && cov == 1.0);
    }
    if (fails == 0) printf("test_skip_test: ok\n");
    return fails ? 1 : 0;
}
