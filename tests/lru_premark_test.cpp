// CLEANUP-1736 critic F4 (main 12-25): with a full cache, prepare_group marks the group's experts that are already resident as in use BEFORE it
// handles the misses, so a miss early in expert-ID order can no longer evict a later expert of the same group that was a hit. Before this, the
// least-recently-used expert could be one the group itself needs: evicted, then read again in the same call (a hit counted as a miss, a wasted
// read). Checked through the real prepare_group, the real LRU and the real evict-age counter, on one tensor (no sibling loads) over a temp file.
//   g++ -std=c++17 -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Ithird_party/ggml-v3/include -Ithird_party/ggml-v3/src -Isrc tests/lru_premark_test.cpp -o /tmp/lru_premark_test -lpthread -ldl -no-pie -Wl,--unresolved-symbols=ignore-all && /tmp/lru_premark_test
#include "../src/moe_cache_plugin.cpp"
#include <cstdio>
#include <sys/mman.h>

static int fails = 0;
#define CHECK(c, what) do { const bool ok_ = (c); fprintf(stderr, "  %s %s\n", ok_ ? "ok  " : "FAIL", what); if (!ok_) fails++; } while (0)

extern "C" const char * ggml_version(void) { return "test"; }
extern "C" const char * ggml_commit(void) { return "test"; }
extern "C" const char * ggml_op_name(enum ggml_op) { return "test"; }

static const size_t PG = 4096;
static const size_t NB2 = 4 * PG;
static const int NEXP = 16;

int main() {
    std::vector<char> file(NB2 * NEXP);
    for (size_t i = 0; i < file.size(); i++) file[i] = (char) (i * 131 + 7);
    const std::string path = std::string("/tmp/lru_premark_model.") + std::to_string((long) getpid()) + ".bin";
    { FILE * f = fopen(path.c_str(), "wb"); if (!f) return 2; fwrite(file.data(), 1, file.size(), f); fclose(f); }
    char * buf = (char *) mmap(nullptr, file.size(), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) return 2;
    memcpy(buf, file.data(), file.size());

    auto * sp = new state_t();
    state_t & s = *sp;
    s.win_view = false;
    s.shard_paths = { path };
    s.fds_buf.resize(1);
    s.fds.push_back(plat::file_open(path.c_str(), false));
    s.direct_broken = std::vector<std::atomic<bool>>(1);
    s.direct_broken[0] = true;
    s.limit_bytes = (size_t) 64 << 30;
    s.cache_on = true;
    const char * name = "blk.0.ffn_down_exps.weight";      // one tensor: no gate/up siblings are loaded beside it
    s.file_tensors[name] = { 0, NB2 * NEXP };
    s.file_shard[name] = 0;
    ggml_tensor t;
    memset(&t, 0, sizeof(t));
    snprintf(t.name, sizeof(t.name), "%s", name);
    t.ne[0] = 64; t.ne[1] = 64; t.ne[2] = NEXP; t.ne[3] = 1;
    t.nb[0] = 1; t.nb[1] = 128; t.nb[2] = NB2; t.nb[3] = NB2 * (size_t) NEXP;
    t.data = buf;
    if (s.register_tensor(&t, t.data) != 0) { fprintf(stderr, "register failed\n"); return 2; }
    s.auto_mode = false;
    s.defer_evict = false;
    s.budget = NB2 * 4;                                    // room for 4 experts: the cache is full after the first two calls
    auto node = [&](int e) -> node_t & { return s.nodes[(size_t) (s.tensors[0]->node0 + e)]; };
    auto pick = [&](std::initializer_list<int> es) { std::vector<int> c(NEXP, 0); for (int e : es) c[(size_t) e] = 1; s.prepare_group({ 0 }, c); };

    pick({ 15 });                  // expert 15 first: it becomes the least recently used
    pick({ 12, 13, 14 });          // the cache is full (4 of 4)
    CHECK(node(15).resident && node(12).resident && node(13).resident && node(14).resident && s.resident_bytes == 4 * NB2, "setup: 12-15 resident, the cache is full");

    const uint64_t miss0 = s.misses.load(), hit0 = s.hits.load(), ev0 = s.evictions;
    const uint64_t age0 = s.evict_age_sum.load();
    pick({ 0, 15 });               // 0 is a miss (needs a slot), 15 a hit: 15 is the LRU expert, but this group needs it
    CHECK(node(15).resident, "a needed resident expert (the LRU one) is not evicted by a miss earlier in ID order");
    CHECK(node(0).resident && !node(12).resident, "the miss took the slot of the least recently used expert the group does not need (12)");
    CHECK(s.misses.load() - miss0 == 1 && s.hits.load() - hit0 == 1, "the group counts 1 miss and 1 hit (15 was not read again)");
    CHECK(s.evictions - ev0 == 1, "exactly one eviction");
    CHECK(s.evict_age_sum.load() - age0 == 1, "the evict-age counter adds the victim's age: 12 was last used 1 group ago");
    CHECK(s.resident_bytes == 4 * NB2, "the budget holds");

    unlink(path.c_str());
    fprintf(stderr, "lru premark test: %s\n", fails ? "FAIL" : "PASS");
    _exit(fails ? 1 : 0);                                  // the state's threads are not joined in this test (as in evict_defer_test's exit path)
}
