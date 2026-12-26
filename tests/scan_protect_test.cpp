// CACHE-1304: prompt reads must not push out the experts decode uses. The rule is MOE_CACHE_SCAN_TOKENS (mclru::is_scan_batch): a batch at or over it
// loads its misses at the evict-first end and does not move its hits. No model, no GPU: the plugin is included whole and a state_t is driven through
// the real load path (prepare_group, one graph per layer as with the experts on the CPU) over a small temp file. The test sets cur_scan itself with
// mclru::is_scan_batch; the one-line wiring in be_compute (mc_compute.inl) is covered by code reading only.
//   g++ -std=c++17 -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Ithird_party/ggml-v3/include -Ithird_party/ggml-v3/src -Isrc tests/scan_protect_test.cpp -o /tmp/scan_protect_test -lpthread -ldl -no-pie -Wl,--unresolved-symbols=ignore-all && /tmp/scan_protect_test
#include "../src/moe_cache_plugin.cpp"
#include <cstdio>
#include <sys/mman.h>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

extern "C" const char * ggml_version(void) { return "test"; }
extern "C" const char * ggml_commit(void) { return "test"; }
// TRAPS-C: the plugin now runs its ggml ABI check in pass-through mode too; this stub makes the check stop at its first op name (the state
// then says "plugin disabled", which only dev_supports_op reads) instead of calling the unlinked ggml_op_name
extern "C" const char * ggml_op_name(enum ggml_op) { return "test"; }

static const size_t NB2 = 4 * 4096;                  // bytes per expert
static const int NEXP = 16;
static const int NT = 3;                             // one tensor in each of 3 layers
static std::vector<char> g_file;

// how many of the 8 experts decode used (layer 0) are still resident after a prompt batch of n_tok tokens that reads 8 + 8 other experts
static int kept(int scan_tokens, int n_tok) {
    const std::string path = "/tmp/scan_protect_model." + std::to_string((long) getpid()) + ".bin";
    { FILE * f = fopen(path.c_str(), "wb"); if (!f) { fails++; return -1; } fwrite(g_file.data(), 1, g_file.size(), f); fclose(f); }
    char * buf = (char *) mmap(nullptr, g_file.size(), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) { fails++; return -1; }
    const int fails_before = fails;
    memcpy(buf, g_file.data(), g_file.size());       // registration checks the bytes against the file
    auto * sp = new state_t();                       // never destroyed (no threads of its own matter here; _exit at the end)
    state_t & s = *sp;
    s.win_view = false;
    s.shard_paths = { path };
    s.fds_buf.resize(1);
    s.fds.push_back(plat::file_open(path.c_str(), false));
    s.direct_broken = std::vector<std::atomic<bool>>(1);
    s.direct_broken[0] = true;
    s.limit_bytes = (size_t) 64 << 30;
    s.cache_on = true;
    static const char * names[NT] = { "blk.0.ffn_up_exps.weight", "blk.1.ffn_up_exps.weight", "blk.2.ffn_up_exps.weight" };
    static ggml_tensor ts[NT];
    for (int t = 0; t < NT; t++) {
        s.file_tensors[names[t]] = { NB2 * NEXP * (size_t) t, NB2 * NEXP };
        s.file_shard[names[t]] = 0;
        ggml_tensor & x = ts[t];
        memset(&x, 0, sizeof(x));
        snprintf(x.name, sizeof(x.name), "%s", names[t]);
        x.ne[0] = 64; x.ne[1] = 64; x.ne[2] = NEXP; x.ne[3] = 1;
        x.nb[0] = 1; x.nb[1] = 128; x.nb[2] = NB2; x.nb[3] = NB2 * (size_t) NEXP;
        x.data = buf + NB2 * NEXP * (size_t) t;
        CHECK(s.register_tensor(&x, x.data) == t);
    }
    if (fails != fails_before) { return -1; }     // this case's registration failed (earlier cases' failures do not stop it)
    s.auto_mode = false;
    s.budget = NB2 * 16;                             // room for 16 of 48 experts
    if (scan_tokens >= 0) { s.scan_tokens = scan_tokens; }     // -1 = the state's own default
    std::vector<int> half(NEXP, 0);
    for (int e = 0; e < 8; e++) { half[(size_t) e] = 1; }
    auto graph = [&](int tensor, int tokens) {
        s.begin_graph();
        s.cur_decode = tokens == 1;
        s.cur_scan = mclru::is_scan_batch(tokens, s.scan_tokens);
        // The first cold load deliberately requests pipelining with zero readers.
        CHECK(s.prepare_group({ tensor }, half, tensor == 0) == 0);
        CHECK(s.rq.empty() && s.pending_bytes == 0);
        for (int e = 0; e < 8; ++e) {
            const auto & n = s.nodes[s.tensors[tensor]->node0 + e];
            CHECK(n.resident && !n.loading);
        }
    };
    graph(0, 1);                                     // decode uses layer 0's experts 0..7
    graph(1, n_tok);                                 // a prompt batch: fits beside them
    graph(2, n_tok);                                 // the next layer of it: 8 experts must go
    int n = 0;
    for (int e = 0; e < 8; e++) { n += s.nodes[(size_t) (s.tensors[0]->node0 + e)].resident ? 1 : 0; }
    CHECK(s.resident_bytes <= s.budget);
    remove(path.c_str());
    return n;
}

int main() {
    g_file.resize(NB2 * NEXP * NT);
    for (size_t i = 0; i < g_file.size(); i++) { g_file[i] = (char) (1 + (i / 64 * 7 + i / NB2 * 13) % 250); }
    CHECK(kept(-1, 4096) == 8);                      // our default (nothing set) protects the decode set from long prompt batches
    CHECK(kept(-1, 300) == 8);                       // ... and from short ones (default 32, CACHE-1304)
    CHECK(kept(-1, 32) == 8);                        // the edge: 32 tokens count
    CHECK(kept(-1, 31) == 0);                        // ... 31 do not
    CHECK(kept(512, 4096) == 8);                     // MOE_CACHE_SCAN_TOKENS=512, the earlier default
    CHECK(kept(512, 300) == 0);                      // ... lets a short prompt batch push decode's experts out
    CHECK(kept(0, 4096) == 0);                       // off = plain LRU
    if (fails) { fprintf(stderr, "%d checks failed\n", fails); return 1; }
    printf("scan-protect checks passed\n");
    fflush(stdout);
    _exit(0);
}
