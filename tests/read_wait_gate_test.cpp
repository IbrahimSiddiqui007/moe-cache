// DECODE-1436: the decode read wait is booked in decode steps only. A whole state_t, hand-made tensors, no model: each wait site of the plugin
// (flush_reads, prepare_group's wait list, map_from_file, exec_wait_loaded) is made to wait in a prompt step, in a decode step with the timer off
// and in a decode step with it on. Only the last may book. The fifth site (the pool call) takes the same gate, rd_timed(); see stage0_records_test.py.
//   g++ -std=c++17 -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Ithird_party/ggml-v3/include -Ithird_party/ggml-v3/src -Isrc tests/read_wait_gate_test.cpp -o /tmp/read_wait_gate_test -lpthread -ldl -no-pie -Wl,--unresolved-symbols=ignore-all && /tmp/read_wait_gate_test
#include "../src/moe_cache_plugin.cpp"
#include <cstdio>
#include <sys/mman.h>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

extern "C" const char * ggml_version(void) { return "test"; }
extern "C" const char * ggml_commit(void) { return "test"; }

static const size_t NB2 = 4 * 4096;
static const int NEXP = 16;

int main() {
    const std::string path = std::string("/tmp/read_wait_gate_model.") + std::to_string((long) getpid()) + ".bin";
    std::vector<char> file(NB2 * NEXP, 7);
    { FILE * f = fopen(path.c_str(), "wb"); if (!f) { return 2; } fwrite(file.data(), 1, file.size(), f); fclose(f); }
    char * buf = (char *) mmap(nullptr, file.size(), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) { return 2; }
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
    const char * name = "blk.0.ffn_up_exps.weight";
    s.file_tensors[name] = { 0, NB2 * NEXP };
    s.file_shard[name] = 0;
    ggml_tensor w;
    memset(&w, 0, sizeof(w));
    snprintf(w.name, sizeof(w.name), "%s", name);
    w.ne[0] = 64; w.ne[1] = 64; w.ne[2] = NEXP; w.ne[3] = 1;
    w.nb[0] = 1; w.nb[1] = 128; w.nb[2] = NB2; w.nb[3] = NB2 * NEXP;
    w.data = buf;
    CHECK(s.register_tensor(&w, w.data) == 0);
    if (fails) { return 1; }
    s.auto_mode = false;
    s.budget = NB2 * NEXP * 2;
    const int node0 = s.tensors[0]->node0;

    // an expert whose background read ends 20 ms from now
    auto late = [&](int e) {
        { std::lock_guard<std::mutex> lk(s.mu); __atomic_store_n(&s.nodes[(size_t) (node0 + e)].loading, true, __ATOMIC_RELEASE); }
        return std::thread([&s, node0, e] {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            { std::lock_guard<std::mutex> lk(s.mu); __atomic_store_n(&s.nodes[(size_t) (node0 + e)].loading, false, __ATOMIC_RELEASE); }
            s.load_cv.notify_all();
        });
    };

    int next_miss = 0;
    struct step_t { bool decode, on; const char * what; };
    for (const step_t st : { step_t{ false, true, "prompt step" }, step_t{ true, false, "decode step, timer off" }, step_t{ true, true, "decode step" } }) {
        const bool books = st.decode && st.on;
        s.cur_decode = st.decode;
        s.rd_wait.on = st.on;
        auto took = [&](const char * site, uint64_t reads, uint64_t min_ns, const std::function<void()> & wait) {
            const uint64_t ns0 = s.rd_wait.ns, n0 = s.rd_wait.n;
            wait();
            const uint64_t ns = s.rd_wait.ns - ns0, n = s.rd_wait.n - n0;
            const bool ok = books ? ns >= min_ns && n == reads : ns == 0 && n == 0;
            if (!ok) { fprintf(stderr, "FAIL %s, %s: booked %llu ns, %llu read(s)\n", st.what, site, (unsigned long long) ns, (unsigned long long) n); fails++; }
        };

        took("flush_reads (the compute thread reads a miss itself)", 2, 1, [&] {
            std::vector<int> c(NEXP, 0); c[(size_t) next_miss] = 1; c[(size_t) next_miss + 1] = 1;
            next_miss += 2;
            const uint64_t r0 = s.ns_read;
            s.prepare_group({ 0 }, c);
            CHECK(s.ns_read > r0);       // it really read
        });
        took("prepare_group's wait for a background read", 1, 10000000, [&] {
            std::vector<int> c(NEXP, 0); c[0] = 1;             // expert 0 is resident since the first step
            std::thread t = late(0);
            s.prepare_group({ 0 }, c);
            t.join();
        });
        took("map_from_file's wait for a neighbour", 0, 10000000, [&] {
            s.tensors[0]->direct = true;
            std::thread t = late(13);
            { std::unique_lock<std::mutex> lk(s.mu); CHECK(s.map_from_file(*s.tensors[0], 14, lk)); }
            t.join();
        });
        took("exec_wait_loaded (an op handed back to llama.cpp)", 1, 10000000, [&] {
            int32_t id = 0;
            ggml_tensor ids, nd;
            memset(&ids, 0, sizeof(ids));
            memset(&nd, 0, sizeof(nd));
            ids.ne[0] = 1; ids.ne[1] = 1; ids.nb[0] = 4; ids.nb[1] = 4; ids.data = &id;
            nd.src[0] = &w; nd.src[2] = &ids;
            std::thread t = late(0);
            CHECK(exec_wait_loaded(s, &nd));
            t.join();
        });
        CHECK((s.rd_timed() != nullptr) == books);      // what the executor pool is handed
    }

    unlink(path.c_str());
    if (!fails) { printf("read_wait_gate_test OK\n"); }
    fflush(stdout);
    _exit(fails ? 1 : 0);
}
