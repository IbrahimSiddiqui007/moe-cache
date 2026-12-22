// LAUNCHER-1396: the plugin's background expert read-ahead, driven on a real state_t over a small temp file (no model, no GPU, no ggml calls): the announce
// step, the switch (MOE_CACHE_PREFETCH_EXPERTS, default off on Linux), the skips (no views, no plan, preload already done), once per load, and a thread that is
// told to stop (and joined) while it runs. Needs the ggml headers only:
//   g++ -std=c++17 -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Ithird_party/ggml-v3/include -Ithird_party/ggml-v3/src -Isrc tests/prefetch_state_test.cpp -o /tmp/prefetch_state_test -lpthread -ldl -no-pie -Wl,--unresolved-symbols=ignore-all && /tmp/prefetch_state_test
#include "../src/moe_cache_plugin.cpp"
#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

extern "C" const char * ggml_version(void) { return "test"; }
extern "C" const char * ggml_commit(void) { return "test"; }
// TRAPS-C: the plugin now runs its ggml ABI check in pass-through mode too; this stub makes the check stop at its first op name (the state
// then says "plugin disabled", which only dev_supports_op reads) instead of calling the unlinked ggml_op_name
extern "C" const char * ggml_op_name(enum ggml_op) { return "test"; }

static const size_t NB2 = 8192;

static ggml_tensor make_tensor(const char * name, int n_exp) {
    ggml_tensor t;
    memset(&t, 0, sizeof(t));
    snprintf(t.name, sizeof(t.name), "%s", name);
    t.ne[0] = 64; t.ne[1] = 64; t.ne[2] = n_exp; t.ne[3] = 1;
    t.nb[0] = 1; t.nb[1] = 128; t.nb[2] = NB2; t.nb[3] = NB2 * (size_t) n_exp;
    return t;
}

// a fresh state over the file: 4 layers x 8 experts, one tensor per layer (file offset layer * 8 experts)
static state_t * fresh(const std::string & path, bool view) {
    auto * sp = new state_t();
    state_t & s = *sp;
    s.shard_paths = { path };
    s.fds_buf.resize(1);
    s.limit_bytes = (size_t) 64 << 30;
    s.budget = (size_t) 1 << 30;
    s.win_view = false;
    if (view) {
        size_t n = 0;
        const char * v = plat::file_view_map(path.c_str(), &n);
        if (v) {
            s.views.push_back(v);
            s.view_sizes.push_back(n);
            s.win_view = true;
        }
    }
    for (int l = 0; l < 4; l++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up_exps.weight", l);
        s.file_tensors[nm] = { NB2 * 8 * (size_t) l, NB2 * 8 };
        s.file_shard[nm] = 0;
    }
    return sp;
}
static void announce_all(state_t & s) {
    for (int l = 0; l < 4; l++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up_exps.weight", l);
        ggml_tensor t = make_tensor(nm, 8);
        s.prefetch_announce(&t);
        s.prefetch_announce(&t);          // twice: counted once
    }
    ggml_tensor odd = make_tensor("blk.0.ffn_gate_exps.weight", 8);      // not in the file's table: ignored
    s.prefetch_announce(&odd);
    ggml_tensor wrong = make_tensor("blk.1.ffn_up_exps.weight", 5);      // another size than the file says: ignored
    s.prefetch_announce(&wrong);
}

int main() {
    const std::string path = std::string("/tmp/prefetch_state_model.") + std::to_string((long) getpid()) + ".bin";
    std::vector<char> file(NB2 * 32, 0);
    for (size_t i = 0; i < file.size(); i++) { file[i] = (char) (i * 7 + 3); }
    { FILE * f = fopen(path.c_str(), "wb"); if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); return 2; } fwrite(file.data(), 1, file.size(), f); fclose(f); }

    // the production limit: ram_cap() reads this once; 300 000 bytes is above one 256 KiB shard and below two
    setenv("MOE_CACHE_MAX_RAM_GB", "0.0003", 1);
    unsetenv("MOE_CACHE_PREFETCH_EXPERTS");
    unsetenv("MOE_CACHE_PRELOAD_ALL");

    // 1. Linux default: off (the thread is not started), but the announce still collected the experts
    {
        state_t & s = *fresh(path, true);
        announce_all(s);
        CHECK(s.pf_tens.size() == 4);
        s.prefetch_start();
        CHECK(!s.pf_th.joinable());
        CHECK(plat::is_windows == false);
    }
    // 2. switched on, no profile, everything fits: a thread runs and ends by itself; a second call starts nothing
    setenv("MOE_CACHE_PREFETCH_EXPERTS", "1", 1);
    {
        state_t & s = *fresh(path, true);
        announce_all(s);
        s.prefetch_start();
        CHECK(s.pf_th.joinable());
        s.pf_th.join();
        s.prefetch_start();
        CHECK(!s.pf_th.joinable());
    }
    // 3. the skips: file-view cache off, preload already done, no experts announced, no profile and the experts do not fit, PRELOAD_ALL=0, switch 0
    {
        state_t & s = *fresh(path, false);
        announce_all(s);
        s.prefetch_start();
        CHECK(!s.pf_th.joinable());
    }
    {
        state_t & s = *fresh(path, true);
        announce_all(s);
        s.preload_done = true;
        s.prefetch_start();
        CHECK(!s.pf_th.joinable());
    }
    {
        state_t & s = *fresh(path, true);
        s.prefetch_start();
        CHECK(!s.pf_th.joinable());
    }
    {
        state_t & s = *fresh(path, true);
        announce_all(s);
        s.budget = NB2 * 8;                 // 4 layers x 8 experts x 8 KiB = 256 KiB do not fit
        s.prefetch_start();
        CHECK(!s.pf_th.joinable());
    }
    {
        setenv("MOE_CACHE_PRELOAD_ALL", "0", 1);
        state_t & s = *fresh(path, true);
        announce_all(s);
        s.prefetch_start();
        CHECK(!s.pf_th.joinable());
        unsetenv("MOE_CACHE_PRELOAD_ALL");
    }
    {
        setenv("MOE_CACHE_PREFETCH_EXPERTS", "0", 1);
        state_t & s = *fresh(path, true);
        announce_all(s);
        s.prefetch_start();
        CHECK(!s.pf_th.joinable());
        setenv("MOE_CACHE_PREFETCH_EXPERTS", "1", 1);
    }
    // 4. with a profile and a budget that holds part of the model: starts; stop flag set and joined while the process goes on (the destructor's order: flag, join)
    {
        state_t & s = *fresh(path, true);
        announce_all(s);
        s.preload_on = true;
        s.learned.n_layers = 4;
        s.learned.n_exp = 8;
        s.learned.c.assign(32, 1.0);
        s.learned.c[5] = 9.0;
        s.budget = NB2 * 8 * 2;             // room for 2 layers' worth of experts
        s.prefetch_start();
        CHECK(s.pf_th.joinable());
        s.pf_stop = true;
        s.pf_th.join();
        CHECK(!s.pf_th.joinable());
    }
    // 5. the live RAM line: with a keep line far above what the machine has, the thread stops before its first batch (and still joins)
    {
        state_t & s = *fresh(path, true);
        announce_all(s);
        s.live_keep = (size_t) 1 << 50;
        s.prefetch_start();
        CHECK(s.pf_th.joinable());
        s.pf_th.join();
    }

    // 5b. the file must fit the RAM cap: a cap below the file's size (here 100 KiB under a 256 KiB file) = off with the reason; at or above it = runs
    {
        state_t & s = *fresh(path, true);
        announce_all(s);
        s.pf_ram_cap = (size_t) 100 << 10;
        s.prefetch_start();
        CHECK(!s.pf_th.joinable());
        state_t & s2 = *fresh(path, true);
        announce_all(s2);
        s2.pf_ram_cap = (size_t) 1 << 30;
        s2.prefetch_start();
        CHECK(s2.pf_th.joinable());
        s2.pf_th.join();
    }
    // 5c. the switch reads the launcher's words: " OFF " is off (trimmed, any case)
    {
        setenv("MOE_CACHE_PREFETCH_EXPERTS", " OFF ", 1);
        state_t & s = *fresh(path, true);
        announce_all(s);
        s.prefetch_start();
        CHECK(!s.pf_th.joinable());
        setenv("MOE_CACHE_PREFETCH_EXPERTS", "1", 1);
    }
    // 5d. production calculation (no pf_ram_cap): the plugin cap 300 000 bytes. One shard (262144 bytes) runs; two shards whose sum (524288) crosses it do not, with the
    // cache sized under a huge override (limit_bytes 1 TiB: MOE_CACHE_RAM_GIB) and in fixed-size mode (limit_bytes 0) alike; a lower sized-under limit rejects one shard too
    {
        state_t & s1 = *fresh(path, true);
        announce_all(s1);
        s1.limit_bytes = (size_t) 1 << 40;
        s1.prefetch_start();
        CHECK(s1.pf_th.joinable());
        s1.pf_th.join();
        for (size_t lb : { (size_t) 1 << 40, (size_t) 0 }) {
            state_t & s2 = *fresh(path, true);
            size_t n = 0;
            const char * v2 = plat::file_view_map(path.c_str(), &n);
            s2.views.push_back(v2);
            s2.view_sizes.push_back(n);
            s2.shard_paths.push_back(path);
            announce_all(s2);
            s2.limit_bytes = lb;
            s2.prefetch_start();
            CHECK(!s2.pf_th.joinable());
        }
        state_t & s3 = *fresh(path, true);
        announce_all(s3);
        s3.limit_bytes = (size_t) 100 << 10;
        s3.prefetch_start();
        CHECK(!s3.pf_th.joinable());
    }
    // 6. unload and reload in one process (forget_range): the old thread is joined, the announced set and the once-flag are reset, and the next model is read ahead again
    {
        state_t & s = *fresh(path, true);
        announce_all(s);
        s.prefetch_start();
        CHECK(s.pf_th.joinable());
        s.forget_range(nullptr, 0);          // nothing registered: the whole model counts as unloaded
        CHECK(!s.pf_th.joinable());
        CHECK(s.pf_tens.empty() && s.pf_names.empty() && !s.pf_started.load() && !s.pf_stop.load());
        announce_all(s);
        CHECK(s.pf_tens.size() == 4);
        s.prefetch_start();
        CHECK(s.pf_th.joinable());           // started again for the reloaded model
        s.pf_th.join();
    }
    // 7. ENGINE-1620 reload stress on the real state: the once-flag reset while the old read-ahead still runs (an unload that raced a load), then a start;
    // before the fix the start assigned over a joinable std::thread (std::terminate). And unload / load from two threads, many rounds: no abort, all joined
    {
        state_t & s = *fresh(path, true);
        for (int r = 0; r < 200; r++) {
            announce_all(s);
            s.prefetch_start();
            s.pf_started = false;            // the race: the flag is clear but pf_th was never joined
            s.prefetch_start();              // joins the old one first (fixed), then starts
        }
        s.forget_range(nullptr, 0);
        CHECK(!s.pf_th.joinable());
        std::atomic<bool> go{true};
        std::thread unloader([&] { mcthr::mark_own(); for (int r = 0; r < 300 && go; r++) { s.forget_range(nullptr, 0); } });
        for (int r = 0; r < 300; r++) {
            announce_all(s);
            s.prefetch_start();
        }
        go = false;
        unloader.join();
        s.forget_range(nullptr, 0);
        CHECK(!s.pf_th.joinable());
    }

    if (fails) { fprintf(stderr, "%d checks failed\n", fails); remove(path.c_str()); return 1; }
    printf("prefetch-state checks passed\n");
    fflush(stdout);
    remove(path.c_str());
    _exit(0);
}
