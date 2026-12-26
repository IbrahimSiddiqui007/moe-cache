// LINUX-002 on a real state_t (no model, no GPU, no ggml calls): read_job's direct path reads an expert in one preadv (head page + whole pages +
// tail page), puts every byte in place and leaves the neighbours' shared pages alone; a read with an injected fault still takes the piece by piece
// path (retries, buffered fallback) and is still right; the async merge leaves the reader the merged nodes.
//   g++ -std=c++17 -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Ithird_party/ggml-v3/include -Ithird_party/ggml-v3/src -Isrc tests/dio_state_test.cpp -o /tmp/dio_state_test -lpthread -ldl -no-pie -Wl,--unresolved-symbols=ignore-all && /tmp/dio_state_test
#include "../src/moe_cache_plugin.cpp"
#include <cstdio>
#include <random>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

extern "C" const char * ggml_version(void) { return "test"; }
extern "C" const char * ggml_commit(void) { return "test"; }
extern "C" const char * ggml_op_name(enum ggml_op) { return "test"; }

int main() {
    // on the disk (O_DIRECT needs a real file system; /tmp is often tmpfs): the working directory
    const std::string path = std::string("dio_state_model.") + std::to_string((long) getpid()) + ".bin";
    const size_t FS = 256 * PAGE + 321;
    std::vector<unsigned char> file(FS);
    for (size_t i = 0; i < FS; i++) { file[i] = (unsigned char) (i * 37 + 11); }
    { FILE * f = fopen(path.c_str(), "wb"); fwrite(file.data(), 1, FS, f); fclose(f); }
    auto * sp = new state_t();
    state_t & s = *sp;
    s.shard_paths = { path };
    s.fds = { plat::file_open(path.c_str(), true) };
    const bool have_direct = s.fds[0].ok();
    if (!have_direct) { s.fds[0] = plat::file_open(path.c_str(), false); }
    s.fds_buf.resize(1);
    s.direct_broken = std::vector<std::atomic<bool>>(1);
    char * arena = (char *) plat::aligned_alloc_page(260 * PAGE);
    char * bounce = (char *) plat::aligned_alloc_page(64 * PAGE);
    size_t bounce_cap = 64 * PAGE;
    std::mt19937 rng(7);
    auto one = [&](size_t off, size_t nb2) -> bool {
        memset(arena, 0xAB, 260 * PAGE);
        io_job_t j{ arena + off, off, nb2, 0, true, nullptr };
        s.read_job(j, bounce, bounce_cap);
        bool ok = memcmp(arena + off, file.data() + off, nb2) == 0;
        for (size_t i = 0; i < 260 * PAGE && ok; i++) {
            if ((i < off || i >= off + nb2) && (unsigned char) arena[i] != 0xAB) { ok = false; }
        }
        return ok;
    };
    // 1. many experts at odd offsets and sizes (the file ends inside a page): right bytes, neighbours untouched, one call each when there are whole pages
    int n = 0, bad = 0;
    for (int it = 0; it < 1500; it++) {
        const size_t off = rng() % (FS - 1);
        size_t nb2 = 2 * PAGE + rng() % (40 * PAGE);
        if (off + nb2 > FS) { nb2 = FS - off; }
        if (nb2 < 2 * PAGE) { continue; }
        n++;
        if (!one(off, nb2)) { bad++; }
    }
    CHECK(n > 1000 && bad == 0);
    if (have_direct && !s.direct_broken[0].load()) {
        CHECK(s.one_call_reads.load() == (uint64_t) n);
    }
    CHECK(s.read_fallbacks == 0);
    // 2. the fault switch: every read fails its direct attempts; the one-call path is skipped, the buffered fallback serves the right bytes
    s.fault_every = 1;
    const uint64_t oc = s.one_call_reads.load();
    CHECK(one(10 * PAGE + 100, 7 * PAGE + 50));
    CHECK(s.one_call_reads.load() == oc);
    CHECK(s.read_fallbacks > 0);
    s.fault_every = 0;
    // 3. the async merge: neighbours merged, the merged node ids kept for the reader (which clears their flags and frees the list)
    {
        std::vector<io_job_t> js;
        for (int e = 0; e < 4; e++) { io_job_t j{ arena + (size_t) e * 5000, (size_t) e * 5000, 5000, 0, true, nullptr }; j.node = e; js.push_back(j); }
        std::swap(js[0], js[3]);
        CHECK(mcdio::coalesce(js, s.coalesce_async_bytes, true) == 3);
        CHECK(js.size() == 1 && js[0].nb2 == 20000 && js[0].more && js[0].more->size() == 3);
        delete js[0].more;
        CHECK(s.coalesce_async_bytes == ((size_t) 4 << 20));
    }
    plat::aligned_free_page(arena);
    plat::aligned_free_page(bounce);
    remove(path.c_str());
    if (fails) { fprintf(stderr, "%d checks failed\n", fails); _exit(1); }
    printf("dio-state checks passed (%d reads, %llu in one call, direct %s)\n", n, (unsigned long long) s.one_call_reads.load(), have_direct ? "on" : "not available here");
    fflush(stdout);
    _exit(0);
}
