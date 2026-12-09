// PLUGIN-1454: after ggml_gallocr_alloc_graph returned false (the growth failed after the old buffer was freed), the long-prompt block must not keep the allocator or the
// graphs kept for reuse (MOE_CACHE_GPU_TMPL). Runs src/mc_galloc.h against the real ggml allocator with a buffer type whose allocation can be made to fail
// (the Vulkan out-of-memory: the backend returns null). Needs the pinned llama.cpp's ggml, so it is not in tools/run_quick_tests.sh; run it with
//   LL=/path/to/llama.cpp-with-build  (a tree that has ggml/include, ggml/src/ggml-backend-impl.h and build*/bin/libggml-base.so)
//   g++ -std=c++17 -Wall -Wextra -Werror -fsanitize=address -g -Isrc -I$LL/ggml/include -I$LL/ggml/src tests/galloc_failed_alloc_test.cpp -o /tmp/galloc_test -L$LL/build-vk/bin -lggml-base -Wl,-rpath,$LL/build-vk/bin && /tmp/galloc_test
// The test counts the ggml_free calls itself (its own ggml_free forwards to the real one), so "the kept contexts were freed" is asserted with or without a leak detector.
// With -fsanitize=address (as in the g++ line above) LeakSanitizer is a second check: every scenario frees what it made, so a leak report means the helper leaked.
// The old way (keep the allocator, keep the graphs) is run too, in a child process, and reported; the checks are on the state it leaves and on the new way.
#include "mc_galloc.h"
#include "mc_release_rule.h"
#include "ggml-backend-impl.h"
#include <cstdio>
#include <cstdlib>
#include <csignal>
#include <dlfcn.h>
#include <set>
#include <sys/wait.h>
#include <unistd.h>

static int fails = 0;

// A counting ggml_free: this executable's own definition wins for the calls made from mc_galloc.h (compiled into this program), notes the context, then calls the real one.
// So the test sees whether the helper frees the kept contexts, with no leak detector involved.
static std::set<const void *> g_ctx_freed;
extern "C" void ggml_free(struct ggml_context * ctx) {
    static void (*real)(struct ggml_context *) = (void (*)(struct ggml_context *)) dlsym(RTLD_NEXT, "ggml_free");
    g_ctx_freed.insert(ctx);
    real(ctx);
}
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

static bool g_fail = false;            // the next buffer allocation returns null
static bool g_freed[16];
static int  g_made = 0;

struct fake_buf { void * mem; int id; };
static void fb_free(ggml_backend_buffer_t b) { auto * f = (fake_buf *) b->context; g_freed[f->id] = true; free(f->mem); delete f; }
static void * fb_base(ggml_backend_buffer_t b) { return ((fake_buf *) b->context)->mem; }
static ggml_backend_buffer_i fb_iface;      // zero-initialised; the three used callbacks are set in main
static const char * bt_name(ggml_backend_buffer_type_t) { return "fake"; }
static ggml_backend_buffer_t bt_alloc(ggml_backend_buffer_type_t bt, size_t size) {
    if (g_fail || g_made >= 16) {
        return nullptr;
    }
    auto * f = new fake_buf{ aligned_alloc(32, (size + 31) / 32 * 32), g_made++ };
    return ggml_backend_buffer_init(bt, fb_iface, f, size);
}
static size_t bt_align(ggml_backend_buffer_type_t) { return 32; }
static ggml_backend_buffer_type bt;

struct kept_t { ggml_context * ctx; ggml_tensor * out; };

static ggml_context * new_ctx() {
    ggml_init_params p = { ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(32, false) + 4096, nullptr, true };
    return ggml_init(p);
}
// a graph of n x n: out = a + b (a and b are leaves the allocator places)
static ggml_cgraph * build(ggml_context * ctx, int n, ggml_tensor ** out) {
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n), * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n);
    ggml_set_input(a); ggml_set_input(b);
    *out = ggml_add(ctx, a, b);
    ggml_set_output(*out);
    ggml_cgraph * g = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(g, *out);
    return g;
}

struct state_t { ggml_gallocr_t galloc; std::vector<kept_t> kept; };

// a small graph is allocated and kept; the bigger one then fails to grow the buffer
static state_t failed_growth() {
    state_t s;
    g_fail = false;
    s.galloc = ggml_gallocr_new(&bt);
    ggml_context * ca = new_ctx(); ggml_tensor * oa = nullptr;
    ggml_cgraph * ga = build(ca, 64, &oa);
    CHECK(ggml_gallocr_alloc_graph(s.galloc, ga));
    s.kept.push_back({ ca, oa });
    ggml_context * cb = new_ctx(); ggml_tensor * ob = nullptr;
    ggml_cgraph * gb = build(cb, 256, &ob);
    g_fail = true;
    CHECK(!ggml_gallocr_alloc_graph(s.galloc, gb));
    g_fail = false;
    ggml_free(cb);
    return s;
}

int main() {
    fb_iface.free_buffer = fb_free;
    fb_iface.get_base = fb_base;
    bt.iface.get_name = bt_name;
    bt.iface.alloc_buffer = bt_alloc;
    bt.iface.get_alignment = bt_align;
    // the state the failure leaves: the kept graph still has its data and buffer pointers, and the buffer behind them is freed
    {
        state_t s = failed_growth();
        CHECK(s.kept[0].out->data != nullptr && s.kept[0].out->buffer != nullptr);
        CHECK(g_freed[0]);
        CHECK(ggml_gallocr_get_buffer_size(s.galloc, 0) == 0);
        for (auto & k : s.kept) ggml_free(k.ctx);
        ggml_gallocr_free(s.galloc);
    }
    // the old way: keep the allocator, retry a graph of the same shape; reported, not required to crash
    {
        g_made = 0; for (bool & f : g_freed) f = false;
        state_t s = failed_growth();
        fflush(stdout); fflush(stderr);
        pid_t pid = fork();
        if (pid == 0) {
            signal(SIGSEGV, SIG_DFL);                                   // under AddressSanitizer: die by the signal itself, no report
            ggml_context * cb = new_ctx(); ggml_tensor * ob = nullptr;
            ggml_cgraph * gb = build(cb, 256, &ob);
            const bool ok = ggml_gallocr_alloc_graph(s.galloc, gb);
            _exit(ok ? 0 : 3);
        }
        int st = 0;
        waitpid(pid, &st, 0);
        printf("old way (keep the allocator): the retry %s\n", WIFSIGNALED(st) ? "died by a signal" : (WEXITSTATUS(st) == 0 ? "returned true" : "returned false"));
        for (auto & k : s.kept) ggml_free(k.ctx);
        ggml_gallocr_free(s.galloc);
    }
    // the new way: kept graphs freed, allocator replaced, the retry works
    {
        g_made = 0; for (bool & f : g_freed) f = false;
        state_t s = failed_growth();
        bool ran = true;
        const ggml_context * kept_ctx = s.kept[0].ctx;
        g_ctx_freed.clear();
        s.galloc = mcalloc::replace_after_failed_alloc(s.galloc, &bt, s.kept, ran, false);
        CHECK(s.kept.empty());
        CHECK(g_ctx_freed.count(kept_ctx) == 1);                        // the kept graph's context was freed, not only dropped from the list
        CHECK(!ran);                                                    // the first card's buffer is empty now: nothing to release
        CHECK(s.galloc != nullptr && ggml_gallocr_get_buffer_size(s.galloc, 0) == 0);
        ggml_context * cb = new_ctx(); ggml_tensor * ob = nullptr;
        ggml_cgraph * gb = build(cb, 256, &ob);
        CHECK(ggml_gallocr_alloc_graph(s.galloc, gb));
        CHECK(ob->buffer != nullptr && ob->data != nullptr && ggml_gallocr_get_buffer_size(s.galloc, 0) > 0);
        ggml_free(cb);
        ggml_gallocr_free(s.galloc);
    }
    // a failure on the SECOND card (MOE_CACHE_GPU_DEV2) must leave the first card's release marker alone: the first card's block buffer is still full, and with
    // MOE_CACHE_GPU_FREE_AFTER_PROMPT the next decode graph must release it (mc_release_rule.h: the rule the plugin asks)
    {
        g_made = 0; for (bool & f : g_freed) f = false;
        state_t s = failed_growth();
        bool first_card_ran = true;                                     // the first card ran a block successfully
        const ggml_context * kept_ctx2 = s.kept[0].ctx;
        g_ctx_freed.clear();
        s.galloc = mcalloc::replace_after_failed_alloc(s.galloc, &bt, s.kept, first_card_ran, true);
        CHECK(g_ctx_freed.count(kept_ctx2) == 1);                       // also on the second card
        CHECK(first_card_ran);
        CHECK(mcrelease::should_release(true, first_card_ran, false));  // decode: released
        bool alone = true;                                              // the same failure on the first card clears its marker (nothing left to release)
        state_t t = failed_growth();
        t.galloc = mcalloc::replace_after_failed_alloc(t.galloc, &bt, t.kept, alone, false);
        CHECK(!alone && !mcrelease::should_release(true, alone, false));
        ggml_gallocr_free(s.galloc);
        ggml_gallocr_free(t.galloc);
    }
    printf("galloc failed alloc test: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
