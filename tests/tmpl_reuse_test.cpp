// PLUGIN-1469: a block graph kept for reuse (MOE_CACHE_GPU_TMPL=1) must not keep the addresses of an allocator buffer that has been freed since.
// Runs src/mc_tmpl.h against the real ggml allocator with the CPU buffer type: graph A is allocated, a bigger graph B grows the allocator (ggml frees
// the old buffer first), then A is allocated again, as the plugin does with a kept template. Without forget_alloc() A's tensors still name the freed
// buffer (the crash); with it every tensor of A sits in the allocator's current buffer. Needs the pinned llama.cpp's ggml, so it is not in
// tools/run_quick_tests.sh; run it with
//   LL=/path/to/llama.cpp (ggml/include)  LB=/path/to/its/bin (libggml-base.so, libggml-cpu.so)
//   g++ -std=c++17 -Wall -Wextra -Werror -g -Isrc -I$LL/ggml/include tests/tmpl_reuse_test.cpp -o /tmp/tmpl_test -L$LB -lggml-base -lggml-cpu -Wl,-rpath,$LB && /tmp/tmpl_test
#include "mc_tmpl.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } else { printf("  ok   %s\n", #c); } } while (0)

struct graph_t { ggml_context * ctx; ggml_cgraph * g; ggml_tensor * out; };

static graph_t make(int64_t n) {         // in -> add -> mul -> view -> scale: nodes, an input and a view, like a block graph
    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    graph_t r;
    r.ctx = ggml_init(ip);
    ggml_tensor * in = ggml_new_tensor_1d(r.ctx, GGML_TYPE_F32, n);
    ggml_set_input(in);
    ggml_tensor * a = ggml_add(r.ctx, in, in);
    ggml_tensor * m = ggml_mul(r.ctx, a, a);
    ggml_tensor * v = ggml_view_1d(r.ctx, m, n / 2, 0);
    r.out = ggml_scale(r.ctx, v, 2.0f);
    ggml_set_output(r.out);
    r.g = ggml_new_graph(r.ctx);
    ggml_build_forward_expand(r.g, r.out);
    return r;
}

// true when every tensor of the context sits in the buffer `cur`
static bool all_in(ggml_context * ctx, ggml_backend_buffer_t cur) {
    const char * base = (const char *) ggml_backend_buffer_get_base(cur);
    const size_t size = ggml_backend_buffer_get_size(cur);
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        const char * d = (const char *) t->data;
        if (t->buffer != cur || d < base || d + ggml_nbytes(t) > base + size) {
            return false;
        }
    }
    return true;
}

static bool run(bool fix) {
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    graph_t A = make(256), B = make(1 << 20);
    bool ok = ggml_gallocr_alloc_graph(ga, A.g);
    const size_t first = ggml_gallocr_get_buffer_size(ga, 0);
    ok = ok && ggml_gallocr_alloc_graph(ga, B.g);           // bigger: the allocator frees its buffer and makes a new one
    ggml_backend_buffer_t cur = B.out->buffer;
    const bool grew = ggml_gallocr_get_buffer_size(ga, 0) > first;   // (the new buffer's struct may reuse the freed one's address, so sizes are compared)
    if (fix) {
        mctmpl::forget_alloc(A.ctx);
    }
    ok = ok && ggml_gallocr_alloc_graph(ga, A.g);            // the kept template, allocated again
    const bool in_cur = all_in(A.ctx, cur);
    printf("  %s: allocator grew %s, template in the current buffer %s\n", fix ? "with forget_alloc" : "old way", grew ? "yes" : "no", in_cur ? "yes" : "no");
    if (fix) {
        CHECK(ok);
        CHECK(grew);
        CHECK(in_cur);
        // and it computes: the result is right
        ggml_backend_t cpu = ggml_backend_cpu_init();
        float x[256];
        for (int i = 0; i < 256; i++) {
            x[i] = (float) i;
        }
        ggml_tensor * in = ggml_get_first_tensor(A.ctx);
        ggml_backend_tensor_set(in, x, 0, sizeof(x));
        CHECK(ggml_backend_graph_compute(cpu, A.g) == GGML_STATUS_SUCCESS);
        float y[128];
        ggml_backend_tensor_get(A.out, y, 0, sizeof(y));
        bool right = true;
        for (int i = 0; i < 128; i++) {
            right = right && y[i] == 2.0f * (2.0f * i) * (2.0f * i);
        }
        CHECK(right);
        ggml_backend_free(cpu);
    }
    ggml_free(A.ctx);
    ggml_free(B.ctx);
    ggml_gallocr_free(ga);
    return in_cur;
}

int main() {
    const bool old_in = run(false);
    CHECK(!old_in);          // the old way really is the bug: the template still names the freed buffer (else this test shows nothing)
    run(true);
    printf("tmpl_reuse_test: %s (%d failure(s))\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
