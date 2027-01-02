// ENGINE-1812 (main 12-27): the executor's scale refusal, seen on a constructed case. No real start reaches it: with the plugin preloaded the
// expert scales sit in the plugin's own buffer under both -ot exps=CPU and -ot exps\.weight=CPU (debug print, laptop, Inkling-2-Mini), so
// this test puts one MUL_MAT_ID's weight scale in a buffer of a non-host type (named Vulkan0) and checks that exec_scale_refusal and
// graph_scale_refusal name it, that exec_eligible keeps the graph on llama.cpp's path with its once-per-reason line, and that a scale in a
// host buffer or in the plugin's own buffer is no refusal. No model, no GPU: the plugin is included whole, as in tests/result_type_guard_test.cpp;
// the few ggml-base calls these paths make are defined below over the vendored structs.
//   g++ -std=c++17 -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Ithird_party/ggml-v4/include -Ithird_party/ggml-v4/src -Isrc tests/exec_scale_refusal_test.cpp -o /tmp/exec_scale_refusal_test -lpthread -ldl -no-pie -rdynamic -Wl,--unresolved-symbols=ignore-all && /tmp/exec_scale_refusal_test
#include "../src/moe_cache_plugin.cpp"
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c, what) do { bool ok_ = (c); printf("  %s %s\n", ok_ ? "ok  " : "FAIL", what); fails += !ok_; } while (0)

extern "C" const char * ggml_version(void) { return "test"; }
extern "C" const char * ggml_commit(void) { return "test"; }
extern "C" const char * ggml_op_name(enum ggml_op) { return "test"; }

// ENGINE-2062 (main / critic-2 N1): fake CPU type traits, so exec_prep_op runs on two real MUL_MAT_ID ops of different weight types. Off (nullptr, as
// with no ggml-cpu loaded) until the share test turns them on. Layout of the fakes: a "quantised" column is k floats (x * 3 + 0.5), weights are floats.
static bool g_traits_on = false;
static void fake_from_float(const float * x, void * y, int64_t k) { for (int64_t i = 0; i < k; i++) ((float *) y)[i] = x[i] * 3.0f + 0.5f; }
static void fake_from_float_b(const float * x, void * y, int64_t k) { for (int64_t i = 0; i < k; i++) ((float *) y)[i] = x[i] * 7.0f - 1.0f; }
static void dot_a(int n, float * s, size_t, const void * vx, size_t, const void * vy, size_t, int) {
    float r = 0; for (int i = 0; i < n; i++) r += ((const float *) vx)[i] * ((const float *) vy)[i]; *s = r;
}
static void dot_b(int n, float * s, size_t, const void * vx, size_t, const void * vy, size_t, int) {
    float r = 0; for (int i = 0; i < n; i++) r += ((const float *) vx)[i] * ((const float *) vy)[i] * 2.0f; *s = r + 1.0f;
}
extern "C" __attribute__((visibility("default"))) const struct ggml_type_traits_cpu * ggml_get_type_traits_cpu(enum ggml_type t) {
    static const ggml_type_traits_cpu q4k = { nullptr, dot_a, GGML_TYPE_Q8_K, 1 }, q5k = { nullptr, dot_b, GGML_TYPE_Q8_K, 1 },
                                      q6k = { nullptr, dot_b, GGML_TYPE_Q8_0, 1 }, q8k = { fake_from_float, nullptr, GGML_TYPE_Q8_K, 1 },
                                      q80 = { fake_from_float_b, nullptr, GGML_TYPE_Q8_0, 1 };
    if (!g_traits_on) return nullptr;
    switch (t) {
        case GGML_TYPE_Q4_K: return &q4k;
        case GGML_TYPE_Q5_K: return &q5k;
        case GGML_TYPE_Q6_K: return &q6k;
        case GGML_TYPE_Q8_K: return &q8k;
        case GGML_TYPE_Q8_0: return &q80;
        default: return nullptr;
    }
}
extern "C" size_t ggml_row_size(enum ggml_type, int64_t ne) { return (size_t) ne * sizeof(float); }
extern "C" size_t ggml_nbytes(const struct ggml_tensor * t) { return t->nb[3] * (size_t) t->ne[3]; }

// a graph is only read through these two calls: a plain list of nodes stands in for it
struct fake_graph_t { std::vector<ggml_tensor *> nodes; };
extern "C" int ggml_graph_n_nodes(struct ggml_cgraph * cg) { return (int) reinterpret_cast<fake_graph_t *>(cg)->nodes.size(); }
extern "C" struct ggml_tensor * ggml_graph_node(struct ggml_cgraph * cg, int i) { return reinterpret_cast<fake_graph_t *>(cg)->nodes[i]; }
// buffers: the vendored ggml-backend-impl.h layout, read the way ggml-base reads it
extern "C" ggml_backend_buffer_type_t ggml_backend_buffer_get_type(ggml_backend_buffer_t b) { return b->buft; }
extern "C" const char * ggml_backend_buft_name(ggml_backend_buffer_type_t t) { return t->iface.get_name(t); }
extern "C" const char * ggml_backend_buffer_name(ggml_backend_buffer_t b) { return ggml_backend_buft_name(b->buft); }
extern "C" bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t t) { return t->iface.is_host && t->iface.is_host(t); }
extern "C" bool ggml_backend_buffer_is_host(ggml_backend_buffer_t b) { return ggml_backend_buft_is_host(b->buft); }

static const char * name_gpu(ggml_backend_buffer_type_t) { return "Vulkan0"; }
static const char * name_cpu(ggml_backend_buffer_type_t) { return "CPU"; }
static const char * name_ours(ggml_backend_buffer_type_t) { return "MOE_CACHE"; }
static bool host_yes(ggml_backend_buffer_type_t) { return true; }
static bool host_no(ggml_backend_buffer_type_t) { return false; }

static ggml_backend_buffer_type make_buft(const char * (*nm)(ggml_backend_buffer_type_t), bool (*host)(ggml_backend_buffer_type_t)) {
    ggml_backend_buffer_type t;
    memset(&t, 0, sizeof(t));
    t.iface.get_name = nm;
    t.iface.is_host = host;
    return t;
}
static ggml_backend_buffer make_buf(ggml_backend_buffer_type * t) {
    ggml_backend_buffer b;
    memset(&b, 0, sizeof(b));
    b.buft = t;
    return b;
}
static ggml_tensor make(enum ggml_op op, enum ggml_type type, int64_t n0, int64_t n1, int64_t n2, const char * name) {
    ggml_tensor t;
    memset(&t, 0, sizeof(t));
    t.op = op; t.type = type;
    t.ne[0] = n0; t.ne[1] = n1; t.ne[2] = n2; t.ne[3] = 1;
    t.nb[0] = type == GGML_TYPE_F32 ? sizeof(float) : 1;
    snprintf(t.name, sizeof(t.name), "%s", name);
    return t;
}

// what exec_eligible prints to stderr while fn runs
template <class F> static std::string stderr_of(F fn) {
    fflush(stderr);
    char path[] = "/tmp/exec_scale_refusal_XXXXXX";
    const int fd = mkstemp(path);
    const int saved = dup(2);
    dup2(fd, 2);
    fn();
    fflush(stderr);
    dup2(saved, 2);
    close(saved);
    std::string out;
    char buf[4096];
    lseek(fd, 0, SEEK_SET);
    for (ssize_t n; (n = read(fd, buf, sizeof(buf))) > 0;) out.append(buf, (size_t) n);
    close(fd);
    unlink(path);
    return out;
}

int main() {
    state_t & s = S();
    s.disabled = false;
    s.exec_on = true;
    s.gpu_min_tokens = 32;
    ggml_backend_buffer_type gpu_t = make_buft(name_gpu, host_no), cpu_t = make_buft(name_cpu, host_yes), ours_t = make_buft(name_ours, host_no);
    ggml_backend_buffer gpu_b = make_buf(&gpu_t), cpu_b = make_buf(&cpu_t), ours_b = make_buf(&ours_t);

    // one expert layer of Inkling-2-Mini's shape: 128 experts, a per-expert F32 scale [128] (blk.N.ffn_*_exps.scale)
    ggml_tensor w = make(GGML_OP_NONE, GGML_TYPE_Q4_K, 2048, 768, 128, "blk.0.ffn_gate_up_exps.weight");
    ggml_tensor act = make(GGML_OP_NONE, GGML_TYPE_F32, 2048, 8, 1, "act");
    ggml_tensor ids = make(GGML_OP_NONE, GGML_TYPE_I32, 8, 1, 1, "ids");
    ggml_tensor sc = make(GGML_OP_NONE, GGML_TYPE_F32, 128, 1, 1, "blk.0.ffn_gate_up_exps.scale");
    ggml_tensor mm = make(GGML_OP_MUL_MAT_ID, GGML_TYPE_F32, 768, 8, 1, "ffn_moe_gate_up-0");
    mm.src[0] = &w; mm.src[1] = &act; mm.src[2] = &ids; mm.src[3] = &sc;
    w.buffer = &ours_b;
    auto ti = std::make_unique<tinfo_t>();
    ti->name = w.name;
    ti->repack = false;
    s.tensors.push_back(std::move(ti));
    s.by_tensor[&w] = (int) s.tensors.size() - 1;
    fake_graph_t g;
    g.nodes.push_back(&mm);
    ggml_cgraph * cg = reinterpret_cast<ggml_cgraph *>(&g);

    puts("scale in a non-host buffer (Vulkan0):");
    sc.buffer = &gpu_b;
    CHECK(!scale_on_host(&sc), "a Vulkan0 buffer is not host memory");
    const char * why = exec_scale_refusal(&mm);
    CHECK(why && !strcmp(why, "a weight scale that is not in host memory"), "exec_scale_refusal names the scale that is not in host memory");
    const char * gwhy = graph_scale_refusal(s, cg);
    CHECK(gwhy && !strcmp(gwhy, "a weight scale that is not in host memory"), "graph_scale_refusal gives the same reason for the graph");
    bool elig = true;
    const std::string err = stderr_of([&] { elig = exec_eligible(s, cg); });
    printf("    exec_eligible printed: %s", err.c_str());
    CHECK(!elig, "exec_eligible keeps the graph on llama.cpp's own path");
    CHECK(err.find("njae: executor: the weight scale of ffn_moe_gate_up-0 is not in host memory (buffer Vulkan0): graphs with it run on llama.cpp's own path") != std::string::npos,
          "exec_eligible says why, naming the node and the buffer");
    bool elig2 = true;
    const std::string err2 = stderr_of([&] { elig2 = exec_eligible(s, cg); });
    CHECK(!elig2 && err2.empty(), "a second refused graph is kept off again, without a second line (once per reason)");

    puts("scale in a host buffer (CPU) or in the plugin's own buffer (MOE_CACHE):");
    sc.buffer = &cpu_b;
    CHECK(scale_on_host(&sc) && exec_scale_refusal(&mm) == nullptr, "a CPU host buffer is no refusal");
    CHECK(graph_scale_refusal(s, cg) == nullptr, "nor for the graph");
    sc.buffer = &ours_b;
    CHECK(scale_on_host(&sc) && exec_scale_refusal(&mm) == nullptr, "the plugin's own buffer is no refusal (where a real start puts the scales)");
    CHECK(graph_scale_refusal(s, cg) == nullptr, "nor for the graph");

    puts("the other two reasons, and the walk:");
    sc.buffer = &gpu_b;
    ggml_tensor sb = make(GGML_OP_NONE, GGML_TYPE_F32, 128, 1, 1, "blk.0.ffn_gate_up_exps.input_scale");
    mm.src[4] = &sb;
    CHECK((why = exec_scale_refusal(&mm)) && !strcmp(why, "an input scale (scale_b)"), "an input scale is named first, whatever the buffer");
    mm.src[4] = nullptr;
    sc.buffer = &cpu_b;
    sc.ne[0] = 64;      // neither [n_as], [ne0, n_as] nor a scalar
    CHECK((why = exec_scale_refusal(&mm)) && !strcmp(why, "a weight scale of a type or shape it does not apply"), "a scale of another shape is named");
    sc.ne[0] = 128;
    sc.buffer = &gpu_b;
    s.tensors[0]->repack = true;
    CHECK(graph_scale_refusal(s, cg) == nullptr, "an op whose weights are repacked is skipped by the walk (exec_eligible gives up on it anyway)");
    s.tensors[0]->repack = false;
    s.by_tensor.clear();
    CHECK(graph_scale_refusal(s, cg) == nullptr, "an op whose weights the plugin does not hold is skipped");

    // ENGINE-2062 critic F1: the fused gate/up activation share (idea D03 and its v0.4.2 widening to mixed-quant pairs)
    //                         share_in has_base same_act act_is_vdt same_wt raw_q  pbuf   same_vdt
    CHECK(exec_share_in_ok(true,  true,  true,  false, true,  false, false, false), "D03: same weight type shares (the old rule)");
    CHECK(exec_share_in_ok(true,  true,  true,  false, false, true,  false, true),  "widening: Q4_K gate + Q5_K up, both plain Q8_K columns, share");
    CHECK(!exec_share_in_ok(true, true,  true,  false, false, true,  true,  true),  "widening: not when this op needs a permuted / column-sum copy");
    CHECK(!exec_share_in_ok(true, true,  true,  false, false, false, false, true),  "widening: not when the first op's columns are not plain from_float output");
    CHECK(!exec_share_in_ok(true, true,  true,  false, false, true,  false, false), "widening: not across different dot types (e.g. Q8_K vs Q8_0)");
    CHECK(!exec_share_in_ok(false, true, true,  false, true,  true,  false, true),  "NJAE_EXEC_SHARE_IN=0: never");
    CHECK(!exec_share_in_ok(true, false, true,  false, true,  true,  false, true),  "no prepared columns: never");
    CHECK(!exec_share_in_ok(true, true,  false, false, true,  true,  false, true),  "another activation: never");
    CHECK(!exec_share_in_ok(true, true,  true,  true,  true,  true,  false, true),  "activation already in the dot type: read directly, no share");

    // ENGINE-2062 (main / critic-2 N1): the widened share on two real ops. Q4_K gate then Q5_K up, both dotted against Q8_K: the up op takes the
    // gate op's quantised columns (no second quantisation) and keeps its OWN dot kernel, and every result equals the up op prepared alone.
    // Q6_K up (dotted against Q8_0 in the fakes) must not share.
    {
        puts("fused gate/up activation share on two real ops (fake CPU traits):");
        g_traits_on = true;
        const int K = 64, R = 4, E = 4, NID = 2, NT = 2;
        s.tensors.clear(); s.by_tensor.clear();
        s.nodes.resize(64);
        s.route_mode = false; s.fewer = 0; s.test_skip_pct = -1; s.exec_check = false;
        std::vector<float> wg((size_t) K * R * E), wu((size_t) K * R * E), av((size_t) K * NT), og((size_t) R * NID * NT), ou((size_t) R * NID * NT), ou2((size_t) R * NID * NT);
        for (size_t i = 0; i < wg.size(); i++) { wg[i] = (float) ((i * 37) % 11) - 5.0f; wu[i] = (float) ((i * 53) % 13) - 6.0f; }
        for (size_t i = 0; i < av.size(); i++) { av[i] = (float) ((i * 29) % 7) * 0.25f - 0.5f; }
        int32_t idv[NID * NT] = { 1, 3, 2, 1 };
        auto mkw = [&](ggml_type ty, std::vector<float> & d, const char * nm) {
            ggml_tensor t = make(GGML_OP_NONE, ty, K, R, E, nm);
            t.nb[1] = (size_t) K * sizeof(float); t.nb[2] = t.nb[1] * R; t.nb[3] = t.nb[2] * E; t.data = d.data();
            return t;
        };
        ggml_tensor wgt = mkw(GGML_TYPE_Q4_K, wg, "blk.0.ffn_gate_exps.weight"), wut = mkw(GGML_TYPE_Q5_K, wu, "blk.0.ffn_up_exps.weight"),
                    w6t = mkw(GGML_TYPE_Q6_K, wu, "blk.0.ffn_up_exps.weight.q6");
        ggml_tensor a2 = make(GGML_OP_NONE, GGML_TYPE_F32, K, 1, NT, "act2");
        a2.nb[1] = (size_t) K * sizeof(float); a2.nb[2] = a2.nb[1]; a2.nb[3] = a2.nb[2] * NT; a2.data = av.data();
        ggml_tensor id2 = make(GGML_OP_NONE, GGML_TYPE_I32, NID, NT, 1, "ids2");
        id2.nb[0] = sizeof(int32_t); id2.nb[1] = NID * sizeof(int32_t); id2.nb[2] = id2.nb[1] * NT; id2.nb[3] = id2.nb[2]; id2.data = idv;
        auto mkop = [&](ggml_tensor * w_, std::vector<float> & out, const char * nm) {
            ggml_tensor t = make(GGML_OP_MUL_MAT_ID, GGML_TYPE_F32, R, NID, NT, nm);
            t.nb[1] = (size_t) R * sizeof(float); t.nb[2] = t.nb[1] * NID; t.nb[3] = t.nb[2] * NT; t.data = out.data();
            t.src[0] = w_; t.src[1] = &a2; t.src[2] = &id2;
            return t;
        };
        ggml_tensor opg = mkop(&wgt, og, "gate"), opu = mkop(&wut, ou, "up"), opu2 = mkop(&wut, ou2, "up-alone"), op6 = mkop(&w6t, ou2, "up-q6");
        for (ggml_tensor * w_ : { &wgt, &wut, &w6t }) {
            auto t_ = std::make_unique<tinfo_t>(); t_->name = w_->name; t_->repack = false; t_->node0 = 0;
            s.tensors.push_back(std::move(t_)); s.by_tensor[w_] = (int) s.tensors.size() - 1;
        }
        exec_prep_t pg, pu, pu_alone, p6;
        exec_prep_op(s, &opg, nullptr, 0, pg);
        exec_prep_op(s, &opu, nullptr, 1, pu, &pg);
        CHECK(pu.base == pg.base && pu.raw_q, "Q4_K gate + Q5_K up: the up op reads the gate op's quantised columns");
        bool own_dot = !pu.tasks.empty();
        for (const auto & t : pu.tasks) { own_dot = own_dot && t.dot == dot_b; }
        CHECK(own_dot, "the shared up op keeps its own (Q5_K) dot kernel, not the gate op's");
        // the same op prepared alone (no share): its own quantisation into its own buffer; every dot the same
        std::vector<float> snap((size_t) K * NT);
        memcpy(snap.data(), pg.base, snap.size() * sizeof(float));       // the shared columns, before slot 1's buffer is reused
        exec_prep_op(s, &opu2, nullptr, 1, pu_alone);
        CHECK(pu_alone.base != pg.base, "prepared alone, the up op quantises into its own buffer");
        auto results = [&](const exec_prep_t & p, const float * colbase_override) {
            std::vector<float> r;
            for (const auto & t : p.tasks) {
                for (int c = 0; c < t.ncol; c++) {
                    const char * col = t.cols[c];
                    if (colbase_override) { col = (const char *) colbase_override + (col - p.base); }
                    for (int64_t row = 0; row < t.rows; row++) {
                        float v; t.dot(K, &v, 0, t.w + (size_t) row * t.nb01, 0, col, 0, 1); r.push_back(v);
                    }
                }
            }
            return r;
        };
        const std::vector<float> rs = results(pu, snap.data()), ra = results(pu_alone, nullptr);
        CHECK(!rs.empty() && rs == ra, "shared and unshared up op give the same result for every expert row and token (exact)");
        bool hand = !ra.empty();
        {   // and the value is the hand-computed one: token t, pick k, expert e = ids[t][k], row r: 2 * sum(w * (3x + 0.5)) + 1
            size_t i = 0;
            for (const auto & t : pu_alone.tasks) {
                const int64_t e = (t.w - (const char *) wu.data()) / (ptrdiff_t) wut.nb[2];
                for (int c = 0; c < t.ncol; c++) {
                    const int64_t tok = (t.cols[c] - pu_alone.base) / (ptrdiff_t) pu_alone.stride_tok;
                    for (int64_t row = 0; row < t.rows; row++, i++) {
                        float r = 0;
                        for (int k = 0; k < K; k++) { r += wu[(size_t) ((e * R + row) * K + k)] * (av[(size_t) (tok * K + k)] * 3.0f + 0.5f) * 2.0f; }
                        hand = hand && std::fabs(ra[i] - (r + 1.0f)) <= 1e-3f * (1.0f + std::fabs(r));
                    }
                }
            }
        }
        CHECK(hand, "the result is the up kernel on the gate-quantised columns (hand-computed)");
        exec_prep_op(s, &opg, nullptr, 0, pg);
        exec_prep_op(s, &op6, nullptr, 1, p6, &pg);
        CHECK(p6.base != pg.base && p6.vdt == GGML_TYPE_Q8_0, "Q6_K up with another dot type (Q8_0 in the fakes): no share");
        g_traits_on = false;
    }

    printf("exec_scale_refusal_test: %s\n", fails ? "FAILED" : "PASS");
    return fails ? 1 : 0;
}
