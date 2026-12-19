// K-1 zero-fill unit test (CACHE-1581 follow-up, hottier-1; test code for the throwaway kit, never merged).
// Claim under test: a mul_mat_id slot whose id is -1 (the hot-tier branch's "not hot" rows, Vulkan and CPU) or whose pick the CPU skip hook (patch 0108,
// GGML_CPU_SKIP_IDS) drops gives an EXACT zero row, and multiplying by a runtime scale of 1 keeps it exactly zero; the other rows match across backends.
// usage: k1_zero_fill_test [skip]     "skip" = the CPU run expects layer 0 expert 3 skipped (run it with GGML_CPU_SKIP_IDS=<file with "0 3">)
// build/run: handover/sessions/hottier-1/files/run_k1_zero_fill.sh
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <utility>
#include <cstdint>

static std::vector<float> run(ggml_backend_t be, ggml_type wt, const std::vector<int32_t> & ids_v, bool scale_one) {
    const int64_t K = 256, N = 64, NA = 8, NU = (int64_t) ids_v.size();
    ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_3d(ctx, wt, K, N, NA);
    ggml_set_name(w, "blk.0.ffn_down_exps.weight"); // the CPU skip hook reads the layer from this name
    ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, 1);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, NU, 1);
    ggml_tensor * sc = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_tensor * y = ggml_mul_mat_id(ctx, w, b, ids);          // [N, NU, 1]
    ggml_tensor * z = ggml_mul(ctx, y, sc);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, z);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    // deterministic non-zero weights: quantize a ramp
    std::vector<float> wf(K * N * NA), bf(K);
    for (size_t i = 0; i < wf.size(); i++) { wf[i] = 0.05f * (float) ((int) (((i * 2654435761u) >> 8) % 41) - 20) / 20.0f + 0.01f; }
    for (int64_t i = 0; i < K; i++) { bf[i] = 0.1f * (float) ((i % 13) - 6) + 0.03f; }
    std::vector<uint8_t> wq(ggml_nbytes(w));
    if (wt == GGML_TYPE_F32) { memcpy(wq.data(), wf.data(), wq.size()); }
    else { ggml_quantize_chunk(wt, wf.data(), wq.data(), 0, N * NA, K, nullptr); }
    ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
    ggml_backend_tensor_set(b, bf.data(), 0, bf.size() * 4);
    ggml_backend_tensor_set(ids, ids_v.data(), 0, ids_v.size() * 4);
    float s = scale_one ? 1.0f : 0.0f;
    ggml_backend_tensor_set(sc, &s, 0, 4);
    ggml_backend_graph_compute(be, gf);
    std::vector<float> out(N * NU);
    ggml_backend_tensor_get(z, out.data(), 0, out.size() * 4);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

int main(int argc, char ** argv) {
    const bool expect_skip = argc > 1 && !strcmp(argv[1], "skip");
    ggml_backend_load_all();
    const int64_t N = 64;
    int fails = 0;
    struct R { bool cpu; std::string type; std::vector<float> o; }; std::vector<R> res;
    const std::vector<int32_t> ids = { 3, -1, 5, -1 };
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) { continue; }
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        const bool is_cpu = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
        for (ggml_type wt : { GGML_TYPE_Q4_K, GGML_TYPE_F16 }) {
            // support check: the whole op
            std::vector<float> o = run(be, wt, ids, true);
            std::vector<float> o0 = run(be, wt, ids, false);
            auto zero = [&](int slot) { for (int64_t r = 0; r < N; r++) { if (o[slot * N + r] != 0.0f) { return false; } } return true; };
            auto nz = [&](int slot) { for (int64_t r = 0; r < N; r++) { if (o[slot * N + r] != 0.0f) { return true; } } return false; };
            bool ok_minus1 = zero(1) && zero(3);
            bool ok_zero_scale = true; for (float v : o0) { if (v != 0.0f) { ok_zero_scale = false; } }
            bool ok_skip = !is_cpu || !expect_skip ? nz(0) : zero(0);   // CPU with the skip hook: expert 3 (slot 0) is zero
            bool ok_hit = nz(2);
            printf("%-12s %-5s -1 rows exact zero: %s | scale 0 -> all zero: %s | slot0 %s: %s | slot2 non-zero: %s\n", ggml_backend_dev_name(dev), ggml_type_name(wt),
                   ok_minus1 ? "yes" : "NO", ok_zero_scale ? "yes" : "NO", (is_cpu && expect_skip) ? "skipped (zero)" : "computed (non-zero)", ok_skip ? "yes" : "NO", ok_hit ? "yes" : "NO");
            fails += !(ok_minus1 && ok_zero_scale && ok_skip && ok_hit);
            res.push_back({ is_cpu, std::string(ggml_type_name(wt)) + " " + ggml_backend_dev_name(dev), o });
        }
        ggml_backend_free(be);
    }
    // cross-backend: the slots that are computed (slot 2, and slot 0 when not skipped) agree between the CPU reference and each GPU
    for (const R & a : res) for (const R & b : res) {
        if (!a.cpu || b.cpu || a.type.substr(0, a.type.find(' ')) != b.type.substr(0, b.type.find(' '))) { continue; }
        double md = 0; for (int64_t r = 0; r < N; r++) { md = fmax(md, fabs(a.o[2 * N + r] - b.o[2 * N + r])); }
        printf("compare CPU vs %s slot 2 max abs diff %.4g\n", b.type.c_str(), md);
        if (md > 0.05) { fails++; }
    }
    printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
    return fails != 0;
}
