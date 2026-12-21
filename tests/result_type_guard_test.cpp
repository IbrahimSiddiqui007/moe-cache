// PATCH-1336: since llama.cpp b13565 a MUL_MAT / MUL_MAT_ID result may be BF16 (ggml_set_compute_type). Every op the plugin computes writes F32,
// so dev_supports_op refuses an op whose result is not F32 (it stays with llama.cpp); a view, reshape or weight (op NONE) of any type is still accepted.
// No model, no GPU: the plugin is included whole, as in tests/unload_state_test.cpp.
//   g++ -std=c++17 -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Ithird_party/ggml-v4/include -Ithird_party/ggml-v4/src -Isrc tests/result_type_guard_test.cpp -o /tmp/result_type_guard_test -lpthread -ldl -no-pie -Wl,--unresolved-symbols=ignore-all && /tmp/result_type_guard_test
#include "../src/moe_cache_plugin.cpp"
#include <cstdio>

static int fails = 0;
#define CHECK(c, what) do { bool ok_ = (c); printf("  %s %s\n", ok_ ? "ok  " : "FAIL", what); fails += !ok_; } while (0)

extern "C" const char * ggml_version(void) { return "test"; }
extern "C" const char * ggml_commit(void) { return "test"; }
extern "C" const char * ggml_op_name(enum ggml_op) { return "test"; }

static ggml_tensor node(enum ggml_op op, enum ggml_type type) {
    ggml_tensor t;
    memset(&t, 0, sizeof(t));
    t.op = op; t.type = type;
    t.ne[0] = 64; t.ne[1] = 8; t.ne[2] = 4; t.ne[3] = 1;
    return t;
}

int main() {
    S().disabled = false;
    ggml_tensor glu_f32 = node(GGML_OP_GLU, GGML_TYPE_F32), glu_bf16 = node(GGML_OP_GLU, GGML_TYPE_BF16);
    ggml_tensor mmid_bf16 = node(GGML_OP_MUL_MAT_ID, GGML_TYPE_BF16);
    ggml_tensor view_bf16 = node(GGML_OP_VIEW, GGML_TYPE_BF16), none_q4 = node(GGML_OP_NONE, GGML_TYPE_Q4_K), resh_bf16 = node(GGML_OP_RESHAPE, GGML_TYPE_BF16);
    CHECK(dev_supports_op(nullptr, &glu_f32), "an F32 expert GLU is claimed (as before)");
    CHECK(!dev_supports_op(nullptr, &glu_bf16), "a BF16 GLU result is refused (the plugin writes F32)");
    CHECK(!dev_supports_op(nullptr, &mmid_bf16), "a BF16 MUL_MAT_ID result is refused");
    CHECK(dev_supports_op(nullptr, &view_bf16), "a BF16 view is still accepted");
    CHECK(dev_supports_op(nullptr, &resh_bf16), "a BF16 reshape is still accepted");
    CHECK(dev_supports_op(nullptr, &none_q4), "a quantized weight (op NONE) is still accepted");
    printf("result_type_guard_test: %s\n", fails ? "FAILED" : "PASS");
    return fails ? 1 : 0;
}
