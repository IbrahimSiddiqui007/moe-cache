// arch_kit_dump: run one prompt (token ids) through a GGUF with llama.cpp and write the logits of every position plus every
// graph tensor whose name matches a regex, for the logit-parity harness (patches/arch_kit/parity.py, TOOLS-1768).
//
//   arch_kit_dump --model M.gguf --tokens ids.txt --out DIR [--filter REGEX] [--threads N] [--device cpu|all]
//
// ids.txt: whitespace-separated token ids. DIR gets logits.f32 (n_tokens x n_vocab, row-major), <name>.f32 per tensor and
// index.json ({"name": {"shape": [rows, ..., ne0], "file": ...}}). Shapes are written slowest-first, so numpy reads them
// as-is: a ggml tensor with ne = [n_embd, n_tokens] becomes shape [n_tokens, n_embd].
//
// Exact conditions (forced, printed): CPU only (--device cpu, the default), n_gpu_layers 0, KV cache F32, flash attention off,
// no KQV or op offload, one sequence, n_batch = n_ubatch = n_ctx >= n_tokens (the whole prompt is one ubatch, so every
// probe holds every token), every position outputs logits, no warmup. A tensor name seen twice (a second ubatch or a
// re-used name) is an error, never an overwrite.

#include "common.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

struct dump_state {
    std::regex                    filter;
    std::string                   out_dir;
    std::map<std::string, std::vector<int64_t>> shapes;   // name -> shape slowest-first
    std::map<std::string, std::string>           types;
    std::set<std::string>         skipped;                // matched but not written (type), reported
    std::vector<std::string>      dup;                    // names seen twice
    std::vector<uint8_t>          buf;
    int64_t                       n_tokens = 0;
};

static float to_f32(const uint8_t * p, ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:  return *(const float *) p;
        case GGML_TYPE_F16:  return ggml_fp16_to_fp32(*(const ggml_fp16_t *) p);
        case GGML_TYPE_BF16: return ggml_bf16_to_fp32(*(const ggml_bf16_t *) p);
        default:             return 0.0f;
    }
}

static bool dump_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (dump_state *) user_data;
    const bool match = t->name[0] != '\0' && std::regex_search(t->name, st->filter);
    if (ask) {
        return match;   // ask for the data of matching nodes only (fewer scheduler splits)
    }
    if (!match) {
        return true;
    }
    const std::string name = t->name;
    if (st->shapes.count(name) || st->skipped.count(name)) {
        st->dup.push_back(name);
        return true;
    }
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) {
        st->skipped.insert(name);
        fprintf(stderr, "arch_kit_dump: not written (type %s): %s\n", ggml_type_name(t->type), t->name);
        return true;
    }
    const size_t nbytes = ggml_nbytes(t);
    const uint8_t * data;
    if (ggml_backend_buffer_is_host(t->buffer)) {
        data = (const uint8_t *) t->data;
    } else {
        st->buf.resize(nbytes);
        ggml_backend_tensor_get(t, st->buf.data(), 0, nbytes);
        data = st->buf.data();
    }
    // strided copy to a dense float array, ne0 fastest
    const int64_t n = ggml_nelements(t);
    std::vector<float> out((size_t) n);
    size_t k = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++)
    for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
    for (int64_t i1 = 0; i1 < t->ne[1]; i1++)
    for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
        out[k++] = to_f32(data + i3*t->nb[3] + i2*t->nb[2] + i1*t->nb[1] + i0*t->nb[0], t->type);
    }
    const std::string path = st->out_dir + "/" + name + ".f32";
    FILE * f = fopen(path.c_str(), "wb");
    if (!f || fwrite(out.data(), sizeof(float), out.size(), f) != out.size()) {
        fprintf(stderr, "arch_kit_dump: cannot write %s\n", path.c_str());
        exit(1);
    }
    fclose(f);
    int nd = ggml_n_dims(t);
    std::vector<int64_t> shape;
    for (int d = nd - 1; d >= 0; d--) {
        shape.push_back(t->ne[d]);
    }
    st->shapes[name] = shape;
    st->types[name]  = ggml_type_name(t->type);
    return true;
}

static void usage() {
    fprintf(stderr, "usage: arch_kit_dump --model M.gguf --tokens ids.txt --out DIR [--filter REGEX] [--threads N] [--device cpu|all]\n");
    exit(2);
}

int main(int argc, char ** argv) {
    std::string model_path, tokens_path, out_dir, device = "cpu";
    std::string filter = "^tok_embd_out$|^(attn_norm|Qcur_normed|Kcur_normed|kqv_out|attn_out|ffn_inp|ffn_norm|ffn_out|l_out)-[0-9]+$|^result_norm$|^result_output$";
    int threads = 4;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) usage(); return argv[++i]; };
        if      (a == "--model")   model_path  = next();
        else if (a == "--tokens")  tokens_path = next();
        else if (a == "--out")     out_dir     = next();
        else if (a == "--filter")  filter      = next();
        else if (a == "--threads") threads     = atoi(next().c_str());
        else if (a == "--device")  device      = next();
        else usage();
    }
    if (model_path.empty() || tokens_path.empty() || out_dir.empty() || (device != "cpu" && device != "all")) {
        usage();
    }

    std::vector<llama_token> ids;
    {
        std::ifstream in(tokens_path);
        long long v;
        while (in >> v) ids.push_back((llama_token) v);
    }
    if (ids.empty()) {
        fprintf(stderr, "arch_kit_dump: no token ids in %s\n", tokens_path.c_str());
        return 1;
    }

    dump_state st;
    st.filter   = std::regex(filter);
    st.out_dir  = out_dir;
    st.n_tokens = (int64_t) ids.size();

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t no_devs[1] = { nullptr };
    if (device == "cpu") {
        mp.devices      = no_devs;   // empty list: no offload device, the CPU backend only
        mp.n_gpu_layers = 0;
    } else {
        mp.n_gpu_layers = -1;
    }
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        fprintf(stderr, "arch_kit_dump: cannot load %s\n", model_path.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    for (llama_token id : ids) {
        if (id < 0 || id >= n_vocab) {
            fprintf(stderr, "arch_kit_dump: token id %d outside the vocab (%d)\n", id, n_vocab);
            return 1;
        }
    }

    const uint32_t n = (uint32_t) ids.size();
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = n;
    cp.n_batch         = n;
    cp.n_ubatch        = n;
    cp.n_seq_max       = 1;
    cp.n_threads       = threads;
    cp.n_threads_batch = threads;
    cp.type_k          = GGML_TYPE_F32;
    cp.type_v          = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv     = device != "cpu";
    cp.op_offload      = device != "cpu";
    cp.no_perf         = true;
    cp.cb_eval           = dump_cb;
    cp.cb_eval_user_data = &st;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "arch_kit_dump: cannot create the context\n");
        return 1;
    }
    if (llama_n_ubatch(ctx) < n || llama_n_ctx(ctx) < n) {
        fprintf(stderr, "arch_kit_dump: the context gave n_ctx %u n_ubatch %u for %u tokens: the prompt would split\n",
                llama_n_ctx(ctx), llama_n_ubatch(ctx), n);
        return 1;
    }
    fprintf(stderr, "arch_kit_dump: exact conditions: device %s, n_gpu_layers %d, KV F32, flash attention off, "
            "offload_kqv %d, op_offload %d, threads %d, n_ctx = n_batch = n_ubatch = %u, one sequence\n",
            device.c_str(), mp.n_gpu_layers, (int) cp.offload_kqv, (int) cp.op_offload, threads, n);

    common_batch batch(ctx);
    for (uint32_t i = 0; i < n; i++) {
        batch.add(ids[i], (llama_pos) i, 0, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        fprintf(stderr, "arch_kit_dump: decode failed\n");
        return 1;
    }
    if (!st.dup.empty()) {
        fprintf(stderr, "arch_kit_dump: FAIL: %zu tensor name(s) seen twice (first: %s): a second ubatch or a re-used name\n",
                st.dup.size(), st.dup[0].c_str());
        return 1;
    }

    {
        std::vector<float> logits((size_t) n * n_vocab);
        for (uint32_t i = 0; i < n; i++) {
            const float * l = llama_get_logits_ith(ctx, (int32_t) i);
            if (!l) {
                fprintf(stderr, "arch_kit_dump: no logits at position %u\n", i);
                return 1;
            }
            memcpy(logits.data() + (size_t) i * n_vocab, l, sizeof(float) * n_vocab);
        }
        const std::string path = out_dir + "/logits.f32";
        FILE * f = fopen(path.c_str(), "wb");
        if (!f || fwrite(logits.data(), sizeof(float), logits.size(), f) != logits.size()) {
            fprintf(stderr, "arch_kit_dump: cannot write %s\n", path.c_str());
            return 1;
        }
        fclose(f);
    }

    std::ostringstream js;
    js << "{\n  \"n_tokens\": " << n << ",\n  \"n_vocab\": " << n_vocab << ",\n  \"device\": \"" << device
       << "\",\n  \"threads\": " << threads << ",\n  \"tensors\": {";
    bool first = true;
    for (const auto & [name, shape] : st.shapes) {
        js << (first ? "\n" : ",\n") << "    \"" << name << "\": {\"type\": \"" << st.types[name] << "\", \"shape\": [";
        for (size_t d = 0; d < shape.size(); d++) js << (d ? ", " : "") << shape[d];
        js << "]}";
        first = false;
    }
    js << "\n  },\n  \"skipped\": [";
    first = true;
    for (const auto & s : st.skipped) { js << (first ? "" : ", ") << "\"" << s << "\""; first = false; }
    js << "]\n}\n";
    std::ofstream(out_dir + "/index.json") << js.str();
    fprintf(stderr, "arch_kit_dump: wrote %zu tensors + logits (%u x %d) to %s\n", st.shapes.size(), n, n_vocab, out_dir.c_str());

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
