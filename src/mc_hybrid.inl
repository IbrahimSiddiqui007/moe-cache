// moe-cache plugin part: hybrid hit/miss (GPU bank + CPU).
// Included by moe_cache_plugin.cpp (one translation unit); not compiled on its own.

namespace {

// ---- hybrid (MOE_CACHE_HYBRID=MiB, experimental, not token-identical): GPU computes the picks whose expert is in its bank, the CPU the rest, at the same time ----
// The bank holds the most used experts of the usage profile (static for now). Nothing is uploaded per token: only the activation and the remapped ids go up,
// the bank's partial outputs come back and replace those picks' columns of the down projection's output.
void hybrid_upload(moe_cache_backend_ctx * c, state_t & s) {
    for (auto & h : c->hb) {
        const tinfo_t & ti = *s.tensors[(size_t) h.first];
        ggml_tensor * bank = h.second.first;
        for (size_t e = 0; e < h.second.second.size(); e++) {
            const int sl = h.second.second[e];
            if (sl < 0) {
                continue;
            }
            const char * src = ti.data + e * ti.nb2;
            gpu_cache_ensure(src, bank->nb[2]);
            ggml_backend_tensor_set(bank, src, (size_t) sl * bank->nb[2], bank->nb[2]);
        }
    }
}

void hybrid_drop(moe_cache_backend_ctx * c, state_t & s, bool quiet = false) {
    hybrid_pg_clear(c);                // persistent graphs point into the bank
    ggml_backend_buffer_free(c->hb_buf);
    c->hb_buf = nullptr;
    c->hb_dropped = true;
    for (auto & h : c->hb) {
        h.second.first->data = nullptr;
        h.second.first->buffer = nullptr;
    }
    const bool first = s.hyb_drops++ == 0;
    if (!quiet && first) {
        fprintf(stderr, "njae: hybrid: bank freed so a long prompt can use the GPU; it is loaded again when decoding starts\n");
    }
}

bool hybrid_init(moe_cache_backend_ctx * c, state_t & s);

void hybrid_adapt_setup(moe_cache_backend_ctx * c, state_t & s) {
    c->hbl.clear();
    c->hb_first = -1;
    c->hb_tok = 0;
    if (const char * v = njae_getenv("MOE_CACHE_HYBRID_ADAPT")) {
        c->ad_every = atoi(v);
        const char * k = strchr(v, ',');
        if (k) {
            c->ad_swaps = atoi(k + 1);
        }
    }
    if (c->ad_every <= 0 || c->ad_swaps <= 0) {
        c->ad_every = 0;
        return;
    }
    if (const char * v = njae_getenv("MOE_CACHE_HYBRID_DUEL")) {
        c->duel_w = std::max(0, atoi(v));
    }
    c->duel.clear();
    c->ha_cur = c->hb_cur = 0;
    for (auto & h : c->hb) {
        const tinfo_t & ti = *s.tensors[(size_t) h.first];
        auto & L = c->hbl[ti.layer];
        L.tidx.push_back(h.first);
        if (L.slot_exp.empty()) {
            L.slot_exp.assign((size_t) h.second.first->ne[2], -1);
            for (size_t e = 0; e < h.second.second.size(); e++) {
                if (h.second.second[e] >= 0) {
                    L.slot_exp[(size_t) h.second.second[e]] = (int) e;
                }
            }
            L.score.assign(L.slot_exp.size(), 0.0f);
            L.miss.assign(h.second.second.size(), 0.0f);
            L.base.assign(h.second.second.size(), 0);
            for (size_t e = 0; e < h.second.second.size(); e++) {
                L.base[e] = h.second.second[e] >= 0;
            }
        }
    }
    c->hb_first = c->hbl.empty() ? -1 : c->hbl.begin()->first;
}

// upload expert e of this layer into bank slot sl (all its weight tensors) and update the slot maps
void hybrid_put(moe_cache_backend_ctx * c, state_t & s, moe_cache_backend_ctx::hb_layer_t & L, int sl, int e) {
    const int old = L.slot_exp[(size_t) sl];
    for (int t : L.tidx) {
        const tinfo_t & ti = *s.tensors[(size_t) t];
        auto & h = c->hb[t];
        const char * src = ti.data + (size_t) e * ti.nb2;
        const auto q0 = std::chrono::steady_clock::now();
        gpu_cache_ensure(src, h.first->nb[2]);
        const auto q1 = std::chrono::steady_clock::now();
        ggml_backend_tensor_set(h.first, src, (size_t) sl * h.first->nb[2], h.first->nb[2]);
        const auto q2 = std::chrono::steady_clock::now();
        s.hyb_ens_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(q1 - q0).count();
        s.hyb_set_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(q2 - q1).count();
        if (old >= 0) {
            h.second[(size_t) old] = -1;
        }
        h.second[(size_t) e] = sl;
    }
    L.slot_exp[(size_t) sl] = e;
}

// between two tokens (the GPU is idle): the most missed experts replace the coldest bank expert of their own layer when they were used more often
void hybrid_adapt(moe_cache_backend_ctx * c, state_t & s) {
    const auto t0 = std::chrono::steady_clock::now();
    const float dec = powf(0.97f, (float) c->ad_every);
    if (c->duel_w > 0) {
        int sa = 0, sb = 0;
        for (const auto & d : c->duel) {
            sa += d.first;
            sb += d.second;
        }
        if (sa < sb) {
            // the profile's bank would have served more: bring profile experts back in place of adapted ones (lowest score first), no new swaps
            int done = 0;
            for (auto & lv : c->hbl) {
                auto & L = lv.second;
                for (float & sc : L.score) {
                    sc *= dec;
                }
                std::fill(L.miss.begin(), L.miss.end(), 0.0f);
                if (done >= c->ad_swaps) {
                    continue;
                }
                std::vector<char> in(L.base.size(), 0);
                for (int e : L.slot_exp) {
                    if (e >= 0) {
                        in[(size_t) e] = 1;
                    }
                }
                std::vector<std::pair<double, int>> want;     // profile experts missing from the bank, most used first
                for (size_t e = 0; e < L.base.size(); e++) {
                    if (L.base[e] && !in[e]) {
                        want.emplace_back(-s.learned.at(lv.first, (int) e), (int) e);
                    }
                }
                std::sort(want.begin(), want.end());
                for (const auto & w : want) {
                    if (done >= c->ad_swaps) {
                        break;
                    }
                    int cold = -1;
                    for (size_t sl = 0; sl < L.slot_exp.size(); sl++) {
                        const int e = L.slot_exp[sl];
                        if (e >= 0 && !L.base[(size_t) e] && (cold < 0 || L.score[sl] < L.score[(size_t) cold])) {
                            cold = (int) sl;
                        }
                    }
                    if (cold < 0) {
                        break;
                    }
                    hybrid_put(c, s, L, cold, w.second);
                    L.score[(size_t) cold] = 0.0f;
                    done++;
                }
            }
            s.hyb_swaps += (uint64_t) done;
            s.hyb_reverts += (uint64_t) done;
            s.hyb_swap_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
            return;
        }
    }
    std::vector<std::tuple<float, int, int>> cand;          // misses, layer, expert
    for (auto & lv : c->hbl) {
        auto & L = lv.second;
        for (float & sc : L.score) {
            sc *= dec;
        }
        for (size_t e = 0; e < L.miss.size(); e++) {
            if (L.miss[e] >= 2.0f) {
                cand.emplace_back(L.miss[e], lv.first, (int) e);
            }
        }
    }
    std::sort(cand.begin(), cand.end(), [](const auto & x, const auto & y) { return std::get<0>(x) > std::get<0>(y); });
    int done = 0;
    for (const auto & cd : cand) {
        if (done >= c->ad_swaps) {
            break;
        }
        auto & L = c->hbl[std::get<1>(cd)];
        const int e = std::get<2>(cd);
        int cold = -1;
        float best = 0.0f;
        for (size_t sl = 0; sl < L.slot_exp.size(); sl++) {
            const float v = L.score[sl] + 0.001f * (float) s.learned.at(std::get<1>(cd), L.slot_exp[sl]);
            if (cold < 0 || v < best) {
                cold = (int) sl;
                best = v;
            }
        }
        if (cold < 0 || L.score[(size_t) cold] >= std::get<0>(cd)) {
            continue;
        }
        hybrid_put(c, s, L, cold, e);
        L.score[(size_t) cold] = std::get<0>(cd);
        done++;
    }
    for (auto & lv : c->hbl) {
        std::fill(lv.second.miss.begin(), lv.second.miss.end(), 0.0f);
    }
    s.hyb_swaps += (uint64_t) done;
    s.hyb_swap_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

// PLUGIN-1430 (critic f4fdfd51): a throw out of hybrid_init / hybrid_reload (a Vulkan allocation on a full card, the adaptive setup) can leave the bank half built: persistent
// graphs pointing into it, the bank buffer still holding VRAM, the bank tensors pointing at it. The guard's catch calls this: everything is released, the bank is never tried again.
void hybrid_unwind(moe_cache_backend_ctx * c) {
    hybrid_pg_clear(c);
    if (c->hb_buf) {
        ggml_backend_buffer_free(c->hb_buf);
        c->hb_buf = nullptr;
    }
    for (auto & h : c->hb) {
        h.second.first->data = nullptr;
        h.second.first->buffer = nullptr;
    }
    c->hb_dropped = false;
    c->hybrid_failed = true;
}

// Same bank as before the long prompt: release the long-prompt block's GPU buffer first (it holds about one layer of experts), then upload the bank again.
bool hybrid_reload(moe_cache_backend_ctx * c, state_t & s) {
    const auto t0 = std::chrono::steady_clock::now();
    c->hb_dropped = false;
    for (auto & tm : c->tmpls) {        // PLUGIN-1404: kept block graphs were allocated from the allocator buffer freed next
        ggml_free(tm.ctx);
    }
    c->tmpls.clear();
    ggml_gallocr_free(c->galloc);
    c->galloc = nullptr;                // a throw from the allocator below must not leave the freed pointer for the next block or the teardown
    c->galloc = ggml_gallocr_new(block_buft(c->gpu));
    c->hb_buf = ggml_backend_alloc_ctx_tensors(c->hb_ctx, c->gpu);
    if (!c->hb_buf) {
        fprintf(stderr, "njae: hybrid: the bank no longer fits after a long prompt: choosing a smaller one\n");
        c->hb_tried = false;
        return hybrid_init(c, s);
    }
    try {
        hybrid_upload(c, s);
    } catch (...) {                     // PLUGIN-1404: a throw midway leaves a half-filled bank: never offer it, and do not try the bank again
        hybrid_drop(c, s, true);         // quiet: its "loaded again" line would say the opposite
        c->hb_dropped = false;
        c->hybrid_failed = true;
        fprintf(stderr, "njae: hybrid: the bank upload threw: the bank is dropped and not used any more\n");
        return false;
    }
    s.hyb_reloads++;
    s.hyb_reload_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

// "Was --hybrid / MOE_CACHE_HYBRID asked for" (AUD-004): the same answer hybrid_init gives, not a second parse.
bool hybrid_requested() {
    static const bool on = mcenv::hybrid_mib(njae_getenv("MOE_CACHE_HYBRID")) > 0;
    return on;
}

bool hybrid_init(moe_cache_backend_ctx * c, state_t & s) {
    if (c->hb_tried) {
        if (!c->hb_buf && c->hb_dropped) {
            return hybrid_reload(c, s);
        }
        return c->hb_buf != nullptr;
    }
    c->hb_tried = true;
    const char * env = njae_getenv("MOE_CACHE_HYBRID");
    size_t mib = mcenv::hybrid_mib(env);
    if (!mib) {
        return false;
    }
    if (!s.gpu_dev || c->gpu_failed) {         // LAUNCHER-1798 (rule 8): asked for, so a run without the bank says why (hb_tried makes this once per run)
        // the plugin picks its GPU device only for its long-prompt GPU block (gpu_min_tokens > 0); when that block is off the line names the source the
        // rule recorded (mc_env.h gpu_min_tokens_rule / mc_state.inl --split-mode none), never a guessed cause (critic 59f55ce8 F1)
        std::string why;
        if (c->gpu_failed) {
            why = "the GPU path failed earlier in this run";
        } else if (s.gpu_min_tokens == 0) {
            why = std::string("no GPU device was picked: the plugin picks one only for its long-prompt GPU block, which is off here (source: ") + s.gpu_min_src +
                  (s.gpu_pick_why.empty() ? std::string("") : "; " + s.gpu_pick_why) + ")";
        } else {
            why = s.gpu_pick_why.empty() ? std::string("no usable GPU device (no GPU, or --device none)") : "no usable GPU device (" + s.gpu_pick_why + ")";
        }
        fprintf(stderr, "njae: hybrid: asked for (NJAE_HYBRID) but %s, so this run goes without it\n", why.c_str());
        return false;
    }
    {
        // never more than the GPU has free, minus room for llama.cpp's own buffers that come later (auto = all of that)
        size_t fr = 0, tot = 0;
        ggml_backend_dev_memory(s.gpu_dev, &fr, &tot);
        const size_t keep = (size_t) 600 << 20;
        const size_t avail = fr > keep ? (fr - keep) >> 20 : 0;
        if (mib > avail) {
            mib = avail;
        }
        if (mib < 256) {
            fprintf(stderr, "njae: hybrid: only %zu MiB of GPU memory free, no bank\n", fr >> 20);
            return false;
        }
    }
    if (s.learned.n_exp == 0) {
        fprintf(stderr, "njae: hybrid: no usage profile (run njae-learn or use the model once), so no bank\n");
        return false;
    }
    if (!c->gpu) {
        c->gpu = ggml_backend_dev_init(s.gpu_dev, nullptr);
        if (!c->gpu) {
            c->gpu_failed = true;
            return false;
        }
        c->galloc = ggml_gallocr_new(block_buft(c->gpu));
    }
    std::map<int, size_t> layer_bytes;                        // all expert tensors of one layer, for one expert
    for (const auto & tp : s.tensors) {
        if (tp->layer >= 0 && !tp->repack && tp->tensor && !s.input_scaled_layers.count(tp->layer)) {      // ENGINE-1652 F1 (old N7), 2.1: no bank for layers with input scales
            layer_bytes[tp->layer] += tp->nb2;                                                                   // (weight scales are gathered per bank slot: hybrid_group)
        }
    }
    if (layer_bytes.empty() && !s.input_scaled_layers.empty()) {
        fprintf(stderr, "njae: hybrid: every expert layer carries input scales, so no bank\n");
        return false;
    }
    std::vector<std::tuple<double, int, int>> cand;
    for (const auto & lb : layer_bytes) {
        for (int e = 0; e < s.learned.n_exp; e++) {
            const double n = s.learned.at(lb.first, e);
            if (n > 0) {
                cand.emplace_back(n, lb.first, e);
            }
        }
    }
    std::sort(cand.begin(), cand.end(), [](const auto & x, const auto & y) { return std::get<0>(x) > std::get<0>(y); });
    for (;; mib = mib * 85 / 100) {   // allocation failed: try again with 85 % until it fits or gets too small
    if (mib < 256) {
        fprintf(stderr, "njae: hybrid: could not allocate a bank on the GPU\n");
        return false;
    }
    std::map<int, std::vector<int>> chosen;
    size_t used = 0, n_exp = 0;
    const size_t budget = mib << 20;
    for (const auto & cd : cand) {
        const size_t b = layer_bytes[std::get<1>(cd)];
        if (used + b > budget) {
            continue;
        }
        chosen[std::get<1>(cd)].push_back(std::get<2>(cd));
        used += b;
        n_exp++;
    }
    if (c->hb_ctx) {
        hybrid_pg_clear(c);
        ggml_free(c->hb_ctx);
        c->hb.clear();
    }
    ggml_init_params ip = { ggml_tensor_overhead() * (s.tensors.size() + 1), nullptr, true };
    c->hb_ctx = ggml_init(ip);
    if (!c->hb_ctx) {                      // AUD-026
        fprintf(stderr, "njae: hybrid: could not create the tensor context: no bank\n");
        return false;
    }
    // v0.4.3 (NJAE_GPU_L2_SLAB=1, opt-in): pack hottest layers contiguously at the front of c->hb_buf
    // so modern GPUs with 48-96+ MiB L2 / Infinity Cache keep the hottest experts on-chip.
    static const bool l2_slab_on = mcenv::env_on("MOE_CACHE_GPU_L2_SLAB");
    std::vector<size_t> t_order;
    t_order.reserve(s.tensors.size());
    for (size_t i = 0; i < s.tensors.size(); i++) {
        const tinfo_t & ti = *s.tensors[i];
        if (chosen.count(ti.layer) && !ti.repack && ti.tensor) {
            t_order.push_back(i);
        }
    }
    mcgpucache::gpu_l2_info_t l2_info;
    if (l2_slab_on && s.gpu_dev) {
        const char * ov = njae_getenv("MOE_CACHE_GPU_L2_MIB");
        const size_t ov_mib = (ov && atoi(ov) > 0) ? (size_t) atoi(ov) : 0;
        l2_info = mcgpucache::detect_gpu_l2(ggml_backend_dev_description(s.gpu_dev), ov_mib);
        if (l2_info.hot_slab_mib > 0) {
            std::map<int, double> layer_heat;
            for (const auto & ch : chosen) {
                double hsum = 0.0;
                for (int e : ch.second) { hsum += s.learned.at(ch.first, e); }
                layer_heat[ch.first] = hsum;
            }
            std::stable_sort(t_order.begin(), t_order.end(), [&](size_t a, size_t b) {
                return layer_heat[s.tensors[a]->layer] > layer_heat[s.tensors[b]->layer];
            });
        }
    }
    for (size_t i : t_order) {
        const tinfo_t & ti = *s.tensors[i];
        auto it = chosen.find(ti.layer);
        const ggml_tensor * t = ti.tensor;
        ggml_tensor * bank = ggml_new_tensor_3d(c->hb_ctx, t->type, t->ne[0], t->ne[1], (int64_t) it->second.size());
        std::vector<int> slot((size_t) ti.n_expert, -1);
        for (size_t k = 0; k < it->second.size(); k++) {
            if (it->second[k] < ti.n_expert) {
                slot[(size_t) it->second[k]] = (int) k;
            }
        }
        c->hb[(int) i] = { bank, slot };
    }
    c->hb_buf = ggml_backend_alloc_ctx_tensors(c->hb_ctx, c->gpu);
    if (!c->hb_buf) {
        continue;
    }
    try {
        hybrid_upload(c, s);
    } catch (...) {                     // PLUGIN-1404: a throw midway leaves a half-filled bank: never offer it, and do not try the bank again
        hybrid_drop(c, s, true);         // quiet: its "loaded again" line would say the opposite
        c->hb_dropped = false;
        c->hybrid_failed = true;
        fprintf(stderr, "njae: hybrid: the bank upload threw: the bank is dropped and not used any more\n");
        return false;
    }
    hybrid_adapt_setup(c, s);
    fprintf(stderr, "njae: hybrid: GPU bank of %zu experts in %zu layers (%.0f MiB), chosen from the usage profile (approximate: not token-identical with stock)\n",
            n_exp, chosen.size(), used / 1048576.0);
    if (l2_slab_on && l2_info.hot_slab_mib > 0) {
        fprintf(stderr, "njae: hybrid: GPU L2/Infinity-Cache hot slab ordered first (~%zu MiB target of %zu MiB detected, tier=%s)\n",
                l2_info.hot_slab_mib, l2_info.l2_mib, l2_info.tier);
        const char * dev_name = s.gpu_dev ? ggml_backend_dev_name(s.gpu_dev) : nullptr;
        if (dev_name && std::strncmp(dev_name, "CUDA", 4) == 0) {
            const int cuda_ord = (dev_name[4] >= '0' && dev_name[4] <= '9') ? atoi(dev_name + 4) : 0;
            void * base_ptr = ggml_backend_buffer_get_base(c->hb_buf);
            const size_t pin_want = std::min<size_t>(l2_info.hot_slab_mib << 20, ggml_backend_buffer_get_size(c->hb_buf));
            const auto pin_res = mcgpucache::try_cuda_l2_pin(base_ptr, pin_want, cuda_ord);
            if (pin_res.pinned) {
                fprintf(stderr, "njae: hybrid: pinned %.1f MiB of hot-expert slab in CUDA%d L2 via cudaAccessPolicyWindow\n",
                        pin_res.pinned_bytes / 1048576.0, cuda_ord);
            }
        }
    }
    return true;
    }
}

// One expert block (gate, up, activation, down: MUL_MAT_ID / GLU nodes sharing the same ids) starting at node `first`. Returns false to leave it to the executor.
// returns true = the group is done; false = not done here (the caller computes it again on the CPU path) when fst stays SUCCESS, or a failure (ENGINE-1971) when fst is set
bool hybrid_group(moe_cache_backend_ctx * c, state_t & s, ggml_cgraph * cg, int first, int & last_out, enum ggml_status & fst) {
    auto tp = std::chrono::steady_clock::now();
    uint64_t ph[7] = {};
    auto lap = [&](int i) {
        const auto now = std::chrono::steady_clock::now();
        ph[i] += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(now - tp).count();
        tp = now;
    };
    const int n_all = ggml_graph_n_nodes(cg);
    const ggml_tensor * ids = ggml_graph_node(cg, first)->src[2];
    std::vector<ggml_tensor *> seg;
    for (int j = first; j < n_all; j++) {
        ggml_tensor * n = ggml_graph_node(cg, j);
        if ((n->op == GGML_OP_MUL_MAT_ID && n->src[2] == ids) || n->op == g_op_glu) {
            seg.push_back(n);
        } else {
            break;
        }
    }
    while (!seg.empty() && seg.back()->op != GGML_OP_MUL_MAT_ID) {
        seg.pop_back();
    }
    if (seg.size() < 2 || !ggml_is_contiguous(seg.back()) || seg.back()->type != GGML_TYPE_F32) {
        return false;
    }
    const std::vector<int> * slot = nullptr;
    bool has_bank_scale = false;           // ENGINE-1652 2.1: a weight scale to gather per bank slot (no persistent graph then: its inputs are uploaded as they are)
    for (ggml_tensor * n : seg) {
        if (n->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        auto it = s.by_tensor.find(n->src[0]);
        if (it == s.by_tensor.end() || !c->hb.count(it->second)) {
            return false;
        }
        if (mcscale::expert_scale(n, GGML_OP_MUL_MAT_ID) && !mcscale::bank_scale_ok(n, GGML_TYPE_F32)) {
            // ENGINE-1652: the bank's ids are bank slots. A per-expert weight scale is gathered per slot below (2.1); any other per-expert scale (scale_b,
            // a scale of another type or shape) would be read at the slot number, not the expert's: the executor (or llama.cpp's CPU path) runs it
            static std::atomic<int> said_scale{0};
            if (said_scale++ == 0) {
                fprintf(stderr, "njae: hot-expert bank: layers whose experts carry input scales or scales of another shape run on the CPU\n");
            }
            return false;
        }
        if (mcscale::expert_scale(n, GGML_OP_MUL_MAT_ID) && n->src[3] && !scale_on_host(n->src[3])) {
            static std::atomic<int> said_dev{0};     // main 12-25 (rule 8): say why, once
            if (said_dev++ == 0) {
                fprintf(stderr, "njae: hot-expert bank: the weight scale of %s is not in host memory: its layer runs without the bank\n", n->name);
            }
            return false;      // critic e6b7fc42 F6: the per-slot gather reads the scale on the host; a scale held on a device stays with the executor's refusal too
        }
        has_bank_scale = has_bank_scale || mcscale::expert_scale(n, GGML_OP_MUL_MAT_ID);
        slot = &c->hb[it->second].second;
    }
    const int64_t n_used = ids->ne[0], n_tok = ids->ne[1];
    const int layer = s.tensors[(size_t) s.by_tensor.at(seg[0]->src[0])]->layer;
    moe_cache_backend_ctx::hb_layer_t * L = nullptr;
    if (c->ad_every > 0) {
        if (layer == c->hb_first) {
            if (c->duel_w > 0 && c->hb_tok > 0) {      // one token has passed: keep its real and shadow hits for the comparison
                c->duel.emplace_back(c->ha_cur, c->hb_cur);
                if ((int) c->duel.size() > c->duel_w) {
                    c->duel.pop_front();
                }
            }
            c->ha_cur = c->hb_cur = 0;
            if (++c->hb_tok % (uint64_t) c->ad_every == 0) {
                hybrid_adapt(c, s);
            }
        }
        auto lt = c->hbl.find(layer);
        L = lt != c->hbl.end() ? &lt->second : nullptr;
    }
    std::vector<char> hit((size_t) (n_used * n_tok), 0);
    std::vector<int32_t> rid((size_t) (n_used * n_tok), 0);
    int64_t n_hit = 0;
    for (int64_t t = 0; t < n_tok; t++) {
        for (int64_t u = 0; u < n_used; u++) {
            const int32_t e = *(const int32_t *) ((const char *) ids->data + u * ids->nb[0] + t * ids->nb[1]);
            const int sl = (e >= 0 && (size_t) e < slot->size()) ? (*slot)[(size_t) e] : -1;
            if (sl >= 0) {
                hit[(size_t) (t * n_used + u)] = 1;
                rid[(size_t) (t * n_used + u)] = sl;
                n_hit++;
                if (L) {
                    L->score[(size_t) sl] += 1.0f;
                    c->ha_cur++;
                }
            } else if (L && e >= 0 && (size_t) e < L->miss.size()) {
                L->miss[(size_t) e] += 1.0f;
            }
            if (L && e >= 0 && (size_t) e < L->base.size() && L->base[(size_t) e]) {
                c->hb_cur++;
            }
        }
    }
    if (n_hit == 0) {
        return false;
    }
    lap(0);
    // idea D24 (MOE_CACHE_HYBRID_COMPACT=1, default off): when some picks miss, the GPU graph gets only the hit picks as rows (1 x R, ids = their slots, one input row
    // each) instead of all picks with the misses pointed at slot 0, and only those rows are read back. Same weights times the same input row per hit pick.
    static const bool hcompact = mcenv::env_on("MOE_CACHE_HYBRID_COMPACT");
    bool compact = hcompact && n_hit < n_used * n_tok;
    std::vector<std::pair<int32_t, int32_t>> hrows;          // (token, pick) of each hit
    std::vector<int32_t> crid;
    if (compact) {
        std::unordered_set<const ggml_tensor *> in_seg(seg.begin(), seg.end());
        for (ggml_tensor * n : seg) {
            if (n->ne[1] != n_used || n->ne[2] != n_tok || n->ne[3] != 1) { compact = false; }
            for (int k = 0; compact && k < GGML_MAX_SRC; k++) {
                const ggml_tensor * src = n->src[k];
                if (!src || in_seg.count(src)) { continue; }
                if (!(n->op == GGML_OP_MUL_MAT_ID && (k == 0 || k == 2 || (k == 1 && src->type == GGML_TYPE_F32 && src->nb[0] == sizeof(float) && src->ne[2] == n_tok &&
                                                                         src->ne[3] == 1 && (src->ne[1] == 1 || src->ne[1] == n_used))))) {
                    compact = false;
                }
            }
        }
        if (compact) {
            for (int64_t t = 0; t < n_tok; t++) {
                for (int64_t u = 0; u < n_used; u++) {
                    if (hit[(size_t) (t * n_used + u)]) {
                        hrows.emplace_back((int32_t) t, (int32_t) u);
                        crid.push_back(rid[(size_t) (t * n_used + u)]);
                    }
                }
            }
        }
    }
    const int64_t R = (int64_t) hrows.size();
    // MOE_CACHE_HYBRID_PERSIST=1 (default off): the graph of this layer's block is built once and reused while the block has the same shape (see hb_pg_t)
    static const bool persist = mcenv::env_on("MOE_CACHE_HYBRID_PERSIST");
    const bool use_pg = persist && !compact && !has_bank_scale;
    std::vector<int64_t> sig;
    moe_cache_backend_ctx::hb_pg_t * pg = nullptr;
    bool pg_rebuilt = false;            // ENGINE-2019: the kept graph of this shape is built again (inputs changed, or the test switch): not a new shape
    if (use_pg) {
        sig.push_back(n_used); sig.push_back(n_tok);
        // ENGINE-1973 (Codex ded466e7 #5): types and shapes alone let a graph whose inputs are shared one call and distinct the next reuse the wrong pairing;
        // each source also records WHICH tensor it is (a segment node: -(its index + 2), else the order the build first meets it), and each node its op params
        std::unordered_map<const ggml_tensor *, int64_t> ord;
        for (size_t j = 0; j < seg.size(); j++) { ord[seg[j]] = -(int64_t) j - 2; }
        int64_t n_ext = 0;
        for (ggml_tensor * n : seg) {
            sig.push_back(n->op); sig.push_back(n->type);
            for (int k = 0; k < GGML_MAX_DIMS; k++) { sig.push_back(n->ne[k]); }
            for (size_t p = 0; p < sizeof(n->op_params) / sizeof(n->op_params[0]); p++) { sig.push_back(n->op_params[p]); }
            for (int k = 0; k < GGML_MAX_SRC; k++) {
                const ggml_tensor * src = n->src[k];
                sig.push_back(src ? (int64_t) src->type * 8 + src->ne[0] : -1);
                if (src) { auto oi = ord.find(src); if (oi == ord.end()) { oi = ord.emplace(src, n_ext++).first; } sig.push_back(oi->second); }
                if (src && n->op == GGML_OP_MUL_MAT_ID && k == 0) { sig.push_back(c->hb.at(s.by_tensor.at(src)).first->ne[2]); sig.push_back(s.by_tensor.at(src)); }
                if (src) { for (int d = 1; d < GGML_MAX_DIMS; d++) { sig.push_back(src->ne[d]); } sig.push_back((int64_t) ggml_is_contiguous(src)); }
            }
        }
        auto it = c->hpg.find(layer);
        if (it != c->hpg.end() && it->second.g && it->second.sig == sig) {
            pg = &it->second;
        }
    }
    // the GPU graph: same nodes, weights replaced by the bank, ids by the slots (misses point at slot 0; their columns are not used)
    ggml_context * ctx = nullptr;
    std::unordered_map<const ggml_tensor *, ggml_tensor *> clone;
    std::vector<std::pair<const ggml_tensor *, ggml_tensor *>> uploads;
    struct scale_up_t { const ggml_tensor * src; ggml_tensor * dst; int dim; const std::vector<int> * slot; };
    std::vector<scale_up_t> scale_ups;       // ENGINE-1652 2.1: per-slot weight scales (filled from the slot map below)
    ggml_tensor * gids = nullptr, * gout = nullptr;
    ggml_cgraph * g = nullptr;
    ggml_gallocr_t own_ga = nullptr;
    auto release = [&]() {                  // drop whatever this call built or reused (a persistent graph goes back to be built again)
        if (use_pg && c->hpg.count(layer)) {
            auto & e = c->hpg[layer];
            if (e.ga) { ggml_gallocr_free(e.ga); }
            if (e.ctx) { ggml_free(e.ctx); }
            c->hpg.erase(layer);
            ctx = nullptr;
        } else if (ctx) {
            ctx_free(c, ctx);
            ctx = nullptr;
        }
    };
    if (pg) {
        // reuse: pair this call's source tensors with the graph's input tensors in the order the build met them
        gids = pg->gids; gout = pg->gout; g = pg->g;
        std::unordered_set<const ggml_tensor *> in_seg(seg.begin(), seg.end()), seen;
        size_t k_in = 0;
        bool pg_bad = false;
        for (ggml_tensor * n : seg) {
            for (int k = 0; k < GGML_MAX_SRC && !pg_bad; k++) {
                const ggml_tensor * src = n->src[k];
                if (!src || in_seg.count(src) || (n->op == GGML_OP_MUL_MAT_ID && (k == 0 || k == 2)) || !seen.insert(src).second) {
                    continue;
                }
                // ENGINE-1973: never index past the graph's inputs, and an input must still hold this source's type and size
                ggml_tensor * gi = k_in < pg->in.size() ? pg->in[k_in] : nullptr;
                if (!gi || gi->type != src->type || ggml_nelements(gi) != ggml_nelements(src)) {
                    pg_bad = true;
                    break;
                }
                k_in++;
                uploads.emplace_back(src, gi);
            }
        }
        if (!pg_bad && mcreadfail::hyb_pg_bad_inject_now()) {
            pg_bad = true;              // test switch MOE_CACHE_TEST_HYB_PG_BAD (CI only)
        }
        if (pg_bad || k_in != pg->in.size()) {      // the kept graph does not fit this call: it is built again (the old entry is freed when the new one replaces it)
            s.hyb_pg_rebuilds++;
            pg_rebuilt = true;
            uploads.clear();
            pg = nullptr;
        }
    }
    if (!pg) {
        const size_t n_slots = mcctx::slots(seg.size(), GGML_MAX_SRC);           // CACHE-988: worst case from the real node count
        ggml_init_params ip = { mcctx::bytes(n_slots, ggml_tensor_overhead(), ggml_graph_overhead_custom(n_slots, false)) + gpu_dep_bytes(n_slots), nullptr, true };
        ctx = ctx_new(c, ip);
        if (!ctx) {
            return false;
        }
        gids = compact ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, R) : ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        if (!gids) {
            ctx_free(c, ctx);
            return false;
        }
        ggml_set_input(gids);
        for (ggml_tensor * n : seg) {
            int64_t nne[GGML_MAX_DIMS] = { n->ne[0], n->ne[1], n->ne[2], n->ne[3] };
            if (compact) { nne[1] = 1; nne[2] = R; }
            ggml_tensor * nn = ggml_new_tensor(ctx, n->type, GGML_MAX_DIMS, nne);
            if (!nn) {
                ctx_free(c, ctx);
                return false;
            }
            nn->op = n->op;
            memcpy(nn->op_params, n->op_params, sizeof(nn->op_params));
            for (int k = 0; k < GGML_MAX_SRC; k++) {
                const ggml_tensor * src = n->src[k];
                if (!src) {
                    continue;
                }
                if (clone.count(src)) {
                    nn->src[k] = clone[src];
                } else if (n->op == GGML_OP_MUL_MAT_ID && k == 0) {
                    nn->src[k] = c->hb[s.by_tensor.at(src)].first;
                } else if (n->op == GGML_OP_MUL_MAT_ID && k == 2) {
                    nn->src[k] = gids;
                } else if (n->op == GGML_OP_MUL_MAT_ID && k == 3 && mcscale::expert_dim(src, n->src[0]->ne[2]) >= 0) {
                    // ENGINE-1652 2.1: the weight scale of the BANK: one entry per bank slot (the bank tensor's ne[2]), slot j = its expert's value, empty slots 0
                    const auto & hbe = c->hb[s.by_tensor.at(n->src[0])];
                    const int dim = mcscale::expert_dim(src, n->src[0]->ne[2]);
                    int64_t sne[GGML_MAX_DIMS] = { src->ne[0], src->ne[1], src->ne[2], src->ne[3] };
                    sne[dim] = hbe.first->ne[2];
                    ggml_tensor * nt = ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, sne);
                    if (!nt) {
                        ctx_free(c, ctx);
                        return false;
                    }
                    ggml_set_input(nt);
                    clone[src] = nt;
                    scale_ups.push_back({ src, nt, dim, &hbe.second });
                    nn->src[k] = nt;
                } else {
                    // uploaded row by row below: whole rows of F32 / I32 only (the same rule as gpu_segment)
                    if (src->nb[0] != ggml_type_size(src->type) || (src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_I32)) {
                        ctx_free(c, ctx);
                        return false;
                    }
                    int64_t sne[GGML_MAX_DIMS] = { src->ne[0], src->ne[1], src->ne[2], src->ne[3] };
                    if (compact) { sne[1] = 1; sne[2] = R; }
                    ggml_tensor * nt = ggml_new_tensor(ctx, src->type, GGML_MAX_DIMS, sne);
                    if (!nt) {
                        ctx_free(c, ctx);
                        return false;
                    }
                    ggml_set_input(nt);
                    clone[src] = nt;
                    uploads.emplace_back(src, nt);
                    nn->src[k] = nt;
                }
            }
            clone[n] = nn;
        }
        gout = clone[seg.back()];
        ggml_set_output(gout);
        g = ggml_new_graph_custom(ctx, n_slots, false);
        if (!g) {
            ctx_free(c, ctx);
            return false;
        }
        if (!graph_fits(gout, n_slots)) {                  // CACHE-988: the assert would end the server
            ctx_free(c, ctx);
            return false;
        }
        ggml_build_forward_expand(g, gout);
        if (use_pg) {
            own_ga = ggml_gallocr_new(block_buft(c->gpu));
        }
        ggml_cgraph * ga_rules = gpu_graph_supported(c, g) ? gpu_alloc_rules(c, s, ctx, g) : nullptr;       // LAUNCHER-1462: the backend's allocation rules
        if (!ga_rules || !(own_ga ? ggml_gallocr_alloc_graph(own_ga, ga_rules) : galloc_alloc_graph(c, ga_rules))) {
            if (own_ga) { ggml_gallocr_free(own_ga); }
            ctx_free(c, ctx);
            return false;
        }
        if (use_pg) {                       // keep it: the context and allocator now belong to the layer's entry
            ctx_keep(c, ctx);
            auto & e = c->hpg[layer];
            // ENGINE-1974 (Codex ded466e7 #14): the entry built for this layer's old shape: its allocator and context were dropped unfreed here. Its last use ended
            // with the synchronize at the end of the call that used it (or that call's release), so they are freed before the new entry takes the place.
            if (e.g && !pg_rebuilt) {
                s.hyb_pg_replaced++;        // critic-2 a691a7ac N3: an entry of the old shape is freed here (counted so a run shows this path ran); ENGINE-2019: a rebuild of
            }                               // the same shape (counted in hyb_pg_rebuilds) is not counted here, so "replaced" means the shape changed
            if (e.ga) { ggml_gallocr_free(e.ga); }
            if (e.ctx) { ggml_free(e.ctx); }
            e = {};
            e.ctx = ctx; e.ga = own_ga; e.g = g; e.gids = gids; e.gout = gout; e.sig = sig;
            for (auto & up : uploads) { e.in.push_back(up.second); }
            pg = &e;
        }
    }
    lap(1);
    // MOE_CACHE_HYBRID_ASYNC=1 (default off; implied by PERSIST): the input copies are queued on the GPU stream without waiting each, and the result comes back with one wait
    static const bool hasync = mcenv::env_on("MOE_CACHE_HYBRID_ASYNC");
    const bool aio = (pg != nullptr || hasync) && !compact;
    std::vector<uint8_t> pack;
    // ENGINE-1972 (Codex ded466e7 #4): with async copies the GPU reads rid / packs and writes res after the call that queued them; a throw (an allocation in
    // the CPU part, a backend error) unwound these vectors before the outer guard synchronized. ENGINE-2026 (Codex b501df42 #3): the old guard then moved
    // each vector into a new shared pointer after a failed wait, and a bad_alloc there freed the buffer under the GPU. Now ONE owner of all three is put in
    // the backend's keep list before the first submission (mcguard::xfer_hold_t); only a confirmed wait takes it out, a failed one allocates nothing.
    struct hyb_xfer_t {
        std::vector<int32_t> rid;
        std::vector<std::vector<uint8_t>> packs;      // persistent path: async copies still read these when the loop moves on
        std::vector<float> res;
    };
    mcguard::xfer_hold_t<hyb_xfer_t> xhold;
    hyb_xfer_t xlocal;
    hyb_xfer_t & xf = aio ? xhold.arm(c->hb_keep) : xlocal;
    auto aguard = mcguard::make_wait_guard(xhold, [c] { ggml_backend_synchronize(c->gpu); },
                                           [c]() noexcept { c->hybrid_failed = true; },      // quarantine: no later hybrid group submits to a GPU whose wait failed
                                           aio);     // right after arm(): a throw below (nothing submitted yet) waits once and takes the owner out again
    xf.rid.swap(rid);
    xf.packs.reserve(uploads.size());               // no regrowth while earlier copies read the inner buffers (a move keeps them, but no allocation is simpler)
    xf.res.resize((size_t) ggml_nelements(seg.back()));
    auto & rid_x = xf.rid;
    auto & packs = xf.packs;
    auto & res = xf.res;
    if (compact) {
        ggml_backend_tensor_set(gids, crid.data(), 0, crid.size() * sizeof(int32_t));
    } else if (aio) {
        ggml_backend_tensor_set_async(c->gpu, gids, rid_x.data(), 0, rid_x.size() * sizeof(int32_t));
    } else {
        ggml_backend_tensor_set(gids, rid_x.data(), 0, rid_x.size() * sizeof(int32_t));
    }
    for (auto & up : uploads) {
        const ggml_tensor * t = up.first;
        if (compact) {          // one input row per hit pick
            const size_t rb = (size_t) t->ne[0] * sizeof(float);
            pack.resize(rb * (size_t) R);
            for (int64_t r = 0; r < R; r++) {
                const int64_t i11 = t->ne[1] == 1 ? 0 : hrows[(size_t) r].second;
                memcpy(pack.data() + (size_t) r * rb, (const char *) t->data + i11 * t->nb[1] + (int64_t) hrows[(size_t) r].first * t->nb[2], rb);
            }
            ggml_backend_tensor_set(up.second, pack.data(), 0, pack.size());
            continue;
        }
        if (ggml_is_contiguous(t)) {
            if (aio) {
                ggml_backend_tensor_set_async(c->gpu, up.second, t->data, 0, ggml_nbytes(up.second));
            } else {
                ggml_backend_tensor_set(up.second, t->data, 0, ggml_nbytes(up.second));
            }
            continue;
        }
        const size_t es = ggml_type_size(t->type);
        std::vector<uint8_t> & pk = aio ? (packs.emplace_back(), packs.back()) : pack;
        pk.assign(ggml_nbytes(up.second), 0);
        size_t o = 0;
        for (int64_t i3 = 0; i3 < t->ne[3]; i3++) for (int64_t i2 = 0; i2 < t->ne[2]; i2++) for (int64_t i1 = 0; i1 < t->ne[1]; i1++) {
            memcpy(pk.data() + o, (const char *) t->data + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3], (size_t) t->ne[0] * es);
            o += (size_t) t->ne[0] * es;
        }
        if (aio) {
            ggml_backend_tensor_set_async(c->gpu, up.second, pk.data(), 0, pk.size());
        } else {
            ggml_backend_tensor_set(up.second, pk.data(), 0, pk.size());
        }
    }
    for (const auto & su : scale_ups) {      // ENGINE-1652 2.1: slot j gets the scale of the expert in slot j (the inverse of the slot map), empty slots 0
        const int64_t n_as = su.src->ne[su.dim], n_sl = su.dst->ne[su.dim], per_e = su.dim == 1 ? su.src->ne[0] : 1;
        std::vector<int32_t> inv;
        mcscale::invert_slots(su.slot->data(), su.slot->size(), n_sl, inv);
        std::vector<float> sv((size_t) (n_sl * per_e));
        mcscale::gather_slots((const float *) su.src->data, n_as, per_e, inv.data(), (size_t) n_sl, sv.data());
        ggml_backend_tensor_set(su.dst, sv.data(), 0, sv.size() * sizeof(float));
    }
    lap(2);
    if (ggml_backend_graph_compute_async(c->gpu, g) != GGML_STATUS_SUCCESS) {
        ggml_backend_synchronize(c->gpu);    // part of it may have been submitted: let it finish before the buffers are used again
        aguard.armed = false;
        xhold.release();
        release();
        return false;
    }
    lap(3);
    // meanwhile the CPU computes the misses (the activation node runs for all picks; the hit picks' values are replaced below)
    if (n_hit < n_used * n_tok) {
        // ENGINE-1971 (Codex ded466e7 #3): a failed CPU step (the activation between the projections, a cancelled read) stops here: the next projection
        // would read its invalid rows, and the group was reported complete
        enum ggml_status cst = GGML_STATUS_SUCCESS;
        for (int j = 0; j < (int) seg.size() && cst == GGML_STATUS_SUCCESS; j++) {
            if (seg[(size_t) j]->op == GGML_OP_MUL_MAT_ID) {
                exec_one_op(s, seg[(size_t) j], &hit);
                if (mcabort::stop_requested(mcabort::global())) {
                    cst = GGML_STATUS_ABORTED;      // a chunk may have been skipped for a cancelled load
                }
            } else {
                cst = exec_run_nodes(c, cg, std::vector<int>{ first + j });
                if (cst == GGML_STATUS_SUCCESS && mcreadfail::hyb_cpu_fail_inject_now()) {
                    cst = GGML_STATUS_ALLOC_FAILED;     // CI test switch MOE_CACHE_TEST_HYB_CPU_FAIL
                }
            }
        }
        if (cst != GGML_STATUS_SUCCESS) {
            ggml_backend_synchronize(c->gpu);       // the GPU part was submitted: it finishes before its buffers go
            aguard.armed = false;
            xhold.release();
            s.hyb_cpu_failed++;
            fprintf(stderr, "njae: the CPU part of a hybrid group failed (status %d): this graph is failed, not reported complete\n", (int) cst);
            if (!pg) {
                ctx_free(c, ctx);
            }
            fst = cst;
            return false;
        }
    }
    lap(4);
    ggml_tensor * out = seg.back();
    if (aio) {                               // one wait for the compute and the copy back
        ggml_backend_tensor_get_async(c->gpu, gout, res.data(), 0, ggml_nbytes(gout));
        ggml_backend_synchronize(c->gpu);
        aguard.armed = false;
        xhold.release();
        lap(5);
    } else {
        ggml_backend_synchronize(c->gpu);
        lap(5);
        ggml_backend_tensor_get(gout, res.data(), 0, ggml_nbytes(gout));
    }
    if (compact) {
        for (int64_t r = 0; r < R; r++) {
            memcpy((char *) out->data + (int64_t) hrows[(size_t) r].second * out->nb[1] + (int64_t) hrows[(size_t) r].first * out->nb[2], res.data() + (size_t) (r * out->ne[0]), (size_t) out->ne[0] * sizeof(float));
        }
    } else
    for (int64_t t = 0; t < n_tok; t++) {
        for (int64_t u = 0; u < n_used; u++) {
            if (hit[(size_t) (t * n_used + u)]) {
                memcpy((char *) out->data + u * out->nb[1] + t * out->nb[2], res.data() + (size_t) ((t * n_used + u) * out->ne[0]), (size_t) out->ne[0] * sizeof(float));
            }
        }
    }
    if (!pg) {
        ctx_free(c, ctx);
    }
    lap(6);
    for (int i = 0; i < 7; i++) {
        s.hyb_ph_ns[i] += ph[i];
    }
    s.hyb_groups++;
    s.hyb_picks += (uint64_t) (n_used * n_tok);
    s.hyb_hits += (uint64_t) n_hit;
    last_out = first + (int) seg.size() - 1;
    return true;
}

}  // namespace
