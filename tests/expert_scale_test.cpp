#include <cstring>
// ENGINE-1652: which MUL_MAT_ID nodes carry a per-expert (or per-channel) scale that an id-renumbering GPU path must not leave unpacked.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/expert_scale_test.cpp -o /tmp/t && /tmp/t
#include "mc_expert_scale.h"
#include <cstdio>
#include <vector>
#include <utility>

int main() {
    int fails = 0;
    auto check = [&](bool ok, const char * what) {
        if (!ok) { printf("FAIL %s\n", what); fails++; }
    };
    struct fake_t { int op; int64_t ne[4]; fake_t * src[10]; };
    const int MMID = 7, OTHER = 3;
    fake_t per_expert = { 0, { 128, 1, 1, 1 }, {} };     // NVFP4 .scale [n_as] (Inkling 2 Mini layers 0-19)
    fake_t per_chan   = { 0, { 2048, 128, 1, 1 }, {} };  // [n_out, n_as]
    fake_t scalar     = { 0, { 1, 1, 1, 1 }, {} };       // one scale for the whole tensor
    fake_t plain  = { MMID, { 2048, 8, 64, 1 }, {} };    // Q-type experts: no scale
    check(!mcscale::expert_scale(&plain, MMID), "no scale: safe to renumber");
    fake_t a = plain; a.src[3] = &per_expert;
    check(mcscale::expert_scale(&a, MMID), "per-expert scale_as: must not renumber");
    fake_t b = plain; b.src[3] = &per_chan;
    check(mcscale::expert_scale(&b, MMID), "per-channel scale_as: must not renumber");
    fake_t c = plain; c.src[3] = &scalar;
    check(!mcscale::expert_scale(&c, MMID), "scalar scale_as: safe");
    fake_t d = plain; d.src[4] = &per_expert;
    check(mcscale::expert_scale(&d, MMID), "per-expert scale_b: must not renumber");
    fake_t e = plain; e.src[3] = &scalar; e.src[4] = &scalar;
    check(!mcscale::expert_scale(&e, MMID), "both scalar: safe");
    fake_t f = a; f.op = OTHER;
    check(!mcscale::expert_scale(&f, MMID), "not a MUL_MAT_ID: not this rule");
    check(!mcscale::expert_scale<fake_t>(nullptr, MMID), "no node");
    // expert_dim: which dimension runs over the experts
    check(mcscale::expert_dim(&per_expert, 128) == 0, "a [n_as] scale runs over the experts in dim 0");
    check(mcscale::expert_dim(&per_chan, 128) == 1, "a [n_out, n_as] scale runs over the experts in dim 1");
    check(mcscale::expert_dim(&scalar, 128) == -1, "a scalar needs no gather");
    fake_t odd = { 0, { 64, 1, 1, 1 }, {} };
    check(mcscale::expert_dim(&odd, 128) == -1, "a vector of another length is not a per-expert scale");
    check(mcscale::expert_dim<fake_t>(nullptr, 128) == -1, "no scale");
    // gather: slot j gets the scale of expert used[lo + j], padding slots 0
    float sv[8];
    for (int e = 0; e < 8; e++) sv[e] = 10.0f + (float) e;
    const int32_t used[5] = { 1, 2, 5, 6, 7 };       // the packed list (pack_used)
    float out[4];
    check(mcscale::gather(sv, 8, 1, used, 0, 5, 4, out) && out[0] == 11 && out[1] == 12 && out[2] == 15 && out[3] == 16, "single part: the packed order");
    check(mcscale::gather(sv, 8, 1, used, 3, 5, 4, out) && out[0] == 16 && out[1] == 17 && out[2] == 0 && out[3] == 0, "second part: its own experts, then 0");
    float pc[8 * 3];
    for (int e = 0; e < 8; e++) for (int i = 0; i < 3; i++) pc[e * 3 + i] = (float) (e * 100 + i);
    float po[2 * 3];
    check(mcscale::gather(pc, 8, 3, used, 2, 4, 2, po) && po[0] == 500 && po[2] == 502 && po[3] == 600 && po[5] == 602, "per-channel: whole rows per expert");
    const int32_t bad[2] = { 3, 9 };
    check(!mcscale::gather(sv, 8, 1, bad, 0, 2, 2, out), "an expert id past the scale is refused");
    // has_scale: any scale at all (the executor never applies them)
    check(mcscale::has_scale(&a) && mcscale::has_scale(&c) && mcscale::has_scale(&d) && !mcscale::has_scale(&plain), "has_scale: a scalar scale counts too, no scale does not");
    // critic 3bddc6ad B1 / B3: the start-line word and the name rule
    check(!strcmp(mcscale::exec_word(0, 24), "on") && !strcmp(mcscale::exec_word(20, 24), "partly") && !strcmp(mcscale::exec_word(24, 24), "refused"),
          "exec_word: none on, a mixed model (20 of 24, Inkling 2 Mini) is not refused, all refused");
    check(mcscale::scale_tensor_name("blk.3.ffn_up_exps.scale") && mcscale::scale_tensor_name("blk.3.ffn_down_exps.input_scale") &&
          !mcscale::scale_tensor_name("blk.3.ffn_up_exps.weight") && !mcscale::scale_tensor_name("blk.3.attn_q.scale"),
          "scale_tensor_name: by name, a scalar scale tensor counts too (no size test), not other scales");
    check(mcscale::expert_weight_name("blk.7.ffn_gate_exps.weight") && !mcscale::expert_weight_name("blk.7.ffn_gate_exps.scale"), "expert_weight_name");
    // ENGINE-1652 2.1: the executor's own scale pass (exec_scale_ok, apply_scale_as), the arithmetic of llama.cpp b13565's CPU kernel
    {
        const int F32 = 0, F16 = 1;
        struct t2 { int op; int type; int64_t ne[4]; size_t nb[4]; void * data; t2 * src[10]; };
        float wsc[4] = { 2.0f, 0.5f, -1.0f, 3.0f };                 // a per-expert [n_as = 4] weight scale
        t2 sc = { 0, F32, { 4, 1, 1, 1 }, { 4, 16, 16, 16 }, wsc, {} };
        t2 w = { 0, 99, { 8, 3, 4, 1 }, {}, nullptr, {} };          // weights: 8 in, 3 out, 4 experts
        int32_t idv[2 * 2] = { 1, 3, -1, 0 };                       // 2 picks x 2 tokens; one pick -1 (skipped)
        t2 ids = { 0, 2, { 2, 2, 1, 1 }, { 4, 8, 16, 16 }, idv, {} };
        float out[3 * 2 * 2];
        for (int i = 0; i < 12; i++) out[i] = 1.0f + (float) i;
        t2 nd = { MMID, F32, { 3, 2, 2, 1 }, { 4, 12, 24, 48 }, out, {} };
        nd.src[0] = &w; nd.src[2] = &ids; nd.src[3] = &sc;
        check(mcscale::exec_scale_ok(&nd, F32), "exec_scale_ok: a per-expert F32 weight scale runs on the executor");
        mcscale::apply_scale_as(&nd);
        check(out[0] == 1.0f * 0.5f && out[2] == 3.0f * 0.5f && out[3] == 4.0f * 3.0f && out[5] == 6.0f * 3.0f, "apply_scale_as: token 0, picks 1 and 3 scaled by their experts");
        check(out[6] == 7.0f && out[8] == 9.0f, "apply_scale_as: an id < 0 is left as it is (the CPU kernel skips it)");
        check(out[9] == 10.0f * 2.0f && out[11] == 12.0f * 2.0f, "apply_scale_as: token 1, pick 1 (expert 0)");
        float pcv[3 * 4];
        for (int e = 0; e < 4; e++) for (int i = 0; i < 3; i++) pcv[e * 3 + i] = (float) (e + 1) * 10.0f + (float) i;
        t2 pcs = { 0, F32, { 3, 4, 1, 1 }, { 4, 12, 48, 48 }, pcv, {} };
        for (int i = 0; i < 12; i++) out[i] = 1.0f;
        nd.src[3] = &pcs;
        check(mcscale::exec_scale_ok(&nd, F32), "exec_scale_ok: a per-channel [n_out, n_as] scale");
        mcscale::apply_scale_as(&nd);
        check(out[0] == 20.0f && out[1] == 21.0f && out[2] == 22.0f && out[3] == 40.0f && out[5] == 42.0f, "apply_scale_as: per-channel, row by row of its expert");
        float one = 0.25f;
        t2 ss = { 0, F32, { 1, 1, 1, 1 }, { 4, 4, 4, 4 }, &one, {} };
        for (int i = 0; i < 12; i++) out[i] = 4.0f;
        nd.src[3] = &ss;
        mcscale::apply_scale_as(&nd);
        check(mcscale::exec_scale_ok(&nd, F32) && out[0] == 1.0f && out[11] == 1.0f && out[6] == 4.0f, "apply_scale_as: a scalar scales every row with an id >= 0");
        t2 half = sc; half.type = F16;
        nd.src[3] = &half;
        check(!mcscale::exec_scale_ok(&nd, F32), "exec_scale_ok: a scale that is not F32 is refused");
        t2 odd2 = sc; odd2.ne[0] = 3;
        nd.src[3] = &odd2;
        check(!mcscale::exec_scale_ok(&nd, F32), "exec_scale_ok: a vector of another length is refused");
        nd.src[3] = &sc; nd.src[4] = &ss;
        check(!mcscale::exec_scale_ok(&nd, F32), "exec_scale_ok: any scale_b (src[4]) is refused (the CPU kernel never reads it)");
        nd.src[3] = nullptr; nd.src[4] = nullptr;
        check(mcscale::exec_scale_ok(&nd, F32), "exec_scale_ok: no scale at all");
        for (int i = 0; i < 12; i++) out[i] = 5.0f;
        mcscale::apply_scale_as(&nd);
        check(out[0] == 5.0f && out[11] == 5.0f, "apply_scale_as: no scale, no change");
    }
    // 2.1: the executor's per-row pass uses the expert each row was computed with (a --fast reroute), and leaves other rows alone
    {
        const int F32 = 0;
        struct t3 { int op; int type; int64_t ne[4]; size_t nb[4]; void * data; t3 * src[10]; };
        float wsc[4] = { 2.0f, 0.5f, -1.0f, 3.0f };
        t3 sc = { 0, F32, { 4, 1, 1, 1 }, { 4, 16, 16, 16 }, wsc, {} };
        t3 w = { 0, 99, { 8, 2, 4, 1 }, {}, nullptr, {} };
        float r0[2] = { 1.0f, 2.0f }, r1[2] = { 3.0f, 4.0f }, r2[2] = { 5.0f, 6.0f };
        t3 nd = { MMID, F32, { 2, 3, 1, 1 }, { 4, 8, 24, 24 }, nullptr, {} };
        nd.src[0] = &w; nd.src[3] = &sc;
        const std::pair<float *, int32_t> rows[2] = { { r0, 3 }, { r2, 0 } };      // r1: a bank / zeroed row, not listed
        mcscale::scale_rows(&nd, rows, 2);
        check(r0[0] == 3.0f && r0[1] == 6.0f && r2[0] == 10.0f && r2[1] == 12.0f && r1[0] == 3.0f && r1[1] == 4.0f, "scale_rows: listed rows by their computed expert, others untouched");
        // the bank: weight scales gathered per slot
        int slot_of[4] = { -1, 0, -1, 2 };           // expert 1 in slot 0, expert 3 in slot 2; slot 1 empty
        std::vector<int32_t> inv;
        mcscale::invert_slots(slot_of, 4, 3, inv);
        check(inv.size() == 3 && inv[0] == 1 && inv[1] == -1 && inv[2] == 3, "invert_slots: slot -> expert, empty -1");
        float g[3];
        mcscale::gather_slots(wsc, 4, 1, inv.data(), 3, g);
        check(g[0] == 0.5f && g[1] == 0.0f && g[2] == 3.0f, "gather_slots: per-expert values by slot, empty slot 0");
        float pcv[2 * 4] = { 1, 2, 3, 4, 5, 6, 7, 8 };
        float g2[3 * 2];
        mcscale::gather_slots(pcv, 4, 2, inv.data(), 3, g2);
        check(g2[0] == 3 && g2[1] == 4 && g2[2] == 0 && g2[3] == 0 && g2[4] == 7 && g2[5] == 8, "gather_slots: per-channel rows by slot");
        t3 scb = sc; nd.src[4] = &scb;
        check(!mcscale::bank_scale_ok(&nd, F32), "bank_scale_ok: a per-expert scale_b stays on the CPU");
        nd.src[4] = nullptr;
        check(mcscale::bank_scale_ok(&nd, F32), "bank_scale_ok: a per-expert F32 weight scale is gathered");
        t3 odd = sc; odd.ne[0] = 3;
        nd.src[3] = &odd;
        check(!mcscale::bank_scale_ok(&nd, F32), "bank_scale_ok: a vector of another length stays on the CPU");
    }
    if (fails == 0) {
        printf("expert_scale: ok\n");
    }
    return fails ? 1 : 0;
}
