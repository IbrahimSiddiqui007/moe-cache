// LAUNCHER-1462: checks on the result of a long-prompt block that ran on the GPU. A user's CUDA build gave garbage answers ("!!!!") with the block on:
// after the first block every token of the prompt picked the same 8 experts, which is what a result full of NaN / inf does to the next layer's router.
// Nothing checked the result, so the garbage went on silently. Now a result with a non-finite value is thrown away and the block is computed again on
// the CPU (with a printed line), and a block whose tokens all picked the same few experts gets a printed warning. Header-only, no ggml:
// tests/block_check_test.cpp.
#pragma once
#include <cstddef>
#include <cstdint>

namespace mcblock {

// the reason the running fallback line gives (mc_fallback_note.h) for a block whose GPU result was thrown away by the check below (main38 12-10, R22:
// the line said "latest reason: not recorded" for these)
constexpr const char * BAD_RESULT_WHY = "the GPU block's result had NaN or inf values (thrown away, the block computed again on the CPU)";

#if defined(__GNUC__) || defined(__clang__)
typedef uint32_t __attribute__((may_alias)) u32_alias;
#else
typedef uint32_t u32_alias;
#endif

// true when every one of the n floats at p is finite (no NaN, no inf). p is 4-byte aligned (a ggml F32 tensor). One pass of integer operations:
// a float is non-finite exactly when its 8 exponent bits are all ones, and then (bits & 0x7f800000) + 0x00800000 carries into bit 31.
// Checked in pieces so that a bad block is found without reading all of it.
inline bool all_finite_f32(const void * p, size_t n) {
    const u32_alias * u = (const u32_alias *) p;
    const size_t piece = 1 << 16;
    for (size_t i = 0; i < n;) {
        const size_t e = n - i < piece ? n : i + piece;
        uint32_t acc = 0;
        for (; i < e; i++) {
            acc |= (u[i] & 0x7f800000u) + 0x00800000u;
        }
        if (acc & 0x80000000u) {
            return false;
        }
    }
    return true;
}

// what to do after the Nth block with a non-finite result (n_bad counts this one): the block is always computed again on the CPU; from the
// second one on the GPU blocks are turned off for the rest of the process (a card or driver that gives NaN once is not trusted again and again)
inline bool turn_gpu_blocks_off(uint64_t n_bad) {
    return n_bad >= 2;
}

// "all tokens picked the same experts": a block of n_tok tokens, n_ids picks per token, n_used distinct experts of n_experts. A router fed with normal
// values spreads a long prompt over most experts (247-255 of 256 in every healthy log); fed with NaN / inf or one constant it names the same n_ids
// for every token. Only blocks of 64+ tokens and layers with at least 4 x n_ids experts are judged; a prompt that repeats one token can do this
// honestly, so it is a warning, never a fallback (and the damage was done in the layer before: it cannot be undone here).
inline bool same_experts_suspect(int64_t n_tok, int64_t n_ids, size_t n_used, int64_t n_experts) {
    return n_tok >= 64 && n_ids > 0 && n_experts >= 4 * n_ids && n_used <= (size_t) n_ids;
}

}  // namespace mcblock
