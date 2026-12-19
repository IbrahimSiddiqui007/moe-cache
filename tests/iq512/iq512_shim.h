// Scalar emulation of the AVX-512 intrinsics used by iq-avx512.h, for machines without AVX-512
// (test only; semantics per the Intel Intrinsics Guide). Not used in any build that ships.
#pragma once
#include <stdint.h>
#include <string.h>
#include <immintrin.h>
typedef struct { uint8_t b[64]; } shim_m512i;
typedef uint64_t shim_mask64;
#define __m512i shim_m512i
#define __mmask64 shim_mask64
static inline int32_t s_d(const shim_m512i *a, int i) { int32_t v; memcpy(&v, a->b + 4*i, 4); return v; }
static inline void s_sd(shim_m512i *a, int i, int32_t v) { memcpy(a->b + 4*i, &v, 4); }
static inline shim_m512i shim_load(const void *p) { shim_m512i r; memcpy(r.b, p, 64); return r; }
#define _mm512_load_si512(p) shim_load(p)
#define _mm512_loadu_si512(p) shim_load(p)
static inline void shim_store(void *p, shim_m512i a) { memcpy(p, a.b, 64); }
#define _mm512_storeu_si512(p, a) shim_store(p, a)
static inline shim_m512i shim_set_epi32(int e15,int e14,int e13,int e12,int e11,int e10,int e9,int e8,int e7,int e6,int e5,int e4,int e3,int e2,int e1,int e0) {
    int v[16] = {e0,e1,e2,e3,e4,e5,e6,e7,e8,e9,e10,e11,e12,e13,e14,e15}; shim_m512i r; memcpy(r.b, v, 64); return r; }
#define _mm512_set_epi32 shim_set_epi32
static inline shim_m512i shim_set1_epi32(int v) { shim_m512i r; for (int i = 0; i < 16; i++) s_sd(&r, i, v); return r; }
#define _mm512_set1_epi32 shim_set1_epi32
static inline shim_m512i shim_setzero(void) { shim_m512i r; memset(r.b, 0, 64); return r; }
#define _mm512_setzero_si512 shim_setzero
static inline shim_mask64 shim_movepi8_mask(shim_m512i a) { uint64_t m = 0; for (int i = 0; i < 64; i++) if (a.b[i] & 0x80) m |= 1ull << i; return m; }
#define _mm512_movepi8_mask shim_movepi8_mask
static inline shim_m512i shim_permutex2var_epi8(shim_m512i a, shim_m512i idx, shim_m512i b) {
    shim_m512i r; for (int i = 0; i < 64; i++) { int o = idx.b[i] & 63; r.b[i] = (idx.b[i] & 64) ? b.b[o] : a.b[o]; } return r; }
#define _mm512_permutex2var_epi8 shim_permutex2var_epi8
static inline shim_m512i shim_mask_blend_epi8(shim_mask64 k, shim_m512i a, shim_m512i b) {
    shim_m512i r; for (int i = 0; i < 64; i++) r.b[i] = ((k >> i) & 1) ? b.b[i] : a.b[i]; return r; }
#define _mm512_mask_blend_epi8 shim_mask_blend_epi8
static inline shim_m512i shim_unpack8(shim_m512i a, shim_m512i b, int hi) {
    shim_m512i r; for (int L = 0; L < 4; L++) for (int i = 0; i < 8; i++) { r.b[16*L + 2*i] = a.b[16*L + 8*hi + i]; r.b[16*L + 2*i + 1] = b.b[16*L + 8*hi + i]; } return r; }
#define _mm512_unpacklo_epi8(a, b) shim_unpack8(a, b, 0)
#define _mm512_unpackhi_epi8(a, b) shim_unpack8(a, b, 1)
static inline shim_m512i shim_unpack16(shim_m512i a, shim_m512i b, int hi) {
    shim_m512i r; for (int L = 0; L < 4; L++) for (int i = 0; i < 4; i++) { memcpy(r.b + 16*L + 4*i, a.b + 16*L + 8*hi + 2*i, 2); memcpy(r.b + 16*L + 4*i + 2, b.b + 16*L + 8*hi + 2*i, 2); } return r; }
#define _mm512_unpacklo_epi16(a, b) shim_unpack16(a, b, 0)
#define _mm512_unpackhi_epi16(a, b) shim_unpack16(a, b, 1)
static inline shim_m512i shim_shuffle_i64x2(shim_m512i a, shim_m512i b, int imm) {
    shim_m512i r; memcpy(r.b + 0, a.b + 16*(imm & 3), 16); memcpy(r.b + 16, a.b + 16*((imm >> 2) & 3), 16);
    memcpy(r.b + 32, b.b + 16*((imm >> 4) & 3), 16); memcpy(r.b + 48, b.b + 16*((imm >> 6) & 3), 16); return r; }
#define _mm512_shuffle_i64x2 shim_shuffle_i64x2
static inline shim_m512i shim_permutexvar_epi32(shim_m512i idx, shim_m512i a) { shim_m512i r; for (int i = 0; i < 16; i++) s_sd(&r, i, s_d(&a, s_d(&idx, i) & 15)); return r; }
#define _mm512_permutexvar_epi32 shim_permutexvar_epi32
static inline shim_m512i shim_castsi256_si512(__m256i a) { shim_m512i r; memset(r.b, 0xAB, 64); memcpy(r.b, &a, 32); return r; }   // upper bits undefined: poison them
#define _mm512_castsi256_si512 shim_castsi256_si512
static inline shim_m512i shim_castsi128_si512(__m128i a) { shim_m512i r; memset(r.b, 0xCD, 64); memcpy(r.b, &a, 16); return r; }
#define _mm512_castsi128_si512 shim_castsi128_si512
static inline __m256i shim_castsi512_si256(shim_m512i a) { __m256i r; memcpy(&r, a.b, 32); return r; }
#define _mm512_castsi512_si256 shim_castsi512_si256
static inline __m256i shim_extracti64x4(shim_m512i a, int i) { __m256i r; memcpy(&r, a.b + 32*i, 32); return r; }
#define _mm512_extracti64x4_epi64 shim_extracti64x4
static inline shim_m512i shim_and(shim_m512i a, shim_m512i b) { for (int i = 0; i < 64; i++) a.b[i] &= b.b[i]; return a; }
#define _mm512_and_si512 shim_and
static inline shim_m512i shim_srlv_epi32(shim_m512i a, shim_m512i c) { shim_m512i r; for (int i = 0; i < 16; i++) { uint32_t n = (uint32_t) s_d(&c, i); s_sd(&r, i, n > 31 ? 0 : (int32_t) ((uint32_t) s_d(&a, i) >> n)); } return r; }
#define _mm512_srlv_epi32 shim_srlv_epi32
static inline shim_m512i shim_inserti32x4(shim_m512i a, __m128i b, int i) { memcpy(a.b + 16*i, &b, 16); return a; }
#define _mm512_inserti32x4 shim_inserti32x4
static inline __m128i shim_cvtepi32_epi8(shim_m512i a) { uint8_t t[16]; for (int i = 0; i < 16; i++) t[i] = (uint8_t) s_d(&a, i); __m128i r; memcpy(&r, t, 16); return r; }
#define _mm512_cvtepi32_epi8 shim_cvtepi32_epi8
static inline shim_m512i shim_mask_sub_epi8(shim_m512i src, shim_mask64 k, shim_m512i a, shim_m512i b) {
    for (int i = 0; i < 64; i++) { if ((k >> i) & 1) src.b[i] = (uint8_t) (a.b[i] - b.b[i]); } return src; }
#define _mm512_mask_sub_epi8 shim_mask_sub_epi8
#define _cvtu64_mask64(x) ((shim_mask64) (x))
static inline shim_m512i shim_dpbusd(shim_m512i src, shim_m512i a, shim_m512i b) {
    for (int j = 0; j < 16; j++) { int32_t s = 0; for (int t = 0; t < 4; t++) s += (int32_t) a.b[4*j + t] * (int32_t) (int8_t) b.b[4*j + t]; s_sd(&src, j, (int32_t) ((uint32_t) s_d(&src, j) + (uint32_t) s)); } return src; }
#define _mm512_dpbusd_epi32 shim_dpbusd
static inline shim_m512i shim_add_epi32(shim_m512i a, shim_m512i b) { for (int i = 0; i < 16; i++) s_sd(&a, i, (int32_t) ((uint32_t) s_d(&a, i) + (uint32_t) s_d(&b, i))); return a; }
#define _mm512_add_epi32 shim_add_epi32
static inline shim_m512i shim_mullo_epi32(shim_m512i a, shim_m512i b) { for (int i = 0; i < 16; i++) s_sd(&a, i, (int32_t) ((uint32_t) s_d(&a, i) * (uint32_t) s_d(&b, i))); return a; }
#define _mm512_mullo_epi32 shim_mullo_epi32
