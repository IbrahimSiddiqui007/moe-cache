// Candidate faster AVX2 / AVX-VNNI versions of the IQ2_XXS x Q8_K and IQ3_XXS x Q8_K dot products, checked bit-for-bit against the real
// library function and timed A-B-A-B against it (one core, data in cache).
//   g++ -O2 -std=c++17 -Isrc tests/kernel_variants.cpp -o /tmp/kernel_variants -ldl
//   /tmp/kernel_variants <dir with libggml-base.so.0 and libggml-cpu.so.0> [check]
// Windows (cross-built: x86_64-w64-mingw32-g++ -O2 -std=c++17 -Isrc tests/kernel_variants.cpp -o kernel_variants.exe -static):
//   kernel_variants.exe <llama.cpp release folder with ggml-base.dll and ggml-cpu-*.dll> [check]
// Block layouts and lookup tables come from src/ (no llama.cpp source tree needed).
//
// Why the results are identical: every variant does the same integer arithmetic (u8 grid x s8 activation -> s16 -> x scale -> s32; sums of
// integers are exact in any order), and the float part is the same fused multiply-add per 256-weight block in the same order with the same
// horizontal sum as the library.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "fast_iq3.h"
#include "fast_q5_k.h"     // ENGINE-2062 (critic-3 / main): the opt-in multi-column Q5_K / Q6_K kernels, checked against ggml's own dot below
#include "fast_q6_k.h"
using block_iq2_xxs = fastk::block_iq2_xxs;
using block_iq3_xxs = fastk::block_iq3_xxs;
using block_q8_K = fastk::block_q8_K;
#define QK_K 256
#define iq2xxs_grid fastk::IQ2XXS_GRID
#define iq3xxs_grid fastk::IQ3XXS_GRID
#define ksigns_iq2xs fastk::KSIGNS_IQ2XS
#include <algorithm>
#include <chrono>
#include <dirent.h>
#include <algorithm>
#include <string>
#ifdef _WIN32
#include <windows.h>     // same calls as on Linux, mapped to LoadLibrary / GetProcAddress
#define RTLD_NOW 0
#define RTLD_GLOBAL 0
#define RTLD_LOCAL 0
static void * dlopen(const char * f, int) {   // LOAD_WITH_ALTERED_SEARCH_PATH (finds ggml-base.dll next to ggml-cpu-*.dll) needs backslashes
    std::string p = f;
    std::replace(p.begin(), p.end(), '/', '\\');
    return (void *) LoadLibraryExA(p.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
}
static void * dlsym(void * h, const char * n) { return h ? (void *) GetProcAddress((HMODULE) h, n) : nullptr; }
static void dlclose(void * h) { FreeLibrary((HMODULE) h); }
#define LIB_BASE "ggml-base.dll"
#define LIB_CPU "ggml-cpu.dll"
#define LIB_CPU_PREFIX "ggml-cpu-"
#define LIB_EXT ".dll"
#else
#include <dlfcn.h>
#define LIB_BASE "libggml-base.so.0"
#define LIB_CPU "libggml-cpu.so.0"
#define LIB_CPU_PREFIX "libggml-cpu-"
#define LIB_EXT ".so"
#endif
#include <immintrin.h>
#include <random>
#include <filesystem>
#include <fstream>
#ifdef _WIN32
#include <process.h>
#include <io.h>
#include <fcntl.h>
#include <sys/stat.h>
#define getpid _getpid
#define kv_open(p) _open((p), _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY, _S_IREAD | _S_IWRITE)
#define kv_write _write
#define kv_close _close
#else
#include <unistd.h>
#include <fcntl.h>
#include <cstdlib>
#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif
#define kv_open(p) open((p), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600)
#define kv_write write
#define kv_close close
#endif
#include <string>
#include <vector>

// Codex review cfc5c2fa #4: the library copies live in a private folder created atomically (mkdtemp; on Windows create_directory, which fails on an
// existing name), each copy is created exclusively (O_EXCL: never an existing path, never a link) and checked to the last byte and the close before
// it is loaded. Anything wrong stops the run; the folder is removed on every way out.
struct PrivateDir {
    std::string path;
    PrivateDir() = default;
    PrivateDir(const PrivateDir &) = delete;
    PrivateDir & operator=(const PrivateDir &) = delete;
    ~PrivateDir() { if (!path.empty()) { std::error_code ec; std::filesystem::remove_all(path, ec); } }
    bool make() {
        std::error_code ec;
        std::filesystem::path base = std::filesystem::temp_directory_path(ec);
        if (ec) return false;
#ifdef _WIN32
        for (int i = 0; i < 100; i++) {
            std::filesystem::path p = base / ("kv_k512_" + std::to_string((long long) getpid()) + "_" + std::to_string((long long) GetTickCount64()) + "_" + std::to_string(i));
            if (std::filesystem::create_directory(p, ec) && !ec) { path = p.string(); return true; }
        }
        return false;
#else
        std::string tpl = (base / "kv_k512_XXXXXX").string();
        std::vector<char> b(tpl.begin(), tpl.end());
        b.push_back('\0');
        if (!mkdtemp(b.data())) return false;
        path = b.data();
        return true;
#endif
    }
};

static bool copy_exclusive(const std::string & from, const std::string & to) {
    std::ifstream in(from, std::ios::binary);
    if (!in) return false;
    int fd = kv_open(to.c_str());
    if (fd < 0) return false;
    bool ok = true;
    uint64_t total = 0;
    std::vector<char> buf(1 << 20);
    while (ok && in) {
        in.read(buf.data(), (std::streamsize) buf.size());
        std::streamsize n = in.gcount();
        for (std::streamsize off = 0; ok && off < n; ) {
            auto w = kv_write(fd, buf.data() + off, (unsigned) (n - off));
            if (w <= 0) ok = false; else off += w;
        }
        total += (uint64_t) n;
    }
    if (in.bad()) ok = false;
    if (kv_close(fd) != 0) ok = false;
    std::error_code ec;
    if (ok && std::filesystem::file_size(from, ec) != total) ok = false;
    if (ok && (ec || std::filesystem::file_size(to, ec) != total || ec)) ok = false;
    return ok;
}

#define TGT __attribute__((target("avx2,fma,f16c,avxvnni")))
using dot_fn = void (*)(int, float *, size_t, const void *, size_t, const void *, size_t, int);

static uint64_t SIGNS[128];   // 8 sign bytes (+1/-1) per 7-bit index; the 8th keeps the parity even (same as llama.cpp's keven_signs_q2xs)
static void init_signs() {
    for (int i = 0; i < 128; i++) {
        uint64_t v = 0;
        for (int j = 0; j < 8; j++) v |= (uint64_t) (((ksigns_iq2xs[i] >> j) & 1) ? 0xff : 0x01) << (8 * j);
        SIGNS[i] = v;
    }
}
static TGT inline float hsum8(__m256 x) {
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}
static TGT inline __m256i acc16(__m256i acc, __m256i dot, __m256i scale, bool vnni) {
    return vnni ? _mm256_dpwssd_avx_epi32(acc, dot, scale) : _mm256_add_epi32(acc, _mm256_madd_epi16(dot, scale));
}

// ---- IQ2_XXS -------------------------------------------------------------------------------------------------------------------------
template <bool GATHER, bool VNNI>
static TGT void iq2xxs(int n, float * s, size_t, const void * vx, size_t, const void * vy, size_t, int) {
    const block_iq2_xxs * x = (const block_iq2_xxs *) vx;
    const block_q8_K    * y = (const block_q8_K *) vy;
    const int nb = n / QK_K;
    const __m128i shifts = _mm_setr_epi32(0, 7, 14, 21), m127 = _mm_set1_epi32(127);
    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = _cvtsh_ss(x[i].d) * y[i].d;
        const uint16_t * q2 = x[i].qs;
        const int8_t * q8 = y[i].qs;
        __m256i sumi1 = _mm256_setzero_si256(), sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *) q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *) q8); q8 += 32;
            uint32_t aux32[4];
            memcpy(aux32, q2, 16); q2 += 8;
            const uint8_t * aux8 = (const uint8_t *) aux32;
            __m256i g1, g2, s1, s2;
            if (GATHER) {
                const __m128i i1 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int) aux32[0]));
                const __m128i i2 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int) aux32[2]));
                g1 = _mm256_i32gather_epi64((const long long *) iq2xxs_grid, i1, 8);
                g2 = _mm256_i32gather_epi64((const long long *) iq2xxs_grid, i2, 8);
                s1 = _mm256_i32gather_epi64((const long long *) SIGNS, _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) aux32[1]), shifts), m127), 8);
                s2 = _mm256_i32gather_epi64((const long long *) SIGNS, _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) aux32[3]), shifts), m127), 8);
            } else {
                g1 = _mm256_set_epi64x(iq2xxs_grid[aux8[3]], iq2xxs_grid[aux8[2]], iq2xxs_grid[aux8[1]], iq2xxs_grid[aux8[0]]);
                g2 = _mm256_set_epi64x(iq2xxs_grid[aux8[11]], iq2xxs_grid[aux8[10]], iq2xxs_grid[aux8[9]], iq2xxs_grid[aux8[8]]);
                s1 = _mm256_set_epi64x(SIGNS[(aux32[1] >> 21) & 127], SIGNS[(aux32[1] >> 14) & 127], SIGNS[(aux32[1] >> 7) & 127], SIGNS[aux32[1] & 127]);
                s2 = _mm256_set_epi64x(SIGNS[(aux32[3] >> 21) & 127], SIGNS[(aux32[3] >> 14) & 127], SIGNS[(aux32[3] >> 7) & 127], SIGNS[aux32[3] & 127]);
            }
            const __m256i dot1 = _mm256_maddubs_epi16(g1, _mm256_sign_epi8(q8_1, s1));
            const __m256i dot2 = _mm256_maddubs_epi16(g2, _mm256_sign_epi8(q8_2, s2));
            sumi1 = acc16(sumi1, dot1, _mm256_set1_epi16((short) (2 * (aux32[1] >> 28) + 1)), VNNI);
            sumi2 = acc16(sumi2, dot2, _mm256_set1_epi16((short) (2 * (aux32[3] >> 28) + 1)), VNNI);
        }
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }
    *s = 0.125f * hsum8(accumf);
}

// ---- IQ3_XXS -------------------------------------------------------------------------------------------------------------------------
template <bool GATHER, bool VNNI>
static TGT void iq3xxs(int n, float * s, size_t, const void * vx, size_t, const void * vy, size_t, int) {
    const block_iq3_xxs * x = (const block_iq3_xxs *) vx;
    const block_q8_K    * y = (const block_q8_K *) vy;
    const int nb = n / QK_K;
    const __m128i shifts = _mm_setr_epi32(0, 7, 14, 21), m127 = _mm_set1_epi32(127);
    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = _cvtsh_ss(x[i].d) * y[i].d;
        const uint8_t * q3 = x[i].qs;
        const uint8_t * gas = x[i].qs + QK_K / 4;
        const int8_t * q8 = y[i].qs;
        __m256i sumi1 = _mm256_setzero_si256(), sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *) q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *) q8); q8 += 32;
            uint32_t aux32[2];
            memcpy(aux32, gas, 8); gas += 8;
            __m256i g1, g2, s1, s2;
            if (GATHER) {
                g1 = _mm256_i32gather_epi32((const int *) iq3xxs_grid, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) q3)), 4);
                g2 = _mm256_i32gather_epi32((const int *) iq3xxs_grid, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (q3 + 8))), 4);
                s1 = _mm256_i32gather_epi64((const long long *) SIGNS, _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) aux32[0]), shifts), m127), 8);
                s2 = _mm256_i32gather_epi64((const long long *) SIGNS, _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) aux32[1]), shifts), m127), 8);
            } else {
                g1 = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                      iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
                g2 = _mm256_set_epi32(iq3xxs_grid[q3[15]], iq3xxs_grid[q3[14]], iq3xxs_grid[q3[13]], iq3xxs_grid[q3[12]],
                                      iq3xxs_grid[q3[11]], iq3xxs_grid[q3[10]], iq3xxs_grid[q3[9]], iq3xxs_grid[q3[8]]);
                s1 = _mm256_set_epi64x(SIGNS[(aux32[0] >> 21) & 127], SIGNS[(aux32[0] >> 14) & 127], SIGNS[(aux32[0] >> 7) & 127], SIGNS[aux32[0] & 127]);
                s2 = _mm256_set_epi64x(SIGNS[(aux32[1] >> 21) & 127], SIGNS[(aux32[1] >> 14) & 127], SIGNS[(aux32[1] >> 7) & 127], SIGNS[aux32[1] & 127]);
            }
            q3 += 16;
            const __m256i dot1 = _mm256_maddubs_epi16(g1, _mm256_sign_epi8(q8_1, s1));
            const __m256i dot2 = _mm256_maddubs_epi16(g2, _mm256_sign_epi8(q8_2, s2));
            sumi1 = acc16(sumi1, dot1, _mm256_set1_epi16((short) (2 * (aux32[0] >> 28) + 1)), VNNI);
            sumi2 = acc16(sumi2, dot2, _mm256_set1_epi16((short) (2 * (aux32[1] >> 28) + 1)), VNNI);
        }
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }
    *s = 0.25f * hsum8(accumf);
}

struct traits_cpu { void (*from_float)(const float *, void *, int64_t); dot_fn vec_dot; int vec_dot_type; int64_t nrows; };
struct Variant { const char * name; dot_fn fn; };

// ---- moe-cache patch 0118 (ENGINE-1757): AVX-512 Q4_K / Q6_K / IQ4_XS / MXFP4 kernels inside llama.cpp's CPU library ----
// The library picks one kernel per type at first use and reads GGML_K_AVX512 then. To check every kernel, three private copies of the
// CPU library are loaded (a copy is a separate instance with its own state): GGML_K_AVX512=0 (the AVX2 kernel), =ymm and =zmm.
// Every dot of the ymm and zmm copies must equal the AVX2 copy's bit for bit, and each forced copy must report it really runs that
// kernel (the library's own bit check falls back to AVX2 when the bits differ: that is a failure here, never a silent pass).
struct k512_type_t { const char * name; int type; int idx; int d_off; int n_d; int qk; size_t blk; };
static int k512_section(const std::string & cpu_path, void * hc, size_t (*row_size)(int, int64_t), void (*q_init)(int),
                        size_t (*q_chunk)(int, const float *, void *, int64_t, int64_t, int64_t, const float *), bool check_only) {
    auto st0 = (int (*)(int)) dlsym(hc, "ggml_cpu_k512_state");
    if (!st0) {
        printf("k512: this CPU library has no patch 0118 AVX-512 kernels (no patch, or a CPU variant built without AVX-512 F/BW/VL/VNNI): skipped\n");
        return 0;
    }
    if (!(__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni"))) {
        printf("k512: WARN skipped: the library has the kernels but this CPU lacks AVX-512 F/BW/VL/VNNI\n");
        return 0;
    }
    static const char * const MODES[3] = { "0", "ymm", "zmm" };
    static const char * const KN[3] = { "avx2", "ymm", "zmm" };
    std::string copies[3];
    PrivateDir tmpdir;
    if (!tmpdir.make()) { printf("k512: cannot create a private temporary folder: NO\n"); return 1; }
    // declared after tmpdir, so it runs first on every way out: the loaded copies are closed (Windows cannot delete a loaded DLL) and the switch is unset again
    struct Loaded {
        void * h[3] = {};
        ~Loaded() {
            for (void * x : h) if (x) dlclose(x);
#ifdef _WIN32
            _putenv_s("GGML_K_AVX512", "");
#else
            unsetenv("GGML_K_AVX512");
#endif
        }
    } loaded;
    void ** h = loaded.h;
    const traits_cpu * (*tr[3])(int) = {};
    int (*st[3])(int) = {};
    const std::string ext = cpu_path.substr(cpu_path.rfind('.'));
    for (int m = 0; m < 3; m++) {
        copies[m] = (std::filesystem::path(tmpdir.path) / ("kv_k512_" + std::string(KN[m]) + ext)).string();
        if (!copy_exclusive(cpu_path, copies[m])) { printf("k512: cannot make a complete private copy of %s: NO\n", cpu_path.c_str()); return 1; }
#ifdef _WIN32
        _putenv_s("GGML_K_AVX512", MODES[m]);
#else
        setenv("GGML_K_AVX512", MODES[m], 1);
#endif
#if defined(RTLD_DEEPBIND)
        // the copy must call its own vec_dot: without DEEPBIND the ELF loader binds its symbols to the library loaded first (RTLD_GLOBAL above)
        h[m] = dlopen(copies[m].c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
#else
        h[m] = dlopen(copies[m].c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
        if (!h[m]) { printf("k512: cannot load the copy %s: NO\n", copies[m].c_str()); return 1; }
        auto ci = (void (*)()) dlsym(h[m], "ggml_cpu_init");
        if (ci) ci();
        tr[m] = (const traits_cpu * (*)(int)) dlsym(h[m], "ggml_get_type_traits_cpu");
        st[m] = (int (*)(int)) dlsym(h[m], "ggml_cpu_k512_state");
        if (!tr[m] || !st[m]) { printf("k512: the copy %s lacks its symbols: NO\n", copies[m].c_str()); return 1; }
        // each copy reads GGML_K_AVX512 at its first call per type: make that call now, while this copy's value is set
        for (int ty : { 23, 12, 14, 39 }) {
            const traits_cpu * t = tr[m](ty);
            const traits_cpu * ta = tr[m](t->vec_dot_type);
            std::vector<float> f(256, 0.5f);
            std::vector<uint8_t> wq(1024, 0), aq(1024, 0);
            ta->from_float(f.data(), aq.data(), 256);
            float v = 0;
            t->vec_dot(256, &v, 0, wq.data(), 0, aq.data(), 0, 1);
        }
    }
    const k512_type_t types[] = {
        { "iq4_xs", 23, 0, 0, 1, 256, 136 }, { "q4_K", 12, 1, 0, 2, 256, 144 }, { "q6_K", 14, 2, 208, 1, 256, 210 }, { "mxfp4", 39, 3, -1, 0, 32, 17 },
    };
    int bad_total = 0;
    std::mt19937 rng(17);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::mt19937_64 r64(23);
    for (const auto & ty : types) {
        // row lengths: the plugin's shapes (2048, 4096), one block, GPT-OSS's 2880 (90 MXFP4 blocks) and an odd MXFP4 block count (89)
        std::vector<int64_t> lens = { 4096, 2048, ty.qk == 32 ? 32 : 256 };
        if (ty.qk == 32) { lens.push_back(2880); lens.push_back(2848); }
        int bad[3] = { 0, 0, 0 };
        long cmp = 0;
        const traits_cpu * t0 = tr[0](ty.type);
        const traits_cpu * ta = tr[0](t0->vec_dot_type);
        q_init(ty.type);
        for (int64_t n : lens) {
            const int64_t nrows = 48;
            const size_t rs = row_size(ty.type, n), as = row_size(t0->vec_dot_type, n);
            std::vector<float> src((size_t) (n * nrows)), ones((size_t) n, 1.0f), act((size_t) n);
            for (auto & v : src) v = nd(rng);
            std::vector<uint8_t> w(rs * nrows), wr(rs * nrows), wx(rs * 2), a(as + 64);
            if (q_chunk(ty.type, src.data(), w.data(), 0, nrows, n, ones.data()) != rs * nrows) { printf("k512 %s: quantiser failed: NO\n", ty.name); return 1; }
            for (auto & b : wr) b = (uint8_t) r64();                              // random bytes: every nibble, scale and high-bit pattern
            memset(wx.data(), 0xff, rs);                                          // extremes: all ones / all zeros (scales then set below)
            memset(wx.data() + rs, 0x00, rs);
            int e8 = 0;
            auto fix_scales = [&](uint8_t * row) {
                for (int64_t b = 0; b < n / ty.qk; b++) {
                    uint8_t * blk = row + (size_t) b * ty.blk;
                    if (ty.d_off < 0) { blk[0] = (uint8_t) (e8++ & 0xff); continue; }       // MXFP4: every e8m0 value 0..255 in turn
                    for (int q = 0; q < ty.n_d; q++) {
                        const uint16_t hh = (uint16_t) (((r64() & 1) << 15) | ((1 + r64() % 16) << 10) | (r64() & 0x3ff));   // finite fp16
                        memcpy(blk + ty.d_off + 2 * q, &hh, 2);
                    }
                }
            };
            for (int64_t r = 0; r < nrows; r++) fix_scales(wr.data() + r * rs);
            fix_scales(wx.data());
            fix_scales(wx.data() + rs);
            for (int it = 0; it < 12; it++) {
                for (auto & x : act) x = nd(rng) * (it == 0 ? 100.f : 1.f);
                if (it == 1) for (auto & x : act) x = (r64() & 1) ? 1e3f : -1e3f;    // every activation at +-127 after quantisation
                ta->from_float(act.data(), a.data(), n);
                for (int pass = 0; pass < 3; pass++) {
                    const int64_t nr = pass == 2 ? 2 : nrows;
                    for (int64_t r = 0; r < nr; r++) {
                        const uint8_t * row = (pass == 0 ? w.data() : pass == 1 ? wr.data() : wx.data()) + r * rs;
                        float out[3];
                        for (int m = 0; m < 3; m++) tr[m](ty.type)->vec_dot((int) n, &out[m], 0, row, 0, a.data(), 0, 1);
                        cmp++;
                        for (int m = 1; m < 3; m++) if (memcmp(&out[0], &out[m], 4) != 0) {
                            if (bad[m]++ < 3) printf("k512 %-6s %s mismatch: n=%lld pass %d row %lld: avx2 %.9g (%08x) vs %.9g (%08x)\n", ty.name, KN[m], (long long) n, pass, (long long) r,
                                                     out[0], *(const uint32_t *) &out[0], out[m], *(const uint32_t *) &out[m]);
                        }
                    }
                }
            }
        }
        for (int m = 1; m < 3; m++) {
            const int used = st[m](ty.idx);
            const bool ok = !bad[m] && used == m;
            printf("k512 %-6s %s bit-exact vs AVX2: %s (%ld dots, %d mismatches; the forced copy runs %s)\n", ty.name, KN[m], ok ? "yes" : "NO", cmp, bad[m],
                   used == m ? KN[m] : used == 0 ? "avx2: its own bit check refused this kernel" : "nothing yet (not decided)");
            bad_total += ok ? 0 : 1;
        }
        if (st[0](ty.idx) != 0) { printf("k512 %-6s GGML_K_AVX512=0 copy does not run AVX2 (state %d): NO\n", ty.name, st[0](ty.idx)); bad_total++; }
        if (check_only) continue;
        // speed of the three kernels on one quantised row set in L2 (ns per 4096-weight dot, alternating rounds, median)
        const int64_t n = 4096, nrows = 32;
        const size_t rs = row_size(ty.type, n), as = row_size(t0->vec_dot_type, n);
        std::vector<float> src((size_t) (n * nrows)), ones((size_t) n, 1.0f), act((size_t) n);
        for (auto & v : src) v = nd(rng);
        for (auto & v : act) v = nd(rng);
        std::vector<uint8_t> w(rs * nrows), a(as + 64);
        q_chunk(ty.type, src.data(), w.data(), 0, nrows, n, ones.data());
        ta->from_float(act.data(), a.data(), n);
        std::vector<double> ns[3];
        volatile float sink = 0;
        for (int round = 0; round < 9; round++) for (int k = 0; k < 3; k++) {
            const int m = round & 1 ? 2 - k : k;
            const auto t1 = std::chrono::steady_clock::now();
            for (int i = 0; i < 4000; i++) { float v = 0; tr[m](ty.type)->vec_dot((int) n, &v, 0, w.data() + (size_t) (i % nrows) * rs, 0, a.data(), 0, 1); sink = sink + v; }
            ns[m].push_back(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t1).count() / 4000);
        }
        for (auto & v : ns) std::sort(v.begin(), v.end());
        printf("k512 %-6s speed (ns per 4096-weight dot, median of 9, in L2; microbench, not decode): avx2 %.0f, ymm %.0f (x%.2f), zmm %.0f (x%.2f)\n",
               ty.name, ns[0][4], ns[1][4], ns[0][4] / ns[1][4], ns[2][4], ns[0][4] / ns[2][4]);
    }
#ifdef _WIN32
    _putenv_s("GGML_K_AVX512", "");
#else
    unsetenv("GGML_K_AVX512");
#endif
    // the copies are closed and the private folder removed when this function returns (Loaded, then tmpdir)
    return bad_total;
}

// ENGINE-2062 (rule 8, critic-3 / main): NJAE_MULTI_COL_Q5K / Q6K compute 2-8 activation columns per weight row; every column must match ggml's own
// one-column Q5_K / Q6_K x Q8_K dot from this llama.cpp's CPU library (the executor's reference), not only the plugin's own kernels. Bits are
// reported; a relative error over 1e-4 is a failure (NO).
static int multicol_k_section(const traits_cpu * (*traits)(int), void (*q_init)(int), size_t (*row_size)(int, int64_t),
                              size_t (*q_chunk)(int, const float *, void *, int64_t, int64_t, int64_t, const float *)) {
    typedef void (*multi_fn)(int, int, float * const *, const void *, const void * const *);
    struct V { const char * name; multi_fn fn; bool ok; };
    const bool vnni = __builtin_cpu_supports("avxvnni"), v512 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                      __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni");
    struct T { const char * name; int type; std::vector<V> v; };
    std::vector<T> types = {
        { "q5_k", 13, { { "multi avx2", fastk5::multi_q5_k_avx2, true }, { "multi avx-vnni", fastk5::multi_q5_k_vnni, vnni }, { "multi avx512-vnni", fastk5::multi_q5_k_avx512, v512 } } },
        { "q6_k", 14, { { "multi avx2", fastk6::multi_q6_k_avx2, true }, { "multi avx-vnni", fastk6::multi_q6_k_vnni, vnni }, { "multi avx512-vnni", fastk6::multi_q6_k_avx512, v512 } } },
    };
    const int n = 4096, nrows = 8, Q8K = 15;
    const traits_cpu * tq = traits(Q8K);
    if (!tq || !tq->from_float || !__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("f16c")) {
        printf("multi-column q5_k / q6_k: skipped (no Q8_K quantiser in this library or no AVX2/FMA/F16C)\n");
        return 0;
    }
    std::mt19937 g(2062);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int bad = 0;
    for (auto & ty : types) {
        const traits_cpu * tt = traits(ty.type);
        if (!tt || !tt->vec_dot || tt->vec_dot_type != Q8K) { printf("multi-column %s: no ggml dot against Q8_K in this library: NO\n", ty.name); bad++; continue; }
        if (q_init) q_init(ty.type);
        const size_t rs = row_size(ty.type, n), ra = row_size(Q8K, n);
        std::vector<float> src((size_t) n * nrows), ones((size_t) n, 1.0f);
        for (auto & x : src) x = nd(g) * 0.05f;
        std::vector<uint8_t> w(rs * nrows);
        if (q_chunk(ty.type, src.data(), w.data(), 0, nrows, n, ones.data()) != rs * nrows) { printf("multi-column %s: quantiser failed: NO\n", ty.name); bad++; continue; }
        std::vector<std::vector<uint8_t>> acts(8, std::vector<uint8_t>(ra));
        for (auto & a : acts) { std::vector<float> f((size_t) n); for (auto & x : f) x = nd(g); tq->from_float(f.data(), a.data(), n); }
        for (const auto & v : ty.v) {
            if (!v.ok) { printf("multi-column %-5s %-18s skipped (CPU lacks it)\n", ty.name, v.name); continue; }
            int same_bits = 0, total = 0, over = 0;
            double worst = 0;
            for (int ncol = 1; ncol <= 8; ncol++) {
                for (int r = 0; r < nrows; r++) {
                    float got[8], ref[8];
                    float * sp[8]; const void * yp[8];
                    for (int k = 0; k < ncol; k++) { sp[k] = &got[k]; yp[k] = acts[(size_t) k].data(); }
                    v.fn(n, ncol, sp, w.data() + (size_t) r * rs, yp);
                    for (int k = 0; k < ncol; k++) {
                        tt->vec_dot(n, &ref[k], 0, w.data() + (size_t) r * rs, 0, acts[(size_t) k].data(), 0, 1);
                        total++;
                        if (memcmp(&got[k], &ref[k], 4) == 0) { same_bits++; continue; }
                        const double rel = std::fabs((double) got[k] - ref[k]) / std::max(1.0, std::fabs((double) ref[k]));
                        worst = std::max(worst, rel);
                        if (!(rel <= 1e-4)) over++;
                    }
                }
            }
            printf("multi-column %-5s %-18s vs ggml's own dot: %d/%d columns bit-identical, worst relative error %.3g: %s\n",
                   ty.name, v.name, same_bits, total, worst, over ? "NO" : "ok");
            bad += over ? 1 : 0;
        }
    }
    return bad;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);   // a crash still shows how far it got (pipes are fully buffered otherwise)
    std::string dir = argc > 1 ? argv[1] : ".";
    const bool check_only = argc > 2 && std::string(argv[2]) == "check";
    init_signs();
    void * hb = dlopen((dir + "/" LIB_BASE).c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!hb) {   // upstream ggml moved to soversion 1 (libggml-base.so.1, 2026-11): the unversioned link works for any version
        hb = dlopen((dir + "/libggml-base.so").c_str(), RTLD_NOW | RTLD_GLOBAL);
    }
    std::string cpu_path = dir + "/" LIB_CPU;
    void * hc = dlopen(cpu_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!hc) {
        cpu_path = dir + "/libggml-cpu.so";
        hc = dlopen(cpu_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    }
    if (!hc) {
        // GGML_CPU_ALL_VARIANTS builds (install.sh) have only libggml-cpu-<variant>.so: take the one ggml itself would pick (highest backend score)
        std::string best;
        int best_score = 0;
        if (DIR * d = opendir(dir.c_str())) {
            while (dirent * e = readdir(d)) {
                const std::string f = e->d_name;
                if (f.rfind(LIB_CPU_PREFIX, 0) != 0 || f.find(LIB_EXT) == std::string::npos) continue;
                void * h = dlopen((dir + "/" + f).c_str(), RTLD_NOW | RTLD_LOCAL);
                if (!h) continue;
                auto score = (int (*)()) dlsym(h, "ggml_backend_score");
                const int sc = score ? score() : 0;
                if (sc > best_score) { best_score = sc; best = f; }
                dlclose(h);
            }
            closedir(d);
        }
        if (!best.empty()) {
            cpu_path = dir + "/" + best;
            hc = dlopen((dir + "/" + best).c_str(), RTLD_NOW | RTLD_LOCAL);
            printf("cpu library: %s (variant chosen by score)\n", best.c_str());
        }
    }
    if (!hb || !hc) { fprintf(stderr, "cannot load libggml-base / libggml-cpu from %s\n", dir.c_str()); return 2; }
    auto row_size = (size_t (*)(int, int64_t)) dlsym(hb, "ggml_row_size");
    auto q_init = (void (*)(int)) dlsym(hb, "ggml_quantize_init");
    auto q_chunk = (size_t (*)(int, const float *, void *, int64_t, int64_t, int64_t, const float *)) dlsym(hb, "ggml_quantize_chunk");
    auto traits = (const traits_cpu * (*)(int)) dlsym(hc, "ggml_get_type_traits_cpu");
    auto cpu_init = (void (*)()) dlsym(hc, "ggml_cpu_init");
    if (cpu_init) cpu_init();

    struct Case { const char * name; int type; std::vector<Variant> v; };
    std::vector<Case> cases = {
        { "iq2_xxs", 16, { { "scalar-lookup+madd", iq2xxs<false, false> }, { "gather", iq2xxs<true, false> }, { "vnni", iq2xxs<false, true> }, { "gather+vnni", iq2xxs<true, true> } } },
        { "iq3_xxs", 18, { { "scalar-lookup+madd", iq3xxs<false, false> }, { "gather", iq3xxs<true, false> }, { "vnni", iq3xxs<false, true> }, { "gather+vnni", iq3xxs<true, true> }, { "plugin fast_iq3 vnni", fastk3::vec_dot_iq3_xxs_vnni }, { "plugin fast_iq3 avx2", fastk3::vec_dot_iq3_xxs_avx2 } } },
    };
    printf("cpu: avx2=%d avx_vnni=%d\n", (int) __builtin_cpu_supports("avx2"), (int) __builtin_cpu_supports("avxvnni"));
    if (!__builtin_cpu_supports("avxvnni")) {   // AMD Zen 4 has AVX-512 VNNI but not the AVX (VEX) form: those variants would crash
        for (auto & c : cases) {
            c.v.erase(std::remove_if(c.v.begin(), c.v.end(), [](const Variant & x) { return strstr(x.name, "vnni") != nullptr; }), c.v.end());
        }
        printf("no AVX-VNNI on this CPU: the AVX-VNNI variants are skipped\n");
    }
    // CLEANUP-1736 P0 (agy 8aa7f0ea): the plugin's AVX-512VBMI+VNNI IQ3_XXS kernel (single column here, multi column below), only where the CPU has it
    const bool avx512 = fastk3::usable_avx512();
    printf("cpu: avx512 (f bw vl vbmi vnni)=%d\n", (int) avx512);
    if (avx512) {
        for (auto & c : cases) if (c.type == 18) c.v.push_back({ "plugin fast_iq3 avx512", fastk3::vec_dot_iq3_xxs_avx512 });
    } else {
        printf("not run on AVX-512: this CPU lacks AVX-512VBMI+VNNI, the plugin's AVX-512 IQ3_XXS kernel is not checked here\n");
    }
    const int64_t n = 4096, nrows = 64;
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> src((size_t) n * nrows), ones(n, 1.0f), act(n);
    for (auto & v : src) v = nd(rng);
    int bad_total = 0;
    for (auto & c : cases) {
        const traits_cpu * t = traits(c.type);
        const size_t rs = row_size(c.type, n), as = row_size(t->vec_dot_type, n);
        q_init(c.type);
        std::vector<uint8_t> w(rs * nrows), wr(rs * nrows), a(as + 64);
        if (q_chunk(c.type, src.data(), w.data(), 0, nrows, n, ones.data()) != rs * nrows) { fprintf(stderr, "quantiser failed for %s\n", c.name); return 3; }
        std::mt19937_64 r2(7);
        for (auto & b : wr) b = (uint8_t) r2();                       // random bytes: every grid index / sign pattern / scale
        for (int64_t r = 0; r < nrows; r++) for (int64_t b = 0; b < n / 256; b++) { uint8_t * blk = wr.data() + r * rs + b * (rs / (n / 256)); blk[0] = 0x00; blk[1] = 0x30; }   // finite fp16 d
        auto tf = traits(t->vec_dot_type);
        // ---- bit-exactness against the library function ----
        for (auto & v : c.v) {
            int bad = 0; long cmp = 0;
            for (int it = 0; it < 40; it++) {
                for (auto & x : act) x = nd(rng);
                tf->from_float(act.data(), a.data(), n);
                for (int pass = 0; pass < 2; pass++) for (int64_t r = 0; r < nrows; r++) {
                    const uint8_t * row = (pass ? wr.data() : w.data()) + r * rs;
                    float ref = 0, got = 0;
                    t->vec_dot((int) n, &ref, 0, row, 0, a.data(), 0, 1);
                    v.fn((int) n, &got, 0, row, 0, a.data(), 0, 1);
                    cmp++;
                    if (memcmp(&ref, &got, 4) != 0) bad++;
                }
            }
            printf("%-8s %-20s bit-exact vs library: %s (%ld dots, %d mismatches)\n", c.name, v.name, bad ? "NO" : "yes", cmp, bad);
            bad_total += bad;
        }
        if (c.type == 18 && avx512) {   // multi column: every column of multi_iq3_xxs_avx512 equals the library's single dot of that column, bit for bit
            int bad = 0; long cmp = 0;
            std::vector<std::vector<uint8_t>> acts(8, std::vector<uint8_t>(as + 64));
            for (int it = 0; it < 10; it++) for (int ncol = 1; ncol <= 8; ncol++) {
                const void * vy[8]; float out[8]; float * outs[8];
                for (int k = 0; k < ncol; k++) {
                    for (auto & x : act) x = nd(rng);
                    tf->from_float(act.data(), acts[k].data(), n);
                    vy[k] = acts[k].data(); outs[k] = &out[k];
                }
                for (int pass = 0; pass < 2; pass++) for (int64_t r = 0; r < nrows; r++) {
                    const uint8_t * row = (pass ? wr.data() : w.data()) + r * rs;
                    fastk3::multi_iq3_xxs_avx512((int) n, ncol, outs, row, vy);
                    for (int k = 0; k < ncol; k++) {
                        float ref = 0;
                        t->vec_dot((int) n, &ref, 0, row, 0, vy[k], 0, 1);
                        cmp++;
                        if (memcmp(&ref, &out[k], 4) != 0) bad++;
                    }
                }
            }
            printf("%-8s %-20s bit-exact vs library: %s (%ld dots, %d mismatches)\n", c.name, "plugin multi avx512", bad ? "NO" : "yes", cmp, bad);
            bad_total += bad;
        }
        if (c.type == 18) {   // ENGINE-1739: the plugin's start rule (fast_iq3_dot) on this machine and library: same timer, same 5 % bar
            bool vnni = false;
            if (fastk3::usable(vnni, true)) {
                const dot_fn mine = vnni ? (dot_fn) fastk3::vec_dot_iq3_xxs_vnni : (dot_fn) fastk3::vec_dot_iq3_xxs_avx2;
                tf->from_float(act.data(), a.data(), n);
                volatile float psink = 0;
                auto timed = [&](dot_fn f) { return [&, f] { float acc = 0; for (int i = 0; i < 64; i++) { float v = 0; f((int) n, &v, 0, w.data() + (size_t) (i % nrows) * rs, 0, a.data(), 0, 1); acc += v; } psink = psink + acc; }; };
                const fastk3::pick_t pr = fastk3::pick_kernel(timed(t->vec_dot), timed(mine));
                // the plugin's own pick uses 8 blocks (2048 weights) of the bit check, these rows are n weights long: the two can differ
                printf("%-8s pick (plugin start rule, ENGINE-1739; %lld-weight rows here, 2048 in the plugin): llama.cpp's own %.0f ns, the plugin's %s %.0f ns: %s\n",
                       c.name, (long long) n, pr.lib_ns / 64, vnni ? "AVX-VNNI" : "AVX2", pr.mine_ns / 64, pr.use_library ? "llama.cpp's own (at least 5 % faster)" : "the plugin's");
            }
        }
        if (check_only) continue;
        // ---- timing: library function and variants, interleaved rounds ----
        tf->from_float(act.data(), a.data(), n);
        std::vector<Variant> all = { { "library", t->vec_dot } };
        for (auto & v : c.v) all.push_back(v);
        const int reps = 20000, rounds = 7;
        std::vector<std::vector<double>> ns(all.size());
        volatile float sink = 0; float s = 0;
        for (int r = 0; r < rounds; r++) for (size_t k = 0; k < all.size(); k++) {
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; i++) { all[k].fn((int) n, &s, 0, w.data() + (size_t) (i % nrows) * rs, 0, a.data(), 0, 1); sink += s; }
            ns[k].push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps * 1e9);
        }
        printf("%-8s %-20s %10s %10s %12s\n", c.name, "variant", "median ns", "min ns", "G weights/s");
        double base = 0;
        for (size_t k = 0; k < all.size(); k++) {
            std::sort(ns[k].begin(), ns[k].end());
            const double med = ns[k][rounds / 2];
            if (k == 0) base = med;
            printf("%-8s %-20s %10.0f %10.0f %12.2f   x%.2f\n", c.name, all[k].name, med, ns[k][0], n / med, base / med);
        }
    }
    bad_total += k512_section(cpu_path, hc, row_size, q_init, q_chunk, check_only);
    bad_total += multicol_k_section(traits, q_init, row_size, q_chunk);
    return bad_total ? 1 : 0;
}
