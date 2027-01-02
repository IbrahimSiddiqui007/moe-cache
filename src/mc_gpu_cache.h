#pragma once
// v0.4.3: Hardware-general GPU L2 / Infinity Cache detector & hot-slab budget calculator.
// Modern GPUs carry 48-96+ MiB of on-die L2/Infinity Cache (RDNA 3/4, Ada, Blackwell) vs
// 4-6 MiB on legacy GPUs (V100, MI50, RTX 3090). Packing the hottest MoE experts contiguously
// at the front of the GPU hybrid bank maximizes on-chip cache residency across AMD and NVIDIA.
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

namespace mcgpucache {

struct gpu_l2_info_t {
    size_t l2_mib = 0;                // detected on-die L2 / MALL / Infinity Cache size in MiB
    size_t hot_slab_mib = 0;          // recommended contiguous hot-expert slab (75% when >= 32 MiB)
    int    xcd_count = 1;             // AMD CDNA 3/4 multi-XCD chiplet count (8 on MI300X/MI325X/MI350X)
    bool   nontemporal_cold = false;  // bypass MALL/Infinity Cache/L2 for cold streaming weights
    const char * tier = "legacy";
};

inline std::string to_lower_ascii(const char * s) {
    std::string out;
    if (!s) { return out; }
    out.reserve(std::strlen(s));
    for (const unsigned char * p = (const unsigned char *) s; *p; ++p) {
        out.push_back((char) std::tolower(*p));
    }
    return out;
}

// Detect on-die L2 / MALL / Infinity Cache size in MiB from device description string (plus optional override).
inline gpu_l2_info_t detect_gpu_l2(const char * dev_desc, size_t override_mib = 0) {
    size_t l2 = override_mib;
    int xcds = 1;
    bool nt_cold = false;
    const std::string d = to_lower_ascii(dev_desc);
    // AMD CDNA 3 / 4 Datacenter Instinct (MALL + 8 XCDs)
    if (d.find("mi355") != std::string::npos || d.find("mi350") != std::string::npos || d.find("gfx950") != std::string::npos) {
        if (l2 == 0) { l2 = 256; }
        xcds = 8;
        nt_cold = true;
    } else if (d.find("mi325") != std::string::npos || d.find("mi300") != std::string::npos || d.find("gfx942") != std::string::npos) {
        if (l2 == 0) { l2 = 256; }
        xcds = 8;
        nt_cold = true;
    } else if (d.find("7900 xtx") != std::string::npos || d.find("gfx1100") != std::string::npos) {
        if (l2 == 0) { l2 = 96; }
        nt_cold = true;
    } else if (d.find("7900 xt") != std::string::npos || d.find("7900 gre") != std::string::npos) {
        if (l2 == 0) { l2 = 80; }
        nt_cold = true;
    } else if (d.find("9070") != std::string::npos || d.find("gfx1201") != std::string::npos) {
        if (l2 == 0) { l2 = 64; }
        nt_cold = true;
    } else if (d.find("7800 xt") != std::string::npos || d.find("gfx1101") != std::string::npos) {
        if (l2 == 0) { l2 = 64; }
        nt_cold = true;
    } else if (d.find("7700 xt") != std::string::npos) {
        if (l2 == 0) { l2 = 48; }
        nt_cold = true;
    } else if (d.find("6950") != std::string::npos || d.find("6900") != std::string::npos || d.find("6800") != std::string::npos) {
        if (l2 == 0) { l2 = 128; }
        nt_cold = true;
    } else if (d.find("6700") != std::string::npos || d.find("6750") != std::string::npos) {
        if (l2 == 0) { l2 = 96; }
        nt_cold = true;
    }
    // NVIDIA Datacenter (Hopper / Blackwell / Ada L40S) & Consumer (RTX 40 / RTX 50)
    else if (d.find("b300") != std::string::npos || d.find("b200") != std::string::npos || d.find("gb200") != std::string::npos) {
        if (l2 == 0) { l2 = 126; }
        nt_cold = true;
    } else if (d.find("h200") != std::string::npos || d.find("h100") != std::string::npos) {
        if (l2 == 0) { l2 = 50; }
        nt_cold = true;
    } else if (d.find("l40s") != std::string::npos || d.find("l40") != std::string::npos) {
        if (l2 == 0) { l2 = 96; }
        nt_cold = true;
    } else if (d.find("5090") != std::string::npos) {
        if (l2 == 0) { l2 = 96; }
        nt_cold = true;
    } else if (d.find("4090") != std::string::npos) {
        if (l2 == 0) { l2 = 72; }
        nt_cold = true;
    } else if (d.find("5080") != std::string::npos || d.find("4080") != std::string::npos) {
        if (l2 == 0) { l2 = 64; }
        nt_cold = true;
    } else if (d.find("5070 ti") != std::string::npos || d.find("4070 ti") != std::string::npos || d.find("4070 super") != std::string::npos) {
        if (l2 == 0) { l2 = 48; }
        nt_cold = true;
    } else if (d.find("4070") != std::string::npos || d.find("5070") != std::string::npos) {
        if (l2 == 0) { l2 = 36; }
        nt_cold = true;
    } else if (d.find("4060") != std::string::npos) {
        if (l2 == 0) { l2 = 24; }
    }
    // Legacy / small-L2 GPUs (V100, MI50, Radeon VII, RTX 3090, P40)
    else if (d.find("3090") != std::string::npos || d.find("3080") != std::string::npos || d.find("v100") != std::string::npos) {
        if (l2 == 0) { l2 = 6; }
    } else if (d.find("mi50") != std::string::npos || d.find("mi60") != std::string::npos || d.find("radeon vii") != std::string::npos || d.find("gfx906") != std::string::npos) {
        if (l2 == 0) { l2 = 4; }
    }
    gpu_l2_info_t info;
    info.l2_mib = l2;
    info.xcd_count = xcds;
    info.nontemporal_cold = nt_cold || (l2 >= 48);
    if (l2 >= 32) {
        info.hot_slab_mib = (l2 * 3) / 4; // reserve 25% headroom for KV/activations
        info.tier = (xcds > 1) ? "datacenter-mall-xcd" : (l2 >= 64 ? "large-l2-infinity" : "medium-l2");
    } else {
        info.hot_slab_mib = 0;
        info.tier = "legacy-small-l2";
    }
    return info;
}

// AMD CDNA 3/4 XCD Workgroup-ID Swizzling (bijective mapping of flat pid -> (tile_m, tile_n)).
// Groups contiguous M x N tiles onto the same physical XCD to maximize local L2 hit rate and avoid cross-XCD traffic.
struct xcd_tile_t {
    int tile_m = 0;
    int tile_n = 0;
};

inline xcd_tile_t swizzle_xcd_pid(int pid, int tiles_m, int tiles_n, int xcd_count, int group_m = 8) {
    const int total = tiles_m * tiles_n;
    if (pid < 0 || pid >= total || tiles_m <= 0 || tiles_n <= 0) {
        return { 0, 0 };
    }
    int mapped_pid = pid;
    if (xcd_count > 1) {
        // Round-robin dispatch across XCDs means pid % xcd_count selects the XCD.
        // Invert round-robin into contiguous chunks per XCD so each XCD processes spatially adjacent tiles.
        const int xcd = pid % xcd_count;
        const int local = pid / xcd_count;
        const int base = total / xcd_count;
        const int rem  = total % xcd_count;
        const int xcd_offset = xcd * base + std::min(xcd, rem);
        mapped_pid = xcd_offset + local;
    }
    const int gm = std::max(1, std::min(group_m, tiles_m));
    const int num_pid_in_group = gm * tiles_n;
    const int group_id = mapped_pid / num_pid_in_group;
    const int first_m = group_id * gm;
    const int group_size_m = std::min(tiles_m - first_m, gm);
    const int in_group = mapped_pid % num_pid_in_group;
    return { first_m + (in_group % group_size_m), in_group / group_size_m };
}

// CPU-side non-temporal prefetch helper for cold MoE experts so cold reads do not evict hot experts from 3D V-Cache L3.
inline void prefetch_cold_nta(const void * ptr) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 0); // _MM_HINT_NTA
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch((const char *) ptr, _MM_HINT_NTA);
#else
    (void) ptr;
#endif
}

// Zero-link-dependency CUDA L2 persisting-window hook (cudaAccessPolicyWindow).
// Uses RTLD_NOLOAD / GetModuleHandleA so it NEVER loads CUDA on AMD/Vulkan/CPU systems;
// only activates when libcudart is already loaded in the process and base_ptr is a CUDA device ptr.
struct cuda_l2_pin_result_t {
    bool   pinned = false;
    size_t pinned_bytes = 0;
};

inline cuda_l2_pin_result_t try_cuda_l2_pin(void * base_ptr, size_t want_bytes, int device_id = 0) {
    cuda_l2_pin_result_t res;
    if (!base_ptr || want_bytes < (1u << 20)) { return res; }
    // ABI-matched CUDA Runtime API types (no <cuda_runtime.h> dependency)
    struct apw_t {
        void * base_ptr;
        size_t num_bytes;
        float  hit_ratio;
        int    hit_prop;   // 2 = cudaAccessPropertyPersisting
        int    miss_prop;  // 1 = cudaAccessPropertyStreaming
    };
    union attr_val_t {
        apw_t    access_policy_window;
        uint64_t pad[8];
    };
    using get_attr_fn = int (*)(int *, int, int);
    using get_dev_fn  = int (*)(int *);
    using set_dev_fn  = int (*)(int);
    using set_lim_fn  = int (*)(int, size_t);
    using set_str_fn  = int (*)(void *, int, const attr_val_t *);

    get_attr_fn fn_get_attr = nullptr;
    get_dev_fn  fn_get_dev  = nullptr;
    set_dev_fn  fn_set_dev  = nullptr;
    set_lim_fn  fn_set_lim  = nullptr;
    set_str_fn  fn_set_str  = nullptr;

#if defined(_WIN32)
    HMODULE h = nullptr;
    const char * names[] = { "cudart64_13.dll", "cudart64_12.dll", "cudart64_110.dll", nullptr };
    for (int i = 0; names[i] && !h; ++i) { h = GetModuleHandleA(names[i]); }
    if (!h) { return res; }
    fn_get_attr = (get_attr_fn) (void *) GetProcAddress(h, "cudaDeviceGetAttribute");
    fn_get_dev  = (get_dev_fn)  (void *) GetProcAddress(h, "cudaGetDevice");
    fn_set_dev  = (set_dev_fn)  (void *) GetProcAddress(h, "cudaSetDevice");
    fn_set_lim  = (set_lim_fn)  (void *) GetProcAddress(h, "cudaDeviceSetLimit");
    fn_set_str  = (set_str_fn)  (void *) GetProcAddress(h, "cudaStreamSetAttribute");
#elif defined(__linux__)
    void * h = nullptr;
    const char * names[] = { "libcudart.so", "libcudart.so.12", "libcudart.so.13", "libcudart.so.11.0", nullptr };
    for (int i = 0; names[i] && !h; ++i) { h = dlopen(names[i], RTLD_NOLOAD | RTLD_LAZY); }
    if (!h) { return res; }
    fn_get_attr = (get_attr_fn) dlsym(h, "cudaDeviceGetAttribute");
    fn_get_dev  = (get_dev_fn)  dlsym(h, "cudaGetDevice");
    fn_set_dev  = (set_dev_fn)  dlsym(h, "cudaSetDevice");
    fn_set_lim  = (set_lim_fn)  dlsym(h, "cudaDeviceSetLimit");
    fn_set_str  = (set_str_fn)  dlsym(h, "cudaStreamSetAttribute");
    dlclose(h); // balance RTLD_NOLOAD refcount
#else
    (void) device_id;
    return res;
#endif
    if (!fn_get_attr || !fn_set_lim || !fn_set_str) { return res; }
    int prev_dev = -1;
    bool switched = false;
    if (fn_get_dev && fn_set_dev && fn_get_dev(&prev_dev) == 0 && prev_dev != device_id) {
        if (fn_set_dev(device_id) != 0) { return res; }
        switched = true;
    }
    int max_persist = 0, max_win = 0;
    // 108 = cudaDevAttrMaxPersistingL2CacheSize, 109 = cudaDevAttrMaxAccessPolicyWindowSize (CUDA 11+)
    if (fn_get_attr(&max_persist, 108, device_id) == 0 && max_persist > 0) {
        size_t cap = std::min<size_t>(want_bytes, (size_t) max_persist);
        if (fn_get_attr(&max_win, 109, device_id) == 0 && max_win > 0) {
            cap = std::min<size_t>(cap, (size_t) max_win);
        }
        // 6 = cudaLimitPersistingL2CacheSize
        if (fn_set_lim(6, cap) == 0) {
            attr_val_t val;
            std::memset(&val, 0, sizeof(val));
            val.access_policy_window.base_ptr  = base_ptr;
            val.access_policy_window.num_bytes = cap;
            val.access_policy_window.hit_ratio = 1.0f;
            val.access_policy_window.hit_prop  = 2; // cudaAccessPropertyPersisting
            val.access_policy_window.miss_prop = 1; // cudaAccessPropertyStreaming
            // stream=nullptr (default stream), attr=1 (cudaStreamAttributeAccessPolicyWindow)
            if (fn_set_str(nullptr, 1, &val) == 0) {
                res.pinned = true;
                res.pinned_bytes = cap;
            }
        }
    }
    if (switched) { fn_set_dev(prev_dev); }
    return res;
}

} // namespace mcgpucache
