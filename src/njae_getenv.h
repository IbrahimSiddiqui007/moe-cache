// NJAE_X and MOE_CACHE_X are the same setting (RELEASE-1853: the project is called njae for users; the in-process names stay MOE_CACHE_*).
// njae_getenv("MOE_CACHE_X") returns NJAE_X when it is set (NJAE wins), else MOE_CACHE_X; the 13 patch-read names read only MOE_CACHE_X. Any other name is a plain getenv. The launcher mirrors the same
// way (bin/njae_env.py), so a patched llama-server reads one value; this header covers a llama-server started without the launcher.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

// The 13 settings the patched llama-server reads itself (patches/ keep the old name; the same list is PATCH_READ in bin/njae_env.py). The plugin reads
// only the old name for these, so the plugin and the patch never disagree; a set NJAE_<name> is not used and says so once (S1, critic-3).
inline const char * njae_patch_read_suffix(const char * name) {
    static const char old_prefix[] = "MOE_CACHE_";
    static const char * const names[] = {"BORROW_LIMITED", "DECODE_STATS", "GPU_CACHE", "GPU_DEVICE_LOCAL", "GPU_FREE_AFTER_PROMPT", "GPU_MIN_TOKENS",
                                         "HANDOVER", "HYBRID", "PREFETCH_EXPERTS", "SCALE_COUNT", "SEG_TIMES", "WARM_PROFILE", "WARMUP"};
    if (!name || std::strncmp(name, old_prefix, sizeof(old_prefix) - 1) != 0) {
        return nullptr;
    }
    const char * s = name + sizeof(old_prefix) - 1;
    for (const char * n : names) {
        if (std::strcmp(s, n) == 0) {
            return s;
        }
    }
    return nullptr;
}

// "MOE_CACHE_X" -> "NJAE_X"; "" for any other name and for the patch-read names
inline std::string njae_alias_of(const char * name) {
    static const char old_prefix[] = "MOE_CACHE_";
    if (name && std::strncmp(name, old_prefix, sizeof(old_prefix) - 1) == 0 && !njae_patch_read_suffix(name)) {
        return std::string("NJAE_") + (name + sizeof(old_prefix) - 1);
    }
    return std::string();
}

inline const char * njae_getenv(const char * name) {
    if (const char * sfx = njae_patch_read_suffix(name)) {
        const std::string n = std::string("NJAE_") + sfx;
        if (std::getenv(n.c_str())) {
            static std::string warned;                                     // names already warned about (one line each)
            const std::string key = "|" + n + "|";
            if (warned.find(key) == std::string::npos) {
                warned += key;
                std::fprintf(stderr, "njae: %s is set but llama-server reads only %s for this setting: set %s (the njae launcher does this for you)\n", n.c_str(), name, name);
            }
        }
        return std::getenv(name);
    }
    const std::string a = njae_alias_of(name);
    if (!a.empty()) {
        const char * v = std::getenv(a.c_str());
        if (v) {
            return v;
        }
    }
    return std::getenv(name);
}
