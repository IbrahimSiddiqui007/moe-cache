// NJAE_X and MOE_CACHE_X are the same setting (RELEASE-1853: the project is called njae for users). RELEASE-2063 R1-C: either spelling may be asked for; NJAE_X is the canonical one.
// njae_getenv("MOE_CACHE_X") and njae_getenv("NJAE_X") both return NJAE_X when it is set (NJAE wins), else MOE_CACHE_X; the patch-read name (DECODE_STATS) reads only MOE_CACHE_X. Any other name is a plain getenv. The launcher mirrors the same
// way (bin/njae_env.py), so a patched llama-server reads one value; this header covers a llama-server started without the launcher.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

// The one setting the patched llama-server reads under a MOE_CACHE_ name (grep patches/ with a left boundary: the patches' other switches are LLAMA_MOE_CACHE_*) (patches/ keep the old name; the same list is PATCH_READ in bin/njae_env.py). The plugin reads
// only the old name for it, so the plugin and the patch never disagree; a set NJAE_<name> is not used and says so once (S1, critic-3).
inline const char * njae_patch_read_suffix(const char * name) {
    static const char old_prefix[] = "MOE_CACHE_";
    static const char new_prefix[] = "NJAE_";
    static const char * const names[] = {"DECODE_STATS"};
    if (!name) {
        return nullptr;
    }
    const char * s = nullptr;
    if (std::strncmp(name, old_prefix, sizeof(old_prefix) - 1) == 0) {
        s = name + sizeof(old_prefix) - 1;
    } else if (std::strncmp(name, new_prefix, sizeof(new_prefix) - 1) == 0) {
        s = name + sizeof(new_prefix) - 1;
    } else {
        return nullptr;
    }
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

// "NJAE_X" -> "MOE_CACHE_X"; "" for any other name and for the patch-read names
inline std::string njae_old_of(const char * name) {
    static const char new_prefix[] = "NJAE_";
    if (name && std::strncmp(name, new_prefix, sizeof(new_prefix) - 1) == 0 && !njae_patch_read_suffix(name)) {
        return std::string("MOE_CACHE_") + (name + sizeof(new_prefix) - 1);
    }
    return std::string();
}

inline const char * njae_getenv(const char * name) {
    if (const char * sfx = njae_patch_read_suffix(name)) {
        const std::string n = std::string("NJAE_") + sfx;
        const std::string o = std::string("MOE_CACHE_") + sfx;          // llama-server (patches/) reads only this one
        if (std::getenv(n.c_str())) {
            static std::string warned;                                     // names already warned about (one line each)
            const std::string key = "|" + n + "|";
            if (warned.find(key) == std::string::npos) {
                warned += key;
                std::fprintf(stderr, "njae: %s is set but llama-server reads only %s for this setting: set %s (the njae launcher does this for you)\n", n.c_str(), o.c_str(), o.c_str());
            }
        }
        return std::getenv(o.c_str());
    }
    const std::string a = njae_alias_of(name);                            // asked as MOE_CACHE_X: NJAE_X first
    if (!a.empty()) {
        const char * v = std::getenv(a.c_str());
        return v ? v : std::getenv(name);
    }
    const char * v = std::getenv(name);                                    // asked as NJAE_X (or any other name): itself first
    if (v) {
        return v;
    }
    const std::string o = njae_old_of(name);
    return o.empty() ? nullptr : std::getenv(o.c_str());
}
