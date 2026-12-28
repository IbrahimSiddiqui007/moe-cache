// NJAE_X and MOE_CACHE_X are the same setting (RELEASE-1853: the project is called njae for users; the in-process names stay MOE_CACHE_*).
// njae_getenv("MOE_CACHE_X") returns NJAE_X when it is set (NJAE wins), else MOE_CACHE_X. Any other name is a plain getenv. The launcher mirrors the same
// way (bin/njae_env.py), so a patched llama-server reads one value; this header covers a llama-server started without the launcher.
#pragma once
#include <cstdlib>
#include <cstring>
#include <string>

// "MOE_CACHE_X" -> "NJAE_X"; "" for any other name
inline std::string njae_alias_of(const char * name) {
    static const char old_prefix[] = "MOE_CACHE_";
    if (name && std::strncmp(name, old_prefix, sizeof(old_prefix) - 1) == 0) {
        return std::string("NJAE_") + (name + sizeof(old_prefix) - 1);
    }
    return std::string();
}

inline const char * njae_getenv(const char * name) {
    const std::string a = njae_alias_of(name);
    if (!a.empty()) {
        const char * v = std::getenv(a.c_str());
        if (v) {
            return v;
        }
    }
    return std::getenv(name);
}
