// TRAPS-E: MOE_CACHE_TEST_* environment switches change what the plugin computes or how fast (MOE_CACHE_TEST_DUP_IDS rewrites router ids,
// MOE_CACHE_TEST_POISON_READS / _READ_DELAY_US / _INPAGE_ERROR / _SKIP_PCT inject faults or skip work) and most of them said nothing. One start
// warning names every one that is set, found by a prefix scan of the environment (so a new switch is covered without a list), and the active: line
// lists them. Compile-time -D MOE_CACHE_TEST_* defines are not covered. Header-only, no ggml: tests/test_switches_test.cpp includes it.
#pragma once
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#ifndef _WIN32
#include <unistd.h>     // environ
#endif

namespace mctest {

constexpr const char * PREFIX = "MOE_CACHE_TEST_";

// entries: "NAME=value" strings (the environment). Returns the set test switches, sorted, as "NAME=value" (a blank value counts as unset).
inline std::vector<std::string> set_switches(const std::vector<std::string> & entries) {
    std::vector<std::string> out;
    const size_t pl = strlen(PREFIX);
    for (const std::string & e : entries) {
        const size_t eq = e.find('=');
        if (eq == std::string::npos || eq <= pl || e.compare(0, pl, PREFIX) != 0) {
            continue;
        }
        const std::string v = e.substr(eq + 1);
        if (v.find_first_not_of(" \t\r\n") == std::string::npos) {
            continue;
        }
        out.push_back(e);
    }
    std::sort(out.begin(), out.end());
    return out;
}

// the start warning; "" when none is set
inline std::string warning_line(const std::vector<std::string> & sw) {
    if (sw.empty()) {
        return "";
    }
    std::string o = "moe-cache: WARNING: test switches set:";
    for (const std::string & x : sw) {
        o += " " + x;
    }
    return o + " (test-only, they change results)";
}

// the part of the active: line ("" when none is set)
inline std::string active_part(const std::vector<std::string> & sw) {
    std::string o;
    for (const std::string & x : sw) {
        o += " " + x;
    }
    return o;
}

// this process's environment as "NAME=value" strings
inline std::vector<std::string> process_environment() {
    std::vector<std::string> r;
#ifdef _WIN32
    char ** env = _environ;
#else
    char ** env = environ;
#endif
    for (; env && *env; env++) {
        r.emplace_back(*env);
    }
    return r;
}

// read once (the environment the server started with)
inline const std::vector<std::string> & from_environment() {
    static const std::vector<std::string> sw = set_switches(process_environment());
    return sw;
}

}  // namespace mctest
