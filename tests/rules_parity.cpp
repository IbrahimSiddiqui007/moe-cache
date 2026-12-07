// TOOLS-1419: the plugin's side of tests/rules_parity_test.py. Reads "rule<TAB>input" lines (inputs already unescaped as hex) and prints the answer of the
// code the plugin itself compiles (these headers are included by src/moe_cache_plugin.cpp).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include "mc_api_pick.h"
#include "mc_args.h"
#include "mc_env.h"
#include "mc_prompt_offload.h"
#include "mc_ramcap.h"
#include "mc_warm_plan.h"

static std::string unhex(const std::string & h) {
    std::string r;
    for (size_t i = 0; i + 1 < h.size(); i += 2) r += (char) strtol(h.substr(i, 2).c_str(), nullptr, 16);
    return r;
}

static const char * on_off(bool b) { return b ? "on" : "off"; }

int main() {
    std::string line;
    while (std::getline(std::cin, line)) {
        const size_t a = line.find(' '), b = line.find(' ', a + 1);
        const std::string rule = line.substr(0, a), kind = line.substr(a + 1, b - a - 1), rest = line.substr(b + 1);
        const std::string text = unhex(rest.substr(0, rest.find(' ')));
        const char * v = kind == "unset" ? nullptr : text.c_str();
        if (rule == "api") {
            const int api = moe_cache_api_of_ggml(v ? v : "");
            if (api < 0) puts("-"); else printf("%d\n", api);
        } else if (rule == "ramcap") {
            const size_t total = (size_t) strtoull(rest.substr(rest.find(' ') + 1).c_str(), nullptr, 10);
            const size_t cap = mcram::cap_of(v, total);
            if (cap == (size_t) -1) puts("off"); else printf("%llu\n", (unsigned long long) cap);
        } else if (rule == "number" || rule == "gib") {
            double x = 0.0;
            if (mcargs::parse_number(v, 0.0, rule == "gib" ? 1048576.0 : 1e9, x)) printf("%.17g\n", x == 0 ? 0.0 : x); else puts("typo");
        } else if (rule == "prefetch") {
            puts(on_off(mcwarm::switch_value(v, true)));
        } else if (rule == "offload") {
            puts(on_off(mcpo::threshold(v, 8) > 0));
        } else if (rule == "pack") {
            puts(on_off(mcenv::pack_value(v)));
        } else if (rule == "view") {
            puts(on_off(mcenv::view_value(v)));
        } else if (rule == "chunks") {
            puts(mcenv::gpu_chunks_value(v) == 0 ? "whole" : "split");
        } else {
            puts("unknown-rule");
        }
    }
    return 0;
}
