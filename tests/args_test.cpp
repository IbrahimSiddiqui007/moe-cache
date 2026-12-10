// Checks src/mc_args.h: the llama-server settings the plugin mirrors (repacking, --no-host, --device), parsed the way llama.cpp's common
// parser does (environment first, then the command line, last occurrence wins).
//   g++ -std=c++17 -Wall -Werror -Isrc tests/args_test.cpp -o /tmp/args_test && /tmp/args_test
#include "mc_args.h"
#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

int main() {
    using mcargs::parse_server_args;
    using V = std::vector<std::string>;
    {
        const auto r = parse_server_args(V{ "llama-server", "-m", "x.gguf" }, nullptr, nullptr, nullptr);
        CHECK(r.repack && !r.no_host && !r.device_none && r.devices.empty());
    }
    {   // flags and env names
        CHECK(!parse_server_args(V{ "s", "-nr" }, nullptr, nullptr, nullptr).repack);
        CHECK(!parse_server_args(V{ "s", "--no-repack" }, nullptr, nullptr, nullptr).repack);
        CHECK(!parse_server_args(V{ "s" }, "0", nullptr, nullptr).repack);
        CHECK(!parse_server_args(V{ "s" }, "disabled", nullptr, nullptr).repack);
        CHECK(parse_server_args(V{ "s" }, "junk", nullptr, nullptr).repack);       // llama.cpp rejects it; the default stays
        CHECK(parse_server_args(V{ "s", "--no-host" }, nullptr, nullptr, nullptr).no_host);
        CHECK(parse_server_args(V{ "s" }, nullptr, "1", nullptr).no_host);
        CHECK(!parse_server_args(V{ "s" }, nullptr, "0", nullptr).no_host);
    }
    {   // the last occurrence wins; the command line beats the environment
        CHECK(parse_server_args(V{ "s", "--no-repack", "--repack" }, nullptr, nullptr, nullptr).repack);
        CHECK(!parse_server_args(V{ "s", "--no_repack" }, nullptr, nullptr, nullptr).repack);          // llama.cpp turns _ into - in -- options
        CHECK(parse_server_args(V{ "s", "--no_host" }, nullptr, nullptr, nullptr).no_host);
        CHECK(!parse_server_args(V{ "s", "--repack", "-nr" }, nullptr, nullptr, nullptr).repack);
        CHECK(parse_server_args(V{ "s", "--repack" }, "false", nullptr, nullptr).repack);
        CHECK(!parse_server_args(V{ "s", "--device", "Vulkan1" }, nullptr, nullptr, "none").device_none);
    }
    {   // devices
        const auto a = parse_server_args(V{ "s", "-dev", "none" }, nullptr, nullptr, nullptr);
        CHECK(a.device_none && a.devices.empty());
        const auto b = parse_server_args(V{ "s", "--device", "Vulkan1,Vulkan0" }, nullptr, nullptr, nullptr);
        CHECK(!b.device_none && b.devices.size() == 2 && b.devices[0] == "Vulkan1" && b.devices[1] == "Vulkan0");
        const auto c = parse_server_args(V{ "s" }, nullptr, nullptr, "none");
        CHECK(c.device_none);
        const auto d = parse_server_args(V{ "s", "--device" }, nullptr, nullptr, nullptr);      // value missing: ignored
        CHECK(!d.device_none && d.devices.empty());
    }
    {   // CACHE-269 (b): the one-line note about llama-server's own prompt cache is printed only when nothing limits it
        using mcargs::prompt_cache_unlimited_default;
        CHECK(prompt_cache_unlimited_default(V{ "llama-server", "-m", "x.gguf" }, nullptr, nullptr));
        CHECK(!prompt_cache_unlimited_default(V{ "s", "--cache-ram", "2048" }, nullptr, nullptr));
        CHECK(!prompt_cache_unlimited_default(V{ "s", "-cram", "0" }, nullptr, nullptr));
        CHECK(!prompt_cache_unlimited_default(V{ "s", "--cache_ram", "-1" }, nullptr, nullptr));
        CHECK(!prompt_cache_unlimited_default(V{ "s" }, "4096", nullptr));                      // LLAMA_ARG_CACHE_RAM
        CHECK(!prompt_cache_unlimited_default(V{ "s" }, nullptr, "1024"));                      // the launcher (MOE_CACHE_HOST_RESERVE_MIB)
        CHECK(prompt_cache_unlimited_default(V{ "s" }, "", ""));                                // empty env values do not count
        CHECK(prompt_cache_unlimited_default(V{ "--cache-ram", "x", "s" }, nullptr, nullptr));  // args[0] is the program, not an option
    }
    {   // AUD-015: numbers from the environment are read whole and must be finite and in range
        using mcargs::parse_number;
        double x = -1;
        CHECK(parse_number("4", 0, 100, x) && x == 4);
        CHECK(parse_number(" 2.5 \n", 0, 100, x) && x == 2.5);
        CHECK(parse_number("1e1", 0, 100, x) && x == 10);
        CHECK(parse_number("0", 0, 1, x) && x == 0);
        CHECK(!parse_number("512M", 0, 1e9, x));          // was read as 512
        CHECK(!parse_number("4 GiB", 0, 100, x));
        CHECK(!parse_number("", 0, 100, x));
        CHECK(!parse_number("abc", 0, 100, x));
        CHECK(!parse_number("inf", 0, 1e9, x));           // was cast to size_t (undefined)
        CHECK(!parse_number("-inf", -1e9, 1e9, x));
        CHECK(!parse_number("nan", 0, 1, x));             // PROFILE_DECAY=nan went into the profile
        CHECK(!parse_number("0x10", 0, 1e9, x));          // LAUNCHER-005: hex is a typo on both sides (the launcher does not read it)
        CHECK(!parse_number("1.5", 0, 1, x));
        CHECK(!parse_number("-0.1", 0, 1, x));
        CHECK(!parse_number(nullptr, 0, 1, x));
        CHECK(x == 0);                                    // untouched by every failure above
    }
    {   // TRAPS-B: llama.cpp's op offload switches and the main GPU
        const auto a = parse_server_args(V{ "s" }, nullptr, nullptr, nullptr);
        CHECK(!a.no_op_offload && a.main_gpu == 0 && !a.main_gpu_set && a.split_mode == "layer");
        CHECK(parse_server_args(V{ "s", "--no-op-offload" }, nullptr, nullptr, nullptr).no_op_offload);
        CHECK(!parse_server_args(V{ "s", "-nopo" }, nullptr, nullptr, nullptr).no_op_offload);       // not a llama.cpp flag (common/arg.cpp: --no-op-offload only)
        CHECK(parse_server_args(V{ "s", "--no_op_offload" }, nullptr, nullptr, nullptr).no_op_offload);      // "_" read as "-"
        CHECK(!parse_server_args(V{ "s", "--no-op-offload", "--op-offload" }, nullptr, nullptr, nullptr).no_op_offload);   // last one wins
    }
    {   // LAUNCHER-1464 follow-up: llama.cpp's -C / -Cr / --prio / --poll (the expert threads follow them)
        const auto d = parse_server_args(V{ "s" }, nullptr, nullptr, nullptr);
        CHECK(d.cpu_mask.empty() && d.cpu_range.empty() && !d.prio_set && d.prio == 0 && !d.poll_set && d.poll == 50);
        const auto a = parse_server_args(V{ "s", "-C", "0xF0", "-Cr", "8-9", "--prio", "2", "--poll", "0" }, nullptr, nullptr, nullptr);
        CHECK(a.cpu_mask == "0xF0" && a.cpu_range == "8-9" && a.prio_set && a.prio == 2 && a.poll_set && a.poll == 0);
        CHECK(!parse_server_args(V{ "s", "--prio", "7" }, nullptr, nullptr, nullptr).prio_set);           // llama.cpp refuses it: not used
        CHECK(!parse_server_args(V{ "s", "--poll", "x" }, nullptr, nullptr, nullptr).poll_set);
        CHECK(mcargs::cpus_from_llama("0xF0", "", 64) == (std::vector<int>{ 4, 5, 6, 7 }));
        CHECK(mcargs::cpus_from_llama("3", "8-9", 64) == (std::vector<int>{ 0, 1, 8, 9 }));                  // -C and -Cr complement each other
        CHECK(mcargs::cpus_from_llama("1|0x4", "", 64) == (std::vector<int>{ 0, 2 }));                        // two -C masks are OR-ed
        CHECK(mcargs::cpus_from_llama("", "-2", 64) == (std::vector<int>{ 0, 1, 2 }) && mcargs::cpus_from_llama("", "62-", 64) == (std::vector<int>{ 62, 63 }));
        CHECK(mcargs::cpus_from_llama("0xG", "", 64).empty() && mcargs::cpus_from_llama("", "5", 64).empty());       // invalid: llama.cpp does not start
        CHECK(mcargs::cpus_from_llama("", "", 64).empty());
        const auto two = parse_server_args(V{ "s", "-C", "1", "--cpu-mask", "2" }, nullptr, nullptr, nullptr);
        CHECK(mcargs::cpus_from_llama(two.cpu_mask, two.cpu_range, 64) == (std::vector<int>{ 0, 1 }));
        const auto m = parse_server_args(V{ "s", "-mg", "1" }, nullptr, nullptr, nullptr);
        CHECK(m.main_gpu == 1 && m.main_gpu_set);
        const auto m2 = parse_server_args(V{ "s", "--main-gpu", "2", "-sm", "none" }, nullptr, nullptr, nullptr);
        CHECK(m2.main_gpu == 2 && m2.main_gpu_set && m2.split_mode == "none");
        const auto m3 = parse_server_args(V{ "s" }, nullptr, nullptr, nullptr, "3", "none");                // LLAMA_ARG_MAIN_GPU, LLAMA_ARG_SPLIT_MODE
        CHECK(m3.main_gpu == 3 && m3.main_gpu_set && m3.split_mode == "none");
        const auto m4 = parse_server_args(V{ "s", "-mg", "0", "--split-mode", "row" }, nullptr, nullptr, nullptr, "3", "none");   // command line after the environment
        CHECK(m4.main_gpu == 0 && m4.split_mode == "row");
        const auto m5 = parse_server_args(V{ "s", "-mg", "x1" }, nullptr, nullptr, nullptr);                // not a number: ignored
        CHECK(m5.main_gpu == 0 && !m5.main_gpu_set);
        CHECK(!parse_server_args(V{ "s", "-mg" }, nullptr, nullptr, nullptr).main_gpu_set);                 // value missing
        CHECK(parse_server_args(V{ "s", "-mg", "-1" }, nullptr, nullptr, nullptr).main_gpu == -1);
    }
    if (fails) {
        fprintf(stderr, "args_test: %d failure(s)\n", fails);
        return 1;
    }
    printf("args_test: all checks passed\n");
    return 0;
}
