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
        // DECODE-1741 (critic-2 7dc570c7 F1): drafting and its maximum, for the pause count's short graph
        { const auto d0 = parse_server_args(V{ "s", "-m", "x.gguf" }, nullptr, nullptr, nullptr);
          CHECK(!d0.drafting && d0.draft_max == -1);
          CHECK(parse_server_args(V{ "s", "--spec-type", "ngram-simple" }, nullptr, nullptr, nullptr).drafting);
          CHECK(!parse_server_args(V{ "s", "--spec-type", "none" }, nullptr, nullptr, nullptr).drafting);
          CHECK(parse_server_args(V{ "s", "-md", "d.gguf" }, nullptr, nullptr, nullptr).drafting);
          CHECK(parse_server_args(V{ "s", "--mtp" }, nullptr, nullptr, nullptr).drafting);
          CHECK(parse_server_args(V{ "s", "--spec-type", "ngram-simple", "--spec-draft-n-max", "24" }, nullptr, nullptr, nullptr).draft_max == 24);
          CHECK(parse_server_args(V{ "s", "--draft-max", "16", "--draft_max", "8" }, nullptr, nullptr, nullptr).draft_max == 8); }   // last wins, _ as -
        // DECODE-1741 N2 (critic-2 7ff3dfe6): --spec-draft-model / -hfd count; config.ini as the server reads it
        { CHECK(parse_server_args(V{ "s", "--spec-draft-model", "d.gguf" }, nullptr, nullptr, nullptr).drafting);
          CHECK(parse_server_args(V{ "s", "-hfd", "org/repo" }, nullptr, nullptr, nullptr).drafting);
          bool d = false; int m = -1;
          mcargs::ini_drafting("spec-type = ngram-simple ; a comment\nspec-draft-n-max=24#x\n[other]\nspec-draft-n-max = 99\n", d, m);
          CHECK(d && m == 24);                                               // before any header = default; another section is not read
          d = false; m = -1;
          mcargs::ini_drafting("[*]\nspec-type = none\n[default]\nLLAMA_ARG_SPEC_DRAFT_MODEL = d.gguf\n", d, m);
          CHECK(d && m == -1);                                               // "none" adds nothing; a draft model alone is drafting
          d = false; m = -1;
          mcargs::ini_drafting("[default]\nspec-draft-n-max = 8\n[default]\nmodel = x\n", d, m);
          CHECK(!d && m == -1);                                              // a repeated header resets its section
          d = false; m = -1;
          mcargs::ini_drafting("# only a comment\n[ * ]\nspec-type=mtp\n", d, m);
          CHECK(!d); }                                                       // "[ * ]" keeps the blank before "]": not the "*" section (as the server)
        // DECODE-1741 N3 (critic-2 565166c7): the config.ini files, as the pinned server finds them; empty = unset; the passwd home when HOME is unset
        { using P = std::vector<std::string>;
          CHECK(mcargs::llama_config_ini_paths(false, nullptr, nullptr, "/x", "/h", "/p") == P({ "/etc/llama.cpp/config.ini", "/x/llama.cpp/config.ini" }));
          CHECK(mcargs::llama_config_ini_paths(false, nullptr, nullptr, "", "/h", "/p") == P({ "/etc/llama.cpp/config.ini", "/h/.config/llama.cpp/config.ini" }));
          CHECK(mcargs::llama_config_ini_paths(false, nullptr, nullptr, nullptr, nullptr, "/p") == P({ "/etc/llama.cpp/config.ini", "/p/.config/llama.cpp/config.ini" }));
          CHECK(mcargs::llama_config_ini_paths(false, nullptr, nullptr, nullptr, "", nullptr) == P({ "/etc/llama.cpp/config.ini" }));
          CHECK(mcargs::llama_config_ini_paths(true, "C:\\PD", "C:\\AD", "/x", "/h", "/p") == P({ "C:\\PD\\llama.cpp\\config.ini", "C:\\AD\\llama.cpp\\config.ini" }));
          CHECK(mcargs::llama_config_ini_paths(true, nullptr, "", nullptr, nullptr, nullptr).empty()); }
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
    {   // LAUNCHER-1464 follow-up: llama.cpp's thread flags (the expert threads follow them; common/arg.cpp + common.cpp, b12969)
        const auto d = parse_server_args(V{ "s" }, nullptr, nullptr, nullptr);
        CHECK(!d.cpu.has_mask() && !d.cpu.strict && !d.cpu.prio_set && d.cpu.prio == 0 && !d.cpu.poll_set && d.cpu.poll == 50 && d.threads == -1 && d.threads_batch == -1);
        const auto a = parse_server_args(V{ "s", "-C", "0xF0", "-Cr", "8-9", "--cpu-strict", "1", "--prio", "2", "--poll", "0" }, nullptr, nullptr, nullptr);
        CHECK(a.cpu.mask == "0xF0" && a.cpu.range == "8-9" && a.cpu.strict && a.cpu.prio_set && a.cpu.prio == 2 && a.cpu.poll_set && a.cpu.poll == 0);
        // no -tb: the batch threads take every decode setting (postprocess_cpu_params), even when -Cb is given
        const auto nb = parse_server_args(V{ "s", "-C", "3", "--cpu-strict", "1", "-Cb", "C" }, nullptr, nullptr, nullptr);
        CHECK(nb.cpu_batch.mask == "3" && nb.cpu_batch.strict && &role_params(nb, 8) == &nb.cpu);
        // -tb: the batch pool has its own settings, defaults when not given
        const auto tb = parse_server_args(V{ "s", "-t", "6", "-tb", "8", "-C", "3", "--cpu-strict", "1", "-Cb", "C", "--prio-batch", "1", "--poll-batch", "7" },
                                          nullptr, nullptr, nullptr);
        CHECK(tb.cpu_batch.mask == "C" && !tb.cpu_batch.strict && tb.cpu_batch.prio == 1 && tb.cpu_batch.poll == 7 && tb.cpu.mask == "3" && tb.cpu.strict);
        CHECK(&role_params(tb, 8) == &tb.cpu_batch && &role_params(tb, 6) == &tb.cpu);
        bool amb = false;
        const auto same = parse_server_args(V{ "s", "-t", "8", "-tb", "8", "-Cb", "C" }, nullptr, nullptr, nullptr);
        CHECK(&role_params(same, 8, &amb) == &same.cpu && amb);              // the same count: not told apart, decode settings, said
        // std::stoi / std::stoul semantics: trailing characters ignored, base 10 (0x10 is 0), no clamp, -1 wraps
        CHECK(parse_server_args(V{ "s", "--prio", "2x" }, nullptr, nullptr, nullptr).cpu.prio == 2);
        CHECK(!parse_server_args(V{ "s", "--prio", "7" }, nullptr, nullptr, nullptr).cpu.prio_set);         // llama.cpp refuses it: not used
        CHECK(parse_server_args(V{ "s", "--poll", "150" }, nullptr, nullptr, nullptr).cpu.poll == 150);
        CHECK(parse_server_args(V{ "s", "--poll", "0x10" }, nullptr, nullptr, nullptr).cpu.poll == 0);
        CHECK(parse_server_args(V{ "s", "--poll", "-1" }, nullptr, nullptr, nullptr).cpu.poll == 0xFFFFFFFFu);
        CHECK(!parse_server_args(V{ "s", "--poll", "x" }, nullptr, nullptr, nullptr).cpu.poll_set);
        CHECK(!parse_server_args(V{ "s", "--cpu-strict", "0" }, nullptr, nullptr, nullptr).cpu.strict);
        CHECK(mcargs::cpus_from_llama("0xF0", "", 64) == (std::vector<int>{ 4, 5, 6, 7 }));
        CHECK(mcargs::cpus_from_llama("3", "8-9", 64) == (std::vector<int>{ 0, 1, 8, 9 }));                  // -C and -Cr complement each other
        CHECK(mcargs::cpus_from_llama("1|0x4", "", 64) == (std::vector<int>{ 0, 2 }));                        // two -C masks are OR-ed
        CHECK(mcargs::cpus_from_llama("", "0-1|4-4", 64) == (std::vector<int>{ 0, 1, 4 }));                  // two -Cr ranges are OR-ed
        CHECK(mcargs::cpus_from_llama("", "-2", 64) == (std::vector<int>{ 0, 1, 2 }) && mcargs::cpus_from_llama("", "62-", 64) == (std::vector<int>{ 62, 63 }));
        CHECK(mcargs::cpus_from_llama("0xG", "", 64).empty() && mcargs::cpus_from_llama("", "5", 64).empty());       // invalid: llama.cpp does not start
        CHECK(mcargs::cpus_from_llama("", "", 64).empty());
        const auto two = parse_server_args(V{ "s", "-C", "1", "--cpu-mask", "2", "-Cr", "4-4", "-Cr", "6-6" }, nullptr, nullptr, nullptr);
        CHECK(mcargs::cpus_from_llama(two.cpu.mask, two.cpu.range, 64) == (std::vector<int>{ 0, 1, 4, 6 }));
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
    {   // PLUGIN-1928 F3d: llama.cpp's batch sizes for the fit check (n_batch 2048, n_ubatch 512 by default; the micro-batch is the smaller)
        using mcargs::parse_batch_args;
        const auto d = parse_batch_args(V{ "s", "-m", "x.gguf" }, nullptr, nullptr);
        CHECK(d.read && d.ok && d.n_batch == 2048 && d.n_ubatch == 512 && d.ubatch() == 512);
        const auto l = parse_batch_args(V{ "s", "-ub", "2048", "-b", "2048" }, nullptr, nullptr);      // the launcher's plan
        CHECK(l.ok && l.ubatch() == 2048);
        CHECK(parse_batch_args(V{ "s", "--ubatch-size", "4096", "--batch-size", "2048" }, nullptr, nullptr).ubatch() == 2048);   // capped by n_batch
        CHECK(parse_batch_args(V{ "s", "-b", "256" }, nullptr, nullptr).ubatch() == 256);
        CHECK(parse_batch_args(V{ "s" }, "1024", "1024").ubatch() == 1024);                                // environment
        CHECK(parse_batch_args(V{ "s", "-ub", "128" }, nullptr, "1024").ubatch() == 128);                 // the command line beats it
        CHECK(parse_batch_args(V{ "s", "-ub", "128", "-ub", "2048" }, nullptr, nullptr).ubatch() == 2048);   // the last one wins
        CHECK(!parse_batch_args(V{ "s", "-ub", "x" }, nullptr, nullptr).ok);                              // llama.cpp refuses it: the caller's fallback
        CHECK(!parse_batch_args(V{ "s", "-ub", "-5" }, nullptr, nullptr).ok);
        CHECK(parse_batch_args(V{ "s", "-ub", "0" }, nullptr, nullptr).ubatch() == 2048);                 // 0 is n_batch, not a bad value
        CHECK(!parse_batch_args(V{ "s" }, nullptr, "junk").ok);
        CHECK(!parse_batch_args(V{}, nullptr, nullptr).read);                                            // no command line could be read
        CHECK(!d.ub_given && l.ub_given && parse_batch_args(V{ "s" }, nullptr, "256").ub_given);        // the line says when the default 512 is used
        CHECK(parse_batch_args(V{ "s", "--ubatch_size", "1024" }, nullptr, nullptr).ubatch() == 1024);    // llama.cpp turns _ into - in -- options
        CHECK(parse_batch_args(V{ "s", "--batch_size", "256" }, nullptr, nullptr).ubatch() == 256);
        CHECK(parse_batch_args(V{ "s", "-ub", "0", "-b", "1024" }, nullptr, nullptr).ubatch() == 1024);   // -ub 0: n_batch (llama-context.cpp)
        {   // "--ubatch-size=2048" is an invalid argument to llama.cpp (common/arg.cpp, no = form): not read, the default stays
            const auto e = parse_batch_args(V{ "s", "--ubatch-size=2048" }, nullptr, nullptr);
            CHECK(e.ok && !e.ub_given && e.ubatch() == 512);
        }
    }
    if (fails) {
        fprintf(stderr, "args_test: %d failure(s)\n", fails);
        return 1;
    }
    printf("args_test: all checks passed\n");
    return 0;
}
