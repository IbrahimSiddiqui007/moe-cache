// moe-cache plugin part: the llama-server settings the plugin has to mirror to stay identical to stock (repacking, host buffer, devices).
// Plain C++ without ggml, so tests/args_test.cpp can check it on its own. llama.cpp's common argument parser applies the environment first and
// then the command line, where the last occurrence wins; flags take their value as the next argument ("--device Vulkan1", no "=" form).
#pragma once
#include <map>
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

namespace mcargs {

// llama.cpp's common_arg_utils::is_truthy / is_falsey
inline bool truthy(const char * v) {
    return v && (!strcmp(v, "on") || !strcmp(v, "enabled") || !strcmp(v, "true") || !strcmp(v, "1"));
}
inline bool falsey(const char * v) {
    return v && (!strcmp(v, "off") || !strcmp(v, "disabled") || !strcmp(v, "false") || !strcmp(v, "0"));
}

// AUD-015: a number from an environment variable, all of it: "512M" or "1e999" or "nan" is not a number here (strtod alone reads "512M" as 512 and
// "inf" as infinity). Leading and trailing white space is allowed. lo..hi is the accepted range (inclusive).
inline bool parse_number(const char * txt, double lo, double hi, double & out) {
    if (!txt) {
        return false;
    }
    for (const char * c = txt; *c; c++) {
        if (*c == 'x' || *c == 'X') {        // LAUNCHER-005: strtod reads "0x10" as 16; the launcher (Python float) does not, so neither side takes hex
            return false;
        }
    }
    char * end = nullptr;
    const double v = strtod(txt, &end);
    if (end == txt) {
        return false;
    }
    while (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r' || *end == '\v' || *end == '\f') {
        end++;
    }
    if (*end != 0 || !std::isfinite(v) || v < lo || v > hi) {
        return false;
    }
    out = v;
    return true;
}

inline bool is_one_of(const std::string & a, std::initializer_list<const char *> names) {
    for (const char * n : names) {
        if (a == n) {
            return true;
        }
    }
    return false;
}

struct server_args {
    bool repack = true;                 // --repack / -nr --no-repack (LLAMA_ARG_REPACK)
    bool no_host = false;               // --no-host (LLAMA_ARG_NO_HOST): no GPU host buffer, so CPU weights may go to the repack buffer type
    bool device_none = false;           // --device none (LLAMA_ARG_DEVICE=none): llama.cpp offloads to no GPU
    std::vector<std::string> devices;   // --device A,B: the devices llama.cpp uses (empty: its default choice)
    bool no_op_offload = false;         // TRAPS-B: --no-op-offload (llama.cpp has no short form); --op-offload turns it back on. No GPU block then
    int main_gpu = 0;                   // TRAPS-B: -mg / --main-gpu N (LLAMA_ARG_MAIN_GPU); llama.cpp's default 0
    bool main_gpu_set = false;          //   given on the command line or in the environment
    std::string split_mode = "layer";   // -sm / --split-mode (LLAMA_ARG_SPLIT_MODE): none, layer (llama.cpp's default), row, tensor
    // LAUNCHER-1464 follow-up (R22): llama.cpp's thread settings, which the plugin's expert threads now follow (they ignored them before).
    // cpu: -C / -Cr / --cpu-strict / --prio / --poll (llama.cpp's cpuparams, the decode threads); cpu_batch: the -batch forms (cpuparams_batch, prompt
    // batches). As in llama.cpp (common.cpp postprocess_cpu_params), the batch set is a copy of cpu unless -tb gives the batch threads their own count.
    struct cpu_params_t {
        std::string mask;               // -C M (hex, parse_cpu_mask); several masks are joined by '|' and OR-ed, as llama.cpp ORs them
        std::string range;              // -Cr lo-hi (parse_cpu_range); several are joined by '|' and OR-ed; complements the mask
        bool strict = false;            // --cpu-strict N (std::stoul, nonzero = one CPU per thread); llama.cpp's default 0
        bool strict_set = false;
        int prio = 0;                   // --prio N: -1 low .. 3 realtime (std::stoi; llama.cpp refuses others); default 0, normal
        bool prio_set = false;
        uint32_t poll = 50;             // --poll N (std::stoul into a uint32_t, no clamp, as llama.cpp); default 50
        bool poll_set = false;
        bool has_mask() const { return !mask.empty() || !range.empty(); }
    };
    cpu_params_t cpu, cpu_batch;
    int threads = -1;                   // -t / --threads N (-1: llama.cpp picks)
    int threads_batch = -1;             // -tb / --threads-batch N (-1: the same as -t, and then cpu_batch is cpu)
    // DECODE-1741 (critic-2 7dc570c7 F1): drafting set up on the command line (--spec-type, a draft model -md / --model-draft, --mtp) and its most draft
    // tokens (--spec-draft-n-max / --draft-max / --draft-n / --draft; -1: not given). A verify batch is at most 1 + that many tokens.
    bool drafting = false;
    int draft_max = -1;
};

// llama.cpp's std::stoi / std::stoul: base 10, leading blanks and a sign allowed, the number ends at the first other character ("2x" is 2); false when
// no digit starts it (llama.cpp then refuses to start, so the value never matters)
inline bool stoi_like(const std::string & s, long long & out) {
    const char * p = s.c_str();
    char * end = nullptr;
    errno = 0;
    out = strtoll(p, &end, 10);
    return end != p && errno == 0;
}
inline bool stoul_like(const std::string & s, unsigned long & out) {
    const char * p = s.c_str();
    char * end = nullptr;
    errno = 0;
    out = strtoul(p, &end, 10);        // strtoul is what std::stoul calls: "-1" wraps to ULONG_MAX
    return end != p && errno == 0;
}

// the thread settings of the pool that runs n_threads threads: the batch set when -tb gave the batch threads their own count and this pool has that count,
// else the decode set. *ambiguous: -t and -tb are the same number, so the two pools cannot be told apart here (the decode set is used).
inline const server_args::cpu_params_t & role_params(const server_args & a, int n_threads, bool * ambiguous = nullptr) {
    const bool batch_own = a.threads_batch >= 0;
    if (ambiguous) {
        *ambiguous = batch_own && a.threads == a.threads_batch;
    }
    return (batch_own && n_threads == a.threads_batch && a.threads != a.threads_batch) ? a.cpu_batch : a.cpu;
}


// ENGINE-1873 (Codex review cfc5c2fa #8): the CPUs llama.cpp's -C / -Cr (decode) or -Cb / -Crb (batch) name for the pool of n_threads threads
inline std::vector<int> cpus_from_llama(const std::string & mask, const std::string & range, int max_cpus);
inline std::vector<int> role_cpus(const server_args & a, int n_threads, int max_cpus) {
    const server_args::cpu_params_t & cp = role_params(a, n_threads);
    return cpus_from_llama(cp.mask, cp.range, max_cpus);
}

// an integer, all of it ("1x" is not one); false leaves out alone (llama.cpp's std::stoi would stop the server on such a value)
inline bool parse_int(const char * txt, int & out) {
    if (!txt || !*txt) {
        return false;
    }
    char * end = nullptr;
    const long v = strtol(txt, &end, 10);
    if (end == txt || *end != 0 || v < -1000000 || v > 1000000) {
        return false;
    }
    out = (int) v;
    return true;
}

inline void set_devices(server_args & r, const std::string & v) {
    r.devices.clear();
    r.device_none = v == "none";
    if (r.device_none) {
        return;
    }
    for (size_t b = 0; b <= v.size();) {
        size_t e = v.find(',', b);
        if (e == std::string::npos) {
            e = v.size();
        }
        if (e > b) {
            r.devices.push_back(v.substr(b, e - b));
        }
        b = e + 1;
    }
}

// args: the process command line (args[0] is the program); env_*: the values of LLAMA_ARG_REPACK, LLAMA_ARG_NO_HOST, LLAMA_ARG_DEVICE,
// LLAMA_ARG_MAIN_GPU, LLAMA_ARG_SPLIT_MODE (or nullptr). llama.cpp has no environment variable for --no-op-offload.
// one of llama.cpp's thread flags (common/arg.cpp, b12969): stores its value in r and returns true; false for any other flag
inline bool cpu_flag(server_args & r, const std::string & a, const std::string & v) {
    const bool batch = is_one_of(a, { "-Cb", "--cpu-mask-batch", "-Crb", "--cpu-range-batch", "--cpu-strict-batch", "--prio-batch", "--poll-batch" });
    server_args::cpu_params_t & p = batch ? r.cpu_batch : r.cpu;
    long long n = 0;
    unsigned long u = 0;
    if (is_one_of(a, { "-C", "--cpu-mask", "-Cb", "--cpu-mask-batch" })) {
        p.mask = p.mask.empty() ? v : p.mask + "|" + v;
    } else if (is_one_of(a, { "-Cr", "--cpu-range", "-Crb", "--cpu-range-batch" })) {
        p.range = p.range.empty() ? v : p.range + "|" + v;
    } else if (is_one_of(a, { "--cpu-strict", "--cpu-strict-batch" })) {
        if (stoul_like(v, u)) {
            p.strict = u != 0;
            p.strict_set = true;
        }
    } else if (is_one_of(a, { "--prio", "--prio-batch" })) {
        if (stoi_like(v, n) && n >= -1 && n <= 3) {
            p.prio = (int) n;
            p.prio_set = true;
        }
    } else if (is_one_of(a, { "--poll", "--poll-batch" })) {
        if (stoul_like(v, u)) {
            p.poll = (uint32_t) u;
            p.poll_set = true;
        }
    } else if (is_one_of(a, { "-t", "--threads" })) {
        if (stoi_like(v, n)) {
            r.threads = (int) n;
        }
    } else if (is_one_of(a, { "-tb", "--threads-batch" })) {
        if (stoi_like(v, n)) {
            r.threads_batch = (int) n;
        }
    } else {
        return false;
    }
    return true;
}

inline server_args parse_server_args(const std::vector<std::string> & args, const char * env_repack, const char * env_no_host, const char * env_device,
                                     const char * env_main_gpu = nullptr, const char * env_split_mode = nullptr) {
    server_args r;
    if (parse_int(env_main_gpu, r.main_gpu)) {
        r.main_gpu_set = true;
    }
    if (env_split_mode && *env_split_mode) {
        r.split_mode = env_split_mode;
    }
    if (falsey(env_repack)) {
        r.repack = false;
    } else if (truthy(env_repack)) {
        r.repack = true;
    }
    r.no_host = truthy(env_no_host);
    if (env_device && *env_device) {
        set_devices(r, env_device);
    }
    for (size_t i = 1; i < args.size(); i++) {
        std::string a = args[i];
        if (a.compare(0, 2, "--") == 0) {
            std::replace(a.begin(), a.end(), '_', '-');       // llama.cpp reads --no_repack as --no-repack (common/arg.cpp:1228)
        }
        if (is_one_of(a, { "-nr", "--no-repack" })) {
            r.repack = false;
        } else if (a == "--repack") {
            r.repack = true;
        } else if (a == "--no-host") {
            r.no_host = true;
        } else if (is_one_of(a, { "--spec-type", "-md", "--model-draft", "--spec-draft-model", "-hfd", "-hfrd", "--hf-repo-draft", "--spec-draft-hf" }) &&
                   i + 1 < args.size()) {
            r.drafting = r.drafting || (args[++i] != "none");
        } else if (a == "--mtp") {
            r.drafting = true;
        } else if (is_one_of(a, { "--spec-draft-n-max", "--draft-max", "--draft-n", "--draft" }) && i + 1 < args.size()) {
            parse_int(args[++i].c_str(), r.draft_max);
        } else if (is_one_of(a, { "-dev", "--device" }) && i + 1 < args.size()) {
            set_devices(r, args[++i]);
        } else if (a == "--no-op-offload") {
            r.no_op_offload = true;
        } else if (a == "--op-offload") {
            r.no_op_offload = false;
        } else if (is_one_of(a, { "-mg", "--main-gpu" }) && i + 1 < args.size()) {
            if (parse_int(args[++i].c_str(), r.main_gpu)) {
                r.main_gpu_set = true;
            }
        } else if (is_one_of(a, { "-sm", "--split-mode" }) && i + 1 < args.size()) {
            r.split_mode = args[++i];
        } else if (i + 1 < args.size() && cpu_flag(r, a, args[i + 1])) {
            ++i;
        }
    }
    if (r.threads_batch < 0) {
        r.cpu_batch = r.cpu;            // llama.cpp: no -tb, so the batch threads take every setting of the decode threads (postprocess_cpu_params)
    }
    return r;
}

// PLUGIN-1928 F3d (floor-1 12-31, rule 8): llama.cpp's batch sizes, so the plugin's fit check can judge the long-prompt block at the largest batch the
// server sends (n1231fit1928: the check ran at the launcher's 155-token start check and judged 280 MiB where the 2048-token batches allocate 502 MiB).
// common_params: n_batch 2048 (-b / --batch-size, LLAMA_ARG_BATCH), n_ubatch 512 (-ub / --ubatch-size, LLAMA_ARG_UBATCH); llama_context then uses
// min(n_batch, n_ubatch) as the micro-batch. read: a command line was there to read; ok: every value given was a positive number (llama.cpp's std::stoi
// refuses the rest, so a server with such a value does not start; the caller then uses its printed fallback, never the first block's size).
// llama.cpp's parser (common/arg.cpp, checked 12-31 on the 12-28 tree) takes a value only as the next argument: "--ubatch-size=2048" is an invalid
// argument there (the server does not start), so no "=" form is read here either; "--ubatch_size" is read as "--ubatch-size" (_ to - in -- options).
// -ub 0 means n_batch (llama-context.cpp: n_ubatch == 0 ? n_batch : n_ubatch, then min with n_batch).
struct batch_args {
    int  n_batch  = 2048;
    int  n_ubatch = 512;
    bool read = false;
    bool ok = true;
    bool ub_given = false;      // -ub / --ubatch-size or LLAMA_ARG_UBATCH was given (else llama.cpp's default 512)
    int  ubatch() const { const int u = n_ubatch == 0 ? n_batch : n_ubatch; return u < n_batch ? u : n_batch; }
};

inline bool batch_value(const char * txt, int & out, bool zero_ok = false) {
    long long v = 0;
    if (!txt || !stoi_like(txt, v) || v < (zero_ok ? 0 : 1) || v > 1000000) {
        return false;
    }
    out = (int) v;
    return true;
}

inline batch_args parse_batch_args(const std::vector<std::string> & args, const char * env_batch, const char * env_ubatch) {
    batch_args r;
    r.read = !args.empty();
    if (env_batch && *env_batch && !batch_value(env_batch, r.n_batch)) {
        r.ok = false;
    }
    if (env_ubatch && *env_ubatch) {
        r.ub_given = true;
        if (!batch_value(env_ubatch, r.n_ubatch, true)) {
            r.ok = false;
        }
    }
    for (size_t i = 1; i + 1 < args.size(); i++) {
        std::string a = args[i];
        if (a.compare(0, 2, "--") == 0) {
            std::replace(a.begin(), a.end(), '_', '-');
        }
        if (is_one_of(a, { "-b", "--batch-size" })) {
            if (!batch_value(args[++i].c_str(), r.n_batch)) {
                r.ok = false;
            }
        } else if (is_one_of(a, { "-ub", "--ubatch-size" })) {
            r.ub_given = true;
            if (!batch_value(args[++i].c_str(), r.n_ubatch, true)) {
                r.ok = false;
            }
        }
    }
    return r;
}

// LAUNCHER-1464 follow-up: the CPUs llama.cpp's -C mask and -Cr range name, sorted (empty when neither is given or both are invalid). Mask: hex,
// optional 0x, rightmost digit = CPUs 0-3 (common.cpp parse_cpu_mask, at most 128 digits); range: [lo]-[hi] (parse_cpu_range); bits past max_cpus dropped.
inline std::vector<int> cpus_from_llama(const std::string & mask, const std::string & range, int max_cpus) {
    std::vector<bool> on((size_t) max_cpus, false);
    for (size_t p0 = 0; p0 < mask.size();) {           // several -C masks arrive joined by '|' (parse_server_args): OR-ed
        size_t p1 = mask.find('|', p0);
        if (p1 == std::string::npos) {
            p1 = mask.size();
        }
        const std::string m = mask.substr(p0, p1 - p0);
        p0 = p1 + 1;
        size_t b = m.size() >= 2 && m[0] == '0' && m[1] == 'x' ? 2 : 0;
        const size_t n = std::min<size_t>(m.size() - b, 128);
        for (size_t i = 0; i < n; i++) {
            const char ch = m[b + n - 1 - i];
            const int v = ch >= '0' && ch <= '9' ? ch - '0' : ch >= 'a' && ch <= 'f' ? ch - 'a' + 10 : ch >= 'A' && ch <= 'F' ? ch - 'A' + 10 : -1;
            if (v < 0) {
                return {};                  // llama.cpp refuses such a mask ("invalid cpumask") and does not start
            }
            for (int k = 0; k < 4; k++) {
                if ((v >> k & 1) && i * 4 + (size_t) k < on.size()) {
                    on[i * 4 + (size_t) k] = true;
                }
            }
        }
    }
    for (size_t p0 = 0; p0 < range.size();) {         // several -Cr ranges arrive joined by '|': OR-ed, as llama.cpp ORs them
        size_t p1 = range.find('|', p0);
        if (p1 == std::string::npos) {
            p1 = range.size();
        }
        const std::string rg = range.substr(p0, p1 - p0);
        p0 = p1 + 1;
        const size_t d = rg.find('-');
        if (d == std::string::npos) {
            return {};
        }
        int lo = 0, hi = max_cpus - 1;
        if ((d > 0 && !parse_int(rg.substr(0, d).c_str(), lo)) || (d + 1 < rg.size() && !parse_int(rg.substr(d + 1).c_str(), hi))) {
            return {};
        }
        for (int c = std::max(lo, 0); c <= hi && c < max_cpus; c++) {
            on[(size_t) c] = true;
        }
    }
    std::vector<int> out;
    for (size_t c = 0; c < on.size(); c++) {
        if (on[c]) {
            out.push_back((int) c);
        }
    }
    return out;
}

// CACHE-269 (b): true when nothing visible limits llama-server's own prompt cache (--cache-ram, default 8 GiB of host RAM, outside the expert
// cache's budget): not on the command line (--cache-ram / -cram MiB, also --cache_ram), not in LLAMA_ARG_CACHE_RAM, and not told by the launcher
// (MOE_CACHE_HOST_RESERVE_MIB, which moe-cache-server always sets, together with its own --cache-ram)
inline bool prompt_cache_unlimited_default(const std::vector<std::string> & args, const char * env_cache_ram, const char * env_launcher_reserve) {
    if ((env_cache_ram && *env_cache_ram) || (env_launcher_reserve && *env_launcher_reserve)) {
        return false;
    }
    for (size_t i = 1; i + 1 < args.size(); i++) {
        std::string a = args[i];
        if (a.compare(0, 2, "--") == 0) {
            std::replace(a.begin(), a.end(), '_', '-');
        }
        if (is_one_of(a, { "-cram", "--cache-ram" })) {
            return false;
        }
    }
    return true;
}

// DECODE-1741 N2 (critic-2 7ff3dfe6): drafting set up in a llama.cpp config.ini (the server applies it before env and CLI: common/preset.cpp). The same
// parser rules as the launcher's parse_llama_ini (bin/mcinc_loads.py): lines before any header are section "default", a header resets its section, a repeated
// key keeps its last value, a value ends at the first ';' or '#', blanks around keys and values dropped. Sections "*" then "default"; spec types add up.
// DECODE-1741 N3 (critic-2 565166c7): the config.ini files the pinned llama-server reads, in its order (common/arg.cpp, the system file then the user
// file; common.cpp fs_get_config_directory / get_home_directory). An empty variable counts as unset, as in its common_get_path_from_env. Not on Windows:
// XDG_CONFIG_HOME, else HOME, else the passwd entry's home (pw_home; the server's getpwuid fallback), each + /.config except XDG.
inline std::vector<std::string> llama_config_ini_paths(bool windows, const char * programdata, const char * appdata, const char * xdg, const char * home,
                                                       const char * pw_home) {
    auto set = [](const char * v) { return v && *v; };
    std::vector<std::string> r;
    if (windows) {
        if (set(programdata)) { r.push_back(std::string(programdata) + "\\llama.cpp\\config.ini"); }
        if (set(appdata)) { r.push_back(std::string(appdata) + "\\llama.cpp\\config.ini"); }
        return r;
    }
    r.push_back("/etc/llama.cpp/config.ini");
    if (set(xdg)) { r.push_back(std::string(xdg) + "/llama.cpp/config.ini"); }
    else if (set(home)) { r.push_back(std::string(home) + "/.config/llama.cpp/config.ini"); }
    else if (set(pw_home)) { r.push_back(std::string(pw_home) + "/.config/llama.cpp/config.ini"); }
    return r;
}

inline void ini_drafting(const std::string & text, bool & drafting, int & draft_max) {
    std::map<std::string, std::map<std::string, std::string>> ini;
    std::string sec = "default";
    ini[sec];
    auto trim = [](std::string v) { const size_t b = v.find_first_not_of(" \t\r"); if (b == std::string::npos) { return std::string(); } return v.substr(b, v.find_last_not_of(" \t\r") - b + 1); };
    size_t p = 0;
    while (p <= text.size()) {
        size_t e = text.find('\n', p);
        if (e == std::string::npos) { e = text.size(); }
        const std::string ln = trim(text.substr(p, e - p));
        p = e + 1;
        if (ln.empty() || ln[0] == ';' || ln[0] == '#') { continue; }
        if (ln[0] == '[' && ln.find(']') != std::string::npos) {
            sec = ln.substr(1, ln.find(']') - 1);
            sec.erase(0, std::min(sec.size(), sec.find_first_not_of(" \t")));
            ini[sec].clear();
            continue;
        }
        const size_t eq = ln.find('=');
        if (eq == std::string::npos) { continue; }
        std::string v = ln.substr(eq + 1);
        v = trim(v.substr(0, v.find_first_of(";#")));
        ini[sec][trim(ln.substr(0, eq))] = v;
    }
    for (const char * sn : { "*", "default" }) {
        auto it = ini.find(sn);
        if (it == ini.end()) { continue; }
        for (const auto & kv : it->second) {
            const std::string & k = kv.first, & v = kv.second;
            if (v.empty()) { continue; }
            if (k == "spec-type" || k == "LLAMA_ARG_SPEC_TYPE") {
                drafting = drafting || v != "none";
            } else if (k == "spec-draft-model" || k == "md" || k == "model-draft" || k == "LLAMA_ARG_SPEC_DRAFT_MODEL" || k == "spec-draft-hf" || k == "hfd" ||
                       k == "hfrd" || k == "hf-repo-draft" || k == "LLAMA_ARG_SPEC_DRAFT_HF_REPO") {
                drafting = true;
            } else if (k == "spec-draft-n-max" || k == "draft-max" || k == "draft-n" || k == "draft" || k == "LLAMA_ARG_SPEC_DRAFT_N_MAX") {
                parse_int(v.c_str(), draft_max);
            }
        }
    }
}

}  // namespace mcargs
