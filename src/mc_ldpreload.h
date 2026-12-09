// PLUGIN-1455: the plugin's own entry in LD_PRELOAD. Header only; tests/ldpreload_test.cpp.
#pragma once
#include <string>

namespace mcpreload {

static inline const char * base_name(const char * p) {
    const char * s = p;
    for (; *p; p++) {
        if (*p == '/') {
            s = p + 1;
        }
    }
    return s;
}

// LD_PRELOAD is read by the dynamic loader when the process starts. Kept in the environment it reaches every child the server starts, and llama.cpp's crash handler
// starts gdb: gdb then loads the plugin too and dies on an undefined symbol (ggml_backend_dev_by_name), so the backtrace is lost. After the plugin has loaded, the
// value without the entry that names it (same file name; entries are separated by ':' or white space) is what children should get; "" = unset it. Entries of other
// libraries stay.
static inline std::string without_entry(const char * value, const char * lib) {
    const std::string own = base_name(lib ? lib : "");
    std::string out, cur;
    const std::string v = value ? value : "";
    for (size_t i = 0; i <= v.size(); i++) {
        if (i == v.size() || v[i] == ':' || v[i] == ' ' || v[i] == '\t' || v[i] == '\n') {
            if (!cur.empty() && (own.empty() || cur != own) && base_name(cur.c_str()) != own) {
                out += (out.empty() ? "" : ":") + cur;
            }
            cur.clear();
        } else {
            cur += v[i];
        }
    }
    return out;
}

}  // namespace mcpreload
