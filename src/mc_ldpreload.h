// PLUGIN-1455: the plugin's own entry in LD_PRELOAD. Header only; tests/ldpreload_test.cpp.
#pragma once
#include <string>
#ifndef _WIN32
#include <sys/stat.h>
#endif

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

// The same file on disk (device and inode, links followed): a symlink or hard link under another name is the same library, a copy elsewhere is not.
static inline bool same_file(const char * a, const char * b) {
#ifndef _WIN32
    struct stat sa, sb;
    return stat(a, &sa) == 0 && stat(b, &sb) == 0 && sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
#else
    return std::string(a) == std::string(b);
#endif
}

// Is this LD_PRELOAD entry the loaded plugin (lib, the path dladdr gave)? An entry with a '/' is a path: it is ours only when it is the same file (critic 7d636f2a:
// matching by file name removed a different library of the same name and kept an alias under another name). An entry without a '/' is a name the loader looks
// up in its search path: bare_same(entry, lib) decides when given (the plugin asks the loader whether that name is the object already loaded, so an alias under
// another name is found too; critic b16e4ae9), else the plugin's file name.
typedef bool (*bare_same_fn)(const char * entry, const char * lib);

static inline bool is_own(const std::string & entry, const char * lib, bare_same_fn bare_same = nullptr) {
    if (!lib || !*lib) {
        return false;
    }
    if (entry.find('/') != std::string::npos) {
        return entry == lib || same_file(entry.c_str(), lib);
    }
    return bare_same ? bare_same(entry.c_str(), lib) : entry == base_name(lib);
}

// LD_PRELOAD is read by the dynamic loader when the process starts. Kept in the environment it reaches every child the server starts, and llama.cpp's crash handler
// starts gdb: gdb then loads the plugin too and dies on an undefined symbol (ggml_backend_dev_by_name), so the backtrace is lost. After the plugin has loaded, the
// value without the entries that are the plugin (is_own) is what children should get; "" = unset it. Entries of other libraries stay. removed (optional): set to
// whether any entry was the plugin; only then is the variable changed (a value that differs only in its separators is left as it is).
static inline std::string without_entry(const char * value, const char * lib, bool * removed = nullptr, bare_same_fn bare_same = nullptr) {
    std::string out, cur;
    const std::string v = value ? value : "";
    bool any = false;
    for (size_t i = 0; i <= v.size(); i++) {
        if (i == v.size() || v[i] == ':' || v[i] == ' ' || v[i] == '\t' || v[i] == '\n') {
            if (!cur.empty()) {
                if (is_own(cur, lib, bare_same)) {
                    any = true;
                } else {
                    out += (out.empty() ? "" : ":") + cur;
                }
            }
            cur.clear();
        } else {
            cur += v[i];
        }
    }
    if (removed) {
        *removed = any;
    }
    return out;
}

}  // namespace mcpreload
