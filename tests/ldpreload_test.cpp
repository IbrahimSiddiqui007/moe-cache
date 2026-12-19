// PLUGIN-1455: src/mc_ldpreload.h takes the plugin's own entry out of LD_PRELOAD (so the gdb that llama.cpp starts for a crash backtrace does not preload it) and keeps the rest.
// Critic 7d636f2a: a path entry is ours only when it is the same file (a same-named library elsewhere stays, a symlink alias under another name goes), and a value
// that differs only in its separators is not reported as changed.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/ldpreload_test.cpp -o /tmp/ldpreload_test && /tmp/ldpreload_test
#include "mc_ldpreload.h"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

static void touch(const std::string & p) {
    FILE * f = fopen(p.c_str(), "w");
    if (f) { fputs("x", f); fclose(f); }
}

int main() {
    using mcpreload::without_entry;
    char tmpl[] = "/tmp/ldpreload_test.XXXXXX";
    const char * dir = mkdtemp(tmpl);
    CHECK(dir != nullptr);
    if (!dir) { return 1; }
    const std::string d = dir;
    const std::string mine = d + "/libggml-moe-cache.so", other_dir = d + "/other", other = other_dir + "/libggml-moe-cache.so", alias = d + "/plugin-alias.so";
    touch(mine);
    CHECK(mkdir(other_dir.c_str(), 0700) == 0);
    touch(other);                                       // a different library with the same file name
    CHECK(symlink(mine.c_str(), alias.c_str()) == 0);  // the plugin under another name
    const char * lib = mine.c_str();
    bool rm = false;
    CHECK(without_entry(mine.c_str(), lib, &rm).empty() && rm);                                             // only ours: unset
    CHECK(without_entry("libggml-moe-cache.so", lib, &rm).empty() && rm);                                  // a bare name: the loader looks it up by name
    CHECK(without_entry(other.c_str(), lib, &rm) == other && !rm);                                          // same name, another file: kept
    CHECK(without_entry(alias.c_str(), lib, &rm).empty() && rm);                                            // an alias of the same file: removed
    CHECK(without_entry(("/lib/libfoo.so:" + mine).c_str(), lib) == "/lib/libfoo.so");                    // the user's own preload stays
    CHECK(without_entry((mine + ":/lib/libfoo.so").c_str(), lib) == "/lib/libfoo.so");
    CHECK(without_entry(("/lib/a.so " + mine + " /lib/b.so").c_str(), lib) == "/lib/a.so:/lib/b.so");     // white space separates too
    CHECK(without_entry("/lib/libfoo.so", lib, &rm) == "/lib/libfoo.so" && !rm);                           // not ours: unchanged
    CHECK(without_entry((mine + ".bak").c_str(), lib, &rm) == mine + ".bak" && !rm);                       // only the same file counts
    CHECK(without_entry("", lib).empty() && without_entry(nullptr, lib).empty());
    without_entry("::/lib/x.so  /lib/y.so::", lib, &rm);
    CHECK(!rm);                                                                                              // only separators differ: not a removal
    CHECK(without_entry("/lib/x.so", nullptr, &rm) == "/lib/x.so" && !rm && without_entry("/lib/x.so", "") == "/lib/x.so");   // our own path unknown: nothing removed
    // critic b16e4ae9: a bare name is decided by the loader's answer when the plugin passes one (an alias of another name is found, a same-named other one is not)
    auto loader_says_alias = [](const char * e, const char *) { return std::string(e) == "plugin-alias.so"; };
    CHECK(without_entry("plugin-alias.so:libggml-moe-cache.so", lib, &rm, loader_says_alias) == "libggml-moe-cache.so" && rm);
    unlink(alias.c_str()); unlink(other.c_str()); unlink(mine.c_str()); rmdir(other_dir.c_str()); rmdir(dir);
    printf("ldpreload test: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
