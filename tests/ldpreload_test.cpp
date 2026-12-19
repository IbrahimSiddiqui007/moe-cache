// PLUGIN-1455: src/mc_ldpreload.h takes the plugin's own entry out of LD_PRELOAD (so the gdb that llama.cpp starts for a crash backtrace does not preload it) and keeps the rest.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/ldpreload_test.cpp -o /tmp/ldpreload_test && /tmp/ldpreload_test
#include "mc_ldpreload.h"
#include <cstdio>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

int main() {
    const char * lib = "/opt/moe-cache/libggml-moe-cache.so";
    using mcpreload::without_entry;
    CHECK(without_entry("/opt/moe-cache/libggml-moe-cache.so", lib).empty());                           // only ours: unset
    CHECK(without_entry("libggml-moe-cache.so", lib).empty());                                          // the same file by name only
    CHECK(without_entry("/other/path/libggml-moe-cache.so", lib).empty());                              // the same file name from another path (a copy, a symlink)
    CHECK(without_entry("/lib/libfoo.so:/opt/moe-cache/libggml-moe-cache.so", lib) == "/lib/libfoo.so");  // the user's own preload stays
    CHECK(without_entry("/opt/moe-cache/libggml-moe-cache.so:/lib/libfoo.so", lib) == "/lib/libfoo.so");
    CHECK(without_entry("/lib/a.so /opt/moe-cache/libggml-moe-cache.so /lib/b.so", lib) == "/lib/a.so:/lib/b.so");   // white space separates too
    CHECK(without_entry("/lib/libfoo.so", lib) == "/lib/libfoo.so");                                    // not ours: unchanged
    CHECK(without_entry("/lib/libggml-moe-cache.so.bak", lib) == "/lib/libggml-moe-cache.so.bak");      // only the same file name counts
    CHECK(without_entry("", lib).empty() && without_entry(nullptr, lib).empty());
    CHECK(without_entry("::/lib/x.so::", lib) == "/lib/x.so");                                          // empty entries are dropped
    CHECK(without_entry("/lib/x.so", nullptr) == "/lib/x.so" && without_entry("/lib/x.so", "") == "/lib/x.so");   // our own path unknown: nothing removed
    printf("ldpreload test: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
