// ENGINE-1873 P6b: MOE_CACHE_LARGE_PAGES=1 keeps the expert cache's reserve / commit / decommit contract (src/platform.h) and says what it does.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/largepage_test.cpp -o /tmp/largepage_test && /tmp/largepage_test
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "platform.h"

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

int main() {
#ifdef _WIN32
    _putenv("MOE_CACHE_LARGE_PAGES=1");
#else
    setenv("MOE_CACHE_LARGE_PAGES", "1", 1);
#endif
    CHECK(plat::large_pages_on());
    const std::string line = plat::large_pages_line();
    printf("%s\n", line.c_str());
#ifdef _WIN32
    CHECK(line.find("not used on Windows") != std::string::npos);
#else
    CHECK(line.find("large pages on") != std::string::npos && line.find("THP mode") != std::string::npos);
#endif
    const size_t size = (size_t) 64 << 20, part = (size_t) 2 << 20;
    char * p = (char *) plat::mem_reserve(size);
    CHECK(p != nullptr);
    if (p) {
        CHECK(plat::mem_commit(p, size));
        memset(p, 7, size);
        CHECK(p[0] == 7 && p[size - 1] == 7);
        plat::mem_decommit(p + part, part);            // one expert evicted in the middle (huge page split by the kernel on Linux)
        CHECK(plat::mem_commit(p + part, part));
        CHECK(p[part - 1] == 7 && p[2 * part] == 7);   // its neighbours keep their bytes
        p[part] = 9;
        CHECK(p[part] == 9);
        plat::mem_release(p, size);
    }
    if (!fails) { printf("largepage_test OK\n"); }
    return fails ? 1 : 0;
}
