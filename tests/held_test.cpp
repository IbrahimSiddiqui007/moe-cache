// PLUGIN-1430 (critic 6404c994 H1): a cancelled wait for an expert still being read must not mark the keeper's device copy as filled. A delayed reader, a cancel, then a retry
// of the SAME expert: the retry has to upload the finished data. No ggml, no GPU: src/mc_held.h and src/mc_abort.h.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/held_test.cpp -o /tmp/held_test -lpthread && /tmp/held_test
#include "mc_abort.h"
#include "mc_held.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <thread>
static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static std::atomic<bool> g_cancel{false};
static bool cb(void *) { return g_cancel.load(); }
int main() {
    std::atomic<int> expert{0};                       // the expert's bytes, written by the reader
    bool loading = true;                              // the reader's flag
    std::thread reader([&] { std::this_thread::sleep_for(std::chrono::milliseconds(400)); expert = 42; __atomic_store_n(&loading, false, __ATOMIC_RELEASE); });
    int device = -1, uploads = 0;                     // the device copy
    bool filled = false;                              // the keeper's flag
    // request 1: cancelled while the read is in flight
    mcabort::state_t w1;
    g_cancel = true;
    mcabort::set(w1, cb, nullptr);
    auto r1 = mcheld::upload_once(filled, [&] { return mcabort::wait_while_set(&loading, w1); }, [&] { device = expert; uploads++; });
    CHECK(r1 == mcheld::result::cancelled);
    CHECK(!filled);                                   // not published
    CHECK(uploads == 0 && device == -1);              // nothing copied
    CHECK(__atomic_load_n(&loading, __ATOMIC_ACQUIRE));   // the reader still owns the expert
    // request 2: the SAME expert, not cancelled: waits for the reader, uploads the finished bytes
    g_cancel = false;
    mcabort::state_t w2;
    mcabort::set(w2, cb, nullptr);
    auto r2 = mcheld::upload_once(filled, [&] { return mcabort::wait_while_set(&loading, w2); }, [&] { device = expert; uploads++; });
    CHECK(r2 == mcheld::result::uploaded && filled && uploads == 1 && device == 42);
    // request 3: the held copy is used, no second upload
    auto r3 = mcheld::upload_once(filled, [&] { return true; }, [&] { uploads++; });
    CHECK(r3 == mcheld::result::saved && uploads == 1);
    reader.join();
    // an upload that throws leaves the flag false: the next block uploads again
    bool f2 = false;
    try { mcheld::upload_once(f2, [] { return true; }, [] { throw std::runtime_error("device lost"); }); } catch (const std::exception &) {}
    CHECK(!f2);
    auto r4 = mcheld::upload_once(f2, [] { return true; }, [&] { uploads++; });
    CHECK(r4 == mcheld::result::uploaded && f2 && uploads == 2);
    if (fails) { return 1; }
    printf("held checks passed\n");
    return 0;
}
