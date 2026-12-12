// PLUGIN-1383 b: the long-prompt block gives its held GPU buffer back when the card runs low (src/mc_giveback.h). No ggml, no GPU, no model:
// a card is replayed with the block's own sizing rule while the server's other memory grows each micro-batch, as measured on an 8 GB card.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/giveback_test.cpp -o /tmp/giveback_test && /tmp/giveback_test
#include "mc_giveback.h"
#include <algorithm>
#include <cstdio>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

static const size_t MiB = 1048576, HEAD = 256 * MiB;

struct run_t { bool oom = false; int drops = 0, cpu = 0; size_t min_free = (size_t) -1; };

// room: free + held at the start; whole: the block in one piece; each micro-batch llama.cpp takes `creep` more
static run_t replay(bool rule, size_t room, size_t whole, size_t creep, int batches) {
    run_t r;
    size_t free_b = room, held = 0;
    for (int i = 0; i < batches; i++) {
        if (rule && mcgiveback::drop_held(free_b, 8192 * MiB, held, HEAD, false)) {
            free_b += held;
            held = 0;
            r.drops++;
        }
        // the plugin's fits(): the held buffer is reused as it is, growing it needs the headroom; split into up to 16 parts
        size_t need = 0;
        for (size_t k = 1; k <= 16 && !need; k++) {
            const size_t part = (whole + k - 1) / k, extra = part > held ? part - held : 0;
            if (extra == 0 || free_b >= extra + HEAD) {
                need = part;
            }
        }
        if (!need) {
            r.cpu++;
        } else if (need > held) {
            free_b -= need - held;
            held = need;
        }
        if (free_b < creep) {
            r.oom = true;
            return r;
        }
        free_b -= creep;
        r.min_free = std::min(r.min_free, free_b);
    }
    return r;
}

int main() {
    // the laptop's figures: ~980 MiB free + held, a block of ~1270 MiB (2 parts), ~6 MiB more per micro-batch, 103 micro-batches (52k tokens)
    const run_t before = replay(false, 983 * MiB, 1270 * MiB, 6 * MiB, 103);
    CHECK(before.oom);                                     // the control: without the rule the card fills up
    const run_t after = replay(true, 983 * MiB, 1270 * MiB, 6 * MiB, 103);
    CHECK(!after.oom);
    CHECK(after.drops > 0);
    CHECK(after.min_free >= HEAD - 6 * MiB);
    // a card with room never fires and is not changed at all
    const run_t roomy = replay(true, 12000 * MiB, 1270 * MiB, 6 * MiB, 103), roomy0 = replay(false, 12000 * MiB, 1270 * MiB, 6 * MiB, 103);
    CHECK(roomy.drops == 0 && roomy.min_free == roomy0.min_free && !roomy.oom);
    // the card runs out of room for any part: the block goes to the CPU, the server lives
    const run_t tight = replay(true, 600 * MiB, 1270 * MiB, 6 * MiB, 80);
    CHECK(!tight.oom && tight.cpu > 0);
    // the edges: exactly the headroom free keeps the buffer; nothing held, a shared-memory GPU or an unknown total never drop
    CHECK(!mcgiveback::drop_held(HEAD, 8192 * MiB, 600 * MiB, HEAD, false));
    CHECK(mcgiveback::drop_held(HEAD - 1, 8192 * MiB, 600 * MiB, HEAD, false));
    CHECK(!mcgiveback::drop_held(0, 8192 * MiB, 0, HEAD, false));
    CHECK(!mcgiveback::drop_held(0, 8192 * MiB, 600 * MiB, HEAD, true));
    CHECK(!mcgiveback::drop_held(0, 0, 600 * MiB, HEAD, false));
    // PLUGIN-1484: the kept graphs (MOE_CACHE_GPU_TMPL=1) are freed, each once, and the list is empty afterwards: none can be reused against the new buffer
    struct fake_tmpl { int id; };
    std::vector<fake_tmpl> kept = {{1}, {2}, {3}};
    std::vector<int> freed;
    const size_t dropped = mcgiveback::drop_kept_graphs(kept, [&](fake_tmpl & t) { freed.push_back(t.id); });
    CHECK(dropped == 3 && kept.empty() && freed == std::vector<int>({1, 2, 3}));
    CHECK(mcgiveback::drop_kept_graphs(kept, [&](fake_tmpl &) { freed.push_back(-1); }) == 0 && freed.size() == 3);      // nothing kept (TMPL off): nothing freed
    if (fails) {
        return 1;
    }
    printf("giveback_test: all ok (without the rule: out of memory; with it: %d drops, at least %zu MiB free)\n", after.drops, after.min_free / MiB);
    return 0;
}
