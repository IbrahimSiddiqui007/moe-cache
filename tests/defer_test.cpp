// mcdefer::apply moves the last N slots of a layer's weighted experts into the next layer's sum without changing the combined total (MOE_CACHE_DEFER,
// quality test only; src/mc_defer.h). No ggml, no model.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/defer_test.cpp -o /tmp/defer_test && /tmp/defer_test
#include "mc_defer.h"
#include <cstdio>
#include <cstring>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

// a [n_embd, n_used, n_tok] f32 buffer with room for padding between slots and tokens (pad = extra floats per stride)
struct buf_t {
    int64_t n_embd, n_used, n_tok;
    size_t nb1, nb2;                    // bytes between slots and between tokens
    std::vector<float> mem;             // the whole thing, padding included
    float * at(int64_t t, int64_t u) { return (float *) ((char *) mem.data() + (size_t) t * nb2 + (size_t) u * nb1); }
    const float * at(int64_t t, int64_t u) const { return (float *) ((char *) mem.data() + (size_t) t * nb2 + (size_t) u * nb1); }
};

static buf_t make(int64_t n_embd, int n_used, int64_t n_tok, size_t pad) {
    buf_t b;
    b.n_embd = n_embd; b.n_used = n_used; b.n_tok = n_tok;
    b.nb1 = (size_t) n_embd * 4 + pad * 4;
    b.nb2 = b.nb1 * (size_t) n_used + pad * 4;
    b.mem.assign(b.nb2 * (size_t) n_tok / 4 + pad, 0.0f);
    for (int64_t t = 0; t < n_tok; t++) {
        for (int u = 0; u < n_used; u++) {
            for (int64_t e = 0; e < n_embd; e++) {
                b.at(t, u)[e] = (float) ((t * 100 + u) * 37 % 91) + e * 0.25f;      // deterministic, no two slots alike
            }
        }
    }
    return b;
}

int main() {
    const int64_t NE = 5, NT = 3;
    const int NU = 7, NL = 4;

    // sum bookkeeping: over all slots of layers l and l+1 combined, every (token, element) total is what no-defer gives (the deferral only
    // moves values between the two, the additions happen in a different order, hence the tolerance)
    {
        buf_t ref1 = make(NE, NU, NT, 0), ref2 = make(NE, NU, NT, 0);
        // different content per layer: layer l+1 must not look like layer l
        for (int64_t t = 0; t < NT; t++) for (int u = 0; u < NU; u++) for (int64_t e = 0; e < NE; e++) ref2.at(t, u)[e] += 3.5f;
        buf_t w1 = ref1, w2 = ref2;
        mcdefer::defer_t d;
        d.n = 2;
        mcdefer::apply(d, w1.mem.data(), w1.nb1, w1.nb2, NE, NU, NT, 2, NL + 1);
        mcdefer::apply(d, w2.mem.data(), w2.nb1, w2.nb2, NE, NU, NT, 3, NL + 1);
        CHECK(d.moved == 2 * (uint64_t) NT);
        CHECK(d.added == 2 * (uint64_t) NT);
        CHECK(d.pending.empty());
        bool ok = true;
        for (int64_t t = 0; t < NT && ok; t++) {
            for (int64_t e = 0; e < NE && ok; e++) {
                float ref = 0, got = 0;
                for (int u = 0; u < NU; u++) {
                    ref += ref1.at(t, u)[e] + ref2.at(t, u)[e];
                    got += w1.at(t, u)[e] + w2.at(t, u)[e];
                }
                ok = ok && (ref - got <= 1e-6f && got - ref <= 1e-6f);
            }
        }
        CHECK(ok);
        // and the moved values really sit in layer l+1's first n slots (slot k gets the deferred slot k): the pending outputs are added there
        for (int64_t t = 0; t < NT; t++) {
            for (int64_t e = 0; e < NE; e++) {
                for (int k = 0; k < 2; k++) {
                    const float want = ref2.at(t, k)[e] + ref1.at(t, NU - 2 + k)[e];
                    const float tol = 1e-6f * (want < 0 ? -want : want) + 1e-6f;       // float rounding scales with the value
                    CHECK(w2.at(t, k)[e] - want <= tol && want - w2.at(t, k)[e] <= tol);
                }
                CHECK(w1.at(t, NU - 2)[e] == 0.0f && w1.at(t, NU - 1)[e] == 0.0f);
            }
        }
    }

    // the last layer never defers: nothing comes after it to add the outputs into
    {
        mcdefer::defer_t d;
        d.n = 1;
        buf_t w = make(NE, NU, NT, 0);
        buf_t ref = w;
        mcdefer::apply(d, w.mem.data(), w.nb1, w.nb2, NE, NU, NT, NL - 1, NL);
        CHECK(d.pending.empty() && d.moved == 0);
        CHECK(memcmp(w.mem.data(), ref.mem.data(), w.mem.size() * sizeof(float)) == 0);
    }

    // the last two layers never defer (the last layer's input is cropped to the output rows)
    {
        mcdefer::defer_t d;
        d.n = 1;
        buf_t w = make(NE, NU, NT, 0), ref = w;
        mcdefer::apply(d, w.mem.data(), w.nb1, w.nb2, NE, NU, NT, NL - 2, NL);
        CHECK(d.pending.empty() && d.moved == 0);
        CHECK(memcmp(w.mem.data(), ref.mem.data(), w.mem.size() * sizeof(float)) == 0);
    }

    // the claim predicate (device and state use this one function)
    CHECK(!mcdefer::claim_wanted(nullptr, nullptr));
    CHECK(!mcdefer::claim_wanted("0", ""));
    CHECK(!mcdefer::claim_wanted("0", "0"));
    CHECK(!mcdefer::claim_wanted(nullptr, "off"));
    CHECK(mcdefer::claim_wanted("2", nullptr));
    CHECK(mcdefer::claim_wanted(nullptr, "1"));
    CHECK(!mcdefer::claim_wanted("-1", nullptr));

    // the clamp: 0..4
    CHECK(mcdefer::clamp_n(-3) == 0);
    CHECK(mcdefer::clamp_n(0) == 0);
    CHECK(mcdefer::clamp_n(3) == 3);
    CHECK(mcdefer::clamp_n(9) == 4);

    // non-contiguous strides (nb1 != n_embd*4): the padding between slots and tokens is never read or written
    {
        buf_t w = make(NE, NU, NT, 1);      // one float of pad per stride
        CHECK(w.nb1 != (size_t) NE * 4);
        const size_t slot_f = w.nb1 / 4, tok_f = w.nb2 / 4;
        const std::vector<float> before = w.mem;
        mcdefer::defer_t d;
        d.n = 2;
        mcdefer::apply(d, w.mem.data(), w.nb1, w.nb2, NE, NU, NT, 0, NL);
        for (int64_t t = 0; t < NT; t++) {
            for (int u = 0; u < NU; u++) {
                const size_t slot0 = (size_t) (t * tok_f + u * slot_f);
                for (int64_t e = 0; e < NE; e++) {
                    if (u < NU - 2) {
                        CHECK(w.mem[slot0 + (size_t) e] == before[slot0 + (size_t) e]);     // the slots that stay are untouched
                    } else {
                        CHECK(w.mem[slot0 + (size_t) e] == 0.0f);                           // the last two slots were moved out
                    }
                }
                for (size_t p = (size_t) NE; p < slot_f; p++) {     // the pad between the slots
                    CHECK(w.mem[slot0 + p] == before[slot0 + p]);
                }
            }
            for (size_t p = (size_t) NU * slot_f; p < tok_f; p++) { // the pad after the last slot
                CHECK(w.mem[(size_t) t * tok_f + p] == before[(size_t) t * tok_f + p]);
            }
        }
        // what was moved out is exactly what the last two slots held
        CHECK(d.pending.size() == (size_t) NE * 2 * (size_t) NT);
        for (int64_t t = 0; t < NT; t++) {
            for (int k = 0; k < 2; k++) {
                for (int64_t e = 0; e < NE; e++) {
                    CHECK(d.pending[(size_t) (t * 2 + k) * (size_t) NE + (size_t) e] ==
                          before[(size_t) (t * tok_f + (NU - 2 + k) * slot_f + e)]);
                }
            }
        }
    }

    // reset drops pending (the start of a graph must not carry outputs across graphs)
    {
        mcdefer::defer_t d;
        d.n = 1;
        buf_t w = make(NE, NU, NT, 0);
        mcdefer::apply(d, w.mem.data(), w.nb1, w.nb2, NE, NU, NT, 0, NL);
        CHECK(!d.pending.empty() && d.pending_layer == 0);
        mcdefer::reset(d);
        CHECK(d.pending.empty() && d.pending_layer == -1);
    }

    // gap counting: a skipped layer in between counts one gap
    {
        mcdefer::defer_t d;
        d.n = 1;
        buf_t w = make(NE, NU, NT, 0);
        mcdefer::apply(d, w.mem.data(), w.nb1, w.nb2, NE, NU, NT, 3, 10);       // layer 3 defers
        CHECK(d.gaps == 0);
        mcdefer::apply(d, w.mem.data(), w.nb1, w.nb2, NE, NU, NT, 5, 10);       // layer 4 never applied: a gap
        CHECK(d.gaps == 1);
        mcdefer::apply(d, w.mem.data(), w.nb1, w.nb2, NE, NU, NT, 6, 10);       // back to back: no gap
        CHECK(d.gaps == 1);
    }

    // a new pass (the layer number does not grow) drops what is still pending, counted; a batch-size change does the same
    {
        mcdefer::defer_t d;
        d.n = 2;
        buf_t w = make(NE, NU, NT, 0);
        mcdefer::apply(d, w.mem.data(), w.nb1, w.nb2, NE, NU, NT, 7, 10);       // layer 7 defers 2 x NT outputs
        CHECK(d.pending_layer == 7 && d.dropped == 0);
        buf_t w0 = make(NE, NU, NT, 0), ref0 = w0;
        mcdefer::apply(d, w0.mem.data(), w0.nb1, w0.nb2, NE, NU, NT, 0, 10);    // the next token starts at layer 0: nothing is added to it
        CHECK(d.dropped == 2 * (uint64_t) NT && d.added == 0 && d.gaps == 0);
        CHECK(d.pending_layer == 0);                                           // and layer 0 deferred its own again
        buf_t w1 = make(NE, NU, NT - 1, 0);
        mcdefer::apply(d, w1.mem.data(), w1.nb1, w1.nb2, NE, NU, NT - 1, 1, 10); // other batch size: the old pending cannot be added
        CHECK(d.dropped == 4 * (uint64_t) NT && d.added == 0);
        // split by split: one apply per call, nothing is reset in between, so a deferral survives from layer l to layer l+1
        mcdefer::defer_t e;
        e.n = 2;
        buf_t a = make(NE, NU, NT, 0), b = make(NE, NU, NT, 0);
        mcdefer::apply(e, a.mem.data(), a.nb1, a.nb2, NE, NU, NT, 4, 10);
        mcdefer::apply(e, b.mem.data(), b.nb1, b.nb2, NE, NU, NT, 5, 10);
        CHECK(e.added == 2 * (uint64_t) NT && e.dropped == 0 && e.gaps == 0 && e.moved == 4 * (uint64_t) NT);
    }

    // N=0 changes nothing (memcmp)
    {
        buf_t w = make(NE, NU, NT, 1);
        buf_t ref = w;
        mcdefer::defer_t d;
        d.n = 0;
        mcdefer::apply(d, w.mem.data(), w.nb1, w.nb2, NE, NU, NT, 0, NL);
        CHECK(d.pending.empty() && d.moved == 0 && d.added == 0 && d.gaps == 0);
        CHECK(memcmp(w.mem.data(), ref.mem.data(), w.mem.size() * sizeof(float)) == 0);
    }

    if (fails) { fprintf(stderr, "%d checks failed\n", fails); return 1; }
    printf("defer checks passed\n");
    return 0;
}
