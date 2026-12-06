// LAUNCHER-1396: the warm start's plan (src/mc_warm_plan.h) against the planning half of the old preload(), the RAM bound, the no-plan and zero cases, the
// merged read-ahead ranges, and the read-ahead loop's stop (a thread told to stop while it runs ends within one batch). No ggml, no model, no files.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/warm_plan_test.cpp -o /tmp/warm_plan_test -lpthread && /tmp/warm_plan_test
#include "mc_warm_plan.h"
#include <chrono>
#include <cstdio>
#include <thread>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

using mcwarm::tens_t;

// the planning half of preload() as it was before LAUNCHER-1396 (copied, only the member names replaced by arguments): the golden
struct old_t { std::vector<std::pair<int, int>> take; size_t acc = 0; };
static old_t old_preload(const std::vector<tens_t> & tensors, const std::function<double(int, int)> & learned_at, bool preload_on, const char * pa, double preload_frac, size_t budget) {
    old_t out;
    std::map<int, std::vector<int>> by_layer;
    size_t total = 0;
    for (size_t i = 0; i < tensors.size(); i++) {
        if (tensors[i].layer >= 0) {
            by_layer[tensors[i].layer].push_back((int) i);
            total += tensors[i].nb2 * (size_t) tensors[i].n_expert;
        }
    }
    if (by_layer.empty()) {
        return out;
    }
    if (!preload_on) {
        if ((pa && strcmp(pa, "0") == 0) || total > budget * 0.97) {
            return out;
        }
    }
    double frac = preload_frac;
    if (frac < 0) {
        frac = total <= budget * 0.97 ? 1.0 : 0.7;
    }
    const double limit = frac * (double) budget * 0.97;
    struct cand_t { int l, e; double c; };
    std::vector<cand_t> cand;
    for (auto & kv : by_layer) {
        const int ne = (int) tensors[(size_t) kv.second[0]].n_expert;
        for (int e = 0; e < ne; e++) {
            cand.push_back({ kv.first, e, learned_at(kv.first, e) });
        }
    }
    std::stable_sort(cand.begin(), cand.end(), [](const cand_t & a, const cand_t & b) { return a.c > b.c; });
    size_t acc = 0;
    for (const auto & c : cand) {
        size_t bytes = 0;
        for (int ti : by_layer[c.l]) {
            bytes += tensors[(size_t) ti].nb2;
        }
        if ((double) (acc + bytes) > limit) {
            break;
        }
        acc += bytes;
        out.take.push_back({ c.l, c.e });
    }
    out.acc = acc;
    return out;
}

// a model: nl layers, ne experts, three tensors per layer laid out one after the other in one file (fdi 0), a fourth tensor of another size in layer 0 of file 1
static std::vector<tens_t> model(int nl, int ne, size_t nb2) {
    std::vector<tens_t> v;
    size_t off = 4096;
    for (int l = 0; l < nl; l++) {
        for (int k = 0; k < 3; k++) {
            const size_t nb = nb2 * (size_t) (k + 1);       // gate / up / down differ in size
            v.push_back({ l, nb, ne, 0, off });
            off += nb * (size_t) ne;
        }
    }
    return v;
}

int main() {
    const size_t MIB = (size_t) 1 << 20;
    const auto ts = model(6, 16, 64 * 1024);                        // 6 layers x 16 experts x (1+2+3) x 64 KiB = 36 MiB
    size_t total = 0;
    for (auto & t : ts) { total += t.nb2 * (size_t) t.n_expert; }
    CHECK(total == 36 * MIB);
    // a profile with ties and a distinct order
    auto prof = [](int l, int e) { return (double) ((l * 7 + e * 13) % 11); };
    auto none = [](int, int) { return 0.0; };

    // golden: same picks, same order, same bytes for many settings
    int cases = 0;
    for (size_t budget : { (size_t) 1 * MIB, (size_t) 10 * MIB, (size_t) 20 * MIB, (size_t) 36 * MIB, (size_t) 40 * MIB, (size_t) 100 * MIB }) {
        for (double frac : { -1.0, 0.0, 0.3, 1.0 }) {
            for (bool on : { true, false }) {
                for (const char * pa : { (const char *) nullptr, "0", "1" }) {
                    const std::function<double(int, int)> f = on ? std::function<double(int, int)>(prof) : std::function<double(int, int)>(none);
                    const old_t o = old_preload(ts, f, on, pa, frac, budget);
                    const mcwarm::plan_t n = mcwarm::plan(ts, f, on, pa && strcmp(pa, "0") == 0, frac, budget);
                    bool same = o.take.size() == n.take.size() && o.acc == n.acc;
                    for (size_t i = 0; same && i < o.take.size(); i++) {
                        same = o.take[i].first == n.take[i].layer && o.take[i].second == n.take[i].expert;
                    }
                    CHECK(same);
                    CHECK(n.total == total);
                    // RAM bound: never over frac x budget x 0.97, whatever the case
                    const double fr = frac < 0 ? (total <= budget * 0.97 ? 1.0 : 0.7) : frac;
                    CHECK((double) n.acc <= fr * (double) budget * 0.97 + 0.5);
                    cases++;
                }
            }
        }
    }
    CHECK(cases == 6 * 4 * 2 * 3);

    // no-plan and zero cases
    CHECK(mcwarm::plan({}, prof, true, false, -1, 100 * MIB).take.empty());                                     // no tensors
    CHECK(mcwarm::plan(model(0, 8, 4096), prof, true, false, -1, 100 * MIB).take.empty());
    CHECK(mcwarm::plan(ts, none, false, false, -1, 10 * MIB).take.empty());                                     // no profile, does not fit: nothing
    CHECK(mcwarm::plan(ts, none, false, true, -1, 100 * MIB).take.empty());                                     // no profile, MOE_CACHE_PRELOAD_ALL=0: nothing
    CHECK(mcwarm::plan(ts, none, false, false, -1, 100 * MIB).take.size() == 6 * 16);                           // no profile, fits: every expert, layer order
    CHECK(mcwarm::plan(ts, none, false, false, -1, 100 * MIB).take[0].layer == 0 && mcwarm::plan(ts, none, false, false, -1, 100 * MIB).take[17].layer == 1);
    CHECK(mcwarm::plan(ts, prof, true, false, 0.0, 100 * MIB).take.empty());                                    // frac 0: nothing
    CHECK(mcwarm::plan(ts, prof, true, false, -1, 0).take.empty());                                             // zero budget
    std::vector<tens_t> neg = ts;
    for (auto & t : neg) { t.layer = -1; }
    CHECK(mcwarm::plan(neg, prof, true, false, -1, 100 * MIB).take.empty());                                    // tensors without a layer are left out

    // ranges: exactly the plan's bytes, sorted, merged, inside the tensors
    {
        const mcwarm::plan_t p = mcwarm::plan(ts, prof, true, false, -1, 20 * MIB);
        const auto rs = mcwarm::ranges(ts, p);
        size_t sum = 0;
        for (size_t i = 0; i < rs.size(); i++) {
            sum += rs[i].len;
            CHECK(i == 0 || rs[i].off > rs[i - 1].off + rs[i - 1].len);       // sorted and no two touch (merged)
        }
        CHECK(sum == p.acc);
        CHECK(sum <= (size_t) (20.0 * MIB * 0.97));
        const auto full = mcwarm::ranges(ts, mcwarm::plan(ts, prof, true, false, -1, 100 * MIB));
        size_t fs = 0;
        for (size_t i = 0; i < full.size(); i++) { fs += full[i].len; CHECK(i == 0 || full[i].off == full[i - 1].off + full[i - 1].len); }
        CHECK(fs == total && full[0].off == 4096 && full.size() == 1);   // everything planned: one touching run (36 MiB, under the batch size)
        // a big merged area is cut: 6 layers x 16 experts of 64 MiB-scale slices = several GiB in one touching run, no issued range over the batch size
        const auto big = model(6, 16, 16 * MIB);
        size_t bt = 0;
        for (auto & t : big) { bt += t.nb2 * (size_t) t.n_expert; }
        const auto bp = mcwarm::plan(big, prof, true, false, 1.0, bt * 2);
        const auto br = mcwarm::ranges(big, bp);
        size_t bsum = 0, bmax = 0;
        for (const auto & r : br) { bsum += r.len; bmax = std::max(bmax, r.len); }
        CHECK(bsum == bp.acc && bsum > (size_t) 4096 * MIB && bmax <= 256 * MIB && br.size() >= 16);
        // stop is honoured inside the large merged area: after the first ask says stop, at most one batch more was issued
        int asks = 0;
        size_t issued_max = 0, issued_sum = 0;
        const size_t dd = mcwarm::run(br, 256 * MIB, [&] { return ++asks > 3; }, [&](const mcwarm::range_t & r) { issued_max = std::max(issued_max, r.len); issued_sum += r.len; });
        CHECK(dd == issued_sum && issued_max <= 256 * MIB && dd <= 3 * 256 * MIB && dd < bsum / 4);
        CHECK(mcwarm::ranges(ts, mcwarm::plan(ts, prof, true, false, 0.0, 100 * MIB)).empty());
        // an expert index past the tensor's count is skipped, not read
        mcwarm::plan_t bad;
        bad.take.push_back({ 0, 999 });
        CHECK(mcwarm::ranges(ts, bad).empty());
    }

    // run(): batches, bytes, stop
    {
        std::vector<mcwarm::range_t> rs;
        for (int i = 0; i < 40; i++) { rs.push_back({ 0, (size_t) i * 100 * MIB, 64 * MIB }); }   // 40 x 64 MiB = 2.5 GiB
        size_t issued = 0, nb = 0;
        const size_t done = mcwarm::run(rs, 256 * MIB, [] { return false; }, [&](const mcwarm::range_t & r) { issued += r.len; }, &nb);
        CHECK(done == 40 * 64 * MIB && issued == done && nb == 10);
        // stop after the first batch is asked: no further batch starts
        int asks = 0;
        issued = 0;
        const size_t d2 = mcwarm::run(rs, 256 * MIB, [&] { return ++asks > 1; }, [&](const mcwarm::range_t & r) { issued += r.len; });
        CHECK(d2 == 256 * MIB && issued == d2);
        CHECK(mcwarm::run({}, 256 * MIB, [] { return false; }, [](const mcwarm::range_t &) {}) == 0);
    }

    // kill during prefetch: a thread running the loop with a slow issue ends within about one batch of the stop flag, and joins
    {
        std::vector<mcwarm::range_t> rs;
        for (int i = 0; i < 1000; i++) { rs.push_back({ 0, (size_t) i * 300 * MIB, 256 * MIB }); }   // 1000 batches of one range; each issue takes 20 ms: 20 s if not stopped
        std::atomic<bool> stop{false};
        std::atomic<int> calls{0};
        size_t done = 0;
        std::thread th([&] {
            done = mcwarm::run(rs, 256 * MIB, [&] { return stop.load(); }, [&](const mcwarm::range_t &) { calls++; std::this_thread::sleep_for(std::chrono::milliseconds(20)); });
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        const auto t0 = std::chrono::steady_clock::now();
        stop = true;
        th.join();
        const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        CHECK(took < 0.5);
        CHECK(calls.load() >= 2 && calls.load() < 50);
        CHECK(done == (size_t) calls.load() * 256 * MIB);
    }

    // the file-size gate (owner 2026-12-06): 35B-like file under a 27 GiB limit runs, a 47 GB two-shard file does not, unknown limit does not object
    {
        const size_t G = (size_t) 1 << 30;
        CHECK(mcwarm::file_fits((size_t) (20.2 * (double) G), 27 * G));
        CHECK(!mcwarm::file_fits(47 * G, 27 * G));
        CHECK(mcwarm::file_fits(27 * G, 27 * G) && !mcwarm::file_fits(27 * G + 1, 27 * G));
        CHECK(mcwarm::file_fits(47 * G, 0) && mcwarm::file_fits(47 * G, (size_t) -1));
        // the limit: smallest of cap, physical RAM minus margin (max(4 GiB, 12.5 %)), and what the cache is sized under
        const size_t none = (size_t) -1;
        CHECK(mcwarm::eligible_limit(none, 32 * G, 0) == 28 * G);                    // --max-ram 0 / no cap: the default margin rule (same as ram_cap() and the launcher's mem_cap())
        CHECK(mcwarm::eligible_limit(0, 32 * G, 0) == 28 * G);
        CHECK(mcwarm::eligible_limit(100 * G, 32 * G, 0) == 28 * G);                 // an explicit cap above physical RAM admits nothing larger
        CHECK(mcwarm::eligible_limit(20 * G, 32 * G, 0) == 20 * G);                  // a lower explicit cap wins
        CHECK(mcwarm::eligible_limit(none, 32 * G, 16 * G) == 16 * G);               // a lower sized-under limit (--ram, cgroup) wins
        CHECK(mcwarm::eligible_limit(none, 32 * G, 40 * G) == 28 * G);               // a higher one does not raise it
        CHECK(mcwarm::eligible_limit(none, 8 * G, 0) == 4 * G);                      // small machine: 8 GiB - max(4, 1) = 4 GiB
        CHECK(mcwarm::eligible_limit(none, 0, 0) == 0 && mcwarm::eligible_limit(none, 0, 0) == 0);   // nothing known: no limit, no objection
        CHECK(mcwarm::eligible_limit(none, 0, 12 * G) == 12 * G && mcwarm::eligible_limit(9 * G, 0, 12 * G) == 9 * G);
        CHECK(!mcwarm::file_fits(47 * G, mcwarm::eligible_limit(none, 32 * G, 0)) && mcwarm::file_fits((size_t) (20.2 * (double) G), mcwarm::eligible_limit(none, 32 * G, 0)));
        // the process limit (job / cgroup, read afresh) cannot be lifted by an override (MOE_CACHE_RAM_GIB 24 G replaces sized_under) or dropped by fixed-size mode (sized_under 0)
        CHECK(mcwarm::eligible_limit(none, 32 * G, 24 * G, 16 * G) == 16 * G);
        CHECK(mcwarm::eligible_limit(none, 32 * G, 0, 16 * G) == 16 * G);
        CHECK(!mcwarm::file_fits((size_t) (20.2 * (double) G), mcwarm::eligible_limit(none, 32 * G, 24 * G, 16 * G)));
        CHECK(mcwarm::eligible_limit(none, 32 * G, 12 * G, 16 * G) == 12 * G && mcwarm::eligible_limit(none, 32 * G, 0, 40 * G) == 28 * G);
        // two shards whose sum crosses the limit
        CHECK(mcwarm::file_fits(14 * G, 16 * G) && !mcwarm::file_fits(14 * G + 14 * G, 16 * G));
        // stop granularity: a range that would push the batch over its size closes it first, so the stop check never lies more than one batch apart
        std::vector<mcwarm::range_t> rs;
        for (int i = 0; i < 6; i++) { rs.push_back({ 0, (size_t) i * 300 * MIB, 200 * MIB }); }
        int asks = 0;
        size_t issued = 0;
        mcwarm::run(rs, 256 * MIB, [&] { return ++asks > 2; }, [&](const mcwarm::range_t & r) { issued += r.len; });
        CHECK(issued == 2 * 200 * MIB);      // 200 + 200 would be 400 > 256: each range is its own batch; stopped before the third
    }

    // the switch
    CHECK(mcwarm::switch_value(nullptr, true) && !mcwarm::switch_value(nullptr, false));
    CHECK(mcwarm::switch_value("", true) && !mcwarm::switch_value("", false));
    CHECK(!mcwarm::switch_value("0", true) && !mcwarm::switch_value("off", true) && !mcwarm::switch_value("no", true) && !mcwarm::switch_value("false", true));
    CHECK(mcwarm::switch_value("1", false) && mcwarm::switch_value("on", false));
    CHECK(!mcwarm::switch_value(" OFF ", true) && !mcwarm::switch_value("False", true) && !mcwarm::switch_value("No", true) && !mcwarm::switch_value(" 0 ", true));   // the launcher's words: trimmed, any case
    CHECK(mcwarm::switch_value("ON", false) && mcwarm::switch_value("Yes", false) && mcwarm::switch_value(" true", false));

    if (fails) { fprintf(stderr, "%d checks failed\n", fails); return 1; }
    printf("warm plan checks passed (%d golden cases)\n", cases);
    return 0;
}
