// LINUX-002: the one-call direct read plan and the read merge (src/mc_dio.h), checked alone: the plan's pieces cover exactly the aligned file range,
// a preadv of them puts every byte of the expert in place and never writes the shared neighbour pages; coalesce() merges only true neighbours.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/dio_test.cpp -o /tmp/dio_test && /tmp/dio_test
#include "mc_dio.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <sys/uio.h>
#include <unistd.h>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

static const size_t PG = 4096;

struct fake_job { char * dst; size_t off; size_t nb2; int fdi; bool direct; const void * rtensor = nullptr; int node = -1; std::vector<int> * more = nullptr; };

int main() {
    // a file of known bytes and a destination arena that mirrors it page for page (dst and file share their place inside a page)
    const size_t FS = 64 * PG + 123;          // the file ends inside a page
    std::vector<unsigned char> file(FS);
    for (size_t i = 0; i < FS; i++) { file[i] = (unsigned char) (i * 131 + 7); }
    const std::string path = std::string("/tmp/dio_test.") + std::to_string((long) getpid());
    { FILE * f = fopen(path.c_str(), "wb"); fwrite(file.data(), 1, FS, f); fclose(f); }
    const int fd = open(path.c_str(), O_RDONLY);
    CHECK(fd >= 0);
    char * arena = (char *) aligned_alloc(PG, 80 * PG);
    char * bounce = (char *) aligned_alloc(PG, 4 * PG);
    std::mt19937 rng(42);
    int planned = 0, whole = 0;
    for (int it = 0; it < 4000; it++) {
        const size_t off = rng() % (FS - 1);
        size_t nb2 = 1 + rng() % (12 * PG);
        if (off + nb2 > FS) { nb2 = FS - off; }
        memset(arena, 0xAB, 80 * PG);             // the sentinel: bytes outside the expert must stay
        char * dst = arena + off;
        const mcdio::plan_t pl = mcdio::plan(dst, nb2, off, bounce, PG);
        char * const in0 = (char *) (((uintptr_t) dst + PG - 1) / PG * PG), * const in1 = (char *) ((uintptr_t) (dst + nb2) / PG * PG);
        CHECK(pl.ok == (in1 > in0));
        if (!pl.ok) { continue; }
        planned++;
        // the layout: aligned file offset, aligned pieces, contiguous in the file, total = head + middle + tail
        CHECK(pl.foff % PG == 0);
        size_t sum = 0;
        for (int i = 0; i < pl.n; i++) { CHECK((uintptr_t) pl.p[i].buf % PG == 0 && pl.p[i].len % PG == 0); sum += pl.p[i].len; }
        CHECK(sum == pl.total);
        CHECK(pl.foff + pl.total >= off + nb2);           // covers the whole expert
        CHECK(pl.foff <= off && off - pl.foff < PG);       // starts in the expert's first page
        CHECK(pl.head_len + (size_t) (in1 - in0) + pl.tail_len == nb2);
        if (!pl.head_len && !pl.tail_len) { whole++; }
        // the read itself, as the plugin does it
        struct iovec iov[3];
        for (int i = 0; i < pl.n; i++) { iov[i].iov_base = pl.p[i].buf; iov[i].iov_len = pl.p[i].len; }
        const ssize_t got = preadv(fd, iov, pl.n, (off_t) pl.foff);
        CHECK(got >= 0 && (size_t) got >= pl.need);
        if (pl.head_len) { memcpy(dst, pl.head_src, pl.head_len); }
        if (pl.tail_len) { memcpy(dst + nb2 - pl.tail_len, pl.tail_src, pl.tail_len); }
        CHECK(memcmp(dst, file.data() + off, nb2) == 0);
        bool clean = true;
        for (size_t i = 0; i < 80 * PG; i++) {
            if ((arena + i < dst || arena + i >= dst + nb2) && (unsigned char) arena[i] != 0xAB) { clean = false; break; }
        }
        CHECK(clean);                                      // the neighbours' shared pages were not written
    }
    CHECK(planned > 3000);
    // an expert that is exactly whole pages: one piece, no copies
    {
        const mcdio::plan_t pl = mcdio::plan(arena + 2 * PG, 3 * PG, 2 * PG, bounce, PG);
        CHECK(pl.ok && pl.n == 1 && !pl.head_len && !pl.tail_len && pl.foff == 2 * PG && pl.need == 3 * PG);
    }
    // smaller than a page inside one page: no plan (the bounce path reads it)
    CHECK(!mcdio::plan(arena + 10, 100, 10, bounce, PG).ok);
    // O_DIRECT on a real disk file (skipped where the file system refuses it): the same bytes
    {
        const std::string dp = std::string("dio_test_direct.") + std::to_string((long) getpid());
        { FILE * f = fopen(dp.c_str(), "wb"); if (f) { fwrite(file.data(), 1, FS, f); fclose(f); } }
        const int dfd = open(dp.c_str(), O_RDONLY | O_DIRECT);
        if (dfd >= 0) {
            const size_t off = 5 * PG + 777, nb2 = 9 * PG + 1000;
            memset(arena, 0xAB, 80 * PG);
            const mcdio::plan_t pl = mcdio::plan(arena + off, nb2, off, bounce, PG);
            struct iovec iov[3];
            for (int i = 0; i < pl.n; i++) { iov[i].iov_base = pl.p[i].buf; iov[i].iov_len = pl.p[i].len; }
            const ssize_t got = preadv(dfd, iov, pl.n, (off_t) pl.foff);
            if (got < 0) {
                printf("dio_test: O_DIRECT preadv refused here (%s): direct part skipped\n", strerror(errno));
            } else {
                if (pl.head_len) { memcpy(arena + off, pl.head_src, pl.head_len); }
                if (pl.tail_len) { memcpy(arena + off + nb2 - pl.tail_len, pl.tail_src, pl.tail_len); }
                CHECK((size_t) got >= pl.need && memcmp(arena + off, file.data() + off, nb2) == 0);
            }
            close(dfd);
        } else {
            printf("dio_test: no O_DIRECT here: direct part skipped\n");
        }
        remove(dp.c_str());
    }

    // coalesce: neighbours in file and memory merge up to the cap; another file, a gap, a non-direct or repack job, or the cap stop it
    {
        char * b = arena;
        int tag = 0;
        std::vector<fake_job> js = {
            { b + 3000, 3000, 1000, 0, true }, { b + 0, 0, 1000, 0, true }, { b + 1000, 1000, 2000, 0, true },     // three neighbours (out of order)
            { b + 5000, 5000, 100, 0, true },                     // gap at 4000..5000
            { b + 5100, 5100, 100, 1, true },                     // another file
            { b + 9000, 9000, 100, 0, false }, { b + 9100, 9100, 100, 0, true },      // not direct
            { b + 20000, 20000, 100, 0, true }, { b + 20100, 20100, 100, 0, true, &tag },   // repack
            { b + 30000, 30000, 2500, 0, true }, { b + 32500, 32500, 2500, 0, true },    // together over the cap of 4000
            { b + 40000, 40000, 100, 0, true }, { b + 40200, 40100, 100, 0, true },    // file neighbours, not memory neighbours
        };
        for (size_t i = 0; i < js.size(); i++) { js[i].node = (int) i; }
        std::vector<fake_job> a = js;
        const size_t f = mcdio::coalesce(a, 4000, true);
        CHECK(f == 2);
        CHECK(a[0].off == 0 && a[0].nb2 == 4000 && a[0].more && a[0].more->size() == 2 && (*a[0].more)[0] == 2 && (*a[0].more)[1] == 0);
        for (size_t i = 1; i < a.size(); i++) { CHECK(!a[i].more); }
        delete a[0].more;
        std::vector<fake_job> c = js;
        CHECK(mcdio::coalesce(c, 1000, false) == 0);          // every true pair is over 1000 bytes together
        for (auto & x : c) { CHECK(!x.more); }
        std::vector<fake_job> z = js;
        CHECK(mcdio::coalesce(z, 0, true) == 0 && z.size() == js.size() && z[0].node == 0);   // off: untouched, not even sorted
        std::vector<fake_job> one(js.begin(), js.begin() + 1);
        CHECK(mcdio::coalesce(one, 4000, true) == 0);
        std::vector<fake_job> cap = { { b, 0, 600, 0, true }, { b + 600, 600, 600, 0, true }, { b + 1200, 1200, 600, 0, true } };
        CHECK(mcdio::coalesce(cap, 1200, false) == 1 && cap.size() == 2 && cap[0].nb2 == 1200 && cap[1].nb2 == 600);
    }
    // merge_views (scans): view neighbours merge in queue order; every merged read keeps the nodes coalesce() gave it (2fbbca74 dropped them:
    // the experts stayed "loading" and the first graph hung, CI identity poisoned-reads step)
    {
        char * b = arena;
        auto view = [b](const fake_job & j) { return j.dst >= b + 50000; };      // pretend everything from 50000 up lands in a file view
        std::vector<fake_job> js = {
            { b + 50000, 50000, 1000, 0, false }, { b + 51000, 51000, 1000, 0, false }, { b + 52000, 52000, 1000, 0, false },   // three view neighbours
            { b + 60000, 60000, 1000, 0, false },                  // gap
            { b + 1000, 1000, 1000, 0, false }, { b + 2000, 2000, 1000, 0, false },   // neighbours, not in a view: never merged here
        };
        for (size_t i = 0; i < js.size(); i++) { js[i].node = (int) i; }
        std::vector<fake_job> a = js;
        a[0].more = new std::vector<int>{ 10, 11 };             // coalesce() folded nodes 10 and 11 into read 0 already
        a[1].more = new std::vector<int>{ 12 };                 // and node 12 into read 1 (merge_views takes it over and deletes it)
        const size_t f = mcdio::merge_views(a, (size_t) 4 << 20, view);
        CHECK(f == 2 && a.size() == 4);
        CHECK(a[0].off == 50000 && a[0].nb2 == 3000 && a[0].node == 0);
        CHECK(a[0].more && *a[0].more == (std::vector<int>{ 10, 11, 1, 12, 2 }));    // kept 10, 11; took over 1 and its 12; then 2
        CHECK(a[1].node == 3 && !a[1].more && a[2].node == 4 && a[3].node == 5 && a[2].nb2 == 1000 && a[3].nb2 == 1000);
        delete a[0].more;
        std::vector<fake_job> c = js;                            // cap 2000: the first two merge, the third starts a new read
        c[0].more = new std::vector<int>{ 10, 11 }; c[1].more = new std::vector<int>{ 12 };
        CHECK(mcdio::merge_views(c, 2000, view) == 1 && c.size() == 5 && c[0].nb2 == 2000 && *c[0].more == (std::vector<int>{ 10, 11, 1, 12 }));
        CHECK(c[1].node == 2 && !c[1].more);
        delete c[0].more;
        std::vector<fake_job> off = js;                          // cap 0: untouched, the existing lists stay where they were
        off[0].more = new std::vector<int>{ 10, 11 }; off[1].more = new std::vector<int>{ 12 };
        CHECK(mcdio::merge_views(off, 0, view) == 0 && off.size() == js.size() && off[0].more->size() == 2 && off[1].more->size() == 1);
        delete off[0].more; delete off[1].more;
    }
    close(fd);
    remove(path.c_str());
    free(arena);
    free(bounce);
    if (fails) { printf("dio_test: %d FAILED\n", fails); return 1; }
    printf("dio_test: ok (%d plans, %d whole-page)\n", planned, whole);
    return 0;
}
