// ENGINE-1873 P8: MOE_CACHE_L3_CAT=1 (resctrl L3 way split). Pure part on 7950X / 9950X3D / EPYC 9684X shapes, the OS part on a fake tree (Linux).
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/resctrl_test.cpp -o /tmp/resctrl_test && /tmp/resctrl_test
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "mc_resctrl.h"

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

using namespace mcresctrl;

#if defined(__linux__)
static void put(const std::string & p, const std::string & s) {
    FILE * f = fopen(p.c_str(), "w");
    CHECK(f != nullptr);
    if (f) { fputs(s.c_str(), f); fclose(f); }
}
static std::string get(const std::string & p) {
    std::string s;
    read_file(p, s);
    return s;
}
static int lines(const std::string & s) {
    int n = 0;
    for (char c : s) { n += c == '\n'; }
    return n;
}
static void rm_group(const std::string & d) {
    unlink((d + "/schemata").c_str());
    unlink((d + "/tasks").c_str());
    rmdir(d.c_str());
}
#endif

int main() {
    // cbm_mask
    CHECK(cbm_bits("ffff\n") == 16);      // Zen 4 / Zen 5 CCD: 16 ways
    CHECK(cbm_bits("fff") == 12);
    CHECK(cbm_bits("7ff") == 11);         // Intel 11-way L3
    CHECK(cbm_bits("1") == 1);
    CHECK(cbm_bits("0") == -1);
    CHECK(cbm_bits("ff0") == -1);         // not from bit 0
    CHECK(cbm_bits("f0f") == -1);
    CHECK(cbm_bits("xyz") == -1);
    CHECK(cbm_bits("") == -1);
    CHECK(cbm_bits("ffffffffffffffff") == 64);
    CHECK(cbm_bits("1ffffffffffffffff") == -1);

    // domains: 7950X / 9950X3D (2 CCDs), EPYC 9684X (12 CCDs), MB line and spaces as the kernel prints them, CDP mode
    CHECK((l3_domains("    L3:0=ffff;1=ffff\n") == std::vector<int>{0, 1}));
    CHECK((l3_domains("MB:0=100;1=100\n    L3:0=ffff;1=ffff\n") == std::vector<int>{0, 1}));
    {
        std::string s = "L3:";
        for (int i = 0; i < 12; i++) { s += (i ? ";" : "") + std::to_string(i) + "=ffff"; }
        const std::vector<int> d = l3_domains(s + "\n");
        CHECK(d.size() == 12 && d.front() == 0 && d.back() == 11);
    }
    CHECK(l3_domains("L3CODE:0=ffff;1=ffff\nL3DATA:0=ffff;1=ffff\n").empty());
    CHECK(l3_domains("L3:0ffff\n").empty());
    CHECK(l3_domains("").empty());

    // way split: 16 ways x 0.80 = 13 executor (high) + 3 rest (low), apart and covering all
    split_t sp;
    CHECK(split_ways(16, 0.80, 1, sp));
    CHECK(sp.exec_bits == 13 && sp.rest_bits == 3);
    CHECK(sp.exec == 0xfff8 && sp.rest == 0x7);
    CHECK((sp.exec & sp.rest) == 0 && (sp.exec | sp.rest) == 0xffff);
    CHECK(split_ways(16, 0.95, 2, sp) && sp.rest_bits == 2 && sp.exec_bits == 14);    // min_cbm_bits holds for the rest
    CHECK(split_ways(16, 0.01, 2, sp) && sp.exec_bits == 2 && sp.rest_bits == 14);
    CHECK(split_ways(12, 0.5, 1, sp) && sp.exec == 0xfc0 && sp.rest == 0x3f);
    CHECK(!split_ways(3, 0.8, 2, sp));
    CHECK(!split_ways(1, 0.8, 1, sp));
    CHECK(split_ways(64, 0.5, 1, sp) && sp.exec == 0xffffffff00000000ull && sp.rest == 0xffffffffull);

    CHECK(schemata_line({0, 1}, 0xfff8) == "L3:0=fff8;1=fff8\n");
    CHECK(schemata_line({0}, 0x7) == "L3:0=7\n");

    // names
    CHECK(group_name(4026531836ul, 1234, 0, true) == "moecache_4026531836_1234_0_exec");
    CHECK(group_name(7, 1234, 2, false) == "moecache_7_1234_2_rest");
    {
        unsigned long ns = 0;
        long pid = 0;
        CHECK(group_owner("moecache_7_1234_0_exec", ns, pid) && ns == 7 && pid == 1234);
        CHECK(!group_owner("moecache_1234_0", ns, pid));                       // pid 0 is refused
        CHECK(!group_owner("moecache_x_0_exec", ns, pid));
        CHECK(!group_owner("moecache_7", ns, pid));
        CHECK(!group_owner("info", ns, pid) && !group_owner("mon_groups", ns, pid));
    }
    CHECK(parse_ns("pid:[4026531836]") == 4026531836ul && parse_ns("mnt:[1]") == 0 && parse_ns("pid:[]") == 0 && parse_ns("") == 0);

    bool bad = false;
    CHECK(cat_frac(nullptr, &bad) == 0.80 && !bad);
    CHECK(cat_frac("0.5", &bad) == 0.5 && !bad);
    CHECK(cat_frac("2", &bad) == 0.90);
    CHECK(cat_frac("0", &bad) == 0.10);
    CHECK(cat_frac("abc", &bad) == 0.80 && bad);

#if defined(__linux__)
    // the OS part on a fake resctrl tree
    char tmpl[] = "/tmp/resctrl_test_XXXXXX";
    const char * td = mkdtemp(tmpl);
    CHECK(td != nullptr);
    if (td) {
        const std::string root = td;
        {
            cat_t c;      // not mounted
            const std::string l = c.setup(root, 0.8, 0);
            CHECK(!c.on && l.find("not mounted") != std::string::npos);
        }
        mkdir((root + "/info").c_str(), 0755);
        mkdir((root + "/info/L3").c_str(), 0755);
        put(root + "/info/L3/cbm_mask", "fff\n");
        put(root + "/info/L3/min_cbm_bits", "8\n");
        put(root + "/schemata", "    L3:0=fff;1=fff\n");
        {
            cat_t c;      // 12 ways, 8 minimum: no split fits
            const std::string l = c.setup(root, 0.8, 0);
            CHECK(!c.on && l.find("only 12 ways") != std::string::npos);
        }
        put(root + "/info/L3/cbm_mask", "ffff\n");
        put(root + "/info/L3/min_cbm_bits", "1\n");
        put(root + "/schemata", "MB:0=100;1=100\n    L3:0=ffff;1=ffff\n");
        const unsigned long ns = cat_t::own_ns();
        CHECK(ns != 0);
        const std::string dead = root + "/" + group_name(ns, 2147483000, 0, true), mine = root + "/" + group_name(ns, (long) getpid(), 9, true), other = root + "/other";
        const std::string foreign = root + "/" + group_name(ns + 1, 2147483000, 0, true);      // a dead pid in ANOTHER pid namespace: kept
        mkdir(dead.c_str(), 0755);
        mkdir(foreign.c_str(), 0755);
        mkdir(mine.c_str(), 0755);
        mkdir(other.c_str(), 0755);
        {
            cat_t c;
            const std::string l = c.setup(root, 0.8, 0);
            printf("%s\n", l.c_str());
            CHECK(c.on);
            CHECK(l.find("13 of 16 L3 ways") != std::string::npos && l.find("2 L3 domains") != std::string::npos && l.find("other processes") != std::string::npos);
            struct stat st;
            CHECK(stat(dead.c_str(), &st) != 0);       // a dead pid's group is gone
            CHECK(stat(mine.c_str(), &st) == 0);       // a live pid's (ours) and foreign dirs stay
            CHECK(stat(other.c_str(), &st) == 0);
            CHECK(stat(foreign.c_str(), &st) == 0);
            CHECK(get(c.exec_dir + "/schemata") == "L3:0=fff8;1=fff8\n");
            CHECK(get(c.rest_dir + "/schemata") == "L3:0=7;1=7\n");
            CHECK(lines(get(c.rest_dir + "/tasks")) >= 1);      // every thread of this process
            CHECK(c.join_exec());
            CHECK(lines(get(c.exec_dir + "/tasks")) == 1);
            const std::string e = c.exec_dir, r = c.rest_dir;
            rm_group(e);       // a real resctrl rmdir drops the files itself
            rm_group(r);
            c.cleanup();
            CHECK(!c.on && c.exec_dir.empty());
            CHECK(!c.join_exec());
        }
        {
            cat_t c;      // a group that cannot be made (a file in the way)
            put(root + "/" + group_name(ns, (long) getpid(), 1, true), "x");
            const std::string l = c.setup(root, 0.8, 1);
            CHECK(!c.on && l.find("cannot make a resctrl group") != std::string::npos);
            CHECK(c.exec_dir.empty());
            unlink((root + "/" + group_name(ns, (long) getpid(), 1, true)).c_str());
        }
        rmdir(mine.c_str());
        rmdir(foreign.c_str());
        rmdir(other.c_str());
        unlink((root + "/info/L3/cbm_mask").c_str());
        unlink((root + "/info/L3/min_cbm_bits").c_str());
        unlink((root + "/schemata").c_str());
        rmdir((root + "/info/L3").c_str());
        rmdir((root + "/info").c_str());
        rmdir(root.c_str());
    }
#else
    {
        cat_t c;
        CHECK(!c.on && c.setup("/sys/fs/resctrl", 0.8, 0).find("Linux only") != std::string::npos && !c.join_exec());
    }
#endif
    if (fails) {
        fprintf(stderr, "resctrl_test: %d failures\n", fails);
        return 1;
    }
    printf("resctrl_test OK\n");
    return 0;
}
