// Checks src/mc_spec_policy.h, the C++ port of the DECODE-1741 adaptive draft policy, against the reference model: it replays
// tests/data/spec_policy_golden.json (written by tools/spec_policy_ref.py --write-golden) and wants the same regime, drafter, n and theta
// for every vector, then times decide(). The direct checks are the cases of tests/spec_policy_ref_test.py plus the inputs the vectors
// do not reach (q1, x, d_ms, the tail resets). decide() must not allocate.
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Isrc tests/spec_policy_test.cpp -o /tmp/spec_policy_test && /tmp/spec_policy_test
//   /tmp/spec_policy_test [golden.json]      (default: data/spec_policy_golden.json next to this source file)
#include "mc_spec_policy.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <new>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

[[noreturn]] static void die(const std::string & why) {
    fprintf(stderr, "spec_policy_test: %s\n", why.c_str());
    exit(1);
}

// decide() must not allocate: every allocation of the program goes through this counter, and the test counts them around each decide()
// of the replay and over the timing loop. The replacements are kept out of line: inlined, g++ sees malloc() in one and free() in the
// other and reports them as a mismatched pair (-Wmismatched-new-delete, an error under -Werror).
static long g_allocations = 0;
#if defined(__GNUC__)
#define MC_SPEC_NOINLINE __attribute__((noinline))
#else
#define MC_SPEC_NOINLINE
#endif
MC_SPEC_NOINLINE void * operator new(size_t n) {
    g_allocations++;
    void * p = std::malloc(n ? n : 1);
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}
MC_SPEC_NOINLINE void operator delete(void * p) noexcept {
    std::free(p);
}
MC_SPEC_NOINLINE void operator delete(void * p, size_t) noexcept {
    std::free(p);
}

// ---- a tiny JSON reader for the golden file: objects, arrays, strings with escapes, numbers, true/false/null; anything else stops the test ----
struct Json {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ };
    Type type = NUL;
    bool boolean = false;
    double num = 0.0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;
};

struct JsonReader {
    const std::string & s;
    size_t i = 0;

    explicit JsonReader(const std::string & text) : s(text) {}

    [[noreturn]] void bad(const std::string & why) const {
        die("golden file at offset " + std::to_string(i) + ": " + why);
    }

    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) {
            ++i;
        }
    }

    char peek() {
        ws();
        if (i >= s.size()) {
            bad("the file ends early");
        }
        return s[i];
    }

    void expect(char c) {
        if (peek() != c) {
            bad(std::string("expected '") + c + "'");
        }
        ++i;
    }

    void digits() {
        const size_t start = i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            ++i;
        }
        if (i == start) {
            bad("expected a digit");
        }
    }

    double number() {
        const size_t start = i;
        if (s[i] == '-') {
            ++i;
        }
        digits();
        if (i < s.size() && s[i] == '.') {
            ++i;
            digits();
        }
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            ++i;
            if (i < s.size() && (s[i] == '+' || s[i] == '-')) {
                ++i;
            }
            digits();
        }
        return std::strtod(s.substr(start, i - start).c_str(), nullptr);      // "C" locale: '.' is the decimal point
    }

    unsigned hex4() {
        if (i + 4 > s.size()) {
            bad("a \\u escape is cut short");
        }
        unsigned v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s[i++];
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v |= (unsigned) (c - '0');
            } else if (c >= 'a' && c <= 'f') {
                v |= (unsigned) (c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                v |= (unsigned) (c - 'A' + 10);
            } else {
                bad("a \\u escape needs four hex digits");
            }
        }
        return v;
    }

    std::string string() {
        expect('"');
        std::string out;
        for (;;) {
            if (i >= s.size()) {
                bad("a string is not closed");
            }
            const unsigned char c = (unsigned char) s[i++];
            if (c == '"') {
                return out;
            }
            if (c < 0x20) {
                bad("a control character in a string");
            }
            if (c != '\\') {
                out.push_back((char) c);
                continue;
            }
            if (i >= s.size()) {
                bad("an escape is not finished");
            }
            const char e = s[i++];
            switch (e) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    unsigned cp = hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                        i += 2;
                        const unsigned lo = hex4();
                        if (lo < 0xDC00 || lo > 0xDFFF) {
                            bad("a broken surrogate pair");
                        }
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (cp >= 0xD800 && cp <= 0xDFFF) {
                        bad("a lone surrogate");
                    }
                    if (cp < 0x80) {
                        out.push_back((char) cp);
                    } else if (cp < 0x800) {
                        out.push_back((char) (0xC0 | (cp >> 6)));
                        out.push_back((char) (0x80 | (cp & 0x3F)));
                    } else if (cp < 0x10000) {
                        out.push_back((char) (0xE0 | (cp >> 12)));
                        out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back((char) (0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back((char) (0xF0 | (cp >> 18)));
                        out.push_back((char) (0x80 | ((cp >> 12) & 0x3F)));
                        out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back((char) (0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default:
                    bad("unknown escape");
            }
        }
    }

    Json value() {
        const char c = peek();
        Json j;
        if (c == '{') {
            j.type = Json::OBJ;
            expect('{');
            if (peek() != '}') {
                for (;;) {
                    std::string key = string();
                    expect(':');
                    j.obj.emplace_back(std::move(key), value());
                    if (peek() != ',') {
                        break;
                    }
                    ++i;
                }
            }
            expect('}');
        } else if (c == '[') {
            j.type = Json::ARR;
            expect('[');
            if (peek() != ']') {
                for (;;) {
                    j.arr.push_back(value());
                    if (peek() != ',') {
                        break;
                    }
                    ++i;
                }
            }
            expect(']');
        } else if (c == '"') {
            j.type = Json::STR;
            j.str = string();
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            j.type = Json::NUM;
            j.num = number();
        } else if (s.compare(i, 4, "true") == 0) {
            j.type = Json::BOOL;
            j.boolean = true;
            i += 4;
        } else if (s.compare(i, 5, "false") == 0) {
            j.type = Json::BOOL;
            j.boolean = false;
            i += 5;
        } else if (s.compare(i, 4, "null") == 0) {
            j.type = Json::NUL;
            i += 4;
        } else {
            bad("unexpected character");
        }
        return j;
    }
};

static const Json & field(const Json & obj, const char * key) {
    if (obj.type != Json::OBJ) {
        die(std::string("'") + key + "' was looked up in something that is not an object");
    }
    for (const auto & kv : obj.obj) {
        if (kv.first == key) {
            return kv.second;
        }
    }
    die(std::string("missing key '") + key + "'");
}

static int int_field(const Json & obj, const char * key) {
    const Json & j = field(obj, key);
    if (j.type != Json::NUM || j.num != std::floor(j.num) || std::fabs(j.num) > 1e6) {
        die(std::string("'") + key + "' is not a whole number");
    }
    return (int) j.num;
}

static double num_field(const Json & obj, const char * key) {
    const Json & j = field(obj, key);
    if (j.type != Json::NUM) {
        die(std::string("'") + key + "' is not a number");
    }
    return j.num;
}

static const std::string & str_field(const Json & obj, const char * key) {
    const Json & j = field(obj, key);
    if (j.type != Json::STR) {
        die(std::string("'") + key + "' is not a string");
    }
    return j.str;
}

static bool opt_num(const Json & obj, const char * key, double & out) {
    const Json & j = field(obj, key);
    if (j.type == Json::NUL) {
        return false;
    }
    if (j.type != Json::NUM) {
        die(std::string("'") + key + "' is neither a number nor null");
    }
    out = j.num;
    return true;
}

// ---- the vectors ----
struct Vector {
    int step = 0;
    std::string text;
    std::string regime;
    int ngram_len = 0, ngram_match = 0;
    bool have_q1 = false, have_g = false;
    double q1 = 0.0, g = 0.0;
    int drafter = 0, n = 0, k = 0;
    double t_ms = 0.0;
    bool have_theta = false;
    double theta[3] = { 0.0, 0.0, 0.0 };
};

static Vector load_vector(const Json & v) {
    Vector out;
    out.step        = int_field(v, "step");
    out.text        = str_field(v, "text");
    out.regime      = str_field(v, "regime");
    out.ngram_len   = int_field(v, "ngram_len");
    out.ngram_match = int_field(v, "ngram_match");
    out.have_q1     = opt_num(v, "q1", out.q1);
    out.have_g      = opt_num(v, "g", out.g);
    out.drafter     = int_field(v, "drafter");
    out.n           = int_field(v, "n");
    out.k           = int_field(v, "k");
    out.t_ms        = num_field(v, "t_ms");
    const Json & th = field(v, "theta");
    if (th.type == Json::ARR && th.arr.size() == 3) {
        for (int i = 0; i < 3; ++i) {
            if (th.arr[(size_t) i].type != Json::NUM) {
                die("theta holds something that is not a number");
            }
            out.theta[i] = th.arr[(size_t) i].num;
        }
        out.have_theta = true;
    } else if (th.type != Json::NUL) {
        die("theta is neither null nor three numbers");
    }
    return out;
}

static const char * regime_name(int r) {
    switch (r) {
        case mcspec::PROSE: return "prose";
        case mcspec::THINK: return "think";
        case mcspec::CODE:  return "code";
        default:            return "tool";
    }
}

static int regime_id(const std::string & name) {
    for (int r = 0; r < mcspec::N_REGIMES; ++r) {
        if (name == regime_name(r)) {
            return r;
        }
    }
    return -1;
}

static void fail_vector(int step, const char * what) {
    fprintf(stderr, "FAIL vector %d: %s\n", step, what);
    fails++;
}

static void replay(const std::vector<Vector> & vecs, const Json & params) {
    const Json & have_mtp = field(params, "have_mtp");
    if (have_mtp.type != Json::BOOL) {
        die("'have_mtp' is not true or false");
    }
    mcspec::Policy pol(int_field(params, "n_max"), int_field(params, "n_max_mtp"), int_field(params, "n_rs_seq"), have_mtp.boolean);
    int drafter_used[3] = { 0, 0, 0 };
    int regime_used[mcspec::N_REGIMES] = {};
    long decide_allocations = 0;
    for (size_t i = 0; i < vecs.size(); ++i) {
        const Vector & v = vecs[i];
        char msg[200];
        if (v.step != (int) i) {
            snprintf(msg, sizeof msg, "is stored as step %d", v.step);
            fail_vector((int) i, msg);
        }
        const int want = regime_id(v.regime);
        if (want < 0) {
            die("vector " + std::to_string(v.step) + ": unknown regime '" + v.regime + "'");
        }
        const int r = pol.regime.feed(v.text);
        if (r != want) {
            snprintf(msg, sizeof msg, "regime %s, the reference says %s", regime_name(r), v.regime.c_str());
            fail_vector(v.step, msg);
        }
        const long allocations_before = g_allocations;
        const mcspec::Decision d = pol.decide(v.ngram_len, v.ngram_match, v.have_q1 ? (float) v.q1 : -1.0f, v.have_g ? (float) v.g : -1.0f);
        decide_allocations += g_allocations - allocations_before;
        if (d.drafter != v.drafter || d.n != v.n) {
            snprintf(msg, sizeof msg, "decision (drafter %d, n %d), the reference says (drafter %d, n %d)", d.drafter, d.n, v.drafter, v.n);
            fail_vector(v.step, msg);
        }
        if (pol.cost.ready() != v.have_theta) {
            snprintf(msg, sizeof msg, "cost model %s, the reference %s theta", pol.cost.ready() ? "is ready" : "is not ready",
                     v.have_theta ? "has" : "has no");
            fail_vector(v.step, msg);
        } else if (v.have_theta) {
            for (int j = 0; j < 3; ++j) {
                if (!(std::fabs(pol.cost.theta[j] - v.theta[j]) <= 1e-6)) {
                    snprintf(msg, sizeof msg, "theta[%d] %.9f, the reference says %.9f", j, pol.cost.theta[j], v.theta[j]);
                    fail_vector(v.step, msg);
                }
            }
        }
        if (v.drafter >= 0 && v.drafter <= 2) {
            drafter_used[v.drafter]++;
        }
        regime_used[want]++;
        // the reference's own step after the decision: x from the plan, and the drafting time of the drafter it picked
        pol.observe(v.drafter, v.n, v.k, v.t_ms, v.ngram_match, -1, v.drafter == mcspec::MTP ? 0.5 * v.n : 0.01 * v.n);
    }
    printf("spec_policy_test: %zu vectors replayed; decisions none %d, n-gram %d, MTP %d; regimes prose %d, think %d, code %d, tool %d\n",
           vecs.size(), drafter_used[0], drafter_used[1], drafter_used[2],
           regime_used[mcspec::PROSE], regime_used[mcspec::THINK], regime_used[mcspec::CODE], regime_used[mcspec::TOOL]);
    // the vectors have to reach every branch they are meant to check (as in tests/spec_policy_ref_test.py)
    CHECK(drafter_used[mcspec::NONE] > 0 && drafter_used[mcspec::NGRAM] > 0 && drafter_used[mcspec::MTP] > 0);
    for (int r = 0; r < mcspec::N_REGIMES; ++r) {
        CHECK(regime_used[r] > 0);
    }
    CHECK(decide_allocations == 0);                        // not one decide() of the replay allocated
}

// ---- direct checks of the port: the cases of tests/spec_policy_ref_test.py, and the inputs the vectors do not reach ----
static mcspec::Policy warm(int n_max = 16, int n_max_mtp = 2, int n_rs_seq = 0, bool have_mtp = true) {
    mcspec::Policy p(n_max, n_max_mtp, n_rs_seq, have_mtp);
    p.observe(mcspec::NONE, 0, 0, 50.0);
    return p;
}

static std::vector<int> regimes_of(std::initializer_list<const char *> chunks) {
    mcspec::Regime r;
    std::vector<int> out;
    for (const char * c : chunks) {
        out.push_back(r.feed(std::string(c)));
    }
    return out;
}

static void direct_checks() {
    {   // CostModel: starts only from a plain step
        mcspec::CostModel c;
        CHECK(!c.observe(4, 1, 80.0) && !c.ready());
        CHECK(c.observe(0, 0, 40.0) && c.ready());
        CHECK(c.theta[0] == 40.0 && c.theta[1] == 5.0 && c.theta[2] == 10.0);
    }
    {   // a step over 4x the prediction is skipped
        mcspec::CostModel c;
        c.observe(0, 0, 50.0);
        const double before[3] = { c.theta[0], c.theta[1], c.theta[2] };
        CHECK(!c.observe(0, 0, 50.0 * 5));                                   // a prompt chunk or first-use shape
        CHECK(c.theta[0] == before[0] && c.theta[1] == before[1] && c.theta[2] == before[2]);
        CHECK(c.observe(0, 0, 50.0 * 4));                                     // exactly 4x is not over it
    }
    {   // never negative
        mcspec::CostModel c;
        c.observe(0, 0, 50.0);
        for (int i = 0; i < 50; ++i) {
            c.observe(8, 1, 51.0);                                            // drafting looks free: b and c must not go below 0
        }
        CHECK(c.theta[1] >= 0.0 && c.theta[2] >= 0.0);
        mcspec::CostModel tiny;
        tiny.observe(0, 0, 0.002);
        CHECK(tiny.observe(0, 0, 1e-6) && tiny.theta[0] == 1e-3);             // and a plain step never under 1e-3 ms
        mcspec::CostModel fast;
        fast.observe(0, 0, 50.0);
        CHECK(fast.observe(0, 1, 37.0) && fast.theta[2] == 0.0);              // a checkpoint step faster than the plain one: c stops at 0
    }
    {   // a draft longer than N_POS updates the first N_POS positions only
        mcspec::Policy p = warm();
        const double * b0 = p.acc.get(mcspec::NGRAM, mcspec::PROSE, 0);
        const double * b1 = p.acc.get(mcspec::NGRAM, mcspec::PROSE, 1);
        const double before = b0[15];
        p.observe(mcspec::NGRAM, 20, 20, 60.0, 1);                             // match length 1: bucket 0
        CHECK(b0[15] > before);                                                // position 16 was accepted: its estimate moved up
        CHECK(b1[0] == 0.6);                                                   // the next bucket is untouched
    }
    {   // Regime
        using V = std::vector<int>;
        CHECK(regimes_of({ "a", "<think>", "x", "</think>", "b" }) == (V{ mcspec::PROSE, mcspec::THINK, mcspec::THINK, mcspec::PROSE, mcspec::PROSE }));
        CHECK(regimes_of({ "<thi", "nk>", "y", "</th", "ink>" }) == (V{ mcspec::PROSE, mcspec::THINK, mcspec::THINK, mcspec::THINK, mcspec::PROSE }));
        CHECK(regimes_of({ "see\n", "```py\n", "x = {1}\n", "```", "\nok" }) == (V{ mcspec::PROSE, mcspec::CODE, mcspec::CODE, mcspec::PROSE, mcspec::PROSE }));
        CHECK(regimes_of({ "\n", "{\"a\": [1, ", "2]", "}", " done" }) == (V{ mcspec::PROSE, mcspec::CODE, mcspec::CODE, mcspec::PROSE, mcspec::PROSE }));
        CHECK(regimes_of({ "set {x}" }) == (V{ mcspec::PROSE }));
        CHECK(regimes_of({ "set {x" }) == (V{ mcspec::PROSE }));                    // a bracket that is not at a line start
        CHECK(regimes_of({ " \t{x" }) == (V{ mcspec::CODE }));                     // blanks in front of it keep it a line start
        CHECK(regimes_of({ "````" }) == (V{ mcspec::CODE }));                       // the tail is cleared when the fence opens ...
        CHECK(regimes_of({ "```````" }) == (V{ mcspec::PROSE }));                   // ... and when it closes
        CHECK(regimes_of({ "<tool_call>", "{\"name\": \"f\", \"arguments\": {\"a\": 1}}" }) == (V{ mcspec::TOOL, mcspec::PROSE }));
        CHECK(regimes_of({ "<tool_call>", "\nf(x)\n", "</tool_call>" }) == (V{ mcspec::TOOL, mcspec::TOOL, mcspec::PROSE }));
        const char nul_then_tag[] = { '\0', '<', 't', 'h', 'i', 'n', 'k', '>' };
        mcspec::Regime r;
        CHECK(r.feed(std::string(nul_then_tag, sizeof nul_then_tag)) == mcspec::THINK);   // the whole text counts, also past a NUL
    }
    {   // nothing before the first plain step
        const mcspec::Decision d = mcspec::Policy().decide(8, 6);
        CHECK(d.drafter == mcspec::NONE && d.n == 0);
    }
    {   // gate on an unsure target: a negative g is "unknown" (no gate), 0 is a confidence like any other
        const mcspec::Policy p = warm();
        const mcspec::Decision a = p.decide(8, 6, 0.9f, (float) (mcspec::G_MIN / 2));
        CHECK(a.drafter == mcspec::NONE && a.n == 0);
        CHECK(p.decide(8, 6, 0.9f, 0.0f).drafter == mcspec::NONE);
        CHECK(p.decide(8, 6, 0.9f, 0.99f).drafter != mcspec::NONE);
        CHECK(p.decide(8, 6, 0.9f, -1.0f).drafter != mcspec::NONE);
    }
    {   // the MTP head's confidence in its own first pick caps the acceptance estimate (negative is "unknown")
        const mcspec::Policy p = warm();
        const mcspec::Decision sure = p.decide(0, 0, 1.0f);
        CHECK(sure.drafter == mcspec::MTP && sure.n == 2);
        const mcspec::Decision unsure = p.decide(0, 0, 0.0f);
        CHECK(unsure.drafter == mcspec::NONE && unsure.n == 0);
        const mcspec::Decision unknown = p.decide(0, 0, -1.0f);
        CHECK(unknown.drafter == mcspec::MTP && unknown.n == 2);
    }
    {   // a long match prefers the n-gram
        const mcspec::Decision d = warm(16, 2, 0, true).decide(12, 9, 0.6f);
        CHECK(d.drafter == mcspec::NGRAM && d.n > 1);
    }
    {   // bounds
        const mcspec::Policy p = warm(4, 2, 0, true);
        for (int ng_len = 0; ng_len < 20; ++ng_len) {
            const mcspec::Decision d = p.decide(ng_len, 9);
            CHECK(d.n <= 4);
            if (d.drafter == mcspec::NGRAM) {
                CHECK(d.n <= ng_len);
            }
            if (d.drafter == mcspec::MTP) {
                CHECK(d.n <= 2);
            }
        }
    }
    {   // no MTP falls back to none
        const mcspec::Decision d = warm(16, 2, 0, false).decide(0, 0);
        CHECK(d.drafter == mcspec::NONE && d.n == 0);
    }
    {   // shrink on reject: the cap holds for exactly 4 decisions, then the drafter is free again
        mcspec::Policy p = warm(16, 2, 0, true);
        const mcspec::Decision d = p.decide(12, 9);
        CHECK(d.drafter == mcspec::NGRAM);
        p.observe(d.drafter, d.n, 2, 50.0 + 6 * d.n, 9);
        for (int i = 0; i < 4; ++i) {                                               // the 4 steps of SHRINK_STEPS
            CHECK(p.decide(12, 9).n <= 2);
            p.observe(mcspec::NONE, 0, 0, 50.0);
        }
        CHECK(p.decide(12, 9).n > 2);
    }
    {   // the drafting time per token: an average with weight 1/8 of each step's d_ms / n
        mcspec::Policy p = warm();
        p.observe(mcspec::MTP, 2, 2, 60.0, 0, -1, 1.0);                             // 0.5 ms per drafted token, d starts at 0
        CHECK(p.d[mcspec::MTP - 1] == 0.0625);
        p.observe(mcspec::MTP, 2, 2, 60.0, 0, -1, 2.0);                             // 1.0 ms per drafted token
        CHECK(p.d[mcspec::MTP - 1] == 0.1796875);
        p.observe(mcspec::NGRAM, 4, 4, 60.0, 9, -1, 0.5);                           // 0.125 ms per drafted token
        CHECK(p.d[mcspec::NGRAM - 1] == 0.015625);
        p.observe(mcspec::MTP, 2, 2, 60.0);                                         // no time given: d stays
        CHECK(p.d[mcspec::MTP - 1] == 0.1796875);
    }
    {   // a drafter that costs more time than it saves is not used
        mcspec::Policy p = warm();
        CHECK(p.decide(0, 0, 0.9f).drafter == mcspec::MTP);
        p.d[mcspec::MTP - 1] = 1e6;
        CHECK(p.decide(0, 0, 0.9f).drafter == mcspec::NONE);
        CHECK(p.decide(8, 6, 0.9f).drafter == mcspec::NGRAM);
        p.d[mcspec::NGRAM - 1] = 1e6;
        const mcspec::Decision off = p.decide(8, 6, 0.9f);
        CHECK(off.drafter == mcspec::NONE && off.n == 0);
        mcspec::Policy q = warm();
        q.d[mcspec::MTP - 1] = 25.0;                                          // rate(1) = 1.7 / 93.75: above 1 / (a + c), under 1 / a
        const mcspec::Decision under = q.decide(0, 0, 0.9f);                  // the bar is the plain step 1 / a, not the checkpointed one
        CHECK(under.drafter == mcspec::NONE && under.n == 0);
    }
    {   // observe() takes the checkpoint flag as given (x = 0 or 1), or works it out from n when it is negative
        mcspec::Policy a = warm(), b = warm(), c = warm();
        a.observe(mcspec::NGRAM, 4, 4, 100.0, 9, 0);
        b.observe(mcspec::NGRAM, 4, 4, 100.0, 9, 1);
        c.observe(mcspec::NGRAM, 4, 4, 100.0, 9);
        CHECK(a.cost.theta[2] == 12.5 && a.cost.theta[2] != b.cost.theta[2]);       // x = 0 leaves c alone
        CHECK(c.cost.theta[2] == b.cost.theta[2]);                                 // n_rs_seq = 0: n = 4 takes a checkpoint
    }
    {   // a bad n-gram learns to stop
        mcspec::Policy p = warm(16, 2, 0, false);
        for (int i = 0; i < 200; ++i) {
            const mcspec::Decision d = p.decide(8, 1);
            if (d.drafter == mcspec::NONE) {
                p.observe(mcspec::NONE, 0, 0, 50.0);
            } else {
                p.observe(d.drafter, d.n, 0, 50.0 + 6 * d.n + 25.0, 1);
            }
        }
        const mcspec::Decision d = p.decide(8, 1);
        CHECK(d.drafter == mcspec::NONE && d.n == 0);
    }
}

// ---- decide() cost: 100000 calls, the mean must stay under 5 us, and nothing may be allocated ----
static void time_decide() {
    mcspec::Policy pol;                                    // the defaults: n_max 16, n_max_mtp 2, nothing shrunk
    pol.observe(mcspec::NONE, 0, 0, 50.0);
    const int calls = 100000;
    long long sum = 0;
    const long allocations_before = g_allocations;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < calls; ++i) {
        // the heaviest input (a full n-gram candidate and MTP); 16 and 15 alternate so the call is not loop-invariant
        sum += pol.decide(16 - (i & 1), 9, 0.9f, 0.9f).n;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const long allocations = g_allocations - allocations_before;
    const double mean_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / calls;
    printf("spec_policy_test: decide() %.3f us mean over %d calls (limit 5 us), %ld allocation(s), checksum %lld\n", mean_us, calls, allocations, sum);
    if (!(mean_us <= 5.0)) {
        fprintf(stderr, "FAIL: decide() takes %.3f us on average, over the 5 us budget\n", mean_us);
        fails++;
    }
    CHECK(allocations == 0);
}

static std::string default_path() {
    const std::string self = __FILE__;                     // as the compiler was given it: tests/spec_policy_test.cpp from the repo root
    const size_t slash = self.find_last_of('/');
    return (slash == std::string::npos ? std::string() : self.substr(0, slash + 1)) + "data/spec_policy_golden.json";
}

int main(int argc, char ** argv) {
    const std::string path = argc > 1 ? argv[1] : default_path();
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        die("cannot open " + path);
    }
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();

    JsonReader rd(text);
    const Json root = rd.value();
    rd.ws();
    if (rd.i != text.size()) {
        rd.bad("text after the top-level value");
    }
    const Json & vectors = field(root, "vectors");
    if (vectors.type != Json::ARR || vectors.arr.empty()) {
        die("'vectors' is not a non-empty array");
    }
    std::vector<Vector> vecs;
    for (const Json & v : vectors.arr) {
        vecs.push_back(load_vector(v));
    }

    replay(vecs, field(root, "params"));
    direct_checks();
    time_decide();

    if (fails) {
        fprintf(stderr, "spec_policy_test: %d failure(s)\n", fails);
        return 1;
    }
    printf("spec_policy_test: all checks passed\n");
    return 0;
}
