#!/bin/bash
# AGENTS-602 (patch 0117): llama-server prints one line per request with the prompt tokens reused, read again and the likely reason.
# Takes server-reuse-why.h out of the patch, compiles a small driver against it with g++ (no llama.cpp, no model) and checks each reason;
# then checks in the patch that each place that drops a slot's cache names why, and that the line is printed where n_past is final.
#   bash tests/reuse_why_test.sh
set -e
HERE="$(cd "$(dirname "$0")/.." && pwd)"
P="$HERE/patches/llama.cpp/0117-server-reuse-why.patch"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL: $*"; exit 1; }
[ -f "$P" ] || fail "0117 patch missing"
command -v g++ >/dev/null || fail "g++ is needed (the C++ part of the quick tests needs it too)"

# the new header, as the patch writes it
awk '/^\+\+\+ b\/tools\/server\/server-reuse-why.h/{on=1; next} on && /^diff --git/{exit} on && /^@@/{next} on {print substr($0, 2)}' "$P" > "$T/server-reuse-why.h"
grep -q "server_reuse_why_line" "$T/server-reuse-why.h" || fail "could not take server-reuse-why.h out of the patch"

cat > "$T/t.cpp" <<'EOF'
#include "server-reuse-why.h"
#include <cstdio>
#include <cstring>
static int fails = 0;
// N4: the level and the reason text agree for every case checked below: debug only for the two routine reasons
// with no cap, shift or checkpoint clause after them (the restored-from-cache note aside), info for every other line
static bool ends_with(const std::string & s, const char * t) { const size_t n = strlen(t); return s.size() >= n && s.compare(s.size() - n, n, t) == 0; }
static void same_level(const server_reuse_why_in & r) {
    std::string s = server_reuse_why_line(r);
    const char * note = "; the slot's prompt was restored from the prompt cache";
    if (ends_with(s, note)) s.resize(s.size() - strlen(note));
    const bool want = ends_with(s, "likely reason: new tokens at the end only")
                   || ends_with(s, "likely reason: the whole prompt is cached; its last token is evaluated again for the logits");
    if (server_reuse_why_routine(r) != want) { printf("  FAIL level and text disagree: %s\n", s.c_str()); fails++; }
}
static void has(const server_reuse_why_in & r, const char * want, const char * what) {
    same_level(r);
    const std::string s = server_reuse_why_line(r);
    const bool ok = strstr(s.c_str(), want) != nullptr;
    printf("  %s %s\n      %s\n", ok ? "ok  " : "FAIL", what, s.c_str());
    if (!ok) fails++;
}
static void level(const server_reuse_why_in & r, bool routine, const char * what) {
    same_level(r);
    const bool ok = server_reuse_why_routine(r) == routine;
    printf("  %s %s: %s\n", ok ? "ok  " : "FAIL", what, routine ? "debug (routine)" : "info (read again)");
    if (!ok) fails++;
}
static void hasnt(const server_reuse_why_in & r, const char * bad, const char * what) {
    same_level(r);
    const std::string s = server_reuse_why_line(r);
    const bool ok = strstr(s.c_str(), bad) == nullptr;
    printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) fails++;
}
int main() {
    server_reuse_why_in r;
    // a new agent turn: the old prompt is a prefix, only the new text is read
    r = {}; r.n_prompt = 60500; r.n_cached = 60000; r.n_lcp = 60000; r.n_prefix = 60000; r.n_past = 60000; r.used_before = true;
    has(r, "prompt reuse: 60000 of 60500 tokens reused, 500 read again; likely reason: new tokens at the end only", "append: numbers and 'new tokens at the end only'");
    hasnt(r, "checkpoint", "append: no checkpoint text");
    // the whole prompt cached: one token is always read again, not a checkpoint loss
    r = {}; r.n_prompt = 1000; r.n_cached = 1000; r.n_lcp = 1000; r.n_prefix = 1000; r.n_past = 999; r.used_before = true;
    hasnt(r, "checkpoint", "same prompt again: the one token read again is not called a checkpoint loss");
    // the same prompt again is not "new tokens at the end"
    has(r, "999 of 1000 tokens reused, 1 read again; likely reason: the whole prompt is cached; its last token is evaluated again for the logits", "same prompt again: whole prompt cached");
    hasnt(r, "new tokens at the end", "same prompt again: not called new tokens");
    // a shorter prompt that is all in the cache (a regenerate): also the whole prompt is cached, not 'differs'
    r = {}; r.n_prompt = 900; r.n_cached = 1000; r.n_lcp = 900; r.n_prefix = 900; r.n_past = 899; r.used_before = true;
    has(r, "the whole prompt is cached", "shorter prompt inside the cache: whole prompt cached");
    hasnt(r, "differs", "shorter prompt inside the cache: not called a difference");
    // a cap below the first differing token is named
    r = {}; r.n_prompt = 5000; r.n_cached = 4000; r.n_lcp = 4000; r.n_cap = 1200; r.cap = "a child request starts from the prefix it shares with its parent";
    r.n_prefix = 1200; r.n_past = 1200; r.used_before = true;
    has(r, "1200 of 5000 tokens reused", "cap: numbers");
    has(r, "; reuse stops at token 1200: a child request starts from the prefix it shares with its parent", "cap: named with its position");
    has(r, "likely reason: the cached prompt matches the new one up to token 4000; reuse stops", "cap with the whole cache matching: not called new tokens at the end");
    r.cap = nullptr; r.n_cap = 4000; r.n_prefix = 4000; r.n_past = 4000;
    hasnt(r, "reuse stops", "no cap: no cap text");
    // chunks shifted past the first difference are named
    r = {}; r.n_prompt = 8000; r.n_cached = 7000; r.n_lcp = 4000; r.n_cap = 4000; r.n_shift = 1500; r.n_prefix = 5500; r.n_past = 5500; r.used_before = true;
    has(r, "5500 of 8000 tokens reused, 2500 read again; likely reason: the prompt differs from the cached one at token 4000 (of 7000 cached); 1500 more tokens reused by shifting cached chunks (--cache-reuse)", "chunk shift: differs, then the shifted tokens");
    // an edit in the middle: the first differing token
    r = {}; r.n_prompt = 64000; r.n_cached = 63000; r.n_lcp = 41234; r.n_prefix = 41234; r.n_past = 41234; r.used_before = true;
    has(r, "likely reason: the prompt differs from the cached one at token 41234 (of 63000 cached)", "edit in the middle: the first differing position");
    hasnt(r, "another conversation", "edit past the middle: not called another conversation");
    // a header line changed near the start (or another conversation was on the slot)
    r = {}; r.n_prompt = 64000; r.n_cached = 63000; r.n_lcp = 12; r.n_prefix = 12; r.n_past = 12; r.used_before = true;
    has(r, "at token 12 (of 63000 cached): an edit near the start, or the slot held another conversation", "change near the start");
    // the hint is for the first quarter only: an edit at 49 % of the cache (seen live on Qwen3.5-0.8B, 1315 of 2695) is not "near the start"
    r = {}; r.n_prompt = 2681; r.n_cached = 2695; r.n_lcp = 1315; r.n_prefix = 1315; r.n_past = 1315; r.used_before = true;
    hasnt(r, "near the start", "edit at 49 % of the cache: no 'near the start' hint");
    r.n_lcp = 600; r.n_prefix = 600; r.n_past = 600;
    has(r, "at token 600 (of 2695 cached): an edit near the start", "edit at 22 % of the cache: the hint");
    // the server was started again: nothing on the slot yet
    r = {}; r.n_prompt = 50000; r.n_past = 0;
    has(r, "0 of 50000 tokens reused, 50000 read again; likely reason: nothing cached on this slot yet (first request on it since the server started)", "restart / first request");
    // the slot was evicted to make room
    r = {}; r.n_prompt = 50000; r.n_past = 0; r.used_before = true; r.cleared = "evicted: the KV cache ran out of room for another request";
    has(r, "likely reason: the slot's cache was dropped before this request (evicted: the KV cache ran out of room for another request)", "evicted slot");
    // used before, emptied with no recorded reason
    r = {}; r.n_prompt = 100; r.n_past = 0; r.used_before = true;
    has(r, "likely reason: the slot held no tokens", "empty slot used before, no reason recorded");
    // no checkpoint near the change (SWA / hybrid / recurrent memory)
    r = {}; r.n_prompt = 64000; r.n_cached = 63000; r.n_lcp = 62000; r.n_prefix = 62000; r.n_past = 0; r.used_before = true;
    has(r, "at token 62000 (of 63000 cached); no context checkpoint at or before token 62000", "no checkpoint at the prefix");
    // an older checkpoint was used
    r = {}; r.n_prompt = 64000; r.n_cached = 63000; r.n_lcp = 62000; r.n_prefix = 62000; r.n_past = 54000; r.used_before = true;
    has(r, "54000 of 64000 tokens reused, 10000 read again", "older checkpoint: numbers");
    has(r, "went back to the context checkpoint at token 54000, the memory (SWA, hybrid or recurrent) cannot reuse up to token 62000", "older checkpoint: positions");
    // a checkpoint from a slot file did not load
    r = {}; r.n_prompt = 64000; r.n_cached = 63000; r.n_lcp = 62000; r.n_prefix = 62000; r.n_past = 0; r.used_before = true; r.ckpt_failed = true;
    has(r, "a checkpoint restored from a slot file did not load", "checkpoint load failure");
    // restored from the prompt cache
    r = {}; r.n_prompt = 30000; r.n_cached = 29000; r.n_lcp = 29000; r.n_prefix = 29000; r.n_past = 29000; r.used_before = true; r.from_cache = true;
    has(r, "new tokens at the end only; the slot's prompt was restored from the prompt cache", "restored from the prompt cache");
    // caching off for the request
    r = {}; r.n_prompt = 800; r.n_cached = 800; r.n_past = 0; r.used_before = true; r.cache_off = "cache_prompt is false";
    has(r, "likely reason: no cache reuse for this request (cache_prompt is false)", "cache_prompt false");
    hasnt(r, "checkpoint", "cache off: no checkpoint text");
    // a very long reason still ends inside the buffers (no overflow, the line is cut)
    std::string longw(1000, 'x');
    r = {}; r.n_prompt = 1; r.used_before = true; r.cleared = longw.c_str();
    has(r, "likely reason: the slot's cache was dropped before this request (xxx", "a long reason is cut, not overflowed");
    // the log level (Codex #18): a routine reuse goes to debug, a read-again to info
    r = {}; r.n_prompt = 60500; r.n_cached = 60000; r.n_lcp = 60000; r.n_prefix = 60000; r.n_past = 60000; r.used_before = true;
    level(r, true, "append");
    r.from_cache = true; level(r, true, "append restored from the prompt cache");
    r = {}; r.n_prompt = 1000; r.n_cached = 1000; r.n_lcp = 1000; r.n_prefix = 1000; r.n_past = 999; r.used_before = true;
    level(r, true, "same prompt again (one token for the logits)");
    r = {}; r.n_prompt = 900; r.n_cached = 1000; r.n_lcp = 900; r.n_prefix = 900; r.n_past = 899; r.used_before = true;
    level(r, true, "shorter prompt inside the cache");
    r = {}; r.n_prompt = 64000; r.n_cached = 63000; r.n_lcp = 41234; r.n_prefix = 41234; r.n_past = 41234; r.used_before = true;
    level(r, false, "differs inside the cache");
    r = {}; r.n_prompt = 50000; level(r, false, "first request on the slot");
    r.used_before = true; r.cleared = "evicted: the KV cache ran out of room for another request"; level(r, false, "evicted slot");
    r = {}; r.n_prompt = 800; r.n_cached = 800; r.n_lcp = 800; r.cache_off = "cache_prompt is false"; level(r, false, "cache off");
    r = {}; r.n_prompt = 5000; r.n_cached = 4000; r.n_lcp = 4000; r.n_cap = 1200; r.cap = "a child request starts from the prefix it shares with its parent";
    r.n_prefix = 1200; r.n_past = 1200; level(r, false, "a cap below the cache");
    r = {}; r.n_prompt = 2690; r.n_cached = 2680; r.n_lcp = 2680; r.n_prefix = 2680; r.n_past = 2673; r.used_before = true;
    level(r, false, "append that went back to an older checkpoint");
    r.n_past = 0; r.ckpt_failed = true; level(r, false, "checkpoint load failure");
    printf(fails ? "FAIL: %d case(s)\n" : "all reasons ok\n", fails);
    return fails ? 1 : 0;
}
EOF
g++ -std=c++17 -Wall -Wextra -Werror -Wno-format-truncation -I"$T" "$T/t.cpp" -o "$T/t" || fail "the header does not compile on its own"
"$T/t" || fail "a reason line is wrong (see above)"

# the off switch: LLAMA_REUSE_WHY=0, anything else (or unset) on
grep -q '^+.*getenv("LLAMA_REUSE_WHY"); return !(v && v\[0\] == '"'"'0'"'"');' "$P" || fail "0117: LLAMA_REUSE_WHY=0 is the off switch, on otherwise"
# the line is printed once n_past is final (after the last-token step), before the cache is cut to it
# (in the source the stats line comes after the last-token step and before keep_first(n_past))
awk '/^ *slot.stats.n_prompt_cached    = n_past;/{a=NR} /^\+ *if \(server_reuse_why_on\(\)\) \{/{b=NR} END{exit !(a && b && a < b && b - a < 6)}' "$P" \
  || fail "0117: the line must come right after slot.stats.n_prompt_cached = n_past (n_past final)"
# one line per request: routine at debug, a read-again at info (Codex #18)
awk '/^\+ *if \(server_reuse_why_routine\(reuse_why\)\) \{/{a=NR} /^\+ *SLT_DBG\(slot, "%s\\n", server_reuse_why_line\(reuse_why\).c_str\(\)\);/{b=NR} /^\+ *SLT_INF\(slot, "%s\\n", server_reuse_why_line\(reuse_why\).c_str\(\)\);/{c=NR} END{exit !(a && b == a + 1 && c == b + 2)}' "$P" \
  || fail "0117: a routine reuse logs at debug, a read-again at info"
# with the line off, no extra prefix scans (Codex #12): both scans in the prompt-cache update are gated by the switch
grep -q '^+ *const int  n_lcp_slot   = reuse_why_on ? (int) slot.prompt.tokens.get_common_prefix(task.tokens) : 0;' "$P" || fail "0117: the scan before the restore runs only while the line is on"
grep -q '^+ *if (reuse_why_on && slot.prompt.n_tokens() > 0 && (int) slot.prompt.tokens.get_common_prefix(task.tokens) > n_lcp_slot) {' "$P" || fail "0117: the scan after the restore runs only while the line is on"
[ "$(grep -c '^+.*get_common_prefix' "$P")" = 2 ] || fail "0117: the patch adds exactly the two gated prefix scans"
grep -q '^+ *reuse_why.n_lcp = n_past;' "$P" || fail "0117: the first differing position is taken right after get_common_prefix"
grep -q '^+ *reuse_why.ckpt_failed = true;' "$P" || fail "0117: a failed checkpoint load is recorded"
grep -q '^+ *reuse_why.n_cap = n_past;' "$P" || fail "0117: n_past after the child, decision and aLoRA caps is recorded"
[ "$(grep -c '^+ *reuse_why.cap = "' "$P")" = 3 ] || fail "0117: each of the three caps names itself"
# a cap is named only when its own min lowered n_past (two caps: the binding one, not the last one checked)
[ "$(grep -cE '^\+ *if \(n_past < np_(shared|dec|alora)\) \{' "$P")" = 3 ] || fail "0117: each cap is named only when it lowered n_past"
grep -q '^+ *reuse_why.n_shift = n_past - reuse_why.n_cap;' "$P" || fail "0117: tokens reused by chunk shifting are recorded"
# every place that drops a slot's cache names why (stock: prompt_clear() with no reason)
grep -q '^+    void prompt_clear(const char \* why = "cleared") {' "$P" || fail "0117: prompt_clear takes the reason"
for w in "evicted: the KV cache ran out of room" "idle slot moved to the prompt cache" "restoring this conversation from the prompt cache failed" \
         "paused to free KV cache for another request (KV preemption)" "erased by a /slots erase request" "an earlier request on this slot failed" \
         "a decode error cleared the whole context" "keeps no cache: a child, stateless, audio or realtime task" "was text to speech"; do
  grep -F "$w" "$P" | grep -q '^+.*prompt_clear("' || fail "0117: no prompt_clear names '$w'"
done
grep -q '^+ *slot.reuse_from_cache = true;' "$P" || fail "0117: a restore from the prompt cache is recorded"
echo "PASS reuse_why_test"
