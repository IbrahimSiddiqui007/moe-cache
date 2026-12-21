#!/usr/bin/env python3
"""TOOLS-1614: what drafting (speculative decoding) a llama-server really ran, read the way llama.cpp b12969 and b13565 really report it (captures: tests/fixtures/drafting_b12969/ and drafting_b13565/, README there).
Shared by tools/conversation_bench.py and tools/agent_bench.py (critic-opus-25 L3: one copy, one test).

- GET /props does NOT show it: `default_generation_settings.params["speculative.types"]` is the server's DEFAULT ("none") whatever --spec-type it runs (critic-opus-25 H1; the fixtures show it).
- GET /slots shows the task's types: `params["speculative.types"]`, a comma string ("none" or "none,ngram-simple"). The value stays in the slot after the request, so read it after the run
  (an idle slot that never ran a task has `params: {}`). None when /slots is off or answers nothing useful: not recorded, never guessed.
- Every response's `timings` carries `draft_n` / `draft_n_accepted` only when drafts were made in that request (so a run with no `draft_n` made no drafts).
"""
import http.client
import json
import urllib.parse


def _get(url, path, api_key="", timeout=10):
    u = urllib.parse.urlparse(url if "//" in url else "http://" + url)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    try:
        c.request("GET", u.path.rstrip("/") + path, headers={"Authorization": "Bearer " + api_key} if api_key else {})
        r = c.getresponse()
        body = r.read()
        return r.status, body
    finally:
        c.close()


def parse_types(value):
    """'none,ngram-simple' (or a list) -> ['ngram-simple']; 'none' -> []; anything else -> None."""
    if isinstance(value, str):
        items = value.split(",")
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        return None
    names = [str(x).strip().lower() for x in items if str(x).strip()]
    return [x for x in names if x != "none"]


def slots_spec_types(slots_json):
    """The union of `params["speculative.types"]` over the slots of a /slots answer: [] = every slot that has the key says none; None = no slot has the key (not recorded)."""
    found = None
    for s in slots_json if isinstance(slots_json, list) else []:
        p = (s or {}).get("params") if isinstance(s, dict) else None
        if isinstance(p, dict) and "speculative.types" in p:
            t = parse_types(p["speculative.types"])
            if t is not None:
                found = (found or []) + [x for x in t if x not in (found or [])]
    return found


def server_spec_types(url, api_key="", timeout=10):
    """-> list of the speculative types the server's last task ran ([] = none), or None (not recorded: /slots disabled, no answer, no slot has run a task)."""
    try:
        status, body = _get(url, "/slots", api_key, timeout)
        if status != 200:
            return None
        return slots_spec_types(json.loads(body))
    except Exception:
        return None


def drafting_label(types, draft_n, n_responses=None):
    """-> 'mtp' | 'ngram' | 'both' | 'draft' (another speculative type, or draft_n > 0 with no types shown) | 'none' | 'not recorded'.
    types: server_spec_types(); draft_n: the sum of the responses' timings.draft_n (None = no response carried the field); n_responses: how many responses were read.
    The server's types decide. With no types, draft_n > 0 says drafting ran; no draft_n proves nothing (critic-opus-25 N3: /slots unreadable and an n-gram server that found no match look the same): 'not recorded'."""
    names = types or []
    mtp = any("mtp" in x for x in names)
    ng = any("ngram" in x for x in names)
    other = any(("mtp" not in x and "ngram" not in x) for x in names)
    if mtp and ng:
        return "both"
    if mtp:
        return "mtp"
    if ng:
        return "ngram"
    if other:
        return "draft"
    if draft_n:
        return "draft"
    if types is not None:
        return "none"
    return "not recorded"


def drafting_block(types, rows):
    """The record's `drafting` block from the types and the per-turn / per-request rows (dicts with draft_n / draft_n_accepted keys; a missing or None value = the response had none)."""
    dn = [r["draft_n"] for r in rows if r.get("draft_n") is not None]
    total = sum(dn) if dn else None
    if types is not None:
        src = "GET /slots params speculative.types (after the run)"
    elif dn:
        src = "timings.draft_n > 0 (the server's types were not readable)"
    elif rows:
        src = "no draft_n in %d responses and the server's types were not readable (an n-gram server with no match looks the same): not proof of none" % len(rows)
    else:
        src = "not recorded"
    return {"label": drafting_label(types, total, len(rows)), "types": types, "label_source": src, "draft_n": total,
            "draft_n_accepted": sum(r["draft_n_accepted"] for r in rows if r.get("draft_n_accepted") is not None) if dn else None,
            "responses_with_draft": sum(1 for r in rows if (r.get("draft_n") or 0) > 0), "responses_read": len(rows)}
