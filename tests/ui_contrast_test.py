#!/usr/bin/env python3
"""DOCS-031 (bugrows, 2026-12-13): the control page's colour pairs keep WCAG AA contrast (4.5:1) in the light theme and in both dark blocks (the media query and
data-theme=dark). Reads the CSS variables of ui/index.html, so a colour change that breaks a pair fails here, and checks that the text uses of the accent colour take
--accent-text (the accent itself is only 3-4.7:1 on the panel and the code background), the primary button text pair --on-accent / --accent, and that the two dark blocks agree."""
import os, re, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
html = open(os.path.join(HERE, "ui", "index.html"), encoding="utf-8").read()

def lum(h):
    h = h.lstrip("#"); r, g, b = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    f = lambda c: c / 12.92 if c <= .03928 else ((c + .055) / 1.055) ** 2.4
    return .2126 * f(r) + .7152 * f(g) + .0722 * f(b)
def ratio(a, b):
    x, y = sorted([lum(a), lum(b)], reverse=True); return (x + .05) / (y + .05)
def vars_of(block):
    return dict(re.findall(r"--([a-z-]+):\s*(#[0-9a-fA-F]{6})", block))

light = vars_of(re.search(r"^:root \{(.*?)\}", html, re.M).group(1))
media = vars_of(re.search(r"prefers-color-scheme: dark\) \{ :root:not\(\[data-theme=light\]\) \{(.*?)\} \}", html, re.S).group(1))
dark = vars_of(re.search(r"^:root\[data-theme=dark\] \{(.*?)\}", html, re.M).group(1))
PAIRS = [("text", "bg"), ("text", "panel"), ("muted", "bg"), ("muted", "panel"), ("on-accent", "accent"), ("on-bad", "bad"), ("on-ink", "ink"),
         ("accent-text", "bg"), ("accent-text", "panel"), ("accent-text", "code"), ("ok", "panel"), ("warn", "panel"), ("bad", "panel"), ("gpu", "panel"), ("text", "code")]
fails = 0
def check(c, what):
    global fails
    if not c:
        fails += 1; print("FAIL:", what)
check(media == dark, "the media-query dark block and data-theme=dark carry the same colours")
for name, th in (("light", light), ("dark", dark)):
    for fg, bg in PAIRS:
        check(fg in th and bg in th, f"{name}: --{fg} / --{bg} exist")
        if fg in th and bg in th:
            check(ratio(th[fg], th[bg]) >= 4.5, f"{name}: {fg} on {bg} is {ratio(th[fg], th[bg]):.2f}:1 (AA needs 4.5)")
# every text use of the accent colour (a `color:var(--accent` that is not a background / border) must be --accent-text (DOCS-031, critic F7)
bad = [m.group(0) for m in re.finditer(r"(?<![-a-z])color:\s*var\(--accent[,)]", html)]
check(not bad, f"no text colour uses the bare --accent (below AA): {bad}")
for sel in ("a", ".chip.tps", "#log .u", "#monlogbox .src.plugin"):
    m = re.search(re.escape(sel) + r" \{ color:var\(--([a-z-]+)\)", html)
    check(m and m.group(1) == "accent-text", f"{sel} uses --accent-text for its text colour")
check(re.search(r"button\.primary \{ background:var\(--accent\); border-color:var\(--accent\); color:var\(--on-accent\); \}", html) is not None, "the primary button text is --on-accent on --accent")
print("ui_contrast_test:", "ok" if not fails else f"{fails} failure(s)")
sys.exit(1 if fails else 0)
