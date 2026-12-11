#!/usr/bin/env python3
"""AGENTS-992: the chat-template fix for Claude Code's mid-conversation system messages, and the launcher stage that applies it.
   python3 tests/chat_template_fix_test.py
Qwen3.8-27B's own template raises "System message must be at the beginning." (HTTP 500, seen through Claude Code on the PC, 2026-11-09). tests/data/qwen38_27b_midsystem_patched.jinja is the
owner's hand-patched file; its original differs by exactly one line, which is re-created here by the reverse edit, so the test needs no model file."""
import os, struct, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner")); sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "tests"))
import chat_template_fix as ctf   # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

patched = open(os.path.join(HERE, "tests", "data", "qwen38_27b_midsystem_patched.jinja"), encoding="utf-8").read()
original = patched.replace(ctf.USER_TURN, ctf.RAISE_LINE)
check(original != patched and ctf.needs_fix(original) and not ctf.needs_fix(patched), "the original template raises on a later system message, the patched one does not")
check(ctf.fix(original) == patched, "fix(original) is the owner's hand-patched template, byte for byte")
check(ctf.fix(patched) is None, "an already fixed template is left alone")
check(ctf.fix("{{ messages }}") is None and not ctf.needs_fix("plain chatml") and not ctf.needs_fix(None), "templates without the raise are left alone")
odd = original.replace("set content = render_content(", "set body = render_content(")
check(ctf.fix(odd) is None, "an unknown shape (no rendered `content` before the raise) is not guessed at")
mtp = "{%- for message in messages %}\n    {%- set content = render_content(message.content, true)|trim %}\n    {%- if message.role == \"system\" %}\n        {%- if not loop.first %}\n            " + ctf.RAISE_LINE + "\n        {%- endif %}\n    {%- elif message.role == \"user\" %}x{%- endif %}{%- endfor %}"
check(ctf.fix(mtp) and "raise_exception" not in ctf.fix(mtp), "the second known shape (MTP builds: raise inside `if not loop.first`) is fixed too")

print("rendering with jinja2 (skipped when it is not installed)")
try:
    import jinja2
except ImportError:
    jinja2 = None
    if os.environ.get("REQUIRE_JINJA2"):      # CI installs it: a skipped rendering check would hide a template that no longer fails/renders
        check(False, "jinja2 is required (REQUIRE_JINJA2) but not installed")
if jinja2:
    def render(tpl, msgs):
        env = jinja2.Environment(loader=jinja2.BaseLoader(), extensions=["jinja2.ext.loopcontrols"])
        def boom(m): raise RuntimeError(m)
        env.globals["raise_exception"] = boom
        env.filters["tojson"] = lambda v, **k: __import__("json").dumps(v)
        return env.from_string(tpl).render(messages=msgs, add_generation_prompt=True, tools=None)
    conv = [{"role": "system", "content": "You are Claude Code."}, {"role": "user", "content": "Fix the bug."}, {"role": "assistant", "content": "Looking."},
            {"role": "system", "content": "<system-reminder>todo list changed</system-reminder>"}, {"role": "user", "content": "Go on."}]
    try:
        render(original, conv); raised = None
    except Exception as e:
        raised = str(e)
    check(raised and "System message must be at the beginning" in raised, "original template: the Claude Code conversation raises (the HTTP 500)")
    out = render(patched, conv)
    check("<|im_start|>user\n<system-reminder>todo list changed</system-reminder><|im_end|>" in out, "fixed template: the later system message is a user turn")
    check(out.count("<|im_start|>system") == 1 and "You are Claude Code." in out, "fixed template: the first system message is still the system prompt")
    plain = conv[:3] + [{"role": "user", "content": "Go on."}]
    check(render(original, plain) == render(patched, plain), "a conversation without a later system message renders identically with both templates")
    # Which /v1/messages bodies produce a system message after the first turn? llama-server's Anthropic converter (tools/server/server-chat.cpp, server_chat_convert_anthropic_to_oai)
    # turns the top-level `system` into message 0 and passes every entry of `messages` through with its own role. Checked on the laptop with the real llama-server
    # (0.5.0-dev 7fe450e) and this template: a Claude Code shaped body (top-level system, <system-reminder> text blocks in user turns) answers 200 with the ORIGINAL template;
    # a body with a role "system"/"developer" entry after a user turn answers 500 with exactly this error. So the trigger is such an entry, not the top-level system field.
    def anthropic_to_oai(body):
        out = []
        if body.get("system") is not None:
            s = body["system"]
            out.append({"role": "system", "content": s if isinstance(s, str) else "".join(b.get("text", "") for b in s if b.get("type") == "text")})
        for m in body["messages"]:
            c = m["content"]
            out.append({"role": m["role"], "content": c if isinstance(c, str) else "".join(b.get("text", "") for b in c if b.get("type") == "text")})
        return out
    def ok_original(body):
        try:
            render(original, anthropic_to_oai(body)); return True
        except RuntimeError as e:
            assert "System message must be at the beginning" in str(e); return False
    cc_shape = {"system": [{"type": "text", "text": "You are Claude Code."}], "messages": [
        {"role": "user", "content": [{"type": "text", "text": "<system-reminder>x</system-reminder>"}, {"type": "text", "text": "hi"}]}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "more"}]}
    check(ok_original(cc_shape), "Claude Code shaped body (top-level system, reminders inside user turns): the ORIGINAL template accepts it (so it is not the trigger)")
    for name in ("system", "developer"):
        body = {"system": "s", "messages": [{"role": "user", "content": "hi"}, {"role": name, "content": [{"type": "text", "text": "reminder"}]}, {"role": "user", "content": "go"}]}
        check(not ok_original(body) and "<|im_start|>user\nreminder<|im_end|>" in render(patched, anthropic_to_oai(body)),
              f"a role \"{name}\" entry after a user turn in /v1/messages: the ORIGINAL template raises (HTTP 500), the fixed one renders it as a user turn")
    check(not ok_original({"messages": [{"role": "user", "content": "hi"}, {"role": "system", "content": "r"}]}), "no top-level system and a system entry after the first user turn: raises with the original template")
    check(ok_original({"system": "s", "messages": [{"role": "system", "content": "more"}, {"role": "user", "content": "hi"}]}), "system entries at the start of messages are merged, not an error (unchanged)")
    two = [{"role": "system", "content": "A"}, {"role": "system", "content": "B"}] + conv[1:3] + [{"role": "user", "content": "x"}]
    check(render(patched, two) == render(original, two), "two leading system messages are merged as before (unchanged)")

# ---- INKLING-THINK: Inkling 2's own template cannot turn thinking off; the fix opens the answer as a text block when thinking is off
# A cut-down template with the same switches as Inkling 2's (the effort map, the "Thinking effort level" system line, no enable_thinking, no generation prompt).
INK = ('{%- set effort_map = {"none": 0.0, "low": 0.2, "high": 0.9} -%}'
       '{%- macro emit() -%}{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}'
       '{%- if eff is string -%}{%- set num = effort_map[eff | trim] -%}{%- else -%}{%- set num = eff | float -%}{%- endif -%}'
       '{{- "<|message_system|><|content_text|>Thinking effort level: " -}}{%- if num == 0.0 -%}0{%- else -%}{{ num }}{%- endif -%}{{- "<|end_message|>" -}}{%- endmacro -%}'
       '{%- for message in messages -%}{%- if loop.first -%}{{- emit() -}}{%- endif -%}'
       '{%- if message.role == "assistant" and message.reasoning_content is defined and message.reasoning_content -%}'
       '{{- "<|message_model|><|content_thinking|>" ~ message.reasoning_content ~ "<|end_message|>" -}}{%- endif -%}'
       '{%- if message.content is string -%}{{- ("<|message_model|>" if message.role == "assistant" else "<|message_user|>") ~ "<|content_text|>" ~ message.content ~ "<|end_message|>" -}}'
       '{%- else -%}{{- "<|message_user|><|content_image|><|end_message|>" -}}{%- endif -%}{%- endfor -%}')
OPEN = "<|message_model|><|content_text|>"
check(ctf.needs_inkling_fix(INK) and not ctf.needs_fix(INK), "the Inkling-style template needs the thinking-off fix (and not the mid-system one)")
ink_fixed, kind = ctf.fix_any(INK)
check(kind == "thinking-off" and ink_fixed == INK + ctf.INKLING_SUFFIX and ink_fixed.startswith(INK), "fix_any: kind 'thinking-off', the model's own template plus one appended block")
check(not ctf.needs_inkling_fix(ink_fixed) and ctf.fix_any(ink_fixed) == (None, None), "an already fixed Inkling template is left alone")
check(ctf.fix_any(original) == (patched, "midsystem") and not ctf.needs_inkling_fix(original) and not ctf.needs_inkling_fix(patched), "Qwen3.8 templates keep the mid-system fix only")
check(ctf.fix_any(None) == (None, None) and ctf.fix_any("{{ messages }}") == (None, None), "no template / a plain template: nothing")
check(ctf.needs_inkling_fix(INK + "{# enable_thinking and add_generation_prompt are not used here #}"), "words in a comment do not hide the missing switch (critic d061ace4)")
check(not ctf.needs_inkling_fix("{# <|message_user|> <|content_image|> <|message_model|> <|content_thinking|> <|content_text|> Thinking effort level {% set e = reasoning_effort %} #}{{ messages }}"),
      "marker words in a comment do not make a template Inkling")
check(not ctf.needs_inkling_fix(INK.replace("{%- set eff = reasoning_effort if", "{%- set eff = 0.9 if")), "no `set x = reasoning_effort`: not the Inkling shape, left alone")
check(not ctf.needs_inkling_fix(INK + '{% if enable_thinking is defined %}{% endif %}'), "a template that reads enable_thinking itself is left alone")
check(ctf.inkling_checked(INK) is None, "a template that was not run live is not called checked")
check(ctf.user_chose_template([], {}) is False and ctf.user_chose_template([], {"LLAMA_ARG_JINJA": "off"}) and ctf.user_chose_template([], {"LLAMA_ARG_NO_JINJA": "1"})
      and ctf.user_chose_template([], {"LLAMA_ARG_CHAT_TEMPLATE_FILE": "x.jinja"}) and ctf.user_chose_template([], {"LLAMA_ARG_CHAT_TEMPLATE": "chatml"})
      and not ctf.user_chose_template(["--jinja"], {"LLAMA_ARG_JINJA": "off"}) and not ctf.user_chose_template([], {"LLAMA_ARG_JINJA": "on"}),
      "an environment opt-out (LLAMA_ARG_JINJA=off, LLAMA_ARG_NO_JINJA=1, LLAMA_ARG_CHAT_TEMPLATE[_FILE]) counts as your choice; --jinja after -- overrides it")
if jinja2:
    def wsrender(tpl, cfg, **kw):
        env = jinja2.Environment(loader=jinja2.BaseLoader(), **cfg)
        return env.from_string(tpl).render(messages=[{"role": "user", "content": "hi"}], **kw)
    for tail in ("  \n", "\n", "end text", "end\n\n", "{{ ' ' }}\n"):
        t = INK + tail
        f = ctf.fix_inkling(t)
        same = all(wsrender(f, cfg, add_generation_prompt=agp, **kw) == wsrender(t, cfg, add_generation_prompt=agp, **kw)
                   for cfg in ({}, {"trim_blocks": True, "lstrip_blocks": True}, {"keep_trailing_newline": True}) for agp in (False, True) for kw in ({}, {"enable_thinking": True}))
        check(same and OPEN in wsrender(f, {}, add_generation_prompt=True, enable_thinking=False),
              f"thinking on: byte-identical output for a template ending with {tail!r} (default, trim/lstrip blocks, keep_trailing_newline)")
if jinja2:
    def irender(tpl, msgs, agp, **kw):
        env = jinja2.Environment(loader=jinja2.BaseLoader())
        def boom(m): raise RuntimeError(m)
        env.globals["raise_exception"] = boom
        return env.from_string(tpl.replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")).render(messages=msgs, add_generation_prompt=agp, tools=None, **kw)
    def gen_prompt(tpl, msgs, **kw):
        """llama.cpp's common_chat_template_generation_prompt_impl: the text that add_generation_prompt adds after the common prefix (what its Inkling parser is fed first)."""
        a, b = irender(tpl, msgs, False, **kw), irender(tpl, msgs, True, **kw)
        i = 0
        while i < min(len(a), len(b)) and a[i] == b[i]:
            i += 1
        return b[i:]
    def check_inkling(tpl, label):
        msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello", "reasoning_content": "r"}, {"role": "user", "content": "go on"}]
        on = [{}, {"enable_thinking": True}, {"reasoning_effort": "low"}, {"reasoning_effort": "high", "enable_thinking": True}, {"reasoning_effort": 0.2}]
        off = [{"enable_thinking": False}, {"reasoning_effort": "none"}, {"reasoning_effort": " none "}, {"reasoning_effort": 0}, {"reasoning_effort": 0.0},
               {"enable_thinking": False, "reasoning_effort": "none"}, {"enable_thinking": False, "reasoning_effort": "high"},
               {"enable_thinking": True, "reasoning_effort": "none"}]      # critic d061ace4: kwargs enable_thinking true next to top-level "none": off wins
        fixed = ctf.fix_any(tpl)[0]
        check(all(irender(fixed, msgs, agp, **kw) == irender(tpl, msgs, agp, **kw) for kw in on for agp in (False, True)),
              f"{label}: thinking on (default, enable_thinking true, an effort level): byte-identical to the model's own template")
        check(all(irender(fixed, msgs, False, **kw) == irender(tpl, msgs, False, **kw) for kw in off), f"{label}: without a generation prompt nothing changes, thinking off or not")
        outs = [irender(fixed, msgs, True, **kw) for kw in off]
        check(all(o.endswith(OPEN) and "<|content_thinking|>" not in o[o.rindex("go on"):] for o in outs),
              f"{label}: thinking off (enable_thinking false, effort 'none' / 0): the prompt ends by opening a text answer, no thinking block is opened")
        check(all(gen_prompt(fixed, msgs, **kw) == OPEN for kw in off) and all(gen_prompt(fixed, msgs, **kw) == "" for kw in on),
              f"{label}: llama.cpp's generation prompt (fed to its Inkling parser) is '{OPEN}' with thinking off and empty with it on")
        check(all(gen_prompt(tpl, msgs, **kw) == "" for kw in off), f"{label}: the model's own template has no generation prompt at all (why thinking off was ignored)")
        # continuation (llama.cpp continue_final_message: add_generation_prompt false, it builds the prefix itself from the last assistant message)
        cont = msgs[:-1] + [{"role": "user", "content": "go on"}, {"role": "assistant", "content": "The answer is", "reasoning_content": "partial"}]
        check(all(irender(fixed, cont, False, **kw) == irender(tpl, cont, False, **kw) for kw in off + on),
              f"{label}: a continued assistant message (no generation prompt) renders exactly as with the model's own template, thinking off or on")
        tools = [{"type": "function", "function": {"name": "get_weather", "description": "w", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
        if "tool_declare" in tpl:
            def trender(t, agp, **kw):
                env = jinja2.Environment(loader=jinja2.BaseLoader())
                env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(RuntimeError(m))
                env.filters["tojson"] = lambda v, **k: __import__("json").dumps(v, sort_keys=k.get("sort_keys", False), separators=k.get("separators"))
                return env.from_string(t.replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")).render(messages=msgs, add_generation_prompt=agp, tools=tools, **kw)
            check(all(trender(fixed, agp, **kw) == trender(tpl, agp, **kw) for kw in off + on for agp in (False, True)) and "get_weather" in trender(fixed, True),
                  f"{label}: with tools declared the copy renders exactly as the model's own template, thinking off or on (an opened text answer stopped tool calls on the laptop)")
    check_inkling(INK, "cut-down Inkling template")
    _e = jinja2.Environment(loader=jinja2.BaseLoader())
    _m = [{"role": "user", "content": "weather?"}]
    _tl = [{"type": "function", "function": {"name": "get_weather"}}]
    check(not _e.from_string(ink_fixed).render(messages=_m, add_generation_prompt=True, tools=_tl, enable_thinking=False).endswith(OPEN)
          and _e.from_string(ink_fixed).render(messages=_m, add_generation_prompt=True, tools=None, enable_thinking=False).endswith(OPEN)
          and _e.from_string(ink_fixed).render(messages=_m, add_generation_prompt=True, enable_thinking=False).endswith(OPEN),
          "cut-down template: a request that declares tools gets no text opener (thinking off is not forced there); without tools (none or undefined) it does")
    real = os.environ.get("MOE_CACHE_INKLING_GGUF") or os.path.expanduser("~/models/inkling2/Inkling-2-Mini-UD-Q2_K_XL.gguf")
    if os.path.isfile(real):
        rt = ctf.model_template(real)
        check(ctf.needs_inkling_fix(rt), f"the real Inkling 2 Mini template needs the thinking-off fix ({os.path.basename(real)})")
        check_inkling(rt, "real Inkling 2 Mini template")
    else:
        print("  skip the real Inkling 2 Mini template (no GGUF; MOE_CACHE_INKLING_GGUF names one)")

print("reading a model and the launcher stage")
def make_model(path, template, tool_use=None):
    def string(x):
        b = x.encode(); return struct.pack("<Q", len(b)) + b
    kv = [("general.architecture", 8, string("llama")), ("llama.block_count", 4, struct.pack("<I", 1))]
    if template is not None:
        kv.append(("tokenizer.chat_template", 8, string(template)))
    if tool_use is not None:
        kv.append(("tokenizer.chat_template.tool_use", 8, string(tool_use)))
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kv))
    for k, t, v in kv:
        head += string(k) + struct.pack("<I", t) + v
    head += string("token_embd.weight") + struct.pack("<I", 1) + struct.pack("<Q", 32) + struct.pack("<IQ", 0, 0)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head + b"\0" * 128)
import moe_cache as mc   # noqa: E402
with tempfile.TemporaryDirectory() as tmp:
    bad, good, none = (os.path.join(tmp, n) for n in ("bad.gguf", "good.gguf", "none.gguf"))
    make_model(bad, original); make_model(good, "{{ messages }}"); make_model(none, None)
    check(ctf.model_template(bad) == original and ctf.model_template(none) is None and ctf.model_template(os.path.join(tmp, "missing")) is None, "the template is read from the GGUF header; none/missing -> None")
    cache = os.path.join(tmp, "cache")
    path, text = ctf.fixed_template_file(bad, cache)
    check(path and "\\" not in path and os.path.isfile(path) and open(path, encoding="utf-8").read() == patched, "the fixed template is written to the cache folder, forward slashes in the path")
    check(ctf.fixed_template_file(bad, cache)[0] == path, "the same model gives the same file")
    check(ctf.fixed_template_file(good, cache) == (None, None) and ctf.fixed_template_file(none, cache) == (None, None), "a model whose template is fine gets nothing")
    tmp2 = os.path.join(tmp, "cache2")
    path2, _ = ctf.fixed_template_file(bad, tmp2)
    left = [f for f in os.listdir(os.path.join(tmp2, "templates")) if f.endswith(".tmp")]
    check(not left and open(path2, encoding="utf-8").read() == patched, "the write goes through a pid-uniquified tmp (os.replace) and leaves no .tmp behind")
    open(os.path.join(tmp2, "templates", os.path.basename(path2) + ".999999.tmp"), "w").write("junk from a crashed rival")
    path3, _ = ctf.fixed_template_file(bad, tmp2)
    check(path3 == path2 and open(path2, encoding="utf-8").read() == patched, "a stale tmp from another pid does not disturb the fixed file")
    p2, _ = ctf.fixed_template_file(bad, os.path.join(tmp, "dry"), write=False)
    check(p2 and not os.path.exists(os.path.join(tmp, "dry")), "a dry run names the file but writes nothing")
    saved = mc.CACHE_DIR
    mc.CACHE_DIR = cache
    try:
        a = type("A", (), {})()
        extra = []
        add = mc.template_stage(a, extra, bad)
        check(add[:1] == ["--chat-template-file"] and add[1] == path and "--jinja" in add, f"launcher stage: --chat-template-file + --jinja for the failing model ({add})")
        r = mc.template_stage(a, ["--jinja"], bad)
        check(r[:1] == ["--chat-template-file"] and "--jinja" not in r, "--jinja already given: not added twice")
        check(mc.template_stage(a, ["--chat-template-file", "mine.jinja"], bad) == [] and mc.template_stage(a, ["--chat-template", "chatml"], bad) == [] and mc.template_stage(a, ["--no-jinja"], bad) == [],
              "the user's own --chat-template[-file] / --no-jinja win")
        odd_model = os.path.join(tmp, "odd.gguf"); make_model(odd_model, original.replace("set content = render_content(", "set body = render_content("))
        said = []; sv_say = mc.say; mc.say = lambda m, err=False: said.append(m)
        try:
            check(mc.template_stage(a, [], odd_model) == [] and any("does not recognise" in m for m in said), "a template that raises but has an unknown shape: nothing added, and a warning says to pass your own")
        finally:
            mc.say = sv_say
        check(mc.template_stage(a, [], good) == [] and mc.template_stage(a, [], none) == [], "a model with a fine or no template: nothing added")

        # INKLING-THINK: the launcher stage gives the Inkling template copy and says why; your own template wins with a warning; --exact / --stock say thinking stays on
        ink_model = os.path.join(tmp, "ink.gguf"); make_model(ink_model, INK)
        said = []; sv_say = mc.say; mc.say = lambda m, err=False: said.append(m)
        try:
            add = mc.template_stage(a, [], ink_model)
            check(add[:1] == ["--chat-template-file"] and os.path.basename(add[1]).startswith("thinking-off-") and open(add[1], encoding="utf-8").read() == INK + ctf.INKLING_SUFFIX,
                  f"launcher stage: the Inkling model gets its thinking-off copy ({add})")
            check(any("cannot turn thinking off" in m and "using a copy" in m for m in said), "launcher stage: a start line says why (R22: no silent change)")
            said.clear()
            check(mc.template_stage(a, ["--chat-template-file", "mine.jinja"], ink_model) == [] and any("WARNING" in m and "thinking stays on" in m for m in said),
                  "your own template wins; a warning says the model's own one cannot turn thinking off")
            for flag in ("exact", "stock"):
                said.clear(); b = type("A", (), {"exact": flag == "exact", "stock": flag == "stock"})()
                check(mc.template_own_note(b, [], ink_model) == [] and any("--" + flag in m and "cannot turn thinking off" in m for m in said),
                      f"--{flag} keeps the model's own template and says at start that thinking off is ignored")
            said.clear(); add = mc.template_stage(a, [], ink_model)
            check(any("ASSUMED to work" in m for m in said), "a template that was not run live: the start line says the copy is assumed (Inkling 2 Small would get this)")
            rt_ = os.environ.get("MOE_CACHE_INKLING_GGUF") or os.path.expanduser("~/models/inkling2/Inkling-2-Mini-UD-Q2_K_XL.gguf")
            if os.path.isfile(rt_):
                said.clear(); mc.template_stage(a, [], rt_, dry=True)
                check(any("checked on our laptop with Inkling 2 Mini" in m for m in said), "the real Inkling 2 Mini template: the start line says it was checked")
            ink_tu = os.path.join(tmp, "ink_tooluse.gguf"); make_model(ink_tu, INK, tool_use=INK)
            said.clear()
            check(mc.template_stage(a, [], ink_tu) == [] and any("separate tool-use template" in m and "NOT honoured" in m for m in said),
                  "a model file with a separate tool-use template keeps its own templates (llama-server would drop it) and says thinking off is not honoured")
            said.clear(); sv_env = dict(os.environ); os.environ["LLAMA_ARG_JINJA"] = "off"
            try:
                check(mc.template_stage(a, [], ink_model) == [] and any("LLAMA_ARG_" in m for m in said), "LLAMA_ARG_JINJA=off in the environment: no --chat-template-file / --jinja added, a warning")
            finally:
                os.environ.clear(); os.environ.update(sv_env)
            said.clear(); b = type("A", (), {"exact": True, "stock": False})()
            check(mc.template_own_note(b, [], bad) == [] and mc.template_own_note(b, [], good) == [] and not said, "--exact with another model: no note")
        finally:
            mc.say = sv_say
    finally:
        mc.CACHE_DIR = saved

print("FAIL" if fails else "all ok")
sys.exit(1 if fails else 0)
