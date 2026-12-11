"""AGENTS-992: chat templates that reject a system message in the middle of a conversation.

A client that sends a system (or developer) message after the first turn makes the chat template of Qwen3.8 (27B, Flash-Next, the MTP builds) raise
"System message must be at the beginning.", so llama-server answers HTTP 500 (seen through Claude Code on the PC, 2026-11-09, Qwen3.8-27B). llama-server's /v1/messages turns the
top-level `system` field into message 0 (fine) but passes a role "system"/"developer" entry inside `messages` through as is: that entry is the trigger (tests/chat_template_fix_test.py);
a plain Claude Code body with a top-level system and reminders inside user turns does not trigger it on the laptop's llama-server.
The fix is one line of the template: a later system (or developer) message is rendered as a user turn instead of raising. The fixed template is made from
the model's OWN template (read from the GGUF header), so it always matches the model, and is given to llama-server with --chat-template-file.
The owner's hand-patched file for Qwen3.8-27B (handover model_screen/tmpl/qwen38_27b_patched.jinja) differs from the model's template by exactly this line;
tests/data/qwen38_27b_midsystem_patched.jinja is that file and the test checks that fix() reproduces it byte for byte."""
import hashlib
import os
import re

RAISE_LINE = "{{- raise_exception('System message must be at the beginning.') }}"
USER_TURN = "{{- '<|im_start|>user\\n' + content + '<|im_end|>' + '\\n' }}"
MARK = "System message must be at the beginning"


def needs_fix(text):
    """True when the template raises for a system message that is not first."""
    return isinstance(text, str) and MARK in text


def fix(text):
    """The template with the raise replaced by a user turn (the message's content, ChatML), or None when it has no such raise or it is not in the known shape
    (the raise must sit in a branch where `content` is already rendered, as in the Qwen3.8 templates; any other shape is left alone rather than guessed)."""
    if not needs_fix(text) or RAISE_LINE not in text:
        return None
    head, _, tail = text.partition(RAISE_LINE)
    if "set content = render_content(" not in head:
        return None
    out = head + USER_TURN + tail
    return None if MARK in out else out


# INKLING-THINK (v0.3.10, owner 12-11 "why are we doing any skipping of anything or empty inkling answers?"): Inkling 2's own template has no way to turn thinking off.
# It reads only reasoning_effort (default 0.9), and "none" / 0 merely writes a system line "Thinking effort level: 0"; it never reads enable_thinking, and it writes no
# generation prompt, so the model opens its own <|content_thinking|> block on every turn. llama.cpp's Inkling handler (common/parsers/inkling.cpp,
# common_chat_params_init_inkling) ignores inputs.enable_thinking too, so reasoning_effort "none", chat_template_kwargs {"enable_thinking": false} and --reasoning off
# were all silently ignored (PC bench: 2-6 of 6 turns thought for the whole max_tokens and gave no answer). The fix appends one block to the model's own template:
# when a generation prompt is asked for and thinking is off, the assistant turn is opened as a text block, so the model answers without a thinking block. llama.cpp
# computes the generation prompt by rendering with and without add_generation_prompt and feeds it to its Inkling parser in front of the generated text, so the
# answer parses as content. With thinking on, the output is byte-identical to the model's own template.
INKLING_MARKS = ("Thinking effort level: ", "<|content_thinking|>", "<|message_model|>", "<|content_image|>")
INKLING_SUFFIX = (
    "\n{#- moe-cache INKLING-THINK: thinking off (enable_thinking false, reasoning_effort none or 0) opens the answer as a text block -#}\n"
    "{%- if add_generation_prompt is defined and add_generation_prompt -%}\n"
    "    {%- set mc_eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}\n"
    "    {%- set mc_off = (enable_thinking is defined and enable_thinking is not none and not enable_thinking)"
    " or (mc_eff is string and (mc_eff | trim) == \"none\") or (mc_eff is not string and (mc_eff | float) == 0.0) -%}\n"
    "    {%- if mc_off -%}{{- \"<|message_model|><|content_text|>\" -}}{%- endif -%}\n"
    "{%- endif -%}\n")


def needs_inkling_fix(text):
    """True for an Inkling-style template (thinking chosen only by a reasoning_effort level) that has no thinking-off switch: it never reads enable_thinking
    or add_generation_prompt."""
    return (isinstance(text, str) and all(m in text for m in INKLING_MARKS) and "reasoning_effort" in text
            and "enable_thinking" not in text and "add_generation_prompt" not in text)


def fix_inkling(text):
    """The Inkling template with the thinking-off block appended, or None when it is not that template (or already has a switch)."""
    return text + INKLING_SUFFIX if needs_inkling_fix(text) else None


def fix_any(text):
    """(fixed text, kind) for the first fix that applies: kind 'midsystem' (AGENTS-992) or 'thinking-off' (INKLING-THINK); (None, None) when none does."""
    f = fix(text) if needs_fix(text) else None
    if f:
        return f, "midsystem"
    f = fix_inkling(text)
    return (f, "thinking-off") if f else (None, None)


def model_template(model):
    """The chat template string in the GGUF header (first shard), or None. Never raises."""
    try:
        import gguf_plan as gp
        t = gp.read_meta(gp.shards(model)[0]).get("tokenizer.chat_template")
        return t if isinstance(t, str) else None
    except Exception:
        return None


def fixed_template_file(model, cache_dir, write=True):
    """(path of the fixed template file, text) for a model whose template raises on a later system message (AGENTS-992) or cannot turn thinking off
    (Inkling 2, INKLING-THINK), else (None, None). The file is named by the hash of the
    fixed text and written once, unless write=False (a dry run only names it) (forward slashes in the returned path: llama-server on Windows wants them in this option's value)."""
    t = model_template(model)
    f, kind = fix_any(t)
    if not f:
        return None, None
    d = os.path.join(cache_dir, "templates")
    if write:
        os.makedirs(d, exist_ok=True)
    path = os.path.join(d, kind + "-" + hashlib.sha1(f.encode("utf-8")).hexdigest()[:12] + ".jinja")
    if write and (not os.path.isfile(path) or open(path, encoding="utf-8").read() != f):
        tmp = f"{path}.{os.getpid()}.tmp"       # pid-uniquified like load_record.py / gguf_plan.py — two launches fixing the same template must not interleave writes into one tmp file
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(f)
        os.replace(tmp, path)
    return path.replace("\\", "/"), f


def user_chose_template(extra):
    """True when the user's own flags after -- already pick a template (they win)."""
    return any(x in ("--chat-template", "--chat-template-file", "--no-jinja") or x.startswith(("--chat-template=", "--chat-template-file=")) for x in extra)
