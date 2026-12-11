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
INKLING_TAG = "moe-cache INKLING-THINK"
# Requests that declare tools are left as the model's own template (critic d061ace4, laptop check 12-11, Inkling 2 Mini Q2_K_XL, n=1 each): with the text opener a
# tool_choice auto request answered "I can check the weather for you." and never called the tool; without it (or with only <|message_model|>) the model calls the
# tool after a short thinking block. So on tool requests thinking off is NOT honoured; the launcher's start line says so.
# No whitespace control on the outside of the block (critic d061ace4: a leading {#- / {%- stripped whitespace the model's template emits at its end), so the
# output with thinking on is byte-identical whatever the template ends with; the block is put before a final newline of the source (see fix_inkling).
INKLING_SUFFIX = (
    "{# " + INKLING_TAG + ": thinking off (enable_thinking false, reasoning_effort none or 0) opens the answer as a text block, except when tools are declared #}"
    "{% if add_generation_prompt is defined and add_generation_prompt -%}"
    "{%- set mc_eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}"
    "{%- set mc_off = (enable_thinking is defined and enable_thinking is not none and not enable_thinking)"
    " or (mc_eff is string and (mc_eff | trim) == \"none\") or (mc_eff is not string and (mc_eff | float) == 0.0) -%}"
    "{%- if mc_off and not (tools is defined and tools) -%}{{- \"<|message_model|><|content_text|>\" -}}{%- endif -%}"
    "{%- endif %}")
# The template that was run live with the copy (laptop RTX 4060, Inkling 2 Mini UD-Q2_K_XL; the UD-IQ4_XS file has the same template): sha256 of its text.
# Any other template that passes needs_inkling_fix (Inkling 2 Small, a requant with an edited template) gets the copy as "assumed", and the start line says so.
INKLING_CHECKED = {"53a9035f32559457": "Inkling 2 Mini"}
_COMMENT = re.compile(r"\{#.*?#\}", re.S)


def _code(text):
    """The template without its {# comments #}: words in a comment are not template structure."""
    return _COMMENT.sub("", text)


def needs_inkling_fix(text):
    """True for a template llama.cpp handles as Inkling (its own detection, common/parsers/inkling.cpp is_inkling_template: <|message_user|> and
    <|content_image|>; that handler ignores enable_thinking) whose thinking is chosen only by a reasoning_effort level (a `set x = reasoning_effort`
    and the "Thinking effort level" line) and that has no switch of its own: enable_thinking and add_generation_prompt are not read anywhere in its code.
    Comments do not count either way (critic d061ace4); a template already fixed by moe-cache is left alone."""
    if not isinstance(text, str) or INKLING_TAG in text:
        return False
    c = _code(text)
    return ("<|message_user|>" in c and "<|content_image|>" in c and "<|message_model|>" in c and "<|content_thinking|>" in c and "<|content_text|>" in c
            and "Thinking effort level" in c and re.search(r"\{%-?\s*set\s+\w+\s*=\s*reasoning_effort\b", c) is not None
            and re.search(r"\benable_thinking\b", c) is None and re.search(r"\badd_generation_prompt\b", c) is None)


def fix_inkling(text):
    """The Inkling template with the thinking-off block appended, or None when it is not that template (or already has a switch). Whitespace the template
    prints at its end is printed as before: after a whitespace-stripping last tag the block simply follows; otherwise a final newline of the source stays
    last (Jinja engines drop one trailing newline of the source; with the block after it that newline would be printed)."""
    if not needs_inkling_fix(text):
        return None
    body = text.rstrip()
    if body.endswith(("-%}", "-}}", "-#}")):       # the last tag strips the whitespace after it: that whitespace is never printed, the block can follow it
        return text + INKLING_SUFFIX
    if text.endswith("\n"):                        # printed whitespace stays in front of the block; the final newline stays last
        return text[:-1] + INKLING_SUFFIX + "\n"
    return text + INKLING_SUFFIX


def inkling_checked(text):
    """The model name whose template this is and which was run live with the copy, or None (the copy is then assumed to work, not checked)."""
    return INKLING_CHECKED.get(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]) if isinstance(text, str) else None


def fix_any(text):
    """(fixed text, kind) for the first fix that applies: kind 'midsystem' (AGENTS-992) or 'thinking-off' (INKLING-THINK); (None, None) when none does."""
    f = fix(text) if needs_fix(text) else None
    if f:
        return f, "midsystem"
    f = fix_inkling(text)
    return (f, "thinking-off") if f else (None, None)


def model_tool_use_template(model):
    """The GGUF's separate tool-use template (tokenizer.chat_template.tool_use), or None. Never raises. llama-server uses it for requests with tools,
    but drops it when --chat-template-file is given (common/chat.cpp common_chat_templates_init), so the launcher must not replace the default then."""
    try:
        import gguf_plan as gp
        t = gp.read_meta(gp.shards(model)[0]).get("tokenizer.chat_template.tool_use")
        return t if isinstance(t, str) and t else None
    except Exception:
        return None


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


_TRUE = ("on", "enabled", "true", "1")      # llama.cpp common_arg_utils::is_truthy / is_falsey (common/arg.cpp)
_FALSE = ("off", "disabled", "false", "0")


def user_chose_template(extra, environ=None):
    """True when the user's own flags after -- (or llama-server's own environment variables) already pick a template or turn Jinja off: they win.
    The launcher's --chat-template-file / --jinja on the command line would beat an environment setting in llama-server (critic d061ace4), so a
    LLAMA_ARG_CHAT_TEMPLATE[_FILE], LLAMA_ARG_JINJA=off or LLAMA_ARG_NO_JINJA=on counts as the user's choice too (unless --jinja is given after --)."""
    if any(x in ("--chat-template", "--chat-template-file", "--no-jinja") or x.startswith(("--chat-template=", "--chat-template-file=")) for x in extra):
        return True
    env = os.environ if environ is None else environ
    if (env.get("LLAMA_ARG_CHAT_TEMPLATE") or "").strip() or (env.get("LLAMA_ARG_CHAT_TEMPLATE_FILE") or "").strip():
        return True
    return "--jinja" not in extra and ((env.get("LLAMA_ARG_JINJA") or "").strip().lower() in _FALSE or (env.get("LLAMA_ARG_NO_JINJA") or "").strip().lower() in _TRUE)
