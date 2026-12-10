#!/usr/bin/env python3
"""LAUNCHER-1464 follow-up (critic finding 3): bin/moe_cache_llama_flags.py (the flags that take a value, which arg_after needs to tell a flag from a value)
must not go stale.
  - its LLAMA_FLAGS_PIN is the pinned base named in patches/llama.cpp/README.md (a pin move without a regeneration fails here, also on CI);
  - where that llama.cpp tree is on disk (LLAMA_SRC, or ../llama-<pin> next to this checkout), regenerating gives the same file;
  - the generator's rule on a small sample of common/arg.cpp forms: value, switch, --no- twin, int handler, help text with a markdown link."""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(HERE, "bin"), os.path.join(HERE, "tools")]
import moe_cache_llama_flags as lf      # noqa: E402
import gen_llama_flags as gen           # noqa: E402

fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


readme = open(os.path.join(HERE, "patches", "llama.cpp", "README.md")).read()
m = re.search(r"\*\*Pinned base:\*\* release `(b\d+)`", readme)
pin = m.group(1) if m else None
check(pin is not None, f"patches/llama.cpp/README.md names the pinned base ({pin})")
check(lf.LLAMA_FLAGS_PIN == pin, f"bin/moe_cache_llama_flags.py was generated at the pin ({lf.LLAMA_FLAGS_PIN} vs {pin}): "
      f"run tools/gen_llama_flags.py PATH/TO/llama.cpp-{pin} {pin}")

src = os.environ.get("LLAMA_SRC") or os.path.join(os.path.dirname(HERE), f"llama-{pin}")
if pin and os.path.isfile(os.path.join(src, "common", "arg.cpp")):
    r = subprocess.run([sys.executable, os.path.join(HERE, "tools", "gen_llama_flags.py"), src, pin, "--check"], capture_output=True, text=True)
    check(r.returncode == 0, f"regenerating from {src} gives the same file [{r.stdout.strip()}]")
else:
    print(f"  skip regenerate-and-diff: no llama.cpp tree at {src} (set LLAMA_SRC); the pin check above still holds")

sample = r'''
    add_opt(common_arg(
        {"-c", "--ctx-size"}, "N",
        string_format("size of the prompt context (default: %d)", params.n_ctx),
        [](common_params & params, int value) { params.n_ctx = value; }
    ));
    add_opt(common_arg(
        {"--jinja"},
        {"--no-jinja"},
        "use jinja",
        [](common_params & params, bool value) { params.use_jinja = value; }
    ));
    add_opt(common_arg(
        {"--no-warmup"},
        "skip warming up",
        [](common_params & params) { params.warmup = false; }
    ));
    add_opt(common_arg(
        {"-cram", "--cache-ram"}, "N",
        string_format("cache size [(more info)](https://example.invalid/pull/1)"),
        [](common_params & params, int value) { params.cache_ram_mib = value; }
    ));
    add_opt(common_arg(
        {"-a", "--alias"}, "STRING",
        "alias",
        [](common_params & params, const std::string & value) { params.model_alias = value; }
    ));
'''
check(gen.value_flags(sample) == ["--alias", "--cache-ram", "--ctx-size", "-a", "-c", "-cram"],
      f"generator rule: values in, switches and --no- twins out, a markdown link in the help is not a handler [{gen.value_flags(sample)}]")
check(len(lf.LLAMA_VALUE_FLAGS) > 300 and "-c" in lf.LLAMA_VALUE_FLAGS and "--jinja" not in lf.LLAMA_VALUE_FLAGS, "the stored set looks sane")

print(f"\n{len(fails)} failed" if fails else "\nllama flags: all passed")
sys.exit(1 if fails else 0)
