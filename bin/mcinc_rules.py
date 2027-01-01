# mcinc_rules: part of bin/moe_cache.py (AMD checkpoint, MTP rules, sampling, keep-awake, OOM and KV retry, cache records; CLEANUP-1697 P4), run into its globals
AMD_CHECKPOINT_FIXED = "32.0.32015.7029"       # first AMD Windows display driver known to survive a Flash-Next context checkpoint (I44, 2026-10-27)


def driver_older(ver, fixed=AMD_CHECKPOINT_FIXED):
    """True when the dotted driver version `ver` is older than `fixed` (compared as integers, missing parts count as 0). An unknown or unparseable
    version counts as older: the workaround is the safe side."""
    try:
        a = [int(x) for x in ver.strip().split(".")]
        f = [int(x) for x in fixed.split(".")]
    except (ValueError, AttributeError):
        return True
    if not a:
        return True
    n = max(len(a), len(f))
    return a + [0] * (n - len(a)) < f + [0] * (n - len(f))


def amd_windows_checkpoint_args(gpu, model, extra, agent=False):
    """["--ctx-checkpoints", "0"] for Flash-Next (qwen4exp) on an AMD GPU through Vulkan on Windows, else []. Desktop PC 2026-10-26: llama-server
    (stock too) crashes in AMD's Windows Vulkan driver (amdvlk64.dll, access violation) when it saves a context checkpoint at the end of a Flash-Next
    prompt; --ctx-checkpoints 0 avoids it (Qwen3.6 / 3.5-122B are not affected, nor is Linux/RADV). The rule is keyed on the architecture on purpose
    (MODELS-1364): Qwen4 is qwen4exp too, with the same recurrent state in the checkpoint, but it was NOT tried on an affected driver, so it keeps the
    safe side there. Driver 32.0.32015.7029 (2026-10-27) does not crash: the
    workaround applies only to older drivers, and to an unknown version (safe side)."""
    if not (WINDOWS and gpu and gpu[0].startswith("Vulkan") and re.search(r"AMD|Radeon", gpu[1])):
        return []
    if arg_after(extra, "-ctxcp", "--ctx-checkpoints", "--swa-checkpoints") is not None:
        return []
    try:
        planner_path()
        from gguf_plan import model_key
        if not (model_key(model) or "").startswith("qwen4exp"):
            return []
    except Exception:
        return []
    ver = win_driver_version(gpu[1])
    if ver and not driver_older(ver):
        say(f"njae: AMD driver {ver} is {AMD_CHECKPOINT_FIXED} or newer: context checkpoints stay on (older drivers crash when saving one for this model)")
        return []
    say("njae: AMD GPU on Windows + a qwen4exp model (crash seen on Qwen3.8-Flash-Next; others of this architecture not tried): context checkpoints off (--ctx-checkpoints 0; they crash AMD's Vulkan driver"
        + (f" {ver}" if ver else " (version unknown)") + f" here; AMD driver {AMD_CHECKPOINT_FIXED} or newer fixes it)"
        + ("; agents: the model cannot go back to an earlier point of a conversation, so edited history is processed again (Qwen3.6 keeps checkpoints)"
           if agent else ""))
    return ["--ctx-checkpoints", "0"]


MTP_ARGS = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
# draft length 2 (DECODE-1427, drafting-1 2026-12-09): best of 1 / 2 / 3 on Qwen4-35B Q4_K_M, laptop forecast, one run each (handover drafting-1 step1_results.md s6)
# LAUNCHER-1433 / DECODE-1427 (drafting-1, 2026-12-09): the MTP draft context takes the target's -ub by default, and its compute buffer is sized for it
# (Qwen4-35B Q4_K_M 32k on our laptop, forecast: 660 MiB at -ub 2048, 226 MiB at 512, decode within run-to-run noise; the draft KV itself is 80 MiB;
# at a fixed --n-cpu-moe 40 the 2048 draft ran out of GPU memory 2 of 2, 512 finished 2 of 2). A smaller draft micro-batch only splits the draft's
# prompt pass and the target verifies every token (3 greedy prompts gave the same text with it as MTP without it; MTP itself differs from no MTP on 2 of 3). Added when llama-server knows the flag and the user did not set it.
MTP_DRAFT_UB = 512
MTP_GAIN = ("faster decode, slower prompt processing (drafting on, not a published number): on our test PC at 64k with drafting measured alone, Qwen3.6-35B-A3B decode +42 % and prompt -13 % at the same expert placement, "
            "Qwen4-35B-A3B decode +43 % and prompt -9 % with 2 more expert layers on the CPU (two runs per arm each, forecast); not measured on other models")


MTP_DENSE_WHY = ("on a dense model MTP is decided per machine from the GPU fit: on where the model's layers already run partly from system RAM, "
                 "off where MTP would push weights or KV cache off a GPU the model fits")

# LAUNCHER-1641 v2c' (owner 12-24 E-324: "yes, build the MTP fix after the lift"): the MTP default per machine is a rule on the plan this start runs, not the forecast. The forecast
# (above) stays for the cases the rule does not decide. Records (kept outside this repository): laptop RTX 4060 8 GB A B B A on whole conversations; PC records forecast.
MTP_RULE_MOE_LEVEL = 0.70    # MoE: MTP on when the MTP plan puts under this share of the model's expert layers on the CPU (laptop Swift-Qwen4-35B-A3B IQ2_S 8k at 70 %: MTP 2.6-3.1 % slower)
MTP_RULE_DENSE_RAM = 0.10    # dense: MTP on when at least this share of the model's weights runs from system RAM without MTP (laptop Qwen3.8-27B: about half, MTP decode x1.33-1.38)
# (share of the expert layers on the CPU in the MTP plan, what was found, where): the nearest one is printed with the pick
MTP_RULE_MOE_RECORDS = [
    (0.575, "Qwen3.6-35B-A3B Q4_K_M 64k, MTP plan 23 of 40 expert layers on the CPU: decode x1.37 with MTP, a conversation about even (forecast from measured speeds, our PC)"),
    (0.70, "Swift-Qwen4-35B-A3B IQ2_S 8k, MTP plan 28 of 40 on the CPU: a conversation took 3 % longer with MTP, a tie under our bar (measured by bench on our laptop, RTX 4060 8 GB)"),
    (0.825, "Qwen4-35B-A3B UD-IQ3_XXS 8k, MTP plan 33 of 40 on the CPU: a conversation took about as long with MTP (measured by bench on our laptop, RTX 4060 8 GB)"),
    (0.875, "Qwen4-35B-A3B UD-Q4_K_M 64k, MTP plan 35 of 40 on the CPU: a conversation about 4 % longer with MTP (forecast from one run, our PC)"),
    (1.0, "Qwen4-35B-A3B UD-IQ3_XXS 64k, all 40 expert layers on the CPU: a 61k conversation took 10 % longer with MTP (measured by bench on our laptop, RTX 4060 8 GB)"),
]
MTP_RULE_DENSE_ON = "Qwen3.8-27B with about half its weights in system RAM: decode x1.33-1.38 with MTP (measured by bench on our laptop, RTX 4060 8 GB)"
MTP_RULE_DENSE_OFF = "Qwen3.8-27B all on the GPU: decode x0.96 with MTP (our PC, one run each, an older build)"


def mtp_rule_moe(t_on, t_off, n_expert):
    """LAUNCHER-1641 v2c': the MoE MTP default from the plan this start runs with MTP (t_on: its --n-cpu-moe, from the sizes measured at the last load when there was one) and
    the plan without it (t_off, needed to know the rule applies). -> dict(on, level, why) or None when the rule does not decide (no plan without MTP, a GPU expert cache in a
    plan, an unknown layer count): the caller then uses the forecast and says so."""
    if not t_off or not t_on or t_on.get("gpu_cache_mib") or t_off.get("gpu_cache_mib") or not n_expert:
        return None
    try:
        n_on = max(0, min(int(t_on.get("n_cpu_moe")), int(n_expert)))      # critic N4: a negative --n-cpu-moe counts as 0, not as "on"
    except (TypeError, ValueError):
        return None
    level = n_on / float(n_expert)
    on = level < MTP_RULE_MOE_LEVEL
    near = min(MTP_RULE_MOE_RECORDS, key=lambda r: abs(r[0] - level))[1]
    why = (f"the MTP plan puts {n_on} of the model's {int(n_expert)} expert layers on the CPU ({n_on * 100 / float(n_expert):.0f} %, {'under' if on else 'at or above'} the "
           f"{MTP_RULE_MOE_LEVEL * 100:.0f} % line; without MTP {max(0, min(int(t_off.get('n_cpu_moe') or 0), int(n_expert)))}); nearest record: {near}")
    return {"on": on, "level": level, "why": why}


def mtp_rule_dense(ram_gib_off, model_gib):
    """LAUNCHER-1641 v2c': the dense MTP default from the share of the weights that runs from system RAM without MTP. -> dict(on, share, why), or None between 'fits' and
    MTP_RULE_DENSE_RAM (the forecast decides there, said by the caller)."""
    w = float(model_gib or 0.0)
    if w <= 0:
        return None
    share = max(float(ram_gib_off or 0.0), 0.0) / w
    if ram_gib_off is not None and float(ram_gib_off) < 0.05:
        return {"on": False, "share": 0.0, "why": f"the model fits the GPU without MTP, and MTP's head and draft would take GPU memory from it; nearest record: {MTP_RULE_DENSE_OFF}"}
    if share >= MTP_RULE_DENSE_RAM:
        return {"on": True, "share": share, "why": (f"{ram_gib_off:.1f} GiB of the model's {w:.1f} GiB ({share * 100:.0f} %) runs from system RAM without MTP (the line is "
                                                    f"{MTP_RULE_DENSE_RAM * 100:.0f} %); nearest record: {MTP_RULE_DENSE_ON}")}
    return None


def mtp_rule_line(r):
    """The start line of the LAUNCHER-1641 rule pick (R19: the source of the pick; ends with the flag that undoes it)."""
    return (f"njae: MTP {'on' if r['on'] else 'off'} by the per-machine rule: {r['why']}; "
            + ("--no-mtp turns it off" if r["on"] else "--mtp turns it on"))


def moe_expert_layers(model):
    """The model's expert layers that --n-cpu-moe counts against, without its MTP block(s) (Qwen4-35B-A3B: 41 in the header, 40 main ones). None when unknown."""
    try:
        planner_path()
        from gguf_plan import model_layout
        lay = model_layout(model)
        n = int(lay.get("n_layers") or 0) - int(lay.get("mtp_blocks") or 0)
        return n if n > 0 and lay.get("expert_bytes_per_layer") else None
    except Exception:
        return None



def is_dense_model(path):
    """True for a dense model (no expert layers), from the GGUF header; False when the header cannot be read (the MoE rule then applies)."""
    try:
        planner_path()
        from gguf_plan import model_layout
        lay = model_layout(path)
        return not lay["n_layers"] or not lay["expert_bytes_per_layer"]
    except Exception:
        return False


# Model-card sampling (I45): (temp, top_p, top_k, min_p, presence_penalty) per GGUF architecture and mode, as the official Hugging Face cards state
# them (read 2026-10-27, section "Best Practices" / "1. Sampling Parameters"). None = the card gives no value (llama.cpp's default stays).
#   qwen35moe  huggingface.co/Qwen/Qwen3.6-35B-A3B and Qwen/Qwen3.5-122B-A10B (same numbers): thinking general 1.0/0.95/20/0/1.5;
#              thinking precise coding 0.6/0.95/20/0/0.0 (used for --agent); non-thinking 0.7/0.8/20/0/1.5
#   qwen4exp   huggingface.co/Qwen/Qwen3.8-Flash-Next: thinking 1.0/0.95/20/0/0.0; non-thinking 0.7/0.8/20/0/1.5
#              huggingface.co/Qwen/Qwen4-35B-A3B (read 2026-12-04, same architecture): the same numbers; the label follows the model's name
#   qwen3moe, qwen3next  huggingface.co/Qwen/Qwen3-30B-A3B, Qwen3-Next-80B-A3B-*: thinking 0.6/0.95/20/0, non-thinking 0.7/0.8/20/0, presence
#              "between 0 and 2"; huggingface.co/Qwen/Qwen3-30B-A3B-GGUF: "presence_penalty to 1.5 for quantized models"
#   glm*       huggingface.co/zai-org/GLM-5.3-Flash: temperature 1.0, top_p 0.95 in its evaluation notes; nothing else stated
SAMPLING_CARDS = {
    "qwen35moe": ("Qwen3.5/3.6", {"think": (1.0, 0.95, 20, 0.0, 1.5), "code": (0.6, 0.95, 20, 0.0, 0.0), "nothink": (0.7, 0.8, 20, 0.0, 1.5)}),
    "qwen4exp": ("Qwen3.8 / Qwen4", {"think": (1.0, 0.95, 20, 0.0, 0.0), "nothink": (0.7, 0.8, 20, 0.0, 1.5)}),
    "qwen3moe": ("Qwen3", {"think": (0.6, 0.95, 20, 0.0, 1.5), "nothink": (0.7, 0.8, 20, 0.0, 1.5)}),
    "qwen3next": ("Qwen3-Next", {"think": (0.6, 0.95, 20, 0.0, 1.5), "nothink": (0.7, 0.8, 20, 0.0, 1.5)}),
    # AUDIT-PUBLIC 6 / critic M5 (LAUNCHER-741 a): the dense Qwen architectures, read from the official cards on 2026-12-12:
    #   qwen35  huggingface.co/Qwen/Qwen3.6-27B (the only dense card of this architecture read; Qwen3.5 dense cards not read): thinking general 1.0/0.95/20/0/presence 0.0;
    #           thinking precise coding 0.6/0.95/20/0/0.0; non-thinking 0.7/0.8/20/0/presence 1.5
    #   qwen3   huggingface.co/Qwen/Qwen3-8B and Qwen/Qwen3-32B (read, same numbers; Qwen3-14B not read): thinking 0.6/0.95/20/0, non-thinking 0.7/0.8/20/0; no presence value
    #           stated (the card only says "between 0 and 2" if answers loop), so none is set
    # The label is neutral: the architecture can also be a finetune of those models, whose own card may differ (a GGUF's general.sampling.* wins over these values).
    "qwen35": ("Qwen-family dense (Qwen3.6-27B)", {"think": (1.0, 0.95, 20, 0.0, 0.0), "code": (0.6, 0.95, 20, 0.0, 0.0), "nothink": (0.7, 0.8, 20, 0.0, 1.5)}),
    "qwen3": ("Qwen-family dense (Qwen3-8B/32B)", {"think": (0.6, 0.95, 20, 0.0, None), "nothink": (0.7, 0.8, 20, 0.0, None)}),
    "glm": ("GLM", {"think": (1.0, 0.95, None, None, None)}),
}
DENSE_CARD_MODELS = {"qwen35": r"qwen3\.6[-_ ]?27b", "qwen3": r"qwen3[-_ ]?(8|32)b",
                     "glm": r"glm[-_ ]?5[._]?3"}      # the models whose cards were read (critic m5; LAUNCHER-741 a: the GLM card was read for GLM-5.3-Flash, every glm* architecture got it)
SAMPLING_FLAGS = (("temp", ("--temp", "--temperature")), ("top_p", ("--top-p",)), ("top_k", ("--top-k",)), ("min_p", ("--min-p",)),
                  ("presence_penalty", ("--presence-penalty",)))
# LAUNCHER-1462: the card's presence penalty is never passed as a server default. llama-server uses a server default for every field a request leaves
# out, and its penalty step also runs at temperature 0, so a greedy or benchmark request that sends no presence_penalty got the card's 1.5 on its
# greedy text without asking for it. The value stays in the table: the start line names it, and a client (or `--presence-penalty N` after --) sets it.
SAMPLING_NOT_DEFAULT = {"presence_penalty"}
# plain llama-server's own values for the fields the card sets (common/common.h, common_params_sampling), named in the start line only for the flags actually set
LLAMA_SAMPLING_DEFAULTS = {"--temp": "temperature 0.8", "--top-p": "top-p 0.95", "--top-k": "top-k 40", "--min-p": "min-p 0.05"}


def extra_sets_sampling(extra):
    """True when you set any sampling field yourself (flags after --): then the 'no model card' note has nothing to add."""
    return any(a == f or a.startswith(f + "=") for a in extra for _, flags in SAMPLING_FLAGS for f in flags)


def sampling_decide(meta, filename, extra, agent):
    """-> (llama-server args, one-line reason or None): the model card's sampling settings for this model and mode, except those you set (flags
    after --) or that the GGUF carries (general.sampling.*, which llama.cpp applies itself). Request values (an agent's own temperature) still win:
    llama-server uses these only as defaults for fields a request leaves out."""
    arch = meta.get("arch") or ""
    fam = SAMPLING_CARDS.get("glm" if arch.startswith("glm") else arch)
    if not fam:
        if arch and not extra_sets_sampling(extra):      # R22 (AUDIT-PUBLIC 6): no card for this architecture: say that llama.cpp's own defaults apply
            carried = sorted({"temp", "top_p", "top_k", "min_p"} & set(meta.get("sampling") or {}))
            if carried:      # critic m6: the GGUF carries its publisher's values, which llama.cpp applies itself
                return [], (f"njae: sampling: no model card on file for architecture '{arch}'; the GGUF carries its own sampling values "
                            f"({', '.join('general.sampling.' + k for k in carried)}), which llama.cpp applies; other fields stay at llama.cpp's defaults; --temp, --top-p, --top-k, --min-p after -- set yours")
            return [], (f"njae: sampling: no model card on file for architecture '{arch}': llama.cpp's own defaults apply "
                        f"({', '.join(LLAMA_SAMPLING_DEFAULTS.values())}); --temp, --top-p, --top-k, --min-p after -- set yours")
        return [], None
    label, modes = fam
    names = " ".join([meta.get("name") or "", meta.get("basename") or "", os.path.basename(filename)])
    if arch == "qwen4exp":          # one architecture, several generations (Qwen3.8-Flash-Next, Qwen4): say the one the model's name gives
        gen = re.search(r"qwen[-_ ]?(3\.8|4)(?![.\d]*\d|exp)", names, re.I)     # only the two cards that were read
        label = f"Qwen{gen.group(1)}" if gen else "Qwen3.8 / Qwen4"
    card_of = DENSE_CARD_MODELS.get("glm" if arch.startswith("glm") else arch)       # critic m5: the dense cards were read for named models only; any other file of the architecture gets a note
    fam_note = ("; this is the card of another model in this family, so this file's own card may differ"          # critic m-a: its own clause after the card text
                if card_of and not re.search(card_of, names, re.I) else "")
    kw = (arg_after(extra, "--chat-template-kwargs") or "").replace(" ", "")
    rea = arg_after(extra, "-rea", "--reasoning")
    budget = arg_after(extra, "--reasoning-budget")
    on = rea == "on" or '"enable_thinking":true' in kw or (budget is not None and budget != "0")
    # an Instruct name means non-thinking unless a server flag says on (LAUNCHER-1464 critic, finding 11: --reasoning on used to lose to the name)
    off = (rea == "off" or budget == "0" or '"enable_thinking":false' in kw or (re.search(r"Instruct", names) is not None and not on))
    # LAUNCHER-1464 (trap 3): a request can turn thinking on or off itself (chat_template_kwargs), and the server cannot see that here. When no server
    # flag (or an Instruct name) fixes the mode and the card's thinking and non-thinking values differ, only the values both modes share are set
    # (Qwen: top-k 20, min-p 0); temperature and top-p are left to llama.cpp's defaults or the request. --agent follows the same rule.
    unknown = not off and not on and "nothink" in modes
    mode = "nothink" if off and "nothink" in modes else ("code" if agent and "code" in modes else "think")
    if unknown:
        cols = list(zip(*modes.values()))                       # one column per sampling field, one entry per mode
        shared = tuple(c[0] if all(x == c[0] for x in c) else None for c in cols)
    gguf = {"temp", "top_p", "top_k", "min_p"} & set(meta.get("sampling") or {})
    args, kept, left = [], [], ""
    for i, ((key, flags), v) in enumerate(zip(SAMPLING_FLAGS, modes[mode])):
        if unknown and key not in SAMPLING_NOT_DEFAULT:
            v = shared[i]
        if v is None or any(a == f or a.startswith(f + "=") for a in extra for f in flags):      # `--temp 0.2` and `--temp=0.2`
            continue
        if key in SAMPLING_NOT_DEFAULT:
            if v > 0:
                left = (f"the card's presence penalty {v:g} is not set as a server default (llama-server would apply it to every request that leaves "
                        f"the field out, a temperature-0 one included): send presence_penalty {v:g} in the request, or pass --presence-penalty {v:g} "
                        f"after --, if long answers loop")
            continue        # (a GGUF cannot carry it: llama.cpp reads general.sampling.penalty_last_n / penalty_repeat only, so `gguf` has no presence key)
        if key in gguf:
            kept.append(key.replace("_", "-"))
            continue
        args += [flags[0], f"{v:g}"]
    if not args and not left:
        return [], None
    # the fields the modes do not share, named from `shared` (second critic, finding 4: not a fixed "temperature and top-p")
    differ = [LLAMA_SAMPLING_DEFAULTS[fl[0]] for (key, fl), v in zip(SAMPLING_FLAGS, shared if unknown else ()) if v is None and fl[0] in LLAMA_SAMPLING_DEFAULTS]
    why = ("thinking or not is decided per request, so only the values the card's modes share; "
           + (f"{' and '.join(d.rsplit(' ', 1)[0] for d in differ)} {'is' if len(differ) == 1 else 'are'} left to llama.cpp ({' / '.join(d.rsplit(' ', 1)[1] for d in differ)}) "
              "or the request; " if differ else "")
           + "--reasoning on|off after -- fixes the mode and sets its card values"
           + ("; with --agent, --reasoning on gives the card's precise-coding values" if agent and "code" in modes else "") if unknown else
           {"think": "thinking", "nothink": "non-thinking", "code": "thinking, its precise-coding values for --agent"}[mode])
    if not args:        # every other value is yours or the GGUF's: the note about the presence penalty is still said (LAUNCHER-1462 plan review, finding 1)
        return [], f"njae: sampling ({label} model card, {why}): {left}{fam_note}; --no-sampling-defaults turns this line off"
    # LAUNCHER-1464 (trap 1): llama-server uses these for every request that leaves a field out, so such answers differ from plain llama.cpp's
    return args, (f"njae: sampling from the {label} model card ({why}): {' '.join(args)}"
                  + (f"; {', '.join(kept)} from the GGUF" if kept else "") + (f"; {left}" if left else "") + fam_note
                  + "; these are server defaults: a request that leaves a field out gets them, so its answers differ from plain llama.cpp's "
                  f"({', '.join(LLAMA_SAMPLING_DEFAULTS[f] for f in args[::2] if f in LLAMA_SAMPLING_DEFAULTS)}); requests that send their own values win; "
                  "--no-sampling-defaults or --exact turns it off")


def sampling_args(off, agent, model, extra):
    """sampling_decide() on the model's header; says what it set in one line."""
    if off:
        return []
    try:
        planner_path()
        from gguf_plan import sampling_meta
        # LAUNCHER-1464: llama-server also takes these from LLAMA_ARG_* variables; a setting there counts as yours (no card value over it, and the thinking mode is known)
        # every alias counts (critic finding 2: `-rea off` after -- with LLAMA_ARG_REASONING=on set made the card's thinking values win over the flag)
        env_flags = [x for fl, e in ((("--reasoning", "-rea"), "LLAMA_ARG_REASONING"), (("--reasoning-budget",), "LLAMA_ARG_THINK_BUDGET"),
                                     (("--chat-template-kwargs",), "LLAMA_ARG_CHAT_TEMPLATE_KWARGS"), (("--temp", "--temperature"), "LLAMA_ARG_TEMPERATURE"),
                                     (("--top-p",), "LLAMA_ARG_TOP_P"), (("--top-k",), "LLAMA_ARG_TOP_K"), (("--min-p",), "LLAMA_ARG_MIN_P"),
                                     (("--presence-penalty",), "LLAMA_ARG_PRESENCE_PENALTY"))
                     if not any(t.split("=", 1)[0] in fl for t in extra) and os.environ.get(e) for x in (fl[0], os.environ[e])]
        args, why = sampling_decide(sampling_meta(model), model, extra + env_flags, agent)
    except Exception as e:      # LAUNCHER-1234 row 14: said, not silent (the model-card sampling defaults are skipped)
        say(f"njae: could not read the model's sampling defaults ({type(e).__name__}: {e}): none are added", err=True)
        return []
    if why:
        say(why)
    return args


_QUANT_TOKEN = re.compile(r"(ud|gsq|i?q\d+|tq\d+|f16|f32|bf16|fp16)")


class MtpArgs(list):
    """mtp_args' result: the --spec-* arguments, and .added = True when the launcher put the MTP flags on (the served-OOM advice then tells --no-mtp from your own settings). The answer travels with the plan; there is no process-global."""
    added = False


def win_request_save(pid, path, timeout=60.0, proc=None):
    """Windows: ask the plugin inside llama-server `pid` to save its usage profile now (named event Local\\moe-cache-save-<pid>; a server on
    Windows is killed, so the save at exit never runs) and wait up to `timeout` s for `path` to change (less if `proc` exits). True when it changed."""
    if not WINDOWS:
        return False
    try:
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)     # own instance: the types set here do not touch ctypes.windll.kernel32
        k.OpenEventW.restype, k.OpenEventW.argtypes = wintypes.HANDLE, [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
        k.SetEvent.restype, k.SetEvent.argtypes = wintypes.BOOL, [wintypes.HANDLE]
        k.CloseHandle.restype, k.CloseHandle.argtypes = wintypes.BOOL, [wintypes.HANDLE]
        h = k.OpenEventW(0x0002, False, f"Local\\moe-cache-save-{pid}")     # EVENT_MODIFY_STATE
        if not h:
            return False
        before = os.path.getmtime(path) if path and os.path.isfile(path) else None
        k.SetEvent(h)
        k.CloseHandle(h)
        t = time.time()
        while time.time() - t < timeout:
            if path and os.path.isfile(path) and (before is None or os.path.getmtime(path) > before):
                return True
            if proc is not None and proc.poll() is not None:
                break
            time.sleep(0.25)
    except Exception:
        pass
    return False

def keep_awake(cmd, allow_sleep=False, say=None):
    """Keep the machine from sleeping while the server runs, without changing any power setting (idea I47: the PC slept for 7 minutes in the middle of a
    benchmark). Windows: a power request on this process (SetThreadExecutionState, ES_CONTINUOUS | ES_SYSTEM_REQUIRED; the display may still turn off);
    Linux: a helper holds `systemd-inhibit --what=sleep:idle` while the server runs (ends with the launcher, however it ends); skipped quietly when
    systemd-inhibit is missing or logind refuses. --allow-sleep / NJAE_ALLOW_SLEEP=1 turn it off. Returns (cmd, release, note); note is the
    start-up line, or "" when nothing was done. On Linux the lock is checked on a background thread (the server never waits for it): the thread says the
    line through `say` (default: stderr) once the lock is listed; the release function carries `.done` (an Event, set when the check ended) and `.held`."""
    if allow_sleep or os.environ.get("MOE_CACHE_ALLOW_SLEEP") in ("1", "true", "yes"):
        return cmd, (lambda: None), "njae: the machine may sleep while the server runs (--allow-sleep)"
    if WINDOWS:
        try:
            import ctypes
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.SetThreadExecutionState.restype = ctypes.c_uint32
            k.SetThreadExecutionState.argtypes = [ctypes.c_uint32]
            if not k.SetThreadExecutionState(0x80000001):            # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
                return cmd, (lambda: None), ""
            return cmd, (lambda: k.SetThreadExecutionState(0x80000000)), \
                "njae: keeping the PC awake while the server runs (no power setting changed; --allow-sleep to allow sleep)"
        except Exception:
            return cmd, (lambda: None), ""
    inh = shutil.which("systemd-inhibit")
    if sys.platform.startswith("linux") and inh:
        # the lock is held by a helper (`systemd-inhibit ... cat`) whose stdin is a pipe from this process: it ends when we release it, and also
        # when the launcher dies by any means (the pipe closes). llama-server itself is not wrapped (systemd-inhibit forks its command: pid, signals
        # and exit code would no longer be llama-server's)
        try:
            h = subprocess.Popen([inh, "--what=sleep:idle", "--who=moe-cache", "--why=llama-server is running", "--mode=block", "cat"],
                                 stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            return cmd, (lambda: None), ""
        # F1: say() reads the caller's thread-local quiet / notes (_TL); the check thread is another thread, so it gets a copy of them (taken here, set in
        # the thread: nothing slow on the start path)
        tl_notes, tl_quiet, tl_say = list(getattr(_TL, "notes", ())), getattr(_TL, "quiet", 0), say
        def out(m, err=False):
            _TL.notes, _TL.quiet = tl_notes, tl_quiet
            if tl_say is None or tl_say is globals()["say"]:
                globals()["say"](m, err=err)
            else:
                tl_say(m)                                  # a caller's own collector (tests)
        stop, done, st = threading.Event(), threading.Event(), {"held": False}

        def end_helper(wait=5):
            try:
                h.stdin.close()
            except Exception:
                pass
            try:
                h.wait(timeout=wait)
            except Exception:
                h.kill()
                try:
                    h.wait(timeout=5)
                except Exception:
                    pass

        def watch():
            """LAUNCHER-1967 (rule 8): the helper can stay alive past a fixed short look and then fail or stall without taking the lock (CI quick
            52831029949 said 'keeping the machine awake' and no lock was ever listed in 20 s). So the line is said only once the lock is listed, and a helper
            that never registers is closed and killed. This runs beside the server: startup never waits for it."""
            try:
                t0, listed = time.time(), None
                while not stop.is_set():
                    if h.poll() is not None:
                        end_helper(0.0)                           # refused (logind): quiet, as before; its stdin pipe is closed too (F4)
                        return
                    listed = _inhibit_listed(inh, h.pid)
                    if listed or (listed is None and time.time() - t0 >= 0.3):      # an unreadable list: trust a live helper
                        st["held"] = True
                        if not stop.is_set():
                            out("njae: keeping the machine awake while the server runs (systemd-inhibit; no power setting changed; --allow-sleep to allow sleep)")
                        return
                    if time.time() - t0 >= 3.0:
                        if listed is False:
                            out("njae: note: systemd-inhibit is running but its lock is not listed (a changed list format?); the machine may sleep while the server runs", err=True)
                        end_helper(0.0)
                        return
                    stop.wait(0.1)
            finally:
                done.set()

        threading.Thread(target=watch, name="njae-keep-awake", daemon=True).start()

        def release():
            stop.set()
            end_helper()
        release.done, release.held = done, st
        return cmd, release, ""
    return cmd, (lambda: None), ""


def _inhibit_listed(inh, pid):
    """True / False: is a lock held by process `pid` in `systemd-inhibit --list`? None when the list cannot be read (then the caller trusts a live helper)."""
    try:
        r = subprocess.run([inh, "--list", "--no-pager"], capture_output=True, text=True, timeout=3)
    except Exception:
        return None
    if r.returncode != 0:
        return None
    for line in r.stdout.splitlines():
        if "llama-server is running" in line:
            m = re.match(r"\S+\s+\d+\s+\S+\s+(\d+)\s", line)
            if m and int(m.group(1)) == pid:
                return True
    return False


# LAUNCHER-001: plugin lines that mean a long-prompt block ran the slow way. One plain sentence per kind, the first time it shows up in the server's output.
# The plugin's own lines stay as they are (src/mc_backend.inl); a CPU block took about 22 s instead of 9 s on the PC (handover n23, Flash-Next, 128k prompt).
SLOW_PATH_LINES = [
    ("no-mem", re.compile(r"a long-prompt block needs (\d+) MiB of GPU memory but only (\d+) MiB are free")),
    ("no-op", re.compile(r"the GPU backend does not support .* such expert blocks stay on the CPU")),
    ("no-ram", re.compile(r"a long-prompt block would upload whole expert tensors with experts not in RAM: it stays on the CPU")),
    ("alloc", re.compile(r"could not allocate GPU memory for a long-prompt block: blocks stay on the CPU for \d+ graphs")),
    ("no-pin", re.compile(r"no pinned host buffer for the long-prompt block")),
]


SLOT_PURGE_RE = re.compile(r"purging slot (\d+) with (\d+) tokens")


def slot_purge_note(line):
    """One plain sentence (once per server) when llama-server pushed an idle conversation out of the context (LAUNCHER-1462 side bug 3), else None.
    llama-server's slots (4 by default) share ONE pool of --ctx cells; when a new conversation lands on another slot while an idle one still holds its tokens
    (idle slots are cleared at the start of a new task only with a prompt cache; --cache-ram 0 turns that off), the pool runs out part way through the new
    prompt: llama-server prints "failed to prepare attention ubatches / failed to find a memory slot", purges the idle slot and retries the same batch.
    Laptop repro 2026-12-10 (Qwen3.6-35B-A3B, ctx 52224, --cache-ram 0, two different 31k prompts): exactly those lines, and every request finished normally."""
    m = SLOT_PURGE_RE.search(line)
    if not m:
        return None
    return ("njae: note: the 'failed to find a memory slot' / 'purging slot' lines above are llama-server's normal recovery, not a crash: its slots "
            f"share the one --ctx pool, so it dropped an idle conversation (slot {m.group(1)}, {m.group(2)} tokens) to make room and carried on with this "
            "request. That conversation is processed again if it comes back. One conversation at a time: -- -np 1 gives it the whole context")


def slow_path_note(line):
    """(kind, one plain sentence) when a server output line says a long-prompt block took the slow way, else None."""
    for kind, rx in SLOW_PATH_LINES:
        m = rx.search(line)
        if not m:
            continue
        if kind == "no-mem":
            need, free = int(m.group(1)), int(m.group(2))
            short = need - free
            return kind, (f"njae: slow path: a long-prompt block ran on the CPU because the GPU had {free} MiB free and it needs {need} MiB"
                          + (f" (short by {short} MiB: close programs that use the GPU, or --vram / --moe-cache-mib a little lower)" if short <= 64 else
                             " (close programs that use the GPU, or lower --vram / --moe-cache-mib to leave room)")
                          + "; a block on the CPU took about 22 s instead of 9 s in our 128k-prompt measurement")
        return kind, {
            "no-op": "njae: slow path: this GPU backend cannot compute some expert weights, so those blocks of a long prompt run on the CPU (slower prompts, answers are the same)",
            "no-ram": "njae: slow path: a long-prompt block stays on the CPU because its experts are not in RAM (a bigger --ram or a smaller context lets the GPU do it)",
            "alloc": "njae: slow path: the GPU would not give memory for a long-prompt block, so the next blocks run on the CPU for a while (free GPU memory: close programs that use it)",
            "no-pin": "njae: slow path: no pinned host memory for the long-prompt block's result, so it is read back the plain way (a little slower, answers are the same)",
        }[kind]
    return None


GPU_OOM_RE = re.compile(r"ErrorOutOfDeviceMemory|Device memory allocation .* failed|cudaMalloc failed|CUDA error: out of memory|hipMalloc failed|"
                        r"(failed to allocate|unable to allocate) (Vulkan|CUDA|ROCm|HIP|SYCL)\w* (compute )?buffer|failed to allocate buffer for MoE cache", re.I)


# llama.cpp's own abort when its scheduler's hash set is full ("ggml-impl.h:330: fatal error", ggml_backend_sched_split_graph, found in llama.cpp's --fit probe):
# seen on the stock server too, with a q8_0 K and V cache on Granite 1B, at any context (2026-11-07). The launcher's q8_0 default from 128k on made it look like a 131072 crash.
GGML_ABORT_RE = re.compile(r"ggml-impl\.h:\d+: fatal error")


def kv_retry_cmd(cmd):
    """The command for the one f16 retry after llama.cpp aborted at load with a quantized KV cache this launcher chose: every -ctk / -ctv (long form too) whose type is not f16
    is dropped, so llama.cpp's f16 default applies to K and V alike. -> (new command, "K q8_0 / V q4_0"-style words for what was dropped), or (cmd, "") when there is nothing to
    drop. The KV ladder (LAUNCHER-1063) also picks K q8_0 / V q4_0 and q4_0 / q4_0: dropping only q8_0 values left V at q4_0 in the first case (a retry with f16 / q4_0, announced as
    f16) and changed nothing in the second (no retry at all). (Written by the outside review of 7c3d024; the caller only asks when the launcher chose the types.)"""
    names = {"-ctk": "K", "--cache-type-k": "K", "-ctv": "V", "--cache-type-v": "V"}
    new, was, i = [], {}, 0
    while i < len(cmd):
        if cmd[i] in names and i + 1 < len(cmd) and cmd[i + 1] != "f16":
            was[names[cmd[i]]] = cmd[i + 1]
            i += 2
            continue
        new.append(cmd[i])
        i += 1
    if not was:
        return list(cmd), ""
    return new, " / ".join(f"{k} {was[k]}" for k in ("K", "V") if k in was)


def oom_replan_free(a, tf, mm_bytes=0):
    """LAUNCHER-1182 (b)+(c): the free figure and reserve of the out-of-memory re-plans (the MoE re-plan and the cache fallback), from the fresh reading tf = (total, free) bytes taken
    after the failed load: the measured room when it is the smaller figure (Windows AMD / Intel; the driver's figure overstates the real room, LAUNCHER-1133), the same order as the
    plan's (gguf_plan.plan_free_bytes). Reserve: the user's --gpu-margin as given; on the room the 1.0 GB retry floor (2 GB with --leave-room) and no desk reserve on top (the room
    keeps the other programs' memory and its growth reserve); else the fresh desk reserve, at least 1.0 GB (2 with --leave-room). Returns (free bytes, reserve GB)."""
    from gguf_plan import plan_free_bytes, desk_reserve_gb
    mmb = ((mm_bytes + MMPROJ_VRAM_HEADROOM) if mm_bytes else 0) + int(getattr(a, "ngram_moe_bytes", 0) or 0)          # DEFAULTS-1703: + the MoE n-gram buffers; LAUNCHER-1324: the vision projector's weights and compute buffer, as gpu_room_inputs takes them off the plan's figure
    free, from_room = plan_free_bytes(tf[1], getattr(a, "room_gib", None), mmb)
    floor = max(1.0, LEAVE_ROOM_VRAM_GB if a.leave_room else 0)
    if a.gpu_margin is not None:
        return free, a.gpu_margin * 2**30 / 1e9
    return free, floor if from_room else max(desk_reserve_gb(*tf)[0], floor)


def dense_retry_free(a, machine, ls, mm_bytes=0, raw_out=None):
    """LAUNCHER-1324: the free GPU bytes for the dense out-of-memory retry: the user's own --vram (a.vram_user; a.vram may be the launcher's first Windows reading at plan time, stale
    after the failed load), else a fresh reading (the machine's, on Windows AMD / Intel llama-server's own free MiB with ttl=0), minus the vision projector's share as the plan took it."""
    user = getattr(a, "vram_user", a.vram)
    free = float(user) * 2**30 if user else None
    if free is None:
        try:
            free = machine.free_vram_bytes()
        except Exception:
            free = None
    if free is None and WINDOWS:
        g = pick_gpu_full(list_devices(ls, ttl=0))       # (device, name, free MiB, total MiB): the FREE figure is g[2], not the total g[3]
        free = g[2] * 2**20 if g and g[3] > 0 else None
    if raw_out is not None:
        raw_out.append(free)          # before the projector's share: what the retry line says is free now
    if free and mm_bytes:
        free = max(free - (mm_bytes + MMPROJ_VRAM_HEADROOM), 0.0)
    return free


def retry_free_source(machine):
    """LAUNCHER-1324: the source label of the fresh reading an out-of-memory re-plan used (so the 0.40 / 0.08 GiB gap matches the plan's): llama-server's own figure on Windows,
    else the machine's reading (nvidia-smi-free, nvidia-smi, amd-sysfs). Never the plan's label: with the user's --vram that is "user", but the retry reads the card again."""
    return "llama-server" if WINDOWS else (machine.free_vram_source() if hasattr(machine, "free_vram_source") else None)


def cache_fallback_cmd(cmd, n_cpu_moe, ub=None):
    """LAUNCHER-1200: llama-server could not load with the cache the LAUNCHER chose (--gpu-cache auto / MIB, also the default): the same command without --moe-cache-mib, with the
    static plan (n_cpu_moe expert layers on the CPU, a smaller -ub when the static plan needs it). None when the command has no cache flag."""
    if "--moe-cache-mib" not in cmd or "--n-cpu-moe" not in cmd:
        return None
    new = list(cmd)
    i = new.index("--moe-cache-mib"); del new[i:i + 2]
    new[new.index("--n-cpu-moe") + 1] = str(n_cpu_moe)
    if ub and "-ub" in new and int(ub) < int(new[new.index("-ub") + 1]):
        new[new.index("-ub") + 1] = str(ub)
        if "-b" in new:
            new[new.index("-b") + 1] = str(max(int(ub), 2048))
    return new


def cache_fallback_retry(cmd, tf, tuned, tune_free, record_fail):
    """LAUNCHER-1200: the command for the one start without the launcher's GPU expert cache, or None (with one line saying why). tf = (total, free) GPU bytes read just now, or None;
    tune_free(tf) -> (n_cpu_moe, ub) of the plan without a cache for that free memory; tuned = the start's plan (its static layers and ub are used when tf is None);
    record_fail(mib, free_mib) -> True when the failed size was stored (only called with a free-memory reading: without one a later change could not be told from this failure)."""
    n_new = ub_new = None
    if tf:
        n_new, ub_new = tune_free(tf)
        free_txt = f"{tf[1] / 2**30:.1f} GiB free now"
    else:                                   # free memory cannot be read: the plan's own static answer (made with the free memory of the start, at the plan's own -ub)
        st = (tuned or {}).get("static_n_cpu_moe")
        if st is not None:
            n_new, ub_new = int(st), (tuned or {}).get("ub")
        free_txt = "free GPU memory unknown now, using the plan's static layers"
    new = cache_fallback_cmd(cmd, n_new, ub_new) if n_new is not None else None
    if not new:
        say("njae: llama-server could not load with the GPU expert cache and no plan without it could be made (no free-memory reading, no static plan, or no --n-cpu-moe in the command): "
            "no second try. Use --gpu-cache off or a smaller --gpu-cache", err=True)
        return None
    mib = int(arg_after(cmd, "--moe-cache-mib"))
    saved = bool(tf) and record_fail(mib, tf[1] / 2**20)
    say(f"njae: llama-server could not load with the GPU expert cache of {mib} MiB (not enough free GPU memory; {free_txt}): starting again once without "
        f"the cache, with {n_new} layers of experts on the CPU." + (" The next start plans a smaller cache or none." if saved else "") + " --gpu-cache off keeps it off", err=True)
    return new


def cache_oom_decision(cmd, launcher_cache, exact, engine):
    """LAUNCHER-1200: what the out-of-memory retry does with a command that has llama.cpp's GPU expert cache (--moe-cache-mib): "fallback" = start once without it (the cache is the
    launcher's own choice, not --exact, the stock engine: with the plugin the cache needs NJAE_GPU_CACHE in the environment too); "refuse" = your own cache flag, --exact or the
    plugin engine: no retry at all, the old retry would keep the cache and fail again; None = no cache in the command, the older retries apply."""
    if "--moe-cache-mib" not in cmd:
        return None
    return "fallback" if (launcher_cache and not exact and engine != "plugin") else "refuse"


def shrink_known_fail(gcmib, fail_mib):
    """The cache size (MiB) to plan after a recorded failure of fail_mib: unchanged below it, else 15 % under it in steps of 64 MiB, 0 (no cache) under 1536 MiB."""
    if not fail_mib or gcmib < fail_mib:
        return gcmib
    n = int(fail_mib * 0.85) // 64 * 64
    return n if n >= 1536 else 0


def kv_key(cmd):
    """The KV cache types of a command as the cache-failure record keys them (the one place, for saving and looking up)."""
    k, v = kv_given(cmd)              # flags, else LLAMA_ARG_CACHE_TYPE_K / _V (DeepSeek c203654e note 3)
    return (k or "f16", v or "f16")


def plan_known_cache(gcmib, st, auto_mib=None):
    """The cache size (MiB) to plan given the failure record st ({"fail_mib", "fails", "ok_mib"}, see load_record.lookup_cache_fail) and the tuner's own size from today's free
    memory (auto_mib, may be None): unchanged under the failed size; 0 (no cache) after two failures in a row; else the size that loaded before, else 15 % under the failed
    one, never over the tuner's size."""
    if not st or gcmib < st["fail_mib"]:
        return gcmib
    if st.get("fails", 1) >= 2:
        return 0
    n = st["ok_mib"] if st.get("ok_mib") else shrink_known_fail(gcmib, st["fail_mib"])
    if n and auto_mib and auto_mib > 0:
        n = min(n, auto_mib // 64 * 64)
    return n if n >= 1536 else 0


def apply_cache_record(a, cmd, machine, ls, model, ctx, tuned):
    """LAUNCHER-1200: on the FINAL command (so the KV types are the ones the load will use), a cache size that failed to load here before is planned smaller or dropped.
    Edits cmd in place and returns the new size (MiB, 0 = no cache) or None when nothing changed. The record is not trusted when more GPU memory is free now than after the failure."""
    if "--moe-cache-mib" not in cmd or not LAUNCHER_CACHE[0]:
        return None
    rid = cache_record_ident(a, machine, ls, model)
    if not rid:
        return None
    try:
        cur = int(arg_after(cmd, "--moe-cache-mib"))
        st = rid[0].lookup_cache_fail(CACHE_DIR, rid[1], rid[2], rid[3], int(arg_after(cmd, "-c", "--ctx-size") or ctx), kv_key(cmd), "stock", free_now_mib=getattr(a, "plan_free_mib", None))
    except Exception:
        return None
    new = plan_known_cache(cur, st, (tuned or {}).get("gpu_cache_mib"))
    if not st or new == cur:
        return None
    if new:
        cmd[cmd.index("--moe-cache-mib") + 1] = str(new)
    else:
        static = (tuned or {}).get("static_n_cpu_moe")
        nc = cache_fallback_cmd(cmd, static, (tuned or {}).get("ub")) if static is not None else None      # the static plan was made at the plan's own -ub
        if not nc:
            return None                          # no static plan to fall back to: the cache stays, the out-of-memory retry decides at load
        cmd[:] = nc
        LAUNCHER_CACHE[0] = False
    say(f"njae: a GPU expert cache of {st['fail_mib']} MiB did not load here before (out of GPU memory; {st['fails']} failed start(s)): " + (f"planning {new} MiB instead" if new else "no cache this time"))
    return new


def cache_record_ident(a, machine, ls, model):
    """(load_record module, GPU identity, llama.cpp build id, model id) for the cache-failure record, or None (record off, --vram given, something unknown). Never raises."""
    try:
        if not load_record_on() or getattr(a, "vram_user", a.vram):
            return None
        planner_path()
        import load_record as lr
        gid = (machine.gpu_identity() if hasattr(machine, "gpu_identity") else "") or getattr(a, "plan_gpu_ident", "")
        build, mid = lr.build_id(ls), lr.model_id(model)
        return (lr, gid, build, mid) if (gid and build and mid) else None
    except Exception:
        return None


def _floor_user_ub(a, extra):
    """True when the micro-batch is the user's own: a --ub / --ubatch-size they gave (after `--`), a.ub set (not "auto"), or a mode they asked for that sets its
    own -ub (--fast, --approx, --long-prompt). The ONE test for it: _floor_compare and the LAUNCHER-1861 (a) fixed--ub re-plan guard (floor_fixed_ub_guard below,
    called from _floor_plan_checked in mcinc_loopfloor.py) ask through this helper, so the two cannot drift apart (the guard used to copy _floor_compare's
    expression term by term)."""
    return (str(getattr(a, "ub", "auto")) != "auto" or any(x in ("-ub", "--ubatch-size") for x in extra)
            or bool(getattr(a, "fast", None)) or bool(getattr(a, "approx", None)) or bool(getattr(a, "long_prompt", False)))


def floor_fixed_ub_guard(pin, plan, v2, re_notes, replan, a, extra, a0, x0, twin):
    """LAUNCHER-1861 (a), rule 8 (the owner's PC, RX 9070 XT 16 GB, Qwen3.6-35B-A3B UD-IQ3_XXS, 64k, two of four starts): the pin's cap can be lost on the way to
    the -ub decision (there both re-plans came back at -ub 4096 above the twin's 2048 and the launcher ran the NOT MET plan: about 1 GB spilled into shared GPU
    memory, the prompt time doubled). Whatever loses the cap, the plan is made ONCE more with the micro-batch FIXED at the twin's -ub (replan's ub_fixed, the
    launcher's own --ub path, so it cannot be lost the same way), and taken only when it holds the cap without more CPU expert layers than the kept plan; else
    the kept plan stays, its NOT MET line stays true and the options are restored (plan.a / plan.extra are the live objects, so a dropped trial puts them back,
    as _floor_offset_plan does). Your own -ub is never touched: the same _floor_user_ub test _floor_compare uses, read on a0 (the floor's own fixed -ub is not
    "yours"). Called from _floor_plan_checked (mcinc_loopfloor.py) between the re-plan and the room note; returns (plan, v2, re_notes), unchanged when the guard
    does not fire."""
    import copy
    if "ub_max" in pin and isinstance(v2["ours"][1], int) and v2["ours"][1] > pin["ub_max"] and not _floor_user_ub(a0, x0):
        keep_a, keep_x = copy.deepcopy(a.__dict__), list(extra)
        taken = False
        try:
            plan_f, notes_f = replan(dict(pin, ub_fixed=pin["ub_max"]))
            v_f = _floor_compare(a0, x0, plan_f, twin)
            if v_f["ours"][1] is not None and v_f["ours"][1] <= pin["ub_max"] \
                    and (v_f["ours"][0] is None or v2["ours"][0] is None or v_f["ours"][0] <= v2["ours"][0]):
                v_f["notes"].append(f"the re-plan kept -ub {v2['ours'][1]} above llama.cpp's {pin['ub_max']}; planned again at -ub {pin['ub_max']}")
                plan, v2, re_notes = plan_f, v_f, notes_f
                taken = True
        except Exception as e:
            v2["notes"].append(f"the re-plan at llama.cpp's -ub {pin['ub_max']} was not taken: it failed ({type(e).__name__}: {e})")
        if not taken:
            a.__dict__.clear(); a.__dict__.update(keep_a)      # not taken (or it failed): the kept plan stays, and its options never see the floor's own -ub
            extra[:] = keep_x
    return plan, v2, re_notes


OLD_NEARLY_PLUGIN = "the plugin's own plan"      # critic d695ef90 N2: one constant for floor_line (mcinc_loopfloor.py) and old_nearly_adopted


def old_nearly_adopted(plan):
    """Rule 8 (Codex 12-28): where the floor cannot hold llama.cpp's placement, _floor_plan re-plans with the nearly-fits rule, which can keep the plugin (its own plan,
    within the measured 7/4 CPU-layer ratio, LAUNCHER-1675) or give plain llama-server. The floor record and line name the engine that plan really runs:
    (floor["adopted"], the floor line's "took llama.cpp's own ..." text). It used to say plain llama-server in both cases."""
    if getattr(plan, "engine", None) == "plugin":
        return OLD_NEARLY_PLUGIN, OLD_NEARLY_PLUGIN + " instead (the nearly-fits rule: its CPU layers within the measured 7/4 ratio)"
    return "plain llama-server", "plan on plain llama-server (the nearly-fits rule)"


# Rule 6 (owner 12-21 "Yes, all ON"): every built speed feature is ON for users where its own check passes, prints one line at start and has its own off flag;
# --exact turns all of them off. tests/launch_flow_test.py (case default_plan_features_test) reads this list: a *_DEFAULT_ON constant that is not here, a feature without a CLI off
# flag or without its start line in this file, or a plan that prints a feature's ON line under its off flag or --exact, fails CI.
#   name: what it is; const: its *_DEFAULT_ON switch (None: decided per model or machine); flag: its own off flag; on: the start line when it is on (regex
#   on one "moe-cache: ..." line); env: the old environment switch the flag sets (None: the flag is read directly)
FEATURE_OFF_FLAGS = {          # flag -> (argparse dest, the environment switch the feature reads, its off value)
    "--no-loop-compact": ("no_loop_compact", "MOE_CACHE_LOOP_UB", "dense"),
    "--no-dense-margin": ("no_dense_margin", "MOE_CACHE_DENSE_SPILL_MARGIN", "0"),
    "--no-autotune": ("no_autotune", "MOE_CACHE_NO_AUTOTUNE", "1"),
}
SPEED_FEATURES = (
    {"name": "MTP drafting", "const": None, "flag": "--no-mtp", "on": r"^njae: MTP on:"},      # the decision line; "MTP on by the per-machine forecast" / "MTP on (dense): ..." are notes beside it
    {"name": "n-gram drafting", "const": "NGRAM_DEFAULT_ON", "flag": "--no-ngram", "on": r"^njae: n-gram drafting on\b"},
    {"name": "hand-over (decode graphs handed to the plugin)", "const": "HANDOVER_DEFAULT_ON", "flag": "--no-handover", "on": r"^njae: hand-over ON\b"},
    {"name": "looped-model compact bias", "const": "LOOP_COMPACT_DEFAULT_ON", "flag": "--no-loop-compact", "on": r"^njae: micro-batch -ub \d+ for the looped model \(source: (?:compact-bias default|the compact-bias micro-batch|MOE_CACHE_LOOP_UB=compact)"},
    {"name": "dense spill margin", "const": "DENSE_MARGIN_DEFAULT_ON", "flag": "--no-dense-margin", "on": r"^njae: dense model at \d+k: the plan needs .* so llama\.cpp would place everything"},
    {"name": "never-slower floor", "const": "FLOOR_DEFAULT_ON", "flag": "--no-floor", "on": r"^njae: floor: placement, -ub and KV at least llama\.cpp's own plan"},
    {"name": "long-prompt mode (-ub 4096)", "const": None, "flag": "--no-long-prompt", "on": r"^njae: long-prompt mode \(the default"},
    {"name": "auto-tune", "const": None, "flag": "--no-autotune", "on": r"^njae: auto-tune: (?:first start for this model|--retune: measuring again|cached result\b)"},
    {"name": "pinning to the performance cores", "const": None, "flag": "--no-pin", "on": r"^njae: hybrid CPU(?:, dense model)?: (?:pinning llama-server threads|\d+ decode threads)"},
    {"name": "expert executor on efficiency cores", "const": None, "flag": "--no-ecores", "on": r"^njae: expert executor will also use \d+ efficiency cores"},
)
