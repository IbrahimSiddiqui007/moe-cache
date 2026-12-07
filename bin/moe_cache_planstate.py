"""TOOLS-1419: what the launch stages work out while they plan, in one declared place. The parsed options (`a`) hold what the user asked for (a few stages
still fill in an option the user left open, such as the context); everything the launcher derives is here, one per options object: plan_state(a).
A name that is not declared below cannot be stored, so a typo fails instead of silently reading the default somewhere else."""

UNSET = object()          # vram_user: "the GPU stage has not run", which reads as the --vram option itself (user_vram)


class PlanState:
    # the model and the engine choice
    model_type = None
    api_stock = None
    ctx_from_pick = False
    forced_plugin_fits = False
    partial_offload = False
    prompt_offload = False
    cuda_listing = False
    vulkan_listing = False
    # the GPU memory the placement planned with
    vram_user = UNSET
    plan_facts = None
    plan_free_mib = None
    plan_free_source = None
    plan_gpu_ident = ""
    plan_lib_nocap = False
    plan_plugin = True
    plan_ub = None
    room_gib = None
    room_used_gib = None
    walk_floor = None
    # looped models
    _loop_compact = None
    loop_armed = False
    loop_switched = False
    loop_no_switch = False
    loop_locked = False
    loop_ub_over = False
    loop_wide_ok = False
    loop_opo = None
    loop_cpu_loop = None
    loop_min_batch = None
    # long prompts
    lp_explicit = False
    lp_kv = False
    lp_retune = False
    lp_with_fast = False
    min_tokens_64 = False
    # approximate modes
    approx_info = None
    approx_kv = False
    approx_spec = False
    # KV type and dense models
    kv_nofit = None
    dense_kv = False
    dense_kv_types = None
    dense_spill_after_gib = None
    spill_locked = False
    # auto-tune
    autotune_probe = False

    def __setattr__(self, name, value):
        if name not in vars(PlanState):
            raise AttributeError(f"PlanState has no value '{name}': declare it in bin/moe_cache_planstate.py")
        object.__setattr__(self, name, value)


def plan_state(a):
    """The state that belongs to the options object `a` (made on first use; a copy of `a` carries a copy). None: a fresh one with the defaults."""
    if a is None:
        return PlanState()
    st = a.__dict__.get("_plan_state")
    if st is None:
        st = a.__dict__["_plan_state"] = PlanState()
    return st


def user_vram(a):
    """The user's own --vram: a.vram may by now be the launcher's first reading (Windows --list-devices, --multi-gpu)."""
    v = plan_state(a).vram_user
    return getattr(a, "vram", None) if v is UNSET else v
