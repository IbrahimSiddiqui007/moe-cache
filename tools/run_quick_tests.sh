#!/bin/bash
# The model-free test set, in ONE place (AUD-087). quick.yml calls this; so does a contributor before a commit:
#   tools/run_quick_tests.sh            compile check + every test below (needs python3 and bash; node for ui_test)
#   tools/run_quick_tests.sh --list     print the test names
#   tools/run_quick_tests.sh -j N       N tests at once (default 4 locally, 1 in CI; -j auto = one per CPU; owner E-418)
# A PY_TESTS word `suite_test:case` is one case of tests/suite_test.py (CLEANUP-1882; tests/suite_loader.py: `--list` names the cases, `--case NAME` runs one; the
# script fails when a suite has a case not listed here or a listed case is missing). A new tests/*_test.py must be added to PY_TESTS (or to NOT_QUICK with a reason): the script fails on a test file it does not know,
# so a test cannot be written and then never run.
# The C++ checks (plugin syntax with both header sets, most tests/*.cpp) stay in quick.yml's "Plugin syntax" step: they need g++ and ggml headers only.
# CPP_TESTS below are standalone programs (no ggml) that this script compiles and runs itself, so a contributor runs them before a commit.
cd "$(dirname "$0")/.." || exit 1
# CLEANUP-1736: tests that build a GGUF of 1 MiB or more must not write into the developer's real ~/.cache (the GGUF tensor-table cache);
# gguf_disk_cache_test turns the cache back on inside its own temp folder.
export MOE_CACHE_GGUF_CACHE=0

PY_TESTS="doctor_hw_test:drive_check_test cache_load_test:on_demand_clock_test arch_kit_test cwd_guard_test plan_inputs_test:ub_scale_test quality_gate_test:san_report_test drafting_test:drafting_warmup_test launch_flow_test:ls_build_source_test devices_test:smi_shared_test doctor_hw_test:ls_version_cache_test launch_flow_test:start_check_test expert_scale_wiring_test launch_flow_test:tok_slice_wiring_test launch_flow_test:scale_guard_plan_test exit_signals_test:lazy_import_exit_test exit_signals_test:exit_crash_note_test exit_signals_test:no_core_dump_test drafting_test:mtp_default_test drafting_test:mtp_fit_test doctor_hw_test:long_prompt_ub_check_test ngram_default_test plan_inputs_test:other_build_fit_test dense_kv_test:dense_spill_margin_test dense_kv_test:dense_spill_margin_launch_test handover_default_launch_test devices_test:mmvq_iq_exact_test room_ram_test:headroom_wiring_test launch_flow_test:mmid_tokens_wiring_test bench_flow_test:bugrows_test drafting_test:mtp_layout_autopick_test plan_inputs_test:mtp_budget_test drafting_test:mtp_served_edge_test drafting_test:mtp_cap_test launcher1323_1519_test launch_flow_test:registry_env_test repo_checks_test:ui_contrast_test launch_flow_test:switch_wiring_test launch_flow_test:launcher_fixes_1213_test launch_flow_test:window_wiring_test launch_flow_test:route_prune_weights_wiring_test launch_flow_test:do_reads_serial_wiring_test plan_inputs_test:hybrid_guard_wiring_test sum_claim_wiring_test drafting_test:mtp_weights_test exit_signals_test:kill_children_term_test slot_prune_launch_test setup_job_wiring_test plan_inputs_test:slot_prune_test exit_signals_test:launcher_sigterm_setup_test repo_checks_test:shard_list_one_place_test repo_checks_test:abort_sites_test repo_checks_test:patch0098_balance_test exit_signals_test:watchdog_wiring_test ui_test plan_inputs_test:seg_why_test plan_inputs_test:ub_over_test plan_inputs_test:kv_paths_test plan_inputs_test:kv_types_test kv_keys_test drafting_test:prompt_offload_launcher_test repo_checks_test:check_ggml_headers_test launch_flow_test:fallback_lines_test plan_inputs_test:block_room_test loop_plan_test compute_shape_test inkling_loop_test launch_flow_test:loop_stage_tensor_test nearly_fits_test engine_check_build_test launch_flow_test:exact_defaults_test bench_flow_test:long_prompt_model_test plan_inputs_test:planner_smi_test lan_test launch_flow_test:flip_key_test repo_checks_test:min_python_syntax_test repo_checks_test:text_encoding_test bench_flow_test:bench_key_lookup_test guard_wiring_test security_test bench_report_test bench_record_test windows_run_test:on_demand_test windows_run_test:warm_test desktop_test:amd_kfd_test desktop_test:awake_test ingest_safetensors_test desktop_test:doctor_test planner_win_test:desk_margin_test windows_run_test:oom_retry_test plugin_audit_wiring_test dense_kv_test:dense_swa_test dense_kv_test:dense_place_test bench_flow_test:depth_facts_test quality_gate_test:qg_plugin_base_test launch_flow_test:launcher1537_rocm_test drafting_test:draft_pick_lows_test ub4096_35b_default_test devices_test:placement_readback_test dense_kv_test:dense_spill_ub_test bench_flow_test:long_ctx_probs_test drafting_test:mtp_pin_spec_test lau1765_stop_test devices_test:hybrid_applied_test exit_signals_test:lau1787_break_test exit_signals_test:lau1788_exit_keys_test exit_signals_test:lau1788_exit_live_test lau1744_exit_summary_live_test repo_checks_test:no_handover_test desktop_test:diffusion_test picker_test windows_run_test:gguf_hostile_test pack_test launch_plan_test launch_flow_test:launch_plan_parallel_test plan_inputs_test:plan_file_test planner_win_test:room_test windows_run_test:real_room_test plan_inputs_test:real_room_demand_test room_ram_test:real_room_detect_test dense_kv_test:dense_ffn_learn_test planner_win_test:vram_watch_test planner_win_test:stall_watch_test planner_win_test:vram_watch_wiring_test planner_win_test:env_block_test planner_win_test:load_mode_test planner_win_test:avail_reserve_test doctor_hw_test:preload_ggml_dir_test launch_flow_test:launcher_audit_rows_test launch_flow_test:launcher_audit_fixes_test exit_signals_test:launcher_sigint_hint_test drafting_test:seed_replay_test exit_signals_test:run_plain_child_test plan_inputs_test:ram_cap_decision_test launch_flow_test:model_id_test doctor_hw_test:linux_bundle_test doctor_hw_test:llama_patched_bundle_test heavy_background_test bench_flow_test:bench_orphan_test launch_flow_test:track3_fixes_test bench_flow_test:bench_bugs_1642_test floor_test room_ram_test:room_cliff_test ckpt_reserve_test room_ram_test:deep_ckpt_test room_ram_test:ckpt_reserve_launch_test launch_plan_twin_test launch_plan_contract_test exit_signals_test:cli_entry_test room_ram_test:budget_test cache_load_test:concurrent_test devices_test:cpu_gpu_split_test dense_share_test dense_kv_fit_test cache_load_test:content_id_test room_ram_test:loadmode_fit_test devices_test:gpu_cache_stock_test dense_kv_test:dense_oom_test planner_win_test:commit_guard_test chat_template_fix_test desktop_test:model_folders_test desktop_test:model_parts_test devices_test:multi_gpu_launch_test windows_run_test:multigpu_test launch_flow_test:project_id_test launch_flow_test:redirect_key_test launch_flow_test:plan_rule_test bench_flow_test:pack_verify_joint_test devices_test:gpu_cache_room_test devices_test:head_cpu_test doctor_hw_test:cgroup_test planner_test repo_checks_test:model_links_test public_names_test njae_rename_test repo_checks_test:public_codes_test plan_inputs_test:plan_check_test repo_checks_test:claims_gate_test repo_checks_test:claims_lint_wide_test repo_checks_test:drafting_claims_label_test launch_flow_test:default_plan_features_test repo_checks_test:chainkit_merge_runs_test conversation_bench_test drafting_test:drafting_label_test bench_flow_test:conversation_bench_answers_test conversation_bench_pair_test bench_flow_test:stage0_records_test doctor_hw_test:update_check_test agents_test:autostart_test doctor_hw_test:fill_manifests_test connect_agents_test windows_run_test:connect_check_test windows_run_test:launch_test launch_agent_test room_ram_test:own_cache_test repo_checks_test:build_label_test repo_checks_test:install_sh_test cache_load_test:update_apply_test update_apply_win_test windows_run_test:models_catalogue_test doctor_hw_test:wintool_test launch_flow_test:fast_arg_test launch_flow_test:launch_state_test devices_test:sycl_sysman_test agents_test:agents_state_test repo_checks_test:sanitize_ci_test doctor_hw_test:fetch_test doctor_hw_test:probe_cache_test doctor_hw_test:probe_util_test drafting_test:prefill_opt_test room_ram_test:fit_cache_test launch_flow_test:plan_shell_test doctor_hw_test:doctor_arch_test slow_path_test repo_checks_test:readme_margin_test launch_flow_test:launcher_small_test plan_inputs_test:cpu_only_test hip_hint_test plan_inputs_test:win_memcap_test repo_checks_test:workflow_yaml_test stitch_gguf_test doctor_hw_test:download_test agents_test:agent_guess_test agents_test:chat_images_test cache_load_test:servers_test launch_flow_test:print_systemd_test repo_checks_test:undefined_names_test exit_signals_test:broken_pipe_test include_split_test launch_flow_test:launch_stage_test windows_run_test:autotune_test placement_test load_record_test devices_test:pinned_host_test cache_load_test:load_record_match_test cache_load_test:load_record_stable_test bench_flow_test:ready_gap_test dense_kv_test:kv_plan_fit_test launch_flow_test:engine_pick_test devices_test:user_device_igpu_test plan_inputs_test:other_build_test plan_inputs_test:zero_free_test golden_calls_diff tested_commits_test llama_search_test doctor_hw_test:llama_path_test bench_flow_test:expert_mix_test repo_checks_test:doc_links_test bench_flow_test:stage2_arms_test long_prompt_test approx_test launch_flow_test:preset_test repo_checks_test:win_kit_python_test token_modes_test kv_f16_test desktop_test:monitor_test desktop_test:mini_hw_test windows_run_test:audit_test planner_win_test:hw_win_test planner_win_test:win_counters_test repo_checks_test:rn_blanks_test bench_flow_test:hard_tasks_test launch_flow_test:review_fixes_test plan_inputs_test:qwen4_test repo_checks_test:never_list_test quality_gate_test:quality_gate_window_test exit_signals_test:quality_gate_exit_crash_test quality_gate_test:quality_gate_passthrough_test quality_gate_test:memory_limit_env_test quality_gate_test:qg_server_stop_test room_ram_test:no_mmap_prefetch_env_test devices_test:l3_flags_test room_ram_test:weights_ram_test devices_test:ot_placement_gguf_test bench_flow_test:cache_line_1653_test launch_flow_test:prefill622_wiring_test repo_checks_test:lost_work_check_test launch_flow_test:launcher_traps_test launch_flow_test:passthrough_order_test repo_checks_test:env_bool_lint_test launch_flow_test:plugin_load_test launch_flow_test:llama_flags_test repo_checks_test:public_fixes_test decode_stats_test repo_checks_test:compile_commands_test doctor_hw_test:doctor_machine_test rules_parity_test cache_load_test:sync_counters_test room_ram_test:win_memstatus_test gguf_readers_diff_test repo_checks_test:install_ps1_wiring_test share_ram_test doctor_hw_test:lazy_table_test room_ram_test:idle_keep_env_test share_ram_page_test launch_flow_test:kit_patch_line_test repo_checks_test:k512_kit_check_test devices_test:vk_pipeline_cache_env_test cache_load_test:gguf_disk_cache_test room_ram_test:loadmode_stock_none_test devices_test:hybrid_stepaside_test launch_flow_test:switch_conflict_test devices_test:hybrid_device_test devices_test:block_buft_wiring_test"
SH_TESTS="prefetch_llama_ui_test seed_openmp_license_test prefetch_openmp_test reuse_why_test handover_patches_test quick_runner_test setup_job_win_test pin_module_test reproducible_test apply_llama_patches_test release_gate_test release_src_test set_version_test friend_scrub_test win_launcher_test build_api_test"
CPP_TESTS="multi_col_kernel dio procmem threads ldpreload headroom fallback_note test_switches ctx_size prompt_offload seg_readers gpu_fallback abort lru_rule names devpick ramguard livecap release_rule cat open_hint pack_rule split_ids tok_slice compact_shape expert_scale giveback block_check test_skip warm_plan sum_claim window held prefill_cost iq3_pick"       # PREFILL-172 (GPU error -> CPU result, no half-written state), SERVER-012 (abort callback stops the plugin's chunks) shrink_warn
# tests that exist but are not part of the list above, with the reason
NOT_QUICK="drive_fs_win_test qsa_graft_indexer_test require_node_test preload_crash_test gpu_block_test gpu_squeeze_test split_exact_test handover_scratch_gpu_test handover_hold_gpu_test"      # preload_crash_test: local only (gdb + a built llama.cpp, PLUGIN-1455). The others: run below only when CI or REQUIRE_NODE is set: it fails on a machine without node (ui_test would skip its JS checks silently); qsa_graft_indexer_test: needs the pinned llama.cpp gguf-py, runs in llama_patched.yml (patch-check) after the patches apply (PREFILL-1068)
# drive_fs_win_test (LAUNCHER-1758): Windows only (GetDriveTypeW, the drive-kind cache); run by windows.yml
# gpu_block_test (LAUNCHER-1462): needs a GPU build of llama-server and a model file; run by hand on a machine with a GPU before a release (tests/gpu_block_test.sh MODEL --llama-server PATH)
# handover_scratch_gpu_test, handover_hold_gpu_test (ENGINE-1705 / ENGINE-1673): need a Vulkan GPU, the patched llama-server and a MoE model; run by hand (no GPU on the runners)
# gpu_squeeze_test (CACHE-1523 T3): the same, with the block's GPU room capped (tests/gpu_squeeze_test.sh MODEL --llama-server PATH)
# split_exact_test (SPLIT-SUM): a split block must match stock bit for bit (tests/split_exact_test.sh MODEL --llama-server PATH)

# TOOLS-1654 N2: --shard I/N runs only every N-th test of the list (PY_TESTS, then SH_TESTS, then CPP_TESTS, counted from 0; test k goes to shard k%N+1),
# so quick.yml runs the list as N parallel jobs. py_compile, require_node_test and env_names_check run in shard 1 only; the test-list check (every
# tests/*_test.py and *_test.sh is listed) runs in every shard, and the g++ check in each shard that has C++ tests. No --shard = 1/1 = everything, as before.
SHARD=1; NSHARD=1; LIST=0; JOBS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --list) LIST=1; shift;;
    --shard) case "$2" in [1-9]/[1-9]) SHARD="${2%/*}"; NSHARD="${2#*/}";; *) SHARD=0;; esac
             [ "$SHARD" -ge 1 ] && [ "$SHARD" -le "$NSHARD" ] || { echo "run_quick_tests.sh: --shard needs I/N with 1 <= I <= N <= 9 (got '$2')"; exit 2; }
             shift 2;;
    -j|--jobs) case "$2" in
                 auto) JOBS="$(nproc 2>/dev/null || echo 4)";;
                 [1-9]|[1-9][0-9]) JOBS="$2";;
                 *) echo "run_quick_tests.sh: -j/--jobs needs 1..99 or auto (got '$2')"; exit 2;;
               esac
               shift 2;;
    *) echo "run_quick_tests.sh: unknown argument '$1' (use --list, --shard I/N, and/or -j N)"; exit 2;;
  esac
done
# owner E-418: a local run runs 4 tests at once by default (each in its own TMPDIR; -j 1 runs them one by one, in list order). CI (CI set) keeps 1:
# quick.yml already splits the list into 3 shard jobs, and a runner's 4 cores are shared with the C++ checks.
# Anything that times itself (a test with a time limit you are judging, a measurement) runs with -j 1: 4 at once share the CPU.
if [ -z "$JOBS" ]; then
  if [ -n "$CI" ]; then JOBS=1; WHY="the default in CI"; else JOBS=4; WHY="the local default"; fi
  [ "$LIST" = 1 ] || echo "quick tests: $JOBS at once ($WHY; -j N changes it, -j 1 runs them one by one in list order)"
fi
in_shard() { local off=$1 i=0 t out=""; shift; for t in "$@"; do [ $(( (off + i) % NSHARD + 1 )) = "$SHARD" ] && out="$out $t"; i=$((i + 1)); done; echo $out; }
N_PY=$(echo $PY_TESTS | wc -w); N_SH=$(echo $SH_TESTS | wc -w)
RUN_PY="$(in_shard 0 $PY_TESTS)"; RUN_SH="$(in_shard $N_PY $SH_TESTS)"; RUN_CPP="$(in_shard $((N_PY + N_SH)) $CPP_TESTS)"
if [ "$LIST" = 1 ]; then echo $RUN_PY $RUN_SH $RUN_CPP; exit 0; fi
# critic cef1c2e8 Q3: a run with no test at all (an empty shard: N over the number of tests, or an empty list) would end "all passed"; it is a failure
if [ -z "$(echo $RUN_PY $RUN_SH $RUN_CPP)" ]; then echo "FAIL: shard $SHARD/$NSHARD has no test to run (a run with no tests proves nothing)"; exit 1; fi
FIRST=0; [ "$SHARD" = 1 ] && FIRST=1
SHARD_NOTE=""; [ "$NSHARD" = 1 ] || SHARD_NOTE=" (shard $SHARD/$NSHARD: $(echo $RUN_PY $RUN_SH $RUN_CPP | wc -w) tests)"

# every test's temporary files go into one folder that is removed when this script ends, pass or fail (TOOLS-1440: left-over test folders had filled /tmp)
QT_TMP="$(mktemp -d "${TMPDIR:-/tmp}/moe-quick.XXXXXX")" || exit 1
trap 'rm -rf "$QT_TMP"' EXIT
export TMPDIR="$QT_TMP"

fail=0
for f in tests/*_test.py tests/*_test.sh; do
  n="$(basename "${f%.*}")"
  case " $(echo $PY_TESTS) $SH_TESTS $NOT_QUICK " in *" $n "*|*" $n:"*) ;; *) echo "FAIL: $f is in neither PY_TESTS/SH_TESTS nor NOT_QUICK in tools/run_quick_tests.sh"; fail=1;; esac
done
# a suite file's cases and its PY_TESTS words must be the same set (a case nobody runs, or a word that names no case, is a failure)
for s in $(for t in $PY_TESTS; do case "$t" in *:*) echo "${t%%:*}";; esac; done | sort -u); do
  have="$(python3 "tests/$s.py" --list 2>&1 | sort | tr '\n' ' ')"; want="$(for t in $PY_TESTS; do case "$t" in "$s":*) echo "${t#*:}";; esac; done | sort | tr '\n' ' ')"
  [ "$have" = "$want" ] || { echo "FAIL: tests/$s.py cases [$have] differ from its PY_TESTS words [$want]"; fail=1; }
done
# PATCH-1336 (main 12-21): every check runs, every failure is listed at the end, and the run exits red if any failed. Before, the first red test stopped
# the run, so one red test hid every test after it (tests/quick_runner_test.sh checks that a failure in the middle still lets the later tests run).
FAILED=""
failed() { FAILED="$FAILED $1"; echo "FAIL: $1"; }
[ "$fail" = 0 ] || failed "test-list"

if [ "$FIRST" = 1 ]; then
  echo "::group::py_compile"
  python3 -m py_compile bin/*.py tools/*.py tests/*.py planner/*.py || failed py_compile
  echo "::endgroup::"
fi

if [ -n "$CI$REQUIRE_NODE" ]; then
  export REQUIRE_NODE=1
  [ "$FIRST" = 1 ] && { echo "::group::require_node_test"; python3 tests/require_node_test.py || failed require_node_test; echo "::endgroup::"; }
fi

run_one_py() {
  local t="$1"
  case "$t" in
    *:*) [ -f "tests/${t%%:*}.py" ] || { echo "tests/${t%%:*}.py is listed in tools/run_quick_tests.sh but does not exist"; return 1; }
         python3 "tests/${t%%:*}.py" --case "${t#*:}"; return;;
  esac
  [ -f "tests/$t.py" ] || { echo "tests/$t.py is listed in tools/run_quick_tests.sh but does not exist"; return 1; }
  python3 "tests/$t.py"
}
run_one_cpp() {
  local t="$1"
  local bin="${TMPDIR:-/tmp}/moe_${t}_test.$$"
  g++ -std=c++17 -Wall -Wextra -Werror -Isrc "tests/${t}_test.cpp" -o "$bin" -lpthread && "$bin"
  local rc=$?
  rm -f "$bin"
  return $rc
}

if [ "$JOBS" -le 1 ]; then
  for t in $RUN_PY; do
    echo "::group::$t"; run_one_py "$t" || failed "$t"; echo "::endgroup::"
  done
  for t in $RUN_SH; do
    echo "::group::$t"; bash "tests/$t.sh" || failed "$t"; echo "::endgroup::"
  done
  if [ -z "$RUN_CPP" ]; then
    :
  elif command -v g++ >/dev/null 2>&1; then
    for t in $RUN_CPP; do
      echo "::group::${t}_test (C++)"; run_one_cpp "$t" || failed "${t}_test"; echo "::endgroup::"
    done
  else
    echo "no g++: C++ tests skipped ($RUN_CPP)"
    [ -z "$CI" ] || failed "g++ (CI needs it)"
  fi
else
  # Parallel local runner (-j N): isolated TMPDIR per test, collects all failures cleanly
  PAR_DIR="$QT_TMP/par"
  mkdir -p "$PAR_DIR"
  PIDS=(); NAMES=(); LOGS=()
  wait_slot() {
    while [ "${#PIDS[@]}" -ge "$JOBS" ]; do
      local np=() nn=() nl=() i
      for ((i=0; i<${#PIDS[@]}; i++)); do
        if kill -0 "${PIDS[i]}" 2>/dev/null; then
          np+=("${PIDS[i]}"); nn+=("${NAMES[i]}"); nl+=("${LOGS[i]}")
        else
          if ! wait "${PIDS[i]}"; then
            echo "::group::${NAMES[i]} (FAILED)"; cat "${LOGS[i]}"; echo "::endgroup::"
            failed "${NAMES[i]}"
          fi
        fi
      done
      PIDS=("${np[@]}"); NAMES=("${nn[@]}"); LOGS=("${nl[@]}")
      [ "${#PIDS[@]}" -lt "$JOBS" ] || sleep 0.05
    done
  }
  launch_par() {
    local name="$1"; shift
    wait_slot
    local fn="${name//:/__}"      # a suite word is suite_test:case; a ':' in TMPDIR splits a PATH entry built from it (and is no file name on Windows)
    local td="$PAR_DIR/$fn.tmp" log="$PAR_DIR/$fn.log"
    mkdir -p "$td"
    ( TMPDIR="$td" "$@" ) >"$log" 2>&1 &
    PIDS+=("$!"); NAMES+=("$name"); LOGS+=("$log")
  }
  for t in $RUN_PY; do launch_par "$t" run_one_py "$t"; done
  for t in $RUN_SH; do launch_par "$t" bash "tests/$t.sh"; done
  if [ -n "$RUN_CPP" ]; then
    if command -v g++ >/dev/null 2>&1; then
      for t in $RUN_CPP; do launch_par "${t}_test" run_one_cpp "$t"; done
    else
      echo "no g++: C++ tests skipped ($RUN_CPP)"
      [ -z "$CI" ] || failed "g++ (CI needs it)"
    fi
  fi
  for ((i=0; i<${#PIDS[@]}; i++)); do
    if ! wait "${PIDS[i]}"; then
      echo "::group::${NAMES[i]} (FAILED)"; cat "${LOGS[i]}"; echo "::endgroup::"
      failed "${NAMES[i]}"
    fi
  done
fi
# every MOE_CACHE_ name the code reads must be in README.md or docs/reference/configuration.md (DOCS-089, strict since the Critic's round 4); fails the run
[ "$FIRST" = 0 ] || python3 tools/env_names_check.py --config-only --strict >/dev/null || { echo "NJAE_ names the code reads and CONFIGURATION.md/README.md do not mention:"; python3 tools/env_names_check.py --config-only --missing 2>/dev/null; failed env_names_check; }
if [ -n "$FAILED" ]; then
  n=$(echo $FAILED | wc -w)
  echo "quick tests${SHARD_NOTE}: $n FAILED:$FAILED"
  exit 1
fi
echo "quick tests${SHARD_NOTE}: all passed"
