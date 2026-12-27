#!/bin/bash
# The model-free test set, in ONE place (AUD-087). quick.yml calls this; so does a contributor before a commit:
#   tools/run_quick_tests.sh            compile check + every test below (needs python3 and bash; node for ui_test)
#   tools/run_quick_tests.sh --list     print the test names
#   tools/run_quick_tests.sh -j N       N tests at once (default 4 locally, 1 in CI; -j auto = one per CPU; owner E-418)
# A new tests/*_test.py must be added to PY_TESTS (or to NOT_QUICK with a reason): the script fails on a test file it does not know,
# so a test cannot be written and then never run.
# The C++ checks (plugin syntax with both header sets, most tests/*.cpp) stay in quick.yml's "Plugin syntax" step: they need g++ and ggml headers only.
# CPP_TESTS below are standalone programs (no ggml) that this script compiles and runs itself, so a contributor runs them before a commit.
cd "$(dirname "$0")/.." || exit 1
# CLEANUP-1736: tests that build a GGUF of 1 MiB or more must not write into the developer's real ~/.cache (the GGUF tensor-table cache);
# gguf_disk_cache_test turns the cache back on inside its own temp folder.
export MOE_CACHE_GGUF_CACHE=0

PY_TESTS="cpp_list_sync_test ci_concurrency_test drive_check_test on_demand_clock_test arch_kit_test ub_scale_test san_report_test drafting_warmup_test ls_build_source_test smi_shared_test ls_version_cache_test start_check_test expert_scale_wiring_test scale_guard_plan_test lazy_import_exit_test exit_crash_note_test no_core_dump_test mtp_default_test mtp_fit_test long_prompt_ub_check_test ngram_default_test other_build_fit_test dense_spill_margin_test dense_spill_margin_launch_test handover_default_launch_test mmvq_iq_exact_test headroom_wiring_test mmid_tokens_wiring_test bugrows_test mtp_layout_autopick_test mtp_budget_test mtp_served_edge_test mtp_cap_test launcher1323_1519_test registry_env_test ui_contrast_test switch_wiring_test launcher_fixes_1213_test window_wiring_test hybrid_guard_wiring_test sum_claim_wiring_test mtp_weights_test kill_children_term_test slot_prune_launch_test setup_job_wiring_test slot_prune_test launcher_sigterm_setup_test abort_sites_test patch0098_balance_test watchdog_wiring_test ui_test seg_why_test ub_over_test kv_paths_test kv_types_test kv_keys_test prompt_offload_launcher_test check_ggml_headers_test fallback_lines_test block_room_test loop_plan_test compute_shape_test inkling_loop_test loop_stage_tensor_test nearly_fits_test exact_defaults_test long_prompt_model_test planner_smi_test lan_test flip_key_test min_python_syntax_test text_encoding_test bench_key_lookup_test guard_wiring_test security_test bench_report_test bench_record_test on_demand_test warm_test awake_test ingest_safetensors_test doctor_test desk_margin_test oom_retry_test plugin_audit_wiring_test dense_swa_test dense_place_test depth_facts_test qg_plugin_base_test launcher1537_rocm_test draft_pick_lows_test ub4096_35b_default_test placement_readback_test dense_spill_ub_test long_ctx_probs_test mtp_pin_spec_test lau1765_stop_test hybrid_applied_test lau1787_break_test lau1788_exit_keys_test lau1788_exit_live_test lau1744_exit_summary_live_test no_handover_test
 diffusion_test picker_test gguf_hostile_test pack_test launch_plan_test launch_plan_parallel_test plan_file_test room_test real_room_test real_room_demand_test real_room_detect_test dense_ffn_learn_test vram_watch_test stall_watch_test vram_watch_wiring_test env_block_test load_mode_test avail_reserve_test preload_ggml_dir_test launcher_audit_rows_test launcher_audit_fixes_test launcher_sigint_hint_test seed_replay_test run_plain_child_test ram_cap_decision_test model_id_test linux_bundle_test llama_patched_bundle_test heavy_background_test bench_orphan_test track3_fixes_test bench_bugs_1642_test floor_test room_cliff_test ckpt_reserve_test deep_ckpt_test ckpt_reserve_launch_test launch_plan_twin_test launch_plan_contract_test cli_entry_test
 budget_test concurrent_test cpu_gpu_split_test dense_share_test dense_kv_fit_test content_id_test loadmode_fit_test gpu_cache_stock_test dense_oom_test commit_guard_test chat_template_fix_test model_folders_test model_parts_test multi_gpu_launch_test multigpu_test project_id_test redirect_key_test plan_rule_test pack_verify_joint_test gpu_cache_room_test head_cpu_test
 cgroup_test planner_test model_links_test public_names_test public_codes_test plan_check_test claims_gate_test claims_lint_wide_test chainkit_merge_runs_test conversation_bench_test drafting_label_test conversation_bench_answers_test conversation_bench_pair_test stage0_records_test update_check_test autostart_test fill_manifests_test connect_agents_test connect_check_test launch_test launch_agent_test own_cache_test build_label_test install_sh_test update_apply_test update_apply_win_test models_catalogue_test wintool_test fast_arg_test launch_state_test sycl_sysman_test agents_state_test sanitize_ci_test fetch_test probe_cache_test probe_util_test prefill_opt_test fit_cache_test plan_shell_test doctor_arch_test slow_path_test readme_margin_test launcher_small_test cpu_only_test hip_hint_test win_memcap_test workflow_yaml_test stitch_gguf_test download_test agent_guess_test chat_images_test servers_test print_systemd_test undefined_names_test broken_pipe_test include_split_test launch_stage_test autotune_test placement_test load_record_test pinned_host_test load_record_match_test load_record_stable_test ready_gap_test kv_plan_fit_test engine_pick_test user_device_igpu_test other_build_test zero_free_test golden_calls_diff tested_commits_test llama_search_test llama_path_test expert_mix_test doc_links_test stage2_arms_test long_prompt_test approx_test preset_test win_kit_python_test token_modes_test kv_f16_test monitor_test mini_hw_test audit_test hw_win_test win_counters_test rn_blanks_test hard_tasks_test review_fixes_test qwen4_test never_list_test quality_gate_window_test quality_gate_exit_crash_test quality_gate_passthrough_test memory_limit_env_test no_mmap_prefetch_env_test weights_ram_test ot_placement_gguf_test cache_line_1653_test prefill622_wiring_test lost_work_check_test launcher_traps_test passthrough_order_test env_bool_lint_test plugin_load_test llama_flags_test public_fixes_test decode_stats_test compile_commands_test doctor_machine_test rules_parity_test sync_counters_test win_memstatus_test gguf_readers_diff_test install_ps1_wiring_test share_ram_test lazy_table_test idle_keep_env_test share_ram_page_test kit_patch_line_test vk_pipeline_cache_env_test gguf_disk_cache_test loadmode_stock_none_test hybrid_stepaside_test switch_conflict_test hybrid_device_test"
SH_TESTS="prefetch_llama_ui_test seed_openmp_license_test prefetch_openmp_test reuse_why_test quick_runner_test setup_job_win_test pin_module_test reproducible_test apply_llama_patches_test release_gate_test release_src_test set_version_test friend_scrub_test win_launcher_test build_api_test"
CPP_TESTS="multi_col_kernel dio procmem threads ldpreload headroom fallback_note test_switches ctx_size prompt_offload seg_readers gpu_fallback abort lru_rule names devpick ramguard livecap release_rule cat open_hint pack_rule split_ids compact_shape expert_scale giveback block_check test_skip warm_plan sum_claim window held prefill_cost iq3_pick"       # PREFILL-172 (GPU error -> CPU result, no half-written state), SERVER-012 (abort callback stops the plugin's chunks) shrink_warn
# TOOLS-1878 (owner E-500): the C++ tests quick.yml compiles in its "Plugin syntax" step, with the same flags, so a local run covers them too.
# One line per test: id|source (tests/<source>_test.cpp)|g++ flags (@SRC@ = the source, kept in its place: a library before it is dropped by --as-needed). tests/cpp_list_sync_test.py fails when this and quick.yml differ.
# A test in CPP_TESTS and here is compiled with the flags here; one only in CPP_TESTS gets the plain flags of run_one_cpp.
CPP_FLAGGED="
args|args|-std=c++17 -Wall -Wextra -Werror -Isrc @SRC@
tested_ggml|tested_ggml|-std=c++17 -Wall -Wextra -Werror -Isrc @SRC@
rebalance|rebalance|-std=c++17 -O1 -Wall -Werror -Isrc -Ithird_party/ggml-v3/include -Ithird_party/ggml-v3/src @SRC@ -lpthread
peers|peers|-std=c++17 -Wall -Wextra -Werror -Isrc @SRC@
sigbus|sigbus|-std=c++17 -Wall -Werror -Wno-unused-function -Isrc @SRC@
file_view_load|file_view_load|-std=c++17 -Wall -Werror -Wno-unused-function -Isrc @SRC@
file_view_load_nopopulate|file_view_load|-std=c++17 -Wall -Werror -Wno-unused-function -DMOE_CACHE_TEST_NO_POPULATE -Isrc @SRC@
env_flag|env_flag|-std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc @SRC@ -lpthread
gpu_guard|gpu_guard|-std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc @SRC@ -lpthread
shared_gpu|shared_gpu|-std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc @SRC@ -lpthread
read_retry|read_retry|-std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc @SRC@ -lpthread
read_fail|read_fail|-std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc @SRC@ -lpthread
profweight|profweight|-std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc @SRC@ -lpthread
exit|exit|-std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc @SRC@ -lpthread
threads|threads|-std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc @SRC@ -lpthread
procmem|procmem|-std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc @SRC@ -lpthread
dio|dio|-std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc @SRC@ -lpthread
ident|ident|-std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc @SRC@ -lpthread
pack_check|pack_check|-std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc @SRC@ -lpthread
profile_path|profile_path|-std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc @SRC@ -lpthread
evict_timer|evict_timer|-std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc @SRC@ -lpthread
stable_vec|stable_vec|-std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc @SRC@ -lpthread
prompt_offload|prompt_offload|-std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc @SRC@ -lpthread
ccd|ccd|-std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc @SRC@ -lpthread
shrink_warn|shrink_warn|-std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc @SRC@ -lpthread
readbuf_fail|readbuf_fail|-std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc @SRC@ -lpthread
unload_state|unload_state|-std=c++17 -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Ithird_party/ggml-v3/include -Ithird_party/ggml-v3/src -Isrc @SRC@ -lpthread -ldl -no-pie -Wl,--unresolved-symbols=ignore-all
prefetch_state|prefetch_state|-std=c++17 -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Ithird_party/ggml-v3/include -Ithird_party/ggml-v3/src -Isrc @SRC@ -lpthread -ldl -no-pie -Wl,--unresolved-symbols=ignore-all
tune_probe_state|tune_probe_state|-std=c++17 -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Ithird_party/ggml-v3/include -Ithird_party/ggml-v3/src -Isrc @SRC@ -lpthread -ldl -no-pie -Wl,--unresolved-symbols=ignore-all
dio_state|dio_state|-std=c++17 -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Ithird_party/ggml-v3/include -Ithird_party/ggml-v3/src -Isrc @SRC@ -lpthread -ldl -no-pie -Wl,--unresolved-symbols=ignore-all
evict_defer|evict_defer|-std=c++17 -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Ithird_party/ggml-v3/include -Ithird_party/ggml-v3/src -Isrc @SRC@ -lpthread -ldl -no-pie -Wl,--unresolved-symbols=ignore-all
scan_protect|scan_protect|-std=c++17 -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Ithird_party/ggml-v3/include -Ithird_party/ggml-v3/src -Isrc @SRC@ -lpthread -ldl -no-pie -Wl,--unresolved-symbols=ignore-all
lru_premark|lru_premark|-std=c++17 -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Ithird_party/ggml-v3/include -Ithird_party/ggml-v3/src -Isrc @SRC@ -lpthread -ldl -no-pie -Wl,--unresolved-symbols=ignore-all
result_type_guard|result_type_guard|-std=c++17 -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Ithird_party/ggml-v4/include -Ithird_party/ggml-v4/src -Isrc @SRC@ -lpthread -ldl -no-pie -Wl,--unresolved-symbols=ignore-all
exec_scale_refusal|exec_scale_refusal|-std=c++17 -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Ithird_party/ggml-v4/include -Ithird_party/ggml-v4/src -Isrc @SRC@ -lpthread -ldl -no-pie -Wl,--unresolved-symbols=ignore-all
ccd_pool|ccd_pool|-std=c++17 -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Ithird_party/ggml-v3/include -Ithird_party/ggml-v3/src -Isrc @SRC@ -lpthread -ldl -no-pie -Wl,--unresolved-symbols=ignore-all
wake_pipe|wake_pipe|-std=c++17 -Wall -Werror -Wno-unused-function -Isrc @SRC@ -lpthread
reserve_msg|reserve_msg|-std=c++17 -Wall -Werror -Wno-unused-function -Isrc @SRC@ -lpthread
"
for _id in $(echo "$CPP_FLAGGED" | cut -d"|" -f1); do case " $CPP_TESTS " in *" $_id "*) ;; *) CPP_TESTS="$CPP_TESTS $_id";; esac; done
# tests that exist but are not part of the list above, with the reason
NOT_QUICK="drive_fs_win_test qsa_graft_indexer_test require_node_test preload_crash_test gpu_block_test gpu_squeeze_test split_exact_test"      # preload_crash_test: local only (gdb + a built llama.cpp, PLUGIN-1455). The others: run below only when CI or REQUIRE_NODE is set: it fails on a machine without node (ui_test would skip its JS checks silently); qsa_graft_indexer_test: needs the pinned llama.cpp gguf-py, runs in llama_patched.yml (patch-check) after the patches apply (PREFILL-1068)
# drive_fs_win_test (LAUNCHER-1758): Windows only (GetDriveTypeW, the drive-kind cache); run by windows.yml
# gpu_block_test (LAUNCHER-1462): needs a GPU build of llama-server and a model file; run by hand on a machine with a GPU before a release (tests/gpu_block_test.sh MODEL --llama-server PATH)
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
  case " $(echo $PY_TESTS) $SH_TESTS $NOT_QUICK " in *" $n "*) ;; *) echo "FAIL: $f is in neither PY_TESTS/SH_TESTS nor NOT_QUICK in tools/run_quick_tests.sh"; fail=1;; esac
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
  [ -f "tests/$t.py" ] || { echo "tests/$t.py is listed in tools/run_quick_tests.sh but does not exist"; return 1; }
  python3 "tests/$t.py"
}
run_one_cpp() {
  local t="$1"
  local bin="${TMPDIR:-/tmp}/moe_${t}_test.$$" row src flags
  row=$(echo "$CPP_FLAGGED" | grep -m1 "^$t|")
  if [ -n "$row" ]; then
    src=$(echo "$row" | cut -d"|" -f2); flags=$(echo "$row" | cut -d"|" -f3)
    g++ ${flags//@SRC@/tests/${src}_test.cpp} -o "$bin" && "$bin"
  else
    g++ -std=c++17 -Wall -Wextra -Werror -Isrc "tests/${t}_test.cpp" -o "$bin" -lpthread && "$bin"
  fi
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
    local td="$PAR_DIR/$name.tmp" log="$PAR_DIR/$name.log"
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
[ "$FIRST" = 0 ] || python3 tools/env_names_check.py --config-only --strict >/dev/null || { echo "MOE_CACHE_ names the code reads and CONFIGURATION.md/README.md do not mention:"; python3 tools/env_names_check.py --config-only --missing 2>/dev/null; failed env_names_check; }
if [ -n "$FAILED" ]; then
  n=$(echo $FAILED | wc -w)
  echo "quick tests${SHARD_NOTE}: $n FAILED:$FAILED"
  exit 1
fi
echo "quick tests${SHARD_NOTE}: all passed"
