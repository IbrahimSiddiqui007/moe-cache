//! Contract v1 of the moe-cache launch plan (LAUNCHER-1747 A.1; the words are in `CONTRACT.md`).
//!
//! * [`LaunchPlan`]: what `moe_cache.py server --plan-json` prints (`LaunchPlan.to_dict()` in bin/moe_cache.py).
//! * [`MachineFacts`]: every answer the plan path asks the machine (C1a), as `contract/facts/*.v1.json` hold them.
//! * [`Bundle`]: one golden run as `tests/launch_plan_contract_test.py --emit` writes it (input + the Python output).
//! * [`field_identical`]: the C5 equality rule.
//!
//! Unknown keys are refused (`deny_unknown_fields`), so a plan shape the contract does not name fails to parse here as it fails the Python schema check.

use serde::{Deserialize, Serialize};
use serde_json::{Number, Value};

pub const CONTRACT_VERSION: u32 = 1;

/// `--plan-json`, contract v1. Field order is the Python dict's order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LaunchPlan {
    pub engine: Engine,
    pub method: String,
    pub model: String,
    pub llama_server: String,
    pub ctx: i64,
    pub port: i64,
    pub n_cpu_moe: Option<String>,
    pub micro_batch: Option<String>,
    pub kv_cache: KvCache,
    pub prompt_cache_mib: Option<String>,
    pub model_bytes: i64,
    /// int or float as Python had it (the Windows fake machine gives a float)
    pub memory_bytes: Number,
    pub profile: Option<String>,
    pub alias: Option<String>,
    pub windows_job_limit_bytes: Option<Number>,
    pub argv: Vec<String>,
    /// `[name, value]`; LLAMA_API_KEY shows `(hidden)`
    pub env: Vec<(String, String)>,
    pub command_line: String,
    pub reasons: Vec<String>,
    pub warnings: Vec<String>,
    /// `[text, is_error]`
    pub notes: Vec<(String, bool)>,
    pub dry_run_lines: Vec<String>,
    pub autotune: Option<Autotune>,
    pub settings: Option<PlanFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approx: Option<serde_json::Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub floor: Option<Floor>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Engine {
    Stock,
    Plugin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvCache {
    #[serde(rename = "f16")]
    F16,
    #[serde(rename = "q8_0")]
    Q8_0,
}

/// `LaunchPlan.autotune_dict()`: the auto-tune result. The values a real tune stores are kept as JSON (A.2e4 types them).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Autotune {
    pub state: String,
    pub picked: Value,
    pub changed: Value,
    pub why: Option<String>,
    pub rows: Value,
    pub total_s: Value,
    pub budget_s: Value,
    pub tuned_at: Value,
    pub locked: Option<serde_json::Map<String, Value>>,
    pub lines: Option<Vec<String>>,
    pub prompt_tokens: Value,
    pub decode_tokens: Value,
}

/// The plan file (bin/moe_cache_planfile.py), schema 1.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanFile {
    pub schema: u32,
    pub engine: Engine,
    pub model: String,
    pub port: i64,
    pub context: i64,
    pub note: String,
    pub settings: Vec<SettingRow>,
    pub autotune: Option<serde_json::Map<String, Value>>,
}

/// One decided setting: its value, where it came from and a plain reason.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SettingRow {
    pub setting: String,
    pub value: Value,
    pub source: Source,
    pub why: String,
    pub class: SettingClass,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    Probe,
    Measured,
    Constant,
    User,
    Llama,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SettingClass {
    Exact,
    Input,
    Placement,
    Quality,
}

/// The never-slower floor's record (LAUNCHER-1646). Keys other than `applied` appear only when the floor compared plans.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Floor {
    pub applied: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ok: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ours: Option<Vec<Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stock: Option<Vec<Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bad: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pin: Option<serde_json::Map<String, Value>>,
    /// present and possibly null
    #[serde(default, skip_serializing_if = "Option::is_none", with = "present_or_null")]
    pub adopted: Option<Option<String>>,
    /// present and possibly null
    #[serde(default, skip_serializing_if = "Option::is_none", with = "present_or_null")]
    pub first: Option<Option<Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub twin_cmd: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_off: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub why: Option<String>,
}

/// A key that may be missing (outer None) or present with null (Some(None)).
mod present_or_null {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<T: Serialize, S: Serializer>(v: &Option<Option<T>>, s: S) -> Result<S::Ok, S::Error> {
        v.as_ref().expect("skip_serializing_if handles None").serialize(s)
    }
    pub fn deserialize<'de, T: Deserialize<'de>, D: Deserializer<'de>>(d: D) -> Result<Option<Option<T>>, D::Error> {
        Option::<T>::deserialize(d).map(Some)
    }
}

/// C1a: what the machine answers. Contract v1 is the fake machines' set; A.2b/A.2c fill it from real probes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MachineFacts {
    pub schema: u32,
    pub machine: String,
    pub windows: bool,
    pub mem_total_bytes: Number,
    pub mem_available_bytes: Number,
    pub win_memory: (Option<Number>, Option<Number>),
    pub win_commit: (Option<Number>, Option<Number>),
    pub win_dedicated_vram: serde_json::Map<String, Value>,
    pub win_gpu_process_text: String,
    pub win_driver_version: String,
    /// `[efficiency class, [logical cpus]]`
    pub win_cores: Vec<(i64, Vec<u32>)>,
    pub physical_cores: u32,
    pub list_devices: String,
    pub list_devices_env: (i64, String),
    pub nvidia_reports: bool,
    pub ls_found_line: Option<String>,
    pub ls_looked: String,
    pub ls_api: Option<String>,
    pub lib_api: Option<String>,
    pub ldd: String,
    pub vk_cache_cap: (Value, Value),
    pub python_cmd: String,
    pub stored_key: String,
    pub default_llama_server: String,
    pub free_vram_bytes: Option<u64>,
    pub gpu_total_free_bytes: (Option<u64>, Option<u64>),
    pub planner_answer: Value,
    pub llama_server_help: String,
    pub cgroup_mem_limit: Option<u64>,
    pub other_llama_servers: Vec<Value>,
    pub win_llama_processes: Vec<Value>,
    pub cpu_hybrid_sysfs: bool,
    pub files: serde_json::Map<String, Value>,
}

/// One golden run (tests/launch_plan_contract_test.py --emit).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bundle {
    pub contract: u32,
    pub case: String,
    pub model: String,
    pub machine: String,
    pub facts: String,
    pub argv: Vec<String>,
    pub old_plugin: bool,
    /// the Python that recorded it (the oracle's version, F22)
    pub python: String,
    /// the --plan-json run
    pub expected: Expected,
    /// the --dry-run run of the same case (equal to the golden file's record where that file has the case)
    pub dry_run: DryRun,
}

/// One `--dry-run` run: the separate streams, the child calls, and the interleaved stream a terminal shows (`[["out"|"err", text], ...]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DryRun {
    pub rc: Option<i64>,
    pub stdout: String,
    pub stderr: String,
    pub calls: Vec<String>,
    pub stream: Vec<(String, String)>,
    pub golden: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Expected {
    pub rc: Option<i64>,
    pub stdout: String,
    pub stderr: String,
    pub calls: Vec<String>,
    pub plan: Option<Value>,
    pub stream: Vec<(String, String)>,
}

/// C5: same keys (order free), same values, an integer equals a float of the same value, a boolean never equals a number, text byte-identical
/// (tests/launch_plan_contract_test.py field_identical is the Python twin).
pub fn field_identical(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => numbers_equal(x, y),
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| field_identical(p, q)),
        (Value::Object(x), Value::Object(y)) => x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| field_identical(v, w))),
        _ => a == b,
    }
}

/// Exact, as Python compares int and float (critic b6568ea4 F10: through f64, 2^53 + 1 would equal 2^53.0).
fn numbers_equal(x: &Number, y: &Number) -> bool {
    fn int(n: &Number) -> Option<i128> {
        n.as_i64().map(i128::from).or_else(|| n.as_u64().map(i128::from))
    }
    fn float_as_int(f: f64) -> Option<i128> {
        (f.is_finite() && f.fract() == 0.0 && f.abs() < 1.7e38).then(|| f as i128)
    }
    match (int(x), int(y)) {
        (Some(p), Some(q)) => p == q,
        (Some(p), None) => y.as_f64().and_then(float_as_int) == Some(p),
        (None, Some(q)) => x.as_f64().and_then(float_as_int) == Some(q),
        (None, None) => x.as_f64() == y.as_f64(),
    }
}

/// Parse a plan into the typed contract and back: Ok when nothing is lost or changed (C5), else what differs.
pub fn check_plan(v: &Value) -> Result<LaunchPlan, String> {
    let plan: LaunchPlan = serde_json::from_value(v.clone()).map_err(|e| format!("not contract v1: {e}"))?;
    let back = serde_json::to_value(&plan).map_err(|e| e.to_string())?;
    if field_identical(v, &back) { Ok(plan) } else { Err("the typed plan does not round-trip field-identically".into()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn c5_int_equals_float_as_in_python() {
        assert!(field_identical(&json!({"a": 24000000000u64, "b": [1]}), &json!({"b": [1.0], "a": 24e9})));
        assert!(!field_identical(&json!({"a": 1}), &json!({"a": "1"})));
        assert!(!field_identical(&json!({"a": 1}), &json!({"a": 1, "b": null})));
        assert!(!field_identical(&json!([true]), &json!([1])));
        assert!(!field_identical(&json!(9007199254740993u64), &json!(9007199254740992.0)), "2^53 + 1 is not 2^53");
        assert!(field_identical(&json!(9007199254740992u64), &json!(9007199254740992.0)));
        assert!(!field_identical(&json!(1), &json!(1.5)));
    }
}
