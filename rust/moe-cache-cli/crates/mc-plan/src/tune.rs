//! gguf_plan.tune: the one placement decision (micro-batch, GPU expert cache or static expert layers, the long-prompt block's room, the never-slower
//! floor), with Python's number, text and error rules kept. Shown equal to Python on every case of the planner fuzz's input space (tests/oracle.rs
//! tune_matches_python; the input space is tests/launch_plan_contract_test.py _fuzz_inputs).
//!
//! Ported: the main path on a plain or MTP model, the plugin and the stock engine, a free figure given or none (the launcher's reread=False: the
//! caller has already asked its own machine), recorded loads with their weights, KV, overhead, MTP draft and compute buffers at each -ub (the
//! scaled ones included), the -ub ladder with long-prompt mode, a -ub you chose (with its smaller-fit and does-not-fit answers), the cache or
//! static-layer choice, the block cut below BLOCK_FULL_CTX with its full-room re-plan, the floor (floor_ncmoe / floor_ub_max) and the room per pinned
//! layer count. Not here (no field for it, so it cannot be asked): the looped-model rules (loop_ubs, loop_compact, loop stage), the plan rule
//! (MOE_CACHE_PLAN_RULE: Unsupported), fit_params, a draft model (-md) and the shared draft compute buffer's estimate. The recorded-load variants with
//! their own words (another build, another KV type, another engine's forecast and gap, the record-miss texts) are read as the record lookup writes them.
//!
//! Types. A recorded time (gap_mib_at, compute_mib_at, the "at" of from_build and from_kv) is copied from the store as it is, so any value is taken, as
//! str() of it when truthy (what tune prints). Any other recorded value of another type than the record lookup writes (a number, text, list or flag where the lookup writes another) is Unsupported,
//! and the message names the key: the launcher never writes one, and Python's answer to it (a TypeError deep in tune, or a text of its repr) is not
//! copied. A per -ub key converts as Python's int() does, and those errors are copied: NaN is ValueError, an infinity OverflowError, None TypeError; a
//! digit text past 4300 digits or a list is Unsupported. A model header value keeps Python's arithmetic; a length or head count the header stores as
//! text or a list gives a draft KV "not modelled" (0), in both languages, never a TypeError.

use crate::{Num, PyErr, Result, add, float_int, int_floordiv, int_truediv, mul, py_floordiv, raise, tables, unsupported};
use crate::{KvOne, KvType, kv_or_flat};
use mc_gguf::{Layout, Meta};
use std::cmp::Ordering;
use std::collections::HashMap;

const MIB: i128 = 1048576;
pub const SMALL_OUTPUTS_BUILD: i128 = 12651;
pub const STOCK_ROW_MIN_FREE: f64 = 6e9;
const GAP_SOURCES: [&str; 2] = ["nvidia-smi", "nvidia-smi-free"];
pub const BLOCK_HEADROOM_MIN_MIB: i128 = 128;
/// Python's PLAN_RULE_DEFAULT_ON and FLOOR_BLOCK_WINS: this port follows their values (False, empty); the drift guard checks Python still has them.
pub const PLAN_RULE_DEFAULT_ON: bool = false;
pub const FLOOR_BLOCK_WINS: [&str; 0] = [];
/// _PROMPT_GAIN
pub const PROMPT_GAIN: [(i128, f64); 3] = [(512, 1.0), (1024, 1.26), (2048, 1.58)];
pub const COMPUTE_TABLE_LABEL: &str =
    "a table measured on another model (Qwen3.8-Flash-Next), our PC; this machine's own figure is recorded at this start and used from the next start";

/// The other engine's figure plus a margin (lookup's "buffer_forecast"): this engine has no load of its own at this -ub.
#[derive(Debug, Clone, PartialEq)]
pub struct Forecast {
    pub engine: String,
    pub raw_mib: Num,
    pub margin_mib: Num,
    pub twin: bool,
}

/// The ratio measured between the two engines here (lookup's "buffer_gap", from engine_gap).
#[derive(Debug, Clone, PartialEq)]
pub struct EngineGap {
    pub ratio: Num,
    pub n: i128,
    pub ctx: i128,
    pub ub: i128,
}

/// Another build of the same base tag (measured_loads' "from_build", lookup's "compute_from").
#[derive(Debug, Clone, PartialEq)]
pub struct FromBuild {
    pub build: String,
    pub at: Option<String>,
    pub raw_mib: Num,
    pub margin_mib: Num,
    pub neutral_patches: Option<Vec<String>>,
    pub fit_text: Option<String>,
}

/// Another KV type's load (measured_loads' "from_kv", lookup's "compute_from_kv").
#[derive(Debug, Clone, PartialEq)]
pub struct FromKv {
    pub kv: String,
    pub at: Option<String>,
    pub raw_mib: Num,
    pub margin_mib: Num,
}

/// One recorded load at a -ub (measured["buffers"][ub]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Buf {
    pub compute_mib: Option<Num>,
    pub context_mib: Option<Num>,
    pub compute_mib_at: Option<String>,
    pub buffer_loads: Option<i128>,
    pub buffer_engine: Option<String>,
    pub buffer_forecast: Option<Forecast>,
    pub buffer_gap: Option<EngineGap>,
    pub from_build: Option<FromBuild>,
    pub from_kv: Option<FromKv>,
    pub buffer_legacy: bool,
}

/// A key of a per -ub dict (measured["drafts"], ["drafts_shared_compute"], ["miss_by_ub"]): an int as the launcher holds it, or its text as JSON gives it.
#[derive(Debug, Clone, PartialEq)]
pub enum UbKey {
    Int(i128),
    Text(String),
}

/// d.get(u) when an int key is u, else None; then d.get(str(u)) (Python's `d.get(u, d.get(str(u)))` and `d.get(u) or d.get(str(u))` read these two).
fn ub_get<T>(d: &[(UbKey, T)], u: i128) -> (Option<&T>, Option<&T>) {
    let i = d.iter().find(|e| e.0 == UbKey::Int(u)).map(|e| &e.1);
    let t = d.iter().find(|e| e.0 == UbKey::Text(u.to_string())).map(|e| &e.1);
    (i, t)
}

/// What the last real loads measured (planner/load_record.py lookup through bin/mcinc_loads.py measured_loads), the keys tune reads. buffers keep the
/// dict's order (the first one with a context figure gives the KV).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Measured {
    pub non_expert_mib: Option<Num>,
    pub gap_mib: Option<Num>,
    pub gap_mib_at: Option<String>,
    /// ("ready", the loads the figure was taken over) for a ready-time figure.
    pub gap_mib_how: Option<(String, i128)>,
    pub draft_mib: Option<Num>,
    pub drafts: Option<Vec<(UbKey, Num)>>,
    pub drafts_shared_compute: Option<Vec<(UbKey, Num)>>,
    pub twin: bool,
    pub miss: Option<String>,
    pub miss_by_ub: Option<Vec<(UbKey, String)>>,
    pub miss_weights: Option<String>,
    pub buffers: Vec<(i128, Buf)>,
}

/// The environment values tune reads (None: unset).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TuneEnv {
    pub plan_rule: Option<String>,
    pub prefill_no_layer_loss: Option<String>,
    pub room_gap_mib: Option<String>,
    pub floor_block_share: Option<String>,
    /// MOE_CACHE_FLOOR_KEEPS_BLOCK, the off switch for giving layers back to the block (gguf_plan.floor_keeps_block()).
    pub floor_keeps_block: Option<String>,
}

/// tune()'s arguments, Python's defaults in [`TuneArgs::new`].
#[derive(Debug, Clone, PartialEq)]
pub struct TuneArgs {
    pub ctx: i128,
    pub free: Option<Num>,
    pub kv_q8: KvType,
    pub want_cache: bool,
    pub reserve_gb: f64,
    pub ub: Option<i128>,
    pub long_prompt: bool,
    pub plugin: bool,
    pub measured: Option<Measured>,
    pub free_source: Option<String>,
    pub mtp: bool,
    pub mtp_head_loaded: bool,
    pub keep_ub: bool,
    pub cut_block: bool,
    pub llama_build: Option<i128>,
    pub mtp_draft_ub: Option<i128>,
    pub stock_row_ok: bool,
    pub floor_ncmoe: Option<i128>,
    pub floor_ub_max: Option<i128>,
    pub env: TuneEnv,
}

impl TuneArgs {
    pub fn new() -> Self {
        TuneArgs {
            ctx: 8192, free: None, kv_q8: KvType::One(KvOne::Flag(false)), want_cache: true, reserve_gb: 0.5, ub: None, long_prompt: false, plugin: true,
            measured: None, free_source: None, mtp: false, mtp_head_loaded: false, keep_ub: false, cut_block: true, llama_build: None, mtp_draft_ub: None,
            stock_row_ok: false, floor_ncmoe: None, floor_ub_max: None, env: TuneEnv::default(),
        }
    }
}

impl Default for TuneArgs {
    fn default() -> Self {
        Self::new()
    }
}

/// One row of the plan's "inputs".
#[derive(Debug, Clone, PartialEq)]
pub struct Input {
    pub setting: &'static str,
    pub value: i128,
    pub source: &'static str,
    pub why: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PinRoom {
    pub block_room_by_cpu_layers: Vec<i128>,
    pub block_mib: i128,
    pub block_off_under_mib: i128,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Floor {
    pub floor_block_mib: i128,
    pub floor_ncmoe: i128,
    pub floor_block_off: bool,
    pub floor_block_forecast: bool,
    /// The GPU expert layers the floor gave back so the long-prompt block keeps its headroom (0: none). A key of tune's result ("floor_give_back"), not of
    /// the launch-plan contract: the launcher's floor reads it to allow those layers on the CPU.
    pub floor_give_back: i128,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UbOver {
    pub over_mib: i128,
    pub fit: Option<i128>,
    pub draft_mib: i128,
    pub draft_what: Option<&'static str>,
    pub block_mib: i128,
}

/// The keys of the full answer (Python's dict past the no-figure early return).
#[derive(Debug, Clone, PartialEq)]
pub struct TuneRest {
    pub pin_room: Option<PinRoom>,
    pub floor: Option<Floor>,
    pub block_cost_layers: i128,
    pub kv_mib: i128,
    pub block_cap_mib: i128,
    pub compute_mib: Option<Num>,
    pub loop_bias_mib: i128,
    pub gap_mib: i128,
    pub plugin: bool,
    pub static_n_cpu_moe: i128,
    pub room_mib: i128,
    pub cache_room_mib: i128,
    pub hard_room_mib: i128,
    pub compute_note: Option<String>,
    /// Why no recorded load sized this plan's compute buffer (Python's "record_miss", only when no compute row is measured).
    pub record_miss: Option<String>,
    /// ub_fit / ub_nofit / ub_over's "block_mib" (int(block // MiB)), set when one of them is.
    pub block_mib: Option<i128>,
    pub ub_fit: Option<i128>,
    pub ub_nofit: bool,
    pub ub_over: Option<UbOver>,
}

/// tune()'s answer. rest None: the early answer with no GPU memory figure (n_cpu_moe, ub, gpu_cache_mib, why, inputs only).
#[derive(Debug, Clone, PartialEq)]
pub struct Tune {
    pub n_cpu_moe: i128,
    pub ub: i128,
    pub gpu_cache_mib: i128,
    pub why: Vec<String>,
    pub inputs: Vec<Input>,
    pub rest: Option<TuneRest>,
}

// ---------------------------------------------------------------- the caller's boundary (critic N3, N4)

/// A value of the record lookup's answer as the caller holds it (planner/load_record.py lookup, bin/mcinc_loads.py measured_loads): a JSON-like
/// tree with Python's types.
#[derive(Debug, Clone, PartialEq)]
pub enum Raw {
    None,
    Bool(bool),
    Num(Num),
    Str(String),
    List(Vec<Raw>),
    Map(Vec<(String, Raw)>),
    /// A dict whose keys are not all strings (measured["buffers"] keyed by ints, floats or bools, as a Python caller may hold it).
    Dict(Vec<(Raw, Raw)>),
}

/// The longest digit string Python's int() converts (sys.get_int_max_str_digits() default; past it int() raises ValueError).
const PY_INT_MAX_STR_DIGITS: usize = 4300;

/// int(k) of one -ub key of measured["buffers"], as Python's `{int(k): v}` does it.
fn raw_key_int(k: &Raw) -> Result<i128> {
    match k {
        Raw::Str(s) if s.chars().filter(char::is_ascii_digit).count() > PY_INT_MAX_STR_DIGITS => {
            unsupported("int() of a -ub key past Python's 4300-digit limit")
        }
        Raw::Str(s) => crate::py_int(Some(&Meta::Str(s.clone()))),
        Raw::Num(Num::Int(i)) => Ok(*i),
        Raw::Num(Num::Float(x)) => crate::py_int(Some(&Meta::Float(*x))),
        Raw::Bool(b) => Ok(*b as i128),
        Raw::None => crate::py_int(None),
        _ => unsupported("a -ub key that is a list or a dict (unhashable in Python)"),
    }
}

fn raw_num(what: &str, v: &Raw) -> Result<Option<Num>> {
    match v {
        Raw::None => Ok(None),
        Raw::Bool(b) => Ok(Some(Num::Int(*b as i128))),
        Raw::Num(n) => Ok(Some(*n)),
        _ => unsupported(&format!("a recorded figure that is not a number ({what})")),
    }
}

// Strict readers for the keys measured_loads and lookup build themselves: a value of another type than the one they write is Unsupported (see the
// module header's Types).
fn strict<T>(what: &str, v: Option<T>) -> Result<T> {
    match v {
        Some(x) => Ok(x),
        None => unsupported(&format!("a recorded load's {what} of a type the record lookup never writes")),
    }
}

fn raw_str(what: &str, v: &Raw) -> Result<Option<String>> {
    match v {
        Raw::None => Ok(None),
        Raw::Str(s) => Ok(Some(s.clone())),
        _ => strict(what, None),
    }
}

/// A recorded time: lookup copies the stored "at" as it is (any JSON value), and tune only prints it, when it is truthy, as str() of it:
/// None for a falsy one, else that text.
fn raw_at(v: &Raw) -> Result<Option<String>> {
    if crate::pyjson::py_truthy(v) { Ok(Some(crate::pyjson::py_str(v)?)) } else { Ok(None) }
}

fn raw_int(what: &str, v: &Raw) -> Result<i128> {
    strict(what, if let Raw::Num(Num::Int(i)) = v { Some(*i) } else { None })
}

fn raw_fig(what: &str, v: &Raw) -> Result<Num> {
    strict(what, if let Raw::Num(n) = v { Some(*n) } else { None })
}

fn raw_bool(what: &str, v: &Raw) -> Result<bool> {
    match v {
        Raw::None => Ok(false),
        Raw::Bool(b) => Ok(*b),
        _ => strict(what, None),
    }
}

/// A dict as (key, value) pairs: a JSON object (Map) or a dict with non-string keys (Dict); None for None.
fn raw_pairs<'a>(what: &str, v: &'a Raw) -> Result<Option<Vec<(Raw, &'a Raw)>>> {
    match v {
        Raw::None => Ok(None),
        Raw::Map(b) => Ok(Some(b.iter().map(|(k, e)| (Raw::Str(k.clone()), e)).collect())),
        Raw::Dict(b) => Ok(Some(b.iter().map(|(k, e)| (k.clone(), e)).collect())),
        _ => strict(what, None),
    }
}

/// A dict with the given text keys, every one of `need` present: (key -> value).
fn raw_record<'a>(what: &str, v: &'a Raw, need: &[&str], may: &[&str]) -> Result<Option<Vec<(String, &'a Raw)>>> {
    let Some(p) = raw_pairs(what, v)? else { return Ok(None) };
    let mut out = Vec::new();
    for (k, e) in p {
        let Raw::Str(k) = k else { return strict(what, None) };
        if !need.contains(&k.as_str()) && !may.contains(&k.as_str()) {
            return unsupported(&format!("a recorded load's {what} with a key the record lookup never writes ({k:?})"));
        }
        out.push((k, e));
    }
    for n in need {
        if !out.iter().any(|e| e.0 == *n) {
            return unsupported(&format!("a recorded load's {what} without its {n:?}"));
        }
    }
    Ok(Some(out))
}

fn field<'a>(r: &[(String, &'a Raw)], k: &str) -> &'a Raw {
    r.iter().rev().find(|e| e.0 == k).map_or(&Raw::None, |e| e.1)
}

/// A per -ub dict: int keys (the launcher's) or their canonical text (JSON's): any other key is Unsupported.
fn raw_ub_dict<T>(what: &str, v: &Raw, val: impl Fn(&Raw) -> Result<T>) -> Result<Option<Vec<(UbKey, T)>>> {
    let Some(p) = raw_pairs(what, v)? else { return Ok(None) };
    let mut out: Vec<(UbKey, T)> = Vec::new();
    for (k, e) in p {
        let key = match k {
            Raw::Num(Num::Int(i)) => UbKey::Int(i),
            Raw::Str(s) if s.parse::<i128>().is_ok_and(|i| i.to_string() == s) => UbKey::Text(s),
            _ => return strict(what, None),
        };
        let x = val(e)?;
        match out.iter_mut().find(|o| o.0 == key) {
            Some(o) => o.1 = x,
            None => out.push((key, x)),
        }
    }
    Ok(Some(out))
}

impl Measured {
    /// measured_loads' answer as tune reads it: -ub keys through Python's `{int(k): v}` (a key int() refuses raises its ValueError; keys equal as ints
    /// keep the first one's place and the last one's value). Every key tune reads is carried; a value of a type the record lookup never writes is
    /// Unsupported. Keys tune does not read are left out, as Python leaves them unread.
    pub fn from_raw(m: &[(String, Raw)]) -> Result<Measured> {
        let mut out = Measured::default();
        for (k, v) in m {
            match k.as_str() {
                "non_expert_mib" => out.non_expert_mib = raw_num(k, v)?,
                "gap_mib" => out.gap_mib = raw_num(k, v)?,
                "draft_mib" => out.draft_mib = raw_num(k, v)?,
                "gap_mib_at" => out.gap_mib_at = raw_at(v)?,
                "gap_mib_how" => {
                    out.gap_mib_how = match v {
                        Raw::None => None,
                        Raw::List(l) if l.len() == 2 => match (&l[0], &l[1]) {
                            (Raw::Str(s), Raw::Num(Num::Int(n))) => Some((s.clone(), *n)),
                            _ => return strict(k, None),
                        },
                        _ => return strict(k, None),
                    }
                }
                "drafts" => out.drafts = raw_ub_dict(k, v, |e| raw_fig("drafts value", e))?,
                "drafts_shared_compute" => out.drafts_shared_compute = raw_ub_dict(k, v, |e| raw_fig("drafts_shared_compute value", e))?,
                "twin" => out.twin = raw_bool(k, v)?,
                "miss" => out.miss = raw_str(k, v)?,
                "miss_weights" => out.miss_weights = raw_str(k, v)?,
                "miss_by_ub" => out.miss_by_ub = raw_ub_dict(k, v, |e| strict("miss_by_ub value", if let Raw::Str(s) = e { Some(s.clone()) } else { None }))?,
                "buffers" => {
                    let b: Vec<(Raw, &Raw)> = match v {
                        Raw::None => continue,
                        Raw::Map(b) => b.iter().map(|(k, e)| (Raw::Str(k.clone()), e)).collect(),
                        Raw::Dict(b) => b.iter().map(|(k, e)| (k.clone(), e)).collect(),
                        _ => return unsupported("measured[\"buffers\"] that is not a dict"),
                    };
                    let mut bufs: Vec<(i128, Buf)> = Vec::new();
                    for (u, e) in b {
                        let u = raw_key_int(&u)?;
                        let Raw::Map(e) = e else { return unsupported("a recorded load that is not a dict") };
                        let buf = Buf::from_raw(e)?;
                        match bufs.iter_mut().find(|x| x.0 == u) {
                            Some(x) => x.1 = buf,
                            None => bufs.push((u, buf)),
                        }
                    }
                    out.buffers = bufs;
                }
                _ => {}
            }
        }
        Ok(out)
    }
}

impl Buf {
    /// One recorded load as measured_loads builds it (the keys of lookup it copies, from_build / from_kv, the floor's twin forecast).
    pub fn from_raw(e: &[(String, Raw)]) -> Result<Buf> {
        let mut buf = Buf::default();
        for (bk, bv) in e {
            let bk = bk.as_str();
            match bk {
                "compute_mib" => buf.compute_mib = raw_num(bk, bv)?,
                "context_mib" => buf.context_mib = raw_num(bk, bv)?,
                "compute_mib_at" => buf.compute_mib_at = raw_at(bv)?,
                "buffer_loads" => buf.buffer_loads = if *bv == Raw::None { None } else { Some(raw_int(bk, bv)?) },
                "buffer_engine" => buf.buffer_engine = raw_str(bk, bv)?,
                "buffer_legacy" => buf.buffer_legacy = raw_bool(bk, bv)?,
                "buffer_forecast" => {
                    buf.buffer_forecast = match raw_record(bk, bv, &["engine", "raw_mib", "margin_mib"], &["twin"])? {
                        None => None,
                        Some(r) => Some(Forecast { engine: strict(bk, raw_str(bk, field(&r, "engine"))?)?, raw_mib: raw_fig(bk, field(&r, "raw_mib"))?,
                                                   margin_mib: raw_fig(bk, field(&r, "margin_mib"))?, twin: raw_bool(bk, field(&r, "twin"))? }),
                    }
                }
                "buffer_gap" => {
                    buf.buffer_gap = match raw_record(bk, bv, &["ratio", "mib", "n", "ctx", "ub"], &[])? {
                        None => None,
                        Some(r) => Some(EngineGap { ratio: raw_fig(bk, field(&r, "ratio"))?, n: raw_int(bk, field(&r, "n"))?, ctx: raw_int(bk, field(&r, "ctx"))?,
                                                    ub: raw_int(bk, field(&r, "ub"))? }),
                    }
                }
                "from_build" => {
                    buf.from_build = match raw_record(bk, bv, &["build", "at", "raw_mib", "margin_mib", "neutral_patches"], &["fit_text"])? {
                        None => None,
                        Some(r) => Some(FromBuild {
                            build: strict(bk, raw_str(bk, field(&r, "build"))?)?,
                            at: raw_at(field(&r, "at"))?,
                            raw_mib: raw_fig(bk, field(&r, "raw_mib"))?,
                            margin_mib: raw_fig(bk, field(&r, "margin_mib"))?,
                            neutral_patches: match field(&r, "neutral_patches") {
                                Raw::None => None,
                                Raw::List(l) => Some(l.iter().map(|x| strict(bk, if let Raw::Str(s) = x { Some(s.clone()) } else { None })).collect::<Result<Vec<_>>>()?),
                                _ => return strict(bk, None),
                            },
                            fit_text: raw_str(bk, field(&r, "fit_text"))?,
                        }),
                    }
                }
                "from_kv" => {
                    buf.from_kv = match raw_record(bk, bv, &["kv", "at", "raw_mib", "margin_mib"], &[])? {
                        None => None,
                        Some(r) => Some(FromKv { kv: strict(bk, raw_str(bk, field(&r, "kv"))?)?, at: raw_at(field(&r, "at"))?,
                                                 raw_mib: raw_fig(bk, field(&r, "raw_mib"))?, margin_mib: raw_fig(bk, field(&r, "margin_mib"))? }),
                    }
                }
                _ => {}
            }
        }
        Ok(buf)
    }

    /// Python's `any(v.get(k) for k in (buffer_engine, buffer_forecast, buffer_gap, from_build, from_kv, buffer_legacy))`: a figure that is not this
    /// engine's own load at this -ub.
    fn borrowed(&self) -> bool {
        self.buffer_engine.as_deref().is_some_and(|e| !e.is_empty()) || self.buffer_forecast.is_some() || self.buffer_gap.is_some() || self.from_build.is_some()
            || self.from_kv.is_some() || self.buffer_legacy
    }
}

/// gguf_plan.floor_keeps_block(): off for "0" / false / no / off (trimmed, any case); on when unset or anything else.
/// Python's str.strip() also strips U+001C-U+001F, which Rust's trim() keeps: a value made of those is read differently (not reachable from a shell in practice).
fn floor_keeps_block(v: &Option<String>) -> bool {
    !matches!(v.as_deref().map(|x| x.trim().to_lowercase()).as_deref(), Some("0" | "false" | "no" | "off"))
}

impl TuneEnv {
    /// The four values tune reads, from this process's environment (unset: None). A value that is not UTF-8 is Unsupported.
    pub fn from_env() -> Result<TuneEnv> {
        let get = |k: &str| match std::env::var(k) {
            Ok(v) => Ok(Some(v)),
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(std::env::VarError::NotUnicode(_)) => unsupported(&format!("{k} that is not UTF-8")),
        };
        Ok(TuneEnv { plan_rule: get("MOE_CACHE_PLAN_RULE")?, prefill_no_layer_loss: get("MOE_CACHE_PREFILL_NO_LAYER_LOSS")?,
                     room_gap_mib: get("MOE_CACHE_ROOM_GAP_MIB")?, floor_block_share: get("MOE_CACHE_FLOOR_BLOCK_SHARE")?,
                     floor_keeps_block: get("MOE_CACHE_FLOOR_KEEPS_BLOCK")? })
    }
}

/// A caller's whole tune() call, the arguments this port leaves out included: each one that is set is refused (Unsupported) before planning, so a
/// caller that has one never gets a plan made without it. [`Default`] gives Python's defaults (reread on).
#[derive(Debug, Clone, PartialEq)]
pub struct TuneRequest {
    pub args: TuneArgs,
    pub loop_ubs: Option<Vec<i128>>,
    pub loop_n_head: Option<i128>,
    pub loop_compact: bool,
    pub draft_model: Option<String>,
    pub fit_params: Option<String>,
    pub mtp_draft_shared: bool,
    /// op-offload's staging room (MiB) of a looped model; tune adds it to the compute buffer when non-zero, with or without loop_compact.
    pub loop_stage_mib: Num,
    /// Python's reread: with no free figure, tune reads this machine's GPU itself (this port has no GPU read). The launcher passes false.
    pub reread: bool,
}

impl Default for TuneRequest {
    fn default() -> Self {
        TuneRequest { args: TuneArgs::new(), loop_ubs: None, loop_n_head: None, loop_compact: false, draft_model: None, fit_params: None,
                      mtp_draft_shared: false, loop_stage_mib: Num::Int(0), reread: true }
    }
}

/// tune() for a [`TuneRequest`].
pub fn tune_request(path: &str, r: &TuneRequest) -> Result<Tune> {
    for (set, what) in [(r.loop_ubs.is_some(), "loop_ubs (a looped model's rule)"), (r.loop_n_head.is_some_and(|h| h != 0), "loop_n_head"),
                        (r.loop_compact, "loop_compact"), (r.draft_model.is_some(), "a draft model (-md)"), (r.fit_params.is_some(), "fit_params"),
                        (r.mtp_draft_shared, "mtp_draft_shared"), (r.loop_stage_mib.f() != 0.0, "loop_stage_mib (op-offload's staging)"),
                        (r.reread && r.args.free.is_none(), "no free figure and reread on (Python reads the GPU itself)")] {
        if set {
            return unsupported(&format!("tune with {what} (not ported)"));
        }
    }
    tune(path, &r.args)
}

// ---------------------------------------------------------------- Python's number and text rules

fn truthy(x: Num) -> bool {
    match x {
        Num::Int(i) => i != 0,
        Num::Float(f) => f != 0.0, // NaN is true, as in Python
    }
}

fn neg(x: Num) -> Result<Num> {
    match x {
        Num::Int(i) => i.checked_neg().map(Num::Int).map_or_else(|| unsupported("an integer past i128"), Ok),
        Num::Float(f) => Ok(Num::Float(-f)),
    }
}

fn sub(a: Num, b: Num) -> Result<Num> {
    add(a, neg(b)?)
}

/// x / MiB (Python's true division).
fn div_mib(x: Num) -> Result<f64> {
    match x {
        Num::Int(i) => int_truediv(i, MIB),
        Num::Float(f) => Ok(f / MIB as f64),
    }
}

/// int(x // MiB)
fn floor_mib(x: Num) -> Result<i128> {
    match x {
        Num::Int(i) => int_floordiv(i, MIB),
        Num::Float(f) => float_int(py_floordiv(f, MIB as f64)?),
    }
}

/// x against 0, as Python compares (NaN: every comparison False).
fn cmp0(x: Num) -> Option<Ordering> {
    match x {
        Num::Int(i) => Some(i.cmp(&0)),
        Num::Float(f) => f.partial_cmp(&0.0),
    }
}

fn gt0(x: Num) -> bool {
    cmp0(x) == Some(Ordering::Greater)
}

fn lt0(x: Num) -> bool {
    cmp0(x) == Some(Ordering::Less)
}

fn le0(x: Num) -> bool {
    matches!(cmp0(x), Some(Ordering::Less | Ordering::Equal))
}

fn ge0(x: Num) -> bool {
    matches!(cmp0(x), Some(Ordering::Greater | Ordering::Equal))
}

/// a < b for two Python numbers.
fn num_lt(a: Num, b: Num) -> bool {
    match (a, b) {
        (Num::Int(x), Num::Int(y)) => x < y,
        (Num::Float(x), Num::Int(y)) => !x.is_nan() && tables::float_int_cmp(x, y) == Ordering::Less,
        (Num::Int(x), Num::Float(y)) => !y.is_nan() && tables::float_int_cmp(y, x) == Ordering::Greater,
        (Num::Float(x), Num::Float(y)) => x < y,
    }
}

/// Python's min() of a list: the first smallest.
fn py_min_list(v: &[Num]) -> Num {
    let mut m = v[0];
    for x in &v[1..] {
        if num_lt(*x, m) {
            m = *x;
        }
    }
    m
}

/// max(a, b): the first unless the second is larger.
fn py_max2(a: Num, b: Num) -> Num {
    if num_lt(a, b) { b } else { a }
}

/// Python's round(x) to an int: ties to even.
pub fn py_round(x: Num) -> Result<i128> {
    match x {
        Num::Int(i) => Ok(i),
        Num::Float(f) if f.is_nan() => raise("ValueError", "cannot convert float NaN to integer"),
        Num::Float(f) if f.is_infinite() => raise("OverflowError", "cannot convert float infinity to integer"),
        Num::Float(f) => float_int(f.round_ties_even()),
    }
}

/// math.ceil(x) of a float.
fn py_ceil(f: f64) -> Result<i128> {
    if f.is_nan() {
        return raise("ValueError", "cannot convert float NaN to integer");
    }
    if f.is_infinite() {
        return raise("OverflowError", "cannot convert float infinity to integer");
    }
    float_int(f.ceil())
}

/// Python's format(x, ".Nf").
pub fn py_fixed(x: f64, places: usize) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    format!("{x:.places$}")
}

/// Python's format(x, ".0%"): x times 100 (one float multiply), then ".0f", then "%".
pub fn py_pct0(x: f64) -> String {
    format!("{}%", py_fixed(x * 100.0, 0))
}

/// Python's sum() of ints and floats (3.12 on: CPython's builtin_sum): ints added exactly while every item is an int; the first float is added to that
/// int sum by int + float; from there each item, an int converted to the nearest float, goes into Neumaier's compensated sum, the compensation added
/// at the end when it is not zero and finite. An empty sum is the int 0.
pub fn py_sum_nums(items: impl IntoIterator<Item = Num>) -> Result<Num> {
    let mut it = items.into_iter();
    let mut i_sum: i128 = 0;
    let first_float = loop {
        match it.next() {
            None => return Ok(Num::Int(i_sum)),
            Some(Num::Int(i)) => i_sum = i_sum.checked_add(i).map_or_else(|| unsupported("an integer past i128"), Ok)?,
            Some(Num::Float(x)) => break x,
        }
    };
    // the int sum + the first float (never -0.0: an int 0 plus -0.0 is 0.0), then kv's compensated float sum over it and the rest
    let fl = |v: Num| match v {
        Num::Int(i) => i as f64,
        Num::Float(f) => f,
    };
    Ok(crate::py_sum_floats(std::iter::once(i_sum as f64 + first_float).chain(it.map(fl))))
}

/// gguf_plan.loop_heads(path): a looped model's head count, 0 when the header is not a looped model or cannot be read.
pub fn loop_heads(path: &str) -> Result<i128> {
    let Some(first) = mc_gguf::shards(path).ok().and_then(|v| v.into_iter().next()) else { return Ok(0) };
    let Ok(m) = mc_gguf::read_meta(&first) else { return Ok(0) };
    let a = match mc_gguf::get(&m, "general.architecture") {
        Some(Meta::Str(s)) if !s.is_empty() => s.clone(),
        _ => return Ok(0), // not a str: `a + ".loop.count"` raises inside the try, or a falsy arch
    };
    let looped = match mc_gguf::get(&m, &format!("{a}.loop.count")) {
        Some(Meta::Int(i)) => *i > 1,
        _ => false, // a bool is never > 1
    };
    if !looped {
        return Ok(0);
    }
    let h = match mc_gguf::get(&m, &format!("{a}.attention.head_count")) {
        Some(Meta::List(l)) if !l.is_empty() => {
            if !l.iter().all(|x| matches!(x, Meta::Int(_) | Meta::Bool(_))) {
                return unsupported("a looped model's head_count list with other than ints");
            }
            l.iter().cloned().reduce(|a, b| if crate::int_of(&b) > crate::int_of(&a) { b } else { a })
        }
        other => other.cloned(),
    };
    Ok(match h {
        Some(Meta::Int(i)) if i > 0 => i,
        Some(Meta::Bool(true)) => 1,
        _ => 1,
    })
}

fn loop_bias_bytes(ctx: i128, ub: i128, n_head: i128) -> Result<i128> {
    if n_head == 0 || ctx == 0 {
        return Ok(0);
    }
    [ctx, ub, n_head, 4].iter().try_fold(2i128, |acc, x| acc.checked_mul(*x)).map_or_else(|| unsupported("an integer past i128"), Ok)
}

fn kv_f16_or_false(kv: &KvType) -> bool {
    matches!(kv, KvType::One(KvOne::Flag(false))) || matches!(kv, KvType::One(KvOne::Name(n)) if n == "f16")
}

/// The scaled figure of own_scaled: (MiB, from_ub, raw_mib, margin_mib, scaled).
type Scaled = (f64, i128, f64, f64, bool);

struct T<'a> {
    path: &'a str,
    a: &'a TuneArgs,
    lay: &'a Layout,
    mbuf: &'a [(i128, Buf)],
    new_build: bool,
    shape: Option<Vec<Option<Meta>>>,
    own_table: bool,
    heads_uncounted: i128,
    scaled_memo: HashMap<i128, Option<Scaled>>,
}

impl T<'_> {
    fn buf(&self, u: i128) -> Option<&Buf> {
        self.mbuf.iter().find(|e| e.0 == u).map(|e| &e.1)
    }

    fn compute_at(&self, u: i128) -> Option<Num> {
        self.buf(u).and_then(|b| b.compute_mib).filter(|v| truthy(*v))
    }

    /// own_at(u): a load of this engine at u (not borrowed from the other engine).
    fn own_at(&self, u: i128) -> bool {
        self.compute_at(u).is_some() && !self.buf(u).is_some_and(|b| b.buffer_engine.as_deref().is_some_and(|e| !e.is_empty()))
    }

    fn has_bias(&self, u: i128) -> bool {
        self.compute_at(u).is_some()
    }

    fn own_scaled(&mut self, u: i128) -> Option<Scaled> {
        if let Some(r) = self.scaled_memo.get(&u) {
            return *r;
        }
        let mut r = None;
        if u != 0 && self.new_build {
            let own: Vec<(i128, Num)> = self.mbuf.iter().filter(|(u0, b)| *u0 != 0 && *u0 != u && !b.borrowed())
                .filter_map(|(u0, b)| b.compute_mib.filter(|v| truthy(*v)).map(|v| (*u0, v))).collect();
            let twin = self.a.measured.as_ref().is_some_and(|m| m.twin);
            let fl = |v: Num| match v {
                Num::Int(i) => i as f64,
                Num::Float(f) => f,
            };
            let below: Vec<i128> = own.iter().map(|e| e.0).filter(|u0| *u0 < u).collect();
            let at = |u0: i128| fl(own.iter().find(|e| e.0 == u0).unwrap().1);
            if let Some(&u0) = below.iter().max() {
                let raw = at(u0);
                let plain = raw * u as f64 / u0 as f64;
                r = Some(if twin { (plain, u0, raw, 0.0, true) } else { (plain * tables::SCALE_MARGIN, u0, raw, plain * (tables::SCALE_MARGIN - 1.0), true) });
            } else if !own.is_empty() && self.shape.is_some() {
                let u0 = own.iter().map(|e| e.0).min().unwrap();
                let raw = at(u0);
                let plain = raw * u as f64 / u0 as f64;
                r = Some(if twin { (plain, u0, raw, 0.0, true) } else { (plain * tables::SCALE_DOWN_MARGIN, u0, raw, plain * (tables::SCALE_DOWN_MARGIN - 1.0), true) });
            } else if !own.is_empty() {
                let u0 = own.iter().map(|e| e.0).min().unwrap();
                let raw = at(u0);
                r = Some(if twin { (raw * u as f64 / u0 as f64, u0, raw, 0.0, true) } else { (raw, u0, raw, 0.0, false) });
            }
        }
        self.scaled_memo.insert(u, r);
        r
    }

    fn shape_buffer(&self, u: i128) -> Result<Option<(Num, &'static str, String)>> {
        let ctx = self.a.ctx;
        if !self.a.plugin {
            if self.shape.is_some() && self.own_table && u == 2048 && ctx == 65536 {
                if let Some(v) = tables::shape_compute_mib(self.shape.as_deref(), ctx, u)? {
                    return Ok(Some((v, "constant", format!("compute buffer at -ub {u}: our table for this model's shape on the stock engine (the stock loads on our PC and laptop measured 676 and 714 MiB at 64k, +25 % on the PC figure); a real start records this machine's own figure"))));
                }
            }
            return Ok(None);
        }
        let (v, m) = if self.shape.is_some() {
            let pairs: Vec<(i128, Num)> = self.mbuf.iter().filter_map(|(u0, b)| b.compute_mib.map(|v| (*u0, v))).collect();
            tables::scaled_compute_mib(&pairs, u)?
        } else {
            (None, None)
        };
        if let Some(v) = v {
            return Ok(Some((v, "probe", format!("compute buffer at -ub {u}: scaled from the load recorded at -ub {} on this machine (+{}; this model's buffer grows with the micro-batch)",
                                                m.unwrap(), py_pct0(tables::SCALE_MARGIN - 1.0)))));
        }
        let v = if self.own_table { tables::shape_compute_mib(self.shape.as_deref(), ctx, u)? } else { None };
        if let Some(v) = v {
            return Ok(Some((v, "constant", format!("compute buffer at -ub {u}: our table for this model's shape (estimated from plugin loads on our test laptop and PC; +25 % over the PC figure for Qwen3.6-35B, +10 % over the laptop's for Qwen4-35B); a real start records this machine's own figure"))));
        }
        Ok(None)
    }

    fn cbm(&mut self, u: i128, guess: bool) -> Result<Option<Num>> {
        let v = self.cbm0(u, guess)?;
        Ok(match v {
            Some(x) if !self.has_bias(u) => Some(add(x, Num::Int(0))?), // + loop_bias_mib(u), 0 here (no loop_n_head)
            other => other,
        })
    }

    fn cbm0(&mut self, u: i128, guess: bool) -> Result<Option<Num>> {
        if !self.own_at(u) {
            if let Some(s) = self.own_scaled(u) {
                return Ok(Some(Num::Float(s.0)));
            }
        }
        if let Some(v) = self.compute_at(u) {
            return Ok(Some(v));
        }
        let ctx = self.a.ctx;
        let table = if guess { Some(tables::compute_buffer_guess_mib(ctx, u)?) } else { tables::compute_buffer_mib(ctx, u).map(Num::Int) };
        let own = if table.is_some() { self.shape_buffer(u)? } else { None };
        if let Some(o) = own {
            return Ok(Some(o.0));
        }
        let Some(mut t) = table else { return Ok(None) };
        if let Some(r) = tables::table_raise_mib(ctx, u, self.path)? {
            t = py_max2(t, Num::Int(r));
        }
        Ok(Some(mul(t, Num::Float(tables::arch_table_factor(self.path)?))?))
    }

    fn block_full_for(&self, u: i128) -> Result<Num> {
        tables::long_prompt_block_bytes(self.lay, u, None, 0)
    }

    fn block_for(&self, u: i128) -> Result<Num> {
        if !self.a.plugin {
            return Ok(Num::Int(0));
        }
        if self.a.want_cache || !self.a.cut_block {
            return self.block_full_for(u);
        }
        let unc = if self.has_bias(u) { 0 } else { loop_bias_bytes(self.a.ctx, u, self.heads_uncounted)? };
        tables::long_prompt_block_bytes(self.lay, u, Some(self.a.ctx), unc)
    }

    /// draft_measured(u): the draft context's MiB recorded at a load with MTP on at the target -ub u: measured["drafts"][u] when the launcher gave the
    /// per -ub dict (`by_ub.get(u, by_ub.get(str(u)))`), else a bare draft_mib.
    fn draft_measured(&self, u: i128) -> Option<f64> {
        let pos = |v: Option<Num>| match v {
            Some(Num::Int(i)) if i > 0 => Some(i as f64),
            Some(Num::Float(f)) if f > 0.0 => Some(f),
            _ => None,
        };
        let m = self.a.measured.as_ref()?;
        match &m.drafts {
            Some(d) => {
                let (i, t) = ub_get(d, u);
                pos(i.or(t).copied())
            }
            None => pos(m.draft_mib),
        }
    }

    /// draft_own_compute(u): bytes the MTP draft needs on top of draft_for(u) when a GPU expert cache turns the compute sharing off: the recorded
    /// figure at u (measured["drafts_shared_compute"]) when the draft is measured; else 0 (the estimate's share needs mtp_draft_shared, not ported).
    fn draft_own_compute(&self, u: i128) -> f64 {
        if !self.a.mtp || self.draft_measured(u).is_none() {
            return 0.0;
        }
        let Some(sc) = self.a.measured.as_ref().and_then(|m| m.drafts_shared_compute.as_ref()) else { return 0.0 };
        let (i, t) = ub_get(sc, u);
        match i.or(t).copied() {
            Some(Num::Int(v)) if v > 0 => v as f64 * MIB as f64,
            Some(Num::Float(v)) if v > 0.0 => v * MIB as f64,
            _ => 0.0,
        }
    }

    /// draft_for(u): bytes of the MTP draft context (a float, 0.0 without MTP).
    fn draft_for(&self, u: i128) -> Result<f64> {
        if !self.a.mtp {
            return Ok(0.0);
        }
        if let Some(m) = self.draft_measured(u) {
            return Ok(m * MIB as f64);
        }
        let d = self.a.mtp_draft_ub.filter(|x| *x != 0).unwrap_or(u);
        Ok(crate::mtp_draft_estimate(self.path, self.a.ctx, d)?.0 * MIB as f64 + 0.0)
    }

    /// room_bytes(free, buf, reserve_gb, block) - fixed - draft_for(u)
    fn room(&self, free: Num, buf: Num, block: Num, fixed: Num, u: i128) -> Result<Num> {
        let r = sub(tables::room_bytes(free, buf, self.a.reserve_gb, block)?, fixed)?;
        sub(r, Num::Float(self.draft_for(u)?))
    }

    /// The largest -ub under fixed_u whose plan has room with its block (the smaller -ub the launcher offers), or None.
    fn smaller_fit(&mut self, free: Num, fixed: Num, fixed_u: i128) -> Result<Option<i128>> {
        for u in [2048, 1024, 512] {
            if u < fixed_u {
                if let Some(bu) = self.cbm(u, true)? {
                    let blk = self.block_for(u)?;
                    if gt0(self.room(free, bu, blk, fixed, u)?) {
                        return Ok(Some(u));
                    }
                }
            }
        }
        Ok(None)
    }

    fn is_scalable(&self) -> bool {
        tables::is_scalable_shape(mc_gguf::model_shape(self.path).as_deref())
    }
}

fn env_on(v: &Option<String>) -> Result<bool> {
    let Some(s) = v else { return Ok(false) };
    if !s.is_ascii() {
        return unsupported("an environment value with non-ASCII characters");
    }
    Ok(matches!(tables::py_strip(s).to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

/// gguf_plan.tune(path, **a) with reread=False.
pub fn tune(path: &str, a: &TuneArgs) -> Result<Tune> {
    // plan_rule_active(None): MOE_CACHE_PLAN_RULE "0" forces the table; any other non-empty value turns the rule on (not ported)
    if a.env.plan_rule.as_deref().is_some_and(|v| !v.is_empty() && v != "0") {
        return unsupported("the plan rule (MOE_CACHE_PLAN_RULE)");
    }
    let lay = mc_gguf::model_layout(path).map_err(PyErr::from)?;
    let Some(free0) = a.free.filter(|_| lay.n_layers != 0) else {
        return Ok(Tune { n_cpu_moe: 999, ub: 512, gpu_cache_mib: 0, why: vec!["no GPU memory information: all experts stay on the CPU, default micro-batch".into()],
                         inputs: vec![], rest: None });
    };
    let empty = Measured::default();
    let meas = a.measured.as_ref().unwrap_or(&empty);
    let mbuf = &meas.buffers[..];
    let ctx = a.ctx;
    let mut why: Vec<String> = Vec::new();
    let mut inputs: Vec<Input> = Vec::new();
    let note = |inputs: &mut Vec<Input>, setting: &'static str, value: Num, source: &'static str, text: String| -> Result<()> {
        inputs.push(Input { setting, value: py_round(value)?, source, why: text });
        Ok(())
    };
    let weights = match meas.non_expert_mib.filter(|v| truthy(*v)) {
        Some(w) => {
            let w = mul(w, Num::Int(MIB))?;
            note(&mut inputs, "gpu_weights_mib", Num::Float(div_mib(w)?), "measured",
                 "the model's weights on the GPU besides the expert layers, from llama-server's buffer lines at the last load on this machine and build".into())?;
            w
        }
        None => {
            let w = Num::Int(tables::gpu_fixed_weights_bytes(&lay, tables::skip_mtp_head(&lay, a.mtp, a.mtp_head_loaded)));
            let miss = meas.miss_weights.as_deref().filter(|s| !s.is_empty()).unwrap_or("no load of this model was recorded here");
            note(&mut inputs, "gpu_weights_mib", Num::Float(div_mib(w)?), "probe",
                 format!("the model's weights besides the expert layers, from the file's header (token_embd stays on the CPU); {miss}"))?;
            w
        }
    };
    let ctx_m = mbuf.iter().find_map(|(_, b)| b.context_mib.filter(|v| truthy(*v)));
    let kv = match ctx_m {
        Some(c) => {
            note(&mut inputs, "gpu_kv_mib", c, "measured", "KV cache and recurrent state at this context and KV type, from llama-server's buffer lines at the last load".into())?;
            mul(c, Num::Int(MIB))?
        }
        None => {
            let kvb = crate::kv::kv_bytes(path, ctx, &a.kv_q8, 4, None, false)?;
            let kv = match kvb {
                Some(v) => v,
                None => kv_or_flat(path, ctx, &a.kv_q8)?,
            };
            let mla = if mc_gguf::kv_is_mla(path) {
                "; MLA cache counted as latent + rope per layer with no V cache (llama.cpp llama-kv-cache.cpp: has_v = !is_mla); the indexer keys and the layer split are ASSUMED, not measured on a load of this model"
            } else {
                ""
            };
            let text = if kvb.is_some() {
                format!("KV cache and recurrent state at this context and KV type, from the file's header{mla}")
            } else {          // never a silent flat figure
                "KV cache at this context and KV type: the flat 40 KB per token (f16, scaled by the KV type), because this model's KV layout is not modelled from its header".to_string()
            };
            note(&mut inputs, "gpu_kv_mib", Num::Float(div_mib(kv)?), "probe", text)?;
            kv
        }
    };
    let fixed = add(weights, kv)?;
    let fs = a.free_source.as_deref();
    let gap: Num = if let Some(g) = meas.gap_mib {
        let g = mul(g, Num::Int(MIB))?;
        let ready = meas.gap_mib_how.as_ref().filter(|h| h.0 == "ready");
        let text = match ready {
            Some(h) => format!("what a load holds on the GPU beyond the buffers llama-server prints (driver, context), learned at ready time from plain llama-server's loads \
                                (llama-server's own GPU memory, or the free memory before a load minus after, minus its buffers); the largest of the last {} loads, a lone \
                                figure far above the rest left out; not in it: what the plugin allocates after the server is ready (its long-prompt block, the cache banks), \
                                which this plan counts itself{}", h.1,
                               meas.gap_mib_at.as_deref().filter(|s| !s.is_empty()).map(|s| format!(", measured {s}")).unwrap_or_default()),
            None => "what the free figure overstates (driver vs CUDA total, CUDA context, buffers made after load), from the memory tables of the last load".into(),
        };
        note(&mut inputs, "gpu_overhead_mib", Num::Float(div_mib(g)?), "measured", text)?;
        g
    } else if fs.is_some_and(|s| GAP_SOURCES.contains(&s)) {
        let g = Num::Float(tables::smi_gap_gib(fs) * 1073741824.0);
        note(&mut inputs, "gpu_overhead_mib", Num::Float(div_mib(g)?), "constant",
             "nvidia-smi's free figure is about this much above what CUDA can fill (RTX 4060 laptop, 8146 vs 7745 MiB at idle); no load recorded here".into())?;
        g
    } else if fs == Some("room") && tables::room_gap_first_start_mib(a.env.room_gap_mib.as_deref())? > 0.0 {
        let g = Num::Float(tables::room_gap_first_start_mib(a.env.room_gap_mib.as_deref())? * MIB as f64);
        let yours = a.env.room_gap_mib.as_deref().is_some_and(|v| !tables::py_strip(v).is_empty());
        let src = if yours { "your NJAE_ROOM_GAP_MIB" } else { "our PC's figure (RX 9070 XT, Windows, Vulkan: the overhead a load held beyond its buffers; NJAE_ROOM_GAP_MIB to change, 0 = none)" };
        note(&mut inputs, "gpu_overhead_mib", Num::Float(div_mib(g)?), if yours { "user" } else { "constant" }, format!("{src}, until this machine's first load is learned"))?;
        g
    } else {
        note(&mut inputs, "gpu_overhead_mib", Num::Int(0), "constant", format!("none counted for this free figure ({}); no load recorded here", fs.filter(|s| !s.is_empty()).unwrap_or("given")))?;
        Num::Float(0.0)
    };
    let draft_at = inputs.len();
    let free = sub(free0, gap)?;
    let new_build = a.llama_build.is_some_and(|b| b != 0 && b >= SMALL_OUTPUTS_BUILD);
    let free_ge = |x: f64| match free {
        Num::Int(i) => tables::float_int_cmp(x, i) != Ordering::Greater,
        Num::Float(f) => f >= x,
    };
    let stock_row = a.stock_row_ok && !a.plugin && {
        let sh = mc_gguf::model_shape(path);
        sh.as_deref().is_some_and(|s| tables::shape_is(s, &tables::QWEN35B_SHAPE))
    } && tables::qwen35b_dims_ok(path) && free_ge(STOCK_ROW_MIN_FREE) && ctx == 65536 && kv_f16_or_false(&a.kv_q8);
    let shape = if new_build && (a.plugin || stock_row) { mc_gguf::model_shape(path) } else { None };
    let shape = shape.filter(|s| tables::is_scalable_shape(Some(s.as_slice())));
    let own_table = shape.is_some() && kv_f16_or_false(&a.kv_q8);
    let heads_uncounted = if ctx < tables::BLOCK_FULL_CTX { loop_heads(path)? } else { 0 };
    let mut t = T { path, a, lay: &lay, mbuf, new_build, shape, own_table, heads_uncounted, scaled_memo: HashMap::new() };

    let fixed_ub = a.ub.filter(|u| *u != 0);
    let keep_1024 = ctx > 32768 && mc_gguf::sampling_meta(path).map_err(PyErr::from)?.arch.contains("gpt-oss");
    let try_4096 = a.long_prompt && fixed_ub.is_none() && !a.want_cache && !keep_1024;
    let mut ladder: Vec<i128> = match fixed_ub {
        Some(u) => vec![u],
        None => {
            let mut l = if try_4096 { vec![4096] } else { vec![] };
            l.extend(if keep_1024 { vec![1024, 512] } else { vec![2048, 1024, 512] });
            l
        }
    };
    if let (Some(m), None) = (a.floor_ub_max.filter(|m| *m != 0), fixed_ub) {
        ladder.retain(|u| *u <= m);
        if ladder.is_empty() {
            ladder = vec![m];
        }
    }
    let last = *ladder.last().unwrap();
    let mut best: Option<(i128, Num)> = None;
    for &u in &ladder {
        let Some(buf) = t.cbm(u, fixed_ub.is_some() || u == 4096)? else { continue };
        let block = t.block_for(u)?;
        let room = t.room(free, buf, block, fixed, u)?;
        if gt0(room) || u == 512 || fixed_ub.is_some() || u == last {
            best = Some((u, room));
            break;
        }
    }
    let (mut ub, mut room) = match best {
        Some(b) => b,
        None => {
            let Some(b) = t.cbm(512, true)? else { return unsupported("no compute buffer figure at -ub 512") };
            let blk = t.block_for(512)?;
            (512, t.room(free, b, blk, fixed, 512)?)
        }
    };
    let mut block = t.block_for(ub)?;
    let (mut ub_fit, mut ub_nofit) = (None, false);
    if let Some(fu) = fixed_ub {
        if a.plugin && truthy(block) && le0(room) && ge0(add(room, block)?) {
            ub_fit = t.smaller_fit(free, fixed, fu)?;
            ub_nofit = ub_fit.is_none();
        }
    }
    let mut ub_over = None;
    if let Some(fu) = fixed_ub {
        if gt0(free) && lt0(add(room, block)?) {
            let fit = t.smaller_fit(free, fixed, fu)?;
            ub_over = Some(UbOver {
                over_mib: py_ceil(div_mib(neg(add(room, block)?)?)?)?,
                fit,
                draft_mib: py_ceil(t.draft_for(ub)? / MIB as f64)?,
                draft_what: if a.mtp { Some("the MTP draft") } else { None },
                block_mib: floor_mib(block)?,
            });
        }
    }
    if fixed_ub.is_some() {
        why.push(format!("micro-batch {ub} as asked"));
    } else if a.want_cache && ub > 1024 && gt0(room) && (a.plugin || !a.keep_ub || num_lt(room, Num::Int(1536 * MIB))) {
        ub = 1024;
        let buf = t.cbm(1024, false)?.filter(|v| truthy(*v)).unwrap_or(Num::Int(0));
        block = t.block_for(1024)?;
        room = t.room(free, buf, block, fixed, 1024)?;
        why.push("GPU cache requested: micro-batch limited to 1024 (the cache gains more than a bigger batch)".into());
    }
    let mut cache_mib = if gt0(room) { floor_mib(room)? } else { 0 };
    // a GPU expert cache turns the MTP draft's compute sharing off: the cache gets the room less the draft's own buffer
    let own_c = t.draft_own_compute(ub);
    if own_c != 0.0 && a.want_cache {
        let c = sub(room, Num::Float(own_c))?;
        cache_mib = if gt0(c) { floor_mib(c)? } else { 0 };
    }
    let per = lay.expert_bytes_per_layer;
    let expert_total: Num = match per {
        Some(p) => Num::Float(p * lay.n_layers as f64),
        None => Num::Int(0),
    };
    let fit_lay = tables::loaded_layout(&lay, a.mtp, a.mtp_head_loaded)?;
    let fit_n = fit_lay.n_layers as i128;
    let static_n = fit_n - tables::gpu_layers_that_fit(&fit_lay, room)?;
    let block_mib = floor_mib(block)?;
    let n_cpu_moe_cache = a.want_cache && gt0(expert_total) && cache_mib >= 1536 && match expert_total {
        Num::Float(e) => !(0.04 * e).is_nan() && tables::float_int_cmp(0.04 * e, cache_mib * MIB) != Ordering::Greater,
        Num::Int(_) => false,
    };
    let mut n_cpu_moe: i128;
    if n_cpu_moe_cache {
        n_cpu_moe = 999;
        let Num::Float(e) = expert_total else { unreachable!() };
        let pct = (100 * cache_mib * MIB) as f64 / e;
        why.push(format!("GPU expert cache of {cache_mib} MiB ({} % of the experts; {block_mib} MiB kept free for the long-prompt GPU block)", py_fixed(pct, 0)));
    } else {
        cache_mib = 0;
        let gpu_layers = tables::gpu_layers_that_fit(&fit_lay, room)?;
        n_cpu_moe = fit_n - gpu_layers;
        let mtpb = (fit_lay.mtp_blocks as i128).min(gpu_layers);
        let place = if mtpb != 0 {
            format!("{} of {} layers of experts, plus the MTP head's block (used only with --mtp), stay on the GPU", gpu_layers - mtpb, fit_n - fit_lay.mtp_blocks as i128)
        } else {
            format!("{gpu_layers} layers of experts stay on the GPU")
        };
        why.push(format!("{place} ({block_mib} MiB kept free for the long-prompt GPU block{}", if a.want_cache { "; a cache would be under 1.5 GiB or under 4 % of the experts)" } else { ")" }));
    }
    why.push(if ub == 4096 {
        "micro-batch 4096 (long-prompt mode: the memory plan leaves room for it)".to_string()
    } else {
        let gain = PROMPT_GAIN.iter().find(|g| g.0 == ub).map_or(1.0, |g| g.1);
        format!("micro-batch {ub} (about {}x the prompt speed of 512)", py_fixed(gain, 2))
    });
    let comp = if fixed_ub.is_some() || best.is_none() || ub == 4096 { t.cbm(ub, true)? } else { t.cbm(ub, false)? };
    let comp_or0 = comp.filter(|v| truthy(*v)).unwrap_or(Num::Int(0));
    let mut compute_note: Option<String> = None;
    // why no record sized the compute buffer at THIS -ub (another -ub may have one), or why none is used at all
    let comp_miss: Option<String> = {
        let nonempty = |s: Option<&String>| s.filter(|s| !s.is_empty()).cloned();
        let (i, tx) = meas.miss_by_ub.as_deref().map_or((None, None), |d| ub_get(d, ub));
        nonempty(i).or_else(|| nonempty(tx)).or_else(|| nonempty(meas.miss.as_ref()))
    };
    let scaled = if t.own_at(ub) { None } else { t.own_scaled(ub) };
    if let Some(sc) = scaled {
        let mut n = if sc.4 {
            format!("forecast: compute buffer at -ub {ub} scaled from this engine's own load of this model at -ub {} ({} MiB x {ub}/{}", sc.1, py_fixed(sc.2, 0), sc.1)
                + &if sc.3 != 0.0 {
                    format!(", +{}, errs high)", py_pct0((if sc.1 > ub { tables::SCALE_DOWN_MARGIN } else { tables::SCALE_MARGIN }) - 1.0))
                } else {
                    "; the floor's comparison plan: no margin, so the floor errs strict)".to_string()
                }
        } else {
            format!("forecast: compute buffer at -ub {ub}: this engine's own load of this model at the larger -ub {} ({} MiB), not scaled down (errs high)", sc.1, py_fixed(sc.2, 0))
        };
        n += if t.is_scalable() { "" } else { "; the growth with -ub is NOT measured for this model's shape (our PC's pairs: Qwen3.6, Qwen4, Inkling 2 Mini)" };
        n += &format!(": no load at -ub {ub} yet; this -ub's first load replaces it");
        note(&mut inputs, "gpu_compute_mib", comp_or0, "forecast", n.clone())?;
        compute_note = Some(n);
    } else if t.compute_at(ub).is_some() {
        let mb = t.buf(ub).cloned().unwrap_or_default();
        let at10 = |at: &Option<String>| at.as_deref().filter(|s| !s.is_empty()).unwrap_or("time not recorded").chars().take(10).collect::<String>();
        let f0 = |x: Num| py_fixed(x.f(), 0);
        if let Some(fk) = &mb.from_kv {
            note(&mut inputs, "gpu_compute_mib", comp_or0, "measured",
                 format!("measured with KV type {} ({}), +{} MiB margin (max of 10 % and 128 MiB; the load itself was {} MiB at -ub {ub}): the compute buffer did not change \
                          with the KV type on our PC (f16 and q4_0 632 MiB, Qwen3.6-35B-A3B 64k, Vulkan only, n=1 each, forecast; not checked on CUDA or other backends); a load \
                          with this KV type replaces it", fk.kv, at10(&fk.at), f0(fk.margin_mib), f0(fk.raw_mib)))?;
        } else if let Some(fb) = &mb.from_build {
            let raw = f0(fb.raw_mib);
            let fit = fb.fit_text.as_deref().filter(|s| !s.is_empty());
            let why = match (&fb.neutral_patches, fit) {
                (Some(p), _) if !p.is_empty() => format!("(none: the two builds differ only by patch {}, a CPU-only patch by reading its source, with one equal GPU compute figure on our PC \
                                                          (n=1, forecast); the patch list is read from PATCHES-moe-cache.txt next to the server, which the kit builder checks against the \
                                                          build's own applied-patches manifest; the load itself was {raw} MiB at -ub {ub})", p.join(", ")),
                (_, Some(f)) if !f.starts_with("fit-figure rule not used") => format!("({f}; compute buffer only, the load itself was {raw} MiB at -ub {ub}; n=1 model on our PC, forecast)"),
                (_, f) => format!("(max of 10 % and 256 MiB; the load itself was {raw} MiB at -ub {ub}{})", f.map(|f| format!("; {f}")).unwrap_or_default()),
            };
            note(&mut inputs, "gpu_compute_mib", comp_or0, "measured",
                 format!("measured on build {} ({}), +{} MiB margin {why}: the same llama.cpp base tag, another build of it; this build's own load replaces it",
                         fb.build.chars().take(8).collect::<String>(), at10(&fb.at), f0(fb.margin_mib)))?;
        } else if let Some(bf) = &mb.buffer_forecast {
            note(&mut inputs, "gpu_compute_mib", comp_or0, "forecast",
                 format!("forecast: {} {} MiB + {} MiB margin {}; this engine's first load replaces it", if bf.engine == "plugin" { "the plugin" } else { "plain llama-server" },
                         f0(bf.raw_mib), f0(bf.margin_mib),
                         if bf.twin { "(the floor's comparison plan: no margin, so the floor errs strict) " } else {
                             "(this engine has no load of its own here yet, and another engine's compute buffer is not this one's: the margin is a rule of ours over the largest gap \
                              between the two engines in our PC's records, plain llama-server +404 MiB / +73 % over the plugin, Qwen3.6-35B-A3B 64k -ub 2048; two models measured, \
                              one load per engine each, so a third model can differ) " }))?;
        } else {
            let over = match mb.buffer_loads {
                Some(n) if n > 1 => format!("the largest of the last {} loads", n.min(8)),
                _ => "a recorded load".to_string(),
            };
            let at = mb.compute_mib_at.as_deref().filter(|s| !s.is_empty()).map(|s| format!(", measured {s}")).unwrap_or_default();
            let eng = match mb.buffer_engine.as_deref().filter(|e| !e.is_empty()) {
                Some(e) => {
                    let who = match e {
                        "stock" => ", from plain llama-server's loads",
                        "plugin" => ", from the plugin's loads",
                        _ => "",
                    };
                    let gap = mb.buffer_gap.as_ref().map(|g| format!(" times the ratio measured between the two engines here (x{}, the largest of {} pair(s), at context {} -ub {})",
                                                                       py_fixed(g.ratio.f(), 2), g.n, g.ctx, g.ub)).unwrap_or_default();
                    format!("{who}{gap} (this engine has none yet)")
                }
                None => String::new(),
            };
            note(&mut inputs, "gpu_compute_mib", comp_or0, "measured",
                 format!("llama-server's compute buffer at -ub {ub} and this context: {over}{at}{eng} (or the size a failed load asked for)"))?;
        }
    } else if let Some(own) = t.shape_buffer(ub)? {
        compute_note = Some(own.2.clone());
        let text = match &comp_miss {
            Some(m) => format!("{}; {m}", own.2),
            None => own.2,
        };
        note(&mut inputs, "gpu_compute_mib", comp_or0, own.1, text)?;
    } else {
        let af = tables::arch_table_factor(path)?;
        let ra = tables::table_raise_mib(ctx, ub, path)?;
        let mut n = format!("compute buffer at -ub {ub}: {COMPUTE_TABLE_LABEL}");
        if let Some(r) = ra {
            n += &format!(" raised to {r} MiB at this context for this model's shape (forecast: Qwen3.8-Flash-Next IQ3_XXS measured 1779 MiB at 64k -ub 2048 on our test PC, above the table's 1750)");
        }
        if af != 1.0 {
            n += &format!(" x{} for this architecture (forecast: one load of GLM-5.3-Flash measured 1164 MiB at 16k where the table gives 990)", py_fixed(af, 2));
        }
        n += if t.is_scalable() { "" } else { " (NOT measured for this model's shape: a model with a wider hidden size or more layers can need more)" };
        n += "; ";
        n += comp_miss.as_deref().unwrap_or("no recorded load was looked up for this plan");
        note(&mut inputs, "gpu_compute_mib", comp_or0, "constant", n)?;
    }
    let share = if a.want_cache { 1.0 } else { tables::block_weight_share(Some(ctx))? };
    let block_text = if !a.plugin {
        "0: stock llama-server runs no plugin, so no long-prompt block".to_string()
    } else if share >= 1.0 {
        "room for the plugin's long-prompt GPU block (one expert layer plus the batch's results, rule of ours)".to_string()
    } else {
        format!("room for the plugin's long-prompt GPU block at a short context: {} of one expert layer's weights (the plugin splits a bigger block) plus the batch's results, rule of ours{}",
                py_pct0(share), if heads_uncounted != 0 { "; a looped model's uncounted bias buffer keeps part of the full room" } else { "" })
    };
    note(&mut inputs, "long_prompt_block_mib", Num::Float(div_mib(block)?), "constant", block_text)?;
    note(&mut inputs, "gpu_reserve_mib", Num::Float(a.reserve_gb * 1e9 / MIB as f64), "constant",
         "kept free for other programs and growth (0.5 GB rule of ours, more when the desktop holds GPU memory, --gpu-margin)".into())?;
    let mut block_cap = if a.plugin && truthy(block) && share < 1.0 && num_lt(block, t.block_full_for(ub)?) { block_mib } else { 0 };
    let mins: Vec<Num> = [t.cbm(512, true)?, comp].into_iter().flatten().collect();
    let buf_min = if mins.is_empty() { Num::Int(0) } else { py_min_list(&mins) };
    let hard_room = t.room(free, buf_min, Num::Int(0), fixed, ub.min(512))?;
    if a.mtp {
        let own_mib = py_round(Num::Float(t.draft_own_compute(ub) / MIB as f64))?;
        let plus = if own_mib != 0 && cache_mib != 0 {
            format!("; plus its own compute buffer of {own_mib} MiB kept out of the GPU expert cache, whose borrow turns the sharing off")
        } else {
            String::new()
        };
        let row = match t.draft_measured(ub) {
            Some(d) => Input { setting: "mtp_draft_mib", value: py_round(Num::Float(d))?, source: "measured",
                               why: if own_mib != 0 {
                                   format!("MTP's draft context on the GPU (KV and h_nextn; its compute buffer is the target's, shared by this llama.cpp build), from llama-server's buffer lines at the last load with MTP on{plus}")
                               } else {
                                   "MTP's draft context on the GPU (KV, recurrent state and compute buffer), from llama-server's buffer lines at the last load with MTP on".into()
                               } },
            None => {
                let (d_mib, parts) = crate::mtp_draft_estimate(path, ctx, a.mtp_draft_ub.filter(|x| *x != 0).unwrap_or(ub))?;
                Input { setting: "mtp_draft_mib", value: py_round(Num::Float(d_mib))?, source: "constant", why: format!("MTP's draft context on the GPU, no load with MTP on recorded here: {parts}{plus}") }
            }
        };
        inputs.insert(draft_at, row);
    }
    if block_cap != 0 {
        let full = tune(path, &TuneArgs { cut_block: false, ..a.clone() })?;
        let above_floor = a.floor_ncmoe.is_some_and(|f| n_cpu_moe != 999 && a.plugin && !a.want_cache && n_cpu_moe > f);
        if !above_floor && (full.n_cpu_moe <= n_cpu_moe || full.gpu_cache_mib != 0) {
            return Ok(full);
        }
    }
    let mut block_cost_layers = 0;
    if a.plugin && a.cut_block && !a.want_cache && gt0(block) && n_cpu_moe != 999 {
        block_cost_layers = (tables::gpu_layers_that_fit(&fit_lay, add(room, block)?)? - (fit_n - n_cpu_moe)).max(0);
    }
    let comp_measured = inputs.iter().any(|r| r.setting == "gpu_compute_mib" && r.source == "measured");
    let (mut floor_slack, mut floor_block_off, mut floor_block_forecast, mut give_back) = (0, false, false, 0i128);
    let floor_on = a.floor_ncmoe.is_some_and(|f| n_cpu_moe != 999 && n_cpu_moe > f);
    let per_num = || per.map_or(Num::Int(0), Num::Float);
    let layer_bytes = |i: i128| fit_lay.expert_bytes_by_layer.iter().find(|p| p.0 as i128 == i).map_or_else(per_num, |p| Num::Int(p.1 as i128));
    if a.plugin && a.cut_block && !a.want_cache && gt0(block) && (floor_on || env_on(&a.env.prefill_no_layer_loss)?) {
        let no_blk_room = add(room, block)?;
        let mut gpu_no_blk = tables::gpu_layers_that_fit(&fit_lay, no_blk_room)?;
        if floor_on {
            gpu_no_blk = gpu_no_blk.min((fit_n - a.floor_ncmoe.unwrap()).max(0));
        }
        let cur_gpu = fit_n - n_cpu_moe;
        if gpu_no_blk > cur_gpu {
            let used_exp = py_sum_nums((fit_n - gpu_no_blk..fit_n).map(&layer_bytes))?;
            let mut slack_mib = floor_mib(sub(no_blk_room, used_exp)?)?.max(0);
            n_cpu_moe = fit_n - gpu_no_blk;
            block_cap = slack_mib.max(64);
            let share_f = tables::floor_block_pays_share(a.env.floor_block_share.as_deref())?;
            let pays_mib = float_int(py_floordiv(mul(Num::Float(share_f), block)?.f(), MIB as f64)?)?;
            // gguf_plan tune, the same loop: before the block is switched off, give back the fewest GPU expert layers that leave it its headroom
            // (the GPU layers are counted from the top index, as the slack above is; for a looped -ot placement the GPU layers are the use-count ones, and the
            // per-layer bytes differ only a little there)
            if floor_on && slack_mib < BLOCK_HEADROOM_MIN_MIB.max(pays_mib) && (comp_measured || !t.is_scalable()) && floor_keeps_block(&a.env.floor_keeps_block) {
                for k in 1..(gpu_no_blk - cur_gpu).max(0) {
                    let g = gpu_no_blk - k;
                    let used_k = py_sum_nums((fit_n - g..fit_n).map(&layer_bytes))?;
                    let slack_k = floor_mib(sub(no_blk_room, used_k)?)?.max(0);
                    if slack_k >= BLOCK_HEADROOM_MIN_MIB.max(pays_mib) {
                        give_back = k;
                        gpu_no_blk = g;
                        slack_mib = slack_k;
                        n_cpu_moe = fit_n - g;
                        block_cap = slack_mib.max(64);
                        break;
                    }
                }
            }
            if give_back > 0 {
                why.push(format!("never-slower floor: kept {gpu_no_blk} GPU expert layers, {give_back} fewer than plain llama.cpp's own plan, so the long-prompt GPU block keeps {slack_mib} MiB (over its {} MiB minimum) instead of being switched off, so long prompts still use the GPU for the CPU expert layers (NJAE_FLOOR_KEEPS_BLOCK=0 keeps llama.cpp's count with the block off)",
                                 BLOCK_HEADROOM_MIN_MIB.max(pays_mib)));
            } else if floor_on && slack_mib < BLOCK_HEADROOM_MIN_MIB.max(pays_mib) {
                if comp_measured || !t.is_scalable() {
                    floor_block_off = true;
                    block_cap = 0;
                    why.push(format!("never-slower floor: kept {gpu_no_blk} GPU expert layers as plain llama.cpp's own plan does (+{} vs the block reserve); {}", gpu_no_blk - cur_gpu,
                                     if slack_mib < BLOCK_HEADROOM_MIN_MIB {
                                         format!("the {slack_mib} MiB left is under the plugin's {BLOCK_HEADROOM_MIN_MIB} MiB block headroom, so the long-prompt GPU block is off")
                                     } else {
                                         format!("the {slack_mib} MiB left is under {pays_mib} MiB ({} of the block's {block_mib} MiB room), where the block would be split into many parts and run slower than without it (one PC run, forecast), so the long-prompt GPU block is off",
                                                 py_pct0(share_f))
                                     }));
                } else {
                    block_cap = block_mib.max(64);
                    floor_block_forecast = true;
                    why.push(format!("never-slower floor: kept {gpu_no_blk} GPU expert layers as plain llama.cpp's own plan does; the compute buffer here is our table's, not measured on this machine (for this model's shape it errs high in our records), so the long-prompt GPU block stays on, capped at {block_cap} MiB: the plugin checks the free GPU memory before each block and runs it on the CPU when there is not enough (a forecast, not measured)"));
                }
            } else if floor_on {
                why.push(format!("never-slower floor: kept {gpu_no_blk} GPU expert layers as plain llama.cpp's own plan does (+{} vs the block reserve); the long-prompt block gets the leftover {slack_mib} MiB", gpu_no_blk - cur_gpu));
            } else {
                why.push(format!("no-layer-loss rule (NJAE_PREFILL_NO_LAYER_LOSS=1): kept {gpu_no_blk} GPU expert layers (+{} vs block reserve); leftover block slack {slack_mib} MiB", gpu_no_blk - cur_gpu));
            }
            floor_slack = slack_mib;
        }
    }
    let pin_room = if a.plugin && !a.want_cache && gt0(block) && n_cpu_moe != 999 {
        let tot = add(room, block)?;
        let mut v = Vec::new();
        for n in 0..=fit_n {
            v.push(floor_mib(sub(tot, py_sum_nums((n..fit_n).map(&layer_bytes))?)?)?);
        }
        Some(PinRoom { block_room_by_cpu_layers: v, block_mib, block_off_under_mib: BLOCK_HEADROOM_MIN_MIB })
    } else {
        None
    };
    let floor = a.floor_ncmoe.filter(|_| n_cpu_moe != 999).map(|f| Floor { floor_block_mib: floor_slack, floor_ncmoe: f, floor_block_off, floor_block_forecast, floor_give_back: give_back });
    let rest = TuneRest {
        pin_room, floor, block_cost_layers, kv_mib: floor_mib(kv)?, block_cap_mib: block_cap, compute_mib: comp, loop_bias_mib: 0,
        gap_mib: py_round(Num::Float(div_mib(gap)?))?, plugin: a.plugin, static_n_cpu_moe: static_n, room_mib: floor_mib(room)?, cache_room_mib: if own_c != 0.0 { floor_mib(sub(room, Num::Float(own_c))?)? } else { floor_mib(room)? },
        hard_room_mib: floor_mib(hard_room)?, compute_note, record_miss: comp_miss.filter(|_| !comp_measured), block_mib: (ub_fit.is_some() || ub_nofit).then_some(block_mib), ub_fit, ub_nofit, ub_over,
    };
    Ok(Tune { n_cpu_moe, ub, gpu_cache_mib: cache_mib, why, inputs, rest: Some(rest) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_boundary_refuses_what_it_cannot_carry() {
        let f = |x: f64| Raw::Num(Num::Float(x));
        let load = |c: f64| Raw::Map(vec![("compute_mib".into(), f(c)), ("context_mib".into(), f(1.0))]);
        // {int(k): v}: "512" and "0512" are one key, in the first one's place with the last one's value; "x" raises int()'s ValueError
        let m = Measured::from_raw(&[("buffers".into(), Raw::Map(vec![("512".into(), load(1.0)), ("1024".into(), load(2.0)), ("0512".into(), load(3.0))]))]).unwrap();
        assert_eq!(m.buffers.iter().map(|b| (b.0, b.1.compute_mib)).collect::<Vec<_>>(), vec![(512, Some(Num::Float(3.0))), (1024, Some(Num::Float(2.0)))]);
        let e = Measured::from_raw(&[("buffers".into(), Raw::Map(vec![("x".into(), load(1.0))]))]).unwrap_err();
        assert_eq!((e.class.as_str(), e.msg.as_str()), ("ValueError", "invalid literal for int() with base 10: 'x'"));
        // every key tune reads is carried, in the types measured_loads writes; any other type is Unsupported, and its message names the key
        let s = |x: &str| Raw::Str(x.into());
        let i = |x: i128| Raw::Num(Num::Int(x));
        let fl = |x: f64| Raw::Num(Num::Float(x));
        let map = |v: Vec<(&str, Raw)>| Raw::Map(v.into_iter().map(|(k, v)| (k.to_string(), v)).collect());
        let good = Measured::from_raw(&[("gap_mib_at".into(), s("2027-01-01 10:00")), ("gap_mib_how".into(), Raw::List(vec![s("ready"), i(3)])),
            ("drafts".into(), Raw::Dict(vec![(i(512), fl(300.0))])), ("drafts_shared_compute".into(), map(vec![("512", fl(80.0))])), ("twin".into(), Raw::Bool(true)),
            ("miss".into(), s("m")), ("miss_by_ub".into(), map(vec![("1024", s("n"))])), ("miss_weights".into(), s("w"))]).unwrap();
        assert_eq!((good.gap_mib_how.clone(), good.twin, good.drafts.clone()), (Some(("ready".into(), 3)), true, Some(vec![(UbKey::Int(512), Num::Float(300.0))])));
        assert_eq!(good.drafts_shared_compute, Some(vec![(UbKey::Text("512".into()), Num::Float(80.0))]));
        let fb = map(vec![("build", s("abcdef0123")), ("at", Raw::None), ("raw_mib", fl(600.0)), ("margin_mib", fl(256.0)), ("neutral_patches", Raw::List(vec![s("0108")]))]);
        let one = |k: &str, v: Raw| Raw::Map(vec![("512".into(), map(vec![("compute_mib", fl(1.0)), (k, v)]))]);
        let b = Measured::from_raw(&[("buffers".into(), one("from_build", fb.clone()))]).unwrap();
        assert_eq!(b.buffers[0].1.from_build.as_ref().map(|f| (f.build.as_str(), f.neutral_patches.clone())), Some(("abcdef0123", Some(vec!["0108".to_string()]))));
        assert!(b.buffers[0].1.borrowed());
        for (k, v, why) in [("gap_mib_how", s("ready"), "gap_mib_how"), ("gap_mib_how", Raw::List(vec![s("ready"), fl(3.0)]), "gap_mib_how"),
                            ("drafts", map(vec![("0512", fl(1.0))]), "drafts"), ("drafts", Raw::Dict(vec![(fl(512.0), fl(1.0))]), "drafts"),
                            ("drafts", map(vec![("512", Raw::Bool(true))]), "drafts value"), ("twin", i(1), "twin"), ("miss", i(1), "miss"),
                            ("miss_by_ub", map(vec![("512", i(1))]), "miss_by_ub value")] {
            let e = Measured::from_raw(&[(k.into(), v.clone())]).unwrap_err();
            assert!(e.class == "Unsupported" && e.msg.contains(why), "{k} {v:?}: {e:?}");
            assert!(Measured::from_raw(&[(k.into(), Raw::None)]).is_ok(), "{k} None is allowed");
        }
        for (k, v, why) in [("buffer_loads", Raw::Bool(true), "buffer_loads"), ("buffer_engine", i(1), "buffer_engine"), ("buffer_legacy", s("y"), "buffer_legacy"),
                            ("buffer_forecast", map(vec![("engine", s("stock"))]), "without its \"raw_mib\""),
                            ("buffer_gap", map(vec![("ratio", fl(1.2)), ("mib", fl(1.0)), ("n", i(1)), ("ctx", i(1)), ("ub", s("512"))]), "buffer_gap"),
                            ("from_kv", map(vec![("kv", s("q8_0/q8_0")), ("at", Raw::None), ("raw_mib", fl(1.0)), ("margin_mib", fl(1.0)), ("extra", i(1))]), "\"extra\""),
                            ("from_build", map(vec![("build", s("b")), ("at", Raw::None), ("raw_mib", fl(1.0)), ("margin_mib", fl(1.0)), ("neutral_patches", s("0108"))]), "from_build")] {
            let e = Measured::from_raw(&[("buffers".into(), one(k, v.clone()))]).unwrap_err();
            assert!(e.class == "Unsupported" && e.msg.contains(why), "{k} {v:?}: {e:?}");
            assert!(Measured::from_raw(&[("buffers".into(), one(k, Raw::None))]).is_ok(), "{k} None is allowed");
        }
        // a stored time of any type is taken as Python prints it (lookup copies "at" as it is): str() when truthy, else none
        let m = Measured::from_raw(&[("gap_mib_at".into(), i(20270101)), ("buffers".into(), one("compute_mib_at", Raw::List(vec![s("x")])))]).unwrap();
        assert_eq!((m.gap_mib_at.as_deref(), m.buffers[0].1.compute_mib_at.as_deref()), (Some("20270101"), Some("['x']")));
        let m = Measured::from_raw(&[("gap_mib_at".into(), i(0)), ("buffers".into(), one("compute_mib_at", Raw::Bool(false)))]).unwrap();
        assert_eq!((m.gap_mib_at.as_deref(), m.buffers[0].1.compute_mib_at.as_deref()), (None, None));
        // error order: the -ub key's int() comes before the load's own types (Python's {int(k): v} runs first)
        let e = Measured::from_raw(&[("buffers".into(), Raw::Map(vec![("x".into(), map(vec![("buffer_loads", Raw::Bool(true))]))]))]).unwrap_err();
        assert_eq!(e.class, "ValueError");
        assert!(Measured::from_raw(&[("non_expert_mib_at".into(), Raw::Str("2027-01-01".into()))]).is_ok()); // not read by tune
        // keys a Python caller may hold as numbers: True is 1, 512.0 and 512.7 are 512 (int() truncates), all in first-place / last-value order
        let d = Raw::Dict(vec![(Raw::Num(Num::Float(512.7)), load(1.0)), (Raw::Bool(true), load(2.0)), (Raw::Num(Num::Int(512)), load(3.0))]);
        let m = Measured::from_raw(&[("buffers".into(), d)]).unwrap();
        assert_eq!(m.buffers.iter().map(|b| (b.0, b.1.compute_mib)).collect::<Vec<_>>(), vec![(512, Some(Num::Float(3.0))), (1, Some(Num::Float(2.0)))]);
        for (k, class) in [(Raw::Num(Num::Float(f64::NAN)), "ValueError"), (Raw::Num(Num::Float(f64::INFINITY)), "OverflowError"), (Raw::None, "TypeError"),
                           (Raw::Str(format!("{}512", "0".repeat(4300))), "Unsupported"), (Raw::List(vec![]), "Unsupported")] {
            let e = Measured::from_raw(&[("buffers".into(), Raw::Dict(vec![(k.clone(), load(1.0))]))]).unwrap_err();
            assert_eq!(e.class, class, "{k:?}");
        }
        assert!(Measured::from_raw(&[("buffers".into(), Raw::Map(vec![(format!("{}512", "0".repeat(4296)), load(1.0))]))]).is_ok()); // 4299 digits
        let ok = TuneRequest { reread: false, ..Default::default() };
        assert_ne!(tune_request("no-such-file.gguf", &ok).map_err(|e| e.class), Err("Unsupported".to_string()));
        let fr = TuneRequest { args: TuneArgs { free: Some(Num::Int(8 << 30)), ..TuneArgs::new() }, ..Default::default() };
        assert_ne!(tune_request("no-such-file.gguf", &fr).map_err(|e| e.class), Err("Unsupported".to_string()));
        // each left-out argument alone (reread off, so only it can refuse), then Python's default call with no free figure
        for (r, word) in [(TuneRequest { loop_ubs: Some(vec![128]), ..Default::default() }, "loop_ubs"), (TuneRequest { draft_model: Some("d.gguf".into()), ..Default::default() }, "draft model"),
                          (TuneRequest { fit_params: Some("f".into()), ..Default::default() }, "fit_params"), (TuneRequest { loop_compact: true, ..Default::default() }, "loop_compact"),
                          (TuneRequest { mtp_draft_shared: true, ..Default::default() }, "mtp_draft_shared"), (TuneRequest { loop_n_head: Some(4), ..Default::default() }, "loop_n_head"),
                          (TuneRequest { loop_stage_mib: Num::Float(0.5), ..Default::default() }, "loop_stage_mib"),
                          (TuneRequest { loop_stage_mib: Num::Float(f64::NAN), ..Default::default() }, "loop_stage_mib")] {
            let e = tune_request("no-such-file.gguf", &TuneRequest { reread: false, ..r.clone() }).unwrap_err();
            assert_eq!(e.class, "Unsupported", "{r:?}");
            assert!(e.msg.contains(word), "{word}: {}", e.msg);
        }
        let e = tune_request("no-such-file.gguf", &TuneRequest::default()).unwrap_err();
        assert!(e.class == "Unsupported" && e.msg.contains("reread"), "{e:?}");
    }

    #[test]
    fn plan_rule_env_is_refused_as_python_turns_it_on() {
        // plan_rule_on: any value but unset, "" and "0" turns the rule on (" " and "0 " too): refused before the file is read
        for v in ["1", " ", "0 ", "yes", "\t", "0\u{a0}", "\u{e9}"] {
            let a = TuneArgs { env: TuneEnv { plan_rule: Some(v.into()), ..TuneEnv::default() }, ..TuneArgs::new() };
            assert_eq!(tune("no-such-file.gguf", &a).unwrap_err().class, "Unsupported", "{v:?}");
        }
        for v in ["", "0"] {
            let a = TuneArgs { env: TuneEnv { plan_rule: Some(v.into()), ..TuneEnv::default() }, ..TuneArgs::new() };
            assert_ne!(tune("no-such-file.gguf", &a).map_err(|e| e.class), Err("Unsupported".to_string()), "{v:?}");
        }
    }

    #[test]
    fn text_and_number_rules_are_pythons() {
        // format(x, ".0f") rounds the exact binary value, ties to even; "-0" keeps the sign
        for (x, p, want) in [(0.5, 0, "0"), (1.5, 0, "2"), (2.5, 0, "2"), (-0.4, 0, "-0"), (0.125, 2, "0.12"), (0.375, 2, "0.38"), (1.26, 2, "1.26"), (1e16, 0, "10000000000000000")] {
            assert_eq!(py_fixed(x, p), want, "{x} .{p}f");
        }
        assert_eq!(py_pct0(tables::SCALE_MARGIN - 1.0), "10%");
        assert_eq!(py_pct0(0.25), "25%");
        assert_eq!(py_round(Num::Float(2.5)).unwrap(), 2);
        assert_eq!(py_round(Num::Float(-1.5)).unwrap(), -2);
        assert_eq!(py_round(Num::Float(f64::NAN)).unwrap_err().class, "ValueError");
        // sum(): ints exactly, then the first float by int + float, then compensated
        assert_eq!(py_sum_nums([Num::Int(3), Num::Int(4)]).unwrap(), Num::Int(7));
        assert_eq!(py_sum_nums(std::iter::empty()).unwrap(), Num::Int(0));
        assert_eq!(py_sum_nums([Num::Int(1), Num::Float(1e100), Num::Int(1), Num::Float(-1e100)]).unwrap(), Num::Float(1.0)); // Python 3.15: 1.0 (the first float meets the int sum unrounded)
        assert_eq!(py_sum_nums([Num::Float(1e100), Num::Int(1), Num::Float(-1e100)]).unwrap(), Num::Float(1.0));
    }
}
