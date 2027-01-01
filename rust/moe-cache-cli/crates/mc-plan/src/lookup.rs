//! The record lookup: planner/load_record.py `_read` and `lookup` with the helpers they call (`kv_name`, `patch_list_ok`, `neutral_patch_diff`,
//! `other_build_margin`, `fit_rule`, `kv_other_margin`, `engine_borrow_margin`, `engine_gap`, `_engine_view`), over the store as Python's json module
//! reads it ([`crate::pyjson`]). Python's value rules are kept: a bool counts as a number where `isinstance(x, (int, float))` takes it, `x or {}` and
//! `.get` on a value that is not a dict raise the same AttributeError, `str()` of any stored time is compared by code point, the first of equal times
//! wins. The errors Python raises out of lookup come back with its class and text (the caller turns them into its "could not be read" line). What the
//! port cannot answer as Python does is Unsupported: hand the decision to Python or refuse the plan, never "corrupt store, start fresh".
//! The fit probe (llama-fit-params) is the caller's: a closure called at most once, at the point where Python calls it. The store is read once per
//! call here; Python reads the file again for each lookup, which differs only while another process writes it.

use crate::pyjson::{self, py_eq, py_str, py_truthy};
use crate::tune::Raw;
use crate::{KvOne, KvType, Num, PyErr, Result};

/// load_record.KINDS: the store's parts, each a dict.
pub const KINDS: [&str; 7] = ["weights", "buffers", "overhead", "drafts", "edges", "cachefail", "served"];
/// load_record.DRAFT_PARSE: drafts recorded by an older parser are skipped.
pub const DRAFT_PARSE: i128 = 3;
const OTHER_BUILD_MARGIN_FRAC: f64 = 0.10;
const OTHER_BUILD_MARGIN_MIB: f64 = 256.0;
const COMPUTE_NEUTRAL_PATCH: &str = "0108";
const NEUTRAL_PATCH_DIGEST: &str = "eb8f96b720343d58";
const FIT_BAND: (f64, f64) = (0.8, 1.25);
const FIT_EQUAL: f64 = 0.01;
const FIT_FLOOR: f64 = 0.99;
static NONE: Raw = Raw::None;
static ONE: Raw = Raw::Num(Num::Int(1));
static ZERO: Raw = Raw::Num(Num::Int(0));

fn raise<T>(class: &str, msg: String) -> Result<T> {
    Err(PyErr { class: class.into(), msg })
}

fn unsupported<T>(msg: &str) -> Result<T> {
    raise("Unsupported", msg.into())
}

/// Python's type(v).__name__.
fn tname(v: &Raw) -> &'static str {
    match v {
        Raw::None => "NoneType",
        Raw::Bool(_) => "bool",
        Raw::Num(Num::Int(_)) => "int",
        Raw::Num(Num::Float(_)) => "float",
        Raw::Str(_) => "str",
        Raw::List(_) => "list",
        Raw::Map(_) | Raw::Dict(_) => "dict",
    }
}

/// `v.get(k)`: None when the dict has no such key; a value that is not a dict raises AttributeError as Python does.
fn get<'a>(v: &'a Raw, k: &str) -> Result<Option<&'a Raw>> {
    match v {
        Raw::Map(m) => Ok(m.iter().find(|(x, _)| x == k).map(|(_, v)| v)),
        Raw::Dict(m) => Ok(m.iter().find(|(x, _)| matches!(x, Raw::Str(s) if s == k)).map(|(_, v)| v)),
        other => raise("AttributeError", format!("'{}' object has no attribute 'get'", tname(other))),
    }
}

/// `v.get(k)` with None for a missing key, as a value.
fn getv<'a>(v: &'a Raw, k: &str) -> Result<&'a Raw> {
    Ok(get(v, k)?.unwrap_or(&NONE))
}

/// `(v or {}).get(k)`.
fn or_get<'a>(v: &'a Raw, k: &str) -> Result<&'a Raw> {
    if py_truthy(v) { getv(v, k) } else { Ok(&NONE) }
}

/// `x or y`.
fn or<'a>(x: &'a Raw, y: &'a Raw) -> &'a Raw {
    if py_truthy(x) { x } else { y }
}

/// `isinstance(v, (int, float))` (a bool is an int): its value as float(v).
fn num(v: &Raw) -> Option<f64> {
    match v {
        Raw::Bool(b) => Some(*b as i128 as f64),
        Raw::Num(Num::Int(i)) => Some(*i as f64),
        Raw::Num(Num::Float(f)) => Some(*f),
        _ => None,
    }
}

/// `isinstance(v, (int, float)) and v > 0`: float(v) when it holds.
fn pos(v: &Raw) -> Option<f64> {
    num(v).filter(|x| *x > 0.0)
}

/// Python's max(a, b): a unless b > a (so max(nan, 1.0) is nan).
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// `d[k] = v`: a key already there keeps its place.
fn set(m: &mut Vec<(String, Raw)>, k: &str, v: Raw) {
    match m.iter_mut().find(|(x, _)| x == k) {
        Some(e) => e.1 = v,
        None => m.push((k.into(), v)),
    }
}

fn s(x: &str) -> Raw {
    Raw::Str(x.into())
}

fn f(x: f64) -> Raw {
    Raw::Num(Num::Float(x))
}

/// `_read`: the store as Python reads loads.json. `file` is the file's bytes, or None when it cannot be opened (an OSError): that, a text json.load
/// refuses (a ValueError), a top level that is not a dict or a schema that is not 1 give the empty store; a part that is not a dict is replaced by {}.
/// pyjson's Unsupported (a store Python reads and this port cannot hold) is returned as it is, never taken for a corrupt store.
pub fn read_store(file: Option<&[u8]>) -> Result<Raw> {
    let empty = || Raw::Map(std::iter::once(("schema".to_string(), Raw::Num(Num::Int(1)))).chain(KINDS.iter().map(|k| (k.to_string(), Raw::Map(vec![])))).collect());
    let Some(bytes) = file else { return Ok(empty()) };
    let d = match pyjson::load_bytes(bytes) {
        Ok(d) => d,
        Err(e) if e.class == "ValueError" => return Ok(empty()),
        Err(e) => return Err(e),
    };
    let Raw::Map(mut m) = d else { return Ok(empty()) };
    let schema = m.iter().find(|(k, _)| k == "schema").map(|(_, v)| v.clone()).unwrap_or(Raw::None);
    if !py_eq(&schema, &Raw::Num(Num::Int(1)))? {
        return Ok(empty());
    }
    for k in KINDS {
        if !matches!(m.iter().find(|(x, _)| x == k).map(|(_, v)| v), Some(Raw::Map(_))) {
            set(&mut m, k, Raw::Map(vec![]));
        }
    }
    Ok(Raw::Map(m))
}

/// load_record.kv_name: one text for a KV type as the planner holds it.
pub fn kv_name(kv: &KvType) -> String {
    let part = |p: &KvOne| match p {
        KvOne::Flag(b) => (if *b { "True" } else { "False" }).to_string(),
        KvOne::Name(n) => n.clone(),
    };
    match kv {
        KvType::Pair(a, b) => format!("{}/{}", part(a), part(b)),
        KvType::One(KvOne::Flag(true)) => "q8_0/q8_0".into(),
        KvType::One(KvOne::Flag(false)) => "f16/f16".into(),
        KvType::One(KvOne::Name(n)) if n.is_empty() => "f16/f16".into(),
        KvType::One(KvOne::Name(n)) => format!("{n}/{n}"),
    }
}

/// str.isdigit() of one character: ASCII is answered; a non-ASCII character is not a digit when it is no number in Rust's tables and its category
/// has not changed since Unicode 3.2; any other is Unsupported (Python takes every Unicode digit, and the tables differ by version).
fn py_isdigit(c: char) -> Result<bool> {
    if c.is_ascii() {
        return Ok(c.is_ascii_digit());
    }
    if crate::pyjson::in_ranges(crate::pyjson_printable::VARIES, c as u32) || c.is_numeric() {
        return unsupported("str.isdigit() of a non-ASCII number in a patch list");
    }
    Ok(false)
}

fn four_digits(c: &str) -> Result<bool> {
    if c.chars().count() != 4 {
        return Ok(false);
    }
    for ch in c.chars() {
        if !py_isdigit(ch)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn hash_token(c: &str) -> bool {
    let b = c.as_bytes();
    b.len() == 17 && (b[0] == b'h' || b[0] == b'n') && b[1..].iter().all(|x| x.is_ascii_digit() || (b'a'..=b'f').contains(x))
}

/// load_record.patch_list_ok: a non-empty list of unique patch tokens (four digits, or "h" / "n" and 16 lower-case hex), one of them four digits.
pub fn patch_list_ok(x: &Raw) -> Result<bool> {
    let Raw::List(l) = x else { return Ok(false) };
    if l.is_empty() {
        return Ok(false);
    }
    for c in l {
        let Raw::Str(c) = c else { return Ok(false) };
        if !(four_digits(c)? || hash_token(c)) {
            return Ok(false);
        }
    }
    let t: Vec<&str> = l.iter().map(|c| if let Raw::Str(c) = c { c.as_str() } else { "" }).collect();
    for (i, c) in t.iter().enumerate() {
        if t[..i].contains(c) {
            return Ok(false);
        }
    }
    for c in &t {
        if four_digits(c)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn strs(x: &Raw) -> Vec<String> {
    match x {
        Raw::List(l) => l.iter().filter_map(|c| if let Raw::Str(c) = c { Some(c.clone()) } else { None }).collect(),
        _ => vec![],
    }
}

/// load_record.neutral_patch_diff: the patch numbers two valid lists differ by, when that is only the reviewed compute-neutral patch carried with its
/// digest and both share one content hash; else None.
pub fn neutral_patch_diff(patches: &Raw, other: &Raw) -> Result<Option<Vec<String>>> {
    if !(patch_list_ok(patches)? && patch_list_ok(other)?) {
        return Ok(None);
    }
    let (p, o) = (strs(patches), strs(other));
    let h = |l: &[String]| l.iter().filter(|c| c.starts_with('h')).cloned().collect::<Vec<_>>();
    let (h0, h1) = (h(&p), h(&o));
    if h0.len() != 1 || h0 != h1 {
        return Ok(None);
    }
    let mut diff: Vec<String> = p.iter().filter(|c| !o.contains(c)).chain(o.iter().filter(|c| !p.contains(c))).filter(|c| !c.starts_with('n')).cloned().collect();
    diff.sort();
    diff.dedup();
    if diff.is_empty() || diff.iter().any(|c| c != COMPUTE_NEUTRAL_PATCH) {
        return Ok(None);
    }
    for c in &diff {
        let side = if p.contains(c) { &p } else { &o };
        if !side.contains(&format!("n{NEUTRAL_PATCH_DIGEST}")) {
            return Ok(None);
        }
    }
    Ok(Some(diff))
}

/// load_record.other_build_margin.
pub fn other_build_margin(mib: f64, patches: &Raw, other: &Raw) -> Result<f64> {
    if neutral_patch_diff(patches, other)?.is_some() {
        return Ok(0.0);
    }
    Ok(py_max(mib * OTHER_BUILD_MARGIN_FRAC, OTHER_BUILD_MARGIN_MIB))
}

/// format(x, "+.Nf").
fn signed(x: f64, places: usize) -> String {
    let t = crate::tune::py_fixed(x, places);
    if t.starts_with('-') { t } else { format!("+{t}") }
}

/// A figure for fit_rule: an int or a float above 0 (a bool is not one).
fn fit_fig(v: &Raw) -> Option<f64> {
    match v {
        Raw::Num(Num::Int(i)) if *i > 0 => Some(*i as f64),
        Raw::Num(Num::Float(x)) if !(*x <= 0.0) => Some(*x),
        _ => None,
    }
}

/// load_record.fit_rule: (the margin, or None for no verdict, and the words).
pub fn fit_rule(raw: f64, fit_then: &Raw, fit_now: &Raw, recipe_then: &Raw, recipe_now: &Raw) -> Result<(Option<f64>, String)> {
    let Some(then) = fit_fig(fit_then) else { return Ok((None, "the donor's load has no fit figure stored".into())) };
    let Some(now) = fit_fig(fit_now) else { return Ok((None, "this build's llama-fit-params gave no figure".into())) };
    if !py_eq(recipe_then, recipe_now)? {
        return Ok((None, "the stored fit figure was taken with another probe recipe".into()));
    }
    let r = now / then;
    let (t0, n0) = (crate::tune::py_fixed(then, 0), crate::tune::py_fixed(now, 0));
    if (r - 1.0).abs() <= FIT_EQUAL {
        return Ok((Some(0.0), format!("llama-fit-params gives the same figure on both builds ({t0} vs {n0} MiB, within 1 %)")));
    }
    if FIT_BAND.0 <= r && r <= FIT_BAND.1 {
        let planned = raw * py_max(r, FIT_FLOOR);
        return Ok((Some(planned - raw), format!("llama-fit-params differs by {} % between the builds ({t0} vs {n0} MiB): the donor's load is scaled by that ratio",
                                                 signed(100.0 * (r - 1.0), 1))));
    }
    Ok((None, format!("llama-fit-params differs by {} % between the builds ({t0} vs {n0} MiB), outside 0.8-1.25: not trusted", signed(100.0 * (r - 1.0), 0))))
}

/// load_record.kv_other_margin.
pub fn kv_other_margin(raw: f64) -> f64 {
    py_max(0.10 * raw, 128.0)
}

/// load_record.engine_borrow_margin (ENGINE_BORROW; an engine it does not name takes the stock rule).
pub fn engine_borrow_margin(raw: f64, engine: &str) -> f64 {
    let (share, floor) = if engine == "plugin" { (0.10, 64.0) } else { (0.80, 450.0) };
    py_max(share * raw, floor)
}

/// `json.loads(k)` of a store key: None where Python's ValueError is caught (the entry is skipped).
fn key_parts(k: &str) -> Result<Option<Vec<Raw>>> {
    match pyjson::loads(k) {
        Ok(Raw::List(v)) => Ok(Some(v)),
        Ok(_) => Ok(None),
        Err(e) if e.class == "ValueError" => Ok(None),
        Err(e) => Err(e),
    }
}

fn map(v: &Raw) -> &[(String, Raw)] {
    match v {
        Raw::Map(m) => m,
        _ => &[],
    }
}

/// load_record.engine_gap: the largest compute-buffer ratio `engine` / `other` where both engines have a load of their own on this machine, build
/// and model; the first of equal ratios in file order is kept.
pub fn engine_gap(d: &Raw, machine: &str, build: &str, model: &str, engine: &str, other: &str) -> Result<Option<Raw>> {
    let mut best: Option<(f64, f64, Raw, Raw)> = None;
    let mut n = 0i128;
    for (k, e) in map(or(getv(d, "buffers")?, &NONE)) {
        let Some(v) = key_parts(k)? else { continue };
        if !(v.len() == 6 && py_eq(&v[0], &s(machine))? && py_eq(&v[1], &s(build))? && py_eq(&v[2], &s(model))? && matches!(e, Raw::Map(_))) {
            continue;
        }
        let by = or(getv(e, "by_engine")?, &NONE);
        let a_ = or_get(or_get(by, engine)?, "compute_mib")?;
        let o_ = or_get(or_get(by, other)?, "compute_mib")?;
        if let (Some(a), Some(o)) = (pos(a_), pos(o_)) {
            n += 1;
            let r = a / o;
            if best.as_ref().map_or(true, |b| r > b.0) {
                best = Some((r, a - o, v[3].clone(), v[4].clone()));
            }
        }
    }
    Ok(best.map(|(r, mib, ctx, ub)| Raw::Map(vec![("ratio".into(), f(r)), ("mib".into(), f(mib)), ("ctx".into(), ctx), ("ub".into(), ub), ("n".into(), Raw::Num(Num::Int(n)))])))
}

/// `str(engine or "stock")` for a stored engine.
fn engine_text(v: &Raw) -> Result<String> {
    py_str(or(v, &s("stock")))
}

/// load_record._engine_view: a buffers entry as one engine sees it (its own window over the entry's fields; a top-level fit figure is kept only when
/// the top level is that engine's).
pub fn engine_view(entry: &Raw, engine: &str) -> Result<Raw> {
    let sub = if matches!(entry, Raw::Map(_) | Raw::Dict(_)) { or_get(getv(entry, "by_engine")?, engine)? } else { &NONE };
    let Raw::Map(sub) = sub else { return Ok(entry.clone()) };
    let mut out: Vec<(String, Raw)> = map(entry).iter().filter(|(k, _)| k != "by_engine").cloned().collect();
    if engine_text(getv(entry, "engine")?)? != (if engine.is_empty() { "stock" } else { engine }) {
        out.retain(|(k, _)| k != "fit_mib" && k != "fit_recipe");
    }
    for (k, v) in sub {
        set(&mut out, k, v.clone());
    }
    Ok(Raw::Map(out))
}

/// `str(e.get("at") or "")`.
fn at_text(e: &Raw) -> Result<String> {
    py_str(or(getv(e, "at")?, &s("")))
}

/// What the fit probe gave: it raised (Python's `except Exception`), or it returned (None, or its tuple's items: the launcher's probe returns a
/// tuple, so a short one is Python's "tuple index out of range").
pub enum FitProbe {
    Raised,
    Returned(Option<Vec<Raw>>),
}

/// The arguments of load_record.lookup. `other_build_fit` is MOE_CACHE_OTHER_BUILD_FIT != "0" (other_build_fit_on), read by the caller.
#[derive(Debug, Clone)]
pub struct LookupArgs {
    pub machine: String,
    pub build: String,
    pub model: String,
    pub ctx: i128,
    pub ub: Option<i128>,
    pub kv: KvType,
    pub engine: String,
    pub mtp: bool,
    pub free_source: Option<String>,
    pub draft_ub: Option<i128>,
    pub base: Option<String>,
    pub fa: Option<String>,
    pub patches: Raw,
    pub other_build_fit: bool,
}

fn opt(v: &Option<String>) -> Raw {
    v.as_ref().map_or(Raw::None, |x| s(x))
}

fn truthy_str(v: &Option<String>) -> Option<&str> {
    v.as_deref().filter(|x| !x.is_empty())
}

/// Python's int(v) of a stored value.
fn raw_int(v: &Raw) -> Result<i128> {
    use mc_gguf::Meta;
    let m = match v {
        Raw::Bool(b) => Meta::Bool(*b),
        Raw::Num(Num::Int(i)) => Meta::Int(*i),
        Raw::Num(Num::Float(x)) => Meta::Float(*x),
        // past 4300 digits Python's message depends on how CPython reads the text: not answered here
        Raw::Str(t) if t.chars().filter(char::is_ascii_digit).count() > 4300 => return unsupported("int() of a string past Python's 4300-digit limit"),
        Raw::Str(t) => Meta::Str(t.clone()),
        Raw::None => return crate::py_int(None),
        other => return raise("TypeError", format!("int() argument must be a string, a bytes-like object or a real number, not '{}'", tname(other))),
    };
    crate::py_int(Some(&m))
}

/// The scan both fallbacks make over the buffers: the newest entry (as `engine` sees it) that `matches` accepts, with its key. Ties keep the first.
fn newest(d: &Raw, a: &LookupArgs, mut matches: impl FnMut(&[Raw], &Raw) -> Result<bool>) -> Result<Option<(Vec<Raw>, Raw)>> {
    let mut best: Option<(Vec<Raw>, Raw)> = None;
    for (k, e) in map(getv(d, "buffers")?) {
        let Some(v) = key_parts(k)? else { continue };
        if !(v.len() == 6 && py_eq(&v[0], &s(&a.machine))? && matches(&v, e)?) {
            continue;
        }
        let better = match &best {
            None => true,
            Some((_, b)) => at_text(&engine_view(e, &a.engine)?)? > at_text(b)?,
        };
        if better {
            best = Some((v, engine_view(e, &a.engine)?));
        }
    }
    Ok(best)
}

/// The part of both scans' tests that reads the entry: a dict whose view is this engine's, MTP setting and flash-attention setting, with a compute figure.
fn view_ok(e: &Raw, a: &LookupArgs, fa: &str) -> Result<bool> {
    if !matches!(e, Raw::Map(_)) {
        return Ok(false);
    }
    let e2 = engine_view(e, &a.engine)?;
    Ok(matches!(e2, Raw::Map(_)) && py_eq(getv(&e2, "engine")?, &s(&a.engine))? && matches!(getv(&e2, "mtp")?, Raw::Bool(m) if *m == a.mtp)
        && py_eq(getv(&e2, "fa")?, &s(fa))? && pos(getv(&e2, "compute_mib")?).is_some())
}

/// load_record.lookup over a store from [`read_store`]: the measured parts for this plan (keys in Python's order), or Python's error.
pub fn lookup(d: &Raw, a: &LookupArgs, fit_now: Option<&mut dyn FnMut() -> FitProbe>) -> Result<Raw> {
    if a.machine.is_empty() || a.build.is_empty() || a.model.is_empty() {
        return Ok(Raw::Map(vec![]));
    }
    let (m, b_, mo) = (s(&a.machine), s(&a.build), s(&a.model));
    let mut out: Vec<(String, Raw)> = Vec::new();
    let w = getv(getv(d, "weights")?, &pyjson::key_text(&[m.clone(), b_.clone(), mo.clone(), Raw::Bool(a.mtp)])?)?;
    if py_truthy(w) {
        if let Some(x) = num(getv(w, "non_expert_mib")?) {
            set(&mut out, "non_expert_mib", f(x));
            set(&mut out, "non_expert_mib_at", getv(w, "at")?.clone());
        }
    }
    let ub0 = a.ub.unwrap_or(0);
    let kvn = kv_name(&a.kv);
    let bkey = pyjson::key_text(&[m.clone(), b_.clone(), mo.clone(), Raw::Num(Num::Int(a.ctx)), Raw::Num(Num::Int(ub0)), s(&kvn)])?;
    let mut b = getv(getv(d, "buffers")?, &bkey)?.clone();
    let mut other_engine: Option<String> = None;
    if py_truthy(&b) && !py_truthy(getv(&b, "by_engine")?) {
        set(&mut out, "buffer_legacy", Raw::Bool(true));
    }
    let own = if py_truthy(&b) { or_get(getv(&b, "by_engine")?, &a.engine)?.clone() } else { Raw::None };
    if matches!(own, Raw::Map(_)) {
        b = own;
    } else if py_truthy(&b) && py_truthy(getv(&b, "by_engine")?) {
        let by = getv(&b, "by_engine")?.clone();
        other_engine = map(&by).iter().map(|(k, _)| k.clone()).find(|k| *k != a.engine);
        let oe = other_engine.as_deref().filter(|x| !x.is_empty());
        let ob = match oe {
            Some(o) => or(getv(&by, o)?, &Raw::Map(vec![])).clone(),
            None => Raw::Map(vec![]),
        };
        let gap = match oe {
            Some(o) => engine_gap(d, &a.machine, &a.build, &a.model, &a.engine, o)?,
            None => None,
        };
        if let Some(raw) = pos(getv(&ob, "compute_mib")?) {
            let Raw::Map(mut obm) = ob else { unreachable!("get() refused a value that is not a dict") };
            match gap {
                None => {
                    let mg = engine_borrow_margin(raw, &a.engine);
                    set(&mut obm, "compute_mib", f(raw + mg));
                    set(&mut out, "buffer_forecast", Raw::Map(vec![("engine".into(), opt(&other_engine)), ("raw_mib".into(), f(raw)), ("margin_mib".into(), f(mg))]));
                }
                Some(g) => {
                    let ratio = num(getv(&g, "ratio")?).expect("engine_gap's ratio");
                    set(&mut obm, "compute_mib", f(py_max(raw * ratio, 1.0)));
                    set(&mut out, "buffer_gap", g);
                }
            }
            b = Raw::Map(obm);
        }
    }
    if let Some(fa) = truthy_str(&a.fa) {
        if py_truthy(&b) && py_truthy(getv(&b, "fa")?) && !py_eq(getv(&b, "fa")?, &s(fa))? {
            b = Raw::None;
        }
    }
    for k in ["compute_mib", "context_mib"] {
        if py_truthy(&b) {
            if let Some(x) = pos(getv(&b, k)?) {
                set(&mut out, k, f(x));
                let at = or(getv(&b, &format!("{k}_at"))?, getv(&b, "at")?).clone();
                set(&mut out, &format!("{k}_at"), at);
            }
        }
    }
    if py_truthy(&b) {
        let l = getv(&b, "loads")?;
        if matches!(l, Raw::Bool(_) | Raw::Num(Num::Int(_))) {
            set(&mut out, "buffer_loads", l.clone());
        }
    }
    let has = |out: &Vec<(String, Raw)>, k: &str| out.iter().any(|(x, _)| x == k);
    if other_engine.as_deref().is_some_and(|x| !x.is_empty()) && has(&out, "compute_mib") {
        set(&mut out, "buffer_engine", opt(&other_engine));
    }
    let fa = truthy_str(&a.fa);
    if let (Some(base), Some(fa)) = (truthy_str(&a.base), fa) {
        if !has(&out, "compute_mib") {
            let best = newest(d, a, |v, e| {
                Ok(!py_eq(&v[1], &b_)? && py_eq(&v[2], &mo)? && py_eq(&v[3], &Raw::Num(Num::Int(a.ctx)))? && py_eq(&v[4], &Raw::Num(Num::Int(ub0)))?
                    && py_eq(&v[5], &s(&kvn))? && view_ok(e, a, fa)? && py_eq(getv(&engine_view(e, &a.engine)?, "base")?, &s(base))?)
            })?;
            if let Some((v, e2)) = best {
                let raw = pos(getv(&e2, "compute_mib")?).expect("a positive compute figure");
                let their = getv(&e2, "patches")?;
                let nd = neutral_patch_diff(&a.patches, their)?;
                let mut mg = other_build_margin(raw, &a.patches, their)?;
                let mut fit_text: Raw = Raw::None;
                if nd.is_none() && mg != 0.0 && a.other_build_fit {
                    if let Some(probe) = fit_now {
                        let got = match probe() {
                            FitProbe::Raised => None,
                            FitProbe::Returned(t) => t,
                        };
                        let got = got.filter(|t| !t.is_empty());
                        let item = |i: usize| -> Result<Raw> {
                            match &got {
                                None => Ok(Raw::None),
                                Some(t) => t.get(i).cloned().ok_or_else(|| PyErr { class: "IndexError".into(), msg: "tuple index out of range".into() }),
                            }
                        };
                        let (fig, recipe) = (item(0)?, item(1)?);
                        let (fm, text) = fit_rule(raw, getv(&e2, "fit_mib")?, &fig, getv(&e2, "fit_recipe")?, &recipe)?;
                        fit_text = s(&text);
                        if let Some(t) = &got {
                            if t.len() > 2 && matches!(t[0], Raw::None) {
                                fit_text = t[2].clone();
                            }
                        }
                        match fm {
                            Some(x) => mg = x,
                            None => {
                                let Raw::Str(t) = &fit_text else {
                                    return raise("TypeError", format!("can only concatenate str (not \"{}\") to str", tname(&fit_text)));
                                };
                                fit_text = s(&format!("fit-figure rule not used: {t}"));
                            }
                        }
                    }
                }
                let at = getv(&e2, "at")?.clone();
                set(&mut out, "compute_mib", f(raw + mg));
                set(&mut out, "compute_mib_at", at.clone());
                let mut cf = vec![("build".to_string(), v[1].clone()), ("at".into(), at), ("raw_mib".into(), f(raw)), ("margin_mib".into(), f(mg)),
                                  ("neutral_patches".into(), nd.map_or(Raw::None, |l| Raw::List(l.iter().map(|c| s(c)).collect())))];
                if py_truthy(&fit_text) {
                    cf.push(("fit_text".into(), fit_text));
                }
                set(&mut out, "compute_from", Raw::Map(cf));
            }
        }
    }
    if let Some(fa) = fa {
        if !has(&out, "compute_mib") {
            let best = newest(d, a, |v, e| {
                Ok(py_eq(&v[1], &b_)? && py_eq(&v[2], &mo)? && py_eq(&v[3], &Raw::Num(Num::Int(a.ctx)))? && py_eq(&v[4], &Raw::Num(Num::Int(ub0)))?
                    && !py_eq(&v[5], &s(&kvn))? && view_ok(e, a, fa)?)
            })?;
            if let Some((v, e2)) = best {
                let raw = pos(getv(&e2, "compute_mib")?).expect("a positive compute figure");
                let mg = kv_other_margin(raw);
                let at = getv(&e2, "at")?.clone();
                set(&mut out, "compute_mib", f(raw + mg));
                set(&mut out, "compute_mib_at", at.clone());
                set(&mut out, "compute_from_kv", Raw::Map(vec![("kv".into(), v[5].clone()), ("at".into(), at), ("raw_mib".into(), f(raw)), ("margin_mib".into(), f(mg))]));
            }
        }
    }
    let ov = getv(d, "overhead")?;
    let okey = |eng: &str| pyjson::key_text(&[m.clone(), b_.clone(), s(eng), Raw::Bool(false), opt(&a.free_source)]);
    let mut o = getv(ov, &okey(&a.engine)?)?;
    let has_gap = |o: &Raw| -> Result<bool> { Ok(py_truthy(o) && num(getv(o, "gap_mib")?).is_some()) };
    if !has_gap(o)? && (if a.engine.is_empty() { "stock" } else { a.engine.as_str() }) != "stock" {
        o = getv(ov, &okey("stock")?)?;
    }
    if has_gap(o)? {
        set(&mut out, "gap_mib", f(num(getv(o, "gap_mib")?).expect("checked")));
        set(&mut out, "gap_mib_at", getv(o, "at")?.clone());
        if py_eq(getv(o, "how")?, &s("ready"))? {
            let n = match or(getv(o, "recent")?, &NONE) {
                Raw::None => 0,
                Raw::Str(t) => t.chars().count(),
                Raw::List(l) => l.len(),
                Raw::Map(x) => x.len(),
                Raw::Dict(x) => x.len(),
                other => return raise("TypeError", format!("object of type '{}' has no len()", tname(other))),
            };
            set(&mut out, "gap_mib_how", Raw::List(vec![s("ready"), Raw::Num(Num::Int(n as i128))]));     // a tuple in Python: Raw has one sequence kind, and tune reads only its items
        }
    }
    if a.mtp {
        let dr = getv(getv(d, "drafts")?, &bkey)?;
        let want = match (a.draft_ub, a.ub) {
            (Some(x), _) if x != 0 => x,
            (_, Some(x)) => x,
            _ => 0,
        };
        let ok = py_truthy(dr) && {
            let mib = getv(dr, "draft_mib")?;
            pos(mib).is_some() && py_truthy(getv(dr, "draft_ub")?) && raw_int(getv(dr, "draft_ub")?)? >= want && {
                let p = or(getv(dr, "parse")?, &ONE);
                match p {
                    Raw::Bool(_) | Raw::Num(_) => num(p).expect("a number") >= DRAFT_PARSE as f64,
                    other => return raise("TypeError", format!("'>=' not supported between instances of '{}' and 'int'", tname(other))),
                }
            }
        };
        if ok {
            set(&mut out, "draft_mib", f(num(getv(dr, "draft_mib")?).expect("checked")));
            set(&mut out, "draft_mib_at", getv(dr, "at")?.clone());
            if let Some(x) = num(getv(dr, "shared_compute_mib")?) {
                set(&mut out, "draft_shared_compute_mib", f(x));
            }
        }
    }
    Ok(Raw::Map(out))
}

/// load_record.NO_LOAD_YET.
pub const NO_LOAD_YET: &str = "no load of this model was recorded on this machine yet (the first real start records it)";
/// The launcher's LOOP_UBS (bin/mcinc_stages2.py): the looped-model rule's micro-batches, looked up with the usual four.
pub const LOOP_UBS: [i128; 3] = [512, 256, 128];

/// load_record._short: str(x), cut to n characters with "...".
fn short(x: &Raw, n: usize) -> Result<String> {
    let t = py_str(x)?;
    Ok(if t.chars().count() <= n { t } else { t.chars().take(n - 3).collect::<String>() + "..." })
}

/// load_record._build_reason: why a stored load of another build was not used ("" when nothing keeps it out).
fn build_reason(kind: &str, e: &Raw, base: Option<&str>, engine: Option<&str>, fa: Option<&str>, mtp: bool) -> Result<String> {
    let generic = "another llama.cpp build (llama-server and its libraries changed; each build's buffers are measured again)";
    if kind != "buffers" || !matches!(e, Raw::Map(_)) {
        return Ok(generic.into());
    }
    let eb = getv(e, "base")?;
    let Some(base) = base.filter(|b| !b.is_empty()) else {
        return Ok(format!("{generic}; this build has no llama.cpp base tag (no PATCHES-moe-cache.txt next to it), so no other build's load is used"));
    };
    if !py_truthy(eb) {
        return Ok(format!("{generic}; that load has no llama.cpp base tag, so another build of the same tag cannot use it"));
    }
    if !py_eq(eb, &s(base))? {
        return Ok(format!("{generic}; that load is of llama.cpp {}, this build is {base}: only the same base tag is used", py_str(eb)?));
    }
    let mut why = Vec::new();
    let (ee, ef, em) = (getv(e, "engine")?, getv(e, "fa")?, getv(e, "mtp")?);
    if matches!(ee, Raw::None) || matches!(ef, Raw::None) || matches!(em, Raw::None) {
        why.push("it does not say its engine, MTP setting and flash attention (older store)".to_string());
    } else {
        if let Some(en) = engine {
            if !py_eq(ee, &s(en))? {
                why.push(format!("engine {} (this plan: {en})", py_str(ee)?));
            }
        }
        if py_truthy(em) != mtp {
            why.push(format!("MTP {} (this plan: MTP {})", if py_truthy(em) { "on" } else { "off" }, if mtp { "on" } else { "off" }));
        }
        if let Some(fa) = fa {
            if !py_eq(ef, &s(fa))? {
                why.push(format!("flash attention {} (this plan: {fa})", py_str(ef)?));
            }
        } else {
            why.push("this plan has no flash-attention figure".into());
        }
    }
    Ok(if why.is_empty() { String::new() } else { format!("a load of another build of the same llama.cpp base tag ({base}) was not used: {}", why.join("; ")) })
}

/// explain_miss's has(e, k): a dict with a figure above 0 at k.
fn has_fig(e: &Raw, k: &str) -> Result<bool> {
    Ok(matches!(e, Raw::Map(_)) && pos(getv(e, k)?).is_some())
}

/// The arguments of load_record.explain_miss.
pub struct MissArgs<'a> {
    pub machine: &'a str,
    pub build: &'a str,
    pub model: &'a str,
    pub ctx: i128,
    pub kv: &'a KvType,
    pub mtp: bool,
    pub base: Option<&'a str>,
    pub engine: Option<&'a str>,
    pub fa: Option<&'a str>,
}

/// explain_miss's describe: the stored load of this model that came closest, and what kept it out; None when none did.
fn describe(d: &Raw, a: &MissArgs, kind: &str, names: &[&str], want: &[Raw], ok_field: &dyn Fn(&Raw) -> Result<bool>, ubs: &[i128]) -> Result<Option<String>> {
    let mut best: Option<(usize, Vec<String>, Raw)> = None;
    for (k, e) in map(getv(d, kind)?) {
        let Some(v) = key_parts(k)? else { continue };
        if v.is_empty() || v.len() != want.len() || !py_eq(&v[2], &s(a.model))? || !ok_field(e)? {
            continue;
        }
        let mut diffs = Vec::new();
        for (j, name) in names.iter().enumerate() {
            match *name {
                "model" => {}
                "ub" => {
                    if !ubs.contains(&raw_int(or(&v[j], &ZERO))?) {
                        let list = ubs.iter().map(|u| u.to_string()).collect::<Vec<_>>().join(", ");
                        diffs.push(format!("micro-batch -ub {} (this plan: -ub {list}; the compute buffer grows with it)", py_str(&v[j])?));
                    }
                }
                _ if !py_eq(&v[j], &want[j])? => match *name {
                    "machine" => diffs.push(format!("another GPU or driver ({}; now {}): a new driver is measured again", short(&v[j], 40)?, short(&want[j], 40)?)),
                    "build" => {
                        let r = build_reason(kind, e, a.base, a.engine, a.fa, a.mtp)?;
                        if !r.is_empty() {
                            diffs.push(r);
                        }
                    }
                    "ctx" => diffs.push(format!("context {} (this plan: {})", py_str(&v[j])?, py_str(&want[j])?)),
                    "kv" => diffs.push(format!("KV type {} (this plan: {})", py_str(&v[j])?, py_str(&want[j])?)),
                    "mtp" => diffs.push(format!("{} (this plan: MTP {}; with MTP on llama.cpp also loads the MTP layer, so the weights differ)",
                                                if py_truthy(&v[j]) { "MTP on" } else { "MTP off" }, if py_truthy(&want[j]) { "on" } else { "off" })),
                    _ => {}
                },
                _ => {}
            }
        }
        if let Some(fa) = a.fa.filter(|x| !x.is_empty()) {
            if diffs.is_empty() && kind == "buffers" && matches!(e, Raw::Map(_)) && py_truthy(getv(e, "fa")?) && !py_eq(getv(e, "fa")?, &s(fa))? {
                diffs.push(format!("flash attention {} (this plan: {fa})", py_str(getv(e, "fa")?)?));
            }
        }
        // Python's score (len(diffs), -index) with `score < best`: fewer reasons win, and of equal counts the LATER entry
        if !diffs.is_empty() && best.as_ref().map_or(true, |b| diffs.len() <= b.0) {
            best = Some((diffs.len(), diffs, getv(e, "at")?.clone()));
        }
    }
    let Some((_, diffs, at)) = best else { return Ok(None) };
    let at = if py_truthy(&at) { py_str(&at)? } else { "time not recorded".into() };
    Ok(Some(format!("a stored load of this model ({at}) was skipped: {}", diffs.join("; "))))
}

fn int_dict(items: Vec<(i128, Raw)>) -> Raw {
    Raw::Dict(items.into_iter().map(|(k, v)| (Raw::Num(Num::Int(k)), v)).collect())
}

/// load_record.explain_miss: why the plan found no recorded load: {"buffers", "buffers_by_ub" (keyed by -ub), "weights"}, or {} with no machine,
/// build or model.
pub fn explain_miss(d: &Raw, a: &MissArgs, ubs: &[i128]) -> Result<Raw> {
    if a.machine.is_empty() || a.build.is_empty() || a.model.is_empty() {
        return Ok(Raw::Map(vec![]));
    }
    let mut ubs = ubs.to_vec();
    ubs.sort();
    ubs.dedup();
    let mut any = false;
    'scan: for kind in ["buffers", "weights"] {
        for (k, _) in map(getv(d, kind)?) {
            let p = key_parts(k)?;
            let third = match &p {
                None => Raw::None,
                Some(v) if v.is_empty() => Raw::None,
                Some(v) if v.len() < 3 => return raise("IndexError", "list index out of range".into()),
                Some(v) => v[2].clone(),
            };
            if py_eq(&third, &s(a.model))? {
                any = true;
                break 'scan;
            }
        }
    }
    if !any {
        return Ok(Raw::Map(vec![("buffers".into(), s(NO_LOAD_YET)), ("weights".into(), s(NO_LOAD_YET)),
                                ("buffers_by_ub".into(), int_dict(ubs.iter().map(|u| (*u, s(NO_LOAD_YET))).collect()))]));
    }
    let want_b = [s(a.machine), s(a.build), s(a.model), Raw::Num(Num::Int(a.ctx)), Raw::None, s(&kv_name(a.kv))];
    let bnames = ["machine", "build", "model", "ctx", "ub", "kv"];
    let bok = |e: &Raw| -> Result<bool> { Ok(has_fig(e, "compute_mib")? || has_fig(e, "context_mib")?) };
    let b = describe(d, a, "buffers", &bnames, &want_b, &bok, &ubs)?;
    let mut out = vec![("buffers".to_string(), s(&b.unwrap_or_else(|| "no load of this model at this context, micro-batch and KV type was recorded on this GPU and llama.cpp build".into())))];
    let mut by = Vec::new();
    for u in &ubs {
        let t = describe(d, a, "buffers", &bnames, &want_b, &bok, &[*u])?
            .unwrap_or_else(|| format!("no load of this model at -ub {u}, this context and KV type was recorded on this GPU and llama.cpp build"));
        by.push((*u, s(&t)));
    }
    out.push(("buffers_by_ub".into(), int_dict(by)));
    let want_w = [s(a.machine), s(a.build), s(a.model), Raw::Bool(a.mtp)];
    let w = describe(d, a, "weights", &["machine", "build", "model", "mtp"], &want_w, &|e: &Raw| has_fig(e, "non_expert_mib"), &ubs)?;
    out.push(("weights".into(), s(&w.unwrap_or_else(|| "no load of this model was recorded on this GPU and llama.cpp build".into()))));
    Ok(Raw::Map(out))
}

/// The store file as the launcher finds it: none there (os.path.isfile is False), there but not readable (Python's _read takes the OSError for an
/// empty store), or its bytes.
pub enum StoreFile<'a> {
    Missing,
    Unreadable,
    Bytes(&'a [u8]),
}

/// The inputs of bin/mcinc_loads.py measured_loads the caller has already read: the record switch (MOE_CACHE_LOAD_RECORD != "0"), whether the user
/// gave --vram, the GPU identity, build id and model id ("" when unknown), the llama.cpp base tag and patch codes of the build, and the plan's own figures.
#[derive(Debug, Clone)]
pub struct LoadsArgs {
    pub record_on: bool,
    pub vram_user: bool,
    pub gid: String,
    pub build: String,
    pub model_id: String,
    pub ctx: i128,
    pub kv: KvType,
    pub plugin: bool,
    pub mtp: bool,
    pub ub_asked: Option<String>,
    pub free_source: Option<String>,
    pub draft_ub: Option<i128>,
    pub fa: Option<String>,
    pub base: String,
    pub patches: Raw,
    pub floor_twin: bool,
    pub other_build_fit: bool,
}

/// `(ub_asked or "").isdigit()`, then int() of it.
fn asked_ub(t: &Option<String>) -> Result<Option<i128>> {
    let Some(t) = t.as_deref().filter(|x| !x.is_empty()) else { return Ok(None) };
    for c in t.chars() {
        if !py_isdigit(c)? {
            return Ok(None);
        }
    }
    raw_int(&s(t)).map(Some)
}

/// measured_loads' work inside its try: every error comes back to it.
fn loads_in(d: &Raw, a: &LoadsArgs, mut fit_probe: Option<&mut dyn FnMut(i128) -> FitProbe>) -> Result<Raw> {
    let engine = if a.plugin { "plugin" } else { "stock" };
    let mut ubs: Vec<i128> = [512, 1024, 2048, 4096].into_iter().chain(LOOP_UBS).chain(asked_ub(&a.ub_asked)?).collect();
    ubs.sort();
    ubs.dedup();
    let mut out: Vec<(String, Raw)> = Vec::new();
    let (mut drafts, mut shared): (Option<Vec<(i128, Raw)>>, Option<Vec<(i128, Raw)>>) = (None, None);
    let mut bufs: Vec<(i128, Raw)> = Vec::new();
    for &u in &ubs {
        let la = LookupArgs { machine: a.gid.clone(), build: a.build.clone(), model: a.model_id.clone(), ctx: a.ctx, ub: Some(u), kv: a.kv.clone(),
                              engine: engine.into(), mtp: a.mtp, free_source: a.free_source.clone(), draft_ub: if a.mtp { a.draft_ub } else { None },
                              base: Some(a.base.clone()), fa: a.fa.clone(), patches: a.patches.clone(), other_build_fit: a.other_build_fit };
        let mut at_u = fit_probe.as_deref_mut().map(|p| move || p(u));
        let m = lookup(d, &la, at_u.as_mut().map(|p| p as &mut dyn FnMut() -> FitProbe))?;
        let m = map(&m).to_vec();
        let mget = |k: &str| m.iter().find(|(x, _)| x == k).map(|(_, v)| v.clone());
        for k in ["non_expert_mib", "gap_mib", "gap_mib_at", "gap_mib_how", "draft_mib"] {
            if let Some(v) = mget(k) {
                set(&mut out, k, v);
            }
        }
        if let Some(dm) = mget("draft_mib") {
            if drafts.is_none() {
                out.push(("drafts".into(), Raw::None));      // its place in the dict: the first -ub with a draft
            }
            drafts.get_or_insert_with(Vec::new).push((u, dm));
            if let Some(sc) = mget("draft_shared_compute_mib") {
                if shared.is_none() {
                    out.push(("drafts_shared_compute".into(), Raw::None));
                }
                shared.get_or_insert_with(Vec::new).push((u, sc));
            }
        }
        let mut b: Vec<(String, Raw)> = ["compute_mib", "context_mib", "compute_mib_at", "buffer_loads", "buffer_engine", "buffer_gap", "buffer_forecast", "buffer_legacy"]
            .iter().filter_map(|k| mget(k).map(|v| (k.to_string(), v))).collect();
        let bf = b.iter().find(|(k, _)| k == "buffer_forecast").map(|(_, v)| v.clone());
        if let Some(bf) = bf.filter(py_truthy) {
            if a.floor_twin {
                set(&mut b, "compute_mib", getv(&bf, "raw_mib")?.clone());
                let mut t = map(&bf).to_vec();
                set(&mut t, "margin_mib", f(0.0));
                set(&mut t, "twin", Raw::Bool(true));
                set(&mut b, "buffer_forecast", Raw::Map(t));
            }
        }
        if !b.is_empty() {
            if let Some(cf) = mget("compute_from").filter(py_truthy) {
                set(&mut b, "from_build", cf);
            }
            if let Some(ck) = mget("compute_from_kv").filter(py_truthy) {
                set(&mut b, "from_kv", ck);
            }
            bufs.push((u, Raw::Map(b)));
        }
    }
    for (k, v) in [("drafts", drafts), ("drafts_shared_compute", shared)] {
        if let Some(v) = v {
            set(&mut out, k, int_dict(v));
        }
    }
    if !bufs.is_empty() {
        set(&mut out, "buffers", int_dict(bufs.clone()));
    }
    if a.floor_twin {
        set(&mut out, "twin", Raw::Bool(true));
    }
    let missing: Vec<i128> = ubs.iter().copied().filter(|u| !bufs.iter().any(|(x, b)| x == u && py_truthy(getv(b, "compute_mib").unwrap_or(&NONE)))).collect();
    let has_ne = out.iter().any(|(k, _)| k == "non_expert_mib");
    if !missing.is_empty() || !has_ne {
        let ma = MissArgs { machine: &a.gid, build: &a.build, model: &a.model_id, ctx: a.ctx, kv: &a.kv, mtp: a.mtp, base: Some(&a.base), engine: Some(engine), fa: a.fa.as_deref() };
        let why = explain_miss(d, &ma, &ubs)?;
        let wb = getv(&why, "buffers")?;
        if bufs.is_empty() && py_truthy(wb) {
            set(&mut out, "miss", wb.clone());
        }
        if !missing.is_empty() {
            let by = match getv(&why, "buffers_by_ub")? {
                Raw::Dict(m) => m.iter().filter(|(u, _)| matches!(u, Raw::Num(Num::Int(i)) if missing.contains(i))).cloned().collect(),
                _ => vec![],
            };
            set(&mut out, "miss_by_ub", Raw::Dict(by));
        }
        let ww = getv(&why, "weights")?;
        if !has_ne && py_truthy(ww) {
            set(&mut out, "miss_weights", ww.clone());
        }
    }
    Ok(Raw::Map(out))
}

/// bin/mcinc_loads.py measured_loads: what the recorded loads of this model on this machine and build measured, in the form tune takes
/// ([`crate::Measured::from_raw`]), or a "miss" saying why there is none. The fit probe is the caller's (None under --exact, with the probe off, or
/// when the tool is not there), called with the -ub of the lookup that needs it. Python's catch-all is kept: an error of the lookup becomes the
/// "could not be read" miss with its class and text; Unsupported is returned as it is (the decision goes to Python).
pub fn measured_loads(store: StoreFile, a: &LoadsArgs, fit_probe: Option<&mut dyn FnMut(i128) -> FitProbe>) -> Result<Raw> {
    let miss = |t: &str| Ok(Raw::Map(vec![("miss".into(), s(t))]));
    if !a.record_on {
        return miss("the load record is off (NJAE_LOAD_RECORD=0): recorded loads are neither stored nor used");
    }
    if a.vram_user {
        return miss("your --vram: the plan does not use recorded loads (they were measured against the card's own free memory, not a figure you set)");
    }
    let bytes = match store {
        StoreFile::Missing => return Ok(Raw::Map(vec![("miss".into(), s(NO_LOAD_YET)), ("miss_weights".into(), s(NO_LOAD_YET))])),
        StoreFile::Unreadable => None,
        StoreFile::Bytes(b) => Some(b),
    };
    if a.gid.is_empty() || a.build.is_empty() || a.model_id.is_empty() {
        let why = if a.gid.is_empty() { "the GPU (no name and driver could be read)" } else if a.build.is_empty() { "the llama.cpp build (its server program was not found)" } else { "the model file" };
        return miss(&format!("{why} could not be identified, so no recorded load can be matched"));
    }
    let got = read_store(bytes).and_then(|d| loads_in(&d, a, fit_probe));
    match got {
        Err(e) if e.class != "Unsupported" => miss(&format!("the load records could not be read ({}: {})", e.class, e.msg)),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn l(x: &[&str]) -> Raw {
        Raw::List(x.iter().map(|c| s(c)).collect())
    }

    const H: &str = "h0123456789abcdef";
    const N: &str = "neb8f96b720343d58";

    #[test]
    fn kv_names() {
        assert_eq!(kv_name(&KvType::One(KvOne::Flag(false))), "f16/f16");
        assert_eq!(kv_name(&KvType::One(KvOne::Flag(true))), "q8_0/q8_0");
        assert_eq!(kv_name(&KvType::One(KvOne::Name("q4_0".into()))), "q4_0/q4_0");
        assert_eq!(kv_name(&KvType::One(KvOne::Name("".into()))), "f16/f16");
        assert_eq!(kv_name(&KvType::Pair(KvOne::Name("q8_0".into()), KvOne::Flag(true))), "q8_0/True");
    }

    #[test]
    fn patch_lists() {
        assert!(patch_list_ok(&l(&["0001", H])).unwrap());
        assert!(!patch_list_ok(&l(&[H, N])).unwrap(), "hash tokens only");
        assert!(!patch_list_ok(&l(&["0001", "0001"])).unwrap(), "a duplicate");
        assert!(!patch_list_ok(&s("0001")).unwrap());
        assert!(!patch_list_ok(&l(&["0001", "h0123"])).unwrap());
        assert!(!patch_list_ok(&l(&["0001", "H0123456789abcdef"])).unwrap(), "upper-case prefix");
        assert_eq!(patch_list_ok(&l(&["\u{0660}\u{0661}\u{0662}\u{0663}"])).unwrap_err().class, "Unsupported", "Arabic-Indic digits: Python's isdigit()");
        assert!(!patch_list_ok(&l(&["0001", "abcé"])).unwrap(), "a letter is not a digit on any Python");
        assert_eq!(neutral_patch_diff(&l(&["0001", H]), &l(&["0001", H, "0108", N])).unwrap(), Some(vec!["0108".to_string()]));
        assert_eq!(neutral_patch_diff(&l(&["0001", H]), &l(&["0001", H, "0108"])).unwrap(), None, "no digest");
        assert_eq!(neutral_patch_diff(&l(&["0001", H]), &l(&["0001", H])).unwrap(), None, "identical lists keep the margin");
        assert_eq!(neutral_patch_diff(&l(&["0001", H]), &l(&["0001", "hffffffffffffffff", "0108", N])).unwrap(), None, "another content hash");
        assert_eq!(other_build_margin(1000.0, &Raw::None, &Raw::None).unwrap(), 256.0);
        assert_eq!(other_build_margin(3000.0, &Raw::None, &Raw::None).unwrap(), 300.0);
    }

    #[test]
    fn fit_rules() {
        let n = |x: f64| f(x);
        let r1 = s("r1");
        assert_eq!(fit_rule(900.0, &n(1000.0), &n(1004.0), &r1, &r1).unwrap(), (Some(0.0), "llama-fit-params gives the same figure on both builds (1000 vs 1004 MiB, within 1 %)".into()));
        let (m, t) = fit_rule(900.0, &n(1000.0), &n(900.0), &r1, &r1).unwrap();
        assert_eq!(t, "llama-fit-params differs by -10.0 % between the builds (1000 vs 900 MiB): the donor's load is scaled by that ratio");
        assert_eq!(m, Some(900.0 * 0.99 - 900.0));
        assert_eq!(fit_rule(900.0, &n(1000.0), &n(1500.0), &r1, &r1).unwrap().1,
                   "llama-fit-params differs by +50 % between the builds (1000 vs 1500 MiB), outside 0.8-1.25: not trusted");
        assert_eq!(fit_rule(900.0, &n(f64::NAN), &n(1000.0), &r1, &r1).unwrap().1,
                   "llama-fit-params differs by +nan % between the builds (nan vs 1000 MiB), outside 0.8-1.25: not trusted");
        assert_eq!(fit_rule(900.0, &Raw::Bool(true), &n(1000.0), &r1, &r1).unwrap().1, "the donor's load has no fit figure stored");
        assert_eq!(fit_rule(900.0, &n(1000.0), &Raw::None, &r1, &r1).unwrap().1, "this build's llama-fit-params gave no figure");
        assert_eq!(fit_rule(900.0, &n(1000.0), &n(1000.0), &r1, &s("r2")).unwrap().1, "the stored fit figure was taken with another probe recipe");
    }

    #[test]
    fn store_reads() {
        let kinds = |d: &Raw| map(d).iter().map(|(k, _)| k.clone()).collect::<Vec<_>>();
        let e = read_store(None).unwrap();
        assert_eq!(kinds(&e), ["schema", "weights", "buffers", "overhead", "drafts", "edges", "cachefail", "served"]);
        assert_eq!(read_store(Some(b"{\"schema\": 2}")).unwrap(), e, "another schema: the empty store");
        assert_eq!(read_store(Some(b"[1]")).unwrap(), e);
        assert_eq!(read_store(Some(b"\xff")).unwrap(), e, "not UTF-8");
        let d = read_store(Some(b"{\"buffers\": [1], \"schema\": true}")).unwrap();
        assert_eq!(kinds(&d)[..2], ["buffers".to_string(), "schema".to_string()], "a part that is not a dict keeps its place");
        assert_eq!(read_store(Some("{\"schema\": 1, \"x\": \"\\ud800\"}".as_bytes())).unwrap_err().class, "Unsupported", "never taken for a corrupt store");
    }

    #[test]
    fn errors_as_python() {
        let d = read_store(Some(br#"{"schema": 1, "buffers": {"[\"g\", \"b\", \"m\", 8192, 512, \"f16/f16\"]": [1]}}"#)).unwrap();
        let a = LookupArgs { machine: "g".into(), build: "b".into(), model: "m".into(), ctx: 8192, ub: Some(512), kv: KvType::One(KvOne::Flag(false)),
                             engine: "stock".into(), mtp: false, free_source: None, draft_ub: None, base: None, fa: None, patches: Raw::None, other_build_fit: true };
        assert_eq!(lookup(&d, &a, None).unwrap_err(), PyErr { class: "AttributeError".into(), msg: "'list' object has no attribute 'get'".into() });
        let a2 = LookupArgs { machine: "".into(), ..a };
        assert_eq!(lookup(&d, &a2, None).unwrap(), Raw::Map(vec![]), "no machine: nothing looked up");
    }

    fn loads_args() -> LoadsArgs {
        LoadsArgs { record_on: true, vram_user: false, gid: "g".into(), build: "b".into(), model_id: "m".into(), ctx: 8192, kv: KvType::One(KvOne::Flag(false)),
                    plugin: false, mtp: false, ub_asked: None, free_source: None, draft_ub: None, fa: Some("on".into()), base: "b13565".into(), patches: Raw::None,
                    floor_twin: false, other_build_fit: true }
    }

    fn miss_of(r: Raw) -> String {
        match getv(&r, "miss").unwrap() {
            Raw::Str(t) => t.clone(),
            other => panic!("no miss: {other:?}"),
        }
    }

    #[test]
    fn loads_early_outs() {
        let a = loads_args();
        assert!(miss_of(measured_loads(StoreFile::Bytes(b"{}"), &LoadsArgs { record_on: false, ..a.clone() }, None).unwrap()).starts_with("the load record is off"));
        assert!(miss_of(measured_loads(StoreFile::Bytes(b"{}"), &LoadsArgs { vram_user: true, ..a.clone() }, None).unwrap()).starts_with("your --vram"));
        assert_eq!(miss_of(measured_loads(StoreFile::Missing, &a, None).unwrap()), NO_LOAD_YET);
        assert_eq!(miss_of(measured_loads(StoreFile::Bytes(b"{}"), &LoadsArgs { build: "".into(), ..a.clone() }, None).unwrap()),
                   "the llama.cpp build (its server program was not found) could not be identified, so no recorded load can be matched");
        assert_eq!(miss_of(measured_loads(StoreFile::Unreadable, &a, None).unwrap()), NO_LOAD_YET, "an unreadable store reads as an empty one");
        let broken = br#"{"schema": 1, "weights": {"[\"g\", \"b\", \"m\", false]": "x"}}"#;
        assert_eq!(miss_of(measured_loads(StoreFile::Bytes(broken), &a, None).unwrap()),
                   "the load records could not be read (AttributeError: 'str' object has no attribute 'get')");
        let surrogate = "{\"schema\": 1, \"x\": \"\\ud800\"}";
        assert_eq!(measured_loads(StoreFile::Bytes(surrogate.as_bytes()), &a, None).unwrap_err().class, "Unsupported", "never a miss text");
        assert_eq!(asked_ub(&Some("0012".into())).unwrap(), Some(12));
        assert_eq!(asked_ub(&Some("1".repeat(4301))).unwrap_err().class, "Unsupported", "Python's over-limit message is not copied");
        assert_eq!(asked_ub(&Some("5_12".into())).unwrap(), None, "str.isdigit() is False for an underscore");
        assert_eq!(asked_ub(&Some("\u{0665}\u{0661}\u{0662}".into())).unwrap_err().class, "Unsupported");
    }

    #[test]
    fn miss_texts() {
        assert_eq!(short(&s("abcdefghij"), 8).unwrap(), "abcde...");
        assert_eq!(short(&Raw::Num(Num::Int(12)), 8).unwrap(), "12");
        let e = Raw::Map(vec![("base".into(), s("b13565")), ("engine".into(), s("plugin")), ("mtp".into(), Raw::Bool(true)), ("fa".into(), s("off"))]);
        assert_eq!(build_reason("buffers", &e, Some("b13565"), Some("stock"), Some("on"), false).unwrap(),
                   "a load of another build of the same llama.cpp base tag (b13565) was not used: engine plugin (this plan: stock); MTP on (this plan: MTP off); flash attention off (this plan: on)");
        assert!(build_reason("weights", &e, None, None, None, false).unwrap().starts_with("another llama.cpp build"));
        assert!(build_reason("buffers", &e, Some("b1"), None, None, false).unwrap().ends_with("that load is of llama.cpp b13565, this build is b1: only the same base tag is used"));
        let d = read_store(Some(br#"{"schema": 1, "buffers": {"[1]": {}}}"#)).unwrap();
        let kv = KvType::One(KvOne::Flag(false));
        let ma = MissArgs { machine: "g", build: "b", model: "m", ctx: 8192, kv: &kv, mtp: false, base: None, engine: None, fa: None };
        assert_eq!(explain_miss(&d, &ma, &[512]).unwrap_err(), PyErr { class: "IndexError".into(), msg: "list index out of range".into() }, "a short key, as Python");
    }

}
