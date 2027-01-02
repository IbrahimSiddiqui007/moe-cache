//! The placement planner, ported from the Python launcher with its rules kept. Shown equal, bit for bit (answers, error classes and texts), on every
//! input the planner fuzz gives (tests/launch_plan_contract_test.py --emit-fuzz: 10000 cases on 100 random headers, the machine stubs, the tables'
//! arguments) and on every reader fixture; the rest is the same rule by reading, not shown equal: the owed list below says what.
//!
//! Ported so far: planner/plan.py (the built-in GGUF reader `MiniGGUF` with its count checks, `plan_info` with header_int and the count caps), the figure of gguf_plan.mtp_draft_estimate_mib that plan_info uses, and the
//! KV cache size from the header (module kv: kv_bytes and its rules, _kv_or_flat), the compute-buffer tables, long-prompt block and layout helpers
//! of tune() (module tables), gguf_plan.mtp_draft_estimate_mib with its words, and tune() itself on its main path (module tune: what it leaves out is
//! listed there).
//! What Python reads from the machine (nvidia-smi, the AMD sysfs files, free RAM, the home folder) is an argument here: [`Machine`].
//!
//! Owed (not ported, or not the same yet):
//! - plan.py's optional `gguf` package reader: never used here (the Python oracle runs with MOE_PLAN_MINI=1, the built-in reader).
//! - `\d` in the split-name pattern matches ASCII digits only (Python's matches every Unicode decimal digit).
//! - The oracle is Python 3.15.3, the interpreter the Windows kit ships: its texts are the ones kept (every ZeroDivisionError says "division by zero";
//!   Python 3.12 and older word some forms otherwise).
//! - Non-ASCII characters in a layer tensor name, and int() of a string past i128 or with non-ASCII characters, give `Unsupported` (Python takes every
//!   Unicode digit, and integers of any size).
//! - Windows paths: the OS lowercase map of glob's normcase (Rust's to_lowercase differs on a few letters).
//! - Integers past i128 (Python's have no limit) and a float alignment past i128 give an `Unsupported` error, never a different answer.
//! - kv: a None header value in the KV arithmetic raises TypeError as Python does, with another text (a str or list gives Python's text).
//! - Thin or no fuzz cases (the same rules by reading, not shown equal): the looped-model KV rule reaches its answer on a few headers only; the
//!   `dense_first` window pattern (no table row in either language); an OSError from the model file; the machine readers' unreadable or garbled
//!   /proc/meminfo and AMD files (the Rust Machine takes the figures, not the files); and the `Unsupported` answers themselves.
//! - `Unsupported` where Python answers, by design (an input past what the port handles, never a silent other answer): gpu_layers_that_fit's
//!   room // per-layer past 1.7e38 (Python: n_layers; no real memory is that large); loaded_layout with more MTP blocks than layers (Python
//!   goes on with a negative top).

mod kv;
pub use kv::{KvOne, KvType, kv_bytes, kv_elems, kv_or_flat, py_sum_floats};
pub mod lookup;
pub mod net;
pub mod pyjson;
mod pyjson_printable;
pub mod tables;
pub mod tune;
pub use tune::{Buf, Measured, Raw, Tune, TuneArgs, TuneEnv, TuneRequest, tune, tune_request};

use mc_gguf::Meta;
use std::fs::File;
use std::io::{BufReader, Read};

const GIB: f64 = 1073741824.0;

/// A Python exception: its class name and its message. Class "Unsupported" marks an input this port does not handle (never a silent other answer).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyErr {
    pub class: String,
    pub msg: String,
}

pub type Result<T> = std::result::Result<T, PyErr>;

fn raise<T>(class: &str, msg: impl Into<String>) -> Result<T> {
    Err(PyErr { class: class.to_string(), msg: msg.into() })
}

fn unsupported<T>(what: &str) -> Result<T> {
    raise("Unsupported", what)
}

impl From<mc_gguf::Error> for PyErr {
    fn from(e: mc_gguf::Error) -> Self {
        PyErr { class: e.class().to_string(), msg: e.msg().to_string() }
    }
}

/// A Python number: an int (a bool counts as one) or a float.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Num {
    Int(i128),
    Float(f64),
}

impl Num {
    fn f(self) -> f64 {
        match self {
            Num::Int(i) => i as f64, // int to float rounds to nearest, ties to even, as Python's
            Num::Float(x) => x,
        }
    }
}

fn add(a: Num, b: Num) -> Result<Num> {
    match (a, b) {
        (Num::Int(x), Num::Int(y)) => x.checked_add(y).map(Num::Int).map_or_else(|| unsupported("an integer past i128"), Ok),
        _ => Ok(Num::Float(a.f() + b.f())),
    }
}

fn mul(a: Num, b: Num) -> Result<Num> {
    match (a, b) {
        (Num::Int(x), Num::Int(y)) => x.checked_mul(y).map(Num::Int).map_or_else(|| unsupported("an integer past i128"), Ok),
        _ => Ok(Num::Float(a.f() * b.f())),
    }
}

/// Python's int / int: the exact quotient rounded once to the nearest double (ties to even).
pub fn int_truediv(a: i128, b: i128) -> Result<f64> {
    if b == 0 {
        return raise("ZeroDivisionError", "division by zero");
    }
    let neg = (a < 0) != (b < 0);
    let (x, y) = (a.unsigned_abs(), b.unsigned_abs());
    if x == 0 {
        return Ok(if neg { -0.0 } else { 0.0 }); // Python: 0 / -5 is -0.0
    }
    let q = if x < (1 << 53) && y < (1 << 53) {
        x as f64 / y as f64
    } else {
        let (lx, ly) = ((128 - x.leading_zeros()) as i32, (128 - y.leading_zeros()) as i32);
        let s = 55 - (lx - ly); // the integer quotient then has 55 or 56 bits
        let (num, den) = if s >= 0 {
            match x.checked_shl(s as u32).filter(|v| v >> s == x) {
                Some(v) => (v, y),
                None => return unsupported("an integer division past i128"),
            }
        } else {
            match y.checked_shl((-s) as u32).filter(|v| v >> (-s) == y) {
                Some(v) => (x, v),
                None => return unsupported("an integer division past i128"),
            }
        };
        let (q, sticky) = (num / den, num % den != 0);
        let extra = (128 - q.leading_zeros()) as i32 - 53;
        let (mut m, low, half) = (q >> extra, q & ((1u128 << extra) - 1), 1u128 << (extra - 1));
        if low > half || (low == half && (sticky || m & 1 == 1)) {
            m += 1;
        }
        m as f64 * 2f64.powi(extra - s)
    };
    Ok(if neg { -q } else { q })
}

/// Python's float // float (CPython's float_floor_div).
pub fn py_floordiv(vx: f64, wx: f64) -> Result<f64> {
    if wx == 0.0 {
        return raise("ZeroDivisionError", "division by zero");
    }
    let mut m = vx % wx;
    let mut div = (vx - m) / wx;
    if m != 0.0 && ((wx < 0.0) != (m < 0.0)) {
        m += wx;
        div -= 1.0;
    }
    let _ = m;
    Ok(if div != 0.0 {
        let mut fl = div.floor();
        if div - fl > 0.5 {
            fl += 1.0;
        }
        fl
    } else {
        0f64.copysign(vx / wx)
    })
}

/// Python's int // int.
fn int_floordiv(a: i128, b: i128) -> Result<i128> {
    if b == 0 {
        return raise("ZeroDivisionError", "division by zero");
    }
    let q = a.checked_div(b).map_or_else(|| unsupported("an integer past i128"), Ok)?;
    Ok(if (a % b != 0) && ((a < 0) != (b < 0)) { q - 1 } else { q })
}

/// Python's int() of a float.
fn float_int(x: f64) -> Result<i128> {
    if x.is_nan() {
        return raise("ValueError", "cannot convert float NaN to integer");
    }
    if x.is_infinite() {
        return raise("OverflowError", "cannot convert float infinity to integer");
    }
    if x.abs() >= 1.7e38 {
        return unsupported("int() of a float past i128");
    }
    Ok(x.trunc() as i128)
}

fn type_name(v: Option<&Meta>) -> &'static str {
    match v {
        None => "NoneType",
        Some(Meta::Int(_)) => "int",
        Some(Meta::Float(_)) => "float",
        Some(Meta::Bool(_)) => "bool",
        Some(Meta::Str(_)) => "str",
        Some(Meta::List(_)) => "list",
    }
}

/// Python's int(v).
pub fn py_int(v: Option<&Meta>) -> Result<i128> {
    match v {
        Some(Meta::Int(i)) => Ok(*i),
        Some(Meta::Bool(b)) => Ok(*b as i128),
        Some(Meta::Float(x)) => float_int(*x),
        // mc-gguf's parse saturates past i128 and takes ASCII digits only: both cases are not answered here (Python reads any size and every Unicode digit)
        Some(Meta::Str(s)) => match mc_gguf::py_int_value(s) {
            Some(i) if i == i128::MAX || i == -i128::MAX => unsupported("int() of a string past i128"),
            Some(i) => Ok(i),
            None if !s.is_ascii() => unsupported("int() of a string with non-ASCII characters (Python takes every Unicode digit)"),
            None => raise("ValueError", format!("invalid literal for int() with base 10: {}", mc_gguf::py_repr(s))),
        },
        _ => raise("TypeError", format!("int() argument must be a string, a bytes-like object or a real number, not '{}'", type_name(v))),
    }
}

/// plan.py header_int(where, key, v, exc): a header number as an int, or `class` naming the key: a missing key, a value int() refuses (TypeError,
/// ValueError, OverflowError) and a float that is not a whole number are refused; the value is shown as repr(), cut at 200 characters.
fn header_int(place: &str, key: &str, v: Option<&Meta>, class: &str) -> Result<i128> {
    let Some(m) = v else { return raise(class, format!("{place}: the header has no {key}: cannot plan this model")) };
    let bad = matches!(m, Meta::Float(x) if !(x.is_finite() && x.fract() == 0.0)) // float.is_integer() is False for inf and nan too
        || matches!(m, Meta::Bool(_)); // a flag is not a header number (True was read as 1)
    let got = if bad { Err(PyErr { class: "ValueError".to_string(), msg: String::new() }) } else { py_int(Some(m)) };
    match got {
        Err(e) if matches!(e.class.as_str(), "TypeError" | "ValueError" | "OverflowError") => {
            let r = py_repr_meta(m);
            let r = if r.chars().count() > 200 { r.chars().take(200).collect::<String>() + "..." } else { r };
            raise(class, format!("{place}: the header's {key} is {r}, not a whole number: cannot plan this model"))
        }
        other => other,
    }
}

/// Python truthiness (NaN is true).
pub fn truthy(v: Option<&Meta>) -> bool {
    match v {
        None => false,
        Some(Meta::Int(i)) => *i != 0,
        Some(Meta::Float(x)) => *x != 0.0,
        Some(Meta::Bool(b)) => *b,
        Some(Meta::Str(s)) => !s.is_empty(),
        Some(Meta::List(l)) => !l.is_empty(),
    }
}

/// Python's repr() of a header value.
fn py_repr_meta(v: &Meta) -> String {
    match v {
        Meta::Str(s) => mc_gguf::py_repr(s),
        Meta::List(l) => format!("[{}]", l.iter().map(py_repr_meta).collect::<Vec<_>>().join(", ")),
        _ => py_str(Some(v)),
    }
}

/// Python's str() of a header value (an f-string field).
pub fn py_str(v: Option<&Meta>) -> String {
    match v {
        None => "None".to_string(),
        Some(Meta::Str(s)) => s.clone(),
        Some(Meta::Int(i)) => i.to_string(),
        Some(Meta::Bool(b)) => if *b { "True" } else { "False" }.to_string(),
        Some(Meta::Float(x)) => mc_gguf::py_float_repr(*x),
        Some(Meta::List(_)) => py_repr_meta(v.unwrap()),
    }
}

/// gguf_plan.hnum: a header size the KV readers may do arithmetic on: an int or a float, never a bool, a text or a list (those answer 'not modelled').
pub(crate) fn hnum(v: Option<&Meta>) -> bool {
    matches!(v, Some(Meta::Int(_) | Meta::Float(_)))
}

fn is_int(v: Option<&Meta>) -> bool {
    matches!(v, Some(Meta::Int(_) | Meta::Bool(_)))
}

fn int_of(v: &Meta) -> i128 {
    match v {
        Meta::Int(i) => *i,
        Meta::Bool(b) => *b as i128,
        _ => 0,
    }
}

// ---------------------------------------------------------------- the built-in reader (plan.py MiniGGUF)

/// What plan.py's MiniGGUF reads: the header fields in order (a key seen again keeps its place and takes the new value) and each tensor with its size
/// in bytes (the distance to the next tensor's offset; the last one ends at the end of the file).
#[derive(Debug, Clone, PartialEq)]
pub struct MiniGguf {
    pub fields: Vec<(String, Meta)>,
    pub tensors: Vec<(String, i128)>,
}

impl MiniGguf {
    pub fn get(&self, k: &str) -> Option<&Meta> {
        self.fields.iter().find(|e| e.0 == k).map(|e| &e.1)
    }
}

enum RdErr {
    Trunc,
    Py(PyErr),
}

impl From<PyErr> for RdErr {
    fn from(e: PyErr) -> Self {
        RdErr::Py(e)
    }
}

struct Rd {
    f: BufReader<File>,
    pos: u128,
    fsize: u128,
}

impl Rd {
    fn bytes(&mut self, n: usize) -> std::result::Result<Vec<u8>, RdErr> {
        let mut b = vec![0u8; n];
        let mut got = 0;
        while got < n {
            match self.f.read(&mut b[got..]) {
                Ok(0) => break,
                Ok(k) => got += k,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => return Err(RdErr::Trunc),
            }
        }
        self.pos += got as u128;
        if got < n {
            return Err(RdErr::Trunc); // struct.error: a short read
        }
        Ok(b)
    }
    fn arr<const N: usize>(&mut self) -> std::result::Result<[u8; N], RdErr> {
        Ok(self.bytes(N)?.try_into().unwrap())
    }
    fn u32(&mut self) -> std::result::Result<u32, RdErr> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    fn u64(&mut self) -> std::result::Result<u64, RdErr> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    fn left(&self) -> u128 {
        self.fsize.saturating_sub(self.pos)
    }
    fn skip(&mut self, n: u128) -> std::result::Result<(), RdErr> {
        if n > self.left() {
            return Err(RdErr::Trunc); // "GGUF header length past the end of the file"
        }
        self.f.seek_relative(n as i64).map_err(|_| RdErr::Trunc)?;
        self.pos += n;
        Ok(())
    }
}

/// MiniGGUF.SCALAR: the byte size of a scalar type, None for the others.
fn scalar_size(t: u32) -> Option<usize> {
    match t {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

fn scalar(b: &[u8], t: u32) -> Meta {
    match t {
        0 => Meta::Int(b[0] as i128),
        1 => Meta::Int(b[0] as i8 as i128),
        2 => Meta::Int(u16::from_le_bytes([b[0], b[1]]) as i128),
        3 => Meta::Int(i16::from_le_bytes([b[0], b[1]]) as i128),
        4 => Meta::Int(u32::from_le_bytes(b[..4].try_into().unwrap()) as i128),
        5 => Meta::Int(i32::from_le_bytes(b[..4].try_into().unwrap()) as i128),
        6 => Meta::Float(f32::from_le_bytes(b[..4].try_into().unwrap()) as f64),
        7 => Meta::Bool(b[0] != 0),
        10 => Meta::Int(u64::from_le_bytes(b[..8].try_into().unwrap()) as i128),
        11 => Meta::Int(i64::from_le_bytes(b[..8].try_into().unwrap()) as i128),
        _ => Meta::Float(f64::from_le_bytes(b[..8].try_into().unwrap())),
    }
}

fn val_err(m: String) -> RdErr {
    RdErr::Py(PyErr { class: "ValueError".to_string(), msg: m })
}

fn mini_read(path: &str) -> std::result::Result<MiniGguf, RdErr> {
    let file = File::open(path).map_err(|e| RdErr::Py(mc_gguf::os_err(e, path).into()))?;
    let fsize = file.metadata().map_err(|e| RdErr::Py(mc_gguf::os_err(e, path).into()))?.len() as u128; // Python's fstat raises OSError
    let mut f = Rd { f: BufReader::new(file), pos: 0, fsize };
    let magic = f.bytes(4);
    if !matches!(&magic, Ok(m) if m == b"GGUF") {
        return Err(val_err(format!("{path}: not a GGUF file")));
    }
    let rstr = |f: &mut Rd| -> std::result::Result<String, RdErr> {
        let n = f.u64()? as u128;
        if n > f.left() {
            return Err(RdErr::Trunc);
        }
        if n > 1 << 24 {
            return Err(val_err(format!("{path}: GGUF header string of {n} bytes")));
        }
        Ok(String::from_utf8_lossy(&f.bytes(n as usize)?).into_owned())
    };
    let rval = |f: &mut Rd, t: u32| -> std::result::Result<Meta, RdErr> {
        if let Some(sz) = scalar_size(t) {
            return Ok(scalar(&f.bytes(sz)?, t));
        }
        if t == 8 {
            return Ok(Meta::Str(rstr(f)?));
        }
        if t == 9 {
            let et = f.u32()?;
            let n = f.u64()? as u128;
            if let Some(sz) = scalar_size(et) {
                if et == 7 || n > 1 << 20 {
                    f.skip(n * sz as u128)?;
                    return Ok(Meta::List(vec![]));
                }
                if n * sz as u128 > f.left() {
                    return Err(RdErr::Trunc);
                }
                let b = f.bytes(n as usize * sz)?;
                return Ok(Meta::List(b.chunks(sz).map(|c| scalar(c, et)).collect()));
            }
            if et == 8 {
                if n * 8 > f.left() {
                    return Err(RdErr::Trunc);
                }
                for _ in 0..n {
                    if f.left() < 8 {
                        return Err(RdErr::Trunc);
                    }
                    let len = f.u64()? as u128;
                    f.skip(len)?;
                }
                return Ok(Meta::List(vec![]));
            }
            return Err(val_err(format!("{path}: GGUF array of type {et}")));
        }
        Err(val_err(format!("unknown GGUF value type {t}")))
    };
    let version = f.u32()?;
    let n_tensors = f.u64()?;
    let n_kv = f.u64()?;
    if version < 2 {
        return Err(val_err("GGUF version 1 is not supported".to_string()));
    }
    // MiniGGUF counted(): a count the rest of the file cannot hold is named, not read until the file ends (each pair is at least 13 bytes, each tensor 24)
    let counted = |f: &Rd, n: u64, what: &str, least: u128| {
        if n as u128 * least > f.left() {
            return Err(val_err(format!(
                "{path}: truncated header (the file ends inside the GGUF header): it says {n} {what}, more than its {fsize} bytes can hold"
            )));
        }
        Ok(())
    };
    counted(&f, n_kv, "key/value pairs", 13)?;
    let mut fields: Vec<(String, Meta)> = Vec::new();
    let mut field_idx: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for _ in 0..n_kv {
        let key = rstr(&mut f)?;
        let t = f.u32()?;
        let v = rval(&mut f, t)?;
        if let Some(&idx) = field_idx.get(&key) {
            fields[idx].1 = v;
        } else {
            field_idx.insert(key.clone(), fields.len());
            fields.push((key, v));
        }
    }
    let mut info: Vec<(String, u64)> = Vec::new();
    counted(&f, n_tensors, "tensors", 24)?;
    for _ in 0..n_tensors {
        let name = rstr(&mut f)?;
        let nd = f.u32()?;
        if nd > 8 {
            return Err(val_err(format!("{path}: tensor {} has {nd} dimensions", mc_gguf::py_repr(&name))));
        }
        f.skip(8 * nd as u128)?;
        f.u32()?;
        let off = f.u64()?;
        info.push((name, off));
    }
    let align = match fields.iter().find(|e| e.0 == "general.alignment") {
        Some((_, v)) => header_int(path, "general.alignment", Some(v), "ValueError").map_err(RdErr::Py)?, // a reader error stays a ValueError
        None => 32,
    };
    if !(1..=1 << 16).contains(&align) || align & (align - 1) != 0 {
        return Err(val_err(format!("{path}: GGUF alignment {align}")));
    }
    let data_off = (f.pos as i128 + align - 1) / align * align;
    let size = fsize as i128 - data_off;
    let mut order: Vec<usize> = (0..info.len()).collect();
    order.sort_by_key(|&i| info[i].1); // stable, as Python's sorted
    let mut sizes = vec![0i128; info.len()];
    for (k, &i) in order.iter().enumerate() {
        let end = if k + 1 < order.len() { info[order[k + 1]].1 as i128 } else { size };
        sizes[i] = (end - info[i].1 as i128).max(0);
    }
    Ok(MiniGguf { fields, tensors: info.into_iter().zip(sizes).map(|((n, _), s)| (n, s)).collect() })
}

/// plan.py MiniGGUF(path): the header, or the error Python raises (a ValueError that says the file ends inside the header, as MiniGGUF.__init__ turns
/// struct.error and the "past the end of the file" errors into).
pub fn mini_gguf(path: &str) -> Result<MiniGguf> {
    match mini_read(path) {
        Ok(m) => Ok(m),
        Err(RdErr::Py(e)) if !(e.class == "ValueError" && e.msg.contains("past the end of the file")) => Err(e),
        Err(_) => raise("ValueError", format!("{path}: truncated header (the file ends inside the GGUF header)")),
    }
}

// ---------------------------------------------------------------- gguf_plan.mtp_draft_estimate_mib (its figure; plan_info uses only that)

const MTP_DRAFT_GIB: f64 = 0.85;
const MTP_DRAFT_FIT_CTX: i128 = 32768;
const MTP_DRAFT_COMPUTE_MIB_AT0: f64 = 81.7;
const MTP_DRAFT_COMPUTE_MIB_PER_UB: f64 = 0.2826;
const MTP_DRAFT_HNEXTN_MIB: f64 = 64.1;

/// Python's list[a:b] bounds.
fn slice_bounds(len: usize, a: i128, b: i128) -> (usize, usize) {
    let n = len as i128;
    let fix = |x: i128| if x < 0 { (x + n).max(0) } else { x.min(n) };
    let (a, b) = (fix(a), fix(b));
    (a as usize, b.max(a) as usize)
}

/// A Python value in mtp_draft_kv_bytes' arithmetic: a number with its type's name (a header bool stays "bool" for the error texts), a str or a list
/// (only the type matters: a str or list times an int repeats it, and every path ends in a product with a float or a TypeError, as Python's does).
#[derive(Clone, Copy)]
enum Pv {
    N(Num, &'static str),
    S,
    L,
}

impl Pv {
    fn of(v: &Meta) -> Pv {
        match v {
            Meta::Int(i) => Pv::N(Num::Int(*i), "int"),
            Meta::Bool(b) => Pv::N(Num::Int(*b as i128), "bool"),
            Meta::Float(x) => Pv::N(Num::Float(*x), "float"),
            Meta::Str(_) => Pv::S,
            Meta::List(_) => Pv::L,
        }
    }
    fn num(x: Num) -> Pv {
        Pv::N(x, if matches!(x, Num::Float(_)) { "float" } else { "int" })
    }
    fn tn(self) -> &'static str {
        match self {
            Pv::N(_, t) => t,
            Pv::S => "str",
            Pv::L => "list",
        }
    }
    fn mul(self, b: Pv) -> Result<Pv> {
        let seq = |s: Pv, o: Pv| match o {
            Pv::N(_, "int" | "bool") => Ok(s),
            _ => raise("TypeError", format!("can't multiply sequence by non-int of type '{}'", o.tn())),
        };
        match (self, b) {
            (Pv::N(x, _), Pv::N(y, _)) => Ok(Pv::num(mul(x, y)?)),
            (Pv::N(_, _), s) => seq(s, self),
            (s, o) => seq(s, o),
        }
    }
    fn add(self, b: Pv) -> Result<Pv> {
        match (self, b) {
            (Pv::N(x, _), Pv::N(y, _)) => Ok(Pv::num(add(x, y)?)),
            (Pv::S, Pv::S) => Ok(Pv::S),
            (Pv::L, Pv::L) => Ok(Pv::L),
            (Pv::S | Pv::L, o) => raise("TypeError", format!("can only concatenate {t} (not \"{}\") to {t}", o.tn(), t = self.tn())),
            (n, o) => raise("TypeError", format!("unsupported operand type(s) for +: '{}' and '{}'", n.tn(), o.tn())),
        }
    }
    fn into_num(self) -> Num {
        match self {
            Pv::N(x, _) => x,
            _ => unreachable!("a sequence past a product with a float"),
        }
    }
}

/// gguf_plan.mtp_draft_kv_bytes(path, ctx): the MTP draft's KV cache in bytes (an int 0 or a float).
pub fn mtp_draft_kv_bytes(path: &str, ctx: i128) -> Result<Num> {
    let Some(first) = mc_gguf::shards(path).ok().and_then(|v| v.into_iter().next()) else { return Ok(Num::Int(0)) };
    let Ok(m) = mc_gguf::read_meta(&first) else { return Ok(Num::Int(0)) };
    let arch = py_str(mc_gguf::get(&m, "general.architecture"));
    let g = |k: &str| mc_gguf::get(&m, &format!("{arch}.{k}"));
    let blocks = g("block_count");
    let nv = g("nextn_predict_layers");
    if truthy(nv) && !hnum(nv) {
        return Ok(Num::Int(0)); // a NextN count stored as text, a list or a bool: not modelled
    }
    let n_next = if truthy(nv) { py_int(nv)? } else { 0 };
    let (heads, kvh) = (g("attention.head_count"), g("attention.head_count_kv"));
    if !is_int(blocks) || n_next <= 0 || kv::main_blocks(int_of(blocks.unwrap()), nv)?.is_none() {     // more NextN layers than blocks is not a layout
        return Ok(Num::Int(0));
    }
    let blocks = int_of(blocks.unwrap());
    // a size stored as text, a list or a bool is a layout this does not model: 0 (the caller prints "not counted")
    let num = hnum;
    let ikl = g("attention.indexer.key_length");
    if truthy(ikl) && !num(ikl) {
        return Ok(Num::Int(0));
    }
    let two_next = mul(Num::Int(2), Num::Int(n_next))?;
    let rank = g("attention.kv_lora_rank");
    if rank.is_some() || g("attention.key_length_mla").is_some() {
        let rope = g("rope.dimension_count");
        if !(is_int(rank) && is_int(rope)) {
            return Ok(Num::Int(0));
        }
        let idx = if truthy(ikl) { Pv::num(two_next).mul(Pv::of(ikl.unwrap()))?.mul(Pv::num(Num::Float(2.0)))?.into_num() } else { Num::Int(0) };
        let rr = add(Num::Int(int_of(rank.unwrap())), Num::Int(int_of(rope.unwrap())))?;
        let inner = add(mul(mul(Num::Int(n_next), rr)?, Num::Float(2.0))?, idx)?;
        return mul(Num::Int(ctx), inner);
    }
    let heads: Option<Meta> = match heads {
        Some(Meta::List(l)) => {
            let mut best: Option<&Meta> = None;
            for h in l.iter().filter(|h| matches!(h, Meta::Int(_) | Meta::Bool(_))) {
                if best.is_none_or(|b| int_of(h) > int_of(b)) {
                    best = Some(h);
                }
            }
            Some(best.cloned().unwrap_or(Meta::Int(0)))
        }
        other => other.cloned(),
    };
    if !is_int(heads.as_ref()) || int_of(heads.as_ref().unwrap()) <= 0 {
        return Ok(Num::Int(0));
    }
    let heads_i = int_of(heads.as_ref().unwrap());
    let n_kv = match kvh {
        Some(Meta::List(l)) => {
            if (l.len() as i128) < blocks || !l.iter().all(|x| matches!(x, Meta::Int(i) if *i >= 0) || matches!(x, Meta::Bool(_))) {
                return Ok(Num::Int(0));
            }
            let (a, b) = slice_bounds(l.len(), blocks - n_next, blocks);
            let mut s = Num::Int(0);
            for x in &l[a..b] {
                s = add(s, Num::Int(int_of(x)))?;
            }
            Pv::num(s)
        }
        _ => {
            if truthy(kvh) && !num(kvh) {
                return Ok(Num::Int(0));
            }
            Pv::num(Num::Int(n_next)).mul(if truthy(kvh) { Pv::of(kvh.unwrap()) } else { Pv::num(Num::Int(heads_i)) })?
        }
    };
    let (kl, vl, emb) = (g("attention.key_length"), g("attention.value_length"), g("embedding_length"));
    if (truthy(kl) && !num(kl)) || (truthy(vl) && !num(vl)) || (!truthy(kl) && emb.is_some() && !num(emb)) {
        return Ok(Num::Int(0));
    }
    let k_len = if truthy(kl) {
        Pv::of(kl.unwrap())
    } else {
        match g("embedding_length") {
            None => Pv::num(Num::Int(0)),
            Some(e) => match Pv::of(e) {
                Pv::N(Num::Int(i), _) => Pv::num(Num::Int(int_floordiv(i, heads_i)?)),
                Pv::N(Num::Float(x), _) => Pv::num(Num::Float(py_floordiv(x, heads_i as f64)?)),
                o => return raise("TypeError", format!("unsupported operand type(s) for //: '{}' and 'int'", o.tn())),
            },
        }
    };
    let v_len = if truthy(vl) { Pv::of(vl.unwrap()) } else { k_len };
    let mut per_tok = n_kv.mul(k_len.add(v_len)?)?.mul(Pv::num(Num::Float(2.0)))?.into_num();
    if truthy(ikl) {
        per_tok = add(per_tok, Pv::num(two_next).mul(Pv::of(ikl.unwrap()))?.mul(Pv::num(Num::Float(2.0)))?.into_num())?;
    }
    mul(Num::Int(ctx), per_tok)
}

/// gguf_plan.mtp_draft_estimate_mib(path, ctx, draft_ub)[0] (shared=False, floor=True): the MTP draft context's GPU memory in MiB. An error is what
/// Python raises (plan.py then takes 0.85 GiB).
pub fn mtp_draft_estimate_mib(path: &str, ctx: i128, draft_ub: i128) -> Result<f64> {
    Ok(mtp_draft_estimate(path, ctx, draft_ub)?.0)
}

/// gguf_plan.mtp_draft_estimate_mib(path, ctx, draft_ub) (shared=False, floor=True): (MiB, the parts in words).
pub fn mtp_draft_estimate(path: &str, ctx: i128, draft_ub: i128) -> Result<(f64, String)> {
    let kv = match mtp_draft_kv_bytes(path, ctx)? {
        Num::Int(i) => int_truediv(i, 1048576)?,
        Num::Float(x) => x / 1048576.0,
    };
    // the try block: an unreadable header, or int() of nextn_predict_layers raising, makes both False
    let (mla, has_next) = mc_gguf::shards(path).ok().and_then(|v| v.into_iter().next()).and_then(|f| mc_gguf::read_meta(&f).ok()).and_then(|m| {
        let arch = py_str(mc_gguf::get(&m, "general.architecture"));
        let at = |k: &str| mc_gguf::get(&m, &format!("{arch}.{k}"));
        let mla = at("attention.kv_lora_rank").is_some() || at("attention.key_length_mla").is_some();
        let nx = at("nextn_predict_layers");
        if truthy(nx) && !hnum(nx) {
            return Some((mla, true)); // a NextN count stored as text or a flag still says the model has draft layers
        }
        let next = if truthy(nx) { py_int(nx).ok()? } else { 0 };
        Some((mla, next > 0))
    }).unwrap_or((false, false));
    let kv_text = if kv != 0.0 {
        format!("KV cache {} MiB at this context (header, f16{})", tune::py_fixed(kv, 0),
                if mla { "; MLA layout: latent + rope key (+ indexer keys when the header has them), assumed, not checked against a log" } else { "" })
    } else if has_next {
        "KV cache not counted: this model's layout is not modelled (the estimate is short by it; the floor below and the margin stand)".to_string()
    } else {
        "no KV cache in the header's MTP layers (a separate head file: only the floor below covers its KV)".to_string()
    };
    let indexer = mc_gguf::mtp_has_indexer(path);
    let comp = MTP_DRAFT_COMPUTE_MIB_AT0 + MTP_DRAFT_COMPUTE_MIB_PER_UB * draft_ub as f64;
    let big = || unsupported("an integer past i128");
    let over = ctx.checked_sub(MTP_DRAFT_FIT_CTX).map_or_else(big, Ok)?;
    let times = |k: i128| draft_ub.checked_mul(over).and_then(|v| v.checked_mul(k)).map_or_else(big, Ok);
    let score = if ctx > MTP_DRAFT_FIT_CTX && indexer { int_truediv(times(4)?, 1048576)? } else { 0.0 };
    let mask = if ctx > MTP_DRAFT_FIT_CTX && score == 0.0 { int_truediv(times(2)?, 1048576)? } else { 0.0 };
    let hn = MTP_DRAFT_HNEXTN_MIB * if indexer {
        let r = int_truediv(ctx, MTP_DRAFT_FIT_CTX)?;
        if r > 1.0 { r } else { 1.0 }
    } else {
        1.0
    };
    let est = kv + hn + comp + score + mask;
    let floor_mib = MTP_DRAFT_GIB * 1024.0;
    let f = tune::py_fixed;
    let mut parts = format!("{kv_text} + h_nextn {}", f(hn, 0));
    if hn != MTP_DRAFT_HNEXTN_MIB {
        parts += " (grows with the context on a model with an indexer: 64 at 32k, 128 measured at 64k)";
    }
    parts += &format!(" + compute buffer {} at the draft micro-batch {draft_ub} (our laptop, one model, 32k, -ub 512 and 2048: a forecast{})", f(comp, 0),
                      if draft_ub > 2048 { "; -ub 4096 is past the measured points" } else { "" });
    if score != 0.0 {
        parts += &format!(" + indexer scores {} for the context above 32k (assumed: ub x ctx x 4 B, not measured; a mask of 2 B x ub x ctx may come on top of it on such a model, not checked: no draft log of one above 32k)", f(score, 0));
    }
    if mask != 0.0 {
        parts += &format!(" + attention mask {} for the context above 32k (draft micro-batch x context x 2 B; measured on our PC at 128k and 256k, one model: a forecast for others, it errs high there by about 360 MiB)", f(mask, 0));
    }
    parts += &format!(" = {} MiB", f(est, 0));
    if est < floor_mib {
        parts += &format!(", raised to the {} MiB floor (one model on our PC)", f(floor_mib, 0));
    }
    Ok((if floor_mib > est { floor_mib } else { est }, parts))
}

// ---------------------------------------------------------------- plan.py plan_info

/// What plan_info reads from the machine when it is not given a figure (plan.py: nvidia-smi, the AMD sysfs files, free RAM, the home folder). The fuzz gives
/// it the answers of plan.py's readers stubbed per case (tests/launch_plan_contract_test.py fuzz_machine); the readers themselves are the probe's.
pub struct Machine<'a> {
    /// nvidia-smi's memory.free of the first GPU in bytes (MiB x 2^20, a float), None when there is no reading
    pub smi_free: &'a dyn Fn() -> Option<f64>,
    /// the free VRAM of the AMD GPU with the most VRAM (an int, bytes), None when there is none
    pub amd_free: &'a dyn Fn() -> Option<i128>,
    /// free RAM in bytes (an int: MemAvailable x 1024; without that line MemFree + Buffers + Cached - Shmem, never under MemFree; 8 GiB when the
    /// file or the Windows query fails). plan.py always gives a figure now; None stays the TypeError older Python raised
    pub mem_avail: &'a dyn Fn() -> Option<i128>,
    /// the home folder Python's os.path.expanduser uses: $HOME (POSIX), or on Windows %USERPROFILE%, else %HOMEDRIVE% + %HOMEPATH% (the caller
    /// joins them); None: no such variable
    pub home: Option<&'a str>,
}

/// The arguments of plan_info (ctx an int, vram_gib and ram_gib floats).
#[derive(Debug, Clone)]
pub struct PlanArgs {
    pub model: String,
    pub ctx: i128,
    pub kv: String,
    pub mtp: bool,
    pub vram_gib: Option<f64>,
    pub ram_gib: Option<f64>,
    pub profile: Option<String>,
}

/// The dict plan_info returns, field by field in its key order.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanInfo {
    pub arch: String,
    pub layers: i128,
    pub experts: i128,
    pub used: i128,
    pub expert_mb: f64,
    pub gpu_expert_layers: i128,
    pub n_cpu_moe: i128,
    pub predicted_vram_gib: f64,
    pub free_vram_gib: f64,
    pub cpu_experts_gib: f64,
    pub ram_available_gib: f64,
    pub cache_gib: f64,
    pub cache_holds_all_cpu_experts: bool,
    pub note: String,
    pub env: Vec<(String, String)>,
    pub command: Vec<String>,
}

/// os.path.basename
fn basename(p: &str) -> &str {
    let p = if cfg!(windows) { &p[mc_gguf::win_drive_len(p)..] } else { p };
    match p.rfind(|c| c == '/' || (cfg!(windows) && c == '\\')) {
        Some(i) => &p[i + 1..],
        None => p,
    }
}

/// os.path.expanduser("~" + rest) with rest starting with "/".
fn expanduser(rest: &str, home: Option<&str>) -> Result<String> {
    match home {
        Some(h) if cfg!(windows) => Ok(format!("{h}{rest}")),
        Some(h) => Ok(format!("{}{rest}", h.trim_end_matches('/'))),
        None if cfg!(windows) => Ok(format!("~{rest}")),
        None => unsupported("no home folder given (Python would ask the password database)"),
    }
}

fn py_max_meta(l: &[Meta]) -> Meta {
    let gt = |a: &Meta, b: &Meta| match (a, b) {
        (Meta::Float(x), Meta::Float(y)) => x > y,
        (Meta::Float(x), y) => *x > int_of(y) as f64,
        (x, Meta::Float(y)) => (int_of(x) as f64) > *y,
        (x, y) => int_of(x) > int_of(y),
    };
    let mut best = &l[0];
    for x in &l[1..] {
        if gt(x, best) {
            best = x;
        }
    }
    best.clone()
}

/// plan.py SCALAR_KV_KEYS: header sizes that are one number in every layout the KV readers model (head_count and head_count_kv may be per-layer lists).
const SCALAR_KV_KEYS: [&str; 11] = ["embedding_length", "attention.key_length", "attention.value_length", "full_attention_interval", "nextn_predict_layers",
    "attention.indexer.key_length", "ssm.inner_size", "ssm.state_size", "ssm.group_count", "ssm.time_step_rank", "ssm.conv_kernel"];

/// plan.py plan_info(model, ctx, kv, mtp, vram_gib, ram_gib, profile): the placement plan, or the exception Python raises.
pub fn plan_info(a: &PlanArgs, mach: &Machine) -> Result<PlanInfo> {
    let r = mini_gguf(&a.model)?;
    let val = |key: &str, default: Option<Meta>| -> Option<Meta> {
        match r.get(key) {
            None => default,
            Some(Meta::List(l)) => if l.is_empty() { default } else { Some(py_max_meta(l)) },
            Some(v) => Some(v.clone()),
        }
    };
    let arch = py_str(val("general.architecture", None).as_ref());
    let k = |s: &str| format!("{arch}.{s}");
    if !truthy(val(&k("expert_count"), None).as_ref()) {
        return raise("PlanError", "no expert tensors (blk.N.ffn_{gate,up,down,gate_up}_exps) found: this does not look like a MoE GGUF");
    }
    let whole = |key: &str, v: Option<&Meta>| header_int(&a.model, &k(key), v, "PlanError");
    let n_blocks = whole("block_count", val(&k("block_count"), None).as_ref())?;
    let n_exp = whole("expert_count", val(&k("expert_count"), None).as_ref())?;
    let n_used_v = val(&k("expert_used_count"), None);
    if n_used_v.is_none() {
        return raise("PlanError", format!("{}: the header has no {arch}.expert_used_count: cannot plan the experts", a.model));
    }
    let n_used = whole("expert_used_count", n_used_v.as_ref())?;
    let nv = val(&k("nextn_predict_layers"), Some(Meta::Int(0)));
    let nextn = if truthy(nv.as_ref()) { whole("nextn_predict_layers", nv.as_ref())? } else { 0 };
    let n_main = n_blocks.checked_sub(nextn).map_or_else(|| unsupported("an integer past i128"), Ok)?;
    if !(0..=n_blocks).contains(&nextn) {
        // plan.py: more draft layers than blocks read as "not a MoE GGUF"
        return raise(
            "PlanError",
            format!("{}: the header's {arch}.nextn_predict_layers is {nextn}, outside 0..{arch}.block_count ({n_blocks}): cannot plan this model", a.model),
        );
    }
    let kvh0 = val(&k("attention.head_count_kv"), Some(Meta::Int(0)));
    let kv_heads_key = if truthy(kvh0.as_ref()) { "attention.head_count_kv" } else { "attention.head_count" }; // the key the value came from
    let kv_heads_v = if truthy(kvh0.as_ref()) { kvh0 } else { val(&k("attention.head_count"), None) };
    if kv_heads_v.is_none() {
        return raise("PlanError", format!("{}: the header has no {arch}.attention.head_count[_kv]: cannot size the KV cache", a.model));
    }
    let kv_heads = whole(kv_heads_key, kv_heads_v.as_ref())?;
    let heads = whole("attention.head_count", val(&k("attention.head_count"), None).as_ref())?;
    let embd = whole("embedding_length", val(&k("embedding_length"), None).as_ref())?;
    if heads <= 0 {
        return raise("PlanError", format!("{}: the header says {arch}.attention.head_count = {heads}; cannot size the KV cache", a.model));
    }
    let key_len = whole("attention.key_length", val(&k("attention.key_length"), Some(Meta::Int(int_floordiv(embd, heads)?))).as_ref())?;
    let val_len = whole("attention.value_length", val(&k("attention.value_length"), Some(Meta::Int(key_len))).as_ref())?;
    let iv = val(&k("full_attention_interval"), Some(Meta::Int(0)));
    let interval = if truthy(iv.as_ref()) { whole("full_attention_interval", iv.as_ref())? } else { 0 };
    let ssm = val(&k("ssm.inner_size"), None).is_some();
    for key in ["attention.indexer.key_length", "ssm.inner_size", "ssm.state_size", "ssm.group_count", "ssm.time_step_rank", "ssm.conv_kernel"] {
        let v = val(&k(key), None); // every other size the KV readers use is refused by name too (they answer 'not modelled')
        if v.is_some() {
            whole(key, v.as_ref())?;
        }
    }
    let n_attn = if interval != 0 { int_floordiv(n_main, interval)? } else { n_main };

    // model_parts() and all_tensors(): every shard of a split name, in order: mc_gguf::shards, the one bounded list
    // (a count past MAX_SHARDS is refused before any name is built; a part missing is refused with its name, plan.py's PlanError)
    let mut tensors: Vec<(String, i128)> = Vec::new();
    let parts: Vec<String> = match mc_gguf::shards(&a.model) {
        Ok(v) => v,
        Err(e) => return raise("PlanError", e.msg()),
    };
    for part in &parts {
        if *part == a.model {
            tensors.extend(r.tensors.iter().cloned());
        } else {
            tensors.extend(mini_gguf(part)?.tensors);
        }
    }
    // plan.py: a count larger than the files can hold is refused (every block has tensors; every expert, head and embedding value stores a weight)
    let mut bytes: i128 = 0;
    for part in &parts {
        let len = std::fs::metadata(part).map_err(|e| PyErr::from(mc_gguf::os_err(e, part)))?.len();
        bytes = bytes.checked_add(len as i128).map_or_else(|| unsupported("an integer past i128"), Ok)?;
    }
    let bits = bytes.checked_mul(8).map_or_else(|| unsupported("an integer past i128"), Ok)?;
    let n_t = tensors.len() as i128;
    for (key, n, cap, what) in [
        (k("block_count"), n_blocks, n_t, format!("the model's {n_t} tensors")),
        (k("expert_count"), n_exp, bits, format!("its {bytes} bytes can hold")),
        (k(kv_heads_key), kv_heads, bits, format!("its {bytes} bytes can hold")),
        (k("attention.head_count"), heads, bits, format!("its {bytes} bytes can hold")),
        (k("embedding_length"), embd, bits, format!("its {bytes} bytes can hold")),
    ] {
        if n > cap {
            return raise("PlanError", format!("{}: the header's {key} is {n}, more than {what}: cannot plan this model", a.model));
        }
    }
    // the KV sizes take only numbers; checked after the size caps above (a huge count stored as text keeps that message). whole() reads a number
    // stored as text and val() a list as its largest value: say so by name here
    for key in SCALAR_KV_KEYS.iter().copied().chain(["attention.head_count", "attention.head_count_kv"]) {
        let Some(raw) = r.get(&k(key)) else { continue };
        if matches!(raw, Meta::List(_)) && SCALAR_KV_KEYS.contains(&key) {
            return raise("PlanError", format!("{}: the header's {} is a list, not a whole number: cannot size the KV cache", a.model, k(key)));
        }
        if let Some(Meta::Str(t)) = val(&k(key), None) {
            let rp = mc_gguf::py_repr(&t);
            let rp = if rp.chars().count() > 200 { rp.chars().take(200).collect::<String>() + "..." } else { rp };
            return raise("PlanError", format!("{}: the header's {} is {rp}, a number stored as text: cannot size the KV cache", a.model, k(key)));
        }
    }
    let mut exp_layer: Vec<(i128, i128)> = Vec::new(); // insertion-ordered, as the defaultdict
    let (mut core, mut mtp_core, mut _table) = (0i128, 0i128, 0i128);
    let ck = |x: i128, y: i128| x.checked_add(y).map_or_else(|| unsupported("an integer past i128"), Ok);
    for (name, nb) in &tensors {
        if name.starts_with("blk.") && !name.is_ascii() {
            return unsupported("a layer tensor name with non-ASCII characters (Python's \\d takes every Unicode digit)");
        }
        let layer = name.strip_prefix("blk.").and_then(|r| {
            let d = r.len() - r.trim_start_matches(|c: char| c.is_ascii_digit()).len();
            (d > 0 && r[d..].starts_with('.')).then(|| r[..d].parse::<i128>().unwrap_or(i128::MAX)) // past i128: only ever compared with n_main, as a huge number
        });
        let layer = layer.unwrap_or(-1);
        if ["ffn_gate_up_exps", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"].iter().any(|p| name.contains(p)) {
            match exp_layer.iter_mut().find(|e| e.0 == layer) {
                Some(e) => e.1 = ck(e.1, *nb)?,
                None => exp_layer.push((layer, *nb)),
            }
        } else if name.contains("per_layer_token_embd") {
            _table = ck(_table, *nb)?;
        } else if layer >= n_main {
            mtp_core = ck(mtp_core, *nb)?;
        } else {
            core = ck(core, *nb)?;
        }
    }
    let main: Vec<i128> = exp_layer.iter().filter(|e| e.0 >= 0 && e.0 < n_main).map(|e| e.1).collect();
    if main.is_empty() {
        return raise("PlanError", "no expert tensors (blk.N.ffn_{gate,up,down,gate_up}_exps) found: this does not look like a MoE GGUF");
    }
    let mut s = 0i128;
    for v in &main {
        s = ck(s, *v)?;
    }
    let per_layer = int_truediv(s, main.len() as i128)?;
    let mut mtp_experts = 0i128;
    for e in exp_layer.iter().filter(|e| e.0 >= n_main) {
        mtp_experts = ck(mtp_experts, e.1)?;
    }
    let kv_elem = match a.kv.as_str() {
        "f16" => 2.0,
        "q8_0" => 34.0 / 32.0,
        "q4_0" => 18.0 / 32.0,
        _ => return raise("PlanError", "--kv must be one of f16, q8_0, q4_0"),
    };
    let kv_int = mul(mul(mul(Num::Int(n_attn), Num::Int(a.ctx))?, Num::Int(kv_heads))?, add(Num::Int(key_len), Num::Int(val_len))?)?;
    let kv_bytes = kv_int.f() * kv_elem;
    let rs_bytes = if ssm { Num::Float(0.2 * GIB) } else { Num::Int(0) };
    let (fixed, margin) = (0.65 * GIB, 1.0 * GIB);
    let mtp_vram = if a.mtp {
        match mtp_draft_estimate_mib(&a.model, a.ctx, 512) {
            Ok(m) => Num::Float(m * 1048576.0),
            Err(e) if e.class == "Unsupported" => return Err(e),
            Err(_) => Num::Float(0.85 * GIB),
        }
    } else {
        Num::Int(0)
    };
    let tail = if a.mtp { Num::Int(ck(mtp_experts, mtp_core)?) } else { Num::Int(0) };
    let gpu_fixed = add(add(add(add(add(Num::Int(core), Num::Float(kv_bytes))?, rs_bytes)?, Num::Float(fixed))?, mtp_vram)?, tail)?.f();
    let predicted_vram = |n: i128| gpu_fixed + n as f64 * per_layer;

    let free_vram: Option<Num> = match a.vram_gib {
        Some(g) => Some(Num::Float(g * GIB)),
        None => match (mach.smi_free)() {
            Some(x) => Some(Num::Float(x)),
            None => (mach.amd_free)().map(Num::Int),
        },
    };
    let (n_gpu, note) = match free_vram {
        None => (0, "no NVIDIA or AMD GPU with its own memory found: all experts stay on the CPU (pass --vram-gib to override)".to_string()),
        Some(fv) => {
            let room = fv.f() - margin - gpu_fixed;
            let q = float_int(py_floordiv(room, per_layer)?)?;
            let n = if q < n_main { q } else { n_main };
            let n = if n > 0 { n } else { 0 };
            let note = if room > 0.0 { String::new() } else { "GPU too small even for the core weights: use fewer layers on GPU (-ngl) or a smaller context".to_string() };
            (n, note)
        }
    };
    let ncmoe = n_main - n_gpu;
    let ram: Num = match a.ram_gib {
        Some(g) => Num::Float(g * GIB),
        None => match (mach.mem_avail)() {
            Some(i) => Num::Int(i),
            None => return raise("TypeError", "unsupported operand type(s) for -: 'NoneType' and 'float'"),
        },
    };
    let cpu_experts = add(Num::Float(ncmoe as f64 * per_layer), Num::Int(if a.mtp { mtp_experts } else { 0 }))?.f();
    let (c1, c2) = (cpu_experts * 1.02, ram.f() - 3.0 * GIB);
    let lo = if c2 < c1 { c2 } else { c1 };
    let cache = if lo > 1.0 * GIB { lo } else { 1.0 * GIB };
    let fits = cache >= cpu_experts;
    let mut cmd: Vec<String> = ["llama-server", "-m", &a.model, "-ngl", "99", "--n-cpu-moe", &ncmoe.to_string(), "-c", &a.ctx.to_string(), "-ctk", &a.kv,
                                "-ctv", &a.kv, "-fa", "on", "--load-mode", "mmap", "--no-warmup"].iter().map(|s| s.to_string()).collect();
    if a.mtp {
        cmd.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"].iter().map(|s| s.to_string()));
    }
    let usage = match a.profile.as_deref() {
        Some(p) if !p.is_empty() => p.to_string(),
        _ => expanduser(&format!("/.cache/moe-cache/{}.usage", basename(&a.model)), mach.home)?,
    };
    let mut env = vec![("MOE_CACHE_SIZE_GIB".to_string(), "auto".to_string()), ("MOE_CACHE_GGUF".to_string(), a.model.clone()),
                       ("MOE_CACHE_PROFILE".to_string(), usage), ("MOE_CACHE_STATS".to_string(), "1".to_string())];
    if let Some(g) = a.ram_gib {
        env.push(("MOE_CACHE_RAM_GIB".to_string(), mc_gguf::py_float_repr(g)));
    }
    if n_exp == 0 {
        return raise("ZeroDivisionError", "division by zero");
    }
    let free_gib = match free_vram {
        Some(Num::Float(x)) if x != 0.0 => x / GIB,
        Some(Num::Int(i)) if i != 0 => int_truediv(i, 1 << 30)?,
        _ => 0.0,
    };
    let ram_gib = match ram {
        Num::Int(i) => int_truediv(i, 1 << 30)?,
        Num::Float(x) => x / GIB,
    };
    Ok(PlanInfo {
        arch,
        layers: n_main,
        experts: n_exp,
        used: n_used,
        expert_mb: per_layer / n_exp as f64 / 1e6,
        gpu_expert_layers: n_gpu,
        n_cpu_moe: ncmoe,
        predicted_vram_gib: predicted_vram(n_gpu) / GIB,
        free_vram_gib: free_gib,
        cpu_experts_gib: cpu_experts / GIB,
        ram_available_gib: ram_gib,
        cache_gib: cache / GIB,
        cache_holds_all_cpu_experts: fits,
        note,
        env,
        command: cmd,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int_division_rounds_once() {
        assert_eq!(int_truediv(7, 2).unwrap(), 3.5);
        assert_eq!(int_truediv(-7, 2).unwrap(), -3.5);
        // past 2^53: the exact quotient rounded once (Python: (2**60 + 1) / 3)
        assert_eq!(int_truediv((1 << 60) + 1, 3).unwrap().to_bits(), 0x4395555555555555);
        assert_eq!(int_truediv(1 << 100, 1 << 40).unwrap(), 2f64.powi(60));
        assert_eq!(int_truediv((1 << 54) + 2, 1).unwrap(), 2f64.powi(54)); // a tie goes to even (Python: float(2**54 + 2) == 2.0**54)
        assert_eq!(int_truediv((1 << 54) + 3, 1).unwrap(), 2f64.powi(54) + 4.0);
    }

    #[test]
    fn floor_division_as_python() {
        assert_eq!(py_floordiv(7.0, 2.0).unwrap(), 3.0);
        assert_eq!(py_floordiv(-7.0, 2.0).unwrap(), -4.0);
        assert_eq!(py_floordiv(7.0, -2.0).unwrap(), -4.0);
        assert!(py_floordiv(0.0, -2.0).unwrap().is_sign_negative());
        assert_eq!(py_floordiv(1.0, 0.1).unwrap(), 9.0); // fmod-based, as Python (not floor(1.0 / 0.1) = 10)
        assert_eq!(int_floordiv(-7, 2).unwrap(), -4);
        assert_eq!(int_floordiv(7, -2).unwrap(), -4);
    }

    #[test]
    fn basenames_as_python() {
        // os.path.basename from Python's posixpath and ntpath
        #[cfg(not(windows))]
        let cases = [("a/b.gguf", "b.gguf"), ("/x/", ""), ("x", "x"), ("a\\b", "a\\b")];
        #[cfg(windows)]
        let cases = [("\\\\host\\share", ""), ("\\\\host\\share\\m.gguf", "m.gguf"), ("C:m.gguf", "m.gguf"), ("\\:a", ":a"), ("\\\\?\\UNC\\h\\s\\x", "x"), ("a/b\\c", "c"), ("\\\\\\x", "")];
        for (p, b) in cases {
            assert_eq!(basename(p), b, "{p}");
        }
    }

    #[test]
    fn slices_as_python() {
        assert_eq!(slice_bounds(5, 3, 5), (3, 5));
        assert_eq!(slice_bounds(5, -2, 5), (3, 5));
        assert_eq!(slice_bounds(5, 4, 2), (4, 4));
        assert_eq!(slice_bounds(5, -9, 9), (0, 5));
    }
}
