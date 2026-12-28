//! GGUF header reader: a port of the reader at the top of planner/gguf_plan.py (`_kv_index`, `model_key`, `_read_tensors`, `read_tensor_shapes`,
//! `shards`). Python is the source of truth: every check, its order, and the exception class and message it raises are copied, so the parity test
//! (tests/oracle.rs, on the fixtures of tests/gguf_build.py) can compare the two field by field.
//!
//! Rules kept from Python:
//! - the version field is read and not checked;
//! - a key or tensor name longer than the bytes left in the file, or than 16 MiB, is refused (that order); a string VALUE is skipped, not capped;
//! - counts from the header are never used to allocate, and all arithmetic on them is done in u128 (Python's ints do not overflow);
//! - a short read is a `struct.error` (class "error"), rewrapped as "truncated header" exactly where Python rewraps it.
//!
//! Also the header value readers (`read_meta`, `sampling_meta`, `head_shape`, `ngram_header_facts`, `mtp_has_indexer`, `model_shape`, `kv_is_mla`), with
//! Python's values (int, float, bool, str, list) as `Meta`, its truthiness, and its `str()` of the architecture where a key is built from it.
//!
//! Known differences, owed (no fixture or real header reaches them): Python's str() of a float or list architecture, Unicode digits in int(),
//! and the float overflow inside _mla_kv_bytes for a nextn_predict_layers near 1e308.
//!
//! Not here yet (later slices): the per-process memo and the disk cache of `read_tensors` and the readers built on it,
//! Windows' case-insensitive glob in `shards`, Unicode digits and a trailing newline in the `shards` pattern.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

/// Longest key or tensor name taken from a header (planner/gguf_plan.py MAX_STR).
pub const MAX_STR: u64 = 1 << 24;

/// A Python exception: its class and its message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// ValueError
    Value(String),
    /// struct.error: a read came back short
    Struct(String),
    /// FileNotFoundError
    NotFound(String),
    /// any other OSError
    Os(String),
    /// IndexError: `shards(path)[0]` when the split-name glob finds no part
    Index(String),
}

impl Error {
    /// The Python exception class name.
    pub fn class(&self) -> &'static str {
        match self {
            Error::Value(_) => "ValueError",
            Error::Struct(_) => "error",
            Error::NotFound(_) => "FileNotFoundError",
            Error::Os(_) => "OSError",
            Error::Index(_) => "IndexError",
        }
    }

    /// The message, as Python's str(exception).
    pub fn msg(&self) -> &str {
        match self {
            Error::Value(m) | Error::Struct(m) | Error::NotFound(m) | Error::Os(m) | Error::Index(m) => m,
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

fn value<T>(m: String) -> Result<T> {
    Err(Error::Value(m))
}

fn os_err(e: std::io::Error, path: &str) -> Error {
    if e.kind() == std::io::ErrorKind::NotFound {
        Error::NotFound(format!("[Errno 2] No such file or directory: {}", py_repr(path)))
    } else {
        Error::Os(format!("{e}: {}", py_repr(path)))
    }
}

/// Python's repr() of a str, for the characters a header name can hold after a lossy utf-8 decode: quotes chosen as Python does, backslash,
/// \t \n \r and the other C0 and C1 control characters escaped. Other non-printable code points (Python escapes them too) are kept as they are.
pub fn py_repr(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut o = String::with_capacity(s.len() + 2);
    o.push(q);
    for c in s.chars() {
        let u = c as u32;
        match c {
            '\\' => o.push_str("\\\\"),
            '\t' => o.push_str("\\t"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            _ if c == q => {
                o.push('\\');
                o.push(c);
            }
            _ if u < 0x20 || (0x7f..0xa0).contains(&u) => o.push_str(&format!("\\x{:02x}", u)),
            _ => o.push(c),
        }
    }
    o.push(q);
    o
}

/// Byte size of a scalar GGUF value type (Python's struct.calcsize of _FMT[t]), None for 8 (string), 9 (array) and unknown types.
fn calcsize(t: u32) -> Option<u64> {
    match t {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

/// A file read the way Python's file object reads it: a position, reads that come back short at the end, and the size taken once.
struct Rd {
    f: File,
    size: u64,
    pos: u64,
}

impl Rd {
    fn open(path: &str) -> Result<Rd> {
        let f = File::open(path).map_err(|e| os_err(e, path))?;
        let size = f.metadata().map_err(|e| os_err(e, path))?.len();
        Ok(Rd { f, size, pos: 0 })
    }

    /// Bytes from the position to the end of the file (gguf_plan._left).
    fn left(&self) -> u64 {
        self.size.saturating_sub(self.pos)
    }

    /// Python's f.read(n): up to n bytes, fewer at the end of the file. Never allocates more than the bytes left.
    fn read(&mut self, n: u64) -> Result<Vec<u8>> {
        let want = n.min(self.left());
        let mut buf = Vec::new();
        self.f.seek(SeekFrom::Start(self.pos)).map_err(|e| Error::Os(e.to_string()))?;
        (&mut self.f).take(want).read_to_end(&mut buf).map_err(|e| Error::Os(e.to_string()))?;
        self.pos += buf.len() as u64;
        Ok(buf)
    }

    fn seek(&mut self, pos: u64) {
        self.pos = pos;
    }

    /// N bytes for struct.unpack, or struct.error when the read comes back short.
    fn arr<const N: usize>(&mut self) -> Result<[u8; N]> {
        let b = self.read(N as u64)?;
        b.as_slice().try_into().map_err(|_| Error::Struct(format!("unpack requires a buffer of {} bytes", N)))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.arr::<4>()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.arr::<8>()?))
    }

    /// gguf_plan._read_str
    fn read_str(&mut self) -> Result<String> {
        let n = self.u64()?;
        if n > self.left() {
            return value(format!("GGUF header: string of {n} bytes runs past the end of the file"));
        }
        if n > MAX_STR {
            return value(format!("GGUF header: string of {n} bytes"));
        }
        let b = self.read(n)?;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }

    /// gguf_plan._skip
    fn skip(&mut self, n: u128) -> Result<()> {
        if n > self.left() as u128 {
            return value("GGUF header: length past the end of the file".to_string());
        }
        self.pos += n as u64;
        Ok(())
    }

    /// gguf_plan._skip_str_array: walks the lengths in 1 MiB blocks.
    fn skip_str_array(&mut self, n: u64) -> Result<()> {
        let size = self.size as u128;
        let mut pos = self.pos as u128;
        if n as u128 * 8 > size.saturating_sub(pos) {
            return value("GGUF header: array past the end of the file".to_string());
        }
        let mut buf: Vec<u8> = Vec::new();
        let mut base = pos;
        for _ in 0..n {
            if pos + 8 - base > buf.len() as u128 {
                self.seek(pos as u64);
                buf = self.read(1 << 20)?;
                base = pos;
                if buf.len() < 8 {
                    return value("GGUF header: array past the end of the file".to_string());
                }
            }
            let at = (pos - base) as usize;
            let len = u64::from_le_bytes(buf[at..at + 8].try_into().expect("8 bytes"));
            pos += 8 + len as u128;
            if pos > size {
                return value("GGUF header: length past the end of the file".to_string());
            }
        }
        self.seek(pos as u64);
        Ok(())
    }

    /// gguf_plan._skip_value
    fn skip_value(&mut self, t: u32) -> Result<()> {
        if let Some(sz) = calcsize(t) {
            return self.skip(sz as u128);
        }
        match t {
            8 => {
                let n = self.u64()?;
                self.skip(n as u128)
            }
            9 => {
                let it = self.u32()?;
                let n = self.u64()?;
                if let Some(sz) = calcsize(it) {
                    self.skip(n as u128 * sz as u128)
                } else if it == 8 {
                    self.skip_str_array(n)
                } else {
                    value(format!("GGUF header: array of type {it}"))
                }
            }
            _ => value(format!("unknown GGUF value type {t}")),
        }
    }
}

/// What gguf_plan._kv_index gives: the tensor count, (key, value type, offset of the value) per key, and the offset after the key/value block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvIndex {
    pub n_tensors: u64,
    pub entries: Vec<(String, u32, u64)>,
    pub kv_end: u64,
}

/// A ValueError that does not say "past the end of the file" passes through; that one and a short read become "truncated header" (Python's
/// `_kv_index` and `_read_tensors` wrappers). Everything else passes through.
fn rewrap<T>(r: Result<T>, path: &str, part: &str) -> Result<T> {
    match r {
        Err(Error::Value(m)) if !m.contains("past the end of the file") => Err(Error::Value(m)),
        Err(Error::Value(_)) | Err(Error::Struct(_)) => value(format!("{path}: truncated header (the file ends inside the GGUF {part})")),
        other => other,
    }
}

fn kv_index_walk(path: &str) -> Result<Option<KvIndex>> {
    std::fs::metadata(path).map_err(|e| os_err(e, path))?;
    let mut f = Rd::open(path)?;
    let magic = f.read(4)?;
    if magic.as_slice() != b"GGUF".as_slice() {
        return Ok(None);
    }
    f.read(4)?;
    let b = f.arr::<16>()?;
    let n_tensors = u64::from_le_bytes(b[0..8].try_into().expect("8 bytes"));
    let n_kv = u64::from_le_bytes(b[8..16].try_into().expect("8 bytes"));
    let mut entries = Vec::new();
    for _ in 0..n_kv {
        let key = f.read_str()?;
        let t = f.u32()?;
        entries.push((key, t, f.pos));
        f.skip_value(t)?;
    }
    Ok(Some(KvIndex { n_tensors, entries, kv_end: f.pos }))
}

/// gguf_plan._kv_index: None when the file is not GGUF.
pub fn kv_index(path: &str) -> Result<Option<KvIndex>> {
    rewrap(kv_index_walk(path), path, "header")
}

/// gguf_plan.model_key's check on the architecture name (it becomes part of a file name): `[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}`, and no "..".
fn arch_ok(a: &str) -> bool {
    let b = a.as_bytes();
    let first = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let rest = |c: u8| first(c) || c == b'.' || c == b'-';
    !b.is_empty() && b.len() <= 64 && first(b[0]) && b[1..].iter().all(|&c| rest(c)) && !a.contains("..")
}

/// gguf_plan.model_key: "<architecture>-<blocks>x<experts>", None when a key is missing or the name is not safe.
pub fn model_key(path: &str) -> Result<Option<String>> {
    let Some(idx) = kv_index(path)? else {
        return Ok(None);
    };
    let mut f = Rd::open(path)?;
    let mut arch: Option<String> = None;
    let mut blocks: Option<i128> = None;
    let mut experts: Option<i128> = None;
    for (key, t, off) in &idx.entries {
        f.seek(*off);
        if key == "general.architecture" && *t == 8 {
            let a = f.read_str()?;
            if !arch_ok(&a) {
                return Ok(None);
            }
            arch = Some(a);
        } else if (key.ends_with(".block_count") || key.ends_with(".expert_count")) && matches!(*t, 4 | 5 | 10 | 11) {
            let v: i128 = match *t {
                4 => f.u32()? as i128,
                5 => i32::from_le_bytes(f.arr::<4>()?) as i128,
                10 => f.u64()? as i128,
                _ => i64::from_le_bytes(f.arr::<8>()?) as i128,
            };
            if key.ends_with(".block_count") {
                blocks = Some(v);
            } else {
                experts = Some(v);
            }
        }
    }
    match (arch, blocks, experts) {
        (Some(a), Some(b), Some(e)) => Ok(Some(format!("{a}-{b}x{e}"))),
        _ => Ok(None),
    }
}

fn read_tensors_walk(path: &str) -> Result<Vec<(String, u64)>> {
    let Some(idx) = kv_index(path)? else {
        return value("not a GGUF file".to_string());
    };
    let mut f = Rd::open(path)?;
    let mut align: i64 = 32;
    for (key, t, off) in &idx.entries {
        if key == "general.alignment" && (*t == 4 || *t == 5) {
            f.seek(*off);
            let b = f.arr::<4>()?;
            align = if *t == 4 { u32::from_le_bytes(b) as i64 } else { i32::from_le_bytes(b) as i64 };
            if !(1..=65536).contains(&align) || (align & (align - 1)) != 0 {
                return value(format!("GGUF header: alignment {align}"));
            }
        }
    }
    f.seek(idx.kv_end);
    let mut infos: Vec<(String, u64)> = Vec::new();
    for _ in 0..idx.n_tensors {
        let name = f.read_str()?;
        let nd = f.u32()?;
        if nd > 8 {
            return value(format!("GGUF header: tensor {} has {nd} dimensions", py_repr(&name)));
        }
        f.skip(8 * nd as u128 + 4)?;
        let off = f.u64()?;
        infos.push((name, off));
    }
    let a = align as u128;
    let data_start = (f.pos as u128 + a - 1) / a * a;
    let total = f.size as i128 - data_start as i128;
    infos.sort_by_key(|x| x.1);
    let mut out = Vec::with_capacity(infos.len());
    for i in 0..infos.len() {
        let end: i128 = if i + 1 < infos.len() { infos[i + 1].1 as i128 } else { total };
        out.push((infos[i].0.clone(), (end - infos[i].1 as i128).max(0) as u64));
    }
    Ok(out)
}

/// gguf_plan._read_tensors (no memo, no disk cache): (name, bytes) per tensor of this one file, a tensor's size being the gap to the next offset.
pub fn read_tensors_uncached(path: &str) -> Result<Vec<(String, u64)>> {
    rewrap(read_tensors_walk(path), path, "tensor table")
}

/// gguf_plan.read_tensor_shapes: (name, dims as stored) per tensor. Like Python, its own errors are not rewrapped.
pub fn read_tensor_shapes(path: &str) -> Result<Vec<(String, Vec<u64>)>> {
    let Some(idx) = kv_index(path)? else {
        return value("not a GGUF file".to_string());
    };
    let mut f = Rd::open(path)?;
    f.seek(idx.kv_end);
    let mut out = Vec::new();
    for _ in 0..idx.n_tensors {
        let name = f.read_str()?;
        let nd = f.u32()?;
        if nd > 8 {
            return value(format!("GGUF header: tensor {} has {nd} dimensions", py_repr(&name)));
        }
        let mut dims = Vec::new();
        if nd > 0 {
            let want = 8 * nd as u64;
            let b = f.read(want)?;
            if (b.len() as u64) < want {
                return Err(Error::Struct(format!("unpack requires a buffer of {want} bytes")));
            }
            for c in b.chunks_exact(8) {
                dims.push(u64::from_le_bytes(c.try_into().expect("8 bytes")));
            }
        }
        f.skip(12)?;
        out.push((name, dims));
    }
    Ok(out)
}

/// The `(.*)-(\d+)-of-(\d+)\.gguf$` match of gguf_plan.shards, ASCII digits only: (everything before "-NNNNN-of-", the total).
fn split_name(p: &str) -> Option<(&str, &str)> {
    let s = p.strip_suffix(".gguf")?;
    let d3 = s.len() - s.bytes().rev().take_while(|b| b.is_ascii_digit()).count();
    if d3 == s.len() {
        return None;
    }
    let total = &s[d3..];
    let s2 = s[..d3].strip_suffix("-of-")?;
    let d2 = s2.len() - s2.bytes().rev().take_while(|b| b.is_ascii_digit()).count();
    if d2 == s2.len() {
        return None;
    }
    let prefix = s2[..d2].strip_suffix('-')?;
    if prefix.contains('\n') {
        return None;
    }
    Some((prefix, total))
}

/// gguf_plan.shards: every part of a split model ("x-00001-of-00003.gguf" and its siblings, sorted), or the path itself when the name is not a
/// split name. Like Python's glob, a folder that cannot be listed gives no parts.
pub fn shards(path: &str) -> Vec<String> {
    let Some((prefix, total)) = split_name(path) else {
        return vec![path.to_string()];
    };
    let (dir, base) = match prefix.rfind('/') {
        Some(i) => (&prefix[..i + 1], &prefix[i + 1..]),
        None => ("", prefix),
    };
    let head = format!("{base}-");
    let tail = format!("-of-{total}.gguf");
    let mut out: Vec<String> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(if dir.is_empty() { "." } else { dir }) {
        for e in rd.flatten() {
            let n = e.file_name();
            let Some(n) = n.to_str() else { continue };
            if n.len() >= head.len() + tail.len() && n.starts_with(head.as_str()) && n.ends_with(tail.as_str()) {
                out.push(format!("{dir}{n}"));
            }
        }
    }
    out.sort();
    out
}

/// A header value as Python's read_meta gives it.
#[derive(Debug, Clone, PartialEq)]
pub enum Meta {
    Int(i128),
    Float(f64),
    Bool(bool),
    Str(String),
    List(Vec<Meta>),
}

/// One scalar of type t (struct.unpack(_FMT[t], ...)); t must be a scalar type.
fn scalar(f: &mut Rd, t: u32) -> Result<Meta> {
    Ok(match t {
        0 => Meta::Int(f.arr::<1>()?[0] as i128),
        1 => Meta::Int(i8::from_le_bytes(f.arr::<1>()?) as i128),
        2 => Meta::Int(u16::from_le_bytes(f.arr::<2>()?) as i128),
        3 => Meta::Int(i16::from_le_bytes(f.arr::<2>()?) as i128),
        4 => Meta::Int(u32::from_le_bytes(f.arr::<4>()?) as i128),
        5 => Meta::Int(i32::from_le_bytes(f.arr::<4>()?) as i128),
        6 => Meta::Float(f32::from_le_bytes(f.arr::<4>()?) as f64),
        7 => Meta::Bool(f.arr::<1>()?[0] != 0),
        10 => Meta::Int(u64::from_le_bytes(f.arr::<8>()?) as i128),
        11 => Meta::Int(i64::from_le_bytes(f.arr::<8>()?) as i128),
        12 => Meta::Float(f64::from_le_bytes(f.arr::<8>()?)),
        _ => return value(format!("unknown GGUF value type {t}")),
    })
}

/// A dict assignment: a key seen again keeps its place and takes the new value.
fn set(m: &mut Vec<(String, Meta)>, k: &str, v: Meta) {
    match m.iter_mut().find(|e| e.0 == k) {
        Some(e) => e.1 = v,
        None => m.push((k.to_string(), v)),
    }
}

/// dict.get
pub fn get<'a>(m: &'a [(String, Meta)], k: &str) -> Option<&'a Meta> {
    m.iter().find(|e| e.0 == k).map(|e| &e.1)
}

/// m.get(f"{arch}.{k}") with arch = m.get("general.architecture") put through Python's str().
fn get_arch<'a>(m: &'a [(String, Meta)], k: &str) -> Option<&'a Meta> {
    get(m, &format!("{}.{k}", py_str(get(m, "general.architecture"))))
}

/// Python's str() of a value in an f-string. Floats use Rust's shortest form (Python's differs for exponents, e.g. 1e+16) and lists are not
/// spelled out: no fixture or real header has a float or list architecture.
fn py_str(v: Option<&Meta>) -> String {
    match v {
        None => "None".to_string(),
        Some(Meta::Str(s)) => s.clone(),
        Some(Meta::Int(i)) => i.to_string(),
        Some(Meta::Bool(b)) => if *b { "True" } else { "False" }.to_string(),
        Some(Meta::Float(x)) => format!("{x:?}"),
        Some(Meta::List(_)) => "[...]".to_string(),
    }
}

/// Python truthiness (NaN is true, as in Python).
fn truthy(v: Option<&Meta>) -> bool {
    match v {
        None => false,
        Some(Meta::Int(i)) => *i != 0,
        Some(Meta::Float(x)) => *x != 0.0,
        Some(Meta::Bool(b)) => *b,
        Some(Meta::Str(s)) => !s.is_empty(),
        Some(Meta::List(l)) => !l.is_empty(),
    }
}

/// Whether Python's int(s) accepts s: surrounding whitespace, a sign, ASCII digits with single underscores between them.
fn py_int_parses(s: &str) -> bool {
    let t = s.trim();
    let t = t.strip_prefix(['+', '-']).unwrap_or(t);
    let digits = t.chars().filter(|c| c.is_ascii_digit()).count();
    !t.is_empty() && !t.starts_with('_') && !t.ends_with('_') && !t.contains("__") && t.chars().all(|c| c.is_ascii_digit() || c == '_') && digits <= 4300
}

/// gguf_plan.read_meta: every key of a scalar or string type, and arrays of a scalar type with at most 4096 entries (longer arrays and arrays of
/// strings are left out). Its errors are not rewrapped.
pub fn read_meta(path: &str) -> Result<Vec<(String, Meta)>> {
    let Some(idx) = kv_index(path)? else {
        return value("not a GGUF file".to_string());
    };
    let mut f = Rd::open(path)?;
    let mut out: Vec<(String, Meta)> = Vec::new();
    for (key, t, off) in &idx.entries {
        f.seek(*off);
        let v = if calcsize(*t).is_some() {
            Some(scalar(&mut f, *t)?)
        } else if *t == 8 {
            Some(Meta::Str(f.read_str()?))
        } else if *t == 9 {
            let it = f.u32()?;
            let n = f.u64()?;
            match calcsize(it) {
                Some(sz) if n <= 4096 => {
                    if n as u128 * sz as u128 > f.left() as u128 {
                        return value("GGUF header: array past the end of the file".to_string());
                    }
                    let mut l = Vec::new();
                    for _ in 0..n {
                        l.push(scalar(&mut f, it)?);
                    }
                    Some(Meta::List(l))
                }
                _ => None,
            }
        } else {
            None
        };
        if let Some(v) = v {
            set(&mut out, key, v);
        }
    }
    Ok(out)
}

/// shards(path)[0]
fn first_shard(path: &str) -> Result<String> {
    shards(path).into_iter().next().ok_or_else(|| Error::Index("list index out of range".to_string()))
}

/// gguf_plan.sampling_meta
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SamplingMeta {
    pub arch: String,
    pub name: String,
    pub basename: String,
    pub file_type: Option<Meta>,
    pub sampling: Vec<(String, Meta)>,
}

pub fn sampling_meta(path: &str) -> Result<SamplingMeta> {
    let mut out = SamplingMeta::default();
    let first = first_shard(path)?;
    let Some(idx) = kv_index(&first)? else {
        return Ok(out);
    };
    let mut f = Rd::open(&first)?;
    for (key, t, off) in &idx.entries {
        f.seek(*off);
        if matches!(key.as_str(), "general.architecture" | "general.name" | "general.basename") && *t == 8 {
            let s = f.read_str()?;
            match key.as_str() {
                "general.architecture" => out.arch = s,
                "general.name" => out.name = s,
                _ => out.basename = s,
            }
        } else if (key == "general.file_type" || key.starts_with("general.sampling.")) && calcsize(*t).is_some() {
            let v = scalar(&mut f, *t)?;
            if key == "general.file_type" {
                out.file_type = Some(v);
            } else {
                set(&mut out.sampling, &key["general.sampling.".len()..], v);
            }
        }
    }
    Ok(out)
}

/// gguf_plan.head_shape: each field only when the first file's header has it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct HeadShape {
    pub width: Option<i128>,
    pub hc: Option<i128>,
    pub vocab: Option<u64>,
}

pub fn head_shape(path: &str) -> Result<HeadShape> {
    let first = first_shard(path)?;
    let mut out = HeadShape::default();
    let Some(idx) = kv_index(&first)? else {
        return Ok(out);
    };
    let mut f = Rd::open(&first)?;
    for (key, t, off) in &idx.entries {
        let which = if key.ends_with(".embedding_length") { 1 } else if key.ends_with(".hyper_connection.count") { 2 } else { 0 };
        if which != 0 && matches!(*t, 4 | 5 | 10 | 11) {
            f.seek(*off);
            let v = match scalar(&mut f, *t)? {
                Meta::Int(i) => i,
                _ => 0,
            };
            if which == 1 {
                out.width = Some(v);
            } else {
                out.hc = Some(v);
            }
        } else if key == "tokenizer.ggml.tokens" && *t == 9 {
            f.seek(off + 4);
            out.vocab = Some(f.u64()?);
        }
    }
    Ok(out)
}

/// gguf_plan.ngram_header_facts: any error leaves the fields found before it.
#[derive(Debug, Clone, PartialEq)]
pub struct NgramFacts {
    pub arch: String,
    pub vocab: u64,
    pub recurrent: bool,
}

pub fn ngram_header_facts(path: &str) -> NgramFacts {
    let mut out = NgramFacts { arch: String::new(), vocab: 0, recurrent: false };
    let mut fill = || -> Result<()> {
        out.arch = sampling_meta(path)?.arch;
        out.vocab = head_shape(path)?.vocab.unwrap_or(0);
        if let Some(idx) = kv_index(&first_shard(path)?)? {
            out.recurrent = idx.entries.iter().any(|(k, _, _)| {
                k.contains(".ssm.") || k.ends_with(".full_attention_interval") || k.contains(".rwkv") || k.ends_with(".wkv.head_size")
            });
        }
        Ok(())
    };
    let _ = fill();
    out
}

/// gguf_plan.mtp_has_indexer: False on any error.
pub fn mtp_has_indexer(path: &str) -> bool {
    let Ok(first) = first_shard(path) else { return false };
    let Ok(m) = read_meta(&first) else { return false };
    truthy(get_arch(&m, "attention.indexer.key_length"))
}

/// gguf_plan.model_shape: [arch, block_count, embedding_length, expert_count, expert_used_count], None on any error.
pub fn model_shape(path: &str) -> Option<Vec<Option<Meta>>> {
    let first = first_shard(path).ok()?;
    let m = read_meta(&first).ok()?;
    let mut out = vec![get(&m, "general.architecture").cloned()];
    for k in ["block_count", "embedding_length", "expert_count", "expert_used_count"] {
        out.push(get_arch(&m, k).cloned());
    }
    Some(out)
}

/// gguf_plan.kv_is_mla: whether _mla_kv_bytes(g, block_count, 1) returns a number, False on any error. Only its type rules decide that:
/// latent size, rope size and block count positive ints (a bool counts, as isinstance(True, int)); int() of nextn_predict_layers must not raise;
/// a string or list indexer key length makes the arithmetic raise.
pub fn kv_is_mla(path: &str) -> bool {
    let Ok(first) = first_shard(path) else { return false };
    let Ok(m) = read_meta(&first) else { return false };
    let pos_int = |v: Option<&Meta>| match v {
        Some(Meta::Int(i)) => *i > 0,
        Some(Meta::Bool(b)) => *b,
        _ => false,
    };
    if !(pos_int(get_arch(&m, "attention.kv_lora_rank")) && pos_int(get_arch(&m, "rope.dimension_count")) && pos_int(get_arch(&m, "block_count"))) {
        return false;
    }
    let nextn = get_arch(&m, "nextn_predict_layers");
    let nextn_ok = match nextn {
        v if !truthy(v) => true,
        Some(Meta::Int(_)) | Some(Meta::Bool(_)) => true,
        Some(Meta::Float(x)) => x.is_finite(),
        Some(Meta::Str(s)) => py_int_parses(s),
        _ => false,
    };
    if !nextn_ok {
        return false;
    }
    let kl = get_arch(&m, "attention.indexer.key_length");
    !(truthy(kl) && matches!(kl, Some(Meta::Str(_)) | Some(Meta::List(_))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repr_like_python() {
        assert_eq!(py_repr("blk.0.w"), "'blk.0.w'");
        assert_eq!(py_repr("it's"), "\"it's\"");
        assert_eq!(py_repr("a\tb\u{1}"), "'a\\tb\\x01'");
        assert_eq!(py_repr("\u{fffd}é"), "'\u{fffd}é'");
    }

    #[test]
    fn split_names() {
        assert_eq!(split_name("/m/a-00002-of-00003.gguf"), Some(("/m/a", "00003")));
        assert_eq!(split_name("/m/a-1-of-2-of-3.gguf"), Some(("/m/a-1-of", "3")));
        assert_eq!(split_name("/m/a.gguf"), None);
        assert_eq!(split_name("/m/-of-3.gguf"), None);
    }

    #[test]
    fn arch_names() {
        assert!(arch_ok("qwen3moe") && arch_ok("gpt-oss") && arch_ok("_x") && arch_ok(&"a".repeat(64)));
        assert!(!arch_ok("../x") && !arch_ok(".x") && !arch_ok("x..y") && !arch_ok(&"a".repeat(65)) && !arch_ok("") && !arch_ok("a\\b"));
    }
}
