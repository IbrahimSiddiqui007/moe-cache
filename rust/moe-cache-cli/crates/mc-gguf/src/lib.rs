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
//! and the float overflow inside _mla_kv_bytes for a nextn_predict_layers near 1e308. Also owed: an OS error other than "not found" (permission
//! denied, a directory, not a directory) keeps Rust's text and the class OSError where Python names PermissionError, IsADirectoryError or
//! NotADirectoryError with its "[Errno N] ..." text; `py_repr` keeps the non-printable code points past U+009F (U+00A0, U+00AD, U+200B, U+2028 ...)
//! that Python's repr escapes; a blk.N number past u128 saturates where Python's int() raises past 4300 digits and keeps smaller ones apart; and
//! there is no per-file header memo (Python's _KV), so each value reader walks the header again.
//!
//! And `read_tensors` with its per-process memo and its disk cache (the same file, keys and JSON as Python's, so both launchers share it), and the
//! readers built on it (`mtp_layers`, `model_layout`, `nextn_bytes`, `draft_gguf_is_mtp`). Owed there too: Unicode digits in the blk.N names (ASCII only
//! here), a cache file Python's json reads and serde_json does not (NaN or Infinity, integers past u64, lone surrogates, nesting past 128), and float
//! text in a foreign entry when the file is written again.
//!
//! Not here yet (later slices): Windows' case-insensitive glob in `shards`, Unicode digits and a trailing newline in the `shards` pattern.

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
    /// SplitModelError (gguf_plan.SplitModelError, an OSError): a split model with a part missing
    Split(String),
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
            Error::Split(_) => "SplitModelError",
        }
    }

    /// The message, as Python's str(exception).
    pub fn msg(&self) -> &str {
        match self {
            Error::Value(m) | Error::Struct(m) | Error::NotFound(m) | Error::Os(m) | Error::Index(m) | Error::Split(m) => m,
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

fn value<T>(m: String) -> Result<T> {
    Err(Error::Value(m))
}

/// The Python OSError for a failed open of `path` (FileNotFoundError with its errno text; other errors as OSError).
pub fn os_err(e: std::io::Error, path: &str) -> Error {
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
    let s = p.strip_suffix(".gguf").or_else(|| p.strip_suffix(".gguf\n"))?; // `$` also matches before a final newline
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

/// The length of a Windows path's drive, as ntpath.splitroot: "C:" (when the path does not start with a separator) or a UNC "\\\\host\\share",
/// also behind the "\\\\?\\UNC\\" prefix (checked against ntpath on every path of up to 8 characters from `\ / a U : ?`).
pub fn win_drive_len(p: &str) -> usize {
    let b = p.as_bytes();
    let sep = |c: u8| c == b'/' || c == b'\\';
    if b.len() >= 2 && sep(b[0]) && sep(b[1]) {
        let norm = p.replace('/', "\\");
        let s = if norm.len() >= 8 && norm.as_bytes()[..8].eq_ignore_ascii_case(b"\\\\?\\UNC\\") { 8 } else { 2 };
        let Some(i) = norm[s..].find('\\').map(|i| i + s) else { return p.len() };
        return norm[i + 1..].find('\\').map_or(p.len(), |j| i + 1 + j);
    }
    if b.len() >= 2 && !sep(b[0]) && b[1] == b':' {
        return 2;
    }
    0
}

fn path_sep(c: char) -> bool {
    c == '/' || (cfg!(windows) && c == '\\')
}

/// os.path.split(p)[0], the folder glob lists: trailing separators dropped unless the folder is a root (posixpath and ntpath; checked against both).
fn path_head(p: &str) -> &str {
    let d = if cfg!(windows) { win_drive_len(p) } else { 0 };
    let r = usize::from(p[d..].starts_with(path_sep));
    let rest = &p[d + r..];
    let i = rest.rfind(path_sep).map_or(0, |i| i + 1);
    let head = rest[..i].trim_end_matches(path_sep);
    if !cfg!(windows) && head.is_empty() && i > 0 {
        return &p[..r + i]; // a POSIX root of slashes only stays as it is
    }
    &p[..d + r + head.len()]
}

/// os.path.join(head, name) for a plain name, as glob builds its answers: a backslash on Windows, none after a drive like "C:".
fn path_join(head: &str, name: &str) -> String {
    let (d, sep) = if cfg!(windows) { (win_drive_len(head), "\\") } else { (0, "/") };
    let r = usize::from(head[d..].starts_with(path_sep));
    let rest = &head[d + r..];
    let unc = cfg!(windows) && rest.is_empty() && r == 0 && d > 0 && !head[..d].ends_with([':', '/', '\\']);
    if head.is_empty() || (rest.is_empty() && !unc) || (!rest.is_empty() && rest.ends_with(path_sep)) {
        format!("{head}{name}")
    } else {
        format!("{head}{sep}{name}")
    }
}

/// A split count past this is not real: gguf_plan.MAX_SHARDS.
const MAX_SHARDS: u32 = 10000;

/// gguf_plan._split_parts: a split name's parts, in part order, each index at the given name's width or wider
/// ("m-1-of-10.gguf" has "m-10-of-10.gguf" as its tenth part; the old folder listing matched one-digit indexes only and dropped it); a refusal text, no name
/// built, when the count is past MAX_SHARDS or 0 or the given index is not one of 1..N.
enum Parts {
    NotSplit,
    Refused(String),
    Names(Vec<String>),
}

/// Python's int() of a run of ASCII digits, as text: no leading zeros (all zeros: "0"), any length.
fn py_digits(s: &str) -> &str {
    let t = s.trim_start_matches('0');
    if t.is_empty() { "0" } else { t }
}

fn split_parts(path: &str) -> Parts {
    let Some((prefix, total)) = split_name(path) else { return Parts::NotSplit };
    // the index of the given name: the digits between "<prefix>-" and "-of-<total>" (their width is every part's least width)
    let idx = path.trim_end_matches('\n').strip_suffix(".gguf").map_or("", |s| &s[prefix.len() + 1..s.len() - "-of-".len() - total.len()]);
    let w = idx.len();
    let n = match total.parse::<u32>().ok().filter(|n| *n <= MAX_SHARDS && *n > 0) {
        Some(n) => n,
        None => return Parts::Refused(format!("{} parts (not a real count)", py_digits(total))),
    };
    if !idx.parse::<u32>().is_ok_and(|k| k >= 1 && k <= n) {
        return Parts::Refused(format!("part {} of {n} (not a part number of this split)", py_digits(idx)));
    }
    let dir = path_head(prefix);
    let base = &prefix[prefix.rfind(path_sep).map_or(if cfg!(windows) { win_drive_len(prefix).min(prefix.len()) } else { 0 }, |i| i + 1)..];
    Parts::Names((1..=n).map(|i| path_join(dir, &format!("{base}-{i:0w$}-of-{total}.gguf"))).collect())
}

fn base_name(p: &str) -> String {
    p[p.rfind(path_sep).map_or(if cfg!(windows) { win_drive_len(p).min(p.len()) } else { 0 }, |i| i + 1)..].to_string()
}

/// gguf_plan.missing_parts: the names of the parts of a split model that are not files next to `path`, none for a model that is not split or is complete;
/// one refusal text when the count or the given index is not real.
pub fn missing_parts(path: &str) -> Vec<String> {
    match split_parts(path) {
        Parts::NotSplit => Vec::new(),
        Parts::Refused(r) => vec![r],
        Parts::Names(v) => v.iter().filter(|p| !std::path::Path::new(p.as_str()).is_file()).map(|p| base_name(p)).collect(),
    }
}

/// No silent fallback: a caller that turns the refusal into "unknown" still leaves the "part missing" line on stderr, once per model and process.
/// True when it was written now (false: said before).
fn say_once(msg: &str) -> bool {
    static SAID: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let Ok(mut said) = SAID.lock() else { return false };
    if said.iter().any(|m| m == msg) {
        return false;
    }
    eprintln!("njae: {msg}");
    said.push(msg.to_string());
    true
}

/// gguf_plan.refused_text: a split-model name that is not a real part set (a count past MAX_SHARDS or 0, a part number outside 1..N).
fn refused_text(path: &str, why: &str) -> String {
    format!("{path}: the name reads as one part of a split model, but {why}: rename the file (a whole model in one file needs no -N-of-M in its name; the parts of a split model are numbered 1 to N)")
}

/// gguf_plan.say_missing's text: past 20 names the count and the first and last missing name.
fn say_missing_text(path: &str, gone: &[String]) -> String {
    let said = if gone.len() <= 20 { gone.join(", ") } else { format!("{} parts, from {} to {}", gone.len(), gone[0], gone[gone.len() - 1]) };
    format!("{path}: one part of a split model, but not found next to it: {said}")
}

/// gguf_plan.shards (the checked list, the one place that builds it): every part of a split model in part order, exactly the paths checked to be files
/// (no second folder listing), or the path itself when the name is not split. A part missing, a count that is not real or an index outside
/// it is refused with SplitModelError naming the part(s).
pub fn shards(path: &str) -> Result<Vec<String>> {
    let parts = match split_parts(path) {
        Parts::NotSplit => return Ok(vec![path.to_string()]),
        Parts::Refused(why) => {
            // its own text (rename), not the missing-part one: "every part in the same folder" is wrong advice for a stray or mislabelled name
            let msg = refused_text(path, &why);
            say_once(&msg);
            return Err(Error::Split(msg));
        }
        Parts::Names(v) => v,
    };
    let gone: Vec<String> = parts.iter().filter(|p| !std::path::Path::new(p.as_str()).is_file()).map(|p| base_name(p)).collect();
    if gone.is_empty() {
        return Ok(parts);
    }
    let msg = say_missing_text(path, &gone);
    say_once(&msg);
    Err(Error::Split(msg))
}

/// gguf_plan.shards_found: the parts of a split model that are files, in part order, or the path itself when the name is not split or its count or index
/// is not real. The names are split_parts' (the same name, the given index width, the same total: "m-Q4-00001-of-00002.gguf" is another model's part);
/// the folder is not listed, each name is checked with is_file.
pub fn shards_found(path: &str) -> Vec<String> {
    match split_parts(path) {
        Parts::Names(v) => v.into_iter().filter(|p| std::path::Path::new(p.as_str()).is_file()).collect(),
        _ => vec![path.to_string()],
    }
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

/// Python's int(s): surrounding whitespace, a sign, ASCII digits with single underscores between them, at most 4300 digits; None where Python raises.
/// Values past i128 saturate (only compared, never printed).
pub fn py_int_value(s: &str) -> Option<i128> {
    let t = s.trim();
    let (neg, t) = match t.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, t.strip_prefix('+').unwrap_or(t)),
    };
    let digits = t.chars().filter(|c| c.is_ascii_digit()).count();
    let ok = !t.is_empty() && !t.starts_with('_') && !t.ends_with('_') && !t.contains("__") && t.chars().all(|c| c.is_ascii_digit() || c == '_') && digits <= 4300;
    if !ok {
        return None;
    }
    let v = t.bytes().filter(u8::is_ascii_digit).fold(0i128, |a, d| a.saturating_mul(10).saturating_add((d - b'0') as i128));
    Some(if neg { -v } else { v })
}

/// Python's int(v or 0) of a header value; None where it raises (inf, NaN, a string that is not a number, a list).
fn py_int_of(v: Option<&Meta>) -> Option<i128> {
    if !truthy(v) {
        return Some(0);
    }
    match v? {
        Meta::Int(i) => Some(*i),
        Meta::Bool(b) => Some(*b as i128),
        Meta::Float(x) if x.is_finite() => Some(x.trunc() as i128),
        Meta::Str(s) => py_int_value(s),
        _ => None,
    }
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
    shards(path)?.into_iter().next().ok_or_else(|| Error::Index("list index out of range".to_string()))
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
/// latent size, rope size and block count positive ints (a bool counts, as isinstance(True, int)); int() of nextn_predict_layers must not raise and must lie in 0..=block_count <= 512;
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
    // int() of nextn_predict_layers must not raise, and (gguf_plan.main_blocks) 0 <= nextn <= block_count <= 512
    let blocks = match get_arch(&m, "block_count") {
        Some(Meta::Int(i)) => *i,
        _ => 1,      // a bool block count: pos_int above let only True through
    };
    let Some(nx) = py_int_of(get_arch(&m, "nextn_predict_layers")) else { return false };
    if !(0 <= nx && nx <= blocks && blocks <= 512) {
        return false;
    }
    let kl = get_arch(&m, "attention.indexer.key_length");
    !(truthy(kl) && matches!(kl, Some(Meta::Str(_)) | Some(Meta::List(_))))
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// read_tensors: the per-process memo and the disk cache (gguf_plan.read_tensors, _gguf_cache_file, _disk_cache_load, _disk_cache_save,
// _cache_entry_ok, launcher_cache_dir)

/// The cache file's name in its folder.
pub const CACHE_NAME: &str = "gguf_tensors_v1.json";
const DISK_CACHE_MAX: usize = 64;
const OFF_WORDS: [&str; 4] = ["0", "off", "false", "no"];

/// A JSON value with Python's dict order: objects keep their keys in first-seen order, a repeated key takes the last value (json.load).
#[derive(Debug, Clone, PartialEq)]
enum J {
    Null,
    Bool(bool),
    Num(serde_json::Number),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

impl<'de> serde::Deserialize<'de> for J {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<J, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = J;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a JSON value")
            }
            fn visit_bool<E: serde::de::Error>(self, b: bool) -> std::result::Result<J, E> {
                Ok(J::Bool(b))
            }
            fn visit_i64<E: serde::de::Error>(self, n: i64) -> std::result::Result<J, E> {
                Ok(J::Num(n.into()))
            }
            fn visit_u64<E: serde::de::Error>(self, n: u64) -> std::result::Result<J, E> {
                Ok(J::Num(n.into()))
            }
            fn visit_f64<E: serde::de::Error>(self, x: f64) -> std::result::Result<J, E> {
                serde_json::Number::from_f64(x).map(J::Num).ok_or_else(|| E::custom("not a finite number"))
            }
            fn visit_str<E: serde::de::Error>(self, s: &str) -> std::result::Result<J, E> {
                Ok(J::Str(s.to_owned()))
            }
            fn visit_string<E: serde::de::Error>(self, s: String) -> std::result::Result<J, E> {
                Ok(J::Str(s))
            }
            fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<J, E> {
                Ok(J::Null)
            }
            fn visit_none<E: serde::de::Error>(self) -> std::result::Result<J, E> {
                Ok(J::Null)
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut a: A) -> std::result::Result<J, A::Error> {
                let mut v = Vec::new();
                while let Some(x) = a.next_element::<J>()? {
                    v.push(x);
                }
                Ok(J::Arr(v))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut a: A) -> std::result::Result<J, A::Error> {
                let mut m: Vec<(String, J)> = Vec::new();
                while let Some((k, x)) = a.next_entry::<String, J>()? {
                    jset(&mut m, k, x);
                }
                Ok(J::Obj(m))
            }
        }
        d.deserialize_any(V)
    }
}

fn jset(m: &mut Vec<(String, J)>, k: String, v: J) {
    match m.iter_mut().find(|e| e.0 == k) {
        Some(e) => e.1 = v,
        None => m.push((k, v)),
    }
}

fn jget<'a>(m: &'a [(String, J)], k: &str) -> Option<&'a J> {
    m.iter().find(|e| e.0 == k).map(|e| &e.1)
}

/// json.dump(d, f, separators=(",", ":")) with its default ensure_ascii: every character outside space..~ written as \uXXXX (a surrogate pair past
/// U+FFFF), so the file is byte for byte what Python writes for the same entries.
fn jwrite(j: &J, out: &mut String) {
    match j {
        J::Null => out.push_str("null"),
        J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        J::Num(n) => out.push_str(&n.to_string()),
        J::Str(s) => jstr(s, out),
        J::Arr(v) => {
            out.push('[');
            for (i, x) in v.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                jwrite(x, out);
            }
            out.push(']');
        }
        J::Obj(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                jstr(k, out);
                out.push(':');
                jwrite(x, out);
            }
            out.push('}');
        }
    }
}

fn jstr(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ' '..='~' => out.push(c),
            _ => {
                let mut b = [0u16; 2];
                for u in c.encode_utf16(&mut b) {
                    out.push_str(&format!("\\u{:04x}", u));
                }
            }
        }
    }
    out.push('"');
}

/// Python's str.isspace (Unicode White_Space and the four separators \x1c..\x1f), for str.strip().
pub fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// os.path.join(a, b) for a relative b.
fn py_join(a: &str, b: &str, windows: bool) -> String {
    let bare = a.is_empty() || if windows { a.ends_with(['\\', '/']) || (a.len() == 2 && a.as_bytes()[1] == b':') } else { a.ends_with('/') };
    if bare { format!("{a}{b}") } else { format!("{a}{}{b}", if windows { '\\' } else { '/' }) }
}

/// os.path.basename
fn py_basename(p: &str, windows: bool) -> &str {
    let p = if windows && p.len() >= 2 && p.as_bytes()[1] == b':' { &p[2..] } else { p };
    let cut = if windows { p.rfind(['\\', '/']) } else { p.rfind('/') };
    cut.map_or(p, |i| &p[i + 1..])
}

/// os.path.expanduser("~")
fn py_home(env: &dyn Fn(&str) -> Option<String>, windows: bool) -> String {
    if windows {
        if let Some(u) = env("USERPROFILE") {
            return u;
        }
        let Some(hp) = env("HOMEPATH") else { return "~".to_string() };
        let drive = env("HOMEDRIVE").unwrap_or_default();
        if hp.len() >= 2 && hp.as_bytes()[1] == b':' {
            return hp;      // ntpath.join: a second part with its own drive replaces the first
        }
        return if hp.starts_with(['\\', '/']) { format!("{drive}{hp}") } else { py_join(&drive, &hp, true) };
    }
    #[allow(deprecated)]
    let h = match env("HOME") {
        Some(h) => h,
        None => match std::env::home_dir() {
            Some(d) => d.to_string_lossy().into_owned(),
            None => return "~".to_string(),
        },
    };
    let h = h.trim_end_matches('/');
    if h.is_empty() { "/".to_string() } else { h.to_string() }
}

/// gguf_plan._gguf_cache_file with its inputs given: an environment lookup, the launcher's own cache folder (None or "" = no launcher), and whether
/// the rules are Windows' (LOCALAPPDATA, backslashes). None = the cache is off.
pub fn cache_file_for(env: &dyn Fn(&str) -> Option<String>, own: Option<&str>, windows: bool) -> Option<String> {
    let gc = env("MOE_CACHE_GGUF_CACHE").unwrap_or_default();
    if OFF_WORDS.contains(&gc.trim_matches(py_isspace).to_lowercase().as_str()) || env("MOE_CACHE_LOAD_RECORD").is_some_and(|v| OFF_WORDS.contains(&v.as_str())) {
        return None;
    }
    if let Some(o) = own.filter(|o| !o.is_empty()) {
        return Some(py_join(o, CACHE_NAME, windows));
    }
    let base = match env("XDG_CACHE_HOME").filter(|x| !x.is_empty()) {
        Some(x) => x,
        None if windows => py_join(&env("LOCALAPPDATA").filter(|x| !x.is_empty()).unwrap_or_else(|| py_home(env, true)), "moe-cache", true),
        None => py_join(&py_join(&py_home(env, false), ".cache", false), "moe-cache", false),
    };
    Some(if py_basename(&base, windows) == "moe-cache" {
        py_join(&base, CACHE_NAME, windows)
    } else {
        py_join(&py_join(&base, "moe-cache", windows), CACHE_NAME, windows)
    })
}

fn env_var(k: &str) -> Option<String> {
    std::env::var_os(k).map(|v| v.to_string_lossy().into_owned())
}

static LAUNCHER_CACHE_DIR: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// The running launcher's own cache folder (Python: the launcher module's CACHE_DIR); None when the reader runs without the launcher.
pub fn set_launcher_cache_dir(d: Option<String>) {
    *LAUNCHER_CACHE_DIR.lock().unwrap_or_else(|e| e.into_inner()) = d;
}

/// gguf_plan._gguf_cache_file: the cache file for this process now, or None when it is off.
pub fn gguf_cache_file() -> Option<String> {
    let own = LAUNCHER_CACHE_DIR.lock().unwrap_or_else(|e| e.into_inner()).clone();
    cache_file_for(&env_var, own.as_deref(), cfg!(windows))
}

/// os.path.normpath (POSIX)
fn py_normpath(p: &str) -> String {
    if p.is_empty() {
        return ".".to_string();
    }
    let slashes = if p.starts_with("//") && !p.starts_with("///") { 2 } else if p.starts_with('/') { 1 } else { 0 };
    let mut out: Vec<&str> = Vec::new();
    for c in p.split('/') {
        if c.is_empty() || c == "." {
            continue;
        }
        if c != ".." || (slashes == 0 && out.is_empty()) || out.last() == Some(&"..") {
            out.push(c);
        } else if !out.is_empty() {
            out.pop();
        }
    }
    let s = "/".repeat(slashes) + &out.join("/");
    if s.is_empty() { ".".to_string() } else { s }
}

/// os.path.abspath
pub fn abspath(p: &str) -> String {
    if cfg!(windows) {
        return std::path::absolute(p).map(|x| x.to_string_lossy().into_owned()).unwrap_or_else(|_| p.to_string());
    }
    if p.starts_with('/') {
        return py_normpath(p);
    }
    let cwd = std::env::current_dir().map(|d| d.to_string_lossy().into_owned()).unwrap_or_default();
    py_normpath(&py_join(&cwd, p, false))
}

/// os.stat(path).st_mtime_ns
fn mtime_ns(md: &std::fs::Metadata) -> i128 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        md.mtime() as i128 * 1_000_000_000 + md.mtime_nsec() as i128
    }
    #[cfg(not(unix))]
    {
        match md.modified() {
            Ok(t) => match t.duration_since(std::time::UNIX_EPOCH) {
                Ok(d) => d.as_nanos() as i128,
                Err(e) => -(e.duration().as_nanos() as i128),
            },
            Err(_) => 0,
        }
    }
}

/// gguf_plan._cache_entry_ok: a non-empty list of [str, int >= 0] (a bool is not an int here), else None.
fn entry_ok(hit: Option<&J>) -> Option<Vec<(String, u64)>> {
    let Some(J::Arr(v)) = hit else { return None };
    if v.is_empty() {
        return None;
    }
    v.iter()
        .map(|x| match x {
            J::Arr(p) if p.len() == 2 => match (&p[0], &p[1]) {
                (J::Str(n), J::Num(s)) => s.as_u64().map(|s| (n.clone(), s)),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

/// The per-process state of read_tensors: the memo (path, size, modification time) and the disk cache as loaded once.
#[derive(Default)]
pub struct TensorCache {
    memo: std::collections::HashMap<(String, u64, i128), Vec<(String, u64)>>,
    loaded: bool,
    data: Option<Vec<(String, J)>>,
}

impl TensorCache {
    pub fn new() -> TensorCache {
        TensorCache::default()
    }

    /// _disk_cache_load: read once per process; a file that is not JSON, not v 1 or has no "t" object counts as none.
    fn load(&mut self, file: &dyn Fn() -> Option<String>) -> bool {
        if !self.loaded {
            self.loaded = true;
            if let Some(p) = file() {
                self.data = std::fs::read(&p).ok().and_then(|b| serde_json::from_slice::<J>(&b).ok()).and_then(|j| match j {
                    J::Obj(top) if is_one(jget(&top, "v")) && matches!(jget(&top, "t"), Some(J::Obj(_))) => Some(top),
                    _ => None,
                });
            }
        }
        self.data.is_some()
    }

    fn table(&self) -> Option<&[(String, J)]> {
        match self.data.as_deref().and_then(|top| jget(top, "t")) {
            Some(J::Obj(t)) => Some(t),
            _ => None,
        }
    }

    /// _disk_cache_save: this file's older (size, time) entries go, the entry is set in place or added last, the oldest past 64 are dropped, and the
    /// file is written to a temporary file and moved over the old one; a write that fails is ignored.
    fn save(&mut self, file: &dyn Fn() -> Option<String>, key: &str, tensors: &[(String, u64)]) {
        let Some(p) = file() else { return };
        self.load(file);
        let top = self.data.get_or_insert_with(|| vec![("v".to_string(), J::Num(1u64.into())), ("t".to_string(), J::Obj(Vec::new()))]);
        let Some(J::Obj(t)) = top.iter_mut().find(|e| e.0 == "t").map(|e| &mut e.1) else { return };
        let path_part = match key.rfind('|').and_then(|i| key[..i].rfind('|')) {
            Some(j) => format!("{}|", &key[..j]),
            None => format!("{key}|"),
        };
        t.retain(|(k, _)| !(k.starts_with(&path_part) && k != key));
        let entry = J::Arr(tensors.iter().map(|(n, s)| J::Arr(vec![J::Str(n.clone()), J::Num((*s).into())])).collect());
        jset(t, key.to_string(), entry);
        if t.len() > DISK_CACHE_MAX {
            let n = t.len() - DISK_CACHE_MAX;
            t.drain(..n);
        }
        let mut text = String::new();
        jwrite(&J::Obj(top.clone()), &mut text);
        let Some(dir) = std::path::Path::new(&p).parent().filter(|d| !d.as_os_str().is_empty()) else { return };
        if std::fs::create_dir_all(dir).is_err() {
            return;
        }
        let tmp = format!("{p}.{}.tmp", std::process::id());
        if std::fs::write(&tmp, text).is_ok() {
            let _ = std::fs::rename(&tmp, &p);
        }
    }
}

/// d.get("v") == 1 in Python: 1, 1.0 and true.
fn is_one(v: Option<&J>) -> bool {
    match v {
        Some(J::Num(n)) => n.as_f64() == Some(1.0),
        Some(J::Bool(b)) => *b,
        _ => false,
    }
}

/// gguf_plan.read_tensors with the state and the cache file given: the memo, then the disk cache entry for (absolute path, size, modification time
/// in ns), then the file itself, which is persisted only when it is 1 MiB or more (real models, not test headers).
pub fn read_tensors_in(c: &mut TensorCache, path: &str, file: &dyn Fn() -> Option<String>) -> Result<Vec<(String, u64)>> {
    let md = std::fs::metadata(path).map_err(|e| os_err(e, path))?;
    let (size, mt, ap) = (md.len(), mtime_ns(&md), abspath(path));
    let k = (ap.clone(), size, mt);
    if let Some(v) = c.memo.get(&k) {
        return Ok(v.clone());
    }
    let sk = format!("{ap}|{size}|{mt}");
    let hit = if c.load(file) { entry_ok(c.table().and_then(|t| jget(t, &sk))) } else { None };
    let res = match hit {
        Some(h) => h,
        None => {
            let r = read_tensors_uncached(path)?;
            if size >= 1 << 20 {
                c.save(file, &sk, &r);
            }
            r
        }
    };
    c.memo.insert(k, res.clone());
    Ok(res)
}

static TENSORS: std::sync::LazyLock<std::sync::Mutex<TensorCache>> = std::sync::LazyLock::new(|| std::sync::Mutex::new(TensorCache::new()));

/// gguf_plan.read_tensors: (name, bytes) per tensor of this one file, kept per file, size and modification time for the process and on disk.
pub fn read_tensors(path: &str) -> Result<Vec<(String, u64)>> {
    let mut c = TENSORS.lock().unwrap_or_else(|e| e.into_inner());
    read_tensors_in(&mut c, path, &gguf_cache_file)
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// the readers built on read_tensors

/// re.match(r"blk\.(\d+)\.", name): the digits and the rest after their dot (ASCII digits only; Python's \d takes other Unicode digits too).
fn blk(name: &str) -> Option<(&str, &str)> {
    let r = name.strip_prefix("blk.")?;
    let n = r.bytes().take_while(u8::is_ascii_digit).count();
    if n == 0 || r.as_bytes().get(n) != Some(&b'.') {
        return None;
    }
    Some((&r[..n], &r[n + 1..]))
}

/// int() of blk.N's digits (saturating far past any real block number)
fn blk_index(d: &str) -> u128 {
    d.parse().unwrap_or(u128::MAX)
}

/// a / b as Python's int true division gives it: correctly rounded to the nearest double (an f64 division of two rounded values may round twice).
fn ratio(a: u128, b: u128) -> f64 {
    if a < 1 << 53 && b < 1 << 53 {
        return a as f64 / b as f64;
    }
    let (la, lb) = (128 - a.leading_zeros() as i32, 128 - b.leading_zeros() as i32);
    let s = (55 - (la - lb)).max(0) as u32;      // a quotient of 55 bits or more: the last bit can carry the remainder as a sticky bit
    let (q, r) = ((a << s) / b, (a << s) % b);
    ((q | (r != 0) as u128) as f64) / 2f64.powi(s as i32)
}

/// gguf_plan.mtp_layers: (layers with blk.N.nextn.* tensors in the files, <arch>.nextn_predict_layers of the first file or 0).
pub fn mtp_layers(path: &str) -> Result<(usize, i128)> {
    let files = shards(path)?;
    let first = files.first().ok_or_else(|| Error::Index("list index out of range".to_string()))?;
    let Some(idx) = kv_index(first)? else { return Ok((0, 0)) };
    let mut declared = 0i128;
    let mut f = Rd::open(first)?;
    for (key, t, off) in &idx.entries {
        if key.ends_with(".nextn_predict_layers") && matches!(*t, 4 | 5 | 10 | 11) {
            f.seek(*off);
            if let Meta::Int(i) = scalar(&mut f, *t)? {
                declared = i;
            }
        }
    }
    let mut head = std::collections::HashSet::new();
    for p in &files {
        for (name, _) in read_tensors(p)? {
            if let Some((d, rest)) = blk(&name) {
                if rest.starts_with("nextn.") {
                    head.insert(d.to_string());
                }
            }
        }
    }
    Ok((head.len(), declared))
}

/// gguf_plan.model_layout. `expert_bytes_per_layer` is None where Python gives the int 0 (no expert layer), else the mean as a float.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Layout {
    pub n_layers: u128,
    pub expert_bytes_per_layer: Option<f64>,
    pub other_bytes: u128,
    pub table_bytes: u128,
    pub total_bytes: u128,
    pub mtp_blocks: usize,
    pub mtp_head_blocks: usize,
    pub mtp_other_bytes: u128,
    pub expert_bytes_by_layer: Vec<(u128, u128)>,
    pub expert_max_tensor_by_layer: Vec<(u128, u128)>,
    pub cpu_only_bytes: u128,
}

pub fn model_layout(path: &str) -> Result<Layout> {
    use std::collections::{BTreeMap, BTreeSet, HashMap};
    let (mut layers, mut tmax, mut other_by_block) = (BTreeMap::<u128, u128>::new(), BTreeMap::<u128, u128>::new(), HashMap::<u128, u128>::new());
    let mut mtp = BTreeSet::new();
    let (mut other, mut table, mut emb, mut has_output) = (0u128, 0u128, 0u128, false);
    for p in shards(path)? {
        for (name, size) in read_tensors(&p)? {
            let size = size as u128;
            let b = blk(&name);
            if let Some((d, rest)) = b {
                if rest.starts_with("nextn.") {
                    mtp.insert(blk_index(d));
                }
            }
            // blk\.(\d+)\..*_exps\.(weight|scale): Python's "." does not match a newline
            let exp = b.filter(|(_, rest)| {
                let seg = rest.split('\n').next().unwrap_or("");
                seg.contains("_exps.weight") || seg.contains("_exps.scale")
            });
            if let Some((d, _)) = exp {
                let i = blk_index(d);
                *layers.entry(i).or_default() += size;
                let m = tmax.entry(i).or_default();
                *m = (*m).max(size);
            } else if name.contains("per_layer_token_embd") {
                table += size;
            } else {
                other += size;
                if let Some((d, _)) = b {
                    *other_by_block.entry(blk_index(d)).or_default() += size;
                }
                if name == "token_embd.weight" {
                    emb += size;
                } else if name == "output.weight" {
                    has_output = true;
                }
            }
        }
    }
    let experts: u128 = layers.values().sum();
    Ok(Layout {
        n_layers: layers.keys().next_back().map_or(0, |m| m.saturating_add(1)),
        expert_bytes_per_layer: if layers.is_empty() { None } else { Some(ratio(experts, layers.len() as u128)) },
        other_bytes: other,
        table_bytes: table,
        total_bytes: other + table + experts,
        mtp_blocks: mtp.iter().filter(|b| layers.contains_key(*b)).count(),
        mtp_head_blocks: mtp.len(),
        mtp_other_bytes: mtp.iter().map(|b| other_by_block.get(b).copied().unwrap_or(0)).sum(),
        expert_bytes_by_layer: layers.into_iter().collect(),
        expert_max_tensor_by_layer: tmax.into_iter().collect(),
        cpu_only_bytes: if has_output { emb } else { 0 },
    })
}

/// gguf_plan.nextn_bytes: all tensors of the blocks past block_count - nextn_predict_layers, when one of them is a nextn.* tensor; 0 on any error.
pub fn nextn_bytes(path: &str) -> u128 {
    let f = || -> Option<u128> {
        let m = read_meta(&first_shard(path).ok()?).ok()?;
        let n_next = py_int_of(get_arch(&m, "nextn_predict_layers"))?;
        let blocks = py_int_of(get_arch(&m, "block_count"))?;
        if n_next <= 0 || blocks <= n_next {
            return Some(0);
        }
        let first = (blocks - n_next) as u128;
        let (mut total, mut has) = (0u128, false);
        for p in shards(path).ok()? {
            for (name, size) in read_tensors(&p).ok()? {
                if let Some((d, _)) = blk(&name) {
                    if blk_index(d) >= first {
                        total += size as u128;
                        has = has || name.contains(".nextn.");
                    }
                }
            }
        }
        Some(if has { total } else { 0 })
    };
    f().unwrap_or(0)
}

/// gguf_plan.draft_gguf_is_mtp: a draft file whose last block has nextn.eh_proj.weight (not a dflash draft); False on any error.
pub fn draft_gguf_is_mtp(path: &str) -> bool {
    let f = || -> Option<bool> {
        let first = first_shard(path).ok()?;
        let m = read_meta(&first).ok()?;
        let arch = get(&m, "general.architecture");
        if !truthy(arch) || matches!(arch, Some(Meta::Str(s)) if s == "dflash") {
            return Some(false);
        }
        let n = match get_arch(&m, "block_count") {
            Some(Meta::Int(i)) => *i,
            Some(Meta::Bool(b)) => *b as i128,
            _ => return Some(false),
        };
        if n < 1 {
            return Some(false);
        }
        let want = format!("blk.{}.nextn.eh_proj.weight", n - 1);
        Some(read_tensors(&first).ok()?.iter().any(|(name, _)| *name == want))
    };
    f().unwrap_or(false)
}

/// Python's repr() of a float: the shortest digits that read back to the same number, in fixed notation from 1e-4 up to below 1e16, else as d.ddde+XX.
pub fn py_float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let e = format!("{:e}", x.abs());                         // Rust's shortest round-trip digits, as "d.ddde<exp>"
    let (mant, exp) = e.split_once('e').unwrap();
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let exp: i32 = exp.parse().unwrap();
    let decpt = exp + 1;                                     // the value is 0.<digits> times 10^decpt
    let n = digits.len() as i32;
    let sign = if x.is_sign_negative() { "-" } else { "" };
    if decpt <= -4 || decpt > 16 {
        let tail = if n > 1 { format!(".{}", &digits[1..]) } else { String::new() };
        let es = if exp < 0 { '-' } else { '+' };
        return format!("{sign}{}{tail}e{es}{:02}", &digits[..1], exp.abs());
    }
    if decpt <= 0 {
        format!("{sign}0.{}{digits}", "0".repeat((-decpt) as usize))
    } else if decpt >= n {
        format!("{sign}{digits}{}.0", "0".repeat((decpt - n) as usize))
    } else {
        format!("{sign}{}.{}", &digits[..decpt as usize], &digits[decpt as usize..])
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn paths_as_python() {
        // (path, os.path.split(path)[0], os.path.join(that, "n")) from Python's posixpath and ntpath
        #[cfg(not(windows))]
        let cases = [("a/b/c", "a/b", "a/b/n"), ("a//b", "a", "a/n"), ("/x", "/", "/n"), ("//x", "//", "//n"), ("///x", "///", "///n"), ("x", "", "n"), ("a/", "a", "a/n"), ("", "", "n")];
        #[cfg(windows)]
        let cases = [("C:/m/x", "C:/m", "C:/m\\n"), ("C:x", "C:", "C:n"), ("C:\\x", "C:\\", "C:\\n"), ("\\\\h\\s\\x", "\\\\h\\s\\", "\\\\h\\s\\n"), ("\\\\h\\s", "\\\\h\\s", "\\\\h\\s\\n"), ("\\\\?\\UNC\\h\\s\\x", "\\\\?\\UNC\\h\\s\\", "\\\\?\\UNC\\h\\s\\n"), ("a\\\\b", "a", "a\\n"), ("\\x", "\\", "\\n"), ("//h/s/d/x", "//h/s/d", "//h/s/d\\n"), ("", "", "n")];
        for (p, head, joined) in cases {
            assert_eq!(path_head(p), head, "{p}");
            if !head.is_empty() {
                assert_eq!(path_join(head, "n"), joined, "{p}");
            }
        }
    }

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

    fn env(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |k| pairs.iter().find(|p| p.0 == k).map(|p| p.1.to_string())
    }

    #[test]
    fn cache_file_windows() {
        let la = env(&[("LOCALAPPDATA", "C:\\Users\\u\\AppData\\Local")]);
        assert_eq!(cache_file_for(&la, None, true).as_deref(), Some("C:\\Users\\u\\AppData\\Local\\moe-cache\\gguf_tensors_v1.json"));
        let up = env(&[("USERPROFILE", "C:\\Users\\u")]);
        assert_eq!(cache_file_for(&up, None, true).as_deref(), Some("C:\\Users\\u\\moe-cache\\gguf_tensors_v1.json"));
        let x = env(&[("XDG_CACHE_HOME", "D:/c"), ("USERPROFILE", "C:\\Users\\u")]);
        assert_eq!(cache_file_for(&x, None, true).as_deref(), Some("D:/c\\moe-cache\\gguf_tensors_v1.json"));
        let d = env(&[("XDG_CACHE_HOME", "C:")]);
        assert_eq!(cache_file_for(&d, None, true).as_deref(), Some("C:moe-cache\\gguf_tensors_v1.json"));
        assert_eq!(cache_file_for(&up, Some("C:\\o\\"), true).as_deref(), Some("C:\\o\\gguf_tensors_v1.json"));
        let off = env(&[("MOE_CACHE_GGUF_CACHE", " No ")]);
        assert_eq!(cache_file_for(&off, Some("C:\\o"), true), None);
    }

    #[test]
    fn normpath_like_python() {
        for (a, b) in [("", "."), ("/", "/"), ("//", "//"), ("///", "/"), ("//a/../b", "//b"), ("/a/./b/../../..", "/"), ("a/../..", ".."), ("a//b/", "a/b"),
                       ("../a/..", ".."), ("/..", "/")] {
            assert_eq!(py_normpath(a), b, "{a}");
        }
    }

    #[test]
    fn ratio_rounds_once() {
        assert_eq!(ratio(1, 3), 1.0 / 3.0);
        assert_eq!(ratio((1u128 << 64) + 1, 3).to_bits(), 0x43d5555555555555);   // Python: ((1 << 64) + 1) / 3
        assert_eq!(ratio((1u128 << 62) * 3 + 7, 2).to_bits(), 0x43d8000000000000);
        assert_eq!(ratio(u64::MAX as u128, 1), 18446744073709551615u64 as f64);
    }

    #[test]
    fn cache_json_like_python() {
        let j: J = serde_json::from_str(r#"{"v":1,"t":{"b":1,"a":[["\u00e9\ud83d\ude00\u007f",2]],"b":3}}"#).unwrap();
        let mut s = String::new();
        jwrite(&j, &mut s);
        assert_eq!(s, r#"{"v":1,"t":{"b":3,"a":[["\u00e9\ud83d\ude00\u007f",2]]}}"#);     // json.dumps(json.loads(...), separators=(",", ":"))
        assert!(is_one(Some(&J::Bool(true))) && is_one(serde_json::from_str::<J>("1.0").ok().as_ref()) && !is_one(Some(&J::Num(2u64.into()))));
        assert_eq!(entry_ok(serde_json::from_str::<J>(r#"[["a",0]]"#).ok().as_ref()), Some(vec![("a".to_string(), 0)]));
        for bad in [r#"[]"#, r#"[["a",-1]]"#, r#"[["a",1.0]]"#, r#"[["a",true]]"#, r#"[[1,2]]"#, r#"[["a",1,2]]"#, r#"{"a":1}"#] {
            assert_eq!(entry_ok(serde_json::from_str::<J>(bad).ok().as_ref()), None, "{bad}");
        }
    }

    #[test]
    fn shards_exact_parts() {
        // a part has the same name, an index of the same width from 1 to the total, and the same total (Python gguf_plan.shards)
        let dir = std::env::temp_dir().join(format!("mc-gguf-shards-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for n in ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf", "m-Q4-00001-of-00002.gguf", "m-Q4-00002-of-00002.gguf", "m-0001-of-00002.gguf",
                  "m-00003-of-00002.gguf", "m-00000-of-00002.gguf", "m-00001-of-00003.gguf", "m-x1-of-00002.gguf"] {
            std::fs::write(dir.join(n), b"x").unwrap();
        }
        let d = dir.to_str().unwrap();
        let names = |p: String| shards_found(&p).iter().map(|x| x.rsplit(['/', '\\']).next().unwrap().to_string()).collect::<Vec<_>>();
        assert_eq!(names(format!("{d}/m-00001-of-00002.gguf")), ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"]);
        assert_eq!(names(format!("{d}/m-Q4-00002-of-00002.gguf")), ["m-Q4-00001-of-00002.gguf", "m-Q4-00002-of-00002.gguf"]);
        assert_eq!(names(format!("{d}/m-0001-of-00002.gguf")), ["m-0001-of-00002.gguf"]);
        assert_eq!(shards_found("x.gguf"), ["x.gguf"]);
        assert!(say_once("m-00001-of-00002.gguf: one part of a split model, but not found next to it: m-00002-of-00002.gguf"));
        assert!(!say_once("m-00001-of-00002.gguf: one part of a split model, but not found next to it: m-00002-of-00002.gguf"), "said once per model and process");
        assert!(say_once("other-00001-of-00002.gguf: one part of a split model, but not found next to it: other-00002-of-00002.gguf"));
        // a part missing is named, a complete set and a name that is not split give nothing; a count that is not real is one file (Python: gguf_plan.missing_parts)
        std::fs::remove_file(dir.join("m-00002-of-00002.gguf")).unwrap();
        assert_eq!(missing_parts(&format!("{d}/m-00001-of-00002.gguf")), ["m-00002-of-00002.gguf"]);
        assert_eq!(missing_parts(&format!("{d}/m-00002-of-00003.gguf")), ["m-00002-of-00003.gguf", "m-00003-of-00003.gguf"]);
        assert!(missing_parts(&format!("{d}/m-Q4-00001-of-00002.gguf")).is_empty() && missing_parts("x.gguf").is_empty());
        assert_eq!(missing_parts(&format!("{d}/m-00001-of-99999.gguf")), ["99999 parts (not a real count)"]);
        assert_eq!(shards_found(&format!("{d}/m-00001-of-99999.gguf")), [format!("{d}/m-00001-of-99999.gguf")]);
        assert!(shards(&format!("{d}/m-00001-of-00002.gguf")).unwrap_err().msg().contains("m-00002-of-00002.gguf") && shards(&format!("{d}/m-Q4-00001-of-00002.gguf")).is_ok());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn shards_unpadded_widths() {
        // from "m-1-of-10.gguf" the tenth part is "m-10-of-10.gguf" (the old listing matched one-digit indexes only and
        // dropped it), 99 -> 100 the same; the list is in part order (not "1, 10, 2"); total 0, an index outside 1..N and a count past MAX_SHARDS are refused, no name built
        let dir = std::env::temp_dir().join(format!("mc-gguf-unpadded-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for i in 1..=10 {
            std::fs::write(dir.join(format!("m-{i}-of-10.gguf")), b"x").unwrap();
        }
        for i in 1..=100 {
            std::fs::write(dir.join(format!("h-{i:02}-of-100.gguf")), b"x").unwrap();
        }
        let d = dir.to_str().unwrap();
        let names = |v: Vec<String>| v.iter().map(|x| x.rsplit(['/', '\\']).next().unwrap().to_string()).collect::<Vec<_>>();
        let ten: Vec<String> = (1..=10).map(|i| format!("m-{i}-of-10.gguf")).collect();
        assert_eq!(names(shards_found(&format!("{d}/m-1-of-10.gguf"))), ten);
        assert_eq!(names(shards(&format!("{d}/m-1-of-10.gguf")).unwrap()), ten, "shards gives exactly the parts it checked");
        assert!(missing_parts(&format!("{d}/m-1-of-10.gguf")).is_empty());
        let hundred: Vec<String> = (1..=100).map(|i| format!("h-{i:02}-of-100.gguf")).collect();
        assert_eq!(names(shards(&format!("{d}/h-01-of-100.gguf")).unwrap()), hundred);
        std::fs::remove_file(dir.join("m-10-of-10.gguf")).unwrap();
        assert_eq!(missing_parts(&format!("{d}/m-1-of-10.gguf")), ["m-10-of-10.gguf"]);
        assert!(shards(&format!("{d}/m-1-of-10.gguf")).unwrap_err().msg().ends_with("not found next to it: m-10-of-10.gguf"));
        assert_eq!(missing_parts(&format!("{d}/m-1-of-0.gguf")), ["0 parts (not a real count)"]);
        assert_eq!(missing_parts(&format!("{d}/m-11-of-10.gguf")), ["part 11 of 10 (not a part number of this split)"]);
        assert_eq!(missing_parts(&format!("{d}/m-0-of-10.gguf")), ["part 0 of 10 (not a part number of this split)"]);
        assert_eq!(missing_parts(&format!("{d}/m-1-of-010001.gguf")), ["10001 parts (not a real count)"]);
        assert_eq!(shards_found(&format!("{d}/m-11-of-10.gguf")), [format!("{d}/m-11-of-10.gguf")]);
        assert_eq!(shards(&format!("{d}/m-11-of-10.gguf")).unwrap_err().msg(), format!("{d}/m-11-of-10.gguf: the name reads as one part of a split model, but part 11 of 10 (not a part number of this split): rename the file (a whole model in one file needs no -N-of-M in its name; the parts of a split model are numbered 1 to N)"));
        assert!(shards(&format!("{d}/m-1-of-0.gguf")).unwrap_err().msg().contains("but 0 parts (not a real count): rename the file"));
        // past 20 missing names the line gives the count and the first and last name
        let gone: Vec<String> = (1..=30).map(|i| format!("z-{i}-of-30.gguf")).collect();
        assert_eq!(say_missing_text("z-1-of-30.gguf", &gone), "z-1-of-30.gguf: one part of a split model, but not found next to it: 30 parts, from z-1-of-30.gguf to z-30-of-30.gguf");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn arch_names() {
        assert!(arch_ok("qwen3moe") && arch_ok("gpt-oss") && arch_ok("_x") && arch_ok(&"a".repeat(64)));
        assert!(!arch_ok("../x") && !arch_ok(".x") && !arch_ok("x..y") && !arch_ok(&"a".repeat(65)) && !arch_ok("") && !arch_ok("a\\b"));
    }
}
