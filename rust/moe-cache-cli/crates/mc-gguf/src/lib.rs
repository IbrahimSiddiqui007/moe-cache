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
//! Not here yet (later slices): the per-process memo and the disk cache of `read_tensors`, the value readers (`read_meta` and the rest),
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
}

impl Error {
    /// The Python exception class name.
    pub fn class(&self) -> &'static str {
        match self {
            Error::Value(_) => "ValueError",
            Error::Struct(_) => "error",
            Error::NotFound(_) => "FileNotFoundError",
            Error::Os(_) => "OSError",
        }
    }

    /// The message, as Python's str(exception).
    pub fn msg(&self) -> &str {
        match self {
            Error::Value(m) | Error::Struct(m) | Error::NotFound(m) | Error::Os(m) => m,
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
