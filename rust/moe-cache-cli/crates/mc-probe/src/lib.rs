//! Linux machine probes: a port of the launcher's readers of /proc and /sys (bin/mcinc_sysinfo.py `mem_total` and `physical_cores`,
//! bin/mcinc_net.py `_mem_for_server` and `cgroup_mem_limit`, bin/mcinc_planobj.py `Machine.has_cpu_atom` / `has_cpu_core` / `cpu_atom_count` /
//! `perf_core_mask` / `dense_core_mask`, `parse_cpus`). Python is the source of truth: its text-mode line rules (universal newlines), str.split and
//! str.strip whitespace, int() and the errors each function lets through are kept, so the parity test (tests/oracle.rs, on the trees of
//! tests/launch_plan_contract_test.py probe_cases) compares them field by field. Every path is read under a root folder: "/" on a real machine.
//!
//! Owed (no tree reaches them): a file that is not valid UTF-8 (Python raises UnicodeDecodeError, a ValueError, whose text names a byte position);
//! Unicode digits in str.isdigit and int(); os.cpu_count is the caller's number (Python counts the system's logical CPUs); a CPU range of 2^24 or
//! more, or a CPU number past 2^20 or 2^64, counts as unreadable here where Python would build it; numbers past i128 saturate (Python's ints
//! do not, and MemAvailable past a float raises OverflowError there); a digit string past 4300 digits is a ValueError in Python (its text
//! names the limit; in a cgroup file it escapes cgroup_mem_limit), and a cgroup value Python's isdigit takes but int() refuses ("²") raises
//! there; a NUL byte in a cgroup path raises ValueError in Python; `readable` opens the file (effective uid, a FIFO blocks) where os.access
//! asks the kernel with the real uid. A `ram_gb` of 0 is the caller's to turn into None (Python's `if ram_gb:`).

use mc_gguf::{Error, Result, py_int_value, py_isspace, py_repr};
use std::path::{Path, PathBuf};

/// The folder the absolute /proc and /sys paths are read under ("/" on a real machine).
#[derive(Debug, Clone)]
pub struct Root(pub PathBuf);

impl Root {
    fn at(&self, abs: &str) -> PathBuf {
        self.0.join(abs.trim_start_matches('/'))
    }

    /// open(path, encoding="utf-8").read() in text mode: universal newlines (\r\n and \r read as \n). None = an OSError.
    fn text(&self, abs: &str) -> Option<String> {
        let b = std::fs::read(self.at(abs)).ok()?;
        let s = String::from_utf8_lossy(&b).into_owned();
        Some(s.replace("\r\n", "\n").replace('\r', "\n"))
    }

    /// The lines of a text file as Python iterates them (each with its "\n", the last one without when the file does not end in one).
    fn lines(&self, abs: &str) -> Option<Vec<String>> {
        Some(self.text(abs)?.split_inclusive('\n').map(str::to_string).collect())
    }

    /// os.access(path, os.R_OK)
    fn readable(&self, abs: &str) -> bool {
        let p = self.at(abs);
        std::fs::File::open(&p).is_ok() || std::fs::read_dir(&p).is_ok()
    }
}

fn py_strip(s: &str) -> &str {
    s.trim_matches(py_isspace)
}

/// str.split() with no argument
fn py_split(s: &str) -> Vec<&str> {
    s.split(py_isspace).filter(|x| !x.is_empty()).collect()
}

/// int(s), with Python's ValueError text (CPython formats the literal with %.200R: its repr cut to 200 characters)
fn py_int(s: &str) -> Result<i128> {
    py_int_value(s).ok_or_else(|| Error::Value(format!("invalid literal for int() with base 10: {}", py_repr(s).chars().take(200).collect::<String>())))
}

/// line.split()[1]
fn second(line: &str) -> Result<&str> {
    py_split(line).get(1).copied().ok_or_else(|| Error::Index("list index out of range".to_string()))
}

/// mem_total (Linux): MemTotal of /proc/meminfo in bytes; None when the file cannot be read. A malformed MemTotal line raises, as in Python.
pub fn mem_total(r: &Root) -> Result<Option<i128>> {
    let Some(lines) = r.lines("/proc/meminfo") else { return Ok(None) };
    for line in lines {
        if line.starts_with("MemTotal:") {
            return Ok(Some(py_int(second(&line)?)?.saturating_mul(1024)));
        }
    }
    Ok(None)
}

/// _mem_for_server (Linux): --ram (GB) when given, else the cgroup limit, else MemAvailable; None when none is known. An unreadable or
/// unparsable meminfo gives None; a MemAvailable line with no value raises IndexError, as in Python.
pub fn mem_for_server(r: &Root, ram_gb: Option<f64>) -> Result<Option<f64>> {
    if let Some(g) = ram_gb {
        return Ok(Some(g * 1e9));
    }
    if let Some(lim) = cgroup_mem_limit(r).filter(|l| *l != 0) {
        return Ok(Some(lim as f64));
    }
    let Some(lines) = r.lines("/proc/meminfo") else { return Ok(None) };
    for line in lines {
        if line.starts_with("MemAvailable") {
            return match py_int(second(&line)?) {
                Ok(v) => Ok(Some(v as f64 * 1024.0)),
                Err(Error::Value(_)) => Ok(None),
                Err(e) => Err(e),
            };
        }
    }
    Ok(None)
}

/// str.splitlines()
fn py_splitlines(s: &str) -> Vec<&str> {
    let is_break = |c: char| matches!(c, '\n' | '\r' | '\u{b}' | '\u{c}' | '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}');
    let mut out: Vec<&str> = s.split(is_break).collect();
    if s.ends_with(is_break) {
        out.pop();
    }
    if s.is_empty() {
        out.clear();
    }
    out
}

/// os.path.dirname (POSIX)
fn py_dirname(p: &str) -> &str {
    let head = &p[..p.rfind('/').map_or(0, |i| i + 1)];
    if !head.is_empty() && head.chars().any(|c| c != '/') { head.trim_end_matches('/') } else { head }
}

/// cgroup_mem_limit: the smallest memory limit of this process's cgroup and its parents (v2 memory.max and memory.high, v1
/// memory.limit_in_bytes), values of 2^60 and more counting as no limit; None when nothing limits it.
pub fn cgroup_mem_limit(r: &Root) -> Option<i128> {
    let text = r.text("/proc/self/cgroup")?;
    let mut best: Option<i128> = None;
    for line in py_splitlines(py_strip(&text)) {
        let parts: Vec<&str> = line.splitn(3, ':').collect();
        if parts.len() < 3 {
            continue;
        }
        let (hier, ctrl, rel) = (parts[0], parts[1], parts[2]);
        let (base, names): (&str, &[&str]) = if hier == "0" && ctrl.is_empty() {
            ("/sys/fs/cgroup", &["memory.max", "memory.high"])
        } else if ctrl.split(',').any(|c| c == "memory") {
            ("/sys/fs/cgroup/memory", &["memory.limit_in_bytes"])
        } else {
            continue;
        };
        let mut d = if rel.is_empty() { "/".to_string() } else { rel.to_string() };
        loop {
            for name in names {
                let rel_d = d.trim_start_matches('/');
                let p = if rel_d.is_empty() { format!("{base}/{name}") } else if rel_d.ends_with('/') { format!("{base}/{rel_d}{name}") } else { format!("{base}/{rel_d}/{name}") };
                let v = r.text(&p).map(|t| py_strip(&t).to_string()).unwrap_or_default();
                if !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()) {
                    let n = py_int_value(&v).unwrap_or(i128::MAX);
                    if n < 1 << 60 {
                        best = Some(best.map_or(n, |b| b.min(n)));
                    }
                }
            }
            if d == "/" || d.is_empty() {
                break;
            }
            let up = py_dirname(d.trim_end_matches('/'));
            d = if up.is_empty() { "/".to_string() } else { up.to_string() };
        }
    }
    best
}

/// physical_cores (Linux): the distinct (physical id, core id) pairs of /proc/cpuinfo; else half of cpu_count (2 when unknown), at least 1, with
/// the launcher's one line saying so (the second value).
pub fn physical_cores(r: &Root, cpu_count: Option<usize>) -> (usize, Option<String>) {
    if let Some(lines) = r.lines("/proc/cpuinfo") {
        let mut seen = std::collections::HashSet::new();
        let mut pkg = "0".to_string();
        for line in &lines {
            let (k, v) = line.split_once(':').unwrap_or((line.as_str(), ""));
            match py_strip(k) {
                "physical id" => pkg = py_strip(v).to_string(),
                "core id" => {
                    seen.insert((pkg.clone(), py_strip(v).to_string()));
                }
                _ => {}
            }
        }
        if !seen.is_empty() {
            return (seen.len(), None);
        }
    }
    let logical = cpu_count.filter(|n| *n != 0).unwrap_or(2);
    let n = (logical / 2).max(1);
    (n, Some(format!("njae: the CPU's core count could not be read: assuming {n} physical cores (half of the {logical} logical CPUs; hyper-threading is the common case), so the thread count may be off (-t N in the server arguments sets it)")))
}

/// parse_cpus: "0-3,5" -> [0, 1, 2, 3, 5]; None where Python raises (each caller turns that into its own "unreadable" answer).
pub fn parse_cpus(text: &str) -> Option<Vec<u64>> {
    let mut out = Vec::new();
    for part in py_strip(text).split(',') {
        if part.contains('-') {
            let ab: Vec<&str> = part.split('-').collect();
            if ab.len() != 2 {
                return None;
            }
            let (a, b) = (py_int_value(ab[0])?, py_int_value(ab[1])?);
            if b >= a {
                if b - a > 1 << 24 {
                    return None;        // a range no sysfs file holds: Python would build it, here it is refused (see the crate notes)
                }
                out.extend((a..=b).map(|c| c as u64));
            }
        } else if !part.is_empty() {
            out.push(u64::try_from(py_int_value(part)?).ok()?);
        }
    }
    Some(out)
}

fn read_cpus(r: &Root, abs: &str) -> Option<Vec<u64>> {
    parse_cpus(&r.text(abs)?)
}

fn siblings(r: &Root, c: u64) -> Option<Vec<u64>> {
    read_cpus(r, &format!("/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list"))
}

/// hex(sum(1 << c for c in cpus)): a sum, so a CPU listed twice carries, as Python's ints do.
fn hex_sum(cpus: &[u64]) -> Option<String> {
    let top = cpus.iter().max().copied().unwrap_or(0);
    if top > 1 << 20 {
        return None;
    }
    let mut w = vec![0u64; (top / 64 + 2) as usize];
    for &c in cpus {
        let mut i = (c / 64) as usize;
        let mut add = 1u64 << (c % 64);
        loop {
            let (v, o) = w[i].overflowing_add(add);
            w[i] = v;
            if !o {
                break;
            }
            add = 1;
            i += 1;
        }
    }
    while w.len() > 1 && *w.last().unwrap() == 0 {
        w.pop();
    }
    let mut s = format!("{:x}", w.last().unwrap());
    for x in w.iter().rev().skip(1) {
        s.push_str(&format!("{x:016x}"));
    }
    Some(format!("0x{s}"))
}

pub fn has_cpu_atom(r: &Root) -> bool {
    r.readable("/sys/devices/cpu_atom/cpus")
}

pub fn has_cpu_core(r: &Root) -> bool {
    r.readable("/sys/devices/cpu_core/cpus")
}

/// Machine.cpu_atom_count: efficiency CPUs of a hybrid Intel CPU (0 when unreadable).
pub fn cpu_atom_count(r: &Root) -> usize {
    read_cpus(r, "/sys/devices/cpu_atom/cpus").map_or(0, |c| c.len())
}

/// The performance cores whose first hardware thread is themselves (Python: min(thread_siblings_list) == c), in cpu_core/cpus order.
fn primaries(r: &Root, cores: &[u64]) -> Option<Vec<u64>> {
    let mut out = Vec::new();
    for &c in cores {
        if *siblings(r, c)?.iter().min()? == c {
            out.push(c);
        }
    }
    Some(out)
}

/// Machine.perf_core_mask: hex mask of one hardware thread per performance core; None when unreadable.
pub fn perf_core_mask(r: &Root) -> Option<String> {
    let cores = read_cpus(r, "/sys/devices/cpu_core/cpus")?;
    hex_sum(&primaries(r, &cores)?)
}

/// Machine.dense_core_mask: (hex mask, thread count) of both threads of all performance cores but two; None when unreadable.
pub fn dense_core_mask(r: &Root) -> Option<(String, usize)> {
    let cores = read_cpus(r, "/sys/devices/cpu_core/cpus")?;
    let mut prim = primaries(r, &cores)?;
    prim.sort_unstable();
    let keep = prim.len().saturating_sub(2).max(1).min(prim.len());
    let mut cpus = std::collections::BTreeSet::new();
    for &c in &prim[..keep] {
        cpus.extend(siblings(r, c)?);
    }
    let cpus: Vec<u64> = cpus.into_iter().collect();
    Some((hex_sum(&cpus)?, cpus.len()))
}

pub fn root_path(p: &Path) -> Root {
    Root(p.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_text_rules() {
        assert_eq!(py_splitlines("a\nb\x0bc\u{2028}d\n"), vec!["a", "b", "c", "d"]);
        assert_eq!(py_splitlines(""), Vec::<&str>::new());
        assert_eq!(py_dirname("/a/b"), "/a");
        assert_eq!(py_dirname("/a"), "/");
        assert_eq!(py_dirname("a"), "");
        assert_eq!(py_dirname("//a"), "//");
        assert_eq!(parse_cpus(" 0-3,5,,7\n"), Some(vec![0, 1, 2, 3, 5, 7]));
        assert_eq!(parse_cpus("a-b"), None);
        assert_eq!(parse_cpus("3-1"), Some(vec![]));
        assert_eq!(hex_sum(&[0, 0]).as_deref(), Some("0x2"));
        assert_eq!(hex_sum(&[]).as_deref(), Some("0x0"));
        assert_eq!(hex_sum(&[64]).as_deref(), Some("0x10000000000000000"));
    }
}
