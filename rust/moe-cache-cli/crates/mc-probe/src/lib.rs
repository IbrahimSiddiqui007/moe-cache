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
//! GPU memory (planner/gguf_plan.py): the same nvidia-smi queries and amdgpu sysfs files, parity-tested on a fake nvidia-smi and generated
//! /sys/class/drm trees. Owed there: float() of Unicode digits or spaces; invalid UTF-8 in nvidia-smi's output is replaced by the Rust rules
//! (the same as Python's for the usual cases); the time limit also covers the wait for the pipes to close (a grandchild holding them), as
//! Python's communicate does on Windows; on POSIX Python stops waiting for them once the limit has passed and the child is killed.
//! The device list (bin/mcinc_sysinfo.py, bin/mcinc_draftwrap.py): parity on the C1d corpus (contract/llama_texts) and a fake llama-server.
//! Owed there: \d and the case-insensitive names fold ASCII only (Python takes Unicode digits, and folds letters such as U+017F and U+212A); a MiB
//! figure past i128 saturates and one of 4300 digits or more raises ValueError in Python; \b and \w use Rust's alphanumeric class (it counts
//! combining marks and circled letters that Python's isalnum does not); `resolve_program` tests the x bits and a regular file where Python's
//! shutil.which asks os.access(X_OK) (noexec mounts, a file of another user, a FIFO), and uses the POSIX path rules on Windows too (the Windows port comes later);
//! dedicated_for lowers with Rust's to_lowercase.
//! Not shown by any test yet: the default path (the real "/" root, nvidia-smi and llama-server found on PATH by a bare name, a relative path made
//! absolute); nvidia-smi's output decoded with the locale encoding as Python does (Rust reads UTF-8); the --help and --version texts of the corpus
//! (stored, not compared). Not ported yet: mem_available_now, the CommitLimit probe, list_devices_env, hip_missing_hint, nvidia_reports and the Vulkan
//! cache cap.
//! Windows CPU and memory (bin/mcinc_sysinfo.py): the core-record parser and the masks are compared on every OS; the kernel32 readings on a
//! Windows runner against Python's a moment earlier (totals and cores equal; the free figures move, so they are only checked to be present).

use mc_gguf::{Error, Result, py_int_value, py_isspace, py_repr};
use std::path::{Path, PathBuf};

/// The folder the absolute /proc and /sys paths are read under ("/" on a real machine).
#[derive(Debug, Clone)]
pub struct Root(pub PathBuf);

impl Root {
    pub fn at(&self, abs: &str) -> PathBuf {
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

// ---- GPU memory: nvidia-smi, then the amdgpu sysfs (planner/gguf_plan.py smi_rows, nvidia_total_free_bytes, gpu_total_free_bytes, free_vram_bytes)

/// float(s): Python's literal rules (surrounding whitespace, a sign, underscores only between digits, inf / infinity / nan in any case); None where
/// Python raises ValueError.
pub fn py_float(s: &str) -> Option<f64> {
    let t = s.trim_matches(|c: char| py_isspace(c) && !('\u{1c}'..='\u{1f}').contains(&c));      // float() keeps U+001C-U+001F (and then refuses them)
    let b = t.as_bytes();
    for (i, &c) in b.iter().enumerate() {
        if c == b'_' && !(i > 0 && b[i - 1].is_ascii_digit() && b.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            return None;
        }
    }
    let t: String = t.chars().filter(|&c| c != '_').collect();
    let (neg, body) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, &t[..]),
    };
    let low = body.to_ascii_lowercase();
    let v = if low == "inf" || low == "infinity" {
        f64::INFINITY
    } else if low == "nan" {
        f64::NAN
    } else {
        let mut seen_digit = false;
        let mut it = body.bytes().peekable();
        while it.peek().is_some_and(u8::is_ascii_digit) { it.next(); seen_digit = true; }
        if it.peek() == Some(&b'.') {
            it.next();
            while it.peek().is_some_and(u8::is_ascii_digit) { it.next(); seen_digit = true; }
        }
        if !seen_digit {
            return None;
        }
        if matches!(it.peek(), Some(b'e' | b'E')) {
            it.next();
            if matches!(it.peek(), Some(b'+' | b'-')) { it.next(); }
            let mut exp = false;
            while it.peek().is_some_and(u8::is_ascii_digit) { it.next(); exp = true; }
            if !exp {
                return None;
            }
        }
        if it.next().is_some() {
            return None;
        }
        body.parse::<f64>().ok()?
    };
    Some(if neg { -v } else { v })
}

/// subprocess.run([prog, *args], capture_output=True, text=True, errors="replace", timeout=5): (returncode, stdout with universal newlines);
/// None where Python raises (the program cannot be started, or the time limit passed: the child is killed).
pub fn run_text(prog: &std::ffi::OsStr, args: &[&str]) -> Option<(i64, String)> {
    run_capture(prog, args, None, &[], 5).map(|(rc, out, _)| (rc, out))
}

/// The same with a working folder, extra environment and a time limit in seconds: (returncode, stdout, stderr), each with universal newlines.
pub fn run_capture(prog: &std::ffi::OsStr, args: &[&str], cwd: Option<&Path>, env: &[(&str, &str)], timeout_s: u64) -> Option<(i64, String, String)> {
    use std::io::Read;
    use std::process::{Command, Stdio};
    let mut cmd = Command::new(prog);
    cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped()).envs(env.iter().copied());
    if let Some(d) = cwd {
        cmd.current_dir(d);
    }
    let mut child = cmd.spawn().ok()?;
    let mut out = child.stdout.take()?;
    let mut err = child.stderr.take()?;
    let (otx, orx) = std::sync::mpsc::channel();
    let (etx, erx) = std::sync::mpsc::channel();
    std::thread::spawn(move || { let mut b = Vec::new(); let _ = out.read_to_end(&mut b); let _ = otx.send(b); });
    std::thread::spawn(move || { let mut b = Vec::new(); let _ = err.read_to_end(&mut b); let _ = etx.send(b); });
    let start = std::time::Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) if start.elapsed() < std::time::Duration::from_secs(timeout_s) => std::thread::sleep(std::time::Duration::from_millis(10)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    };
    // Python's communicate(timeout) also waits for the pipes to close (a grandchild may hold them): the same limit covers that wait
    let left = |_: ()| std::time::Duration::from_secs(timeout_s).saturating_sub(start.elapsed());
    let b = orx.recv_timeout(left(())).ok()?;
    let e = erx.recv_timeout(left(())).ok()?;
    #[cfg(unix)]
    let rc = { use std::os::unix::process::ExitStatusExt; status.code().map_or_else(|| -i64::from(status.signal().unwrap_or(1)), i64::from) };
    #[cfg(not(unix))]
    let rc = status.code().map_or(1, |c| i64::from(c as u32));       // Windows: Python's returncode is the unsigned exit code
    let text = |b: &[u8]| String::from_utf8_lossy(b).replace("\r\n", "\n").replace('\r', "\n");
    Some((rc, text(&b), text(&e)))
}

/// One GPU row of nvidia-smi's shared query (MiB, as nvidia-smi gives them).
#[derive(Debug, Clone, PartialEq)]
pub struct SmiRow {
    pub total: f64,
    pub free: f64,
    pub used: f64,
    pub name: String,
    pub driver: String,
}

pub const SMI_TTL_S: f64 = 2.0;
static SMI: std::sync::Mutex<Option<(std::ffi::OsString, std::time::Instant, Vec<SmiRow>)>> = std::sync::Mutex::new(None);      // one reading, of one program (Python: one global)

/// smi_forget: the next smi_rows runs nvidia-smi again.
pub fn smi_forget() {
    *SMI.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

fn smi_parse(rc: i64, out: &str) -> Option<Vec<SmiRow>> {
    let mut rows = Vec::new();
    for line in py_splitlines(py_strip(out)) {
        let f: Vec<&str> = line.splitn(4, ',').map(py_strip).collect();
        if f.len() != 4 {
            return None;
        }
        let (name, driver) = match f[3].rfind(',') { Some(i) => (&f[3][..i], &f[3][i + 1..]), None => ("", f[3]) };
        rows.push(SmiRow { total: py_float(f[0])?, free: py_float(f[1])?, used: py_float(f[2])?, name: py_strip(name).to_string(), driver: py_strip(driver).to_string() });
    }
    if rc != 0 || rows.is_empty() { None } else { Some(rows) }
}

/// smi_rows: one nvidia-smi query for memory total / free / used, name and driver, shared for SMI_TTL_S seconds; None when it is missing or does not answer.
pub fn smi_rows(smi: &std::ffi::OsStr) -> Option<Vec<SmiRow>> {
    if let Some((prog, t0, rows)) = SMI.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        if prog == smi && t0.elapsed().as_secs_f64() < SMI_TTL_S {
            return Some(rows.clone());
        }
    }
    let (rc, out) = run_text(smi, &["--query-gpu=memory.total,memory.free,memory.used,name,driver_version", "--format=csv,noheader,nounits"])?;
    let rows = smi_parse(rc, &out)?;
    *SMI.lock().unwrap_or_else(|e| e.into_inner()) = Some((smi.to_os_string(), std::time::Instant::now(), rows.clone()));
    Some(rows)
}

/// nvidia_total_free_bytes: (total, free, how) bytes of the first NVIDIA GPU; how is "memory.free" or "total minus used" (the old-nvidia-smi fallback).
pub fn nvidia_total_free_bytes(smi: &std::ffi::OsStr) -> Option<(f64, f64, &'static str)> {
    if let Some(rows) = smi_rows(smi) {
        return Some((rows[0].total * 1048576.0, rows[0].free * 1048576.0, "memory.free"));
    }
    for (fields, how) in [("memory.total,memory.free", "memory.free"), ("memory.total,memory.used", "total minus used")] {
        let Some((_, out)) = run_text(smi, &[&format!("--query-gpu={fields}"), "--format=csv,noheader,nounits"]) else { continue };
        let Some(first) = py_splitlines(py_strip(&out)).first().copied() else { continue };
        let row: Vec<&str> = first.split(',').collect();
        let (Some(tot), Some(b)) = (py_float(row[0]), row.get(1).and_then(|x| py_float(x))) else { continue };
        let free = if how == "memory.free" { b } else { tot - b };
        return Some((tot * 1048576.0, free * 1048576.0, how));
    }
    None
}

/// The AMD card (vendor 0x1002) with the most dedicated VRAM, at least 1 GiB: (mem_info_vram_total, total - mem_info_vram_used), in the order Python's
/// glob of /sys/class/drm/card[0-9]*/device lists them (the directory's own order; a tie keeps the first).
pub fn amd_best(r: &Root) -> Option<(i128, i128)> {
    let mut best: Option<(i128, i128)> = None;
    for e in std::fs::read_dir(r.at("/sys/class/drm")).ok()?.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if !(name.starts_with("card") && name.as_bytes().get(4).is_some_and(u8::is_ascii_digit)) {
            continue;
        }
        let d = format!("/sys/class/drm/{name}/device");
        if std::fs::symlink_metadata(r.at(&d)).is_err() {
            continue;
        }
        let Some(v) = r.text(&format!("{d}/vendor")) else { continue };
        if py_strip(&v) != "0x1002" {
            continue;
        }
        let (Some(tot), Some(used)) = (r.text(&format!("{d}/mem_info_vram_total")).and_then(|x| py_int_value(&x)),
                                       r.text(&format!("{d}/mem_info_vram_used")).and_then(|x| py_int_value(&x))) else { continue };
        if tot >= 1 << 30 && best.map_or(true, |b| tot > b.0) {
            best = Some((tot, tot - used));
        }
    }
    best
}

/// Where the last GPU memory figure came from: "nvidia-smi-free" (memory.free), "nvidia-smi" (total - used), "amd-sysfs", or None.
pub type FreeSource = Option<&'static str>;

/// A figure in bytes as Python returns it: an int (the AMD free figure of free_vram_bytes) or a float.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Num {
    Int(i128),
    Float(f64),
}

fn nv_source(how: &str) -> &'static str {
    if how == "memory.free" { "nvidia-smi-free" } else { "nvidia-smi" }
}

/// gpu_total_free_bytes: (total, free) bytes of the GPU the planner uses (NVIDIA first, else the biggest AMD card), and its source.
pub fn gpu_total_free_bytes(r: &Root, smi: &std::ffi::OsStr) -> (Option<(f64, f64)>, FreeSource) {
    if let Some((t, f, how)) = nvidia_total_free_bytes(smi) {
        return (Some((t, f)), Some(nv_source(how)));
    }
    match amd_best(r) {
        Some((t, f)) => (Some((t as f64, f as f64)), Some("amd-sysfs")),
        None => (None, None),
    }
}

/// free_vram_bytes: free bytes of that GPU (a float from nvidia-smi, an int from the sysfs), and its source.
pub fn free_vram_bytes(r: &Root, smi: &std::ffi::OsStr) -> (Option<Num>, FreeSource) {
    if let Some((_, f, how)) = nvidia_total_free_bytes(smi) {
        return (Some(Num::Float(f)), Some(nv_source(how)));
    }
    match amd_best(r) {
        Some((_, f)) => (Some(Num::Int(f)), Some("amd-sysfs")),
        None => (None, None),
    }
}

// ---- The device list of llama-server (bin/mcinc_sysinfo.py pick_gpu_full, pick_gpu, cpu_only_decision, dedicated_for, list_devices_crash_note,
// sycl_sysman_env, list_devices; bin/mcinc_draftwrap.py is_igpu_name). The regular expressions are matched by hand, with Python's rules for them
// (^ and $ per line, \s as str.isspace, . not matching \n, the lazy and greedy choices); case-insensitive parts fold ASCII letters only.

const BACKENDS: [&str; 6] = ["CUDA", "Vulkan", "ROCm", "HIP", "SYCL", "Metal"];

fn line_starts(s: &str) -> Vec<usize> {
    std::iter::once(0).chain(s.match_indices('\n').map(|(i, _)| i + 1)).filter(|&i| i < s.len() || i == 0).collect()
}

fn line_end(s: &str, i: usize) -> usize {
    s[i..].find('\n').map_or(s.len(), |k| i + k)
}

fn spaces_at(s: &str, i: usize) -> usize {
    s[i..].chars().take_while(|&c| py_isspace(c)).map(char::len_utf8).sum()
}

fn digits_at(s: &str, i: usize) -> usize {
    s[i..].bytes().take_while(u8::is_ascii_digit).count()
}

/// `^\s+((?:CUDA|Vulkan|ROCm|HIP|SYCL|Metal)\d*): ` at line start i: (device, where the text after ": " starts).
fn device_head(s: &str, i: usize) -> Option<(&str, usize)> {
    let ws = spaces_at(s, i);
    if ws == 0 {
        return None;
    }
    let j = i + ws;
    let b = BACKENDS.iter().find(|b| s[j..].starts_with(**b))?;
    let k = j + b.len() + digits_at(s, j + b.len());
    s[k..].starts_with(": ").then(|| (&s[j..k], k + 2))
}

/// ` \((\d+) MiB, (\d+) MiB free\)` at p: (total, free, end).
fn mib_tail(s: &str, p: usize) -> Option<(&str, &str, usize)> {
    if !s[p..].starts_with(" (") {
        return None;
    }
    let a = p + 2;
    let n1 = digits_at(s, a);
    if n1 == 0 || !s[a + n1..].starts_with(" MiB, ") {
        return None;
    }
    let b = a + n1 + 6;
    let n2 = digits_at(s, b);
    if n2 == 0 || !s[b + n2..].starts_with(" MiB free)") {
        return None;
    }
    Some((&s[a..a + n1], &s[b..b + n2], b + n2 + 10))
}

/// re.findall of the device-row pattern: (device, name, total MiB, free MiB) as text.
fn device_rows(s: &str) -> Vec<(&str, &str, &str, &str)> {
    let mut out = Vec::new();
    let mut pos = 0;
    for i in line_starts(s) {
        if i < pos {
            continue;
        }
        let Some((dev, n0)) = device_head(s, i) else { continue };
        let end = line_end(s, n0);
        let mut e = n0;
        for c in s[n0..end].chars() {
            e += c.len_utf8();
            if let Some((tot, free, m_end)) = mib_tail(s, e) {
                out.push((dev, &s[n0..e], tot, free));
                pos = m_end;
                break;
            }
        }
    }
    out
}

fn big(t: &str) -> i128 {
    py_int_value(t).unwrap_or(i128::MAX)
}

/// pick_gpu_full: (device, name, free MiB, total MiB) of the GPU llama.cpp will use; None without a GPU. `ded` is win_dedicated_vram (empty off Windows).
pub fn pick_gpu_full(listing: &str, ded: &[(String, i128)]) -> Option<(String, String, i128, i128)> {
    let devs: Vec<_> = device_rows(listing).into_iter().filter(|d| big(d.3) <= big(d.2)).collect();
    if devs.is_empty() {
        for i in line_starts(listing) {
            if let Some((dev, n0)) = device_head(listing, i) {
                let end = line_end(listing, n0);
                if end > n0 {
                    return Some((dev.to_string(), py_strip(&listing[n0..end]).to_string(), 0, 0));
                }
            }
        }
        return None;
    }
    let key = |d: &(&str, &str, &str, &str)| (!is_igpu_name(py_strip(d.1)), dedicated_for(py_strip(d.1), ded), big(d.3));
    let mut best = devs[0];
    for d in &devs[1..] {
        if key(d) > key(&best) {
            best = *d;
        }
    }
    Some((best.0.to_string(), py_strip(best.1).to_string(), big(best.3), big(best.2)))
}

/// pick_gpu: (device, name, free MiB).
pub fn pick_gpu(listing: &str, ded: &[(String, i128)]) -> Option<(String, String, i128)> {
    pick_gpu_full(listing, ded).map(|g| (g.0, g.1, g.2))
}

/// Python re.I on an ASCII pattern at byte i: the end of the match. Besides ASCII case, Python folds i with U+0130 and U+0131, s with U+017F and
/// k with U+212A.
fn ci_end(s: &str, i: usize, pat: &str) -> Option<usize> {
    if !s.is_char_boundary(i) {
        return None;
    }
    let mut it = s[i..].char_indices();
    for p in pat.chars() {
        let (_, c) = it.next()?;
        let lp = p.to_ascii_lowercase();
        let ok = c.to_ascii_lowercase() == lp && c.is_ascii()
            || (lp == 'i' && matches!(c, '\u{130}' | '\u{131}'))
            || (lp == 's' && c == '\u{17f}')
            || (lp == 'k' && c == '\u{212a}');
        if !ok {
            return None;
        }
    }
    Some(it.next().map_or(s.len(), |(k, _)| i + k))
}

fn ci_finds<'a>(s: &'a str, pat: &'a str) -> impl Iterator<Item = (usize, usize)> + 'a {
    s.char_indices().filter_map(move |(i, _)| ci_end(s, i, pat).map(|e| (i, e)))
}

/// IGPU_NAME_RE.search
fn igpu_re(n: &str) -> bool {
    for (_, a) in ci_finds(n, "radeon") {
        if ci_end(n, a, " graphics").is_some() || ci_end(n, a, "(tm)").and_then(|b| ci_end(n, b, " graphics")).is_some() {
            return true;
        }
        let w = spaces_at(n, a);
        if w > 0 {
            let d = a + w;
            if digits_at(n, d) >= 3 && ci_end(n, d + 3, "m").is_some() {
                return true;
            }
            if let Some(e) = ci_end(n, d, "80") {
                if matches!(n.as_bytes().get(e), Some(b'5' | b'6')) && ci_end(n, e + 1, "0s").is_some() {
                    return true;
                }
            }
        }
    }
    if ci_finds(n, "uhd graphics").next().is_some() || ci_finds(n, "iris").next().is_some() || ci_finds(n, "intel(r) graphics").next().is_some() {
        return true;
    }
    ci_finds(n, "graphics").any(|(_, e)| {
        let rest = &n[e..];
        let body = rest.strip_suffix('\n').unwrap_or(rest);
        body.is_empty() || (body.starts_with(" (") && body.ends_with(')') && body.len() >= 3 && !body.contains('\n'))
    })
}

/// ARC_NAME_RE.search: `\bArc(?:\(TM\))?\s+(?:Pro\s+)?[AB]\d{2,3}`
fn arc_re(n: &str) -> bool {
    let word = |c: char| c.is_alphanumeric() || c == '_';
    let model = |m: usize| ci_end(n, m, "a").or_else(|| ci_end(n, m, "b")).is_some_and(|e| digits_at(n, e) >= 2);
    ci_finds(n, "arc").any(|(p, e)| {
        if n[..p].chars().next_back().is_some_and(word) {
            return false;
        }
        let mut starts = vec![e];
        if let Some(t) = ci_end(n, e, "(tm)") {
            starts.push(t);
        }
        starts.into_iter().any(|a| {
            let w = spaces_at(n, a);
            if w == 0 {
                return false;
            }
            let b = a + w;
            if model(b) {
                return true;
            }
            let Some(pe) = ci_end(n, b, "pro") else { return false };
            let w2 = spaces_at(n, pe);
            w2 > 0 && model(pe + w2)
        })
    })
}

/// is_igpu_name: an integrated GPU by its name (a discrete Intel Arc with a model number is a card).
pub fn is_igpu_name(name: &str) -> bool {
    !arc_re(name) && igpu_re(name)
}

fn ded_norm(t: &str) -> String {
    let mut s = String::new();
    let mut i = 0;
    while i < t.len() {
        if let Some(e) = ["(r)", "(tm)", "(c)"].iter().find_map(|k| ci_end(t, i, k)) {
            i = e;
            continue;
        }
        let c = t[i..].chars().next().unwrap();
        i += c.len_utf8();
        if !matches!(c, '\u{ae}' | '\u{2122}' | '\u{a9}') {
            s.push(c);
        }
    }
    py_split(&s).join(" ").to_lowercase()
}

/// dedicated_for: dedicated VRAM of the adapter `name` from win_dedicated_vram()'s {registry name: bytes} (exact name first, then a name contained in
/// the other after dropping trademark signs and extra blanks, at least 8 letters, the largest match); -1 = not found.
pub fn dedicated_for(name: &str, ded: &[(String, i128)]) -> i128 {
    if let Some((_, v)) = ded.iter().find(|(k, _)| k == name) {
        return *v;
    }
    let n = ded_norm(name);
    ded.iter()
        .filter(|(k, _)| {
            let nk = ded_norm(k);
            nk.chars().count() >= 8 && n.chars().count() >= 8 && (n.contains(&nk) || nk.contains(&n))
        })
        .map(|(_, v)| *v)
        .max()
        .unwrap_or(-1)
}

/// cpu_only_decision: (cpu_only, why).
pub fn cpu_only_decision(forced: bool, extra: &[&str], listing: &str, vram_given: bool) -> (bool, Option<&'static str>) {
    if extra.iter().any(|x| *x == "--device" || *x == "-dev" || x.starts_with("--device=")) {
        return (false, None);
    }
    if forced {
        return (true, Some("--cpu-only"));
    }
    if vram_given || listing.is_empty() || !listing.contains("Available devices") {
        return (false, None);
    }
    if pick_gpu(listing, &[]).is_none() {
        return (true, Some("llama-server lists no GPU device"));
    }
    (false, None)
}

/// The device-list header followed by a device row with a MiB figure (`^Available devices:[ \t]*\r?\n(?:[ \t]*\r?\n)*[ \t]+\S+: .*\d+ MiB`, re.M).
fn listed_devices(s: &str) -> bool {
    let tabs = |i: usize| s[i..].bytes().take_while(|b| *b == b' ' || *b == b'\t').count();
    let newline = |i: usize| -> Option<usize> {
        let j = i + tabs(i);
        let j = if s[j..].starts_with('\r') { j + 1 } else { j };
        s[j..].starts_with('\n').then_some(j + 1)
    };
    line_starts(s).into_iter().any(|i| {
        if !s[i..].starts_with("Available devices:") {
            return false;
        }
        let Some(mut j) = newline(i + 18) else { return false };
        while let Some(k) = newline(j) {
            j = k;
        }
        let t = tabs(j);
        if t == 0 {
            return false;
        }
        let a = j + t;
        let w = a + s[a..].chars().take_while(|&c| !py_isspace(c)).map(char::len_utf8).sum::<usize>();
        if !(w >= a + 2 && s[..w].ends_with(':') && s[w..].starts_with(' ')) {
            return false;
        }
        let rest = &s[w + 1..line_end(s, w)];
        rest.match_indices(" MiB").any(|(q, _)| q > 0 && rest.as_bytes()[q - 1].is_ascii_digit())
    })
}

/// os.path.basename (POSIX)
fn py_basename(p: &str) -> &str {
    &p[p.rfind('/').map_or(0, |i| i + 1)..]
}

/// list_devices_crash_note: the one line saying the device probe listed the devices and then crashed while exiting; None when it ended normally or listed none.
pub fn list_devices_crash_note(ls: &str, rc: i64, text: &str) -> Option<String> {
    let u = rc & 0xFFFF_FFFF;
    if u == 0xC000_013A {
        return None;
    }
    let crashed = [-11, -6, -7, -4, -8, 132, 134, 135, 136, 139].contains(&rc) || (u >= 0xC000_0000 && (rc > 0 || rc < -(1 << 20)));
    if !crashed || !listed_devices(text) {
        return None;
    }
    let code = if -64 < rc && rc < 0 { format!("signal {}", -rc) } else if u >= 0x8000_0000 { format!("exit code 0x{u:08X}") } else { format!("exit code {rc}") };
    Some(format!("njae: note: `{} --list-devices` listed the devices and then crashed while exiting ({code}). The list is complete and is used for the plan's device choice (the Linux GPU-memory fallback is stricter and ignores a list from a probe that did not exit with 0); the crash is after it, in the graphics driver or llama.cpp's shutdown (known with the NVIDIA Vulkan driver), not in this start. A crash report from your system for that probe is this one", py_basename(ls)))
}

/// os.path.abspath (POSIX)
fn py_abspath(p: &str) -> String {
    let full = if p.starts_with('/') {
        p.to_string()
    } else {
        let cwd = std::env::current_dir().map(|d| d.to_string_lossy().into_owned()).unwrap_or_default();
        if cwd.ends_with('/') { format!("{cwd}{p}") } else { format!("{cwd}/{p}") }
    };
    let mut parts: Vec<&str> = Vec::new();
    for c in full.split('/') {
        match c {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            c => parts.push(c),
        }
    }
    let lead = if full.starts_with("//") && !full.starts_with("///") { "//" } else { "/" };
    format!("{lead}{}", parts.join("/"))
}

/// sycl_sysman_env: [("ZES_ENABLE_SYSMAN", "1")] when llama-server uses a SYCL device (a SYCL row in `listing`, or the ggml-sycl library beside it); empty
/// when the user set the variable (`user_set`).
pub fn sycl_sysman_env(ls: &str, listing: Option<&str>, user_set: bool) -> Vec<(&'static str, &'static str)> {
    if user_set {
        return vec![];
    }
    if let Some(l) = listing {
        let row = line_starts(l).into_iter().any(|i| {
            let w = spaces_at(l, i);
            w > 0 && l[i + w..].starts_with("SYCL") && l[i + w + 4 + digits_at(l, i + w + 4)..].starts_with(':')
        });
        if row {
            return vec![("ZES_ENABLE_SYSMAN", "1")];
        }
    }
    let Ok(rd) = std::fs::read_dir(py_dirname(&py_abspath(ls))) else { return vec![] };
    let found = rd.flatten().any(|e| matches!(e.file_name().to_string_lossy().to_lowercase().as_str(), "libggml-sycl.so" | "ggml-sycl.dll"));
    if found { vec![("ZES_ENABLE_SYSMAN", "1")] } else { vec![] }
}

/// resolve_program: a name with a slash made absolute, a bare name looked up on PATH (an executable file); None when not found.
pub fn resolve_program(server: &str) -> Option<String> {
    if server.contains('/') {
        return Some(py_abspath(server));
    }
    let path = std::env::var("PATH").unwrap_or_else(|_| "/bin:/usr/bin".to_string());      // unset: os.confstr("CS_PATH") of glibc
    if path.is_empty() {
        return None;
    }
    path.split(':').map(|d| if d.is_empty() { server.to_string() } else if d.ends_with('/') { format!("{d}{server}") } else { format!("{d}/{server}") }).find(|p| {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        }
        #[cfg(not(unix))]
        {
            std::fs::metadata(p).is_ok_and(|m| m.is_file())
        }
    })
}

/// The memo and the facts of list_devices (Python's module dicts _LIST_DEVICES_CACHE, _LIST_DEVICES_STDOUT, _LIST_DEVICES_RC, _LIST_DEVICES_CRASH_SHOWN).
#[derive(Debug, Default)]
pub struct ListDevices {
    cache: std::collections::HashMap<String, (f64, String)>,
    pub stdout: std::collections::HashMap<String, (String, String)>,
    pub rc: std::collections::HashMap<String, i64>,
    shown: std::collections::HashSet<String>,
}

impl ListDevices {
    /// list_devices: the device-list text (stdout then stderr) of this llama-server, kept for `ttl` seconds; "" when it cannot run, or failed without
    /// listing its devices. A crash after a complete list keeps the list and says so once (the line is pushed to `say`).
    pub fn list(&mut self, ls: &str, ttl: f64, say: &mut Vec<String>) -> String {
        let zes_user_set = std::env::var_os("ZES_ENABLE_SYSMAN").is_some();
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
        if ttl <= 0.0 {
            smi_forget();
        }
        if let Some((t0, text)) = self.cache.get(ls) {
            if now - t0 < ttl {
                return text.clone();
            }
        }
        let resolved = resolve_program(ls);
        let prog = resolved.clone().unwrap_or_else(|| ls.to_string());
        let cwd = py_dirname(&resolved.unwrap_or_else(|| py_abspath(ls))).to_string();
        let env = sycl_sysman_env(ls, None, zes_user_set);
        let Some((rc, out, err)) = run_capture(std::ffi::OsStr::new(&prog), &["--list-devices"], Some(Path::new(&cwd)), &env, 60) else { return String::new() };
        let text = format!("{out}{err}");
        self.stdout.insert(ls.to_string(), (text.clone(), out));
        self.rc.insert(ls.to_string(), rc);
        let note = list_devices_crash_note(ls, rc, &text);
        if !text.is_empty() && rc != 0 && note.is_none() {
            return String::new();
        }
        if !text.is_empty() {
            self.cache.insert(ls.to_string(), (now, text.clone()));
            if let Some(n) = note {
                if self.shown.insert(ls.to_string()) {
                    say.push(n);
                }
            }
        }
        text
    }
}

// ---- Windows CPU and memory (bin/mcinc_sysinfo.py parse_core_records, hybrid_masks, win_cores, win_memory, win_commit; the Windows branch of
// physical_cores). The record parser and the masks are pure and tested on every OS; the kernel32 calls exist only on Windows.

/// parse_core_records: [(efficiency class, [logical CPUs])] of processor group 0 from a GetLogicalProcessorInformationEx(RelationProcessorCore)
/// buffer; every group seen goes into `groups`. Records of under 48 bytes end the walk, as in Python.
pub fn parse_core_records(buf: &[u8], groups: &mut std::collections::BTreeSet<u16>) -> Vec<(u8, Vec<u32>)> {
    let u32_at = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
    let mut cores = Vec::new();
    let mut off = 0usize;
    while off + 48 <= buf.len() {
        let (rel, size) = (u32_at(off), u32_at(off + 4) as usize);
        if size < 48 {
            break;
        }
        if rel == 0 {
            let eff = buf[off + 9];
            let mask = u64::from_le_bytes(buf[off + 32..off + 40].try_into().unwrap());
            let group = u16::from_le_bytes(buf[off + 40..off + 42].try_into().unwrap());
            groups.insert(group);
            if group == 0 {
                cores.push((eff, (0..64).filter(|i| mask >> i & 1 == 1).collect()));
            }
        }
        off += size;
    }
    cores
}

/// hybrid_masks: (performance-core mask with one thread per core, efficiency CPUs) when the cores have more than one efficiency class, else None.
/// Windows gives the performance cores the higher class. The mask is a sum, as Python's (a CPU named twice carries).
pub fn hybrid_masks(cores: &[(u8, Vec<u32>)]) -> Option<(u128, Vec<u32>)> {
    let classes: std::collections::BTreeSet<u8> = cores.iter().map(|c| c.0).collect();
    if classes.len() < 2 {
        return None;
    }
    let top = *classes.iter().next_back()?;
    let pmask = cores.iter().filter(|(e, c)| *e == top && !c.is_empty()).map(|(_, c)| 1u128 << c[0]).sum();
    let mut ecpus: Vec<u32> = cores.iter().filter(|(e, _)| *e != top).flat_map(|(_, c)| c.iter().copied()).collect();
    ecpus.sort_unstable();
    Some((pmask, ecpus))
}

pub const WIN_GROUPS_NOTE: &str = "more than 64 logical CPUs (several Windows processor groups): no core pinning (masks reach group 0 only)";

/// The Windows branch of physical_cores, given win_cores' answer, the number of processor groups it saw, and os.cpu_count(): (cores, the one line
/// it says when it falls back to half the logical CPUs).
pub fn physical_cores_windows(cores: &[(u8, Vec<u32>)], groups: usize, cpu_count: Option<usize>) -> (usize, Option<String>) {
    if !cores.is_empty() {
        return (cores.len(), None);
    }
    let logical = cpu_count.filter(|n| *n != 0).unwrap_or(2);
    let n = (logical / 2).max(1);
    if groups > 1 {
        return (n, Some(format!("njae: {WIN_GROUPS_NOTE}; the thread count assumes {n} physical cores (half of the {logical} logical CPUs), -t N in the server arguments sets it")));
    }
    (n, Some(format!("njae: the CPU's core count could not be read: assuming {n} physical cores (half of the {logical} logical CPUs; hyper-threading is the common case), so the thread count may be off (-t N in the server arguments sets it)")))
}

#[cfg(windows)]
mod kernel32 {
    #[repr(C)]
    #[derive(Default)]
    pub struct MemoryStatusEx {
        pub length: u32,
        pub memory_load: u32,
        pub total_phys: u64,
        pub avail_phys: u64,
        pub total_page_file: u64,
        pub avail_page_file: u64,
        pub total_virtual: u64,
        pub avail_virtual: u64,
        pub avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
        pub fn GetLogicalProcessorInformationEx(relationship: i32, buffer: *mut u8, returned_length: *mut u32) -> i32;
    }
}

#[cfg(windows)]
fn win_memstatus() -> Option<kernel32::MemoryStatusEx> {
    let mut m = kernel32::MemoryStatusEx { length: std::mem::size_of::<kernel32::MemoryStatusEx>() as u32, ..Default::default() };
    // SAFETY: m is a MEMORYSTATUSEX with dwLength set, as the call requires
    (unsafe { kernel32::GlobalMemoryStatusEx(&mut m) } != 0).then_some(m)
}

/// win_memory: (total, available) bytes (GlobalMemoryStatusEx); (None, None) on failure.
#[cfg(windows)]
pub fn win_memory() -> (Option<f64>, Option<f64>) {
    win_memstatus().map_or((None, None), |m| (Some(m.total_phys as f64), Some(m.avail_phys as f64)))
}

/// win_commit: (commit limit, commit still free) bytes (ullTotalPageFile, ullAvailPageFile); (None, None) on failure.
#[cfg(windows)]
pub fn win_commit() -> (Option<f64>, Option<f64>) {
    win_memstatus().map_or((None, None), |m| (Some(m.total_page_file as f64), Some(m.avail_page_file as f64)))
}

/// win_cores: (the cores of group 0, the number of processor groups seen); no cores when the call fails or there is more than one group.
#[cfg(windows)]
pub fn win_cores() -> (Vec<(u8, Vec<u32>)>, usize) {
    let mut n = 0u32;
    // SAFETY: a null buffer with length 0 asks for the size needed
    unsafe { kernel32::GetLogicalProcessorInformationEx(0, std::ptr::null_mut(), &mut n) };
    let mut buf = vec![0u8; n as usize];
    // SAFETY: buf holds n bytes, as the call was told
    if n == 0 || unsafe { kernel32::GetLogicalProcessorInformationEx(0, buf.as_mut_ptr(), &mut n) } == 0 {
        return (vec![], 1);
    }
    let mut groups = std::collections::BTreeSet::new();
    let cores = parse_core_records(&buf[..n as usize], &mut groups);
    let g = groups.len();
    (if g > 1 { vec![] } else { cores }, g)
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
        for (s, want) in [(" 1_0e2 ", Some(1000.0)), ("+5.", Some(5.0)), (".5", Some(0.5)), ("1E+2", Some(100.0)), ("-Infinity", Some(f64::NEG_INFINITY)),
                          ("1__0", None), ("_1", None), ("2_", None), ("1_.5", None), ("e5", None), ("1e", None), (".", None), ("", None), ("[N/A]", None), ("0x10", None)] {
            assert_eq!(py_float(s), want, "{s:?}");
        }
        assert!(py_float("-nan").is_some_and(f64::is_nan));
    }
}
