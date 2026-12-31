//! Machine probes, Linux and Windows. Linux: a port of the launcher's readers of /proc and /sys (bin/mcinc_sysinfo.py `mem_total` and `physical_cores`,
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
//! Also not ported yet: win_gpu_stats (its 30 s adapter cache, utilisation only after a first good collect, the card count of non-software adapters),
//! gpu_stats, amd_sysfs, win_memory_status / parse_memory_status. Not compared yet: the PDH values and statuses (only the instance names), values past
//! u64 (compared as floats), registry binary values over 16 bytes (saturate here; Python's int grows), lone UTF-16 surrogates (Python keeps them, Rust
//! replaces them). The Windows calls are declared here (extern "system") instead of with the windows-sys crate: the lock file is written by hand;
//! every declaration names its DLL.
//! Windows GPU: the DXGI adapters, the registry's adapter memory and driver versions and the PDH adapter counters are compared on a Windows runner
//! against Python's (budget and usage only present or not: they move, and usage is per process); the per-process PDH counters list other processes
//! there, so only their reading is run. Owed: Python's \d (eng_<digits>) takes other scripts' digits, LUID parts past 128 bits saturate, a registry
//! DriverDesc or DriverVersion that is a list or bytes (Python prints its str()) is skipped, the subkey test is ASCII digits (Python isdigit), and an
//! empty adapter dict (falsy in Python's merge_gpu) has no Rust form.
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
            let (a, b) = (u64::try_from(py_int_value(ab[0])?).ok()?, u64::try_from(py_int_value(ab[1])?).ok()?);
            if b >= a {
                if b - a > 1 << 24 {
                    return None;        // a range no sysfs file holds: Python would build it, here it is refused (see the crate notes)
                }
                out.extend(a..=b);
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

/// subprocess.run([prog, *args], capture_output=True, text=True, errors="replace", timeout=5): the same as run_capture with a 5 s limit; the reason comes back where Python raises
/// (the program cannot be started, or the time limit passed: the child is killed), so a caller can say it.
pub fn run_text(prog: &std::ffi::OsStr, args: &[&str]) -> std::result::Result<Captured, CaptureError> {
    run_capture(prog, args, None, &[], 5)
}

/// Lines the probes say about their own programs, each once per process (a probe runs at many stages).
fn say_probe_once(line: String) {
    static SAID: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    if let Ok(mut said) = SAID.lock() {
        if !said.contains(&line) {
            eprintln!("{line}");
            said.push(line);
        }
    }
}

/// The result of a probe run for a caller that has no list of lines: a time limit and a cut stream are said once (stderr), a program that is not there stays quiet (a machine
/// without it is normal); None when there is nothing to read.
fn probe_ok(tool: &str, unknown: &str, r: std::result::Result<Captured, CaptureError>) -> Option<Captured> {
    match r {
        Ok(c) => {
            if c.cut {
                say_probe_once(format!("njae: the output of {tool} was longer than {} MiB and was cut there", CAPTURE_MAX >> 20));
            }
            Some(c)
        }
        Err(CaptureError::NotStarted(_)) => None,
        Err(e) => {
            say_probe_once(e.line(tool, unknown));
            None
        }
    }
}

/// The most a probe keeps of each of the child's output streams; the rest is read and thrown away so the child never blocks on a full pipe.
pub const CAPTURE_MAX: u64 = 16 << 20;

/// How long the readers of the child's pipes are waited for after the child has ended or been killed.
const READER_GRACE: std::time::Duration = std::time::Duration::from_secs(1);

/// What a probe run gave: the return code, both streams (universal newlines), and `cut` when a stream was longer than CAPTURE_MAX and the rest was thrown away.
#[derive(Debug, Clone, PartialEq)]
pub struct Captured {
    pub rc: i64,
    pub out: String,
    pub err: String,
    pub cut: bool,
}

/// Why a probe run gave nothing: said by the caller, never turned into an empty answer without a line.
#[derive(Debug, Clone, PartialEq)]
pub enum CaptureError {
    /// The program could not be started: the OS error ("OS error N", or the kind when the system gave no number).
    NotStarted(String),
    /// The time limit (seconds) passed; the child and what it started were killed.
    TimedOut(u64),
    /// The child ended but something it started still held its pipes until the time limit; all of it was killed.
    PipesHeld(u64),
}

impl CaptureError {
    /// One line for the user: the tool and the limit, and what stays unknown.
    pub fn line(&self, tool: &str, unknown: &str) -> String {
        match self {
            CaptureError::NotStarted(why) => format!("njae: {tool} could not be started ({why}); {unknown}"),
            CaptureError::TimedOut(s) => format!("njae: {tool} did not answer in {s} s; {unknown}"),
            CaptureError::PipesHeld(s) => format!("njae: {tool} ended but a program it started kept its output open for {s} s and was stopped; {unknown}"),
        }
    }
}

/// On Windows the child runs in a job object that kills everything in it when the job is closed: the descendants of a timed-out child die with it.
#[cfg(windows)]
struct Job(isize);

#[cfg(windows)]
fn resume_process(child: &std::process::Child) {
    use std::os::windows::io::AsRawHandle;
    unsafe extern "system" {
        fn NtResumeProcess(process: *mut core::ffi::c_void) -> i32;
    }
    unsafe { NtResumeProcess(child.as_raw_handle().cast()) };
}

#[cfg(windows)]
impl Job {
    fn new(child: &std::process::Child) -> Option<Job> {
        use std::os::windows::io::AsRawHandle;
        #[repr(C)]
        struct Basic {
            per_process_user_time: i64,
            per_job_user_time: i64,
            limit_flags: u32,
            min_ws: usize,
            max_ws: usize,
            active_process_limit: u32,
            affinity: usize,
            priority_class: u32,
            scheduling_class: u32,
        }
        #[repr(C)]
        struct Extended {
            basic: Basic,
            io: [u64; 6],
            process_memory_limit: usize,
            job_memory_limit: usize,
            peak_process: usize,
            peak_job: usize,
        }
        unsafe extern "system" {
            fn CreateJobObjectW(attrs: *const core::ffi::c_void, name: *const u16) -> isize;
            fn SetInformationJobObject(job: isize, class: i32, info: *const core::ffi::c_void, len: u32) -> i32;
            fn AssignProcessToJobObject(job: isize, process: *mut core::ffi::c_void) -> i32;
            fn CloseHandle(h: isize) -> i32;
        }
        unsafe {
            let job = CreateJobObjectW(core::ptr::null(), core::ptr::null());
            if job == 0 {
                return None;
            }
            let mut info: Extended = core::mem::zeroed();
            info.basic.limit_flags = 0x2000; // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            let ok = SetInformationJobObject(job, 9, (&info as *const Extended).cast(), core::mem::size_of::<Extended>() as u32) != 0
                && AssignProcessToJobObject(job, child.as_raw_handle().cast()) != 0;
            if !ok {
                CloseHandle(job);
                return None;
            }
            Some(Job(job))
        }
    }
}

#[cfg(windows)]
impl Drop for Job {
    fn drop(&mut self) {
        unsafe extern "system" {
            fn CloseHandle(h: isize) -> i32;
        }
        unsafe { CloseHandle(self.0) };       // kills every process still in the job
    }
}

/// Kill the child and everything it started (its process group on Unix, its job on Windows), then reap the child. A descendant that leaves the group on its own
/// (setsid on Unix) is not reached; it cannot block the caller, which stops waiting for the pipe readers after READER_GRACE.
#[cfg(windows)]
fn kill_tree(child: &mut std::process::Child, job: Option<Job>) {
    drop(job);
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(not(windows))]
fn kill_tree(child: &mut std::process::Child) {
    unsafe extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    if let Ok(pid) = i32::try_from(child.id()) {
        unsafe { kill(-pid, 9) };       // SIGKILL to the whole group: a descendant that holds the pipes open cannot keep the readers alive
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// The same with a working folder, extra environment and a time limit in seconds. At most CAPTURE_MAX bytes of each stream are kept (`cut` says so). On a time limit,
/// or when a descendant still holds the pipes after the child ended, the child and what it started are killed (process group on Unix, job object on Windows) and the
/// reason is returned; the readers are waited for at most READER_GRACE after that, so the caller is never held by a pipe.
pub fn run_capture(prog: &std::ffi::OsStr, args: &[&str], cwd: Option<&Path>, env: &[(&str, &str)], timeout_s: u64) -> std::result::Result<Captured, CaptureError> {
    use std::io::Read;
    use std::process::{Command, Stdio};
    let mut cmd = Command::new(prog);
    cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped()).envs(env.iter().copied());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    if let Some(d) = cwd {
        cmd.current_dir(d);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0000_0004);          // CREATE_SUSPENDED: nothing the child starts can escape the job it is put into before it runs
    }
    let mut child = cmd.spawn().map_err(|e| CaptureError::NotStarted(e.raw_os_error().map_or_else(|| format!("{:?}", e.kind()), |n| format!("OS error {n}"))))?;
    #[cfg(windows)]
    let job = {
        let j = Job::new(&child);
        if j.is_none() {
            say_probe_once("njae: a probe program could not be put into a job, so child processes may outlive the time limit".to_string());
        }
        resume_process(&child);
        j
    };
    let (Some(mut out), Some(mut err)) = (child.stdout.take(), child.stderr.take()) else {
        // the child is running (it was resumed): it is stopped with what it started, never left behind
        #[cfg(windows)]
        kill_tree(&mut child, job);
        #[cfg(not(windows))]
        kill_tree(&mut child);
        return Err(CaptureError::NotStarted("no output pipe".to_string()));
    };
    let (otx, orx) = std::sync::mpsc::channel();
    let (etx, erx) = std::sync::mpsc::channel();
    fn drain(mut r: impl Read, tx: std::sync::mpsc::Sender<(Vec<u8>, bool)>) {
        let mut b = Vec::new();
        let _ = (&mut r).take(CAPTURE_MAX).read_to_end(&mut b);
        let cut = std::io::copy(&mut r, &mut std::io::sink()).is_ok_and(|n| n > 0);
        let _ = tx.send((b, cut));
    }
    std::thread::spawn(move || drain(&mut out, otx));
    std::thread::spawn(move || drain(&mut err, etx));
    let start = std::time::Instant::now();
    let limit = std::time::Duration::from_secs(timeout_s);
    #[cfg(windows)]
    let mut job = job;
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) if start.elapsed() < limit => std::thread::sleep(std::time::Duration::from_millis(10)),
            _ => {
                #[cfg(windows)]
                kill_tree(&mut child, job.take());
                #[cfg(not(windows))]
                kill_tree(&mut child);
                return Err(CaptureError::TimedOut(timeout_s));
            }
        }
    };
    // Python's communicate(timeout) also waits for the pipes to close (a grandchild may hold them): the same limit covers that wait
    let left = limit.saturating_sub(start.elapsed());
    let (Ok((b, cut_o)), Ok((e, cut_e))) = (orx.recv_timeout(left.max(READER_GRACE)), erx.recv_timeout(left.max(READER_GRACE))) else {
        #[cfg(windows)]
        kill_tree(&mut child, job.take());
        #[cfg(not(windows))]
        kill_tree(&mut child);
        return Err(CaptureError::PipesHeld(timeout_s));
    };
    #[cfg(windows)]
    drop(job);
    #[cfg(unix)]
    let rc = { use std::os::unix::process::ExitStatusExt; status.code().map_or_else(|| -i64::from(status.signal().unwrap_or(1)), i64::from) };
    #[cfg(not(unix))]
    let rc = status.code().map_or(1, |c| i64::from(c as u32));       // Windows: Python's returncode is the unsigned exit code
    let text = |b: &[u8]| String::from_utf8_lossy(b).replace("\r\n", "\n").replace('\r', "\n");
    Ok(Captured { rc, out: text(&b), err: text(&e), cut: cut_o || cut_e })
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
    let c = probe_ok("nvidia-smi", "the GPU memory is unknown", run_text(smi, &["--query-gpu=memory.total,memory.free,memory.used,name,driver_version", "--format=csv,noheader,nounits"]))?;
    let rows = smi_parse(c.rc, &c.out)?;
    *SMI.lock().unwrap_or_else(|e| e.into_inner()) = Some((smi.to_os_string(), std::time::Instant::now(), rows.clone()));
    Some(rows)
}

/// nvidia_total_free_bytes: (total, free, how) bytes of the first NVIDIA GPU; how is "memory.free" or "total minus used" (the old-nvidia-smi fallback).
pub fn nvidia_total_free_bytes(smi: &std::ffi::OsStr) -> Option<(f64, f64, &'static str)> {
    if let Some(rows) = smi_rows(smi) {
        return Some((rows[0].total * 1048576.0, rows[0].free * 1048576.0, "memory.free"));
    }
    for (fields, how) in [("memory.total,memory.free", "memory.free"), ("memory.total,memory.used", "total minus used")] {
        let Some(c) = probe_ok("nvidia-smi", "the GPU memory is unknown", run_text(smi, &[&format!("--query-gpu={fields}"), "--format=csv,noheader,nounits"])) else { continue };
        let Some(first) = py_splitlines(py_strip(&c.out)).first().copied() else { continue };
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

/// dedicated_for: dedicated VRAM of the adapter `name` from win_dedicated_vram()'s {registry name: bytes}, as bin/mcinc_sysinfo.py: the exact name, then
/// the same name after dropping trademark signs and extra blanks (the largest), then a name whose words are a run of the other's (at least 8 letters), whose left-over
/// words outside parentheses are only Graphics, Series or a vendor word (AMD, NVIDIA, Intel, Qualcomm, Apple, Microsoft, GeForce; the largest); laptop words only when both names are laptop parts and those give one figure; any other left-over word, or a
/// name inside the other by letters only, is another card. -1 = not found. (Python also says one line when only another card or unequal laptop entries
/// matched; the line is the launcher's, not this reader's.)
pub fn dedicated_for(name: &str, ded: &[(String, i128)]) -> i128 {
    if let Some((_, v)) = ded.iter().find(|(k, _)| k == name) {
        return *v;
    }
    let n = ded_norm(name);
    if let Some(v) = ded.iter().filter(|(k, _)| ded_norm(k) == n).map(|(_, v)| *v).max() {
        return v;
    }
    let (mut same, mut laptop) = (Vec::new(), Vec::new());
    for (k, v) in ded {
        let nk = ded_norm(k);
        if nk.chars().count() < 8 || n.chars().count() < 8 {
            continue;
        }
        // inside by letters only (a model letter glued on), or by words: Python's within(), then the left-over words
        let lap = ["laptop", "mobile", "max-q"];
        let short = if within(&n, &nk).is_some() { &n } else { &nk }; // the name with fewer words: a laptop word left over counts only when this one is a laptop part
        let Some(rest) = within(&n, &nk).or_else(|| within(&nk, &n)) else { continue };
        let words = drop_parens(&rest.join(" "));
        let words = py_split(&words);
        let same_w = |w: &&str| ["graphics", "series", "gpu", "amd", "nvidia", "intel", "qualcomm", "apple", "microsoft", "geforce"].contains(w);
        if words.iter().all(same_w) {
            same.push(*v);
        } else if py_split(short).iter().any(|w| lap.contains(w)) && words.iter().all(|w| same_w(w) || lap.contains(w)) {
            laptop.push(*v);
        } // any other word (Ti, XT, Ada, Generation, Blackwell, a size) names another card: never this adapter's figure
    }
    if let Some(v) = same.iter().max() {
        return *v;
    }
    laptop.sort_unstable();
    laptop.dedup();
    if laptop.len() == 1 { laptop[0] } else { -1 }
}

/// The words of `short` as a run of the words of `long`: the words of `long` left around the first such run, or None.
fn within<'a>(short: &str, long: &'a str) -> Option<Vec<&'a str>> {
    let (s, w) = (py_split(short), py_split(long));
    (0..(w.len() + 1).saturating_sub(s.len())).find(|&i| w[i..i + s.len()] == s[..]).map(|i| [&w[..i], &w[i + s.len()..]].concat())
}

/// Python's re.sub(r"\([^)]*\)", " ", s): each "(" with a ")" after it, through the first such ")", becomes one blank.
fn drop_parens(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    while let Some(c) = rest.chars().next() {
        if c == '(' {
            if let Some(e) = rest[1..].find(')') {
                out.push(' ');
                rest = &rest[1 + e + 1..];
                continue;
            }
        }
        out.push(c);
        rest = &rest[c.len_utf8()..];
    }
    out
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
        let cap = match run_capture(std::ffi::OsStr::new(&prog), &["--list-devices"], Some(Path::new(&cwd)), &env, 60) {
            Ok(c) => c,
            Err(e) => {
                // a time limit is said once per program (the launcher's Python reader says the same line), never an empty list in silence; a program that cannot be started stays quiet:
                // the start refuses a missing llama-server on its own
                let tool = format!("{} --list-devices", py_basename(ls));
                let line = match e {
                    CaptureError::TimedOut(s) | CaptureError::PipesHeld(s) => CaptureError::TimedOut(s).line(&tool, "the GPU list is unknown"),
                    other => other.line(&format!("{prog} --list-devices"), "the GPU list is unknown"),      // found but not startable: the path and the OS error
                };
                if self.shown.insert(format!("capture:{ls}:{line}")) {
                    say.push(line);
                }
                return String::new();
            }
        };
        if cap.cut && self.shown.insert(format!("cut:{ls}")) {
            say.push(format!("njae: the output of {} --list-devices was longer than {} MiB and was cut there", py_basename(ls), CAPTURE_MAX >> 20));
        }
        let (rc, out, err) = (cap.rc, cap.out, cap.err);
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
        let Some(next) = off.checked_add(size) else { break };
        off = next;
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
    let pmask = cores.iter().filter(|(e, c)| *e == top && !c.is_empty()).map(|(_, c)| 1u128.checked_shl(c[0]).unwrap_or(0)).sum();      // CPUs are < 64 (one group's mask)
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

// ---- Windows GPU readings (bin/moe_cache_hw.py luid_key, parse_gpu_engine, parse_adapter_memory, pick_adapter, merge_gpu, dxgi_adapters, _WinCounters;
// planner/win_counters.py as_text, pdh_read; bin/mcinc_sysinfo.py win_dedicated_vram, win_driver_version). The parsers are pure and tested on every OS; DXGI,
// PDH and the registry are read only on Windows.

/// Python's repr() of bytes: b'...' (double quotes when only a single quote is inside), \\, \t, \n, \r and the quote escaped, other bytes outside
/// 32-126 as \xhh.
pub fn py_bytes_repr(b: &[u8]) -> String {
    let q = if b.contains(&b'\'') && !b.contains(&b'"') { '"' } else { '\'' };
    let mut o = format!("b{q}");
    for &c in b {
        match c {
            b'\\' => o.push_str("\\\\"),
            b'\t' => o.push_str("\\t"),
            b'\n' => o.push_str("\\n"),
            b'\r' => o.push_str("\\r"),
            _ if c as char == q => { o.push('\\'); o.push(q); }
            32..=126 => o.push(c as char),
            _ => o.push_str(&format!("\\x{c:02x}")),
        }
    }
    o.push(q);
    o
}

/// An adapter LUID as (high, low), as Python's luid_key gives it (u128 here: Python's ints have no limit; a LUID is two 32-bit parts).
pub type Luid = (u128, u128);

pub use mc_gguf::py_float_repr;

fn hex_run(s: &[u8], i: usize) -> usize {
    s[i..].iter().take_while(|b| b.is_ascii_hexdigit()).count()
}

/// luid_key: the first "luid_0x<hex>_0x<hex>" in an instance name, as (high, low); None when there is none.
pub fn luid_key(text: &str) -> Option<Luid> {
    let s = text.as_bytes();
    let mut from = 0;
    while let Some(p) = text[from..].find("luid_0x") {
        let i = from + p + 7;
        let a = hex_run(s, i);
        if a > 0 && s[i + a..].starts_with(b"_0x") {
            let j = i + a + 3;
            let b = hex_run(s, j);
            if b > 0 {
                let num = |t: &str| u128::from_str_radix(t, 16).unwrap_or(u128::MAX);            // past 128 bits Python's int keeps growing: owed
                return Some((num(&text[i..i + a]), num(&text[j..j + b])));
            }
        }
        from = from + p + 1;
    }
    None
}

fn py_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// The first "eng_<digits>_engtype_<word chars>" in an instance name: (engine index, engine type).
fn engine_of(name: &str) -> Option<(String, String)> {
    let mut from = 0;
    while let Some(p) = name[from..].find("eng_") {
        let i = from + p + 4;
        let rest = &name[i..];
        let d: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();           // Python's \d also takes other scripts' digits: owed
        if !d.is_empty() {
            if let Some(after) = rest[d.len()..].strip_prefix("_engtype_") {
                let w: String = after.chars().take_while(|c| py_word(*c)).collect();
                if !w.is_empty() {
                    return Some((d, w));
                }
            }
        }
        from = from + p + 1;
    }
    None
}

fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

fn add_in_order<K: PartialEq + Clone>(out: &mut Vec<(K, f64)>, k: &K, v: f64, f: impl Fn(Option<f64>, f64) -> f64) {
    match out.iter_mut().find(|(x, _)| x == k) {
        Some(e) => e.1 = f(Some(e.1), v),
        None => out.push((k.clone(), f(None, v))),
    }
}

/// parse_gpu_engine: [(LUID, percent)] in Python's dict order: per (adapter, engine, type) the processes' values added, per adapter the busiest engine, at most 100.
pub fn parse_gpu_engine(items: &[(Option<String>, Option<f64>)]) -> Vec<(Luid, f64)> {
    let mut per: Vec<((Luid, String, String), f64)> = Vec::new();
    for (name, val) in items {
        let name = name.as_deref().unwrap_or("");
        let (Some(k), Some((e, t)), Some(v)) = (luid_key(name), engine_of(name), val) else { continue };
        add_in_order(&mut per, &(k, e, t), *v, |old, v| old.unwrap_or(0.0) + v);
    }
    let mut out: Vec<(Luid, f64)> = Vec::new();
    for ((k, _, _), v) in per {
        add_in_order(&mut out, &k, v, |old, v| py_min(100.0, py_max(old.unwrap_or(0.0), v)));
    }
    out
}

/// parse_adapter_memory: [(LUID, bytes)] in Python's dict order, the instances of one adapter added.
pub fn parse_adapter_memory(items: &[(Option<String>, Option<f64>)]) -> Vec<(Luid, f64)> {
    let mut out = Vec::new();
    for (name, val) in items {
        if let (Some(k), Some(v)) = (luid_key(name.as_deref().unwrap_or("")), val) {
            add_in_order(&mut out, &k, *v, |old, v| old.unwrap_or(0.0) + v);
        }
    }
    out
}

/// One DXGI adapter as dxgi_adapters gives it (every field optional: Python's callers read them with .get).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Adapter {
    pub name: Option<String>,
    pub luid: Option<Luid>,
    pub dedicated: Option<i128>,
    pub shared: Option<i128>,
    pub budget: Option<i128>,
    pub usage: Option<i128>,
    pub software: bool,
}

/// pick_adapter: the adapter with the most dedicated memory, then the most shared, the first of equals; software adapters only when there is nothing else.
pub fn pick_adapter(adapters: &[Adapter]) -> Option<&Adapter> {
    let real: Vec<&Adapter> = adapters.iter().filter(|a| !a.software).collect();
    let pool: Vec<&Adapter> = if real.is_empty() { adapters.iter().collect() } else { real };
    let key = |a: &Adapter| (a.dedicated.unwrap_or(0), a.shared.unwrap_or(0));
    pool.into_iter().fold(None, |best: Option<&Adapter>, a| match best {
        Some(b) if key(a) <= key(b) => Some(b),
        _ => Some(a),
    })
}

/// merge_gpu's answer: the gpu_stats figures of one adapter (temp, power, power_limit, pcie_gen and pcie_width are always None on Windows).
#[derive(Debug, Clone, PartialEq)]
pub struct GpuStats {
    pub name: Option<String>,
    pub util: Option<f64>,
    pub mem_used: Option<Num>,
    pub mem_total: Option<i128>,
    pub cards: i128,
    pub mem_shared: Option<f64>,
    pub mem_budget: Option<i128>,
    pub mem_dedicated_total: Option<i128>,
}

/// merge_gpu: an adapter under 1 GiB of dedicated memory is integrated (its budget is the total, its shared use the use); DXGI's usage when PDH had nothing.
pub fn merge_gpu(adapter: Option<&Adapter>, util: Option<f64>, dedicated_used: Option<f64>, shared_used: Option<f64>, usage: Option<i128>, n_adapters: i128) -> Option<GpuStats> {
    let a = adapter?;
    let ded = a.dedicated.unwrap_or(0);
    let integrated = ded < 1 << 30;
    let budget = a.budget.filter(|b| *b != 0);
    let total = if integrated && budget.is_some() { budget } else if ded != 0 { Some(ded) } else { a.budget };
    let mut used = if integrated && shared_used.is_some() { shared_used.map(Num::Float) } else { dedicated_used.map(Num::Float) };
    if used.is_none() {
        used = usage.map(Num::Int);
    }
    Some(GpuStats { name: a.name.clone(), util, mem_used: used, mem_total: total, cards: n_adapters, mem_shared: shared_used, mem_budget: a.budget, mem_dedicated_total: (ded != 0).then_some(ded) })
}

/// win_counters.as_text: "<object>(<instance>)<rest>|<value>" joined with ";" (each wildcard replaced by an instance; instances or values that are None skipped).
pub fn as_text(results: &[(String, Vec<(Option<String>, Option<f64>)>)]) -> String {
    let mut out = Vec::new();
    for (path, items) in results {
        let (head, tail) = match path.rfind(')') {
            Some(i) => (&path[..i], &path[i + 1..]),
            None => ("", path.as_str()),
        };
        let obj = head.split('(').next().unwrap_or("");
        for (inst, v) in items {
            if let (Some(i), Some(v)) = (inst, v) {
                out.push(format!("{obj}({i}){tail}|{}", py_float_repr(*v)));
            }
        }
    }
    out.join(";")
}

pub const PROC_DEDICATED: &str = r"\GPU Process Memory(*)\Dedicated Usage";
pub const PROC_SHARED: &str = r"\GPU Process Memory(*)\Shared Usage";
pub const ADAPTER_DEDICATED: &str = r"\GPU Adapter Memory(*)\Dedicated Usage";

#[cfg(windows)]
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

#[cfg(windows)]
unsafe fn from_wide_ptr(p: *const u16) -> String {
    let mut n = 0;
    // SAFETY: p points to a NUL-terminated UTF-16 string, as the API gives it
    while unsafe { *p.add(n) } != 0 {
        n += 1;
    }
    String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(p, n) })
}

#[cfg(windows)]
fn from_wide(buf: &[u16]) -> String {
    let n = buf.iter().position(|c| *c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..n])
}

#[cfg(windows)]
mod winapi {
    use std::ffi::c_void;
    #[repr(C)]
    pub struct Guid {
        pub a: u32,
        pub b: u16,
        pub c: u16,
        pub d: [u8; 8],
    }
    #[repr(C)]
    pub struct AdapterDesc1 {
        pub description: [u16; 128],
        pub vendor_id: u32,
        pub device_id: u32,
        pub sub_sys_id: u32,
        pub revision: u32,
        pub dedicated_video_memory: usize,
        pub dedicated_system_memory: usize,
        pub shared_system_memory: usize,
        pub luid_low: u32,
        pub luid_high: i32,
        pub flags: u32,
    }
    #[repr(C)]
    #[derive(Default)]
    pub struct VideoMemoryInfo {
        pub budget: u64,
        pub current_usage: u64,
        pub available_for_reservation: u64,
        pub current_reservation: u64,
    }
    #[repr(C)]
    pub struct PdhItem {
        pub name: *const u16,
        pub status: u32,
        pub pad: u32,
        pub value: f64,
    }
    #[link(name = "dxgi")]
    unsafe extern "system" {
        pub fn CreateDXGIFactory1(riid: *const Guid, factory: *mut *mut c_void) -> i32;
    }
    #[link(name = "pdh")]
    unsafe extern "system" {
        pub fn PdhOpenQueryW(source: *const u16, user: usize, query: *mut isize) -> u32;
        pub fn PdhAddEnglishCounterW(query: isize, path: *const u16, user: usize, counter: *mut isize) -> u32;
        pub fn PdhCollectQueryData(query: isize) -> u32;
        pub fn PdhGetFormattedCounterArrayW(counter: isize, format: u32, size: *mut u32, count: *mut u32, items: *mut u8) -> u32;
        pub fn PdhCloseQuery(query: isize) -> u32;
    }
    #[link(name = "advapi32")]
    unsafe extern "system" {
        pub fn RegOpenKeyExW(key: isize, sub: *const u16, options: u32, sam: u32, out: *mut isize) -> i32;
        pub fn RegQueryInfoKeyW(key: isize, class: *mut u16, class_len: *mut u32, reserved: *mut u32, sub_keys: *mut u32, max_sub: *mut u32, max_class: *mut u32,
                                values: *mut u32, max_value_name: *mut u32, max_value: *mut u32, security: *mut u32, last_write: *mut u64) -> i32;
        pub fn RegEnumKeyExW(key: isize, index: u32, name: *mut u16, name_len: *mut u32, reserved: *mut u32, class: *mut u16, class_len: *mut u32, last_write: *mut u64) -> i32;
        pub fn RegQueryValueExW(key: isize, name: *const u16, reserved: *mut u32, kind: *mut u32, data: *mut u8, data_len: *mut u32) -> i32;
        pub fn RegCloseKey(key: isize) -> i32;
    }
}

#[cfg(windows)]
fn guid(t: &str) -> winapi::Guid {
    let h: String = t.chars().filter(|c| *c != '-').collect();
    let x = |a: usize, b: usize| u64::from_str_radix(&h[a..b], 16).unwrap();
    let mut d = [0u8; 8];
    for (i, v) in d.iter_mut().enumerate() {
        *v = x(16 + 2 * i, 18 + 2 * i) as u8;
    }
    winapi::Guid { a: x(0, 8) as u32, b: x(8, 12) as u16, c: x(12, 16) as u16, d }
}

/// A COM method: entry `index` of the object's vtable.
#[cfg(windows)]
unsafe fn com<F: Copy>(obj: *mut std::ffi::c_void, index: usize) -> F {
    // SAFETY: obj is a live COM object; its first word points to its vtable, which has more than `index` entries for the interfaces used here
    const { assert!(std::mem::size_of::<F>() == std::mem::size_of::<usize>()) };      // F is a function pointer
    unsafe {
        let vtbl = *(obj as *const *const usize);
        std::mem::transmute_copy(&*vtbl.add(index))
    }
}

/// dxgi_adapters: every DXGI adapter (at most 16) with its name, LUID, dedicated and shared memory, software flag, and the local budget and usage of
/// IDXGIAdapter3::QueryVideoMemoryInfo (None when that interface is missing). Whatever was read before a failure is kept.
#[cfg(windows)]
pub fn dxgi_adapters() -> Vec<Adapter> {
    use std::ffi::c_void;
    type Release = unsafe extern "system" fn(*mut c_void) -> u32;
    type EnumAdapters1 = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
    type GetDesc1 = unsafe extern "system" fn(*mut c_void, *mut winapi::AdapterDesc1) -> i32;
    type QueryInterface = unsafe extern "system" fn(*mut c_void, *const winapi::Guid, *mut *mut c_void) -> i32;
    type QueryVideoMemoryInfo = unsafe extern "system" fn(*mut c_void, u32, u32, *mut winapi::VideoMemoryInfo) -> i32;
    let mut out = Vec::new();
    let mut factory: *mut c_void = std::ptr::null_mut();
    // SAFETY: the IID of IDXGIFactory1 and an out pointer, as CreateDXGIFactory1 asks; every object is released once below
    unsafe {
        if winapi::CreateDXGIFactory1(&guid("770aae78-f26f-4dba-a829-253c83d1b387"), &mut factory) != 0 || factory.is_null() {
            return out;
        }
        for i in 0..16u32 {
            let mut ad: *mut c_void = std::ptr::null_mut();
            if com::<EnumAdapters1>(factory, 12)(factory, i, &mut ad) != 0 {
                break;
            }
            let mut d: winapi::AdapterDesc1 = std::mem::zeroed();
            if com::<GetDesc1>(ad, 10)(ad, &mut d) == 0 {
                let mut row = Adapter {
                    name: Some(from_wide(&d.description)),
                    luid: Some((d.luid_high as u32 as u128, d.luid_low as u128)),
                    dedicated: Some(d.dedicated_video_memory as i128),
                    shared: Some(d.shared_system_memory as i128),
                    budget: None,
                    usage: None,
                    software: d.flags & 2 != 0,
                };
                let mut ad3: *mut c_void = std::ptr::null_mut();
                if com::<QueryInterface>(ad, 0)(ad, &guid("645967a4-1392-4310-a798-8053ce3e93fd"), &mut ad3) == 0 {
                    let mut mi = winapi::VideoMemoryInfo::default();
                    if com::<QueryVideoMemoryInfo>(ad3, 14)(ad3, 0, 0, &mut mi) == 0 {
                        row.budget = Some(mi.budget as i128);
                        row.usage = Some(mi.current_usage as i128);
                    }
                    com::<Release>(ad3, 2)(ad3);
                }
                out.push(row);
            }
            com::<Release>(ad, 2)(ad);
        }
        com::<Release>(factory, 2)(factory);
    }
    out
}

/// _WinCounters: one PDH query over named wildcard counter paths (English names whatever the UI language); a path the machine lacks is just missing.
#[cfg(windows)]
pub struct WinCounters {
    query: isize,
    counters: Vec<(String, isize)>,
}

#[cfg(windows)]
impl WinCounters {
    pub fn new(paths: &[(&str, &str)]) -> Option<WinCounters> {
        let mut q = 0isize;
        // SAFETY: an out pointer for the query handle
        if unsafe { winapi::PdhOpenQueryW(std::ptr::null(), 0, &mut q) } != 0 {
            return None;
        }
        let mut counters = Vec::new();
        for (key, path) in paths {
            let mut c = 0isize;
            let w = wide(path);
            // SAFETY: a live query, a NUL-terminated path and an out pointer
            if unsafe { winapi::PdhAddEnglishCounterW(q, w.as_ptr(), 0, &mut c) } == 0 {
                counters.push((key.to_string(), c));
            }
        }
        let me = WinCounters { query: q, counters };
        me.collect();
        Some(me)
    }

    pub fn collect(&self) -> bool {
        // SAFETY: a live query
        unsafe { winapi::PdhCollectQueryData(self.query) == 0 }
    }

    /// [(instance, value)] of one counter: [] when it is missing or not readable yet; only values whose status is valid or new data.
    pub fn read(&self, key: &str) -> Vec<(String, f64)> {
        let Some(&(_, c)) = self.counters.iter().find(|(k, _)| k == key) else { return vec![] };
        let (mut size, mut count) = (0u32, 0u32);
        const PDH_FMT_DOUBLE: u32 = 0x200;
        // SAFETY: a size query (null buffer)
        let r = unsafe { winapi::PdhGetFormattedCounterArrayW(c, PDH_FMT_DOUBLE, &mut size, &mut count, std::ptr::null_mut()) };
        if r != 0x800007D2 || size == 0 {
            return vec![];
        }
        let mut buf = vec![0u64; (size as usize).div_ceil(8)];          // 8-byte aligned, for the items' doubles
        // SAFETY: the buffer holds `size` bytes, as asked for
        if unsafe { winapi::PdhGetFormattedCounterArrayW(c, PDH_FMT_DOUBLE, &mut size, &mut count, buf.as_mut_ptr() as *mut u8) } != 0 {
            return vec![];
        }
        let items = buf.as_ptr() as *const winapi::PdhItem;
        (0..count as usize)
            .filter_map(|i| {
                // SAFETY: PDH wrote `count` items at the start of the buffer, and their names inside it
                let it = unsafe { &*items.add(i) };
                (it.status <= 1 && !it.name.is_null()).then(|| (unsafe { from_wide_ptr(it.name) }, it.value))
            })
            .collect()
    }
}

#[cfg(windows)]
impl Drop for WinCounters {
    fn drop(&mut self) {
        // SAFETY: the query is closed once
        unsafe { winapi::PdhCloseQuery(self.query) };
    }
}

/// win_counters.pdh_read: [(path, [(instance, value)])], one query and one collection; None when PDH could not be opened.
#[cfg(windows)]
pub fn pdh_read(paths: &[&str]) -> Option<Vec<(String, Vec<(String, f64)>)>> {
    let keyed: Vec<(String, &str)> = paths.iter().enumerate().map(|(i, p)| (i.to_string(), *p)).collect();
    let c = WinCounters::new(&keyed.iter().map(|(k, p)| (k.as_str(), *p)).collect::<Vec<_>>())?;
    Some(keyed.iter().map(|(k, p)| (p.to_string(), c.read(k))).collect())
}

/// A registry value as winreg gives it.
#[cfg(windows)]
#[derive(Clone)]
enum RegVal {
    Str(String),
    Int(u64),
    Bytes(Vec<u8>),
    List(Vec<String>),
    NoneValue,
}

#[cfg(windows)]
fn reg_value(key: isize, name: &str) -> Option<RegVal> {
    let w = wide(name);
    let (mut kind, mut len) = (0u32, 0u32);
    // SAFETY: a size query
    if unsafe { winapi::RegQueryValueExW(key, w.as_ptr(), std::ptr::null_mut(), &mut kind, std::ptr::null_mut(), &mut len) } != 0 {
        return None;
    }
    let mut buf = vec![0u8; len as usize + 2];
    // SAFETY: the buffer holds len bytes
    if unsafe { winapi::RegQueryValueExW(key, w.as_ptr(), std::ptr::null_mut(), &mut kind, buf.as_mut_ptr(), &mut len) } != 0 {
        return None;
    }
    buf.truncate(len as usize);
    // as CPython's winreg converts them: a DWORD / QWORD from its bytes (0 when empty), a string to its first NUL, a multi-string as its list up to the
    // first empty item, any other kind (binary, big-endian DWORD, link, resource lists) as bytes, or None when it is empty
    let wide16 = |b: &[u8]| b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<_>>();
    let le = |b: &[u8], n: usize| { let mut a = [0u8; 8]; a[..b.len().min(n)].copy_from_slice(&b[..b.len().min(n)]); u64::from_le_bytes(a) };
    Some(match kind {
        1 | 2 => RegVal::Str(from_wide(&wide16(&buf))),
        4 => RegVal::Int(le(&buf, 4)),
        11 => RegVal::Int(le(&buf, 8)),
        7 => RegVal::List(wide16(&buf).split(|c| *c == 0).take_while(|s| !s.is_empty()).map(String::from_utf16_lossy).collect()),
        _ if buf.is_empty() => RegVal::NoneValue,
        _ => RegVal::Bytes(buf),
    })
}

/// The display adapters' registry keys (the numbered subkeys of the display class): f(key) for each, in index order; stops when f returns false.
#[cfg(windows)]
fn display_keys(mut f: impl FnMut(isize) -> bool) {
    const HKLM: isize = 0x80000002u32 as i32 as isize;
    const KEY_READ: u32 = 0x20019;
    let base = wide(r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}");
    let mut k = 0isize;
    // SAFETY: plain registry calls with out pointers; every opened key is closed
    unsafe {
        if winapi::RegOpenKeyExW(HKLM, base.as_ptr(), 0, KEY_READ, &mut k) != 0 {
            return;
        }
        let mut n = 0u32;
        let z = std::ptr::null_mut();
        if winapi::RegQueryInfoKeyW(k, z as _, z, z, &mut n, z, z, z, z, z, z, z as _) == 0 {
            for i in 0..n {
                let mut name = [0u16; 256];
                let mut len = name.len() as u32;
                if winapi::RegEnumKeyExW(k, i, name.as_mut_ptr(), &mut len, z, z as _, z, z as _) != 0 {
                    break;                                  // Python's EnumKey raises: the whole read stops there
                }
                let sub = from_wide(&name[..len as usize]);
                if sub.is_empty() || !sub.chars().all(|c| c.is_ascii_digit()) {
                    continue;
                }
                let mut d = 0isize;
                let w = wide(&sub);
                if winapi::RegOpenKeyExW(k, w.as_ptr(), 0, KEY_READ, &mut d) == 0 {
                    let go = f(d);
                    winapi::RegCloseKey(d);
                    if !go {
                        break;
                    }
                }
            }
        }
        winapi::RegCloseKey(k);
    }
}

#[cfg(windows)]
fn reg_text(v: RegVal) -> Option<String> {
    // str(value).strip() as Python's readers do: a list or bytes value gives its repr, an empty one "None"
    let s = match v {
        RegVal::Str(s) => s,
        RegVal::Int(i) => i.to_string(),
        RegVal::Bytes(b) => py_bytes_repr(&b),
        RegVal::List(l) => format!("[{}]", l.iter().map(|x| mc_gguf::py_repr(x)).collect::<Vec<_>>().join(", ")),
        RegVal::NoneValue => "None".to_string(),
    };
    Some(s.trim_matches(|c| mc_gguf::py_isspace(c)).to_string())
}

/// A value under HKEY_CURRENT_USER\\path as the registry readers see it: (str(value).strip(), the value as win_dedicated_vram takes a memory size:
/// an int, or bytes read little-endian; None where Python's bytes() raises). None when the key or the value is missing. For the readers' parity test.
#[cfg(windows)]
pub fn hkcu_value(path: &str, name: &str) -> Option<(String, Option<i128>)> {
    const HKCU: isize = 0x80000001u32 as i32 as isize;
    let w = wide(path);
    let mut k = 0isize;
    // SAFETY: a registry open with an out pointer; the key is closed below
    if unsafe { winapi::RegOpenKeyExW(HKCU, w.as_ptr(), 0, 0x20019, &mut k) } != 0 {
        return None;
    }
    let v = reg_value(k, name);
    // SAFETY: k was opened above
    unsafe { winapi::RegCloseKey(k) };
    let v = v?;
    let mem = match &v {
        RegVal::Int(i) => Some(*i as i128),
        RegVal::Bytes(b) => Some(b.iter().rev().fold(0i128, |acc, x| acc.saturating_mul(256).saturating_add(*x as i128))),
        RegVal::List(l) if l.is_empty() => Some(0),          // bytes([]) is b"": 0; a list of strings raises
        _ => None,
    };
    Some((reg_text(v)?, mem))
}

/// win_dedicated_vram: [(adapter name, dedicated VRAM bytes)] from the registry, in Python's dict order (a repeated name keeps its first place, last value).
#[cfg(windows)]
pub fn win_dedicated_vram() -> Vec<(String, i128)> {
    let mut out: Vec<(String, i128)> = Vec::new();
    display_keys(|d| {
        let Some(name) = reg_value(d, "DriverDesc").and_then(reg_text) else { return true };
        let mem = match reg_value(d, "HardwareInformation.qwMemorySize") {
            Some(RegVal::Int(i)) => i as i128,
            Some(RegVal::Bytes(b)) => b.iter().rev().fold(0i128, |acc, x| acc.saturating_mul(256).saturating_add(*x as i128)),
            Some(RegVal::List(l)) if l.is_empty() => 0,        // bytes([]) is b"" in Python: 0, and the read goes on
            Some(_) => return false,                       // bytes() of a str, a list or None raises a TypeError in Python: the read ends with what it has
            None => return true,
        };
        match out.iter_mut().find(|(n, _)| *n == name) {
            Some(e) => e.1 = mem,
            None => out.push((name, mem)),
        }
        true
    });
    out
}

/// win_driver_version: the DriverVersion of the display adapter whose DriverDesc is `name`; "" when not found.
#[cfg(windows)]
pub fn win_driver_version(name: &str) -> String {
    let mut found = String::new();
    display_keys(|d| {
        if reg_value(d, "DriverDesc").and_then(reg_text).as_deref() == Some(name) {
            if let Some(v) = reg_value(d, "DriverVersion").and_then(reg_text) {
                found = v;
                return false;
            }
        }
        true
    });
    found
}

pub fn root_path(p: &Path) -> Root {
    Root(p.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn run_capture_leaves_no_descendant_and_bounds_output() {
        let dir = std::env::temp_dir().join(format!("mc-probe-rc-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let pidf = dir.join("pid");
        // the child ends at once, a descendant keeps the pipes open: the pipe wait times out, the whole group is killed, no reader thread is left
        let script = format!("sleep 60 & echo $! > {}; echo hi", pidf.display());
        let t0 = std::time::Instant::now();
        assert_eq!(run_capture(std::ffi::OsStr::new("sh"), &["-c", &script], None, &[], 1), Err(CaptureError::PipesHeld(1)));
        assert!(t0.elapsed() < std::time::Duration::from_secs(10));
        let pid = std::fs::read_to_string(&pidf).unwrap().trim().to_string();
        let gone = (0..50).any(|_| {
            std::thread::sleep(std::time::Duration::from_millis(100));
            std::fs::read_to_string(format!("/proc/{pid}/stat")).map_or(true, |s| s.rsplit(") ").next().is_some_and(|r| r.starts_with('Z')))
        });
        assert!(gone, "the descendant (pid {pid}) is still running after the time limit");
        // an output past the limit is cut, not held whole, and the child is not left blocked on a full pipe
        let c = run_capture(std::ffi::OsStr::new("sh"), &["-c", "head -c 40000000 /dev/zero"], None, &[], 20).unwrap();
        assert_eq!(c.rc, 0);
        assert_eq!(c.out.len() as u64, CAPTURE_MAX);
        assert!(c.cut, "a stream cut at the limit says so");
        let c = run_capture(std::ffi::OsStr::new("sh"), &["-c", "echo hi"], None, &[], 20).unwrap();
        assert!(!c.cut && c.out == "hi\n");
        // a time limit is a reason, not an empty answer; a program that is not there is another reason
        assert_eq!(run_capture(std::ffi::OsStr::new("sleep"), &["30"], None, &[], 1), Err(CaptureError::TimedOut(1)));
        assert_eq!(run_capture(std::ffi::OsStr::new("/nonexistent/prog"), &[], None, &[], 1), Err(CaptureError::NotStarted("OS error 2".to_string())));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn capture_error_lines_name_the_tool_and_the_limit() {
        assert_eq!(CaptureError::TimedOut(60).line("llama-server --list-devices", "the GPU list is unknown"), "njae: llama-server --list-devices did not answer in 60 s; the GPU list is unknown");
        assert_eq!(CaptureError::NotStarted("OS error 2".to_string()).line("/x/ls --list-devices", "u"), "njae: /x/ls --list-devices could not be started (OS error 2); u");
        assert!(CaptureError::PipesHeld(5).line("x", "u").contains("kept its output open for 5 s"));
    }

    // a program the child started must die with it: its output file can be removed only when no process holds it open
    #[cfg(windows)]
    #[test]
    fn run_capture_kills_the_descendants_on_windows() {
        let dir = std::env::temp_dir().join(format!("mc-probe-job-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let held = dir.join("held.txt");
        // a batch file started first thing by the child: its ping is the grandchild and holds held.txt open (no quoting through cmd's command line)
        let bat = dir.join("held.cmd");
        std::fs::write(&bat, format!("@echo off\r\nping -n 40 127.0.0.1 > \"{}\"\r\n", held.display())).unwrap();
        let t0 = std::time::Instant::now();
        let r = run_capture(bat.as_os_str(), &[], None, &[], 1);
        assert!(matches!(r, Err(CaptureError::TimedOut(1)) | Err(CaptureError::PipesHeld(1))), "{r:?}");
        assert!(t0.elapsed() < std::time::Duration::from_secs(10));
        let gone = (0..60).any(|_| {
            std::thread::sleep(std::time::Duration::from_millis(100));
            std::fs::remove_file(&held).is_ok()
        });
        assert!(gone, "the program the child started still holds its output file after the time limit");
        let _ = std::fs::remove_dir_all(&dir);
    }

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
        // a range end past u64 is refused, like a single value past u64 (it was cast to a wrong u64 before)
        assert_eq!(parse_cpus("0-18446744073709551616"), None);
        assert_eq!(parse_cpus("18446744073709551616"), None);
        assert_eq!(parse_cpus("18446744073709551615-18446744073709551615"), Some(vec![u64::MAX]));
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
