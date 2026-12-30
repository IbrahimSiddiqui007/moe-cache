//! The Rust launcher's live Windows readings as one JSON object on stdout, for a check on a real machine against the Python launcher's readers:
//! memory and commit (GlobalMemoryStatusEx), the cores (GetLogicalProcessorInformationEx), the DXGI adapters, the registry's adapter memory, the
//! driver version of each adapter name given as an argument, and the instance names of the PDH adapter memory counter.
//!   live.exe [adapter name ...]
//! Built and uploaded by the Windows CI job; elsewhere it prints an error and exits 2.

#[cfg(windows)]
fn main() {
    use mc_probe::*;
    use serde_json::{Value, json};
    let big = |u: u128| if let Ok(x) = u64::try_from(u) { json!(x) } else { json!(u as f64) };
    let opt = |x: Option<i128>| x.map_or(Value::Null, |v| if let Ok(u) = u64::try_from(v) { json!(u) } else { json!(v as f64) });
    let (cores, groups) = win_cores();
    let ads: Vec<Value> = dxgi_adapters()
        .iter()
        .map(|a| {
            json!({"name": a.name, "luid": a.luid.map(|(h, l)| json!([big(h), big(l)])), "dedicated": opt(a.dedicated), "shared": opt(a.shared),
                   "budget": opt(a.budget), "usage": opt(a.usage), "software": a.software})
        })
        .collect();
    let ded: serde_json::Map<String, Value> = win_dedicated_vram().into_iter().map(|(k, v)| (k, opt(Some(v)))).collect();
    let driver: serde_json::Map<String, Value> = std::env::args().skip(1).map(|n| { let v = win_driver_version(&n); (n, json!(v)) }).collect();
    let pdh = match pdh_read(&[ADAPTER_DEDICATED]) {
        Some(r) => {
            let mut names: Vec<String> = r.into_iter().flat_map(|(_, items)| items.into_iter().map(|(n, _)| n)).collect();
            names.sort();
            let mut m = serde_json::Map::new();
            m.insert(ADAPTER_DEDICATED.to_string(), json!(names));
            Value::Object(m)
        }
        None => json!({"error": "PdhOpenQuery failed"}),
    };
    let (mem, com) = (win_memory(), win_commit());
    let out = json!({"win_memory": [mem.0, mem.1], "win_commit": [com.0, com.1],
                     "win_cores": cores.iter().map(|(e, l)| json!([e, l])).collect::<Vec<_>>(), "groups": groups,
                     "dxgi": ads, "dedicated": ded, "driver": driver, "pdh": pdh});
    println!("{out}");
}

#[cfg(not(windows))]
fn main() {
    eprintln!("live: the live readings are Windows-only");
    std::process::exit(2);
}
