//! The Rust probes against the launcher's Linux probes on every tree of tests/launch_plan_contract_test.py probe_cases: with MC_GGUF=DIR
//! (the contract test's --emit-gguf DIR, which writes DIR/probe/), each function's result, or its exception class and message, must equal
//! what Python wrote to DIR/probe/oracle.json.
use mc_probe::*;
use serde_json::{Value, json};
use std::fs;

fn float(x: f64) -> Value {
    if x.is_nan() { json!({ "f": "nan" }) } else { json!({ "f": format!("{:016x}", x.to_bits()) }) }
}

fn res<T>(r: mc_gguf::Result<T>, ok: impl FnOnce(T) -> Value) -> Value {
    match r {
        Ok(v) => json!({ "ok": ok(v) }),
        Err(e) => json!({ "err": e.class(), "msg": e.msg() }),
    }
}

fn int(i: i128) -> Value {
    // serde_json reads a Python int past the u64 / i64 range as a float: compare such values the same way
    if let Ok(u) = u64::try_from(i) { json!(u) } else if let Ok(s) = i64::try_from(i) { json!(s) } else { json!(i as f64) }
}

#[test]
#[cfg_attr(windows, ignore = "Linux fixtures (fake /proc and /sys trees, shell scripts, sparse headers): run by the Linux CI job")]
fn probes_match_python() {
    let dir = std::env::var("MC_GGUF").expect("MC_GGUF is not set: run tests/launch_plan_contract_test.py first (this test needs its fixtures and never skips)");
    let base = format!("{}/probe", dir.trim_end_matches('/'));
    let oracle: Value = serde_json::from_str(&fs::read_to_string(format!("{base}/oracle.json")).expect("no probe/oracle.json")).expect("not JSON");
    let cases = oracle["cases"].as_array().expect("no cases");
    assert!(!cases.is_empty(), "probe/oracle.json lists no cases");
    let mut bad = Vec::new();
    for c in cases {
        let name = c["case"].as_str().expect("case name");
        let r = Root(format!("{base}/{name}").into());
        let cpu = c["args"]["cpu_count"].as_u64().map(|n| n as usize);
        let (cores, said) = physical_cores(&r, cpu);
        let got = json!({
            "mem_total": res(mem_total(&r), |v| v.map(int).unwrap_or(Value::Null)),
            "mem_for_server_none": res(mem_for_server(&r, None), |v| v.map(float).unwrap_or(Value::Null)),
            "mem_for_server_12": res(mem_for_server(&r, Some(12.0)), |v| v.map(float).unwrap_or(Value::Null)),
            "mem_for_server_0.5": res(mem_for_server(&r, Some(0.5)), |v| v.map(float).unwrap_or(Value::Null)),
            "cgroup_mem_limit": json!({ "ok": cgroup_mem_limit(&r).map(int) }),
            "physical_cores": json!({ "ok": cores }),
            "has_cpu_atom": json!({ "ok": has_cpu_atom(&r) }),
            "has_cpu_core": json!({ "ok": has_cpu_core(&r) }),
            "cpu_atom_count": json!({ "ok": cpu_atom_count(&r) }),
            "perf_core_mask": json!({ "ok": perf_core_mask(&r) }),
            "dense_core_mask": json!({ "ok": dense_core_mask(&r).map(|(m, n)| json!([m, n])) }),
            // physical_cores is the only probe here that speaks: its one line, once (say_once), on stderr
            "said": json!(said.into_iter().map(|m| json!([m, true])).collect::<Vec<_>>()),
        });
        for k in c.as_object().expect("case object").keys() {
            if k != "case" && k != "args" && got.get(k).is_none() {
                bad.push(format!("{name} {k}: python has it, the rust test does not compare it"));
            }
        }
        for (k, v) in got.as_object().unwrap() {
            if c[k] != *v {
                bad.push(format!("{name} {k}: rust {v} python {}", c[k]));
            }
        }
    }
    for b in &bad {
        println!("  DIFF {b}");
    }
    println!("{} probe cases, {} differences from the launcher's Linux probes", cases.len(), bad.len());
    assert!(bad.is_empty(), "{} probe differences (each listed above)", bad.len());
}

fn num(n: Num) -> Value {
    match n {
        Num::Int(i) => int(i),
        Num::Float(f) => float(f),
    }
}

#[test]
#[cfg_attr(windows, ignore = "Linux fixtures (fake /proc and /sys trees, shell scripts, sparse headers): run by the Linux CI job")]
fn gpu_probes_match_python() {
    let dir = std::env::var("MC_GGUF").expect("MC_GGUF is not set: run tests/launch_plan_contract_test.py first (this test needs its fixtures and never skips)");
    let base = format!("{}/gpu", dir.trim_end_matches('/'));
    let oracle: Value = serde_json::from_str(&fs::read_to_string(format!("{base}/oracle.json")).expect("no gpu/oracle.json")).expect("not JSON");
    let cases = oracle["cases"].as_array().expect("no cases");
    assert!(!cases.is_empty(), "gpu/oracle.json lists no cases");
    let mut bad = Vec::new();
    for c in cases {
        let name = c["case"].as_str().expect("case name");
        let r = Root(format!("{base}/{name}").into());
        let smi = std::ffi::OsString::from(format!("{base}/{name}/bin/nvidia-smi"));
        smi_forget();
        let rows = smi_rows(&smi).map(|rows| json!(rows.iter().map(|x| json!({"total": float(x.total), "free": float(x.free), "used": float(x.used),
            "name": x.name, "driver": x.driver})).collect::<Vec<_>>()));
        smi_forget();
        let nv = nvidia_total_free_bytes(&smi).map(|(t, f, how)| json!([float(t), float(f), how]));
        smi_forget();
        let (tf, tf_src) = gpu_total_free_bytes(&r, &smi);
        smi_forget();
        let (fv, fv_src) = free_vram_bytes(&r, &smi);
        smi_forget();
        let got = json!({
            "smi_rows": { "ok": rows },
            "nvidia_total_free_bytes": { "ok": nv },
            "gpu_total_free_bytes": { "ok": tf.map(|(t, f)| json!([float(t), float(f)])) },
            "gpu_total_free_source": tf_src,
            "free_vram_bytes": { "ok": fv.map(num) },
            "free_vram_source": fv_src,
        });
        for k in c.as_object().expect("case object").keys() {
            if k != "case" && got.get(k).is_none() {
                bad.push(format!("{name} {k}: python has it, the rust test does not compare it"));
            }
        }
        for (k, v) in got.as_object().unwrap() {
            if c[k] != *v {
                bad.push(format!("{name} {k}: rust {v} python {}", c[k]));
            }
        }
    }
    for b in &bad {
        println!("  DIFF {b}");
    }
    println!("{} gpu cases, {} differences from the planner's GPU memory probes", cases.len(), bad.len());
    assert!(bad.is_empty(), "{} gpu probe differences (each listed above)", bad.len());
}

fn opt_tuple4(g: Option<(String, String, i128, i128)>) -> Value {
    g.map_or(Value::Null, |g| json!([g.0, g.1, int(g.2), int(g.3)]))
}

#[test]
#[cfg_attr(windows, ignore = "Linux fixtures (fake /proc and /sys trees, shell scripts, sparse headers): run by the Linux CI job")]
fn listing_matches_python() {
    let dir = std::env::var("MC_GGUF").expect("MC_GGUF is not set: run tests/launch_plan_contract_test.py first (this test needs its fixtures and never skips)");
    let base = format!("{}/listing", dir.trim_end_matches('/'));
    // the oracle ran the fake servers without a ZES_ENABLE_SYSMAN of the caller (the variable is the user's own switch, passed through to llama-server)
    unsafe { std::env::remove_var("ZES_ENABLE_SYSMAN") };
    let o: Value = serde_json::from_str(&fs::read_to_string(format!("{base}/oracle.json")).expect("no listing/oracle.json")).expect("not JSON");
    let mut bad = Vec::new();
    let mut n = 0;
    let mut cmp = |what: String, got: Value, want: &Value| {
        n += 1;
        if got != *want {
            bad.push(format!("{what}: rust {got} python {want}"));
        }
    };
    for c in o["listings"].as_array().expect("listings") {
        let id = c["id"].as_str().unwrap();
        let text = c["text"].as_str().unwrap();
        let co = |r: (bool, Option<&str>)| json!({ "ok": [r.0, r.1] });
        cmp(format!("{id} pick_gpu_full"), json!({ "ok": opt_tuple4(pick_gpu_full(text, &[])) }), &c["pick_gpu_full"]);
        cmp(format!("{id} pick_gpu"), json!({ "ok": pick_gpu(text, &[]).map(|g| json!([g.0, g.1, int(g.2)])) }), &c["pick_gpu"]);
        cmp(format!("{id} cpu_only"), co(cpu_only_decision(false, &[], text, false)), &c["cpu_only"]);
        cmp(format!("{id} cpu_only_forced"), co(cpu_only_decision(true, &[], text, false)), &c["cpu_only_forced"]);
        cmp(format!("{id} cpu_only_device"), co(cpu_only_decision(true, &["--device=none"], text, false)), &c["cpu_only_device"]);
        cmp(format!("{id} cpu_only_dev"), co(cpu_only_decision(false, &["-dev", "x"], text, false)), &c["cpu_only_dev"]);
        cmp(format!("{id} cpu_only_vram"), co(cpu_only_decision(false, &[], text, true)), &c["cpu_only_vram"]);
    }
    for c in o["igpu"].as_array().expect("igpu") {
        let nm = c["name"].as_str().unwrap();
        cmp(format!("is_igpu_name {nm:?}"), json!({ "ok": is_igpu_name(nm) }), &c["is_igpu"]);
    }
    for c in o["dedicated"].as_array().expect("dedicated") {
        let nm = c["name"].as_str().unwrap();
        let ded: Vec<(String, i128)> = c["ded"].as_object().unwrap().iter().map(|(k, v)| (k.clone(), v.as_i64().unwrap() as i128)).collect();
        cmp(format!("dedicated_for {nm:?}"), json!({ "ok": int(dedicated_for(nm, &ded)) }), &c["value"]);
    }
    for c in o["crash"].as_array().expect("crash") {
        let k = c["text"].as_str().unwrap();
        let rc = c["rc"].as_i64().expect("rc");
        let text = c["body"].as_str().expect("body");
        cmp(format!("crash_note {k} {rc}"), json!({ "ok": list_devices_crash_note("/opt/llama/llama-server", rc, text) }), &c["note"]);
    }
    for c in o["sycl"].as_array().expect("sycl") {
        let ls = format!("{base}/{}/llama-server", c["dir"].as_str().unwrap());
        let env = sycl_sysman_env(&ls, c["listing"].as_str(), c["user_set"].as_bool().unwrap());
        cmp(format!("sycl_sysman_env {}", c["dir"]), json!({ "ok": env.iter().map(|(a, b)| json!([a, b])).collect::<Vec<_>>() }), &c["env"]);
    }
    for c in o["runs"].as_array().expect("runs") {
        let name = c["name"].as_str().unwrap();
        let ls = format!("{base}/{}", c["ls"].as_str().unwrap());
        let out_file = format!("{base}/runs/{name}/out");
        let before = fs::read(&out_file).ok();
        let mut ld = ListDevices::default();
        let mut said = Vec::new();
        cmp(format!("{name} first"), json!({ "ok": ld.list(&ls, 60.0, &mut said) }), &c["first"]);
        if fs::metadata(format!("{base}/runs/{name}")).is_ok() && fs::metadata(&ls).is_ok() {
            let mut b = before.clone().unwrap_or_default();
            b.extend_from_slice(b"changed\n");
            fs::write(&out_file, b).unwrap();
        }
        cmp(format!("{name} cached"), json!({ "ok": ld.list(&ls, 60.0, &mut said) }), &c["cached"]);
        cmp(format!("{name} fresh"), json!({ "ok": ld.list(&ls, 0.0, &mut said) }), &c["fresh"]);
        match &before {
            Some(b) => fs::write(&out_file, b).unwrap(),
            None => {
                let _ = fs::remove_file(&out_file);
            }
        }
        cmp(format!("{name} rc"), json!(ld.rc.get(&ls)), &c["rc"]);
        cmp(format!("{name} stdout"), json!(ld.stdout.get(&ls).map(|s| s.1.clone())), &c["stdout"]);
        cmp(format!("{name} said"), json!(said.iter().map(|m| json!([m, true])).collect::<Vec<_>>()), &c["said"]);
    }
    for b in &bad {
        println!("  DIFF {b}");
    }
    println!("{n} device-list checks, {} differences from the launcher's readers", bad.len());
    assert!(n > 0, "listing/oracle.json gave no checks");
    assert!(bad.is_empty(), "{} device-list differences (each listed above)", bad.len());
}

fn mask_json(m: u128) -> Value {
    if m <= u64::MAX as u128 { json!(m as u64) } else { json!(m as f64) }     // serde_json reads a bigger Python int as a float
}

#[test]
fn win_cores_match_python() {
    let dir = std::env::var("MC_WIN").expect("MC_WIN is not set: run tests/launch_plan_contract_test.py first (this test needs its fixtures and never skips)");
    let o: Value = serde_json::from_str(&fs::read_to_string(format!("{}/win/cores.json", dir.trim_end_matches('/'))).expect("no win/cores.json")).expect("not JSON");
    let cases = o["cases"].as_array().expect("cases");
    assert!(!cases.is_empty(), "win/cores.json lists no cases");
    let mut bad = Vec::new();
    for c in cases {
        let name = c["case"].as_str().unwrap();
        let hex = c["buf"].as_str().unwrap();
        let buf: Vec<u8> = (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect();
        let mut groups = std::collections::BTreeSet::new();
        let cores = parse_core_records(&buf, &mut groups);
        let got = json!({
            "cores": cores.iter().map(|(e, l)| json!([e, l])).collect::<Vec<_>>(),
            "groups": groups.iter().collect::<Vec<_>>(),
            "hybrid": hybrid_masks(&cores).map(|(m, e)| json!([mask_json(m), e])),
        });
        for k in ["cores", "groups", "hybrid"] {
            if got[k] != c[k] {
                bad.push(format!("{name} {k}: rust {} python {}", got[k], c[k]));
            }
        }
    }
    for b in &bad {
        println!("  DIFF {b}");
    }
    println!("{} core-record cases, {} differences from the launcher's parser", cases.len(), bad.len());
    assert!(bad.is_empty(), "{} core-record differences (each listed above)", bad.len());
}

/// The live readings on a Windows runner against Python's on the same runner, a moment earlier: the totals and the cores must be equal; the free
/// figures move between the two reads, so they are only checked to be present and below their totals.
#[cfg(windows)]
#[test]
fn win_live_match_python() {
    let dir = std::env::var("MC_WIN").expect("MC_WIN is not set: run tests/launch_plan_contract_test.py first (this test needs its fixtures and never skips)");
    let o: Value = serde_json::from_str(&fs::read_to_string(format!("{}/win/live.json", dir.trim_end_matches('/'))).expect("no win/live.json")).expect("not JSON");
    let (tot, avail) = win_memory();
    let (lim, free) = win_commit();
    let (cores, groups) = win_cores();
    let (pc, said) = physical_cores_windows(&cores, groups, o["cpu_count"].as_u64().map(|n| n as usize));
    let mut bad = Vec::new();
    if json!(tot) != o["win_memory"][0] {
        bad.push(format!("total memory: rust {tot:?} python {}", o["win_memory"][0]));
    }
    // the commit limit grows when Windows grows the page file between the two reads: within 1 %, labelled, not equal
    let plim = o["win_commit"][0].as_f64();
    if !matches!((lim, plim), (Some(r), Some(p)) if (r - p).abs() <= 0.01 * r.max(p)) {
        bad.push(format!("commit limit: rust {lim:?} python {} (more than 1 % apart)", o["win_commit"][0]));
    }
    if !(avail.is_some_and(|a| a <= tot.unwrap_or(0.0)) && free.is_some_and(|f| f <= lim.unwrap_or(0.0))) {
        bad.push(format!("free figures: memory {avail:?} of {tot:?}, commit {free:?} of {lim:?}"));
    }
    let cj = json!(cores.iter().map(|(e, l)| json!([e, l])).collect::<Vec<_>>());
    if cj != o["win_cores"] {
        bad.push(format!("win_cores: rust {cj} python {}", o["win_cores"]));
    }
    if json!(groups) != o["groups"] {
        bad.push(format!("groups: rust {groups} python {}", o["groups"]));
    }
    if json!(pc) != o["physical_cores"] {
        bad.push(format!("physical_cores: rust {pc} python {}", o["physical_cores"]));
    }
    let sj = json!(said.iter().map(|m| json!([m, true])).collect::<Vec<_>>());
    if sj != o["said"] {
        bad.push(format!("said: rust {sj} python {}", o["said"]));
    }
    for b in &bad {
        println!("  DIFF {b}");
    }
    println!("live Windows readings: memory {tot:?}, commit {lim:?}, {} cores, {} differences from Python", cores.len(), bad.len());
    assert!(bad.is_empty(), "{} live Windows differences (each listed above)", bad.len());
}

fn in_f64(v: &Value) -> Option<f64> {
    match v.as_str().and_then(|s| s.strip_prefix("h:")) {
        Some(h) => Some(f64::from_bits(u64::from_str_radix(h, 16).unwrap())),
        None => v.as_f64(),
    }
}

fn in_items(v: &Value) -> Vec<(Option<String>, Option<f64>)> {
    v.as_array().unwrap().iter().map(|i| (i[0].as_str().map(String::from), in_f64(&i[1]))).collect()
}

fn big(u: u128) -> Value {
    if let Ok(x) = u64::try_from(u) { json!(x) } else { json!(u as f64) }
}

fn in_adapter(v: &Value) -> Adapter {
    let n = |k: &str| v.get(k).and_then(|x| x.as_i64().map(i128::from).or_else(|| x.as_u64().map(i128::from)));
    Adapter {
        name: v.get("name").and_then(|x| x.as_str()).map(String::from),
        luid: v.get("luid").and_then(|l| Some((l[0].as_u64()? as u128, l[1].as_u64()? as u128))),
        dedicated: n("dedicated"),
        shared: n("shared"),
        budget: n("budget"),
        usage: n("usage"),
        software: v.get("software").and_then(|x| x.as_bool()).unwrap_or(false),
    }
}

fn opt_f(x: Option<f64>) -> Value {
    x.map_or(Value::Null, float)
}

fn opt_i(x: Option<i128>) -> Value {
    x.map_or(Value::Null, int)
}

fn luid_rows(r: &[(Luid, f64)]) -> Value {
    json!(r.iter().map(|((h, l), v)| json!([big(*h), big(*l), float(*v)])).collect::<Vec<_>>())
}

#[test]
fn win_gpu_parsers_match_python() {
    let dir = std::env::var("MC_WIN").expect("MC_WIN is not set: run tests/launch_plan_contract_test.py first (this test needs its fixtures and never skips)");
    let o: Value = serde_json::from_str(&fs::read_to_string(format!("{}/win/gpu.json", dir.trim_end_matches('/'))).expect("no win/gpu.json")).expect("not JSON");
    let mut bad = Vec::new();
    let mut n = 0;
    let mut cmp = |what: String, got: Value, want: &Value| {
        n += 1;
        if &got != want {
            bad.push(format!("{what}: rust {got} python {want}"));
        }
    };
    for c in o["luid"].as_array().unwrap() {
        let got = luid_key(c[0].as_str().unwrap()).map_or(Value::Null, |(h, l)| json!([big(h), big(l)]));
        cmp(format!("luid_key {}", c[0]), json!({ "ok": got }), &c[1]);
    }
    for (i, c) in o["engine"].as_array().unwrap().iter().enumerate() {
        cmp(format!("parse_gpu_engine #{i}"), json!({ "ok": luid_rows(&parse_gpu_engine(&in_items(&c[0]))) }), &c[1]);
    }
    for (i, c) in o["memory"].as_array().unwrap().iter().enumerate() {
        cmp(format!("parse_adapter_memory #{i}"), json!({ "ok": luid_rows(&parse_adapter_memory(&in_items(&c[0]))) }), &c[1]);
    }
    for (i, c) in o["pick"].as_array().unwrap().iter().enumerate() {
        let ads: Vec<Adapter> = c[0].as_array().unwrap().iter().map(in_adapter).collect();
        let got = pick_adapter(&ads).map_or(Value::Null, |a| c[0][ads.iter().position(|x| std::ptr::eq(x, a)).unwrap()].clone());
        cmp(format!("pick_adapter #{i}"), json!({ "ok": got }), &c[1]);
    }
    for (i, c) in o["merge"].as_array().unwrap().iter().enumerate() {
        let a = (!c[0][0].is_null()).then(|| in_adapter(&c[0][0]));
        let usage = c[0][4].as_i64().map(i128::from);
        let got = merge_gpu(a.as_ref(), in_f64(&c[0][1]), in_f64(&c[0][2]), in_f64(&c[0][3]), usage, c[0][5].as_i64().unwrap() as i128).map_or(Value::Null, |g| {
            json!({"name": g.name, "util": opt_f(g.util), "temp": null, "power": null, "power_limit": null, "mem_used": g.mem_used.map_or(Value::Null, num),
                   "mem_total": opt_i(g.mem_total), "pcie_gen": null, "pcie_width": null, "cards": int(g.cards), "mem_shared": opt_f(g.mem_shared),
                   "mem_budget": opt_i(g.mem_budget), "mem_dedicated_total": opt_i(g.mem_dedicated_total)})
        });
        cmp(format!("merge_gpu #{i}"), json!({ "ok": got }), &c[1]);
    }
    for (i, c) in o["as_text"].as_array().unwrap().iter().enumerate() {
        let res: Vec<(String, Vec<(Option<String>, Option<f64>)>)> =
            c[0].as_array().unwrap().iter().map(|r| (r[0].as_str().unwrap().to_string(), in_items(&r[1]))).collect();
        cmp(format!("as_text #{i}"), json!({ "ok": as_text(&res) }), &c[1]);
    }
    for c in o["float_repr"].as_array().unwrap() {
        let x = f64::from_bits(u64::from_str_radix(c[0].as_str().unwrap(), 16).unwrap());
        cmp(format!("repr {}", c[0]), json!(py_float_repr(x)), &c[1]);
        if x.is_finite() {
            // every JSON read of the launcher goes through serde_json: Python's text of a float must read back to the same bits
            let back: f64 = serde_json::from_str(c[1].as_str().unwrap()).unwrap();
            cmp(format!("serde_json reads {}", c[1]), json!(back.to_bits()), &json!(x.to_bits()));
        }
    }
    for c in o["bytes_repr"].as_array().unwrap() {
        let h = c[0].as_str().unwrap();
        let b: Vec<u8> = (0..h.len()).step_by(2).map(|i| u8::from_str_radix(&h[i..i + 2], 16).unwrap()).collect();
        cmp(format!("bytes repr {h}"), json!(py_bytes_repr(&b)), &c[1]);
    }
    for b in &bad {
        println!("  DIFF {b}");
    }
    println!("{n} Windows GPU parser cases, {} differences from the launcher's", bad.len());
    assert!(n > 250, "only {n} cases in win/gpu.json");
    assert!(bad.is_empty(), "{} Windows GPU parser differences (each listed above)", bad.len());
}

/// The live DXGI adapters, the registry's adapter memory and driver versions and the PDH adapter counters, against Python's on the same runner a moment
/// earlier. Budget and usage move (usage is per process), so only their presence is compared; the per-process counters list different processes.
#[cfg(windows)]
#[test]
fn win_gpu_live_match_python() {
    let dir = std::env::var("MC_WIN").expect("MC_WIN is not set: run tests/launch_plan_contract_test.py first (this test needs its fixtures and never skips)");
    let o: Value = serde_json::from_str(&fs::read_to_string(format!("{}/win/live_gpu.json", dir.trim_end_matches('/'))).expect("no win/live_gpu.json")).expect("not JSON");
    let mut bad = Vec::new();
    let ads = dxgi_adapters();
    let py = o["dxgi"].as_array().unwrap();
    if ads.len() != py.len() {
        bad.push(format!("DXGI adapters: rust {} python {}", ads.len(), py.len()));
    }
    for (a, p) in ads.iter().zip(py) {
        let got = json!({"name": a.name, "luid": a.luid.map(|(h, l)| json!([big(h), big(l)])), "dedicated": opt_i(a.dedicated), "shared": opt_i(a.shared),
                         "software": a.software, "budget": a.budget.is_some(), "usage": a.usage.is_some()});
        let want = json!({"name": p["name"], "luid": p["luid"], "dedicated": p["dedicated"], "shared": p["shared"], "software": p["software"],
                          "budget": !p["budget"].is_null(), "usage": !p["usage"].is_null()});
        if got != want {
            bad.push(format!("DXGI adapter: rust {got} python {want}"));
        }
    }
    let ded: serde_json::Map<String, Value> = win_dedicated_vram().into_iter().map(|(k, v)| (k, int(v))).collect();
    if Value::Object(ded.clone()) != o["dedicated"] {
        bad.push(format!("registry adapter memory: rust {} python {}", Value::Object(ded), o["dedicated"]));
    }
    for (name, want) in o["driver"].as_object().unwrap() {
        let got = win_driver_version(name);
        if json!(got) != *want {
            bad.push(format!("driver of {name:?}: rust {got:?} python {want}"));
        }
    }
    for (name, want) in o["registry"].as_object().expect("no registry cases") {
        let got = hkcu_value("Software\\moe-cache-ci-regtest", name).map(|(s, m)| json!([s, opt_i(m)]));
        if got.as_ref() != Some(want) {
            bad.push(format!("registry value {name}: rust {got:?} python {want}"));
        }
    }
    let missing = "\\No Such Object(*)\\No Such Counter";
    match (pdh_read(&[ADAPTER_DEDICATED, PROC_DEDICATED, missing]), o["pdh"].get("error")) {
        (None, Some(_)) => {}
        (Some(r), None) => {
            for (path, items) in r {
                let mut names: Vec<String> = items.into_iter().map(|(n, _)| n).collect();
                names.sort();
                if path != PROC_DEDICATED && json!(names) != o["pdh"][&path] {
                    bad.push(format!("PDH {path}: rust {names:?} python {}", o["pdh"][&path]));
                }
            }
        }
        (r, e) => bad.push(format!("PDH: rust opened {} python error {e:?}", r.is_some())),
    }
    for b in &bad {
        println!("  DIFF {b}");
    }
    println!("live Windows GPU readings: {} DXGI adapters, {} registry adapters, {} differences from Python", ads.len(), o["dedicated"].as_object().map_or(0, |m| m.len()), bad.len());
    assert!(bad.is_empty(), "{} live Windows GPU differences (each listed above)", bad.len());
}

/// physical_cores' Windows branch (the core records, the processor groups, os.cpu_count()) on every OS: the count and the one line it says.
#[test]
fn win_physical_cores_match_python() {
    let dir = std::env::var("MC_WIN").expect("MC_WIN is not set: run tests/launch_plan_contract_test.py first (this test needs its fixtures and never skips)");
    let o: Value = serde_json::from_str(&fs::read_to_string(format!("{}/win/physical.json", dir.trim_end_matches('/'))).expect("no win/physical.json")).expect("not JSON");
    let mut bad = Vec::new();
    let cases = o["cases"].as_array().unwrap();
    for c in cases {
        let cores: Vec<(u8, Vec<u32>)> = c["cores"].as_array().unwrap().iter()
            .map(|x| (x[0].as_u64().unwrap() as u8, x[1].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect())).collect();
        let (n, said) = physical_cores_windows(&cores, c["groups"].as_u64().unwrap() as usize, c["cpu_count"].as_u64().map(|x| x as usize));
        let got = json!({"out": {"ok": n}, "said": said.into_iter().collect::<Vec<_>>()});
        let want = json!({"out": c["out"], "said": c["said"].as_array().unwrap().iter().map(|s| s[0].clone()).collect::<Vec<_>>()});
        if got != want {
            bad.push(format!("{}: rust {got} python {want}", c));
        }
    }
    for b in &bad {
        println!("  DIFF {b}");
    }
    println!("{} physical_cores Windows cases, {} differences", cases.len(), bad.len());
    assert!(bad.is_empty(), "{} physical_cores differences (each listed above)", bad.len());
}
