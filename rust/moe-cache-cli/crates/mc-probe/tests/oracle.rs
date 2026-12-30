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
fn probes_match_python() {
    let Ok(dir) = std::env::var("MC_GGUF") else {
        assert!(std::env::var("CI").is_err(), "CI is set but MC_GGUF is not: run tests/launch_plan_contract_test.py --emit-gguf DIR first");
        eprintln!("probes_match_python: skipped (no MC_GGUF)");
        return;
    };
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
fn gpu_probes_match_python() {
    let Ok(dir) = std::env::var("MC_GGUF") else {
        assert!(std::env::var("CI").is_err(), "CI is set but MC_GGUF is not: run tests/launch_plan_contract_test.py --emit-gguf DIR first");
        eprintln!("gpu_probes_match_python: skipped (no MC_GGUF)");
        return;
    };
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
fn listing_matches_python() {
    let Ok(dir) = std::env::var("MC_GGUF") else {
        assert!(std::env::var("CI").is_err(), "CI is set but MC_GGUF is not: run tests/launch_plan_contract_test.py --emit-gguf DIR first");
        eprintln!("listing_matches_python: skipped (no MC_GGUF)");
        return;
    };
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
    let Ok(dir) = std::env::var("MC_WIN") else {
        assert!(std::env::var("CI").is_err(), "CI is set but MC_WIN is not: run tests/launch_plan_contract_test.py --emit-win DIR (or --emit-gguf DIR) first");
        eprintln!("win_cores_match_python: skipped (no MC_WIN)");
        return;
    };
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
    let Ok(dir) = std::env::var("MC_WIN") else {
        assert!(std::env::var("CI").is_err(), "CI is set but MC_WIN is not");
        return;
    };
    let o: Value = serde_json::from_str(&fs::read_to_string(format!("{}/win/live.json", dir.trim_end_matches('/'))).expect("no win/live.json")).expect("not JSON");
    let (tot, avail) = win_memory();
    let (lim, free) = win_commit();
    let (cores, groups) = win_cores();
    let (pc, said) = physical_cores_windows(&cores, groups, o["cpu_count"].as_u64().map(|n| n as usize));
    let mut bad = Vec::new();
    if json!(tot) != o["win_memory"][0] {
        bad.push(format!("total memory: rust {tot:?} python {}", o["win_memory"][0]));
    }
    if json!(lim) != o["win_commit"][0] {
        bad.push(format!("commit limit: rust {lim:?} python {}", o["win_commit"][0]));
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
