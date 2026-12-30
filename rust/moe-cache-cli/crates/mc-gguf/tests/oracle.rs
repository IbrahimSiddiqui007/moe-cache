//! The Rust reader against planner/gguf_plan.py on every fixture of tests/gguf_build.py: with MC_GGUF=DIR (tests/launch_plan_contract_test.py
//! --emit-gguf DIR), each function's result, or its exception class and message, must equal what Python wrote to DIR/oracle.json.
use serde_json::{Value, json};
use std::{fs, path::Path};

fn res<T>(r: mc_gguf::Result<T>, ok: impl FnOnce(T) -> Value, mask: &dyn Fn(&str) -> String) -> Value {
    match r {
        Ok(v) => json!({ "ok": ok(v) }),
        Err(e) => json!({ "err": e.class(), "msg": mask(e.msg()) }),
    }
}

/// tests/gguf_build.py enc(): a float as {"f": its IEEE-754 double bits in hex}, ints, bools and strings as they are
fn meta(v: &mc_gguf::Meta) -> Value {
    use mc_gguf::Meta::*;
    match v {
        Int(i) => int(*i),
        Float(x) if x.is_nan() => json!({ "f": "nan" }),
        Float(x) => json!({ "f": format!("{:016x}", x.to_bits()) }),
        Bool(b) => json!(b),
        Str(s) => json!(s),
        List(l) => Value::Array(l.iter().map(meta).collect()),
    }
}

fn int(i: i128) -> Value {
    if i >= 0 { json!(i as u64) } else { json!(i as i64) }
}

/// A Python int past u64 reaches serde_json as a float (no arbitrary precision): the same here.
fn big(v: u128) -> Value {
    if v <= u64::MAX as u128 { json!(v as u64) } else { json!(v as f64) }
}

fn float(x: f64) -> Value {
    if x.is_nan() { json!({ "f": "nan" }) } else { json!({ "f": format!("{:016x}", x.to_bits()) }) }
}

fn by_layer(v: &[(u128, u128)]) -> Value {
    Value::Object(v.iter().map(|(k, x)| (k.to_string(), big(*x))).collect())
}

fn layout(l: &mc_gguf::Layout) -> Value {
    json!({
        "n_layers": big(l.n_layers), "expert_bytes_per_layer": l.expert_bytes_per_layer.map(float).unwrap_or(json!(0)), "other_bytes": big(l.other_bytes),
        "table_bytes": big(l.table_bytes), "total_bytes": big(l.total_bytes), "mtp_blocks": l.mtp_blocks, "mtp_head_blocks": l.mtp_head_blocks,
        "mtp_other_bytes": big(l.mtp_other_bytes), "expert_bytes_by_layer": by_layer(&l.expert_bytes_by_layer),
        "expert_max_tensor_by_layer": by_layer(&l.expert_max_tensor_by_layer), "cpu_only_bytes": big(l.cpu_only_bytes),
    })
}

fn pairs(r: &[(String, u64)]) -> Value {
    json!(r.iter().map(|(n, s)| json!([n, s])).collect::<Vec<_>>())
}

fn opt(v: &Option<mc_gguf::Meta>) -> Value {
    v.as_ref().map(meta).unwrap_or(Value::Null)
}

fn map(m: &[(String, mc_gguf::Meta)]) -> Value {
    Value::Object(m.iter().map(|(k, v)| (k.clone(), meta(v))).collect())
}

fn short(v: &Value) -> String {
    let s = v.to_string();
    if s.chars().count() > 300 { format!("{}...", s.chars().take(300).collect::<String>()) } else { s }
}

/// Each fixture of an oracle.json (its "fixtures" list) through the Rust reader against Python's record: one line per difference.
fn fixture_diffs(dir: &str, fixtures: &[Value]) -> Vec<String> {
    let mask = |t: &str| t.replace(dir, "<DIR>");
    let mut bad: Vec<String> = Vec::new();
    for fx in fixtures {
        let name = fx["file"].as_str().expect("fixture without a file name");
        let p = format!("{dir}/{name}");
        if fx["exists"] == true {
            let size = fs::metadata(&p).map(|m| m.len()).ok();
            if size != fx["size"].as_u64() {
                bad.push(format!("{name}: size {size:?} on disk, {} in the oracle", fx["size"]));
                continue;
            }
        }
        let ng = mc_gguf::ngram_header_facts(&p);
        let got = json!({
            "kv_index": res(mc_gguf::kv_index(&p), |r| match r {
                None => Value::Null,
                Some(k) => json!([k.n_tensors, k.entries.iter().map(|(key, t, off)| json!([key, t, off])).collect::<Vec<_>>(), k.kv_end]),
            }, &mask),
            "model_key": res(mc_gguf::model_key(&p), |r| json!(r), &mask),
            "read_tensors": res(mc_gguf::read_tensors_uncached(&p), |r| json!(r.iter().map(|(n, s)| json!([n, s])).collect::<Vec<_>>()), &mask),
            "read_tensor_shapes": res(mc_gguf::read_tensor_shapes(&p), |r| json!(r.iter().map(|(n, d)| json!([n, d])).collect::<Vec<_>>()), &mask),
            "shards": json!({ "ok": mc_gguf::shards(&p).iter().map(|x| mask(x.as_str())).collect::<Vec<_>>() }),
            "read_meta": res(mc_gguf::read_meta(&p), |m| map(&m), &mask),
            "sampling_meta": res(mc_gguf::sampling_meta(&p), |s| json!({
                "arch": s.arch, "name": s.name, "basename": s.basename, "file_type": opt(&s.file_type), "sampling": map(&s.sampling),
            }), &mask),
            "head_shape": res(mc_gguf::head_shape(&p), |h| {
                let mut o = serde_json::Map::new();
                if let Some(w) = h.width { o.insert("width".to_string(), int(w)); }
                if let Some(c) = h.hc { o.insert("hc".to_string(), int(c)); }
                if let Some(v) = h.vocab { o.insert("vocab".to_string(), json!(v)); }
                Value::Object(o)
            }, &mask),
            "ngram_header_facts": json!({ "ok": { "arch": ng.arch, "vocab": ng.vocab, "recurrent": ng.recurrent } }),
            "mtp_has_indexer": json!({ "ok": mc_gguf::mtp_has_indexer(&p) }),
            "model_shape": json!({ "ok": mc_gguf::model_shape(&p).map(|v| Value::Array(v.iter().map(opt).collect())) }),
            "kv_is_mla": json!({ "ok": mc_gguf::kv_is_mla(&p) }),
            "mtp_layers": res(mc_gguf::mtp_layers(&p), |(h, d)| json!([h, int(d)]), &mask),
            "model_layout": res(mc_gguf::model_layout(&p), |l| layout(&l), &mask),
            "nextn_bytes": json!({ "ok": big(mc_gguf::nextn_bytes(&p)) }),
            "draft_gguf_is_mtp": json!({ "ok": mc_gguf::draft_gguf_is_mtp(&p) }),
        });
        for f in ["kv_index", "model_key", "read_tensors", "read_tensor_shapes", "shards", "read_meta", "sampling_meta", "head_shape",
                  "ngram_header_facts", "mtp_has_indexer", "model_shape", "kv_is_mla", "mtp_layers", "model_layout", "nextn_bytes", "draft_gguf_is_mtp"] {
            if got[f] != fx[f] {
                bad.push(format!("{name} {f}: rust {} python {}", short(&got[f]), short(&fx[f])));
            }
        }
    }
    bad
}

#[test]
fn reader_matches_python() {
    // in CI the fixtures are required (a silent skip would read as a pass); locally the test is skipped without MC_GGUF
    let Ok(dir_env) = std::env::var("MC_GGUF") else {
        assert!(std::env::var("CI").is_err() || cfg!(windows), "CI is set but MC_GGUF is not: run tests/launch_plan_contract_test.py --emit-gguf DIR first");
        eprintln!("reader_matches_python: skipped (no MC_GGUF)");
        return;
    };
    // the oracle's readers run with the disk cache off (tests/launch_plan_contract_test.py reader_check); its own cases come after the fixtures
    unsafe { std::env::set_var("MOE_CACHE_GGUF_CACHE", "0") };      // the only test of this binary: no other thread reads the environment
    let dir = dir_env.trim_end_matches('/').to_string();      // Python joins with os.path.join, so a trailing / would change the masked paths
    let text = fs::read_to_string(Path::new(&dir).join("oracle.json")).expect("MC_GGUF has no oracle.json");
    let oracle: Value = serde_json::from_str(&text).expect("oracle.json is not JSON");
    let fixtures = oracle["fixtures"].as_array().expect("oracle.json has no fixtures");
    assert!(!fixtures.is_empty(), "oracle.json lists no fixtures");
    let mut bad = fixture_diffs(&dir, fixtures);
    // the planner fuzz (tests/launch_plan_contract_test.py --emit-fuzz DIR SEED N): its random MoE headers through the same readers, and the shape of its cases
    match std::env::var("MC_FUZZ") {
        Ok(fz) => {
            let fd = format!("{}/fuzz", fz.trim_end_matches('/'));
            let fo: Value = serde_json::from_str(&fs::read_to_string(format!("{fd}/oracle.json")).expect("MC_FUZZ has no fuzz/oracle.json")).expect("not JSON");
            let ff = fo["fixtures"].as_array().expect("fuzz oracle without fixtures");
            let fb = fixture_diffs(&fd, ff);
            let cs: Value = serde_json::from_str(&fs::read_to_string(format!("{fd}/cases.json")).expect("MC_FUZZ has no fuzz/cases.json")).expect("not JSON");
            let cases = cs["cases"].as_array().expect("fuzz cases");
            if cases.len() as u64 != cs["n"].as_u64().unwrap_or(0) || cases.iter().any(|c| c["tune_out"].get("ok").or(c["tune_out"].get("err")).is_none()) {
                bad.push(format!("fuzz cases.json: {} cases for n = {}, or a case without an answer", cases.len(), cs["n"]));
            }
            println!("fuzz: seed {}, {} random headers ({} files) through the reader, {} differences; {} planner cases read", cs["seed"], cs["models"], ff.len(), fb.len(), cases.len());
            bad.extend(fb.into_iter().map(|b| format!("fuzz {b}")));
        }
        Err(_) => assert!(std::env::var("CI").is_err() || cfg!(windows), "CI is set but MC_FUZZ is not: run tests/launch_plan_contract_test.py --emit-fuzz DIR SEED N first"),
    }
    // the cache file's place under each environment (Python's own answers, POSIX rules)
    let cases = oracle["cache_paths"].as_array().expect("oracle.json has no cache_paths");
    for case in cases {
        let env: std::collections::HashMap<String, String> =
            case["env"].as_object().expect("a cache_paths case without env").iter().map(|(k, v)| (k.clone(), v.as_str().unwrap_or("").to_string())).collect();
        let got = mc_gguf::cache_file_for(&|k: &str| env.get(k).cloned(), case["own"].as_str(), false);
        if json!(got) != case["want"] {
            bad.push(format!("cache file for {} own {}: rust {} python {}", case["env"], case["own"], json!(got), case["want"]));
        }
    }
    // the disk cache across languages: Python's file, its planted entry taken, the foreign entry kept, Rust's entry added after it
    let dc = &oracle["disk_cache"];
    let at = |k: &str| format!("{dir}/{}", dc[k].as_str().expect("disk_cache field"));
    let (cfile, g1, g2) = (at("file"), at("gguf"), at("gguf2"));
    let file = || Some(cfile.clone());
    let mut c = mc_gguf::TensorCache::new();
    let got1 = mc_gguf::read_tensors_in(&mut c, &g1, &file).map(|r| pairs(&r));
    if got1.as_ref().ok() != Some(&dc["planted"]) {
        bad.push(format!("disk cache: Python's entry for {} (key {}) not taken: rust {got1:?}", dc["gguf"], dc["key"]));
    }
    let got2 = mc_gguf::read_tensors_in(&mut c, &g2, &file).map(|r| pairs(&r));
    if got2.as_ref().ok() != Some(&dc["real2"]) {
        bad.push(format!("disk cache: {} read {got2:?}, python {}", dc["gguf2"], dc["real2"]));
    }
    let text = fs::read_to_string(&cfile).unwrap_or_default();
    let pos = |k: &str| text.find(&format!("\"{k}|"));
    let foreign = r#""/elsewhere/x.gguf|1|2":"a foreign entry, kept as it is""#;
    match (pos(&mc_gguf::abspath(&g1)), text.find(foreign), pos(&mc_gguf::abspath(&g2))) {
        (Some(a), Some(b), Some(c)) if a < b && b < c && text.starts_with(r#"{"v":1,"t":{"#) => {}
        _ => bad.push(format!("disk cache: the file Rust wrote does not keep Python's entries in order, then its own: {}", short(&json!(text)))),
    }
    let mut fresh = mc_gguf::TensorCache::new();
    let again = (mc_gguf::read_tensors_in(&mut fresh, &g1, &file).map(|r| pairs(&r)), mc_gguf::read_tensors_in(&mut fresh, &g2, &file).map(|r| pairs(&r)));
    if again.0.as_ref().ok() != Some(&dc["planted"]) || again.1.as_ref().ok() != Some(&dc["real2"]) {
        bad.push(format!("disk cache: a new process reads {again:?} from the file Rust wrote"));
    }
    for b in &bad {
        println!("  DIFF {b}");
    }
    println!("{} fixtures, {} cache paths and the disk cache case: {} differences from planner/gguf_plan.py", fixtures.len(), cases.len(), bad.len());
    assert!(bad.is_empty(), "{} reader differences from planner/gguf_plan.py (each listed above)", bad.len());
}
