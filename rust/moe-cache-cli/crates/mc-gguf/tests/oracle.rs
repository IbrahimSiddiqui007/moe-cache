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

fn short(v: &Value) -> String {
    let s = v.to_string();
    if s.chars().count() > 300 { format!("{}...", s.chars().take(300).collect::<String>()) } else { s }
}

#[test]
fn reader_matches_python() {
    // in CI the fixtures are required (a silent skip would read as a pass); locally the test is skipped without MC_GGUF
    let Ok(dir_env) = std::env::var("MC_GGUF") else {
        assert!(std::env::var("CI").is_err(), "CI is set but MC_GGUF is not: run tests/launch_plan_contract_test.py --emit-gguf DIR first");
        eprintln!("reader_matches_python: skipped (no MC_GGUF)");
        return;
    };
    let dir = dir_env.trim_end_matches('/').to_string();      // Python joins with os.path.join, so a trailing / would change the masked paths
    let text = fs::read_to_string(Path::new(&dir).join("oracle.json")).expect("MC_GGUF has no oracle.json");
    let oracle: Value = serde_json::from_str(&text).expect("oracle.json is not JSON");
    let fixtures = oracle["fixtures"].as_array().expect("oracle.json has no fixtures");
    assert!(!fixtures.is_empty(), "oracle.json lists no fixtures");
    let mask = |t: &str| t.replace(dir.as_str(), "<DIR>");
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
        let got = json!({
            "kv_index": res(mc_gguf::kv_index(&p), |r| match r {
                None => Value::Null,
                Some(k) => json!([k.n_tensors, k.entries.iter().map(|(key, t, off)| json!([key, t, off])).collect::<Vec<_>>(), k.kv_end]),
            }, &mask),
            "model_key": res(mc_gguf::model_key(&p), |r| json!(r), &mask),
            "read_tensors": res(mc_gguf::read_tensors_uncached(&p), |r| json!(r.iter().map(|(n, s)| json!([n, s])).collect::<Vec<_>>()), &mask),
            "read_tensor_shapes": res(mc_gguf::read_tensor_shapes(&p), |r| json!(r.iter().map(|(n, d)| json!([n, d])).collect::<Vec<_>>()), &mask),
            "shards": json!({ "ok": mc_gguf::shards(&p).iter().map(|x| mask(x.as_str())).collect::<Vec<_>>() }),
        });
        for f in ["kv_index", "model_key", "read_tensors", "read_tensor_shapes", "shards"] {
            if got[f] != fx[f] {
                bad.push(format!("{name} {f}: rust {} python {}", short(&got[f]), short(&fx[f])));
            }
        }
    }
    for b in &bad {
        println!("  DIFF {b}");
    }
    println!("{} fixtures, {} differences from planner/gguf_plan.py", fixtures.len(), bad.len());
    assert!(bad.is_empty(), "{} reader differences from planner/gguf_plan.py (each listed above)", bad.len());
}
