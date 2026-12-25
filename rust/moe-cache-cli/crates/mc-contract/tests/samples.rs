//! The committed sample plans (contract/samples, from the 252 golden runs) and facts files parse into the v1 types and round-trip field-identically.
//! With MC_BUNDLES=DIR (tests/launch_plan_contract_test.py --emit DIR), every bundle is checked too.
use std::{fs, path::PathBuf};

fn contract_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../contract")
}

fn json(p: &PathBuf) -> serde_json::Value {
    serde_json::from_str(&fs::read_to_string(p).unwrap()).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

#[test]
fn sample_plans_round_trip() {
    let mut n = 0;
    for e in fs::read_dir(contract_dir().join("samples")).unwrap() {
        let p = e.unwrap().path();
        mc_contract::check_plan(&json(&p)).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        n += 1;
    }
    assert!(n >= 5, "only {n} samples");
}

#[test]
fn changed_plan_is_refused() {
    let p = contract_dir().join("samples/synth__linux__plain_ram12.plan.json");
    let mut v = json(&p);
    v.as_object_mut().unwrap().insert("new_key".into(), 1.into());
    assert!(mc_contract::check_plan(&v).is_err(), "an unknown key must fail");
    let mut v = json(&p);
    v.as_object_mut().unwrap().remove("argv");
    assert!(mc_contract::check_plan(&v).is_err(), "a missing key must fail");
    let mut v = json(&p);
    v["engine"] = "fast".into();
    assert!(mc_contract::check_plan(&v).is_err(), "an unknown engine must fail");
}

#[test]
fn facts_files_parse() {
    for m in ["linux", "win"] {
        let p = contract_dir().join(format!("facts/{m}.v1.json"));
        let f: mc_contract::MachineFacts = serde_json::from_value(json(&p)).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        assert_eq!(f.machine, m);
        let back = serde_json::to_value(&f).unwrap();
        assert!(mc_contract::field_identical(&json(&p), &back), "{m} facts do not round-trip");
    }
}

#[test]
fn emitted_bundles() {
    let Ok(dir) = std::env::var("MC_BUNDLES") else { return };
    let mut n = 0;
    for e in fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        let b: mc_contract::Bundle = serde_json::from_value(json(&p)).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        if let Some(plan) = &b.expected.plan {
            mc_contract::check_plan(plan).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        }
        n += 1;
    }
    assert_eq!(n, 252, "expected 252 bundles");
}
