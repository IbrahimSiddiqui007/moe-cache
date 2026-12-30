//! The committed sample plans (contract/samples, 5 of the 268 golden runs) and facts files parse into the v1 types and round-trip field-identically.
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
    // critic b6568ea4 F5: in CI the bundles are required (a silent skip would read as a pass); locally the test is skipped without MC_BUNDLES
    let Ok(dir) = std::env::var("MC_BUNDLES") else {
        assert!(std::env::var("CI").is_err() || cfg!(windows), "CI is set but MC_BUNDLES is not: run tests/launch_plan_contract_test.py --emit DIR first");
        eprintln!("emitted_bundles: skipped (no MC_BUNDLES)");
        return;
    };
    // the run counts come from _manifest.json, written by the same --emit run, so a re-frozen contract needs no edit here
    let manifest = json(&PathBuf::from(&dir).join("_manifest.json"));
    let want = manifest["runs"].as_u64().expect("_manifest.json has no run count (re-run tests/launch_plan_contract_test.py --emit DIR)");
    let mut n: u64 = 0;
    for e in fs::read_dir(&dir).unwrap() {
        let p = e.unwrap().path();
        if p.file_name().and_then(|f| f.to_str()).is_some_and(|f| f.starts_with('_')) {
            continue;
        }
        let b: mc_contract::Bundle = serde_json::from_value(json(&p)).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        if let Some(plan) = &b.expected.plan {
            mc_contract::check_plan(plan).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        }
        // the interleaved stream holds exactly the two recorded streams (what a Rust run will be compared on)
        let joined = |st: &[(String, String)], tag: &str| st.iter().filter(|(t, _)| t == tag).map(|(_, x)| x.as_str()).collect::<String>();
        assert_eq!(joined(&b.dry_run.stream, "out"), b.dry_run.stdout, "{}: dry-run stream vs stdout", p.display());
        assert_eq!(joined(&b.dry_run.stream, "err"), b.dry_run.stderr, "{}: dry-run stream vs stderr", p.display());
        assert_eq!(joined(&b.expected.stream, "out"), b.expected.stdout, "{}: plan-json stream vs stdout", p.display());
        n += 1;
    }
    assert!(n > 0, "no bundles in MC_BUNDLES");
    assert_eq!(n, want, "{n} bundles, but _manifest.json says {want} runs");
}
