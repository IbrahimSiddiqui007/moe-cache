//! moe-cache launcher, Rust port (LAUNCHER-1747 Track A). A.1 scaffold: `--version` and `contract-check`; the Python launcher (bin/moe_cache.py) is the
//! source of truth until the cut-over rule in CONTRACT.md holds. No async runtime, no work at start beyond reading argv.
use std::process::ExitCode;

const VERSION: &str = env!("MOE_CACHE_VERSION");

fn usage() -> &'static str {
    "moe-cache (Rust preview, launch-plan contract v1)\n\
     \x20 moe-cache --version                 print the version (line 1 bare, as the Python launcher prints it)\n\
     \x20 moe-cache contract-check FILE...    check plan JSON files (--plan-json output) or golden bundles (tests/launch_plan_contract_test.py --emit)\n\
     \x20                                     against contract v1: typed parse + field-identical round trip"
}

fn contract_check(files: &[String]) -> ExitCode {
    if files.is_empty() {
        eprintln!("contract-check: no files");
        return ExitCode::from(2);
    }
    let (mut ok, mut bad) = (0usize, 0usize);
    for f in files {
        let r = std::fs::read_to_string(f).map_err(|e| e.to_string()).and_then(|t| serde_json::from_str::<serde_json::Value>(&t).map_err(|e| e.to_string())).and_then(|v| {
            if v.get("contract").is_some() {
                let b: mc_contract::Bundle = serde_json::from_value(v).map_err(|e| format!("not a v1 bundle: {e}"))?;
                if b.contract != mc_contract::CONTRACT_VERSION {
                    return Err(format!("bundle is contract {}", b.contract));
                }
                match &b.expected.plan {
                    Some(p) => mc_contract::check_plan(p).map(|_| ()),
                    None if b.expected.rc.unwrap_or(0) != 0 => Ok(()),
                    None => Err("rc 0 and no plan".into()),
                }
            } else {
                mc_contract::check_plan(&v).map(|_| ())
            }
        });
        match r {
            Ok(()) => ok += 1,
            Err(e) => {
                bad += 1;
                println!("  FAIL {f}: {e}");
            }
        }
    }
    println!("{ok} of {} files keep contract v1", ok + bad);
    if bad == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--version" | "-V" | "version") => {
            println!("moe-cache {VERSION}");
            ExitCode::SUCCESS
        }
        Some("contract-check") => contract_check(&args[1..]),
        Some("-h" | "--help") => {
            println!("{}", usage());
            ExitCode::SUCCESS
        }
        _ => {
            println!("{}", usage());
            ExitCode::FAILURE
        }
    }
}
