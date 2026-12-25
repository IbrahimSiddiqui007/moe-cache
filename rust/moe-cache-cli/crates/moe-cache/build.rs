// The version has one source: VERSION in bin/moe_cache.py (tools/set_version.sh fills it in). MOE_CACHE_VERSION overrides it for a build outside the checkout.
use std::{env, fs, path::Path};

fn main() {
    let py = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../bin/moe_cache.py");
    println!("cargo:rerun-if-changed={}", py.display());
    println!("cargo:rerun-if-env-changed=MOE_CACHE_VERSION");
    let v = env::var("MOE_CACHE_VERSION").ok().or_else(|| {
        fs::read_to_string(&py).ok()?.lines().find_map(|l| {
            let rest = l.strip_prefix("VERSION = \"")?;
            Some(rest[..rest.find('"')?].to_string())
        })
    });
    let v = v.expect("no VERSION = \"...\" line in bin/moe_cache.py and no MOE_CACHE_VERSION");
    println!("cargo:rustc-env=MOE_CACHE_VERSION={v}");
}
