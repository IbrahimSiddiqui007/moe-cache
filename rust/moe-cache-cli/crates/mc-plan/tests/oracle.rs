//! The planner against the Python planner. With MC_GGUF=DIR (tests/launch_plan_contract_test.py --emit-gguf DIR) the built-in reader is compared on
//! every reader fixture; with MC_FUZZ=DIR (--emit-fuzz DIR SEED N) the reader on every fuzz header and plan_info on every fuzz case, field by field,
//! floats by their bits. A missing variable fails the test: it never skips.

use mc_gguf::Meta;
use mc_plan::tables::{self, Shape};
use mc_plan::{KvOne, KvType, Machine, Num, PlanArgs, PyErr};
use serde_json::{Value, json};
use std::fs;

fn float(x: f64) -> Value {
    if x.is_nan() { json!({"f": "nan"}) } else { json!({"f": format!("{:016x}", x.to_bits())}) }
}

fn int(i: i128) -> Value {
    if let Ok(v) = i64::try_from(i) {
        json!(v)
    } else if let Ok(v) = u64::try_from(i) {
        json!(v)
    } else {
        json!(format!("int past u64: {i}"))
    }
}

fn meta(v: &Meta) -> Value {
    match v {
        Meta::Int(i) => int(*i),
        Meta::Float(x) => float(*x),
        Meta::Bool(b) => json!(b),
        Meta::Str(s) => json!(s),
        Meta::List(l) => Value::Array(l.iter().map(meta).collect()),
    }
}

fn err(e: &PyErr, mask: &dyn Fn(&str) -> String) -> Value {
    json!({"err": e.class, "msg": mask(&e.msg)})
}

fn dec_float(v: &Value) -> f64 {
    match v["f"].as_str().expect("a float as {\"f\": hex}") {
        "nan" => f64::NAN,
        h => f64::from_bits(u64::from_str_radix(h, 16).expect("hex bits")),
    }
}

/// os.path.join's separator: the paths are built as the Python oracle built them, so the masked texts match.
const SEP: &str = if cfg!(windows) { "\\" } else { "/" };

/// The oracle folder: $var, or os.path.join($var, sub).
fn oracle_dir(var: &str, sub: Option<&str>) -> String {
    let d = std::env::var(var).unwrap_or_else(|_| panic!("{var} is not set: run tests/launch_plan_contract_test.py first (this test needs its fixtures and never skips)"));
    let d = d.trim_end_matches(['/', '\\']).to_string();
    match sub {
        Some(s) => format!("{d}{SEP}{s}"),
        None => d,
    }
}

fn mini_diffs(dir: &str, bad: &mut Vec<String>) -> usize {
    let mask = |t: &str| mask_dir(t, dir);
    let o: Value = serde_json::from_str(&fs::read_to_string(format!("{dir}/oracle.json")).expect("no oracle.json")).expect("not JSON");
    let mut n = 0;
    for fx in o["fixtures"].as_array().expect("no fixtures") {
        let Some(want) = fx.get("mini") else { continue };
        let name = fx["file"].as_str().expect("fixture without a file name");
        let got = match mc_plan::mini_gguf(&format!("{dir}{SEP}{name}")) {
            Ok(r) => json!({"ok": {
                "fields": r.fields.iter().map(|(k, v)| json!([k, meta(v)])).collect::<Vec<_>>(),
                "tensors": r.tensors.iter().map(|(k, s)| json!([k, int(*s)])).collect::<Vec<_>>(),
            }}),
            Err(e) => err(&e, &mask),
        };
        n += 1;
        if &got != want {
            let s = |v: &Value| v.to_string().chars().take(300).collect::<String>();
            bad.push(format!("mini {name}: rust {} python {}", s(&got), s(want)));
        }
    }
    n
}

fn mini_check(dir: &str, at_least: usize) {
    let mut bad = Vec::new();
    let n = mini_diffs(dir, &mut bad);
    for l in &bad {
        eprintln!("  DIFF {l}");
    }
    assert!(n >= at_least, "only {n} reader cases in {dir}");
    assert!(bad.is_empty(), "{} of {n} reader cases differ from Python", bad.len());
    eprintln!("mini reader: {n} headers equal to Python");
}

#[test]
#[cfg_attr(windows, ignore = "the reader fixtures (fake trees, shell scripts) are emitted by the Linux CI job; the fuzz headers run here too")]
fn mini_reader_fixtures_match_python() {
    mini_check(&oracle_dir("MC_GGUF", None), 100);
}

#[test]
fn mini_reader_fuzz_headers_match_python() {
    let dir = oracle_dir("MC_FUZZ", Some("fuzz"));
    let models = fuzz_full(&dir)["models"].as_u64().expect("no model count") as usize;
    mini_check(&dir, models); // every random header, each split part its own file
}

#[test]
fn plan_info_matches_python() {
    let dir = oracle_dir("MC_FUZZ", Some("fuzz"));
    let mask = |t: &str| mask_dir(t, &dir);
    let o = fuzz_full(&dir);
    let home = format!("{dir}{SEP}home");
    let cases = o["cases"].as_array().expect("no cases");
    let mut bad = Vec::new();
    let mut read = 0;
    for (i, c) in cases.iter().enumerate() {
        let p = &c["plan_info"];
        // the machine the case gives (the oracle's stubbed readers), or none: then a read is a harness bug
        let m = &p["machine"];
        let given = !m.is_null();
        read += usize::from(given);
        let smi = given.then(|| (!m["smi_free"].is_null()).then(|| dec_float(&m["smi_free"]))).flatten();
        let amd = given.then(|| m["amd_free"].as_i64().map(|v| v as i128)).flatten();
        let mem = given.then(|| m["mem_avail"].as_i64().map(|v| v as i128)).flatten(); // never null: plan.py always gives a figure now (a stub gives one too)
        let (s, am, me) = (move || if given { smi } else { panic!("case {i}: nvidia-smi read with no machine given") },
                           move || if given { amd } else { panic!("case {i}: the AMD files read with no machine given") },
                           move || if given { mem } else { panic!("case {i}: free RAM read with no machine given") });
        let mach = Machine { smi_free: &s, amd_free: &am, mem_avail: &me, home: Some(&home) };
        let a = PlanArgs {
            model: format!("{dir}{SEP}{}", c["model"].as_str().expect("no model")),
            ctx: p["ctx"].as_i64().expect("ctx") as i128,
            kv: p["kv"].as_str().expect("kv").to_string(),
            mtp: p["mtp"].as_bool().expect("mtp"),
            vram_gib: (!p["vram_gib"].is_null()).then(|| dec_float(&p["vram_gib"])),
            ram_gib: (!p["ram_gib"].is_null()).then(|| dec_float(&p["ram_gib"])),
            profile: p["profile"].as_str().map(String::from),
        };
        let got = match mc_plan::plan_info(&a, &mach) {
            Ok(r) => json!({"ok": {
                "arch": mask(&r.arch), "layers": int(r.layers), "experts": int(r.experts), "used": int(r.used), "expert_MB": float(r.expert_mb),
                "gpu_expert_layers": int(r.gpu_expert_layers), "n_cpu_moe": int(r.n_cpu_moe), "predicted_vram_GiB": float(r.predicted_vram_gib),
                "free_vram_GiB": float(r.free_vram_gib), "cpu_experts_GiB": float(r.cpu_experts_gib), "ram_available_GiB": float(r.ram_available_gib),
                "cache_GiB": float(r.cache_gib), "cache_holds_all_cpu_experts": r.cache_holds_all_cpu_experts, "note": r.note,
                "env": r.env.iter().map(|(k, v)| (k.clone(), json!(mask(v)))).collect::<serde_json::Map<_, _>>(),
                "command": r.command.iter().map(|s| json!(mask(s))).collect::<Vec<_>>(),
            }}),
            Err(e) => err(&e, &mask),
        };
        if got != c["plan_info_out"] {
            bad.push(format!("case {i} ({}): rust {got} python {}", c["model"], c["plan_info_out"]));
        }
    }
    for l in &bad {
        eprintln!("  DIFF {l}");
    }
    assert_eq!(cases.len() as u64, o["n"].as_u64().expect("no case count"), "cases.json holds fewer cases than it says");
    assert!(read >= cases.len() / 10, "only {read} cases read the machine");
    assert!(bad.is_empty(), "{} of {} plan_info cases differ from Python", bad.len(), cases.len());
    eprintln!("plan_info: {} fuzz cases equal to Python ({read} of them read the stubbed machine)", cases.len());
}

/// The fuzz's cases.json, refused unless it is the full CI size (10000 cases on 100 headers or more; a smaller emit is no check).
fn fuzz_full(dir: &str) -> Value {
    let o: Value = serde_json::from_str(&fs::read_to_string(format!("{dir}{SEP}cases.json")).expect("no cases.json")).expect("not JSON");
    let n = o["n"].as_u64().expect("no case count");
    assert!(n >= 10000, "only {n} fuzz cases: the check needs the CI size, 10000");
    assert!(o["models"].as_u64().expect("no model count") >= n / 100, "fewer random headers than one per 100 cases");
    o
}

/// The oracle's mask: the JSON-escaped folder first (Windows backslashes doubled, as a repr() of the path shows them), then the plain one.
fn mask_dir(t: &str, dir: &str) -> String {
    let esc = serde_json::to_string(dir).expect("a folder name");
    t.replace(&esc[1..esc.len() - 1], "<DIR>").replace(dir, "<DIR>")
}

fn kv_one(v: &Value) -> KvOne {
    match v {
        Value::Bool(b) => KvOne::Flag(*b),
        Value::String(s) => KvOne::Name(s.clone()),
        other => panic!("a KV type part that is neither a bool nor a name: {other}"),
    }
}

fn num_or_none(r: mc_plan::Result<Option<Num>>, mask: &dyn Fn(&str) -> String) -> Value {
    match r {
        Ok(None) => json!({"ok": null}),
        Ok(Some(Num::Int(i))) => json!({"ok": int(i)}),
        Ok(Some(Num::Float(x))) => json!({"ok": float(x)}),
        Err(e) => err(&e, mask),
    }
}

#[test]
fn kv_matches_python() {
    let dir = oracle_dir("MC_FUZZ", Some("fuzz"));
    let mask = |t: &str| mask_dir(t, &dir);
    let o = fuzz_full(&dir);
    let cases = o["cases"].as_array().expect("no cases");
    let mut bad = Vec::new();
    let mut n = 0;
    for (i, c) in cases.iter().enumerate() {
        let Some(k) = c.get("kv") else { continue };
        n += 1;
        let model = format!("{dir}{SEP}{}", c["model"].as_str().expect("no model"));
        let kv = match &k["kv_q8"] {
            Value::Array(p) => KvType::Pair(kv_one(&p[0]), kv_one(&p[1])),
            v => KvType::One(kv_one(v)),
        };
        let ctx = k["ctx"].as_i64().expect("ctx") as i128;
        let got = json!({
            "kv_bytes": num_or_none(mc_plan::kv_bytes(&model, ctx, &kv, k["n_seq"].as_i64().expect("n_seq") as i128, k["ub"].as_i64().map(|u| u as i128),
                                                      k["swa_full"].as_bool().expect("swa_full")), &mask),
            "kv_or_flat": num_or_none(mc_plan::kv_or_flat(&model, ctx, &kv).map(Some), &mask),
        });
        if got != c["kv_out"] {
            bad.push(format!("case {i} ({}): rust {got} python {}", c["model"], c["kv_out"]));
        }
    }
    for l in &bad {
        eprintln!("  DIFF {l}");
    }
    assert_eq!(n, cases.len(), "a fuzz case without its kv outputs");
    assert!(bad.is_empty(), "{} of {n} kv cases differ from Python", bad.len());
    eprintln!("kv: {n} fuzz cases equal to Python");
}

fn num(x: Num) -> Value {
    match x {
        Num::Int(i) => int(i),
        Num::Float(f) => float(f),
    }
}

/// A number the oracle wrote: an int, or a float as {"f": bits}.
fn dec_num(v: &Value) -> Num {
    if v.is_object() { Num::Float(dec_float(v)) } else { Num::Int(v.as_i64().expect("a number") as i128) }
}

fn res<T>(r: mc_plan::Result<T>, ok: impl Fn(T) -> Value, mask: &dyn Fn(&str) -> String) -> Value {
    match r {
        Ok(v) => json!({"ok": ok(v)}),
        Err(e) => err(&e, mask),
    }
}

fn shape(s: Shape) -> Vec<Option<Meta>> {
    vec![Some(Meta::Str(s.0.to_string())), Some(Meta::Int(s.1)), Some(Meta::Int(s.2)), Some(Meta::Int(s.3)), Some(Meta::Int(s.4))]
}

#[test]
fn tables_equal_pythons() {
    // the drift guard: the Rust copies of gguf_plan's tables and constants against the ones the oracle's Python holds
    let dir = oracle_dir("MC_FUZZ", Some("fuzz"));
    let o = fuzz_full(&dir);
    let t = &o["tables"];
    let rows = |tb: &[(i128, &[(i128, i128)])]| json!(tb.iter().map(|(k, r)| json!([int(*k), r.iter().map(|(u, v)| json!([int(*u), int(*v)])).collect::<Vec<_>>()])).collect::<Vec<_>>());
    let sh = |s: &Shape| json!([s.0, int(s.1), int(s.2), int(s.3), int(s.4)]);
    let mine = json!({
        "compute_mib": rows(tables::COMPUTE_MIB), "compute_mib_not_picked": rows(tables::COMPUTE_MIB_NOT_PICKED), "table_raise_mib": rows(tables::TABLE_RAISE_MIB),
        "arch_table_factor": tables::ARCH_TABLE_FACTOR.iter().map(|(a, f)| json!([a, float(*f)])).collect::<Vec<_>>(),
        "shape_compute_2048": tables::SHAPE_COMPUTE_2048.iter().map(|(s, p)| json!([sh(s), p.iter().map(|(c, v)| json!([int(*c), int(*v)])).collect::<Vec<_>>()])).collect::<Vec<_>>(),
        "scalable_shapes": tables::SCALABLE_SHAPES.iter().map(sh).collect::<Vec<_>>(),
        "qwen35b_dims": tables::QWEN35B_DIMS.iter().map(|(k, v)| json!([k, int(*v)])).collect::<Vec<_>>(),
        "numbers": {"_SHAPE_FLOOR_MIB": int(tables::SHAPE_FLOOR_MIB), "SCALE_MARGIN": float(tables::SCALE_MARGIN), "SCALE_DOWN_MARGIN": float(tables::SCALE_DOWN_MARGIN),
                    "SMI_GAP_GIB": float(tables::SMI_GAP_GIB), "SMI_FREE_GAP_GIB": float(tables::SMI_FREE_GAP_GIB), "FLOOR_BLOCK_PAYS_SHARE": float(tables::FLOOR_BLOCK_PAYS_SHARE),
                    "ROOM_GAP_FIRST_START_MIB": int(tables::ROOM_GAP_FIRST_START_MIB), "BLOCK_FULL_CTX": int(tables::BLOCK_FULL_CTX),
                    "BLOCK_MIN_WEIGHT_SHARE": float(tables::BLOCK_MIN_WEIGHT_SHARE)},
    });
    assert_eq!(&mine, t, "the Rust tables differ from gguf_plan.py's");
}

#[test]
fn table_helpers_match_python() {
    let dir = oracle_dir("MC_FUZZ", Some("fuzz"));
    let mask = |t: &str| mask_dir(t, &dir);
    let o = fuzz_full(&dir);
    let cases = o["cases"].as_array().expect("no cases");
    let mut bad = Vec::new();
    for (i, c) in cases.iter().enumerate() {
        let b = &c["tbl"];
        let model = format!("{dir}{SEP}{}", c["model"].as_str().expect("no model"));
        let (ctx, ub) = (b["ctx"].as_i64().expect("ctx") as i128, b["ub"].as_i64().expect("ub") as i128);
        let flag = |k: &str| b[k].as_bool().expect("a flag");
        let shp: Option<Vec<Option<Meta>>> = match b["shape"].as_str().expect("shape") {
            "model" => mc_gguf::model_shape(&model),
            "qwen35b" => Some(shape(tables::QWEN35B_SHAPE)),
            "qwen4" => Some(shape(tables::QWEN4_35B_SHAPE)),
            _ => Some(shape(("qwen35moe", 40, 2048, 256, 9))),
        };
        let mbuf: Vec<(i128, Num)> = b["mbuf"].as_object().expect("mbuf").iter()
            .filter_map(|(u, v)| v.get("compute_mib").map(|m| (u.parse::<i128>().expect("a -ub key"), dec_num(m)))).collect();
        let lay = || mc_gguf::model_layout(&model).map_err(PyErr::from);
        let opt_int = |v: Option<i128>| v.map_or(Value::Null, int);
        let got = json!({
            "compute_buffer_mib": json!({"ok": opt_int(tables::compute_buffer_mib(ctx, ub))}),
            "compute_buffer_guess_mib": res(tables::compute_buffer_guess_mib(ctx, ub), num, &mask),
            "table_raise_mib": res(tables::table_raise_mib(ctx, ub, &model), opt_int, &mask),
            "arch_table_factor": res(tables::arch_table_factor(&model), float, &mask),
            "shape_compute_mib": res(tables::shape_compute_mib(shp.as_deref(), ctx, ub), |v| v.map_or(Value::Null, num), &mask),
            "scaled_compute_mib": res(tables::scaled_compute_mib(&mbuf, ub), |(v, m)| json!([v.map_or(Value::Null, num), opt_int(m)]), &mask),
            "qwen35b_dims_ok": json!({"ok": tables::qwen35b_dims_ok(&model)}),
            "block_weight_share": res(tables::block_weight_share(Some(ctx)), float, &mask),
            "long_prompt_block_bytes": res(lay().and_then(|l| tables::long_prompt_block_bytes(&l, ub, (ctx != 0).then_some(ctx), b["uncounted"].as_i64().expect("uncounted") as i128)), num, &mask),
            "room_bytes": res(tables::room_bytes(dec_num(&b["free"]), dec_num(&b["compute_mib"]), dec_float(&b["reserve_gb"]), dec_num(&b["block"])), num, &mask),
            "gpu_layers_that_fit": res(lay().and_then(|l| tables::gpu_layers_that_fit(&l, dec_num(&b["room"]))), int, &mask),
            "gpu_fixed_weights_bytes": res(lay().map(|l| tables::gpu_fixed_weights_bytes(&l, flag("skip"))), int, &mask),
            "skip_mtp_head": res(lay().map(|l| tables::skip_mtp_head(&l, flag("mtp"), flag("head_loaded"))), |v| json!(v), &mask),
            "loaded_layout": res(lay().and_then(|l| tables::loaded_layout(&l, flag("mtp"), flag("head_loaded"))),
                                 |l| json!({"n_layers": int(l.n_layers as i128), "mtp_blocks": l.mtp_blocks,
                                            "by_layer": l.expert_bytes_by_layer.iter().map(|p| (p.0.to_string(), int(p.1 as i128))).collect::<serde_json::Map<String, Value>>()}), &mask),
            "smi_gap_gib": json!({"ok": float(tables::smi_gap_gib(b["free_source"].as_str()))}),
            "floor_block_pays_share": res(tables::floor_block_pays_share(b["env_share"].as_str()), float, &mask),
            "room_gap_first_start_mib": res(tables::room_gap_first_start_mib(b["env_gap"].as_str()), float, &mask),
            "sum_floats": json!({"ok": num(mc_plan::py_sum_floats(b["floats"].as_array().expect("floats").iter().map(dec_float)))}),
        });
        if got != c["tbl_out"] {
            let keys: Vec<&String> = got.as_object().unwrap().keys().filter(|k| got[k.as_str()] != c["tbl_out"][k.as_str()]).collect();
            bad.push(format!("case {i} ({}): {}", c["model"],
                             keys.iter().map(|k| format!("{k}: rust {} python {}", got[k.as_str()], c["tbl_out"][k.as_str()])).collect::<Vec<_>>().join("; ")));
        }
    }
    for l in bad.iter().take(40) {
        eprintln!("  DIFF {l}");
    }
    assert!(bad.is_empty(), "{} of {} table-helper cases differ from Python (the first 40 listed)", bad.len(), cases.len());
    eprintln!("tables: {} fuzz cases equal to Python", cases.len());
}
