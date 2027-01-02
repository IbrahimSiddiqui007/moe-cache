//! The planner against the Python planner. With MC_GGUF=DIR (tests/launch_plan_contract_test.py --emit-gguf DIR) the built-in reader is compared on
//! every reader fixture; with MC_FUZZ=DIR (--emit-fuzz DIR SEED N) the reader on every fuzz header and plan_info, the KV and table helpers and tune on every fuzz case, field by field,
//! floats by their bits. A missing variable fails the test: it never skips.

use mc_gguf::Meta;
use mc_plan::tables::{self, Shape};
use mc_plan::{KvOne, KvType, Machine, Measured, Num, PlanArgs, PyErr, Raw, Tune, TuneArgs};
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
                    "BLOCK_MIN_WEIGHT_SHARE": float(tables::BLOCK_MIN_WEIGHT_SHARE), "SMALL_OUTPUTS_BUILD": int(mc_plan::tune::SMALL_OUTPUTS_BUILD),
                    "STOCK_ROW_MIN_FREE": float(mc_plan::tune::STOCK_ROW_MIN_FREE), "PLAN_RULE_DEFAULT_ON": mc_plan::tune::PLAN_RULE_DEFAULT_ON,
                    "BLOCK_HEADROOM_MIN_MIB": int(mc_plan::tune::BLOCK_HEADROOM_MIN_MIB)},
        "floor_block_wins": mc_plan::tune::FLOOR_BLOCK_WINS.to_vec(),
        "prompt_gain": mc_plan::tune::PROMPT_GAIN.iter().map(|(u, g)| json!([int(*u), float(*g)])).collect::<Vec<_>>(),
        "compute_table_label": mc_plan::tune::COMPUTE_TABLE_LABEL,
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

/// The key order of each case's tune measured["buffers"] (Python's dict order decides which load gives the KV figure; serde_json's map is sorted).
fn buffer_orders(dir: &str) -> Vec<Vec<String>> {
    use serde::de::{Deserializer, IgnoredAny, MapAccess, Visitor};
    struct Keys(Vec<String>);
    impl<'de> serde::Deserialize<'de> for Keys {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            struct V;
            impl<'de> Visitor<'de> for V {
                type Value = Keys;
                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("an object")
                }
                fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<Keys, A::Error> {
                    let mut k = Vec::new();
                    while let Some((key, _)) = m.next_entry::<String, IgnoredAny>()? {
                        k.push(key);
                    }
                    Ok(Keys(k))
                }
            }
            d.deserialize_map(V)
        }
    }
    #[derive(serde::Deserialize)]
    struct Meas {
        buffers: Option<Keys>,
    }
    #[derive(serde::Deserialize)]
    struct TuneIn {
        measured: Option<Meas>,
    }
    #[derive(serde::Deserialize)]
    struct Case {
        tune: TuneIn,
    }
    #[derive(serde::Deserialize)]
    struct All {
        cases: Vec<Case>,
    }
    let all: All = serde_json::from_str(&fs::read_to_string(format!("{dir}{SEP}cases.json")).expect("no cases.json")).expect("not JSON");
    all.cases.into_iter().map(|c| c.tune.measured.and_then(|m| m.buffers).map_or_else(Vec::new, |k| k.0)).collect()
}

fn opt_num(v: &Value) -> Option<Num> {
    if v.is_null() { None } else { Some(dec_num(v)) }
}

fn tune_args(t: &Value, env: &Value, order: &[String]) -> TuneArgs {
    const KNOWN: [&str; 19] = ["ctx", "free", "kv_q8", "want_cache", "reserve_gb", "ub", "long_prompt", "plugin", "free_source", "mtp", "keep_ub", "cut_block", "llama_build",
                               "floor_ncmoe", "floor_ub_max", "measured", "mtp_head_loaded", "stock_row_ok", "mtp_draft_ub"];
    for k in t.as_object().expect("tune args").keys() {
        assert!(KNOWN.contains(&k.as_str()), "a tune argument this port has no field for: {k}");
    }
    let mut a = TuneArgs::new();
    let b = |k: &str, d: bool| t.get(k).map_or(d, |v| v.as_bool().expect("a flag"));
    let oi = |k: &str| t.get(k).and_then(|v| v.as_i64()).map(|x| x as i128);
    a.ctx = oi("ctx").unwrap_or(8192);
    a.free = t.get("free").and_then(opt_num);
    a.kv_q8 = match t.get("kv_q8") {
        None => a.kv_q8,
        Some(Value::Array(p)) => KvType::Pair(kv_one(&p[0]), kv_one(&p[1])),
        Some(v) => KvType::One(kv_one(v)),
    };
    a.want_cache = b("want_cache", true);
    if let Some(r) = t.get("reserve_gb") {
        a.reserve_gb = dec_float(r);
    }
    a.ub = oi("ub");
    a.long_prompt = b("long_prompt", false);
    a.plugin = b("plugin", true);
    a.free_source = t.get("free_source").and_then(|v| v.as_str()).map(String::from);
    a.mtp = b("mtp", false);
    a.keep_ub = b("keep_ub", false);
    a.cut_block = b("cut_block", true);
    a.llama_build = oi("llama_build");
    a.floor_ncmoe = oi("floor_ncmoe");
    a.floor_ub_max = oi("floor_ub_max");
    a.mtp_head_loaded = b("mtp_head_loaded", false);
    a.stock_row_ok = b("stock_row_ok", false);
    a.mtp_draft_ub = oi("mtp_draft_ub");
    let e = |k: &str| env.get(k).and_then(|v| v.as_str()).map(String::from);
    for k in env.as_object().map(|o| o.keys().cloned().collect::<Vec<_>>()).unwrap_or_default() {
        assert!(["MOE_CACHE_PREFILL_NO_LAYER_LOSS", "MOE_CACHE_ROOM_GAP_MIB", "MOE_CACHE_FLOOR_BLOCK_SHARE", "MOE_CACHE_PLAN_RULE", "MOE_CACHE_FLOOR_KEEPS_BLOCK"].contains(&k.as_str()), "an environment value tune does not read: {k}");
    }
    a.env = mc_plan::TuneEnv { plan_rule: e("MOE_CACHE_PLAN_RULE"), prefill_no_layer_loss: e("MOE_CACHE_PREFILL_NO_LAYER_LOSS"), room_gap_mib: e("MOE_CACHE_ROOM_GAP_MIB"),
                               floor_block_share: e("MOE_CACHE_FLOOR_BLOCK_SHARE"), floor_keeps_block: e("MOE_CACHE_FLOOR_KEEPS_BLOCK") };
    if let Some(m) = t.get("measured").filter(|m| !m.is_null()) {
        const MKEYS: [&str; 12] = ["non_expert_mib", "gap_mib", "gap_mib_at", "gap_mib_how", "draft_mib", "drafts", "drafts_shared_compute", "twin", "miss",
                                   "miss_by_ub", "miss_weights", "buffers"];
        for k in m.as_object().expect("measured").keys() {
            assert!(MKEYS.contains(&k.as_str()), "a measured key the fuzz is not meant to give: {k}");
        }
        // through the caller's boundary (Measured::from_raw), buffers in the case's own key order; inside a buffer every read is by key, so serde's
        // sorted maps are fine there. A float is the oracle's {"f": hex} object.
        fn raw(v: &Value) -> Raw {
            match v {
                Value::Null => Raw::None,
                Value::Bool(b) => Raw::Bool(*b),
                Value::String(s) => Raw::Str(s.clone()),
                Value::Array(l) => Raw::List(l.iter().map(raw).collect()),
                Value::Object(o) if o.len() == 1 && o.contains_key("f") => Raw::Num(dec_num(v)),
                Value::Object(o) => Raw::Map(o.iter().map(|(k, v)| (k.clone(), raw(v))).collect()),
                other => Raw::Num(dec_num(other)),
            }
        }
        let bufs = &m["buffers"];
        let mut top: Vec<(String, Raw)> = MKEYS[..11].iter().filter_map(|k| m.get(*k).map(|v| (k.to_string(), raw(v)))).collect();
        if !bufs.is_null() {
            top.push(("buffers".into(), Raw::Map(order.iter().map(|u| {
                let e = bufs[u.as_str()].as_object().expect("a buffer");
                (u.clone(), Raw::Map(e.iter().map(|(k, v)| (k.clone(), raw(v))).collect()))
            }).collect())));
        }
        a.measured = Some(Measured::from_raw(&top).expect("the boundary refused a fuzz case"));
    }
    a
}

fn tune_json(t: &Tune) -> Value {
    let mut o = serde_json::Map::new();
    let put = |o: &mut serde_json::Map<String, Value>, k: &str, v: Value| {
        o.insert(k.to_string(), v);
    };
    put(&mut o, "n_cpu_moe", int(t.n_cpu_moe));
    put(&mut o, "ub", int(t.ub));
    put(&mut o, "gpu_cache_mib", int(t.gpu_cache_mib));
    put(&mut o, "why", json!(t.why));
    put(&mut o, "inputs", Value::Array(t.inputs.iter().map(|r| json!({"setting": r.setting, "value": int(r.value), "source": r.source, "why": r.why})).collect()));
    if let Some(r) = &t.rest {
        if let Some(p) = &r.pin_room {
            put(&mut o, "block_room_by_cpu_layers", Value::Array(p.block_room_by_cpu_layers.iter().map(|x| int(*x)).collect()));
            put(&mut o, "block_mib", int(p.block_mib));
            put(&mut o, "block_off_under_mib", int(p.block_off_under_mib));
        }
        if let Some(f) = &r.floor {
            put(&mut o, "floor_block_mib", int(f.floor_block_mib));
            put(&mut o, "floor_ncmoe", int(f.floor_ncmoe));
            put(&mut o, "floor_block_off", json!(f.floor_block_off));
            put(&mut o, "floor_block_forecast", json!(f.floor_block_forecast));
            put(&mut o, "floor_give_back", int(f.floor_give_back));
        }
        for (k, v) in [("block_cost_layers", r.block_cost_layers), ("kv_mib", r.kv_mib), ("block_cap_mib", r.block_cap_mib), ("loop_bias_mib", r.loop_bias_mib),
                       ("gap_mib", r.gap_mib), ("static_n_cpu_moe", r.static_n_cpu_moe), ("room_mib", r.room_mib), ("cache_room_mib", r.cache_room_mib),
                       ("hard_room_mib", r.hard_room_mib)] {
            put(&mut o, k, int(v));
        }
        put(&mut o, "compute_mib", r.compute_mib.map_or(Value::Null, num));
        put(&mut o, "plugin", json!(r.plugin));
        if let Some(n) = &r.compute_note {
            put(&mut o, "compute_note", json!(n));
        }
        if let Some(n) = &r.record_miss {
            put(&mut o, "record_miss", json!(n));
        }
        if let Some(b) = r.block_mib {
            put(&mut o, "block_mib", int(b));
        }
        if let Some(u) = r.ub_fit {
            put(&mut o, "ub_fit", int(u));
        }
        if r.ub_nofit {
            put(&mut o, "ub_nofit", json!(true));
        }
        if let Some(u) = &r.ub_over {
            put(&mut o, "ub_over", json!({"over_mib": int(u.over_mib), "fit": u.fit.map_or(Value::Null, int), "draft_mib": int(u.draft_mib),
                                          "draft_what": u.draft_what, "block_mib": int(u.block_mib)}));
        }
    }
    Value::Object(o)
}

#[test]
fn tune_matches_python() {
    let dir = oracle_dir("MC_FUZZ", Some("fuzz"));
    let mask = |t: &str| mask_dir(t, &dir);
    let o = fuzz_full(&dir);
    let cases = o["cases"].as_array().expect("no cases");
    let orders = buffer_orders(&dir);
    assert_eq!(orders.len(), cases.len());
    let (mut bad, mut unsupported) = (Vec::new(), 0);
    for (i, c) in cases.iter().enumerate() {
        let model = format!("{dir}{SEP}{}", c["model"].as_str().expect("no model"));
        let a = tune_args(&c["tune"], &c["tune_env"], &orders[i]);
        let got = res(mc_plan::tune(&model, &a), |t| tune_json(&t), &mask);
        if got.get("err").and_then(|e| e.as_str()) == Some("Unsupported") {
            unsupported += 1;
        }
        if got != c["tune_out"] {
            let keys: Vec<String> = match (got.get("ok").and_then(|v| v.as_object()), c["tune_out"].get("ok").and_then(|v| v.as_object())) {
                (Some(g), Some(p)) => g.keys().chain(p.keys()).filter(|k| g.get(*k) != p.get(*k)).cloned().collect::<std::collections::BTreeSet<_>>().into_iter()
                    .map(|k| format!("{k}: rust {} python {}", g.get(&k).unwrap_or(&Value::Null), p.get(&k).unwrap_or(&Value::Null))).collect(),
                _ => vec![format!("rust {got} python {}", c["tune_out"])],
            };
            bad.push(format!("case {i} ({}): {}", c["model"], keys.join("; ")));
        }
    }
    for l in &bad {
        eprintln!("  DIFF {l}");
    }
    assert!(bad.is_empty(), "{} of {} tune cases differ from Python ({unsupported} of them Unsupported)", bad.len(), cases.len());
    eprintln!("tune: {} fuzz cases equal to Python", cases.len());
}

/// A value the Python side wrote with gguf_build.enc (floats as {"f": bits}), as the Raw tree the port reads.
fn raw_of(v: &Value) -> Raw {
    match v {
        Value::Null => Raw::None,
        Value::Bool(b) => Raw::Bool(*b),
        Value::String(s) => Raw::Str(s.clone()),
        Value::Array(l) => Raw::List(l.iter().map(raw_of).collect()),
        Value::Object(o) if o.len() == 1 && o.contains_key("f") => Raw::Num(dec_num(v)),
        Value::Object(o) => Raw::Map(o.iter().map(|(k, v)| (k.clone(), raw_of(v))).collect()),
        other => Raw::Num(dec_num(other)),
    }
}

/// A Raw answer written as the contract test's lk_enc writes Python's (gguf_build.enc; a dict keyed by ints as {"int_keys": [[k, v], ...]}).
fn enc_raw(v: &Raw) -> Value {
    match v {
        Raw::None => Value::Null,
        Raw::Bool(b) => json!(b),
        Raw::Num(n) => num(*n),
        Raw::Str(s) => json!(s),
        Raw::List(l) => Value::Array(l.iter().map(enc_raw).collect()),
        Raw::Map(m) => Value::Object(m.iter().map(|(k, v)| (k.clone(), enc_raw(v))).collect()),
        Raw::Dict(m) if m.is_empty() => json!({}),
        Raw::Dict(m) => json!({"int_keys": m.iter().map(|(k, v)| json!([enc_raw(k), enc_raw(v)])).collect::<Vec<_>>()}),
    }
}

fn opt_str(v: &Value) -> Option<String> {
    v.as_str().map(str::to_string)
}

fn kv_arg(v: &Value) -> KvType {
    match v {
        Value::Array(p) => KvType::Pair(kv_one(&p[0]), kv_one(&p[1])),
        other => KvType::One(kv_one(other)),
    }
}

#[test]
fn lookup_matches_python() {
    use mc_plan::lookup::{FitProbe, LookupArgs, lookup, read_store};
    let dir = oracle_dir("MC_FUZZ", Some("fuzz"));
    let o = fuzz_full(&dir);
    let lk = &o["lookup"];
    let stores: Vec<mc_plan::Result<Raw>> = lk["stores"].as_array().expect("no stores").iter().map(|s| {
        if let Some(h) = s.get("hex").and_then(Value::as_str) {
            let b: Vec<u8> = (0..h.len()).step_by(2).map(|i| u8::from_str_radix(&h[i..i + 2], 16).expect("hex")).collect();
            read_store(Some(&b))
        } else {
            match s["text"].as_str() {
                Some(t) => read_store(Some(t.as_bytes())),
                None => read_store(None),
            }
        }
    }).collect();
    let queries = lk["queries"].as_array().expect("no queries");
    assert!(queries.len() as u64 >= o["n"].as_u64().expect("n"), "fewer lookups than planner cases");
    let mut bad = Vec::new();
    for (i, q) in queries.iter().enumerate() {
        let a = &q["args"];
        let args = LookupArgs {
            machine: a["machine"].as_str().expect("machine").into(), build: a["build"].as_str().expect("build").into(), model: a["model"].as_str().expect("model").into(),
            ctx: a["ctx"].as_i64().expect("ctx") as i128, ub: a["ub"].as_i64().map(i128::from), kv: kv_arg(&a["kv"]), engine: a["engine"].as_str().expect("engine").into(),
            mtp: a["mtp"].as_bool().expect("mtp"), free_source: opt_str(&a["free_source"]), draft_ub: a["draft_ub"].as_i64().map(i128::from),
            base: opt_str(&a["base"]), fa: opt_str(&a["fa"]), patches: raw_of(&a["patches"]), other_build_fit: q["env"].as_str() != Some("0"),
        };
        let fit = &q["fit"];
        let calls = std::cell::Cell::new(0u64);
        let mut probe = || {
            calls.set(calls.get() + 1);
            if fit.get("raise").is_some() {
                FitProbe::Raised
            } else {
                FitProbe::Returned(fit["ret"].as_array().map(|t| t.iter().map(raw_of).collect()))
            }
        };
        let got = stores[q["store"].as_u64().expect("store") as usize].clone().and_then(|d| lookup(&d, &args, if fit.is_null() { None } else { Some(&mut probe) }));
        let got = match got {
            Ok(r) => {
                let keys: Vec<Value> = match &r { Raw::Map(m) => m.iter().map(|(k, _)| json!(k)).collect(), _ => vec![] };
                json!({"ok": enc_raw(&r), "keys": keys})
            }
            Err(e) => json!({"err": e.class, "msg": e.msg}),
        };
        if got != q["out"] || calls.get() != q["fit_calls"].as_u64().expect("fit_calls") {
            bad.push(format!("query {i} (store {}): rust {got} ({} probe calls) python {} ({} probe calls)", q["store"], calls.get(), q["out"], q["fit_calls"]));
        }
    }
    for l in &bad {
        eprintln!("  DIFF {l}");
    }
    assert!(bad.is_empty(), "{} of {} lookups differ from Python", bad.len(), queries.len());
    eprintln!("lookup: {} fuzz lookups equal to Python", queries.len());
}

#[test]
fn measured_loads_match_python() {
    use mc_plan::lookup::{FitProbe, LoadsArgs, StoreFile, measured_loads};
    let dir = oracle_dir("MC_FUZZ", Some("fuzz"));
    let mask = |t: &str| mask_dir(t, &dir);
    let o = fuzz_full(&dir);
    let lk = &o["lookup"];
    let files: Vec<Option<Vec<u8>>> = lk["stores"].as_array().expect("no stores").iter().map(|s| {
        if let Some(h) = s.get("hex").and_then(Value::as_str) {
            Some((0..h.len()).step_by(2).map(|i| u8::from_str_radix(&h[i..i + 2], 16).expect("hex")).collect())
        } else {
            s["text"].as_str().map(|t| t.as_bytes().to_vec())
        }
    }).collect();
    let cases = lk["loads"].as_array().expect("no measured_loads cases");
    assert!(cases.len() as u64 >= o["n"].as_u64().expect("n") / 5, "fewer measured_loads cases than a fifth of the planner cases");
    let (mut bad, mut tuned) = (Vec::new(), 0);
    for (i, c) in cases.iter().enumerate() {
        let a = &c["args"];
        let flag = |k: &str| a[k].as_bool().unwrap_or_else(|| panic!("no {k}"));
        let text = |k: &str| a[k].as_str().unwrap_or_else(|| panic!("no {k}")).to_string();
        let args = LoadsArgs {
            record_on: flag("record_on"), vram_user: flag("vram_user"), gid: text("gid"), build: text("build"), model_id: text("model_id"),
            ctx: a["ctx"].as_i64().expect("ctx") as i128, kv: kv_arg(&a["kv"]), plugin: flag("plugin"), mtp: flag("mtp"), ub_asked: opt_str(&a["ub_asked"]),
            free_source: opt_str(&a["free_source"]), draft_ub: a["draft_ub"].as_i64().map(i128::from), fa: opt_str(&a["fa"]), base: text("base"),
            patches: raw_of(&a["patches"]), floor_twin: flag("floor_twin"), other_build_fit: c["env"].as_str() != Some("0"),
        };
        let fit = &c["fit"];
        let calls = std::cell::RefCell::new(Vec::new());
        let mut probe = |ub: i128| {
            calls.borrow_mut().push(json!(ub as i64));
            if fit.get("raise").is_some() {
                FitProbe::Raised
            } else {
                FitProbe::Returned(fit["ret"].as_array().map(|t| t.iter().map(raw_of).collect()))
            }
        };
        let use_probe = !flag("exact") && flag("fit_probe") && !fit.is_null();
        let store = match &files[c["store"].as_u64().expect("store") as usize] {
            Some(b) => StoreFile::Bytes(b),
            None => StoreFile::Missing,
        };
        let r = measured_loads(store, &args, if use_probe { Some(&mut probe) } else { None });
        let got = match &r {
            Ok(m) => {
                let keys: Vec<Value> = match m { Raw::Map(m) => m.iter().map(|(k, _)| json!(k)).collect(), _ => vec![] };
                json!({"ok": enc_raw(m), "keys": keys})
            }
            Err(e) => json!({"err": e.class, "msg": e.msg}),
        };
        let calls = Value::Array(calls.into_inner());
        if got != c["out"] || calls != c["fit_calls"] {
            bad.push(format!("case {i} (store {}): rust {got} (probe {calls}) python {} (probe {})", c["store"], c["out"], c["fit_calls"]));
            continue;
        }
        if let (Some(t), Ok(Raw::Map(m))) = (c.get("tune"), &r) {
            let mut ta = TuneArgs::new();
            ta.ctx = t["ctx"].as_i64().expect("ctx") as i128;
            ta.free = Some(Num::Int(t["free"].as_i64().expect("free") as i128));
            ta.plugin = t["plugin"].as_bool().expect("plugin");
            ta.mtp = t["mtp"].as_bool().expect("mtp");
            ta.kv_q8 = args.kv.clone();
            let model = format!("{dir}{SEP}{}", c["model"].as_str().expect("model"));
            let out = match Measured::from_raw(m) {
                Ok(me) => {
                    ta.measured = Some(me);
                    res(mc_plan::tune(&model, &ta), |t| tune_json(&t), &mask)
                }
                Err(e) => err(&e, &mask),
            };
            tuned += 1;
            if out != c["tune_out"] {
                bad.push(format!("case {i} end to end ({}): rust {out} python {}", c["model"], c["tune_out"]));
            }
        }
    }
    for l in &bad {
        eprintln!("  DIFF {l}");
    }
    assert!(bad.is_empty(), "{} of {} measured_loads cases differ from Python", bad.len(), cases.len());
    assert!(tuned >= cases.len() / 10, "only {tuned} end-to-end tune cases");
    eprintln!("measured_loads: {} fuzz cases equal to Python, {tuned} of them planned by tune end to end", cases.len());
}

#[test]
fn net_matches_python() {
    // the argument helpers, the value-flag and patch-read tables and message_names against the same run's Python (the fuzz's "net" part, not pinned)
    use mc_plan::net;
    let dir = oracle_dir("MC_FUZZ", Some("fuzz"));
    let o = fuzz_full(&dir);
    let t = &o["net"]["tables"];
    assert_eq!(t["llama_value_flags"], json!(net::LLAMA_VALUE_FLAGS), "LLAMA_VALUE_FLAGS differs from bin/moe_cache_llama_flags.py's (a llama.cpp pin bump: regenerate net.rs's copy)");
    assert_eq!(t["patch_read"], json!(net::PATCH_READ), "PATCH_READ differs from bin/njae_env.py's");
    let cases = o["net"]["cases"].as_array().expect("no net cases");
    let strs = |v: &Value| -> Vec<String> { v.as_array().expect("a list").iter().map(|s| s.as_str().expect("text").to_string()).collect() };
    let mut bad = Vec::new();
    for (i, c) in cases.iter().enumerate() {
        let (extra, names) = (strs(&c["extra"]), strs(&c["names"]));
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let split = net::split_equals_flags(&extra);
        let mine = json!({"split": split, "pos": net::flag_positions(&split), "pos_raw": net::flag_positions(&extra), "after": net::arg_after(&split, &names),
                          "after_raw": net::arg_after(&extra, &names), "said": net::message_names(c["text"].as_str().expect("text"))});
        for k in ["split", "pos", "pos_raw", "after", "after_raw", "said"] {
            if mine[k] != c[k] {
                bad.push(format!("case {i} {k}: rust {} python {} (extra {})", mine[k], c[k], c["extra"]));
            }
        }
    }
    for b in bad.iter().take(20) {
        eprintln!("  {b}");
    }
    assert!(bad.is_empty(), "{} net answers differ from Python", bad.len());
    assert!(cases.len() >= 1000, "only {} net cases", cases.len());
    eprintln!("net: {} fuzz cases equal to Python", cases.len());
}

#[test]
fn lan_rules_match_python() {
    // the LAN address rules and the --lan stage against the same run's Python (the fuzz's "net" addrs and lan parts)
    use mc_plan::net;
    let dir = oracle_dir("MC_FUZZ", Some("fuzz"));
    let o = fuzz_full(&dir);
    let strs = |v: &Value| -> Vec<String> { v.as_array().expect("a list").iter().map(|s| s.as_str().expect("text").to_string()).collect() };
    let opt_s = |v: &Value| v.as_str().map(String::from);
    let mut bad = Vec::new();
    let ad = o["net"]["addrs"].as_array().expect("no address cases");
    for (i, c) in ad.iter().enumerate() {
        let a = c["addr"].as_str().expect("addr");
        let book = strs(&c["addrs"]);
        let (p, e) = net::pick_address(&book, c["want"].as_str());
        let mine = json!({"classify": net::classify(a), "loopback_host": net::is_loopback_host(a), "pick": [p, e],
                          "bind": net::check_bind(a, &book, false), "bind_public": net::check_bind(a, &book, true)});
        for k in ["classify", "loopback_host", "pick", "bind", "bind_public"] {
            if mine[k] != c[k] {
                bad.push(format!("address case {i} {k}: rust {} python {} (addr {:?})", mine[k], c[k], a));
            }
        }
    }
    let ln = o["net"]["lan"].as_array().expect("no --lan cases");
    for (i, c) in ln.iter().enumerate() {
        let opt = net::LanOpt { lan: c["opt"]["lan"].as_bool().expect("lan"), lan_address: opt_s(&c["opt"]["lan_address"]), allow_public: c["opt"]["allow_public"].as_bool().expect("allow_public") };
        let mut extra = strs(&c["extra"]);
        let addrs = net::lan_addrs_hook(c["lan_addrs"].as_str().expect("lan_addrs"));
        let got = match net::lan_stage(&opt, &mut extra, &addrs, c["host_env"].as_str()) {
            Ok(a) => json!({"ok": a, "extra": extra}),
            Err(e) => json!({"exit": e, "extra": extra}),
        };
        if got != c["out"] {
            bad.push(format!("--lan case {i}: rust {got} python {} (opt {}, extra {}, host_env {}, lan_addrs {})", c["out"], c["opt"], c["extra"], c["host_env"], c["lan_addrs"]));
        }
    }
    for b in &bad {
        eprintln!("  {b}");
    }
    assert!(bad.is_empty(), "{} LAN answers differ from Python", bad.len());
    assert!(ad.len() >= 2000 && ln.len() >= 1000, "only {} address and {} --lan cases", ad.len(), ln.len());
    eprintln!("lan: {} address and {} --lan fuzz cases equal to Python", ad.len(), ln.len());
}

#[test]
fn api_key_stage_matches_python() {
    // api_key_stage against the same run's Python (the fuzz's "net" keys part; the key store stubbed the same way on both sides)
    use mc_plan::net;
    let dir = oracle_dir("MC_FUZZ", Some("fuzz"));
    let o = fuzz_full(&dir);
    let strs = |v: &Value| -> Vec<String> { v.as_array().expect("a list").iter().map(|s| s.as_str().expect("text").to_string()).collect() };
    let ks = o["net"]["keys"].as_array().expect("no api key cases");
    let mut bad = Vec::new();
    for (i, c) in ks.iter().enumerate() {
        let port = match &c["opt"]["port"] {
            Value::Number(n) => n.to_string(),
            p => p.as_str().expect("port").to_string(),
        };
        let opt = net::KeyOpt { api_key: c["opt"]["api_key"].as_str().map(String::from), agent: c["opt"]["agent"].as_bool().expect("agent"),
                                project: c["opt"]["project"].as_bool().expect("project"), lan: c["opt"]["lan"].as_bool().expect("lan"), port };
        let stored = c["stored"].as_str().expect("stored");
        let env = net::KeyEnv { key_file: "/k/api.key", stored, env_host: c["host_env"].as_str(), cors_env: c["cors_env"].as_bool().expect("cors_env"),
                                dry: c["dry"].as_bool().expect("dry") };
        let mut extra = strs(&c["extra"]);
        let mut made = false;
        let mut notes = net::Notes::default();
        let (k, ke) = net::api_key_stage(&opt, &mut extra, c["lan_addr"].as_str(), &env, &mut || { made = true; "made-key-1".to_string() }, &mut notes);
        let got = json!({"api_key": k, "key_env": ke.iter().map(|(a, b)| json!([a, b])).collect::<Vec<_>>(), "extra": extra, "made": made,
                         "said": notes.0.iter().map(|(t, e)| json!([t, e])).collect::<Vec<_>>()});
        if got != c["out"] {
            bad.push(format!("api key case {i}: rust {got} python {} (opt {}, extra {}, host_env {}, stored {stored:?})", c["out"], c["opt"], c["extra"], c["host_env"]));
        }
    }
    for b in bad.iter().take(40) {
        eprintln!("  {b}");
    }
    assert!(bad.is_empty(), "{} api key answers differ from Python", bad.len());
    assert!(ks.len() >= 1000, "only {} api key cases", ks.len());
    eprintln!("api key: {} fuzz cases equal to Python", ks.len());
}
