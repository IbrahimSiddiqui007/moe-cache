//! The compute-buffer tables, the long-prompt block and the layout helpers tune() calls (planner/gguf_plan.py), with Python's number rules kept. The tables
//! are copies of Python's: the planner fuzz emits Python's own and a test compares them (tests/oracle.rs tables_equal_python's).

use crate::{Num, Result, add, float_int, int_truediv, mul, py_floordiv, raise, unsupported};
use mc_gguf::{Layout, Meta};
use std::cmp::Ordering;

/// _COMPUTE_MIB: MiB of llama-server's compute buffer by context, then -ub (Flash-Next, our test PC).
pub const COMPUTE_MIB: &[(i128, &[(i128, i128)])] = &[
    (32768, &[(512, 770), (1024, 770), (2048, 990)]),
    (65536, &[(512, 690), (1024, 920), (2048, 1750)]),
    (131072, &[(512, 960), (1024, 1700), (2048, 3150)]),
    (262144, &[(512, 1403), (1024, 2983), (2048, 3979)]),
];
/// _COMPUTE_MIB_NOT_PICKED: measured, never picked by the plan.
pub const COMPUTE_MIB_NOT_PICKED: &[(i128, &[(i128, i128)])] = &[(65536, &[(4096, 4660)]), (131072, &[(2048, 3150)])];
/// _TABLE_RAISE_MIB: cells raised for a shape outside SCALABLE_SHAPES.
pub const TABLE_RAISE_MIB: &[(i128, &[(i128, i128)])] = &[(65536, &[(2048, 1960)])];
/// _ARCH_TABLE_FACTOR
pub const ARCH_TABLE_FACTOR: &[(&str, f64)] = &[("glm5-next", 1.30)];
/// A model shape: (arch, block_count, embedding_length, expert_count, expert_used_count).
pub type Shape = (&'static str, i128, i128, i128, i128);
pub const QWEN35B_SHAPE: Shape = ("qwen35moe", 40, 2048, 256, 8);
pub const QWEN4_35B_SHAPE: Shape = ("qwen4exp", 41, 2048, 256, 8);
pub const SCALABLE_SHAPES: [Shape; 2] = [QWEN35B_SHAPE, QWEN4_35B_SHAPE];
/// _SHAPE_COMPUTE_2048: (context, MiB at -ub 2048) points per shape.
pub const SHAPE_COMPUTE_2048: &[(Shape, &[(i128, i128)])] = &[
    (QWEN35B_SHAPE, &[(8192, 425), (32768, 625), (65536, 845), (131072, 1020), (262144, 1645)]),
    (QWEN4_35B_SHAPE, &[(8192, 665), (32768, 893), (65536, 1562), (131072, 2795)]),
];
/// QWEN35B_DIMS: the attention widths and layer pattern of the file the stock rows were measured on.
pub const QWEN35B_DIMS: &[(&str, i128)] =
    &[("expert_feed_forward_length", 512), ("full_attention_interval", 4), ("head_count", 16), ("head_count_kv", 2), ("key_length", 256), ("value_length", 256)];
pub const SHAPE_FLOOR_MIB: i128 = 256;
pub const SCALE_MARGIN: f64 = 1.10;
pub const SCALE_DOWN_MARGIN: f64 = 1.25;
pub const SMI_GAP_GIB: f64 = 0.40;
pub const SMI_FREE_GAP_GIB: f64 = 0.08;
pub const FLOOR_BLOCK_PAYS_SHARE: f64 = 0.5;
pub const ROOM_GAP_FIRST_START_MIB: i128 = 0;
pub const BLOCK_FULL_CTX: i128 = 32768;
pub const BLOCK_MIN_WEIGHT_SHARE: f64 = 0.25;

fn cell(t: &[(i128, &[(i128, i128)])], k: i128, ub: i128) -> Option<i128> {
    t.iter().find(|r| r.0 == k).and_then(|r| r.1.iter().find(|c| c.0 == ub)).map(|c| c.1)
}

/// The smallest table context >= ctx.
fn key_for(ctx: i128) -> Option<i128> {
    COMPUTE_MIB.iter().map(|r| r.0).find(|k| ctx <= *k)
}

/// Python's max(a, b) / min(a, b) of two numbers: the first one unless the second is strictly larger (smaller).
fn num_cmp(a: Num, b: Num) -> Ordering {
    match (a, b) {
        (Num::Int(x), Num::Int(y)) => x.cmp(&y),
        (Num::Float(x), Num::Int(y)) => float_int_cmp(x, y),
        (Num::Int(x), Num::Float(y)) => float_int_cmp(y, x).reverse(),
        (Num::Float(x), Num::Float(y)) => x.partial_cmp(&y).unwrap_or(Ordering::Equal),
    }
}

fn py_max(a: Num, b: Num) -> Num {
    if num_cmp(b, a) == Ordering::Greater && !is_nan(a) && !is_nan(b) { b } else { a }
}

fn py_min(a: Num, b: Num) -> Num {
    if num_cmp(b, a) == Ordering::Less && !is_nan(a) && !is_nan(b) { b } else { a }
}

fn is_nan(x: Num) -> bool {
    matches!(x, Num::Float(f) if f.is_nan())
}

/// A float against an int, exactly (Python compares them without rounding the int). NaN compares as Equal (no ordering holds; the callers test that apart).
pub fn float_int_cmp(f: f64, i: i128) -> Ordering {
    if f.is_nan() {
        return Ordering::Equal;
    }
    if f >= 1.7014118346046923e38 {
        return Ordering::Greater;
    }
    if f < -1.7014118346046923e38 {
        return Ordering::Less;
    }
    let t = f.trunc() as i128;
    match t.cmp(&i) {
        Ordering::Equal => {
            let fr = f - f.trunc();
            if fr > 0.0 { Ordering::Greater } else if fr < 0.0 { Ordering::Less } else { Ordering::Equal }
        }
        o => o,
    }
}

/// gguf_plan.compute_buffer_mib
pub fn compute_buffer_mib(ctx: i128, ub: i128) -> Option<i128> {
    key_for(ctx).and_then(|k| cell(COMPUTE_MIB, k, ub))
}

/// gguf_plan.compute_buffer_guess_mib: the table cell, or an estimate that errs high (an int or a float).
pub fn compute_buffer_guess_mib(ctx: i128, ub: i128) -> Result<Num> {
    if let Some(b) = compute_buffer_mib(ctx, ub) {
        return Ok(Num::Int(b));
    }
    let known = |k: i128| cell(COMPUTE_MIB, k, ub).filter(|v| *v != 0).or_else(|| cell(COMPUTE_MIB_NOT_PICKED, k, ub));
    if let Some(b) = COMPUTE_MIB.iter().map(|r| r.0).filter(|k| *k >= ctx).find_map(|k| known(k).filter(|v| *v != 0)) {
        return Ok(Num::Int(b));
    }
    let top = COMPUTE_MIB.iter().map(|r| r.0).max().unwrap();
    let ub512 = ub.max(512);
    if ctx > top {
        let row: Vec<(i128, i128)> = COMPUTE_MIB.iter().find(|r| r.0 == top).unwrap().1.iter().copied().filter(|c| c.1 != 0).collect();
        let near = row.iter().min_by_key(|c| (c.0 - ub).abs()).unwrap(); // the first of equal distances, as min over the dict
        let v = mul(Num::Int(near.1), Num::Int(ub512))?;
        let Num::Int(v) = v else { unreachable!() };
        let x = int_truediv(v, near.0)? * ctx as f64 / top as f64;
        return Ok(Num::Float(x));
    }
    let m2048 = COMPUTE_MIB.iter().map(|r| cell(COMPUTE_MIB, r.0, 2048).unwrap_or(0)).max().unwrap();
    let Num::Int(p) = mul(Num::Int(m2048), Num::Int(ub512))? else { unreachable!() };
    let mut b = Num::Float(int_truediv(p, 2048)?);
    let mut larger: Option<i128> = None;
    for (ti, t) in [COMPUTE_MIB, COMPUTE_MIB_NOT_PICKED].into_iter().enumerate() {
        for (k, row) in t {
            if *k < ctx {
                continue;
            }
            // {**_COMPUTE_MIB.get(k, {}), **_COMPUTE_MIB_NOT_PICKED.get(k, {})}: the second table's cell wins for the same -ub
            for (u2, v) in row.iter() {
                let v = if ti == 0 { cell(COMPUTE_MIB_NOT_PICKED, *k, *u2).unwrap_or(*v) } else { *v };
                if *u2 > ub && v != 0 {
                    larger = Some(larger.map_or(v, |l| l.min(v)));
                }
            }
        }
    }
    if let Some(l) = larger {
        b = py_min(b, Num::Int(l));
    }
    Ok(b)
}

/// Python's `shape in SCALABLE_SHAPES` / a dict lookup of the shape: element by element with Python's == (40.0 == 40, True == 1); a list in the shape
/// cannot be hashed (TypeError) where Python hashes it.
pub fn shape_is(sh: &[Option<Meta>], s: &Shape) -> bool {
    let eq_int = |m: &Option<Meta>, v: i128| match m {
        Some(Meta::Int(i)) => *i == v,
        Some(Meta::Bool(b)) => (*b as i128) == v,
        Some(Meta::Float(f)) => float_int_cmp(*f, v) == Ordering::Equal && !f.is_nan(),
        _ => false,
    };
    sh.len() == 5 && matches!(&sh[0], Some(Meta::Str(a)) if a == s.0) && eq_int(&sh[1], s.1) && eq_int(&sh[2], s.2) && eq_int(&sh[3], s.3) && eq_int(&sh[4], s.4)
}

/// `shape in SCALABLE_SHAPES` for model_shape's answer (None: False).
pub fn is_scalable_shape(sh: Option<&[Option<Meta>]>) -> bool {
    sh.is_some_and(|sh| SCALABLE_SHAPES.iter().any(|s| shape_is(sh, s)))
}

fn hashable(sh: &[Option<Meta>]) -> Result<()> {
    if sh.iter().any(|m| matches!(m, Some(Meta::List(_)))) {
        return raise("TypeError", "unhashable type: 'list'");
    }
    Ok(())
}

/// gguf_plan.table_raise_mib
pub fn table_raise_mib(ctx: i128, ub: i128, path: &str) -> Result<Option<i128>> {
    let r = key_for(ctx).and_then(|k| cell(TABLE_RAISE_MIB, k, ub));
    let Some(r) = r else { return Ok(None) };
    // `model_shape(path) not in SCALABLE_SHAPES`: tuple equality, no hashing
    let scalable = mc_gguf::model_shape(path).is_some_and(|sh| SCALABLE_SHAPES.iter().any(|s| shape_is(&sh, s)));
    Ok(if scalable { None } else { Some(r) })
}

/// gguf_plan.arch_table_factor
pub fn arch_table_factor(path: &str) -> Result<f64> {
    let Some(sh) = mc_gguf::model_shape(path) else { return Ok(1.0) };
    match &sh[0] {
        Some(Meta::List(_)) => raise("TypeError", "unhashable type: 'list'"),
        Some(Meta::Str(a)) => Ok(ARCH_TABLE_FACTOR.iter().find(|e| e.0 == a).map_or(1.0, |e| e.1)),
        _ => Ok(1.0),
    }
}

/// gguf_plan.shape_compute_mib(shape, ctx, ub): shape as model_shape gives it (None: unreadable).
pub fn shape_compute_mib(shape: Option<&[Option<Meta>]>, ctx: i128, ub: i128) -> Result<Option<Num>> {
    let Some(sh) = shape else { return Ok(None) };
    hashable(sh)?;
    let Some(pts) = SHAPE_COMPUTE_2048.iter().find(|e| shape_is(sh, &e.0)).map(|e| e.1) else { return Ok(None) };
    if ctx > pts[pts.len() - 1].0 {
        return Ok(None);
    }
    let v = if ctx <= pts[0].0 {
        Num::Int(pts[0].1)
    } else {
        let (a, b) = pts.windows(2).map(|w| (w[0], w[1])).find(|(a, b)| a.0 <= ctx && ctx <= b.0).unwrap();
        let (c0, v0, c1, v1) = (a.0, a.1, b.0, b.1);
        if c0 >= 131072 && c1 > c0 + 65536 {
            Num::Int(v1)
        } else {
            Num::Float(v0 as f64 + int_truediv((v1 - v0) * (ctx - c0), c1 - c0)?)
        }
    };
    let s = match v {
        Num::Int(i) => Num::Float(int_truediv(i.checked_mul(ub).map_or_else(|| unsupported("an integer past i128"), Ok)?, 2048)?),
        Num::Float(x) => Num::Float(x * ub as f64 / 2048.0),
    };
    Ok(Some(py_max(Num::Int(SHAPE_FLOOR_MIB), s)))
}

/// gguf_plan.scaled_compute_mib(mbuf, ub): mbuf as (-ub, compute_mib) pairs of the recorded loads ("compute_mib" missing: leave the pair out).
/// -> (MiB, the measured -ub), or (None, None).
pub fn scaled_compute_mib(mbuf: &[(i128, Num)], ub: i128) -> Result<(Option<Num>, Option<i128>)> {
    let known: Vec<&(i128, Num)> = mbuf.iter().filter(|(_, v)| match v { Num::Int(i) => *i != 0, Num::Float(x) => *x != 0.0 }).collect();
    let Some(&&(m, v)) = known.iter().min_by_key(|e| ((e.0 - ub).abs(), -e.0)) else { return Ok((None, None)) };
    let margin = if m > ub { SCALE_DOWN_MARGIN } else { SCALE_MARGIN };
    let x = match v {
        Num::Int(i) => int_truediv(i.checked_mul(ub).map_or_else(|| unsupported("an integer past i128"), Ok)?, m)? * margin,
        Num::Float(f) => {
            if m == 0 {
                return raise("ZeroDivisionError", "division by zero"); // a recorded -ub of 0: Python's f * ub / m raises
            }
            f * ub as f64 / m as f64 * margin
        }
    };
    Ok((Some(py_max(Num::Int(SHAPE_FLOOR_MIB), Num::Float(x))), Some(m)))
}

/// gguf_plan.qwen35b_dims_ok
pub fn qwen35b_dims_ok(path: &str) -> bool {
    let Some(first) = mc_gguf::shards(path).ok().and_then(|v| v.into_iter().next()) else { return false };
    let Ok(m) = mc_gguf::read_meta(&first) else { return false };
    QWEN35B_DIMS.iter().all(|(k, v)| {
        let x = mc_gguf::get(&m, &format!("qwen35moe.{k}")).or_else(|| mc_gguf::get(&m, &format!("qwen35moe.attention.{k}")));
        match x {
            Some(Meta::Int(i)) => i == v,
            Some(Meta::Bool(b)) => (*b as i128) == *v,
            Some(Meta::Float(f)) => !f.is_nan() && float_int_cmp(*f, *v) == Ordering::Equal,
            _ => false,
        }
    })
}

/// gguf_plan.block_weight_share(ctx); ctx None or 0: the full share.
pub fn block_weight_share(ctx: Option<i128>) -> Result<f64> {
    match ctx {
        Some(c) if c != 0 && c < BLOCK_FULL_CTX => {
            let r = int_truediv(c, BLOCK_FULL_CTX)?;
            Ok(if r > BLOCK_MIN_WEIGHT_SHARE { r } else { BLOCK_MIN_WEIGHT_SHARE })
        }
        _ => Ok(1.0),
    }
}

/// gguf_plan.small_ctx_block(full, weights, ctx, uncounted)
pub fn small_ctx_block(full: f64, weights: f64, ctx: Option<i128>, uncounted: i128) -> Result<f64> {
    let give = (1.0 - block_weight_share(ctx)?) * weights;
    let d = give - uncounted as f64; // float - int: Python rounds the int to the nearest float first, as `as f64` does, for every size
    Ok(full - if d > 0.0 { d } else { 0.0 })
}

/// The mean expert layer of a layout, as Python holds it (the int 0 when there is no expert layer).
fn expert_mean(lay: &Layout) -> Option<f64> {
    lay.expert_bytes_per_layer.filter(|e| *e != 0.0)
}

/// gguf_plan.long_prompt_block_bytes(lay, ub, ctx, uncounted): bytes (the int 0 for a dense model).
pub fn long_prompt_block_bytes(lay: &Layout, ub: i128, ctx: Option<i128>, uncounted: i128) -> Result<Num> {
    let Some(e) = expert_mean(lay) else { return Ok(Num::Int(0)) };
    let full = (if ub > 1024 { 1.6 } else { 1.35 }) * e + ((160 + 256) * 1048576) as f64;
    Ok(Num::Float(small_ctx_block(full, e, ctx, uncounted)?))
}

/// gguf_plan.room_bytes(free, compute_mib, reserve_gb, block)
pub fn room_bytes(free: Num, compute_mib: Num, reserve_gb: f64, block: Num) -> Result<Num> {
    let neg = |x: Num| match x {
        Num::Int(i) => i.checked_neg().map(Num::Int).map_or_else(|| unsupported("an integer past i128"), Ok),
        Num::Float(f) => Ok(Num::Float(-f)),
    };
    let a = add(free, neg(mul(compute_mib, Num::Int(1048576))?)?)?;
    let b = Num::Float(a.f() - reserve_gb * 1e9);
    add(b, neg(block)?)
}

fn num_le0(x: Num) -> bool {
    match x {
        Num::Int(i) => i <= 0,
        Num::Float(f) => f <= 0.0,
    }
}

/// gguf_plan.gpu_layers_that_fit(lay, room)
pub fn gpu_layers_that_fit(lay: &Layout, room: Num) -> Result<i128> {
    let Some(e) = expert_mean(lay) else { return Ok(0) };
    if lay.n_layers == 0 || num_le0(room) {
        return Ok(0);
    }
    let n = lay.n_layers as i128;
    if lay.expert_bytes_by_layer.is_empty() {
        let q = float_int(py_floordiv(room.f(), e)?)?;
        return Ok(q.min(n).max(0));
    }
    let (mut used, mut g) = (0.0f64, 0i128);
    for k in (0..n).rev() {
        used += lay.expert_bytes_by_layer.iter().find(|p| p.0 as i128 == k).map_or(0, |p| p.1) as f64;
        let over = match room {
            Num::Int(r) => float_int_cmp(used, r) == Ordering::Greater,
            Num::Float(r) => used > r,
        };
        if over {
            break;
        }
        g += 1;
    }
    Ok(g)
}

/// gguf_plan.gpu_fixed_weights_bytes(lay, skip_mtp)
pub fn gpu_fixed_weights_bytes(lay: &Layout, skip_mtp: bool) -> i128 {
    lay.other_bytes as i128 - lay.cpu_only_bytes as i128 - if skip_mtp { lay.mtp_other_bytes as i128 } else { 0 }
}

/// gguf_plan.skip_mtp_head(lay, mtp, head_loaded), head_loaded a known answer (Python also takes a function it calls only when needed).
pub fn skip_mtp_head(lay: &Layout, mtp: bool, head_loaded: bool) -> bool {
    if mtp || lay.mtp_other_bytes == 0 {
        return !mtp;
    }
    !head_loaded
}

/// gguf_plan.loaded_layout(lay, mtp, head_loaded)
pub fn loaded_layout(lay: &Layout, mtp: bool, head_loaded: bool) -> Result<Layout> {
    if lay.mtp_blocks != 0 && skip_mtp_head(lay, mtp, head_loaded) {
        let top = lay.n_layers.checked_sub(lay.mtp_blocks as u128).map_or_else(|| unsupported("more MTP blocks than layers"), Ok)?;
        let mut l = lay.clone();
        l.n_layers = top;
        l.mtp_blocks = 0;
        l.expert_bytes_by_layer.retain(|p| p.0 < top);
        return Ok(l);
    }
    Ok(lay.clone())
}

/// gguf_plan.smi_gap_gib(free_source)
pub fn smi_gap_gib(free_source: Option<&str>) -> f64 {
    if free_source == Some("nvidia-smi-free") { SMI_FREE_GAP_GIB } else { SMI_GAP_GIB }
}

/// Python's str.strip() of an ASCII string: space, \t \n \v \f \r and \x1c-\x1f.
pub(crate) fn py_strip(s: &str) -> &str {
    s.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\x0b' | '\x0c' | '\r' | '\x1c'..='\x1f'))
}

/// float()'s own stripping of an ASCII string: space, \t \n \v \f \r only (float("\x1f2") raises ValueError; str.strip() removes \x1f).
fn py_float_strip(s: &str) -> &str {
    s.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\x0b' | '\x0c' | '\r'))
}

/// Python's float(s) of a string: surrounding whitespace, a sign, inf / infinity / nan in any case, digits with single underscores between them, a
/// decimal point, an exponent. None where Python raises ValueError. Non-ASCII text (Python takes Unicode digits and spaces): Unsupported.
pub fn py_float_parse(s: &str) -> Result<Option<f64>> {
    if !s.is_ascii() {
        return unsupported("float() of a string with non-ASCII characters");
    }
    let t = py_float_strip(s);
    let b = t.as_bytes();
    for (i, c) in b.iter().enumerate() {
        if *c == b'_' && !(i > 0 && b[i - 1].is_ascii_digit() && i + 1 < b.len() && b[i + 1].is_ascii_digit()) {
            return Ok(None);
        }
    }
    let u: String = t.chars().filter(|c| *c != '_').collect();
    let body = u.strip_prefix(['+', '-']).unwrap_or(&u);
    let word = body.to_ascii_lowercase();
    if matches!(word.as_str(), "inf" | "infinity" | "nan") {
        let v = if word == "nan" { f64::NAN } else { f64::INFINITY };
        return Ok(Some(if u.starts_with('-') { -v } else { v }));
    }
    // a decimal: digits, at most one point, at least one digit, then an optional exponent with digits
    let (mant, exp) = match body.find(['e', 'E']) {
        Some(i) => (&body[..i], Some(&body[i + 1..])),
        None => (body, None),
    };
    let ok_mant = !mant.is_empty() && mant.chars().filter(|c| *c == '.').count() <= 1 && mant.chars().all(|c| c.is_ascii_digit() || c == '.') && mant.chars().any(|c| c.is_ascii_digit());
    let ok_exp = exp.is_none_or(|e| {
        let d = e.strip_prefix(['+', '-']).unwrap_or(e);
        !d.is_empty() && d.chars().all(|c| c.is_ascii_digit())
    });
    if !(ok_mant && ok_exp) {
        return Ok(None);
    }
    Ok(u.parse::<f64>().ok())
}

/// gguf_plan.floor_block_pays_share() with MOE_CACHE_FLOOR_BLOCK_SHARE's value (None: unset).
pub fn floor_block_pays_share(env: Option<&str>) -> Result<f64> {
    let v = env.unwrap_or("");
    if !v.is_ascii() {
        return unsupported("an environment value with non-ASCII characters");
    }
    let v = py_strip(v);
    let f = if v.is_empty() {
        FLOOR_BLOCK_PAYS_SHARE
    } else {
        match py_float_parse(v)? {
            Some(f) => f,
            None => return Ok(FLOOR_BLOCK_PAYS_SHARE),
        }
    };
    if !f.is_finite() {
        return Ok(FLOOR_BLOCK_PAYS_SHARE);
    }
    let m = if f > 0.0 { f } else { 0.0 };
    Ok(if m < 1.0 { m } else { 1.0 })
}

/// gguf_plan.room_gap_first_start_mib() with MOE_CACHE_ROOM_GAP_MIB's value (None: unset).
pub fn room_gap_first_start_mib(env: Option<&str>) -> Result<f64> {
    let v = env.unwrap_or("");
    if !v.is_ascii() {
        return unsupported("an environment value with non-ASCII characters");
    }
    let f = if py_strip(v).is_empty() {
        ROOM_GAP_FIRST_START_MIB as f64
    } else {
        py_float_parse(v)?.unwrap_or(ROOM_GAP_FIRST_START_MIB as f64)
    };
    if !f.is_finite() {
        return Ok(ROOM_GAP_FIRST_START_MIB as f64);
    }
    let m = if f > 0.0 { f } else { 0.0 };
    Ok(if 4096.0 < m { 4096.0 } else { m })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_parse_as_python() {
        // float(s) in Python 3.15: None where it raises ValueError
        for (s, want) in [("1_0", Some(10.0)), ("1__0", None), ("_1", None), ("1_", None), ("1e1_0", Some(1e10)), (" +.5 ", Some(0.5)), ("5.", Some(5.0)),
                          (".", None), ("e5", None), ("1e", None), ("0x1", None), ("-iNfInItY", Some(f64::NEG_INFINITY)), ("in_f", None), ("", None), ("1.5e-3", Some(1.5e-3)), ("\x1f2\x0b", None), ("\x0b2\x0c", Some(2.0)), ("\x1c2", None), ("1._5", None)] {
            assert_eq!(py_float_parse(s).unwrap(), want, "{s:?}");
        }
        assert!(py_float_parse("nan").unwrap().unwrap().is_nan());
        // str.strip() first, then float(): the \x1c-\x1f strip happens only where Python strips the text itself
        assert_eq!(floor_block_pays_share(Some("\x1f0.25\x1c")).unwrap(), 0.25);
        assert_eq!(room_gap_first_start_mib(Some("\x1f600")).unwrap(), ROOM_GAP_FIRST_START_MIB as f64); // v.strip() is not empty, float(v) raises
        assert_eq!(room_gap_first_start_mib(Some(" 600\t")).unwrap(), 600.0);
    }

    #[test]
    fn float_int_compares_exactly() {
        assert_eq!(float_int_cmp(9007199254740992.0, 9007199254740993), Ordering::Less); // 2^53 against 2^53 + 1: Python says less
        assert_eq!(float_int_cmp(-0.5, 0), Ordering::Less);
        assert_eq!(float_int_cmp(3.0, 3), Ordering::Equal);
    }
}
