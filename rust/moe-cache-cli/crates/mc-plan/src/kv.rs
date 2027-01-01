//! The KV cache size from the header (planner/gguf_plan.py kv_elems, kv_bytes, loop_kv_bytes, _mla_kv_bytes, swa_layers, swa_kv_bytes, _kv_or_flat), with
//! Python's number rules kept. An exception Python raises here is not caught there either (only the header read is): it is part of the answer.

use crate::{Num, Result, add, hnum, int_floordiv, int_of, is_int, mul, py_floordiv, py_int, py_str, raise, slice_bounds, truthy};
use mc_gguf::Meta;

/// One KV type as the planner holds it: False / True (f16 / q8_0) or a llama.cpp type name.
#[derive(Debug, Clone, PartialEq)]
pub enum KvOne {
    Flag(bool),
    Name(String),
}

/// A KV type: one type for K and V, or a (K, V) pair.
#[derive(Debug, Clone, PartialEq)]
pub enum KvType {
    One(KvOne),
    Pair(KvOne, KvOne),
}

/// KV_ELEM_BY_NAME: bytes per value of llama.cpp's -ctk / -ctv types.
fn by_name(t: &str) -> Option<f64> {
    Some(match t {
        "f16" | "bf16" => 2.0,
        "f32" => 4.0,
        "q8_0" => 34.0 / 32.0,
        "q5_1" => 24.0 / 32.0,
        "q5_0" => 22.0 / 32.0,
        "q4_1" => 20.0 / 32.0,
        "q4_0" | "iq4_nl" => 18.0 / 32.0,
        _ => return None,
    })
}

fn one(t: &KvOne) -> f64 {
    match t {
        KvOne::Name(s) => by_name(s).unwrap_or(2.0), // "q4_0" is 18/32 in both tables; a name not in the table counts as f16 (errs high)
        KvOne::Flag(b) => if *b { 34.0 / 32.0 } else { 2.0 },
    }
}

/// gguf_plan.kv_elems: (bytes per K value, bytes per V value).
pub fn kv_elems(kv: &KvType) -> (f64, f64) {
    match kv {
        KvType::One(t) => (one(t), one(t)),
        KvType::Pair(k, v) => (one(k), one(v)),
    }
}

/// A header number for arithmetic (a bool counts as an int). A str or list operand: every product below meets a float (a str or list times an int
/// repeats it, and the next product with a float raises), so Python's text is "can't multiply sequence by non-int of type 'float'" (the fuzz's odd
/// headers show it). None: the class is Python's, the text is not (owed: Python names the other operand's type).
fn n(v: Option<&Meta>) -> Result<Num> {
    match v {
        Some(Meta::Int(i)) => Ok(Num::Int(*i)),
        Some(Meta::Bool(b)) => Ok(Num::Int(*b as i128)),
        Some(Meta::Float(x)) => Ok(Num::Float(*x)),
        Some(Meta::Str(_) | Meta::List(_)) => raise("TypeError", "can't multiply sequence by non-int of type 'float'"),
        _ => raise("TypeError", "unsupported operand type for the KV arithmetic (a header value that is not a number)"),
    }
}

/// k_len / v_len / kvh as Python holds them: the header value itself (converted only where an arithmetic uses it) or a computed number.
#[derive(Clone, Copy)]
enum Kl<'a> {
    M(&'a Meta),
    N(Num),
}

impl Kl<'_> {
    fn truthy(self) -> bool {
        match self {
            Kl::M(m) => truthy(Some(m)),
            Kl::N(x) => num_truthy(x),
        }
    }
    /// gguf_plan.hnum of the value (a computed number is one)
    fn is_num(self) -> bool {
        match self {
            Kl::M(m) => hnum(Some(m)),
            Kl::N(_) => true,
        }
    }
    fn num(self) -> Result<Num> {
        match self {
            Kl::M(m) => n(Some(m)),
            Kl::N(x) => Ok(x),
        }
    }
}

/// `x or alt` where x is a header value.
fn kl_or<'a>(x: Option<&'a Meta>, alt: Kl<'a>) -> Kl<'a> {
    if truthy(x) { Kl::M(x.unwrap()) } else { alt }
}

/// k_len * ek + v_len * ev
fn per_value(k: Kl, v: Kl, ek: f64, ev: f64) -> Result<Num> {
    add(mul(k.num()?, Num::Float(ek))?, mul(v.num()?, Num::Float(ev))?)
}

/// `a or b` of two header values.
fn or<'a>(a: Option<&'a Meta>, b: Option<&'a Meta>) -> Option<&'a Meta> {
    if truthy(a) { a } else { b }
}

/// a - b of two header integers, Unsupported past i128 (Python's ints have no limit)
fn isub(a: i128, b: i128) -> Result<i128> {
    a.checked_sub(b).map_or_else(|| crate::unsupported("an integer past i128"), Ok)
}

fn sub(a: Num, b: Num) -> Result<Num> {
    add(a, match b {
        Num::Int(i) => Num::Int(i.checked_neg().map_or_else(|| crate::unsupported("an integer past i128"), Ok)?),
        Num::Float(x) => Num::Float(-x),
    })
}

fn floordiv(a: Num, b: Num) -> Result<Num> {
    match (a, b) {
        (Num::Int(x), Num::Int(y)) => Ok(Num::Int(int_floordiv(x, y)?)),
        _ => Ok(Num::Float(py_floordiv(a.f(), b.f())?)),
    }
}

fn num_truthy(v: Num) -> bool {
    match v {
        Num::Int(i) => i != 0,
        Num::Float(x) => x != 0.0,
    }
}

/// Python's int(x or 0) of a header value.
fn int_or0(v: Option<&Meta>) -> Result<i128> {
    if truthy(v) { py_int(v) } else { Ok(0) }
}

/// gguf_plan.main_blocks: blocks - nextn, or None unless 0 <= nextn <= blocks <= LLAMA_MAX_LAYERS (512), checked
/// before the subtraction: a negative nextn made the derived count larger than the capped block count (a zero-window Gemma 3 header then built per-layer lists
/// that long), one past blocks a zero or negative estimate. A NextN count stored as text, a list or a bool is not modelled (None); a number is
/// read as Python's int(nextn or 0).
pub(crate) fn main_blocks(blocks: i128, nextn: Option<&Meta>) -> Result<Option<i128>> {
    if truthy(nextn) && !hnum(nextn) {
        return Ok(None);
    }
    let nx = int_or0(nextn)?;
    Ok(if 0 <= nx && nx <= blocks && blocks <= 512 { Some(blocks - nx) } else { None })
}

/// Python's sum() of floats from Python 3.12 on (the shipped 3.15.3): it starts at int 0 (an empty sum is the int 0), the first float makes 0 + x, and the
/// rest are added with Neumaier's compensation, the compensation added at the end when it is not zero and finite.
pub fn py_sum_floats(items: impl IntoIterator<Item = f64>) -> Num {
    let mut it = items.into_iter();
    let Some(first) = it.next() else { return Num::Int(0) };
    let mut f = 0.0 + first;
    let mut c = 0.0f64;
    for x in it {
        let t = f + x;
        if f.abs() >= x.abs() {
            c += (f - t) + x;
        } else {
            c += (x - t) + f;
        }
        f = t;
    }
    if c != 0.0 && c.is_finite() {
        f += c;
    }
    Num::Float(f)
}

/// The header of the first shard, as gguf_plan.read_meta(shards(path)[0]) gives it; None when Python's try block fails.
fn header(path: &str) -> Option<Vec<(String, Meta)>> {
    let first = mc_gguf::shards(path).ok().and_then(|v| v.into_iter().next())?;
    mc_gguf::read_meta(&first).ok()
}

struct G<'a> {
    m: &'a [(String, Meta)],
    arch: String,
}

impl G<'_> {
    fn g(&self, k: &str) -> Option<&Meta> {
        mc_gguf::get(self.m, &format!("{}.{k}", self.arch))
    }
}

fn int_gt(v: Option<&Meta>, x: i128) -> bool {
    is_int(v) && int_of(v.unwrap()) > x
}

/// ceil to a multiple of 256: -(-(x) // 256) * 256
fn pad256(x: i128) -> Result<i128> {
    Ok(-int_floordiv(-x, 256)? * 256)
}

/// gguf_plan.loop_kv_bytes
fn loop_kv_bytes(g: &G, blocks: Option<&Meta>, kv_list: Option<&[i128]>, ctx: i128, kv: &KvType, n_seq: i128, ub: Option<i128>, swa_full: bool) -> Result<Option<Num>> {
    let (cnt, ls, le, win, pat) = (g.g("loop.count"), g.g("loop.start"), g.g("loop.end"), g.g("attention.sliding_window"), g.g("attention.sliding_window_pattern"));
    let pat = match pat {
        Some(Meta::List(p)) => p,
        _ => return Ok(None),
    };
    let kl = match kv_list {
        Some(l) if !l.is_empty() => l,
        _ => return Ok(None),
    };
    if !(int_gt(cnt, 1) && is_int(ls) && is_int(le) && is_int(blocks)) {
        return Ok(None);
    }
    let (cnt, ls, le, blocks) = (int_of(cnt.unwrap()), int_of(ls.unwrap()), int_of(le.unwrap()), int_of(blocks.unwrap()));
    if !(0 <= ls && ls < le && le <= blocks && int_gt(win, 0) && pat.len() as i128 >= blocks && kl.len() as i128 >= blocks) {
        return Ok(None);
    }
    let win = int_of(win.unwrap());
    let k_len = kl_or(g.g("attention.key_length"), Kl::N(Num::Int(0)));
    let v_len = kl_or(g.g("attention.value_length"), k_len);
    let e = g.g("embedding_length");
    if !k_len.truthy() || !k_len.is_num() || !v_len.is_num() || (truthy(e) && !hnum(e)) {
        return Ok(None);
    }
    let (ek, ev) = kv_elems(kv);
    let swa_cells = if swa_full {
        ctx
    } else {
        let u = match ub { Some(u) if u != 0 => u, _ => 512 };
        let wc = pad256(win.checked_mul(n_seq).and_then(|x| x.checked_add(u)).map_or_else(|| crate::unsupported("an integer past i128"), Ok)?)?;
        if wc < ctx { wc } else { ctx }
    };
    let per = per_value(k_len, v_len, ek, ev); // raised only where a layer uses it, as Python's
    let mut total = Num::Float(0.0);
    let mut passes = Num::Int(0);
    for i in 0..blocks as usize {
        let reps = if ls <= i as i128 && (i as i128) < le { cnt } else { 1 };
        passes = add(passes, Num::Int(reps))?;
        if kl[i] > 0 {
            let cells = if truthy(Some(&pat[i])) { swa_cells } else { ctx };
            total = add(total, mul(mul(mul(Num::Int(reps), Num::Int(cells))?, Num::Int(kl[i]))?, per.clone()?)?)?;
        }
    }
    let lc = g.g("shortconv.l_cache");
    if int_gt(lc, 1) {
        let emb = if truthy(e) { n(e)? } else { Num::Int(0) };
        let x = mul(mul(mul(mul(mul(passes, Num::Int(int_of(lc.unwrap()) - 1))?, Num::Int(3))?, emb)?, Num::Int(4))?, Num::Int(n_seq))?;
        total = add(total, x)?;
    }
    Ok(Some(total))
}

/// gguf_plan._mla_kv_bytes
fn mla_kv_bytes(g: &G, blocks: Option<&Meta>, ctx: i128, kv: &KvType) -> Result<Option<Num>> {
    let (lora, rope) = (g.g("attention.kv_lora_rank"), g.g("rope.dimension_count"));
    if !(int_gt(lora, 0) && int_gt(rope, 0) && int_gt(blocks, 0)) {
        return Ok(None);
    }
    let Some(n_main) = main_blocks(int_of(blocks.unwrap()), g.g("nextn_predict_layers"))? else { return Ok(None) };
    let ikl = g.g("attention.indexer.key_length");
    if truthy(ikl) && !hnum(ikl) {
        return Ok(None);
    }
    let (ek, ev) = kv_elems(kv);
    let lr = add(Num::Int(int_of(lora.unwrap())), Num::Int(int_of(rope.unwrap())))?;
    let mut per_tok = mul(mul(Num::Int(n_main), lr)?, Num::Float(ek))?;
    if truthy(ikl) {
        let x = mul(mul(mul(Num::Int(2), Num::Int(n_main))?, n(ikl)?)?, Num::Float(ek + ev))?;
        per_tok = add(per_tok, Num::Float(x.f() / 2.0))?;
    }
    Ok(Some(mul(Num::Int(ctx), per_tok)?))
}

const SWA_DEFAULT_PATTERN: [(&str, i128, bool); 4] = [("gemma2", 2, false), ("gemma3", 6, false), ("cohere2", 4, false), ("exaone4", 4, false)];
const SWA_NOT_STANDARD: [&str; 4] = ["llama4", "gemma-embedding", "gemma-embedding2", "gemma3n"];

/// gguf_plan.swa_layers (only called for an architecture of SWA_DEFAULT_PATTERN, with n_layer = n_main).
fn swa_layers(arch: &str, g: &G, n_layer: i128) -> Option<Vec<bool>> {
    if n_layer > 512 {
        // gguf_plan.blocks_fit, its own guard here: past llama.cpp's LLAMA_MAX_LAYERS no model loads, and the per-layer list would be built that long
        return None;
    }
    let (_, dn, dense_first) = *SWA_DEFAULT_PATTERN.iter().find(|e| e.0 == arch)?;
    let pat = g.g("attention.sliding_window_pattern");
    if let Some(Meta::List(p)) = pat {
        if (p.len() as i128) < n_layer {
            return None;
        }
        let (_, b) = slice_bounds(p.len(), 0, n_layer);
        let head = &p[..b];
        if !head.iter().all(|x| matches!(x, Meta::Bool(_) | Meta::Int(_))) {
            return None;
        }
        return Some(head.iter().map(|x| truthy(Some(x))).collect());
    }
    let mut nn = dn;
    if let Some(Meta::Int(i)) = pat {
        if *i >= 0 {
            nn = *i;
        }
    }
    let count = n_layer.max(0) as usize;
    if nn == 0 {
        return Some(vec![true; count]);
    }
    Some((0..count as i128).map(|il| if dense_first { il.rem_euclid(nn) != 0 } else { il.rem_euclid(nn) < nn - 1 }).collect())
}

/// gguf_plan.swa_kv_bytes
#[allow(clippy::too_many_arguments)]
fn swa_kv_bytes(arch: &str, g: &G, blocks: Option<&Meta>, heads: Option<&Meta>, kvh: Option<&Meta>, kv_list: Option<&[i128]>, ctx: i128, kv: &KvType, n_seq: i128,
                ub: Option<i128>, swa_full: bool) -> Result<Option<Num>> {
    let win = g.g("attention.sliding_window");
    if win.is_none() || SWA_NOT_STANDARD.contains(&arch) || !SWA_DEFAULT_PATTERN.iter().any(|e| e.0 == arch) || !int_gt(blocks, 0) {
        return Ok(None);
    }
    if truthy(g.g("attention.shared_kv_layers")) || g.g("attention.key_length_swa").is_some() || g.g("attention.value_length_swa").is_some() {
        return Ok(None);
    }
    if g.g("attention.key_length_mla").is_some() || g.g("attention.kv_lora_rank").is_some() || g.g("ssm.inner_size").is_some() || truthy(g.g("full_attention_interval")) {
        return Ok(None);
    }
    let win = match win {
        Some(Meta::Int(w)) if *w >= 0 => *w,
        _ => return Ok(None),
    };
    let Some(n_main) = main_blocks(int_of(blocks.unwrap()), g.g("nextn_predict_layers"))? else { return Ok(None) };
    let is_swa = if win == 0 {
        if arch != "gemma3" {
            return Ok(None);
        }
        vec![false; n_main.max(0) as usize]
    } else {
        match swa_layers(arch, g, n_main) {
            Some(v) => v,
            None => return Ok(None),
        }
    };
    if !int_gt(heads, 0) {
        return Ok(None);
    }
    let heads = int_of(heads.unwrap());
    let per: Vec<i128> = if let Some(Meta::List(_)) = kvh {
        let Some(l) = kv_list else { return Ok(None) };
        let (a, b) = slice_bounds(l.len(), 0, n_main);
        let p = l[a..b].to_vec();
        if (p.len() as i128) < n_main {
            return Ok(None);
        }
        p
    } else {
        if truthy(kvh) && !hnum(kvh) {
            return Ok(None);
        }
        let one = py_int(or(kvh, Some(&Meta::Int(heads))))?;
        vec![one; n_main.max(0) as usize]
    };
    let Some((k_len, v_len)) = kv_lens(g, heads)? else { return Ok(None) };
    if !k_len.truthy() {
        return Ok(None);
    }
    let (ek, ev) = kv_elems(kv);
    let swa_cells = if swa_full {
        ctx
    } else {
        let u = match ub { Some(u) if u != 0 => u, _ => 512 };
        let wc = pad256(win.checked_mul(n_seq).and_then(|x| x.checked_add(u)).map_or_else(|| crate::unsupported("an integer past i128"), Ok)?)?;
        if wc < ctx { wc } else { ctx }
    };
    let pt = per_value(k_len, v_len, ek, ev); // raised only where a layer uses it, as Python's generator
    let mut items = Vec::new();
    for i in 0..n_main.max(0) as usize {
        if per[i] > 0 {
            let cells = if is_swa[i] { swa_cells } else { ctx };
            items.push(mul(mul(Num::Int(cells), Num::Int(per[i]))?, pt.clone()?)?.f());
        }
    }
    Ok(Some(py_sum_floats(items)))
}

/// k_len = key_length or (embedding_length (default 0) // heads): the floor division runs at once, as Python's `or`.
fn k_len_of<'a>(g: &'a G, heads: i128) -> Result<Kl<'a>> {
    let k0 = g.g("attention.key_length");
    if truthy(k0) {
        return Ok(Kl::M(k0.unwrap()));
    }
    Ok(Kl::N(match g.g("embedding_length") {
        None => Num::Int(0),
        e => floordiv(n(e)?, Num::Int(heads))?,
    }))
}

/// gguf_plan.kv_lens: (key length, value length) as the KV readers take them (key_length, else embedding_length // heads; value_length, else the
/// key length), or None when one the reader would use is not a number (hnum).
fn kv_lens<'a>(g: &'a G, heads: i128) -> Result<Option<(Kl<'a>, Kl<'a>)>> {
    let (kl, vl) = (g.g("attention.key_length"), g.g("attention.value_length"));
    let emb_num = match g.g("embedding_length") { None => true, e => hnum(e) }; // a missing one is the default 0
    if (truthy(kl) && !hnum(kl)) || (truthy(vl) && !hnum(vl)) || (!truthy(kl) && !emb_num) {
        return Ok(None);
    }
    let k_len = k_len_of(g, heads)?;
    Ok(Some((k_len, kl_or(vl, k_len))))
}

/// gguf_plan.kv_bytes(path, ctx, kv_q8, n_seq, ub, swa_full): the KV cache plus the recurrent state, in bytes (an int or a float); None for a layout it does not model.
pub fn kv_bytes(path: &str, ctx: i128, kv: &KvType, n_seq: i128, ub: Option<i128>, swa_full: bool) -> Result<Option<Num>> {
    let Some(m) = header(path) else { return Ok(None) };
    let g = G { m: &m, arch: py_str(mc_gguf::get(&m, "general.architecture")) };
    let arch = g.arch.clone();
    let (blocks, heads0, kvh) = (g.g("block_count"), g.g("attention.head_count"), g.g("attention.head_count_kv"));
    if matches!(blocks, Some(Meta::Int(b)) if *b > 512) {
        // gguf_plan.blocks_fit: past llama.cpp's LLAMA_MAX_LAYERS (512) no model loads, and the per-layer lists below would be built that long:
        // the 'layout not modelled' answer, as Python's
        return Ok(None);
    }
    let heads_owned: Option<Meta> = match heads0 {
        Some(Meta::List(l)) => {
            let mut best: Option<&Meta> = None;
            for h in l.iter().filter(|h| matches!(h, Meta::Int(_) | Meta::Bool(_))) {
                if best.is_none_or(|b| int_of(h) > int_of(b)) {
                    best = Some(h);
                }
            }
            Some(best.cloned().unwrap_or(Meta::Int(0)))
        }
        other => other.cloned(),
    };
    let heads = heads_owned.as_ref();
    let kv_list: Option<Vec<i128>> = match kvh {
        Some(Meta::List(l)) if l.iter().all(|x| matches!(x, Meta::Int(i) if *i >= 0) || matches!(x, Meta::Bool(_))) => Some(l.iter().map(int_of).collect()),
        _ => None,
    };
    if let Some(v) = loop_kv_bytes(&g, blocks, kv_list.as_deref(), ctx, kv, n_seq, ub, swa_full)? {
        return Ok(Some(v));
    }
    if let Some(v) = mla_kv_bytes(&g, blocks, ctx, kv)? {
        return Ok(Some(v));
    }
    if let Some(v) = swa_kv_bytes(&arch, &g, blocks, heads, kvh, kv_list.as_deref(), ctx, kv, n_seq, ub, swa_full)? {
        return Ok(Some(v));
    }
    if !is_int(blocks) || !is_int(heads) || (matches!(kvh, Some(Meta::List(_))) && kv_list.is_none())
        || g.g("attention.key_length_mla").is_some() || g.g("attention.kv_lora_rank").is_some() || g.g("attention.sliding_window").is_some()
    {
        return Ok(None);
    }
    let heads = int_of(heads.unwrap());
    if heads <= 0 {
        return Ok(None);
    }
    if kv_list.is_none() && truthy(kvh) && !hnum(kvh) {
        return Ok(None); // a head count, length or size stored as text, a list or a bool: not modelled
    }
    let kvh_n: Kl = match &kv_list {
        Some(l) => Kl::N(Num::Int(l.iter().copied().max().unwrap_or(heads))),
        None => kl_or(kvh, Kl::N(Num::Int(heads))),
    };
    let Some(n_main) = main_blocks(int_of(blocks.unwrap()), g.g("nextn_predict_layers"))? else { return Ok(None) };
    let (iv, ikl) = (g.g("full_attention_interval"), g.g("attention.indexer.key_length"));
    let Some((k_len, v_len)) = kv_lens(&g, heads)? else { return Ok(None) };
    if (truthy(iv) && !hnum(iv)) || (truthy(ikl) && !hnum(ikl)) {
        return Ok(None);
    }
    let interval = int_or0(iv)?;
    let mut n_attn = if interval != 0 { int_floordiv(n_main, interval)? } else { n_main };
    let (ek, ev) = kv_elems(kv);
    let elem = (ek + ev) / 2.0;
    let mut per_tok = match &kv_list {
        Some(l) => {
            let (a, b) = slice_bounds(l.len(), 0, n_main);
            n_attn = l[a..b].iter().filter(|x| **x > 0).count() as i128;
            let mut s = Num::Int(0);
            for x in &l[a..b] {
                s = add(s, Num::Int(*x))?;
            }
            mul(s, per_value(k_len, v_len, ek, ev)?)?
        }
        None => {
            let a = mul(Num::Int(n_attn), kvh_n.num()?)?;
            mul(a, per_value(k_len, v_len, ek, ev)?)?
        }
    };
    if truthy(ikl) {
        per_tok = add(per_tok, mul(mul(mul(Num::Int(2), Num::Int(n_attn))?, n(ikl)?)?, Num::Float(elem))?)?;
    }
    let mut state = Num::Int(0);
    let inner = g.g("ssm.inner_size");
    if truthy(inner) {
        let r0 = g.g("ssm.time_step_rank");
        let used: [Option<&Meta>; 5] = [inner, g.g("ssm.state_size"), g.g("ssm.group_count"), if truthy(r0) { r0 } else { None }, g.g("ssm.conv_kernel")];
        if used.into_iter().any(|v| v.is_some_and(|x| !hnum(Some(x)))) {
            return Ok(None); // (a missing one takes its default, a number)
        }
        let inner = n(inner)?;
        let n_state = match g.g("ssm.state_size") { None => Num::Int(0), v => n(v)? };
        let groups = match g.g("ssm.group_count") { None => Num::Int(1), v => n(v)? };
        let r0 = g.g("ssm.time_step_rank");
        let rank = if truthy(r0) { n(r0)? } else { Num::Int(1) };
        let conv = match g.g("ssm.conv_kernel") { None => Num::Int(4), v => n(v)? };
        let a = mul(mul(mul(rank, floordiv(inner, rank)?)?, n_state)?, Num::Int(4))?;
        let b = mul(mul(sub(conv, Num::Int(1))?, add(inner, mul(mul(Num::Int(2), groups)?, n_state)?)?)?, Num::Int(4))?;
        let per_layer = add(a, b)?;
        state = mul(mul(Num::Int(isub(n_main, n_attn)?), per_layer)?, Num::Int(n_seq))?;
    }
    Ok(Some(add(mul(Num::Int(ctx), per_tok)?, state)?))
}

/// gguf_plan._kv_or_flat(path, ctx, kv_q8): kv_bytes with llama-server's defaults, else the flat 40 KB per token (scaled by the type's bytes).
pub fn kv_or_flat(path: &str, ctx: i128, kv: &KvType) -> Result<Num> {
    if let Some(v) = kv_bytes(path, ctx, kv, 4, None, false)? {
        return Ok(v);
    }
    let (ek, ev) = kv_elems(kv);
    Ok(Num::Float(ctx as f64 * 40e3 * (ek + ev) / 4.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sum_as_python_3_12_on() {
        assert_eq!(py_sum_floats([]), Num::Int(0));
        // Python 3.12+: sum([0.1] * 10) == 1.0 (compensated); a plain loop gives 0.9999999999999999
        assert_eq!(py_sum_floats([0.1; 10]), Num::Float(1.0));
        assert_eq!(py_sum_floats([1e100, 1.0, -1e100]), Num::Float(1.0));
        assert!(matches!(py_sum_floats([-0.0]), Num::Float(x) if x == 0.0 && x.is_sign_positive())); // 0 + -0.0 is 0.0
    }

    #[test]
    fn kv_types() {
        assert_eq!(kv_elems(&KvType::One(KvOne::Flag(true))), (1.0625, 1.0625));
        assert_eq!(kv_elems(&KvType::One(KvOne::Name("zz9".into()))), (2.0, 2.0));
        assert_eq!(kv_elems(&KvType::Pair(KvOne::Name("q8_0".into()), KvOne::Name("q4_0".into()))), (1.0625, 0.5625));
    }
}
