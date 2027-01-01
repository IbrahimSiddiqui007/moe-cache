//! Python's json module and value rules, for the record store the launcher writes (planner/load_record.py): `loads` reads a text as `json.loads`
//! does (into a [`Raw`] tree), `key_text` writes a key as `json.dumps(list(parts))` does (`_key`), and `py_eq`, `py_str`, `py_truthy` are Python's
//! `==`, `str()`, `repr()` and `bool()` of a value. What Python answers and this port cannot hold is Unsupported, never a different answer: a lone
//! surrogate, an int past i128, a nesting deeper than [`MAX_DEPTH`], two NaNs compared inside containers (py_eq), and a character whose
//! printability the port does not classify (py_repr). Unsupported means "hand the decision to Python or refuse", never "corrupt store".
//! "CPython" here is CPython 3.14 / Unicode 16.0, the Python the corpus comes from: tests/pyjson_corpus.json (written by
//! tests/load_record_test.py --write-pyjson-corpus). repr() refuses every character whose printability differs between Pythons (VARIES:
//! assigned or changed since Unicode 3.2), so its answers hold for the launcher's Pythons from 3.8 (Unicode 12.1) on. Tested: quick CI checks the
//! table on 3.8, 3.9, 3.10, 3.11, 3.12, 3.13 and 3.15.3. Supported: those and any later Python whose Unicode only adds characters (a character a
//! newer Unicode assigns is in VARIES, so it stays refused). Symbols (U+2122, U+20AC, arrows, emoji) are refused by repr() and str() of a container by design; dumps and
//! key_text write them as \uXXXX and are unaffected.

use crate::tune::Raw;
use crate::{Num, PyErr, Result};

/// Deeper than this is refused: the port's own limit (CPython 3.14 reads far deeper; the stores the launcher writes are a few levels deep).
pub const MAX_DEPTH: usize = 256;

/// int() of a digit string longer than this raises ValueError (sys.get_int_max_str_digits() default).
const INT_MAX_STR_DIGITS: usize = 4300;

fn value_error<T>(msg: &str) -> Result<T> {
    Err(PyErr { class: "ValueError".into(), msg: msg.into() })
}

fn unsupported<T>(msg: &str) -> Result<T> {
    Err(PyErr { class: "Unsupported".into(), msg: msg.into() })
}

/// `json.loads(text)`: a JSONDecodeError (or the int digit limit) is ValueError; NaN, Infinity and -Infinity are read; an object keeps each key's first
/// place and its last value (Python's dict of the pairs). A text that starts with a byte-order mark is refused as Python refuses it.
pub fn loads(text: &str) -> Result<Raw> {
    let b: Vec<char> = text.chars().collect();
    if b.first() == Some(&'\u{feff}') {
        return value_error("Unexpected UTF-8 BOM (decode using utf-8-sig)");
    }
    let mut p = P { s: &b, i: 0 };
    p.ws();
    let v = p.value(0)?;
    p.ws();
    if p.i != b.len() {
        return value_error("Extra data");
    }
    Ok(v)
}

/// json.load of a file's bytes opened with encoding="utf-8": bytes that are not UTF-8 are a ValueError (UnicodeDecodeError), as the store reader sees it.
pub fn load_bytes(bytes: &[u8]) -> Result<Raw> {
    match std::str::from_utf8(bytes) {
        Ok(t) => loads(t),
        Err(_) => value_error("'utf-8' codec can't decode the file"),
    }
}

struct P<'a> {
    s: &'a [char],
    i: usize,
}

impl P<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], ' ' | '\t' | '\n' | '\r') {
            self.i += 1;
        }
    }

    fn lit(&mut self, w: &str) -> bool {
        let n = w.chars().count();
        if self.s.len() >= self.i + n && self.s[self.i..self.i + n].iter().copied().eq(w.chars()) {
            self.i += n;
            true
        } else {
            false
        }
    }

    fn value(&mut self, depth: usize) -> Result<Raw> {
        if depth > MAX_DEPTH {
            return unsupported("a JSON nesting deeper than the port reads");
        }
        let Some(&c) = self.s.get(self.i) else { return value_error("Expecting value") };
        match c {
            '{' => self.object(depth),
            '[' => self.array(depth),
            '"' => Ok(Raw::Str(self.string()?)),
            'n' if self.lit("null") => Ok(Raw::None),
            't' if self.lit("true") => Ok(Raw::Bool(true)),
            'f' if self.lit("false") => Ok(Raw::Bool(false)),
            'N' if self.lit("NaN") => Ok(Raw::Num(Num::Float(f64::NAN))),
            'I' if self.lit("Infinity") => Ok(Raw::Num(Num::Float(f64::INFINITY))),
            '-' if self.lit("-Infinity") => Ok(Raw::Num(Num::Float(f64::NEG_INFINITY))),
            '-' | '0'..='9' => self.number(),
            _ => value_error("Expecting value"),
        }
    }

    /// Python's NUMBER_RE `(-?(?:0|[1-9]\d*))(\.\d+)?([eE][-+]?\d+)?`: an int without a fraction or exponent, else float(text).
    fn number(&mut self) -> Result<Raw> {
        let st = self.i;
        let digits = |p: &mut Self| {
            let a = p.i;
            while p.i < p.s.len() && p.s[p.i].is_ascii_digit() {
                p.i += 1;
            }
            p.i - a
        };
        if self.s.get(self.i) == Some(&'-') {
            self.i += 1;
        }
        match self.s.get(self.i) {
            Some('0') => self.i += 1,
            Some('1'..='9') => {
                digits(self);
            }
            _ => return value_error("Expecting value"),
        }
        let int_end = self.i;
        let mut is_float = false;
        if self.s.get(self.i) == Some(&'.') && self.s.get(self.i + 1).is_some_and(char::is_ascii_digit) {
            self.i += 1;
            digits(self);
            is_float = true;
        }
        if matches!(self.s.get(self.i), Some('e' | 'E')) {
            let save = self.i;
            self.i += 1;
            if matches!(self.s.get(self.i), Some('+' | '-')) {
                self.i += 1;
            }
            if digits(self) == 0 {
                self.i = save;          // "1e" : the number is "1", then "e" is extra data (Python's regex takes no exponent)
            } else {
                is_float = true;
            }
        }
        let text: String = self.s[st..self.i].iter().collect();
        if is_float {
            return match text.parse::<f64>() {
                Ok(x) => Ok(Raw::Num(Num::Float(x))),
                Err(_) => value_error("Expecting value"),
            };
        }
        let t: String = self.s[st..int_end].iter().collect();
        if t.trim_start_matches('-').len() > INT_MAX_STR_DIGITS {
            return value_error("Exceeds the limit (4300 digits) for integer string conversion");
        }
        match t.parse::<i128>() {
            Ok(v) => Ok(Raw::Num(Num::Int(v))),
            Err(_) => unsupported("a JSON int past i128"),
        }
    }

    fn hex4(&mut self) -> Result<u32> {
        let mut v = 0u32;
        for _ in 0..4 {
            let Some(d) = self.s.get(self.i).and_then(|c| c.to_digit(16)) else { return value_error("Invalid \\uXXXX escape") };
            v = v * 16 + d;
            self.i += 1;
        }
        Ok(v)
    }

    fn string(&mut self) -> Result<String> {
        self.i += 1;
        let mut out = String::new();
        loop {
            let Some(&c) = self.s.get(self.i) else { return value_error("Unterminated string starting at") };
            self.i += 1;
            match c {
                '"' => return Ok(out),
                '\\' => {
                    let Some(&e) = self.s.get(self.i) else { return value_error("Unterminated string starting at") };
                    self.i += 1;
                    match e {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\u{8}'),
                        'f' => out.push('\u{c}'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => {
                            let u = self.hex4()?;
                            let cp = if (0xd800..0xdc00).contains(&u) && self.s.get(self.i) == Some(&'\\') && self.s.get(self.i + 1) == Some(&'u') {
                                let save = self.i;
                                self.i += 2;
                                let lo = self.hex4()?;
                                if (0xdc00..0xe000).contains(&lo) {
                                    0x10000 + ((u - 0xd800) << 10) + (lo - 0xdc00)
                                } else {
                                    self.i = save;
                                    u
                                }
                            } else {
                                u
                            };
                            match char::from_u32(cp) {
                                Some(ch) => out.push(ch),
                                None => return unsupported("a lone surrogate in a JSON string"),
                            }
                        }
                        _ => return value_error("Invalid \\escape"),
                    }
                }
                c if (c as u32) < 0x20 => return value_error("Invalid control character at"),
                c => out.push(c),
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<Raw> {
        self.i += 1;
        let mut out = Vec::new();
        self.ws();
        if self.s.get(self.i) == Some(&']') {
            self.i += 1;
            return Ok(Raw::List(out));
        }
        loop {
            self.ws();
            out.push(self.value(depth + 1)?);
            self.ws();
            match self.s.get(self.i) {
                Some(',') => self.i += 1,
                Some(']') => {
                    self.i += 1;
                    return Ok(Raw::List(out));
                }
                _ => return value_error("Expecting ',' delimiter"),
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Raw> {
        self.i += 1;
        let mut out: Vec<(String, Raw)> = Vec::new();
        self.ws();
        if self.s.get(self.i) == Some(&'}') {
            self.i += 1;
            return Ok(Raw::Map(out));
        }
        loop {
            self.ws();
            if self.s.get(self.i) != Some(&'"') {
                return value_error("Expecting property name enclosed in double quotes");
            }
            let k = self.string()?;
            self.ws();
            if self.s.get(self.i) != Some(&':') {
                return value_error("Expecting ':' delimiter");
            }
            self.i += 1;
            self.ws();
            let v = self.value(depth + 1)?;
            match out.iter_mut().find(|e| e.0 == k) {
                Some(e) => e.1 = v,
                None => out.push((k, v)),
            }
            self.ws();
            match self.s.get(self.i) {
                Some(',') => self.i += 1,
                Some('}') => {
                    self.i += 1;
                    return Ok(Raw::Map(out));
                }
                _ => return value_error("Expecting ',' delimiter"),
            }
        }
    }
}

/// json.dumps of one value with its defaults (ensure_ascii, ", " and ": " separators): what `_key` writes for each part. A dict key that is not a str is
/// coerced as CPython's encoder does (an int or a float as its text, true / false / null); a list or dict as a key is CPython's TypeError.
pub fn dumps(v: &Raw) -> Result<String> {
    Ok(match v {
        Raw::None => "null".into(),
        Raw::Bool(b) => (if *b { "true" } else { "false" }).into(),
        Raw::Num(Num::Int(i)) => i.to_string(),
        Raw::Num(Num::Float(f)) => float_json(*f),
        Raw::Str(s) => str_json(s),
        Raw::List(l) => format!("[{}]", l.iter().map(dumps).collect::<Result<Vec<_>>>()?.join(", ")),
        Raw::Map(m) => format!("{{{}}}", m.iter().map(|(k, v)| Ok(format!("{}: {}", str_json(k), dumps(v)?))).collect::<Result<Vec<_>>>()?.join(", ")),
        Raw::Dict(m) => {
            let key = |k: &Raw| -> Result<String> {
                Ok(match k {
                    Raw::Str(s) => s.clone(),
                    Raw::Num(Num::Float(f)) => float_json(*f),
                    Raw::Bool(b) => (if *b { "true" } else { "false" }).into(),
                    Raw::None => "null".into(),
                    Raw::Num(Num::Int(i)) => i.to_string(),
                    Raw::List(_) => return Err(PyErr { class: "TypeError".into(), msg: "keys must be str, int, float, bool or None, not list".into() }),
                    Raw::Map(_) | Raw::Dict(_) => return Err(PyErr { class: "TypeError".into(), msg: "keys must be str, int, float, bool or None, not dict".into() }),
                })
            };
            for (n, (k, _)) in m.iter().enumerate() {            // 1, True and 1.0 are one key in a Python dict: such a Dict has no Python twin
                for (k2, _) in &m[..n] {
                    if py_eq(k, k2)? {
                        return unsupported("a dict with two keys Python holds as one (1, True, 1.0)");
                    }
                }
            }
            format!("{{{}}}", m.iter().map(|(k, v)| Ok(format!("{}: {}", str_json(&key(k)?), dumps(v)?))).collect::<Result<Vec<_>>>()?.join(", "))
        }
    })
}

fn float_json(f: f64) -> String {
    if f.is_nan() {
        "NaN".into()
    } else if f.is_infinite() {
        (if f > 0.0 { "Infinity" } else { "-Infinity" }).into()
    } else {
        mc_gguf::py_float_repr(f)
    }
}

fn str_json(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            '\u{8}' => o.push_str("\\b"),
            '\u{c}' => o.push_str("\\f"),
            ' '..='~' => o.push(c),
            _ => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    o.push_str(&format!("\\u{:04x}", u));
                }
            }
        }
    }
    o.push('"');
    o
}

/// load_record._key(*parts): json.dumps(list(parts)).
pub fn key_text(parts: &[Raw]) -> Result<String> {
    dumps(&Raw::List(parts.to_vec()))
}

fn num_eq(a: Num, b: Num) -> bool {
    match (a, b) {
        (Num::Int(x), Num::Int(y)) => x == y,
        (Num::Float(x), Num::Float(y)) => x == y,
        (Num::Int(i), Num::Float(f)) | (Num::Float(f), Num::Int(i)) => f.is_finite() && f.fract() == 0.0 && f.abs() < 1.7e38 && f as i128 == i,
    }
}

fn as_num(v: &Raw) -> Option<Num> {
    match v {
        Raw::Bool(b) => Some(Num::Int(*b as i128)),
        Raw::Num(n) => Some(*n),
        _ => None,
    }
}

/// Python's `a == b` for two values: bools, ints and floats compare as numbers (True == 1 == 1.0), dicts by their pairs in any order. A bare NaN is
/// never equal to NaN; two NaNs met INSIDE containers are Unsupported: CPython's json reads every NaN literal as one shared object and containers
/// compare identity first (so two loaded `[NaN]` are equal), while a NaN computed in the program is not that object. The port cannot tell them apart.
pub fn py_eq(a: &Raw, b: &Raw) -> Result<bool> {
    eq_in(a, b, false)
}

fn eq_in(a: &Raw, b: &Raw, inside: bool) -> Result<bool> {
    if let (Some(x), Some(y)) = (as_num(a), as_num(b)) {
        if inside && matches!((x, y), (Num::Float(p), Num::Float(q)) if p.is_nan() && q.is_nan()) {
            return unsupported("two NaNs compared inside containers (CPython's answer depends on where each NaN came from)");
        }
        return Ok(num_eq(x, y));
    }
    Ok(match (a, b) {
        (Raw::None, Raw::None) => true,
        (Raw::Str(x), Raw::Str(y)) => x == y,
        (Raw::List(x), Raw::List(y)) => {
            if x.len() != y.len() {
                return Ok(false);
            }
            for (p, q) in x.iter().zip(y) {
                if !eq_in(p, q, true)? {
                    return Ok(false);
                }
            }
            true
        }
        (Raw::Map(_) | Raw::Dict(_), Raw::Map(_) | Raw::Dict(_)) => {
            let pairs = |v: &Raw| -> Vec<(Raw, Raw)> {
                match v {
                    Raw::Map(m) => m.iter().map(|(k, v)| (Raw::Str(k.clone()), v.clone())).collect(),
                    Raw::Dict(m) => m.clone(),
                    _ => vec![],
                }
            };
            let (x, y) = (pairs(a), pairs(b));
            if x.len() != y.len() {
                return Ok(false);
            }
            for (k, v) in &x {
                let mut found = false;
                for (k2, v2) in &y {
                    if eq_in(k, k2, true)? {
                        found = eq_in(v, v2, true)?;
                        break;
                    }
                }
                if !found {
                    return Ok(false);
                }
            }
            true
        }
        _ => false,
    })
}

pub(crate) fn in_ranges(t: &[(u32, u32)], u: u32) -> bool {
    let k = t.partition_point(|&(a, _)| a <= u);                 // sorted, apart ranges: only the one before can hold u
    k > 0 && u <= t[k - 1].1
}

fn in_table(u: u32) -> bool {
    in_ranges(crate::pyjson_printable::NONPRINTABLE, u)
}

/// Python's str.isprintable() for one character: Some(printable) where CPython's table (pyjson_printable.rs) and Rust's own Unicode tables agree
/// (a letter or number both call printable, white space both reject, and fixed ASCII / Latin-1 / punctuation ranges), or None when they do not or
/// the category is not known here (a newer or older Unicode, Cf, Co, Cn, symbols): the caller refuses with Unsupported.
fn printable(c: char) -> Option<bool> {
    let u = c as u32;
    if u > 0x7f && in_ranges(crate::pyjson_printable::VARIES, u) {
        return None;                                             // the answer depends on the Python version
    }
    Some(match u {
        0x20..=0x7e => true,
        0..=0x1f | 0x7f..=0xa0 | 0xad => false,
        0xa1..=0xff => true,
        0x2010..=0x2027 | 0x2030..=0x205e => true,
        _ if c.is_alphanumeric() && !in_table(u) => true,
        _ if c.is_whitespace() && in_table(u) => false,
        _ => return None,
    })
}

/// Python's repr() of a str: single quotes unless the text holds ' and no ", and every character str.isprintable() rejects escaped (\xNN, \uNNNN,
/// \UNNNNNNNN); a character whose category the port cannot classify is Unsupported.
pub fn py_repr_str(s: &str) -> Result<String> {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut o = String::from(q);
    for c in s.chars() {
        match c {
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if c == q => {
                o.push('\\');
                o.push(c);
            }
            c => match printable(c) {
                Some(true) => o.push(c),
                Some(false) if (c as u32) <= 0xff => o.push_str(&format!("\\x{:02x}", c as u32)),
                Some(false) if (c as u32) <= 0xffff => o.push_str(&format!("\\u{:04x}", c as u32)),
                Some(false) => o.push_str(&format!("\\U{:08x}", c as u32)),
                None => return unsupported(&format!("repr() of U+{:04X}, a character whose printability the port does not classify", c as u32)),
            },
        }
    }
    o.push(q);
    Ok(o)
}

/// Python's repr() of a value.
pub fn py_repr(v: &Raw) -> Result<String> {
    Ok(match v {
        Raw::Str(s) => py_repr_str(s)?,
        Raw::List(l) => format!("[{}]", l.iter().map(py_repr).collect::<Result<Vec<_>>>()?.join(", ")),
        Raw::Map(m) => format!("{{{}}}", m.iter().map(|(k, v)| Ok(format!("{}: {}", py_repr_str(k)?, py_repr(v)?))).collect::<Result<Vec<_>>>()?.join(", ")),
        Raw::Dict(m) => format!("{{{}}}", m.iter().map(|(k, v)| Ok(format!("{}: {}", py_repr(k)?, py_repr(v)?))).collect::<Result<Vec<_>>>()?.join(", ")),
        other => py_str(other)?,
    })
}

/// Python's str() of a value.
pub fn py_str(v: &Raw) -> Result<String> {
    Ok(match v {
        Raw::None => "None".into(),
        Raw::Bool(b) => (if *b { "True" } else { "False" }).into(),
        Raw::Num(Num::Int(i)) => i.to_string(),
        Raw::Num(Num::Float(f)) => mc_gguf::py_float_repr(*f),
        Raw::Str(s) => s.clone(),
        other => py_repr(other)?,
    })
}

/// Python's bool() of a value.
pub fn py_truthy(v: &Raw) -> bool {
    match v {
        Raw::None => false,
        Raw::Bool(b) => *b,
        Raw::Num(Num::Int(i)) => *i != 0,
        Raw::Num(Num::Float(f)) => *f != 0.0,
        Raw::Str(s) => !s.is_empty(),
        Raw::List(l) => !l.is_empty(),
        Raw::Map(m) => !m.is_empty(),
        Raw::Dict(m) => !m.is_empty(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(x: &str) -> Raw {
        Raw::Str(x.into())
    }
    fn i(x: i128) -> Raw {
        Raw::Num(Num::Int(x))
    }
    fn f(x: f64) -> Raw {
        Raw::Num(Num::Float(x))
    }
    fn cls(r: Result<Raw>) -> String {
        r.map_or_else(|e| e.class, |_| "ok".into())
    }

    #[test]
    fn loads_reads_as_python() {
        // the allowed forms: -0 is the int 0, -0.0 a float, 1e400 infinity, NaN and the infinities, nested containers, escapes and pairs
        // compared as json.dumps text (NaN is never == NaN); the types are checked below
        let v = loads(" {\"a\": [1, -0, -0.0, 1.5e2, 1E400, NaN, -Infinity, true, null]}\r\n").unwrap();
        assert_eq!(dumps(&v).unwrap(), "{\"a\": [1, 0, -0.0, 150.0, Infinity, NaN, -Infinity, true, null]}");
        let Raw::Map(m) = &v else { panic!("a dict") };
        let Raw::List(l) = &m[0].1 else { panic!("a list") };
        assert!(matches!(l[1], Raw::Num(Num::Int(0))) && matches!(l[2], Raw::Num(Num::Float(z)) if z == 0.0 && z.is_sign_negative()));
        assert_eq!(loads("\"\\u00e9\\ud83d\\ude00\\n\\/\"").unwrap(), s("é😀\n/"));
        // duplicate keys: the first one's place, the last one's value
        assert_eq!(loads("{\"k\": 1, \"j\": 2, \"k\": 3}").unwrap(), Raw::Map(vec![("k".into(), i(3)), ("j".into(), i(2))]));
        assert_eq!(loads(&"9".repeat(38)).unwrap(), i("9".repeat(38).parse().unwrap()));
        // ValueError where Python raises JSONDecodeError (or int()'s digit limit)
        for bad in ["", "01", "1.", ".5", "-", "+1", "[1,]", "{\"a\":1,}", "{'a': 1}", "[1] 2", "\"a\tb\"", "\"\\x\"", "\"\\u12g4\"", "tru", "nan", "\u{feff}1",
                    &"1".repeat(4301), "1e", "{\"a\" 1}", "[1 2]"] {
            assert_eq!(cls(loads(bad)), "ValueError", "{bad:?}");
        }
        assert_eq!(cls(loads(&"1".repeat(4300))), "Unsupported");       // within Python's limit, past i128
        assert_eq!(cls(loads("\"\\ud800\"")), "Unsupported");            // a lone surrogate Python keeps in its str
        assert_eq!(cls(loads(&format!("{}{}", "[".repeat(MAX_DEPTH + 2), "]".repeat(MAX_DEPTH + 2)))), "Unsupported");
        assert_eq!(cls(load_bytes(b"{\"a\": \xff}")), "ValueError");
        // the error order: the first problem met from the left
        assert_eq!(loads("[1, \"\\ud800\", 01]").unwrap_err().class, "Unsupported");
        assert_eq!(loads("[01, \"\\ud800\"]").unwrap_err().class, "ValueError");
    }

    #[test]
    fn key_text_is_json_dumps() {
        assert_eq!(key_text(&[s("GPU é"), s("b"), i(65536), Raw::Bool(false), Raw::None, s("q\"\\\u{7f}\u{1}😀")]).unwrap(),
                   "[\"GPU \\u00e9\", \"b\", 65536, false, null, \"q\\\"\\\\\\u007f\\u0001\\ud83d\\ude00\"]");
        assert_eq!(key_text(&[f(65536.0), f(0.1), f(f64::NAN), f(f64::INFINITY)]).unwrap(), "[65536.0, 0.1, NaN, Infinity]");
        // N1: dict keys coerced as CPython's encoder does: json.dumps({1: 3, False: 4, None: 5, 1.5: 6, "s": 7}) (a list key is TypeError)
        let d = Raw::Dict(vec![(i(1), i(3)), (Raw::Bool(false), i(4)), (Raw::None, i(5)), (f(1.5), i(6)), (s("s"), i(7))]);
        assert_eq!(dumps(&d).unwrap(), "{\"1\": 3, \"false\": 4, \"null\": 5, \"1.5\": 6, \"s\": 7}");
        assert_eq!(dumps(&Raw::Dict(vec![(Raw::List(vec![]), i(1))])).unwrap_err().class, "TypeError");
        // N5: 1, True and 1.0 are one key in a Python dict: a Dict holding two of them has no Python twin
        for k2 in [Raw::Bool(true), f(1.0)] {
            assert_eq!(dumps(&Raw::Dict(vec![(i(1), i(3)), (k2, i(4))])).unwrap_err().class, "Unsupported");
        }
        assert!(dumps(&Raw::Dict(vec![(i(1), i(3)), (i(2), i(4)), (f(f64::NAN), i(5)), (f(f64::NAN), i(6))])).is_ok());   // NaN keys are apart
    }

    #[test]
    fn python_value_rules() {
        let eq = |a: &Raw, b: &Raw| py_eq(a, b).unwrap();
        assert!(eq(&Raw::Bool(true), &i(1)) && eq(&i(1), &f(1.0)) && !eq(&f(f64::NAN), &f(f64::NAN)) && !eq(&s("1"), &i(1)));
        assert!(eq(&Raw::Map(vec![("a".into(), i(1)), ("b".into(), i(2))]), &Raw::Map(vec![("b".into(), f(2.0)), ("a".into(), Raw::Bool(true))])));
        assert!(!eq(&i(i128::from(1u64 << 53) + 1), &f((1u64 << 53) as f64)));
        // F2: CPython says json.loads('[NaN]') == json.loads('[NaN]') (one shared NaN object) but [nan] != [nan] for computed NaNs: Unsupported
        let (a, b) = (loads("[NaN]").unwrap(), loads("[NaN]").unwrap());
        assert_eq!(py_eq(&a, &b).unwrap_err().class, "Unsupported");
        assert_eq!(py_eq(&loads("{\"a\": NaN}").unwrap(), &loads("{\"a\": NaN}").unwrap()).unwrap_err().class, "Unsupported");
        assert!(!eq(&loads("[NaN]").unwrap(), &loads("[1.0]").unwrap()) && !eq(&loads("[1, NaN]").unwrap(), &loads("[2, NaN]").unwrap()));
        assert_eq!(py_str(&Raw::List(vec![s("a'"), Raw::None, Raw::Bool(true), f(1e16), f(f64::NAN)])).unwrap(), "[\"a'\", None, True, 1e+16, nan]");
        assert_eq!(py_str(&Raw::Map(vec![("k".into(), s("v"))])).unwrap(), "{'k': 'v'}");
        assert_eq!((py_str(&Raw::None).unwrap(), py_str(&f(2.5)).unwrap(), py_str(&s("x")).unwrap()), ("None".to_string(), "2.5".to_string(), "x".to_string()));
        assert!(py_truthy(&f(f64::NAN)) && !py_truthy(&f(-0.0)) && !py_truthy(&Raw::Map(vec![])) && py_truthy(&s(" ")) && !py_truthy(&i(0)));
        // F1: repr escapes what str.isprintable() rejects (answers from CPython 3.14)
        for (c, want) in [('\u{a0}', "'\\xa0'"), ('\u{2028}', "'\\u2028'"), ('\u{2029}', "'\\u2029'"),
                          ('\u{3000}', "'\\u3000'"), ('\u{85}', "'\\x85'"), ('é', "'é'"), ('Ā', "'Ā'")] {
            assert_eq!(py_repr_str(&c.to_string()).unwrap(), want, "{c:?}");
        }
        // Cf, Co, Cn (escaped by Python), a symbol (So, kept) and characters whose answer changed since Unicode 3.2 (U+00AD, U+10000: VARIES)
        for c in ['\u{200b}', '\u{feff}', '\u{e000}', '\u{378}', '\u{e0001}', '😀', '\u{ad}', '\u{10000}'] {
            assert_eq!(py_repr_str(&c.to_string()).unwrap_err().class, "Unsupported", "{c:?}");
        }
    }

    /// N2: every answer in the CPython corpus (tests/pyjson_corpus.json, written by tests/load_record_test.py --write-pyjson-corpus) is matched, or
    /// the port says Unsupported; the floors stop a port that refuses everything from passing.
    #[test]
    fn matches_the_cpython_corpus() {
        let corpus: serde_json::Value = serde_json::from_str(include_str!("../tests/pyjson_corpus.json")).unwrap();
        let text_or_unsup = |got: Result<String>, want: &serde_json::Value, what: &str| -> bool {
            match (got, want.as_str()) {
                (Err(e), _) if e.class == "Unsupported" => false,
                (Ok(g), Some(w)) => {
                    assert_eq!(g, w, "{what}");
                    true
                }
                (Ok(_), None) => true,          // CPython's text held a lone surrogate (not stored)
                (Err(e), _) => panic!("{what}: {} {}", e.class, e.msg),
            }
        };
        let mut full = 0;
        let mut unsup_texts = vec![];
        for (n, c) in corpus["cases"].as_array().unwrap().iter().enumerate() {
            let t = c["text"].as_str().unwrap();
            let want = c["class"].as_str().unwrap();
            let got = loads(t);
            let v = match (&got, want) {
                (Err(e), _) if e.class == "Unsupported" => {
                    unsup_texts.push(n);
                    continue;
                }
                (Err(e), w) => {
                    assert_eq!(e.class, w, "{t:?}");
                    full += 1;
                    continue;
                }
                (Ok(v), "ok") => v.clone(),
                (Ok(_), w) => panic!("{t:?}: read, CPython says {w}"),
            };
            let mut all = text_or_unsup(dumps(&v), &c["dumps"], &format!("dumps {t:?}"));
            all &= text_or_unsup(py_repr(&v), &c["repr"], &format!("repr {t:?}"));
            all &= text_or_unsup(py_str(&v), &c["str"], &format!("str {t:?}"));
            match py_eq(&v, &loads(t).unwrap()) {
                Ok(e) => assert_eq!(e, c["eq_self"].as_bool().unwrap(), "eq {t:?}"),
                Err(e) if e.class == "Unsupported" => all = false,
                Err(e) => panic!("eq {t:?}: {}", e.msg),
            }
            full += all as usize;
            if !all {
                unsup_texts.push(n);
            }
        }
        // the exact texts the port refuses in some part (ints past i128, lone surrogates, a symbol, VARIES and
        // unclassified characters, NaNs in containers, the 300-deep nesting, a lone surrogate before a ValueError): a change shows here
        assert_eq!(unsup_texts, [2, 4, 5, 7, 18, 19, 20, 21, 22, 24, 25, 28, 29, 30, 32, 41, 42, 43, 55, 68], "the corpus texts refused in some part");
        assert_eq!(full, 50);
        let mut chars = 0;
        for c in corpus["chars"].as_array().unwrap() {
            let ch = char::from_u32(c[0].as_u64().unwrap() as u32).unwrap();
            chars += text_or_unsup(py_repr_str(&ch.to_string()), &c[1], &format!("repr U+{:04X}", ch as u32)) as usize;
        }
        assert_eq!(corpus["chars"].as_array().unwrap().len() - chars, 123, "the corpus characters whose repr the port refuses");
        // the classifier never contradicts CPython's printable table (it may only say "not known")
        let np: Vec<(u32, u32)> = corpus["nonprintable"].as_array().unwrap().iter().map(|r| (r[0].as_u64().unwrap() as u32, r[1].as_u64().unwrap() as u32)).collect();
        let mut known = 0;
        for u in 0..=0x10ffffu32 {
            let Some(ch) = char::from_u32(u) else { continue };
            if let Some(p) = printable(ch) {
                let k = np.partition_point(|&(a, _)| a <= u);             // the ranges are sorted and apart: only the one before can hold u
                let want = !(k > 0 && u <= np[k - 1].1);
                assert_eq!(p, want, "U+{u:04X}: isprintable() is {want} in CPython {}", corpus["unidata"]);
                known += 1;
            }
        }
        assert!(known >= 90_000, "only {known} characters classified");    // 91130 on CI (Rust 1.9x, table from Unicode 16.0)
        assert_eq!(corpus["unidata"].as_str().unwrap(), crate::pyjson_printable::UNIDATA, "the table and the corpus come from one Python");
    }
}
