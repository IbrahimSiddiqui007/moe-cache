//! Python's json module and value rules, for the record store the launcher writes (planner/load_record.py): `loads` reads a text as `json.loads`
//! does (into a [`Raw`] tree), `key_text` writes a key as `json.dumps(list(parts))` does (`_key`), and `py_eq`, `py_str`, `py_truthy` are Python's
//! `==`, `str()` and `bool()` of a value. What Python answers and this port cannot hold (a lone surrogate, an int past i128, a nesting deeper than
//! [`MAX_DEPTH`]) is Unsupported, never a different answer.

use crate::tune::Raw;
use crate::{Num, PyErr, Result};

/// Deeper than this is refused (Python's own limit is its recursion limit, about 1000 frames: a RecursionError, which the store reader does not catch).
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
            return Ok(Raw::Num(Num::Float(text.parse::<f64>().unwrap_or(f64::NAN))));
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

/// json.dumps of one value with its defaults (ensure_ascii, ", " and ": " separators): what `_key` writes for each part.
pub fn dumps(v: &Raw) -> String {
    match v {
        Raw::None => "null".into(),
        Raw::Bool(b) => (if *b { "true" } else { "false" }).into(),
        Raw::Num(Num::Int(i)) => i.to_string(),
        Raw::Num(Num::Float(f)) if f.is_nan() => "NaN".into(),
        Raw::Num(Num::Float(f)) if f.is_infinite() => (if *f > 0.0 { "Infinity" } else { "-Infinity" }).into(),
        Raw::Num(Num::Float(f)) => mc_gguf::py_float_repr(*f),
        Raw::Str(s) => {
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
        Raw::List(l) => format!("[{}]", l.iter().map(dumps).collect::<Vec<_>>().join(", ")),
        Raw::Map(m) => format!("{{{}}}", m.iter().map(|(k, v)| format!("{}: {}", dumps(&Raw::Str(k.clone())), dumps(v))).collect::<Vec<_>>().join(", ")),
        Raw::Dict(m) => format!("{{{}}}", m.iter().map(|(k, v)| format!("{}: {}", dumps(k), dumps(v))).collect::<Vec<_>>().join(", ")),
    }
}

/// load_record._key(*parts): json.dumps(list(parts)).
pub fn key_text(parts: &[Raw]) -> String {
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

/// Python's `a == b` for two values: bools, ints and floats compare as numbers (True == 1 == 1.0, NaN never equal), dicts by their pairs in any order.
pub fn py_eq(a: &Raw, b: &Raw) -> bool {
    if let (Some(x), Some(y)) = (as_num(a), as_num(b)) {
        return num_eq(x, y);
    }
    match (a, b) {
        (Raw::None, Raw::None) => true,
        (Raw::Str(x), Raw::Str(y)) => x == y,
        (Raw::List(x), Raw::List(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| py_eq(p, q)),
        (Raw::Map(_) | Raw::Dict(_), Raw::Map(_) | Raw::Dict(_)) => {
            let pairs = |v: &Raw| -> Vec<(Raw, Raw)> {
                match v {
                    Raw::Map(m) => m.iter().map(|(k, v)| (Raw::Str(k.clone()), v.clone())).collect(),
                    Raw::Dict(m) => m.clone(),
                    _ => vec![],
                }
            };
            let (x, y) = (pairs(a), pairs(b));
            x.len() == y.len() && x.iter().all(|(k, v)| y.iter().any(|(k2, v2)| py_eq(k, k2) && py_eq(v, v2)))
        }
        _ => false,
    }
}

/// Python's repr() of a value (strings quoted as Python quotes them).
pub fn py_repr(v: &Raw) -> String {
    match v {
        Raw::Str(s) => mc_gguf::py_repr(s),
        Raw::List(l) => format!("[{}]", l.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Raw::Map(m) => format!("{{{}}}", m.iter().map(|(k, v)| format!("{}: {}", mc_gguf::py_repr(k), py_repr(v))).collect::<Vec<_>>().join(", ")),
        Raw::Dict(m) => format!("{{{}}}", m.iter().map(|(k, v)| format!("{}: {}", py_repr(k), py_repr(v))).collect::<Vec<_>>().join(", ")),
        other => py_str(other),
    }
}

/// Python's str() of a value.
pub fn py_str(v: &Raw) -> String {
    match v {
        Raw::None => "None".into(),
        Raw::Bool(b) => (if *b { "True" } else { "False" }).into(),
        Raw::Num(Num::Int(i)) => i.to_string(),
        Raw::Num(Num::Float(f)) if f.is_nan() => "nan".into(),
        Raw::Num(Num::Float(f)) if f.is_infinite() => (if *f > 0.0 { "inf" } else { "-inf" }).into(),
        Raw::Num(Num::Float(f)) => mc_gguf::py_float_repr(*f),
        Raw::Str(s) => s.clone(),
        other => py_repr(other),
    }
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
        assert_eq!(dumps(&v), "{\"a\": [1, 0, -0.0, 150.0, Infinity, NaN, -Infinity, true, null]}");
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
        assert_eq!(key_text(&[s("GPU é"), s("b"), i(65536), Raw::Bool(false), Raw::None, s("q\"\\\u{7f}\u{1}😀")]),
                   "[\"GPU \\u00e9\", \"b\", 65536, false, null, \"q\\\"\\\\\\u007f\\u0001\\ud83d\\ude00\"]");
        assert_eq!(key_text(&[f(65536.0), f(0.1), f(f64::NAN), f(f64::INFINITY)]), "[65536.0, 0.1, NaN, Infinity]");
    }

    #[test]
    fn python_value_rules() {
        assert!(py_eq(&Raw::Bool(true), &i(1)) && py_eq(&i(1), &f(1.0)) && !py_eq(&f(f64::NAN), &f(f64::NAN)) && !py_eq(&s("1"), &i(1)));
        assert!(py_eq(&Raw::Map(vec![("a".into(), i(1)), ("b".into(), i(2))]), &Raw::Map(vec![("b".into(), f(2.0)), ("a".into(), Raw::Bool(true))])));
        assert!(!py_eq(&i(i128::from(1u64 << 53) + 1), &f((1u64 << 53) as f64)));
        assert_eq!(py_str(&Raw::List(vec![s("a'"), Raw::None, Raw::Bool(true), f(1e16), f(f64::NAN)])), "[\"a'\", None, True, 1e+16, nan]");
        assert_eq!(py_str(&Raw::Map(vec![("k".into(), s("v"))])), "{'k': 'v'}");
        assert_eq!((py_str(&Raw::None), py_str(&f(2.5)), py_str(&s("x"))), ("None".to_string(), "2.5".to_string(), "x".to_string()));
        assert!(py_truthy(&f(f64::NAN)) && !py_truthy(&f(-0.0)) && !py_truthy(&Raw::Map(vec![])) && py_truthy(&s(" ")) && !py_truthy(&i(0)));
    }
}
