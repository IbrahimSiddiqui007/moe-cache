//! The launcher's argument helpers and say()'s name rewrite: bin/mcinc_net.py `split_equals_flags`, `flag_positions`, `arg_after`,
//! the `LLAMA_VALUE_FLAGS` table (bin/moe_cache_llama_flags.py) and bin/njae_env.py `message_names` with its `PATCH_READ` names, plus the recorder say() feeds
//! (`_TL.notes`: (text, is_error) in order). Every later launch stage reads its flags through these. The oracle is the fuzz's "net" part
//! (tests/launch_plan_contract_test.py net_fuzz), compared with the Python of the same run (not pinned: the table moves with the llama.cpp pin).

use mc_gguf::py_isspace;

/// llama.cpp b13565's flags that take a value (bin/moe_cache_llama_flags.py, generated from common/arg.cpp). A copy, sorted: the oracle test
/// fails when it differs from the Python table, and a llama.cpp pin bump regenerates both.
pub const LLAMA_FLAGS_PIN: &str = "b13565";
pub const LLAMA_VALUE_FLAGS: &[&str] = &[
    "--adaptive-decay", "--adaptive-target", "--alias", "--api-key", "--api-key-file", "--api-prefix", "--attention", "--audio", "--batch-size",
    "--binary-file", "--cache-disk", "--cache-disk-max-size", "--cache-disk-min-tokens", "--cache-ram", "--cache-reuse", "--cache-type-k",
    "--cache-type-k-draft", "--cache-type-v", "--cache-type-v-draft", "--chat-template", "--chat-template-file", "--chat-template-kwargs",
    "--checkpoint-min-step", "--chunk", "--chunk-separator", "--chunk-size", "--chunks", "--cls-separator", "--color", "--connect-code", "--context-file",
    "--control-vector", "--control-vector-layer-range", "--control-vector-scaled", "--cors-headers", "--cors-methods", "--cors-origins", "--cpu-mask",
    "--cpu-mask-batch", "--cpu-mask-batch-draft", "--cpu-mask-draft", "--cpu-range", "--cpu-range-batch", "--cpu-range-batch-draft", "--cpu-range-draft",
    "--cpu-strict", "--cpu-strict-batch", "--cpu-strict-batch-draft", "--cpu-strict-draft", "--ctx-checkpoints", "--ctx-size", "--device", "--device-draft",
    "--diffusion-add-gumbel-noise", "--diffusion-alg-temp", "--diffusion-algorithm", "--diffusion-block-length", "--diffusion-cfg-scale", "--diffusion-eps",
    "--diffusion-steps", "--docker-repo", "--draft", "--draft-max", "--draft-min", "--draft-n", "--draft-n-min", "--draft-p-min", "--draft-p-split",
    "--dry-allowed-length", "--dry-base", "--dry-multiplier", "--dry-penalty-last-n", "--dry-sequence-breaker", "--dynatemp-exp", "--dynatemp-range",
    "--embd-normalize", "--embd-output-format", "--embd-separator", "--epochs", "--file", "--fit", "--fit-ctx", "--fit-print", "--fit-target", "--flash-attn",
    "--frequency-penalty", "--from-chunk", "--gpu-layers", "--gpu-layers-draft", "--grammar", "--grammar-file", "--grp-attn-n", "--grp-attn-w",
    "--hellaswag-tasks", "--hf-file", "--hf-repo", "--hf-repo-draft", "--hf-token", "--host", "--image", "--image-max-tokens", "--image-min-tokens",
    "--in-file", "--in-prefix", "--in-suffix", "--json-schema", "--json-schema-file", "--junk", "--keep", "--kl-divergence-base", "--kv-unified-per-slot",
    "--lazy-mode", "--learning-rate", "--learning-rate-decay-epochs", "--learning-rate-min", "--load-mode", "--log-colors", "--log-file", "--log-prompts-dir",
    "--log-verbosity", "--logit-bias", "--logits-output-dir", "--lookup-cache-dynamic", "--lookup-cache-static", "--lora", "--lora-scaled", "--main-gpu",
    "--mcp-servers-config", "--mcp-servers-json", "--media-path", "--method", "--min-p", "--mirostat", "--mirostat-ent", "--mirostat-lr", "--mmproj",
    "--mmproj-url", "--model", "--model-draft", "--model-url", "--models-dir", "--models-max", "--models-memory-margin", "--models-preset",
    "--moe-cache-cpu-share", "--moe-cache-mib", "--mtmd-batch-max-tokens", "--multiple-choice-tasks", "--n-cpu-ffn", "--n-cpu-moe", "--n-cpu-moe-draft",
    "--n-gpu-layers", "--n-gpu-layers-draft", "--n-predict", "--negative-file", "--numa", "--optimizer", "--output", "--output-file", "--output-format",
    "--output-frequency", "--override-kv", "--override-tensor", "--override-tensor-draft", "--parallel", "--path", "--pca-batch", "--pca-iter", "--ple",
    "--poll", "--poll-batch", "--poll-batch-draft", "--poll-draft", "--pooling", "--port", "--pos", "--positive-file", "--ppl-output-type", "--ppl-stride",
    "--predict", "--presence-penalty", "--print-token-count", "--prio", "--prio-batch", "--prio-batch-draft", "--prio-draft", "--probe-chunks", "--prompt",
    "--prompt-cache", "--reasoning", "--reasoning-budget", "--reasoning-budget-message", "--reasoning-effort", "--reasoning-format", "--repeat-last-n",
    "--repeat-penalty", "--reverse-prompt", "--rope-freq-base", "--rope-freq-scale", "--rope-scale", "--rope-scaling", "--rpc", "--sampler-seq", "--samplers",
    "--sampling-seq", "--save-all-logits", "--save-frequency", "--seed", "--sequences", "--server-base", "--service-sock", "--shard", "--sleep-idle-seconds",
    "--slot-prompt-similarity", "--slot-save-path", "--spec-draft-cpu-mask", "--spec-draft-cpu-mask-batch", "--spec-draft-cpu-range",
    "--spec-draft-cpu-range-batch", "--spec-draft-cpu-strict", "--spec-draft-cpu-strict-batch", "--spec-draft-device", "--spec-draft-hf", "--spec-draft-model",
    "--spec-draft-n-cpu-moe", "--spec-draft-n-max", "--spec-draft-n-min", "--spec-draft-n-ubatch", "--spec-draft-ncmoe", "--spec-draft-ngl",
    "--spec-draft-override-tensor", "--spec-draft-p-min", "--spec-draft-p-split", "--spec-draft-poll", "--spec-draft-poll-batch", "--spec-draft-prio",
    "--spec-draft-prio-batch", "--spec-draft-sampling", "--spec-draft-threads", "--spec-draft-threads-batch", "--spec-draft-type-k", "--spec-draft-type-v",
    "--spec-ngram-map-k-min-hits", "--spec-ngram-map-k-size-m", "--spec-ngram-map-k-size-n", "--spec-ngram-map-k4v-min-hits", "--spec-ngram-map-k4v-size-m",
    "--spec-ngram-map-k4v-size-n", "--spec-ngram-min-hits", "--spec-ngram-mod-n-match", "--spec-ngram-mod-n-max", "--spec-ngram-mod-n-min",
    "--spec-ngram-simple-min-hits", "--spec-ngram-simple-size-m", "--spec-ngram-simple-size-n", "--spec-ngram-size-m", "--spec-ngram-size-n",
    "--spec-synth-len", "--spec-synth-rates", "--spec-type", "--split-mode", "--sse-ping-interval", "--ssl-cert-file", "--ssl-key-file", "--swa-checkpoints",
    "--system-prompt", "--system-prompt-file", "--tags", "--temp", "--temperature", "--tensor-filter", "--tensor-split", "--threads", "--threads-batch",
    "--threads-batch-draft", "--threads-draft", "--threads-http", "--timeout", "--tools", "--tools-runtime", "--top-k", "--top-n-sigma", "--top-nsigma",
    "--top-p", "--tts-lang", "--tts-speaker-file", "--tts-speaker-text", "--tts-voice", "--typical", "--typical-p", "--ubatch-size", "--ui-config",
    "--ui-config-file", "--val-split", "--verbosity", "--video", "--video-ffmpeg-dir", "--video-fps", "--video-timestamp-interval", "--webui-config",
    "--webui-config-file", "--weight-decay", "--winogrande-tasks", "--xtc-probability", "--xtc-threshold", "--yarn-attn-factor", "--yarn-beta-fast",
    "--yarn-beta-slow", "--yarn-ext-factor", "--yarn-orig-ctx", "-C", "-Cb", "-Cbd", "-Cd", "-Cr", "-Crb", "-Crbd", "-Crd", "-a", "-b", "-bf", "-c", "-cdisk",
    "-cms", "-co", "-cram", "-ctk", "-ctkd", "-ctv", "-ctvd", "-ctxcp", "-decay-epochs", "-dev", "-devd", "-dr", "-epochs", "-f", "-fa", "-fit", "-fitc",
    "-fitp", "-fitt", "-gan", "-gaw", "-hf", "-hfd", "-hff", "-hfr", "-hfrd", "-hft", "-j", "-jf", "-l", "-lcd", "-lcs", "-lm", "-lr", "-lr-min", "-lv",
    "-lzm", "-m", "-md", "-mg", "-mm", "-mmu", "-mu", "-n", "-ncffn", "-ncmoe", "-ncmoed", "-ngl", "-ngld", "-np", "-npl", "-npp", "-ns", "-ntg", "-o",
    "-ofreq", "-opt", "-ot", "-otd", "-p", "-ptc", "-r", "-rea", "-s", "-sm", "-sps", "-sys", "-sysf", "-t", "-tb", "-tbd", "-td", "-to", "-ts", "-ub",
    "-val-split", "-wd",
];

/// The settings the patched llama-server reads under the old name: a message naming one keeps MOE_CACHE_ (bin/njae_env.py PATCH_READ; a copy, checked by the oracle).
pub const PATCH_READ: &[&str] = &["DECODE_STATS"];

fn is_ascii_word(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// `^--[A-Za-z][A-Za-z0-9_-]*`: the length of that prefix of x, or None.
fn long_flag_head(x: &str) -> Option<usize> {
    let b = x.as_bytes();
    if b.len() < 3 || &b[..2] != b"--" || !b[2].is_ascii_alphabetic() {
        return None;
    }
    let mut i = 3;
    while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'-') {
        i += 1;
    }
    Some(i)
}

/// split_equals_flags: `--name=value` (a long flag) becomes `--name value`, and a long flag's `_` becomes `-` (llama.cpp's own rule), once; short flags and
/// every other token stay. Python's second pattern ends in `$`, which also matches before a last "\n": `--host\n` is a flag there, and keeps its "\n".
pub fn split_equals_flags(extra: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(extra.len());
    for x in extra {
        match long_flag_head(x) {
            Some(h) if x.as_bytes().get(h) == Some(&b'=') => {
                out.push(x[..h].replace('_', "-"));
                out.push(x[h + 1..].to_string());
            }
            Some(h) if h == x.len() || (h + 1 == x.len() && x.ends_with('\n')) => out.push(x.replace('_', "-")),
            _ => out.push(x.clone()),
        }
    }
    out
}

/// flag_positions: the indexes of args that are flags or words, not the value of a value flag before them (a value flag takes the next token whatever it is).
pub fn flag_positions(args: &[String]) -> Vec<usize> {
    let (mut out, mut skip) = (Vec::new(), false);
    for (i, a) in args.iter().enumerate() {
        if skip {
            skip = false;
            continue;
        }
        out.push(i);
        skip = LLAMA_VALUE_FLAGS.binary_search(&a.as_str()).is_ok();
    }
    out
}

/// arg_after: the value of the last of these flags in args: `NAME VALUE` where NAME stands as a flag (not a value), or a long `NAME=VALUE`.
pub fn arg_after<'a>(args: &'a [String], names: &[&str]) -> Option<&'a str> {
    let pos = flag_positions(args);
    let mut v = None;
    for (i, a) in args.iter().enumerate() {
        if names.contains(&a.as_str()) && i + 1 < args.len() && pos.binary_search(&i).is_ok() {
            v = Some(args[i + 1].as_str());
        } else if a.starts_with("--") {
            if let Some((head, rest)) = a.split_once('=') {
                if names.contains(&head) {
                    v = Some(rest);
                }
            }
        }
    }
    v
}

/// message_names: a launcher line ("njae: ..." after leading whitespace, Python's str.lstrip) names a setting the way users know it: MOE_CACHE_X -> NJAE_X, where
/// MOE_CACHE_ is not preceded by [A-Za-z0-9_] and is not one of PATCH_READ ending there (not followed by [A-Z0-9_]). Any other text is returned unchanged.
pub fn message_names(text: &str) -> String {
    if !text.trim_start_matches(py_isspace).starts_with("njae:") {
        return text.to_string();
    }
    const OLD: &str = "MOE_CACHE_";
    let (mut out, mut last) = (String::with_capacity(text.len()), 0);
    let mut from = 0;
    while let Some(k) = text[from..].find(OLD) {
        let at = from + k;
        let after = &text[at + OLD.len()..];
        let before_ok = !text[..at].chars().next_back().is_some_and(is_ascii_word);
        let kept = PATCH_READ.iter().any(|n| after.starts_with(n) && !after[n.len()..].chars().next().is_some_and(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'));
        if before_ok && !kept {
            out.push_str(&text[last..at]);
            out.push_str("NJAE_");
            last = at + OLD.len();
        }
        from = at + OLD.len();
    }
    out.push_str(&text[last..]);
    out
}

/// What say() records while a plan is built: (text after message_names, is_error), in order (bin/moe_cache.py say and _TL.notes). The CLI prints them (not ported yet).
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Notes(pub Vec<(String, bool)>);

impl Notes {
    pub fn say(&mut self, msg: &str, err: bool) {
        self.0.push((message_names(msg), err));
    }
}

// ---- the LAN address rules (bin/moe_cache_lan.py) and the --lan stage (bin/mcinc_loads.py lan_stage, bin/mcinc_net.py bind_host) ----

/// Python's str.strip(): Unicode whitespace and the separators \x1c-\x1f.
fn py_strip(s: &str) -> &str {
    s.trim_matches(py_isspace)
}

/// An address as Python's ipaddress holds it.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Ip {
    V4(u32),
    V6(u128),
}

/// ipaddress.IPv4Address(text): four dot-separated ASCII decimal parts of 1-3 digits, no leading zero, each at most 255; no "/".
fn py_ipv4(s: &str) -> Option<u32> {
    if s.is_empty() || s.contains('/') {
        return None;
    }
    let parts: Vec<&str> = s.split('.').collect();
    if parts.len() != 4 {
        return None;
    }
    let mut v = 0u32;
    for p in parts {
        if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) || p.len() > 3 || (p != "0" && p.starts_with('0')) {
            return None;
        }
        let n: u32 = p.parse().ok()?;
        if n > 255 {
            return None;
        }
        v = (v << 8) | n;
    }
    Some(v)
}

/// ipaddress.IPv6Address(text) of a text with no scope id: Python's _ip_int_from_string, rule by rule (at most 45 characters, at most 9 colon parts, an
/// IPv4 tail, one "::", hextets of 1-4 ASCII hex digits). Every valid address is 45 characters or less, so the length rule refuses nothing an older Python takes.
fn py_ipv6(s: &str) -> Option<u128> {
    if s.is_empty() || s.contains('/') || s.chars().count() > 45 {
        return None;
    }
    let mut parts: Vec<String> = s.splitn(10, ':').map(String::from).collect();
    if parts.len() < 3 {
        return None;
    }
    if parts.last().is_some_and(|p| p.contains('.')) {
        let v4 = py_ipv4(&parts.pop()?)?;
        parts.push(format!("{:x}", v4 >> 16));
        parts.push(format!("{:x}", v4 & 0xffff));
    }
    if parts.len() > 9 {
        return None;
    }
    let mut skip = None;
    for (i, p) in parts.iter().enumerate().take(parts.len() - 1).skip(1) {
        if p.is_empty() {
            if skip.is_some() {
                return None;
            }
            skip = Some(i);
        }
    }
    let n = parts.len();
    let (hi, lo, skipped) = match skip {
        Some(k) => {
            let (mut hi, mut lo) = (k, n - k - 1);
            if parts[0].is_empty() {
                hi -= 1;
                if hi != 0 {
                    return None;
                }
            }
            if parts[n - 1].is_empty() {
                lo -= 1;
                if lo != 0 {
                    return None;
                }
            }
            if hi + lo > 7 {
                return None;
            }
            (hi, lo, 8 - (hi + lo))
        }
        None => {
            if n != 8 || parts[0].is_empty() || parts[n - 1].is_empty() {
                return None;
            }
            (8, 0, 0)
        }
    };
    let hextet = |h: &str| -> Option<u128> {
        if h.is_empty() || h.len() > 4 || !h.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        u128::from_str_radix(h, 16).ok()
    };
    let mut ip = 0u128;
    for p in &parts[..hi] {
        ip = (ip << 16) | hextet(p)?;
    }
    ip = ip.checked_shl(16 * skipped as u32).unwrap_or(0);
    for p in &parts[n - lo..] {
        ip = (ip << 16) | hextet(p)?;
    }
    Some(ip)
}

/// moe_cache_lan._parse: strip whitespace and brackets; a scope id (`fe80::1%eth0`: not empty, no second '%') is split off and the rest must be IPv6;
/// else IPv4, then IPv6 (ipaddress.ip_address).
fn parse_addr(addr: &str) -> Option<Ip> {
    let s = py_strip(addr).trim_matches(['[', ']']);
    match s.split_once('%') {
        Some((a, scope)) => (!scope.is_empty() && !scope.contains('%')).then(|| py_ipv6(a).map(Ip::V6)).flatten(),
        None => py_ipv4(s).map(Ip::V4).or_else(|| py_ipv6(s).map(Ip::V6)),
    }
}

/// classify: "loopback" | "private" | "public" | "any" (0.0.0.0 / ::) | "bad"; ::ffff:a.b.c.d is judged as a.b.c.d. Private: 10/8, 172.16/12, 192.168/16,
/// 169.254/16, 100.64/10, fc00::/7, fe80::/10.
pub fn classify(addr: &str) -> &'static str {
    let ip = match parse_addr(addr) {
        None => return "bad",
        Some(Ip::V6(x)) if x >> 32 == 0xffff => Ip::V4(x as u32),
        Some(ip) => ip,
    };
    match ip {
        Ip::V4(0) | Ip::V6(0) => "any",
        Ip::V4(x) if x >> 24 == 127 => "loopback",
        Ip::V6(1) => "loopback",
        Ip::V4(x) if x >> 24 == 10 || x >> 20 == 0xac1 || x >> 16 == 0xc0a8 || x >> 16 == 0xa9fe || x >> 22 == 0x191 => "private",
        Ip::V6(x) if x >> 121 == 0x7e || x >> 118 == 0x3fa => "private",
        _ => "public",
    }
}

/// is_loopback_host: a --host value that keeps llama-server on this PC (empty: llama-server's own 127.0.0.1; "localhost" in any case).
pub fn is_loopback_host(host: &str) -> bool {
    let h = py_strip(host).trim_matches(['[', ']']).to_lowercase();
    h.is_empty() || h == "localhost" || classify(&h) == "loopback"
}

/// pick_address: (the private address --lan tells the user, None) or (None, the refusal sentence). `want` (when not empty) must be a private address of this
/// PC; else the first private one, 192.168.* and 10.* first, then by text.
pub fn pick_address(addrs: &[String], want: Option<&str>) -> (Option<String>, Option<String>) {
    let mut private: Vec<&String> = addrs.iter().filter(|a| classify(a) == "private").collect();
    let home = |a: &str| !(a.starts_with("192.168.") || a.starts_with("10."));
    private.sort_by(|a, b| (home(a), a.as_str()).cmp(&(home(b), b.as_str())));
    let list = |v: &[&String], none: &str| {
        let j = v.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ");      // Python's `", ".join(v) or none`: an empty text too (a list of one "")
        if j.is_empty() { none.to_string() } else { j }
    };
    if let Some(w) = want.filter(|w| !w.is_empty()) {
        if classify(w) != "private" {
            return (None, Some(format!("--lan-address {w} is not a private (home network) address of this PC; private ones here: {}", list(&private, "none found"))));
        }
        if !addrs.iter().any(|a| a == w) {
            return (None, Some(format!("{w} is not an address of this PC (found: {})", list(&addrs.iter().collect::<Vec<_>>(), "none"))));
        }
        return (Some(w.to_string()), None);
    }
    match private.first() {
        Some(a) => (Some(a.to_string()), None),
        None => (None, Some("no private (home network) address found on this PC, so --lan has nothing safe to listen on. Connect to the network, or give the address \
                               yourself with --lan-address ADDR".to_string())),
    }
}

/// check_bind: None when a server may listen on `host`, else the refusal sentence. Loopback and private: yes; a public address, or every card (0.0.0.0 / ::)
/// on a PC with a public address (always for ::, whose IPv6 cards this check cannot see): only with allow_public.
pub fn check_bind(host: &str, addrs: &[String], allow_public: bool) -> Option<String> {
    if is_loopback_host(host) {
        return None;
    }
    let kind = classify(host);
    if kind == "bad" {
        return Some(format!("'{host}' is not an IP address"));
    }
    if kind == "loopback" || kind == "private" || allow_public {
        return None;
    }
    if kind == "any" && matches!(parse_addr(host), Some(Ip::V6(_))) {
        return Some(format!("{host} would listen on every network card, including IPv6 ones this check cannot see: refused. Use --lan (one home-network address) or add --allow-public"));
    }
    if kind == "public" {
        return Some(format!("{host} is a public (internet) address: refused. Use a home-network address, a VPN address, or add --allow-public if you really mean it"));
    }
    addrs.iter().find(|a| classify(a) == "public").map(|p| {
        format!("{host} would listen on every network card, and this PC has a public address ({p}): refused. Use --lan (one home-network address) or add --allow-public")
    })
}

/// risk_lines: what the launcher says when it opens a network address (the key itself is never printed).
pub fn risk_lines(url: &str, key_file: Option<&str>) -> Vec<String> {
    let mut out = vec![format!("njae: LAN: listening on {url}")];
    if let Some(k) = key_file.filter(|k| !k.is_empty()) {
        out.push(format!("njae: LAN: the API key is stored in {k} (`python3 bin/moe_cache.py key` prints it); every request needs it"));
    }
    out.push("njae: LAN: this is plain http: anyone who can watch your network can read the key and your chats. Use it on a network you trust \
              (or over a VPN); do not forward this port on your router (docs/guides/lan-access.md)".to_string());
    out
}

/// bind_host: the address llama-server will listen on: --host in `extra` (llama-server's command line wins), else LLAMA_ARG_HOST (`env_host`, stripped), else "".
pub fn bind_host(extra: &[String], env_host: Option<&str>) -> String {
    match arg_after(extra, &["--host"]) {
        Some(v) if !v.is_empty() => v.to_string(),
        _ => py_strip(env_host.unwrap_or("")).to_string(),
    }
}

/// bind_host_source: where bind_host took its value from, for the messages.
pub fn bind_host_source(extra: &[String]) -> &'static str {
    if arg_after(extra, &["--host"]).is_some_and(|v| !v.is_empty()) { "--host" } else { "LLAMA_ARG_HOST" }
}

/// The test hook of local_addresses (NJAE_LAN_ADDRS, read before MOE_CACHE_LAN_ADDRS): comma-separated, each stripped, empty ones dropped. The system probe
/// itself (sockets, the host name) is not ported.
pub fn lan_addrs_hook(text: &str) -> Vec<String> {
    text.split(',').map(py_strip).filter(|a| !a.is_empty()).map(String::from).collect()
}

/// The --lan options lan_stage reads.
#[derive(Debug, Clone, Default)]
pub struct LanOpt {
    pub lan: bool,
    pub lan_address: Option<String>,
    pub allow_public: bool,
}

/// lan_stage: --lan picks the home-network address to tell the user and adds `--host 0.0.0.0` to `extra`; any --host (or LLAMA_ARG_HOST) is checked.
/// Ok(the address to tell, None without --lan) or Err(the SystemExit text). `addrs`: this PC's addresses (local_addresses).
pub fn lan_stage(opt: &LanOpt, extra: &mut Vec<String>, addrs: &[String], env_host: Option<&str>) -> Result<Option<String>, String> {
    let mut lan_addr = None;
    if opt.lan || !bind_host(extra, env_host).is_empty() {
        if opt.lan {
            if arg_after(extra, &["--host"]).is_some_and(|v| !v.is_empty()) {
                return Err("--lan chooses the address itself: remove --host (or name the address with --lan-address ADDR)".to_string());
            }
            let (a, err) = pick_address(addrs, opt.lan_address.as_deref());
            if let Some(e) = err {
                return Err(format!("--lan: {e}"));
            }
            lan_addr = a;
            extra.extend(["--host".to_string(), "0.0.0.0".to_string()]);
        }
        let bh = bind_host(extra, env_host);
        if let Some(e) = (!bh.is_empty()).then(|| check_bind(&bh, addrs, opt.allow_public)).flatten() {
            return Err(if opt.lan { format!("--lan: {e}") } else { format!("{}: {e}", bind_host_source(extra)) });
        }
    }
    Ok(lan_addr)
}

// ---- the API key stage (bin/mcinc_loads.py api_key_stage, bin/mcinc_net.py take_secret_flag_from_args) ----

/// A dry run's stand-in for a key not made yet (--dry-run, --plan-json write no key file; the plan shows LLAMA_API_KEY hidden and nothing starts with it).
pub const DRY_RUN_KEY: &str = "(made at start)";

/// take_secret_flag_from_args: remove every `FLAG VALUE` / `FLAG=VALUE` from `extra` and return the last value. `launcher_words`: a next word starting with
/// "--" is the launcher's next option, not the value (both stay).
pub fn take_secret_flag_from_args(extra: &mut Vec<String>, flag: &str, launcher_words: bool) -> Option<String> {
    let pre = format!("{flag}=");
    let mut key = None;
    let mut i = 0;
    while i < extra.len() {
        if extra[i] == flag && i + 1 < extra.len() && !(launcher_words && extra[i + 1].starts_with("--")) {
            key = Some(extra[i + 1].clone());
            extra.drain(i..i + 2);
        } else if let Some(v) = extra[i].strip_prefix(pre.as_str()) {
            key = Some(v.to_string());
            extra.remove(i);
        } else {
            i += 1;
        }
    }
    key
}

/// The options api_key_stage reads (`port` as the launcher prints it).
#[derive(Debug, Clone, Default)]
pub struct KeyOpt {
    pub api_key: Option<String>,
    pub agent: bool,
    pub project: bool,
    pub lan: bool,
    pub port: String,
}

/// What api_key_stage reads from outside: the key file's path and its key now ("" when none), LLAMA_ARG_HOST, whether LLAMA_ARG_CORS_ORIGINS is set, the dry run.
#[derive(Debug, Clone)]
pub struct KeyEnv<'a> {
    pub key_file: &'a str,
    pub stored: &'a str,
    pub env_host: Option<&'a str>,
    pub cors_env: bool,
    pub dry: bool,
}

/// api_key_stage: a key on our command line or after `--` goes to llama-server as LLAMA_API_KEY (taken out of `extra`); agent mode, --project, --lan and any
/// non-loopback --host get the stored per-user key (`make_key` makes it on a real start when there is none; a dry run uses DRY_RUN_KEY and makes nothing);
/// without --cors-origins / LLAMA_ARG_CORS_ORIGINS the browser allow-list is localhost. Returns (the key, as Python's value: None, "" or the key; the env).
pub fn api_key_stage(opt: &KeyOpt, extra: &mut Vec<String>, lan_addr: Option<&str>, env: &KeyEnv, make_key: &mut dyn FnMut() -> String, notes: &mut Notes)
                     -> (Option<String>, Vec<(String, String)>) {
    let given = take_secret_flag_from_args(extra, "--api-key", false);
    let mut api_key = if given.as_deref().is_some_and(|k| !k.is_empty()) { given } else { opt.api_key.clone() };      // Python `a or b`
    let bh = bind_host(extra, env.env_host);
    let host_open = !bh.is_empty() && !is_loopback_host(&bh);
    let mut stored = env.stored.to_string();
    if api_key.as_deref().map_or(true, str::is_empty) && (opt.agent || opt.project || opt.lan || host_open) {
        let k = if !stored.is_empty() {
            stored.clone()
        } else if env.dry {
            DRY_RUN_KEY.to_string()
        } else {
            stored = make_key();
            stored.clone()
        };
        let later = if k == DRY_RUN_KEY { " when the server starts (a dry run writes no file)" } else { "" };
        let why = if opt.lan {
            "--lan: other computers can reach it".to_string()
        } else if host_open {
            format!("{} {bh}: other computers can reach it", bind_host_source(extra))
        } else {
            "agent mode / projects keep conversations on disk".to_string()
        };
        notes.say(&format!("njae: this server needs an API key ({why}); it is {}stored in {}{later} (`python3 bin/moe_cache.py key` prints it; `connect hermes|opencode \
                            --write` puts it into the agent's config)", if later.is_empty() { "" } else { "made and " }, env.key_file), false);
        api_key = Some(k);
    }
    if opt.lan {
        let file = (api_key.as_deref() == Some(stored.as_str())).then_some(env.key_file);
        for line in risk_lines(&format!("http://{}:{}", lan_addr.unwrap_or("None"), opt.port), file) {
            notes.say(&line, false);
        }
    }
    let mut key_env = Vec::new();
    if let Some(k) = api_key.as_deref().filter(|k| !k.is_empty()) {
        key_env.push(("LLAMA_API_KEY".to_string(), k.to_string()));
    }
    if !extra.iter().any(|x| x == "--cors-origins") && !env.cors_env {
        key_env.push(("LLAMA_ARG_CORS_ORIGINS".to_string(), "localhost".to_string()));
        notes.say("njae: browser access: only pages from this machine's own server may call the API (LLAMA_ARG_CORS_ORIGINS=localhost); a web app on another origin \
                   gets HTTP 403: pass -- --cors-origins http://localhost:3000 (its address) to allow it", false);
    }
    (api_key, key_env)
}


#[cfg(test)]
mod tests {
    use super::*;

    fn v(x: &[&str]) -> Vec<String> {
        x.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn table_sorted_for_binary_search() {
        assert!(LLAMA_VALUE_FLAGS.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn split_and_after() {
        assert_eq!(split_equals_flags(&v(&["--ctx_size=8192", "-c=1", "--host\n", "--=a", "--a b=c"])), v(&["--ctx-size", "8192", "-c=1", "--host\n", "--=a", "--a b=c"]));
        let a = v(&["--alias", "-c", "8192"]);
        assert_eq!(flag_positions(&a), vec![0, 2]);
        assert_eq!(arg_after(&a, &["-c"]), None);
        assert_eq!(arg_after(&v(&["-c", "1", "--ctx-size=2"]), &["-c", "--ctx-size"]), Some("2"));
    }

    #[test]
    fn names_in_messages() {
        assert_eq!(message_names("njae: MOE_CACHE_GGUF and MOE_CACHE_DECODE_STATS, MOE_CACHE_DECODE_STATSX"), "njae: NJAE_GGUF and MOE_CACHE_DECODE_STATS, NJAE_DECODE_STATSX");
        assert_eq!(message_names("\u{1c}njae: aMOE_CACHE_X éMOE_CACHE_X"), "\u{1c}njae: aMOE_CACHE_X éNJAE_X");
        assert_eq!(message_names("moe-cache: MOE_CACHE_X"), "moe-cache: MOE_CACHE_X");
        let mut n = Notes::default();
        n.say("njae: MOE_CACHE_X", true);
        assert_eq!(n.0, vec![("njae: NJAE_X".to_string(), true)]);
    }

    #[test]
    fn address_rules() {
        for (a, k) in [("127.0.0.1", "loopback"), ("::1", "loopback"), ("[::1]", "loopback"), ("::ffff:127.0.0.1", "loopback"), ("fe80::1%eth0", "private"), ("::ffff:10.0.0.1", "private"),
                       ("100.64.0.0", "private"), ("100.128.0.1", "public"), ("fd00::1", "private"), ("febf::1", "private"), ("fec0::1", "public"), ("::", "any"), ("::ffff:0.0.0.0", "any"),
                       ("1.2.3.04", "bad"), ("fe80::1%", "bad"), ("1.2.3.4%x", "bad"), ("1::2::3", "bad"), ("1:2:3:4:5:6:7:8", "public"), ("1:2:3:4:5:6:7:8:9", "bad"), ("::1.2.3.4", "public"),
                       ("12345::1", "bad"), ("localhost", "bad"), ("", "bad")] {
            assert_eq!(classify(a), k, "{a}");
        }
        assert!(is_loopback_host(" LOCALHOST ") && is_loopback_host("") && !is_loopback_host("0.0.0.0"));
        let v = |x: &[&str]| x.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(pick_address(&v(&["203.0.113.5", "172.16.4.4", "10.0.0.10", "10.0.0.9"]), None).0.as_deref(), Some("10.0.0.10"));
        assert!(check_bind("0.0.0.0", &v(&["192.168.1.20", "203.0.113.5"]), false).unwrap().contains("(203.0.113.5)"));
        let mut extra = v(&[]);
        let opt = LanOpt { lan: true, ..Default::default() };
        assert_eq!(lan_stage(&opt, &mut extra, &v(&["192.168.1.20"]), None), Ok(Some("192.168.1.20".to_string())));
        assert_eq!(extra, v(&["--host", "0.0.0.0"]));
    }

    #[test]
    fn api_key_rules() {
        let v = |x: &[&str]| x.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let mut e = v(&["--api-key", "a", "-c", "8", "--api-key=b", "--api-key"]);
        assert_eq!(take_secret_flag_from_args(&mut e, "--api-key", false).as_deref(), Some("b"));
        assert_eq!(e, v(&["-c", "8", "--api-key"]));
        let mut e = v(&["--api-key", "--port"]);
        assert_eq!(take_secret_flag_from_args(&mut e, "--api-key", true), None);
        let opt = KeyOpt { agent: true, port: "8080".into(), ..Default::default() };
        let env = KeyEnv { key_file: "/k/api.key", stored: "", env_host: None, cors_env: false, dry: true };
        let (mut n, mut extra) = (Notes::default(), v(&[]));
        let (k, ke) = api_key_stage(&opt, &mut extra, None, &env, &mut || panic!("a dry run makes no key"), &mut n);
        assert_eq!(k.as_deref(), Some(DRY_RUN_KEY));
        assert_eq!(ke[0], ("LLAMA_API_KEY".to_string(), DRY_RUN_KEY.to_string()));
        assert!(n.0[0].0.contains("made and stored in /k/api.key when the server starts"));
    }
}
