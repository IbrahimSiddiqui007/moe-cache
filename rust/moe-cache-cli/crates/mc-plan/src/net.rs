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
pub const PATCH_READ: &[&str] = &["BORROW_LIMITED", "DECODE_STATS", "DYN_CPU_SHARE", "SCALE_COUNT", "WARM_PROFILE", "WARMUP"];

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
}
