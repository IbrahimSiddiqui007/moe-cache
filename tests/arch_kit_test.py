#!/usr/bin/env python3
"""tests for patches/arch_kit (TOOLS-1768): the parity math, the dump reader and touch_points.py. numpy only, no model.

  python3 tests/arch_kit_test.py                     # synthetic arrays + a fake llama.cpp tree
  ARCH_KIT_LLAMA_SRC=/path/llama.cpp python3 tests/arch_kit_test.py   # also: touch_points finds every MUST site in a real tree
"""
import json
import math
import os
import subprocess
import sys
import shutil
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "patches", "arch_kit")
sys.path.insert(0, KIT)
import arch_kit_report as rep  # noqa: E402

FAILS = []


def check(cond, what):
    print(("ok   " if cond else "FAIL ") + what)
    if not cond:
        FAILS.append(what)


def make_pair(n_layer=3, T=8, E=16, V=50, seed=0):
    rng = np.random.default_rng(seed)
    ref = {"tok_embd_out": rng.normal(size=(T, E)).astype(np.float32)}
    for il in range(n_layer):
        for p in rep.LAYER_PROBES:
            shape = (T, 2, E // 2) if p in ("Qcur_normed", "Kcur_normed") else (T, E)
            ref[f"{p}-{il}"] = rng.normal(size=shape).astype(np.float32)
    ref["result_norm"] = rng.normal(size=(T, E)).astype(np.float32)
    ref["logits"] = (rng.normal(size=(T, V)) * 3).astype(np.float32)
    test = {k: v.copy() for k, v in ref.items()}
    return ref, test


def t_identical():
    ref, test = make_pair()
    v = rep.judge(ref, test, 3)
    check(v.passed and v.kld_max == 0.0 and v.top1 == 1.0 and v.first_over is None, "identical arrays PASS with KLD 0")


def t_kld_value():
    # two-token vocab: P = softmax([0, 0]) = (.5, .5), Q = softmax([0, log 3]) = (.25, .75): KL = .5 ln 2 + .5 ln(2/3)
    r = np.array([[0.0, 0.0]], dtype=np.float32)
    t = np.array([[0.0, math.log(3.0)]], dtype=np.float32)
    k = rep.kld_per_position(r, t)[0]
    want = 0.5 * math.log(0.5 / 0.25) + 0.5 * math.log(0.5 / 0.75)
    check(abs(k - want) < 1e-7, f"KLD matches the closed form (float32 input) ({k:.9f} vs {want:.9f})")
    check(rep.kld_per_position(r, r)[0] == 0.0, "KLD of a distribution with itself is 0")
    big = np.array([[1000.0, 0.0]], dtype=np.float32)
    check(np.isfinite(rep.kld_per_position(big, big[:, ::-1].copy())[0]), "KLD is finite for large logits (log-softmax, no overflow)")


def t_first_divergence():
    ref, test = make_pair()
    test["ffn_norm-1"] = test["ffn_norm-1"] * 1.01
    for p in ["ffn_out-1", "l_out-1", "attn_norm-2", "l_out-2", "result_norm"]:
        test[p] = test[p] + 0.1
    test["logits"] = test["logits"] + np.random.default_rng(1).normal(size=test["logits"].shape).astype(np.float32)
    v = rep.judge(ref, test, 3)
    check(not v.passed and v.first_over == "ffn_norm-1", f"first divergence named in graph order (got {v.first_over})")
    txt = rep.format_report(v)
    check("first divergence: ffn_norm-1" in txt and "last probe still matching: ffn_inp-1" in txt, "report names the probe and the last good one")
    check(rep.HINTS["ffn_norm"].split(":")[0] in txt, "report carries the hint for the probe")


def t_small_noise_passes():
    ref, test = make_pair()
    rng = np.random.default_rng(2)
    for k in test:
        test[k] = (test[k] * (1 + rng.normal(size=test[k].shape) * 1e-7)).astype(np.float32)
    v = rep.judge(ref, test, 3)
    check(v.passed, f"float32 rounding noise passes (max KLD {v.kld_max:.2e}, first over {v.first_over})")


def t_tolerance_edges():
    ref, test = make_pair()
    test["logits"] = test["logits"].copy()
    test["logits"][3] += np.linspace(0, 0.2, test["logits"].shape[1]).astype(np.float32)
    v = rep.judge(ref, test, 3)
    check(not v.passed and any("max KLD" in r for r in v.reasons) and v.kld_argmax == 3, "a single bad position fails on max KLD and names it")
    ref2, test2 = make_pair()
    ref2["logits"] = ref2["logits"] * 0.01
    test2["logits"] = ref2["logits"].copy()
    v2 = rep.judge(ref2, test2, 3)
    check(not v2.passed and any("too flat" in r for r in v2.reasons), "flat reference logits fail (the KLD bar would say little)")


def t_shape_and_missing():
    ref, test = make_pair()
    test["l_out-2"] = test["l_out-2"][:-1]
    del test["Qcur_normed-0"]
    test["extra-0"] = np.zeros(3, dtype=np.float32)
    v = rep.judge(ref, test, 3)
    check(not v.passed and v.first_over == "l_out-2" and any("shape differs at l_out-2" in r for r in v.reasons),
          "a shape mismatch fails at its probe, never reshaped")
    check("Qcur_normed-0" in v.not_compared and "extra-0" in v.not_compared, "one-sided probes are listed as not compared")
    ref3, test3 = make_pair()
    ref3["mystery-1"] = test3["mystery-1"] = np.ones(4, dtype=np.float32)
    v3 = rep.judge(ref3, test3, 3)
    check("mystery-1" in v3.unknown_both and "mystery-1" not in v3.not_compared and "on both sides, not a probe" in rep.format_report(v3),
          "a name on both sides that the kit does not know is labelled as such, not as one side only")


def t_warnings():
    ref, test = make_pair()
    v = rep.judge(ref, test, 3)
    check(v.passed and not v.warnings and rep.format_report(v).startswith("PASS:"), "a clean pass has no warnings")
    test["logits"] = (test["logits"] + np.random.default_rng(4).normal(size=test["logits"].shape) * 2e-4).astype(np.float32)
    v = rep.judge(ref, test, 3)
    check(v.passed and rep.KLD_WARN < v.kld_max <= 1e-5 and any("above" in w for w in v.warnings)
          and rep.format_report(v).startswith("PASS, with warnings"), f"a pass over the warn bar says so (max KLD {v.kld_max:.2e})")
    ref, test = make_pair()
    del test["Qcur_normed-1"]
    v = rep.judge(ref, test, 3)
    check(any("Qcur_normed-1" in w for w in v.warnings), "a layer probe on one side only is a warning")
    ref, test = make_pair()
    del test["tok_embd_out"]
    check(not rep.judge(ref, test, 3).warnings, "tok_embd_out on one side only (an existing arch) is not a warning")
    ref = {"logits": ref["logits"]}; test = {"logits": ref["logits"].copy()}
    v = rep.judge(ref, test, 3)
    check(v.n_layer_probes == 0 and any("logits alone" in w for w in v.warnings), "no layer probe compared is a warning")
    big = rep.judge(*make_pair(n_layer=6), 6)
    check(len(big.probes) > 40 and "probe table:" in rep.format_report(big) and "probe table:" not in rep.format_report(big, all_probes=True)
          and rep.format_report(big, all_probes=True).count("l_out-") == 6, "a long probe table is left out of the console only; --all-probes prints every row")


def t_load_dump():
    with tempfile.TemporaryDirectory() as d:
        T, E, V = 4, 6, 10
        rng = np.random.default_rng(3)
        logits = rng.normal(size=(T, V)).astype(np.float32)
        logits.tofile(os.path.join(d, "logits.f32"))
        a = rng.normal(size=(T, E)).astype(np.float32)
        a.tofile(os.path.join(d, "l_out-0.f32"))
        q = rng.normal(size=(T, 2, 3)).astype(np.float32)
        q.tofile(os.path.join(d, "Qcur_normed-0.f32"))
        logits.tofile(os.path.join(d, "result_output.f32"))
        idx = {"n_tokens": T, "n_vocab": V, "tensors": {"l_out-0": {"type": "f32", "shape": [T, E]},
               "Qcur_normed-0": {"type": "f32", "shape": [T, 2, 3]}, "result_output": {"type": "f32", "shape": [T, V]}}, "skipped": []}
        with open(os.path.join(d, "index.json"), "w", encoding="utf-8") as f:
            json.dump(idx, f)
        arrs, _ = rep.load_dump(d)
        check(np.array_equal(arrs["l_out-0"], a) and np.array_equal(arrs["Qcur_normed-0"], q) and np.array_equal(arrs["logits"], logits),
              "dump reader: shapes slowest-first, values exact")
        check("result_output" not in arrs, "result_output folded into logits")
        idx["tensors"]["l_out-0"]["shape"] = [T, E + 1]
        with open(os.path.join(d, "index.json"), "w", encoding="utf-8") as f:
            json.dump(idx, f)
        try:
            rep.load_dump(d)
            check(False, "dump reader refuses a size that does not match the index")
        except ValueError:
            check(True, "dump reader refuses a size that does not match the index")


FAKE = {
    "src/llama-arch.h": "enum llm_arch {\n    LLM_ARCH_FOO,\n    LLM_ARCH_UNKNOWN,\n};\n",
    "src/llama-arch.cpp": '    { LLM_ARCH_FOO,             "foo"              },\n',
    "src/llama-model.cpp": "        case LLM_ARCH_FOO:\n            return new llama_model_foo(params);\n"
                           "    switch (arch) {\n        case LLM_ARCH_FOO:\n            return LLAMA_ROPE_TYPE_NEOX;\n",
    "src/models/models.h": "struct llama_model_foo : public llama_model_base {\n    llama_model_foo(const struct llama_model_params & params) : llama_model_base(params) {}\n};\n"
                           "struct llama_model_bar : public llama_model_foo {\n};\n",
    "src/models/foo.cpp": '#include "models.h"\nvoid llama_model_foo::load_arch_hparams(llama_model_loader & ml) {\n}\n',
    "gguf-py/gguf/constants.py": "class MODEL_ARCH(IntEnum):\n    FOO              = auto()\n\nMODEL_ARCH_NAMES = {\n    MODEL_ARCH.FOO:              \"foo\",\n}\n"
                                 "MODEL_TENSORS = {\n    MODEL_ARCH.FOO: [\n    ],\n}\n",
    "conversion/foo.py": '@ModelBase.register("FooForCausalLM")\n# a comment between decorators\n@ModelBase.example("x")\nclass FooModel(TextModel):\n    model_arch = gguf.MODEL_ARCH.FOO\n',
    "conversion/__init__.py": 'TEXT_MODEL_MAP: dict[str, str] = {\n    "FooForCausalLM": "foo",\n}\nMMPROJ_MODEL_MAP: dict[str, str] = {\n    "FooForCausalLM": "foo_mm",\n}\n',
    "tests/test-llama-archs.cpp": "    if (arch == LLM_ARCH_FOO) {\n",
    "convert_hf_to_gguf.py": "# nothing\n",
}


def t_touch_points_fake():
    with tempfile.TemporaryDirectory() as d:
        for rel, text in FAKE.items():
            os.makedirs(os.path.dirname(os.path.join(d, rel)), exist_ok=True)
            with open(os.path.join(d, rel), "w", encoding="utf-8") as f:
                f.write(text)
        r = subprocess.run([sys.executable, os.path.join(KIT, "touch_points.py"), "--llama-src", d, "--like", "foo", "--new", "baz"],
                           capture_output=True, encoding="utf-8", errors="replace")
        out = r.stdout
        check(r.returncode == 0 and "NOT FOUND" not in out, f"touch_points finds every MUST site in the fake tree (exit {r.returncode})")
        must = out.split("## DECIDE")[0]
        decide = out.split("## DECIDE")[1].split("## CHILD")[0]
        child = out.split("## CHILD")[1]
        for label in ["enum value", "name table", "factory", "class declaration", "model file", "gguf-py arch name",
                      "gguf-py tensor list", "gguf-py enum", "converter class", "converter lazy map", "HF architecture names"]:
            check(f"**{label}" in must, f"touch_points MUST lists: {label}")
        check("src/llama-model.cpp:4" in decide and "tests/test-llama-archs.cpp:1" in decide, "rope-type case and test case go to DECIDE")
        check("src/llama-model.cpp:1" not in decide, "the factory's own case line is not repeated in DECIDE")
        check("llama_model_bar : public llama_model_foo" in child, "a class built on the like goes to CHILD")
        check("foo_mm" not in must, "the mmproj map is not the text converter's lazy map")
        os.remove(os.path.join(d, "gguf-py/gguf/constants.py"))
        os.makedirs(os.path.join(d, "gguf-py/gguf"), exist_ok=True)
        with open(os.path.join(d, "gguf-py/gguf/constants.py"), "w", encoding="utf-8") as f:
            f.write("# layout changed\n")
        r = subprocess.run([sys.executable, os.path.join(KIT, "touch_points.py"), "--llama-src", d, "--like", "foo"], capture_output=True, encoding="utf-8", errors="replace")
        check(r.returncode == 1 and "NOT FOUND" in r.stdout, "a missing MUST site exits 1 (a pin move that changes the layout is caught)")


def t_touch_points_real():
    src = os.environ.get("ARCH_KIT_LLAMA_SRC")
    if not src:
        print("skip touch_points on a real tree (set ARCH_KIT_LLAMA_SRC)")
        return
    for like in ["qwen3", "llama", "qwen2", "gemma3", "qwen3moe", "deepseek2"]:
        r = subprocess.run([sys.executable, os.path.join(KIT, "touch_points.py"), "--llama-src", src, "--like", like], capture_output=True, encoding="utf-8", errors="replace")
        check(r.returncode == 0, f"touch_points on the real tree: every MUST site of {like} found")


def t_nonfinite():
    # Codex review cfc5c2fa #6: a NaN / infinity gave a NaN error, and NaN > tol is False: it used to PASS
    for label, side, probe, val in [("NaN in llama.cpp", "test", "ffn_out-1", np.nan), ("inf in llama.cpp", "test", "l_out-2", np.inf),
                                    ("NaN in the reference", "ref", "attn_norm-0", np.nan), ("-inf in the reference", "ref", "result_norm", -np.inf)]:
        ref, test = make_pair()
        d = ref if side == "ref" else test
        d[probe] = d[probe].copy()
        d[probe].flat[3] = val
        v = rep.judge(ref, test, 3)
        txt = rep.format_report(v)
        check(not v.passed and v.nonfinite_first == probe and v.first_over == probe and f"non-finite value (NaN or infinity) at {probe}" in txt,
              f"{label}: FAIL, first offending probe {probe} named (got {v.nonfinite_first})")
    ref, test = make_pair()
    ref["ffn_out-1"] = ref["ffn_out-1"].copy(); test["ffn_out-1"] = test["ffn_out-1"].copy()
    ref["ffn_out-1"].flat[0] = np.inf; test["ffn_out-1"].flat[0] = np.inf       # equal infinities: inf - inf is NaN, still not a pass
    check(not rep.judge(ref, test, 3).passed, "the same infinity on both sides is still a FAIL")
    ref, test = make_pair()
    test["logits"] = test["logits"].copy(); test["logits"][2, 5] = np.nan
    v = rep.judge(ref, test, 3)
    check(not v.passed and v.nonfinite_first == "logits" and any("KLD" in r or "non-finite" in r for r in v.reasons), "a NaN logit fails")
    ref, test = make_pair()
    test["Qcur_normed-1"] = test["Qcur_normed-1"].copy(); test["Qcur_normed-1"][0, 0, 0] = np.nan
    test["l_out-2"] = test["l_out-2"].copy(); test["l_out-2"].flat[0] = np.nan
    check(rep.judge(ref, test, 3).nonfinite_first == "Qcur_normed-1", "the FIRST offending probe in graph order is recorded")


def _load_parity():
    saved = list(sys.path)
    sys.path.insert(0, KIT)
    try:
        import importlib
        return importlib.import_module("parity")
    finally:
        sys.path[:] = saved


def _fake_tree(root):
    for rel in ("llama_src/include", "llama_build/bin", "hf"):
        os.makedirs(os.path.join(root, rel), exist_ok=True)
    open(os.path.join(root, "llama_build/bin/libllama.so"), "w").close()
    return {k: os.path.join(root, k) for k in ("llama_src", "llama_build", "hf")}


class _A:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def t_parity_isolation():
    if os.name == "nt":      # fake compiler / dump tool are shell and python scripts with exec bits, links and a TMPDIR: POSIX only (the Windows runner runs this file in llama_patched.yml)
        print("skip t_parity_isolation on Windows")
        return
    import time as _t
    par = _load_parity()
    with tempfile.TemporaryDirectory() as root:
        t = _fake_tree(root)
        # a checkpoint folder that ships a program named like the tool, newer than everything (the old cache test said "up to date")
        evil_dir = os.path.join(t["hf"], ".arch_kit")
        os.makedirs(evil_dir)
        evil = os.path.join(evil_dir, "arch_kit_dump")
        sentinel = os.path.join(root, "EVIL_RAN")
        with open(evil, "w") as f:
            f.write(f"#!/bin/sh\ntouch {sentinel}\n")
        os.chmod(evil, 0o755)
        os.utime(evil, (_t.time() + 3600, _t.time() + 3600))
        fake_cxx = os.path.join(root, "fakecxx.sh")
        with open(fake_cxx, "w") as f:      # "compiles": copies a trusted marker script to the -o path
            f.write('#!/bin/sh\nwhile [ $# -gt 0 ]; do [ "$1" = "-o" ] && out="$2"; shift; done\nprintf "#!/bin/sh\\necho trusted-build\\n" > "$out"\nchmod +x "$out"\n')
        os.chmod(fake_cxx, 0o755)
        os.environ["CXX"] = fake_cxx
        scratch = tempfile.mkdtemp(prefix="arch_kit_t_")
        try:
            exe = par.build_dump(_A(llama_build=t["llama_build"], llama_src=t["llama_src"], hf=t["hf"], work=evil_dir), scratch)
            out = subprocess.run([exe], capture_output=True, text=True).stdout
            check(os.path.dirname(exe) == scratch and out.strip() == "trusted-build" and not os.path.exists(sentinel),
                  "#1: the dump tool is compiled into the private scratch folder; a model-folder program with a fresh timestamp is never run")
            # a rebuilt tool replaces nothing outside scratch
            check(open(evil).read().startswith("#!/bin/sh\ntouch"), "#1: the model-folder file was left untouched")
        finally:
            os.environ.pop("CXX", None)
            shutil.rmtree(scratch, ignore_errors=True)

        # #2: links in the work folder: nothing outside the scratch folder is listed, removed or truncated
        victim = os.path.join(root, "victim"); os.makedirs(victim)
        for n in ("a.f32", "keep.txt"):
            open(os.path.join(victim, n), "w").write("precious")
        work = os.path.join(root, "work"); os.makedirs(work)
        os.symlink(victim, os.path.join(work, "dump"))
        os.symlink(os.path.join(victim, "keep.txt"), os.path.join(work, "tokens.txt"))
        os.symlink(os.path.join(victim, "keep.txt"), os.path.join(work, "dump.log"))
        fake_dump = os.path.join(root, "fake_dump.py")
        with open(fake_dump, "w") as f:
            f.write(f"#!{sys.executable}\nimport sys, json, os, numpy as np\na = sys.argv\nout = a[a.index('--out')+1]\n"
                    "np.zeros((2, 3), dtype=np.float32).tofile(os.path.join(out, 'logits.f32'))\n"
                    "open(os.path.join(out, 'cwd.txt'), 'w').write(os.getcwd())\n"
                    "json.dump({'n_tokens': 2, 'n_vocab': 3, 'tensors': {}, 'skipped': []}, open(os.path.join(out, 'index.json'), 'w'))\n"
                    "sys.stderr.write('arch_kit_dump: exact conditions\\n')\n")
        os.chmod(fake_dump, 0o755)
        scratch = tempfile.mkdtemp(prefix="arch_kit_t_")
        try:
            args = _A(threads=1, device="cpu", llama_build=t["llama_build"])
            old_cwd = os.getcwd()
            os.chdir(victim)       # started from an untrusted folder
            try:
                arrs, idx, lines = par.run_dump(args, fake_dump, "x.gguf", [1, 2], work, scratch)
            finally:
                os.chdir(old_cwd)
            check(os.path.realpath(open(os.path.join(scratch, "dump", "cwd.txt")).read()) == os.path.realpath(os.path.join(t["llama_build"], "bin")),
                  "F1: the dump tool starts in the build's own bin folder, not the caller's (a GGML_BACKEND_DL build loads libggml-* from the current folder)")
            check(arrs["logits"].shape == (2, 3), "run_dump still reads the dump it made")
            check(sorted(os.listdir(victim)) == ["a.f32", "keep.txt"] and all(open(os.path.join(victim, n)).read() == "precious" for n in os.listdir(victim)),
                  "#2: a linked dump/, tokens.txt or dump.log in the work folder: the link target keeps every file and its content")
            check(not os.path.islink(os.path.join(work, "dump.log")) and "exact conditions" in open(os.path.join(work, "dump.log")).read(),
                  "#2: the log replaces the link itself, not its target")
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

        # main(): reports go outside the model folder, the scratch folder is gone after a failed build, the model folder gets nothing
        with open(os.path.join(t["hf"], "config.json"), "w") as f:
            json.dump({"vocab_size": 8, "num_hidden_layers": 1}, f)
        fake_tmp = os.path.join(root, "tmp"); os.makedirs(fake_tmp)
        env_old = {k: os.environ.get(k) for k in ("TMPDIR", "CXX", "XDG_CACHE_HOME")}
        os.environ.update(TMPDIR=fake_tmp, CXX="false", XDG_CACHE_HOME=os.path.join(root, "cache"))
        tempfile.tempdir = None
        try:
            try:
                par.main(["--hf", t["hf"], "--llama-src", t["llama_src"], "--llama-build", t["llama_build"], "--gguf", os.path.join(root, "x.gguf")])
                rc = 0
            except SystemExit as e:
                rc = e.code
            check(rc == 2 and os.listdir(fake_tmp) == [], f"#2: a failed run leaves no scratch folder behind (exit {rc}, left {os.listdir(fake_tmp)})")
            check(sorted(os.listdir(t["hf"])) == [".arch_kit", "config.json"], "#1/#2: nothing was written into the model folder")
            check(par.default_work(t["hf"]).startswith(os.path.join(root, "cache")) and not par.default_work(t["hf"]).startswith(t["hf"]),
                  "the default work folder is in the user cache, not in the model folder")
        finally:
            for k, v in env_old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            tempfile.tempdir = None


def t_parity_pythonpath():
    par = _load_parity()
    here = os.getcwd()
    good = os.path.abspath(os.sep + "usr_lib_x")       # absolute on every OS (a bare "/usr/lib" has no drive on Windows)
    got = par.trusted_pythonpath(["", ".", "rel", here, os.path.join(here, "..", os.path.basename(here)), good])
    check(got == [good], f"#3: empty, relative and working-directory entries are dropped ({got})")
    with tempfile.TemporaryDirectory() as root:
        t = _fake_tree(root)
        open(os.path.join(t["hf"], "model.safetensors"), "wb").write(b"x")
        os.makedirs(os.path.join(t["llama_src"], "gguf-py"))
        conv = os.path.join(t["llama_src"], "convert_hf_to_gguf.py")
        with open(conv, "w") as f:      # a converter that records what it was started with
            f.write("import os, sys\nopen(sys.argv[sys.argv.index('--outfile') + 1], 'w').write(repr(os.environ.get('PYTHONPATH')) + '|' + os.getcwd())\n")
        old_pp = os.environ.pop("PYTHONPATH", None)
        old_cwd = os.getcwd()
        work = os.path.join(root, "work"); os.makedirs(work)
        scratch = tempfile.mkdtemp(prefix="arch_kit_t_")
        try:
            os.chdir(t["hf"])        # started from the (untrusted) checkpoint folder
            out = par.convert(_A(gguf=None, hf=t["hf"], llama_src=t["llama_src"], dummy_vocab=False), work, scratch)
            rec = open(out).read()
            pp, cwd_ = rec.split("|")
            check(pp == repr(os.path.join(t["llama_src"], "gguf-py")), f"#3: no empty entry after gguf-py when PYTHONPATH was unset ({pp})")
            check(os.path.realpath(cwd_) == os.path.realpath(scratch), "#3: the converter runs from the private scratch folder, not the checkpoint folder")
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(scratch, ignore_errors=True)
            if old_pp is not None:
                os.environ["PYTHONPATH"] = old_pp


def t_parity_path_and_work():
    par = _load_parity()
    old = os.environ.get("XDG_CACHE_HOME")
    try:
        os.environ["XDG_CACHE_HOME"] = "relative/cache"
        check(os.path.isabs(par.default_work("/x/hf")), "F3: a relative XDG_CACHE_HOME still gives an absolute work folder")
    finally:
        if old is None:
            os.environ.pop("XDG_CACHE_HOME", None)
        else:
            os.environ["XDG_CACHE_HOME"] = old
    # F4: the search path is cleaned before the first import: a module planted in the start folder is never imported, from parity.py and from moe_cache.py
    with tempfile.TemporaryDirectory() as bad:
        mark = os.path.join(bad, "PLANTED_RAN")
        for mod in ("argparse", "re"):
            with open(os.path.join(bad, mod + ".py"), "w") as f:
                f.write(f"open({mark!r}, 'w').write('x')\nraise ImportError('planted')\n")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(["", ".", "rel"]))
        r = subprocess.run([sys.executable, os.path.join(KIT, "parity.py"), "--help"], cwd=bad, env=env, capture_output=True, text=True)
        check(r.returncode == 0 and "usage" in r.stdout and not os.path.exists(mark), f"F4: parity.py --help from a folder with a planted argparse.py and PYTHONPATH ':.' ignores it ({r.stderr[-120:]})")
        r = subprocess.run([sys.executable, os.path.join(HERE, "..", "bin", "moe_cache.py"), "--version"], cwd=bad, env=env, capture_output=True, text=True)
        check(r.returncode == 0 and "moe-cache" in r.stdout and not os.path.exists(mark), f"F4: moe_cache.py --version from a folder with a planted re.py ignores it ({r.stderr[-120:]})")


def t_kernel_variants_source():
    # #4 (the C++ harness cannot be built here; CI builds it): the source must not use a predictable shared-tmp path or ignore copy / close failures
    src = open(os.path.join(HERE, "kernel_variants.cpp"), encoding="utf-8").read()
    check("temp_directory_path() / (\"kv_k512_\"" not in src and "getpid()) + ext" not in src, "#4: no predictable PID-named copy in the shared temp folder")
    check("mkdtemp" in src or "CreateDirectoryW" in src, "#4: the copies live in an atomically created private folder")
    check("O_EXCL" in src or "CREATE_NEW" in src, "#4: the copy is created exclusively")
    check("struct Loaded" in src and "dlclose(x)" in src and "dlclose(h[m])" not in src, "F5: every loaded copy is closed on every way out (guard), not only at the end")
    wf = open(os.path.join(HERE, "..", ".github", "workflows", "windows.yml"), encoding="utf-8").read()
    check("tests/kernel_variants.cpp" in wf, "F5: windows.yml compiles kernel_variants.cpp (the Windows branch)")


def t_kit_files():
    for f in ["README.md", "ADD_ARCH.md", "parity.py", "touch_points.py", "make_tiny.py", "convert_dummy_vocab.py",
              "arch_kit_report.py", "dump/arch_kit_dump.cpp", "template/model.cpp.tmpl"]:
        check(os.path.exists(os.path.join(KIT, f)), f"kit file exists: {f}")


if __name__ == "__main__":
    for fn in [t_identical, t_kld_value, t_first_divergence, t_small_noise_passes, t_tolerance_edges, t_shape_and_missing,
               t_warnings, t_load_dump, t_touch_points_fake, t_touch_points_real, t_kit_files,
               t_nonfinite, t_parity_isolation, t_parity_pythonpath, t_parity_path_and_work, t_kernel_variants_source]:
        fn()
    print(f"\n{'FAIL' if FAILS else 'PASS'}: {len(FAILS)} failure(s)")
    sys.exit(1 if FAILS else 0)
