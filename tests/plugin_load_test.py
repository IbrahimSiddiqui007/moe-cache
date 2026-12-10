#!/usr/bin/env python3
"""LAUNCHER-1464 follow-up (R22: no test loaded the compiled plugin). Builds the real plugin (src/moe_cache_plugin.cpp, third_party/ggml headers) as a
shared library and a stub ggml library made from the plugin's own undefined ggml symbols, then loads both with RTLD_NOW in a fresh process per case:
  - the library loads: every symbol resolves and its static constructors run without a model, a GPU or a real ggml;
  - the struct-layout check (ggml_struct_layout_mismatch) passes when ggml's accessors read the fields of the plugin's own headers, and refuses a ggml
    whose accessor reads another slot (a stub with the device field one slot off). What this does NOT show: that a real libggml at the pin has that
    layout (that is checked at start-up against the ggml actually loaded, and by the release smoke run, not here);
  - only the typed stubs are called on these paths: every other ggml symbol is a counting `void * f(void)` stub (ABI-wrong if it were called), and
    the test asserts none of them is;
  - moe_cache_api_tag and ggml_backend_init() carry the backend API the plugin was built for;
  - the LD_PRELOAD constructor registers the backend only when MOE_CACHE_PRELOAD is on and MOE_CACHE_DISABLE is not
    (the TRAPS-D booleans at run time: DISABLE=false / off no longer disables, PRELOAD=off does not register);
  - a ggml of another backend API (ggml 0.20, API 2) is refused with a line, not registered.
Linux only (dlopen, nm); needs g++ and nm (CI has both). Model-free and GPU-free."""
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


HOST = r'''
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
int main(int argc, char ** argv) {
    void * stub = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
    if (!stub) { printf("STUB_LOAD_FAIL %s\n", dlerror()); return 2; }
    void * pl = dlopen(argv[2], RTLD_NOW | RTLD_GLOBAL);
    if (!pl) { printf("PLUGIN_LOAD_FAIL %s\n", dlerror()); return 3; }
    const char * tag = (const char *) dlsym(pl, "moe_cache_api_tag");
    auto reg_count = (int (*)(void)) dlsym(stub, "stub_registered");
    auto last_reg = (void * (*)(void)) dlsym(stub, "stub_last_reg");
    auto init = (void * (*)(void)) dlsym(pl, "ggml_backend_init");
    auto generic = (int (*)(void)) dlsym(stub, "stub_generic_calls");
    printf("TAG %s\n", tag ? tag : "(none)");
    printf("REGISTERED %d\n", reg_count ? reg_count() : -1);
    void * r = init ? init() : nullptr;
    printf("INIT_API %d\n", r ? *(const int *) r : -1);
    printf("SAME_REG %d\n", (last_reg && last_reg() == r) ? 1 : 0);
    printf("GENERIC %d\n", generic ? generic() : -1);
    return 0;
}
'''


def main():
    if sys.platform != "linux" or not shutil.which("g++") or not shutil.which("nm"):
        print("plugin_load_test: skipped (needs Linux, g++ and nm)")
        if os.environ.get("CI"):
            print("FAIL: CI needs g++ and nm")
            return 1
        return 0
    t = tempfile.mkdtemp(prefix="mc_load_")
    try:
        plugin = os.path.join(t, "libggml-moe-cache.so")
        H = os.path.join(HERE, "third_party", "ggml-v3")      # the backend API 3 headers the current build uses
        r = subprocess.run(["g++", "-std=c++17", "-O0", "-fPIC", "-shared", f"-I{H}/include", f"-I{H}/src",
                            os.path.join(HERE, "src", "moe_cache_plugin.cpp"), "-o", plugin, "-lpthread"], capture_output=True, text=True)
        check(r.returncode == 0, "the plugin builds as a shared library" + ("" if r.returncode == 0 else f": {r.stderr[-400:]}"))
        if r.returncode:
            return 1
        und = subprocess.run(["nm", "-D", "--undefined-only", plugin], capture_output=True, text=True).stdout
        syms = sorted({ln.split()[-1] for ln in und.splitlines() if re.match(r"ggml_|gguf_", ln.split()[-1] if ln.split() else "")})
        check(len(syms) > 10 and "ggml_version" in syms and "ggml_backend_register" in syms, f"the plugin needs ggml ({len(syms)} symbols)")
        # the accessors the plugin's struct-layout check calls read the real fields (as ggml does), from the same headers; the rest return 0
        special = {"ggml_version", "ggml_backend_register", "ggml_backend_buft_get_device", "ggml_backend_get_device", "ggml_backend_dev_backend_reg"}
        acc = ['#include "ggml-backend-impl.h"', '#include <cstdlib>',
               'static int n_reg = 0; static void * last = nullptr;',
               'extern "C" {',
               'const char * ggml_version(void) { const char * v = getenv("STUB_GGML_VERSION"); return v ? v : "1.1.0"; }',
               'void ggml_backend_register(ggml_backend_reg_t r) { n_reg++; last = r; }',
               '#ifdef STUB_MUTANT_LAYOUT      // the device field read one slot later than the plugin\'s headers put it',
               'ggml_backend_dev_t ggml_backend_buft_get_device(ggml_backend_buffer_type_t b) { return ((ggml_backend_dev_t *) &b->device)[1]; }',
               '#else',
               'ggml_backend_dev_t ggml_backend_buft_get_device(ggml_backend_buffer_type_t b) { return b->device; }',
               '#endif',
               'ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t b) { return b->device; }',
               'ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t d) { return d->reg; }',
               'int stub_registered(void) { return n_reg; }',
               'void * stub_last_reg(void) { return last; }',
               '}']
        ac = os.path.join(t, "stub_acc.cpp")
        open(ac, "w").write("\n".join(acc) + "\n")
        sc = os.path.join(t, "stub_rest.c")
        open(sc, "w").write("int n_generic = 0;\nint stub_generic_calls(void) { return n_generic; }\n" +
                            "\n".join(f"void * {s}(void) {{ n_generic++; return 0; }}" for s in syms if s not in special) + "\n")
        stub = os.path.join(t, "libggml_stub.so")
        mutant = os.path.join(t, "libggml_stub_mutant.so")
        r = subprocess.run(["gcc", "-fPIC", "-c", "-fno-builtin", sc, "-o", sc + ".o"], capture_output=True, text=True)
        for out, extra in ((stub, []), (mutant, ["-DSTUB_MUTANT_LAYOUT"])):
            if r.returncode == 0:
                r = subprocess.run(["g++", "-std=c++17", "-fPIC", "-shared", *extra, f"-I{H}/include", f"-I{H}/src", ac, sc + ".o", "-o", out],
                                   capture_output=True, text=True)
        check(r.returncode == 0, "the stub ggml builds" + ("" if r.returncode == 0 else f": {r.stderr[-300:]}"))
        hc = os.path.join(t, "host.cpp")
        open(hc, "w").write(HOST)
        host = os.path.join(t, "host")
        r = subprocess.run(["g++", "-std=c++17", hc, "-o", host, "-ldl"], capture_output=True, text=True)
        check(r.returncode == 0, "the loader builds")
        m_api = re.search(r"#define\s+GGML_BACKEND_API_VERSION\s+(\d+)", open(os.path.join(H, "src", "ggml-backend-impl.h")).read())
        api = int(m_api.group(1)) if m_api else -1

        def run(env, lib=stub):
            e = {k: v for k, v in os.environ.items() if not k.startswith("MOE_CACHE_") and k != "STUB_GGML_VERSION"}
            e.update(env)
            p = subprocess.run([host, lib, plugin], capture_output=True, text=True, env=e, timeout=60)
            got = dict(ln.split(" ", 1) for ln in p.stdout.splitlines() if " " in ln)
            return p.returncode, got, p.stderr

        rc, got, err = run({})
        check(rc == 0 and "plugin not loaded" not in err,
              f"the plugin loads with RTLD_NOW: every symbol resolves, static constructors run, the layout check passes against its own headers [{got} {err[-300:]}]")
        check(got.get("GENERIC") == "0", f"no untyped stub was called (only ggml_version, ggml_backend_register and the three layout accessors) [{got.get('GENERIC')}]")
        check(got.get("TAG", "").startswith("moe-cache-api="), f"moe_cache_api_tag is exported [{got.get('TAG')}]")
        check(got.get("INIT_API") == str(api), f"ggml_backend_init() carries backend API {api} [{got.get('INIT_API')}]")
        check(got.get("REGISTERED") == "0", "no MOE_CACHE_PRELOAD: the constructor registers nothing")
        rc, got, err = run({"MOE_CACHE_PRELOAD": "1"})
        check(rc == 0 and got.get("REGISTERED") == "1" and got.get("SAME_REG") == "1", f"MOE_CACHE_PRELOAD=1: registered once, the same reg ggml_backend_init returns [{got}]")
        for v, want in (("1", "0"), ("on", "0"), ("false", "1"), ("off", "1"), ("0", "1"), ("", "1")):
            rc, got, err = run({"MOE_CACHE_PRELOAD": "1", "MOE_CACHE_DISABLE": v})
            check(rc == 0 and got.get("REGISTERED") == want, f"MOE_CACHE_DISABLE={v!r}: registered {want} (TRAPS-D: off / false / blank do not disable) [{got.get('REGISTERED')}]")
        for v in ("off", "false", "0"):
            rc, got, err = run({"MOE_CACHE_PRELOAD": v})
            check(rc == 0 and got.get("REGISTERED") == "0", f"MOE_CACHE_PRELOAD={v}: not registered")
        rc, got, err = run({"MOE_CACHE_PRELOAD": "1"}, mutant)
        check(rc == 0 and "ggml_backend_buffer_type.device" in err and "plugin not loaded" in err and got.get("GENERIC") == "0",
              f"a ggml whose buft accessor reads another slot: the layout check refuses it with a line [{err[-220:]}]")
        rc, got, err = run({"MOE_CACHE_PRELOAD": "1", "MOE_CACHE_DISABLE": "1"})
        check(got.get("GENERIC") == "0", "no untyped stub was called with MOE_CACHE_DISABLE=1 either")
        rc, got, err = run({"MOE_CACHE_PRELOAD": "1", "STUB_GGML_VERSION": "0.20.0"})
        check(rc == 0 and got.get("REGISTERED") == "0" and "not loaded" in err, f"ggml 0.20 (backend API 2): refused with a line, not registered [{err[-200:]}]")
    finally:
        shutil.rmtree(t, ignore_errors=True)
    print(f"\n{len(fails)} failed" if fails else "\nplugin load: all passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
