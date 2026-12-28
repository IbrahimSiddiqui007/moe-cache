// moe-cache: libmoe-cache-exit.so, the ENGINE-1863 round 3 exit wrapper (Linux, glibc only).
//
// What it is: a tiny library of its own that the launcher LD_PRELOADs next to the plugin, in BOTH load modes. It defines __libc_start_main, so the
// executable's own call lands here; the real one behind it (dlsym(RTLD_NEXT)) starts a wrapper main, and when the plugin asks for it
// (moe_cache_after_main) the process leaves with _exit right after main returns: the plugin's teardown and the llama.cpp log drain run first, the
// library destructors (the NVIDIA driver's teardown, where the ENGINE-1852 race is) do not run at all. When the plugin does not ask (no plugin state
// in this process, the fast exit off, or no plugin loaded), main's return value goes back to libc and the exit runs exactly as without this library.
//
// Why a separate library: round 2 put the wrapper into the plugin, which only worked when the plugin itself was LD_PRELOADed. In path mode
// (GGML_BACKEND_PATH, install.sh and the release kits) ggml dlopen()s the plugin with RTLD_LOCAL, so a __libc_start_main inside the plugin is never
// called; and preloading the plugin itself instead would interpose its ggml functions (ggml_vec_dot_q2_0_q8_0, ggml_backend_tensor_set_async) in
// every process that inherits LD_PRELOAD, which is not what path mode means.
//
// It exports __libc_start_main and nothing else: every other function and variable here is static, and the file is built with -fvisibility=hidden.

// On glibc it is a libc header (through <features.h>) that defines __GLIBC__, so it has to come before the guard below (the same trap mc_exit.h
// documents); without it this file would look like a non-glibc one and the library would come out empty.
#if defined(__linux__)
#include <unistd.h>
#endif

#if defined(__linux__) && defined(__GLIBC__)

#include "mc_exit.h"
#include <dlfcn.h>
#include <link.h>
#include <cstdio>
#include <cstring>
#include <unistd.h>

// the plugin's hook: int moe_cache_after_main(int rc); nonzero = leave now
using after_main_fn = int (*)(int);

static mcexit::main_fn real_main;

// dl_iterate_phdr: collect the loaded objects' names (critic de6b9feb Q1: dlopen is called after the walk, not inside the loader's callback).
// The names belong to the loader's own link map and stay valid while the objects stay loaded.
struct names_t { const char * name[512]; int n; };
static int collect_names(struct dl_phdr_info * info, size_t, void * data) {
    names_t * s = (names_t *) data;
    if (info->dlpi_name && *info->dlpi_name && s->n < 512) {
        s->name[s->n++] = info->dlpi_name;      // the executable itself has no file name
    }
    return 0;
}

// The plugin's hook in one of the loaded objects. RTLD_NOLOAD loads nothing new: it only hands out a handle for a library that is mapped
// already, which is how a plugin that ggml dlopen'ed with RTLD_LOCAL is reached (dlsym(RTLD_DEFAULT, ...) does not see those). Each handle
// is closed again at once; the library stays mapped, its owner still holds it.
static void * find_hook() {
    static names_t s;
    s.n = 0;
    dl_iterate_phdr(collect_names, &s);
    for (int i = 0; i < s.n; i++) {
        void * h = dlopen(s.name[i], RTLD_NOW | RTLD_NOLOAD);
        if (!h) {
            continue;
        }
        void * f = dlsym(h, "moe_cache_after_main");
        dlclose(h);
        if (f) {
            return f;
        }
    }
    return nullptr;
}

// The wrapper main's after_main hook: the plugin's answer (true: it has run its teardown and the log drain, leave with _exit now); false when the
// plugin is not in this process or does not want the fast exit, so libc exits as usual.
static bool after_main(int rc) {
    void * f = dlsym(RTLD_DEFAULT, "moe_cache_after_main");
    if (!f) {
        f = find_hook();
    }
    if (!f) {
        return false;
    }
    return ((after_main_fn) f)(rc) != 0;
}

static int wrapped_main(int argc, char ** argv, char ** envp) {
    return mcexit::run_main_then_leave(real_main, argc, argv, envp, after_main);
}

extern "C" __attribute__((visibility("default"))) int __libc_start_main(mcexit::main_fn main, int argc, char ** argv, void (*init)(void), void (*fini)(void), void (*rtld_fini)(void), void * stack_end) {
    using start_fn = int (*)(mcexit::main_fn, int, char **, void (*)(void), void (*)(void), void (*)(void), void *);
    start_fn real = (start_fn) dlsym(RTLD_NEXT, "__libc_start_main");
    if (!real) {
        fputs("moe-cache: cannot find the real __libc_start_main: leaving\n", stderr);
        _exit(127);
    }
    real_main = main;
    return real(wrapped_main, argc, argv, init, fini, rtld_fini, stack_end);
}

#endif
