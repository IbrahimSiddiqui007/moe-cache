/* The argument rules of moe-cache.exe (tools/win_launcher.c), kept apart so tests/win_launcher_args_test.c can run them on any machine (no Windows, no wine).
   Only <wchar.h>/<wctype.h> functions: the same text compiles with mingw and with gcc on Linux. */
#ifndef MC_WIN_LAUNCHER_ARGS_H
#define MC_WIN_LAUNCHER_ARGS_H
#include <wchar.h>
#include <wctype.h>

/* the rest of the command line after the program name, as Windows gave it (the program name may be quoted) */
static const wchar_t *mc_skip_program_name(const wchar_t *c) {
    if (*c == L'"') { c++; while (*c && *c != L'"') c++; if (*c) c++; }
    else while (*c && *c != L' ' && *c != L'\t') c++;
    while (*c == L' ' || *c == L'\t') c++;
    return c;
}

/* does the argument text (after the program name) equal `word`? Leading and trailing blanks, one pair of surrounding double quotes and letter case do not count:
   a launcher that starts us (a script, Start-Process, a package manager's shim) may add any of them, and "--version " must not fall through to the control page
   (v0.3.9.2 and v0.3.10.2 smoke: the exit-2 usage error of `moe_cache.py ui --version`). */
static int mc_arg_is(const wchar_t *a, const wchar_t *word) {
    wchar_t buf[64];
    size_t n = 0;
    while (*a == L' ' || *a == L'\t') a++;
    while (a[n]) n++;
    while (n && (a[n - 1] == L' ' || a[n - 1] == L'\t' || a[n - 1] == L'\r' || a[n - 1] == L'\n')) n--;
    if (n >= 2 && a[0] == L'"' && a[n - 1] == L'"') {        // one pair of quotes (a caller that quotes an argument with a stray blank in it: "--version ")
        a++; n -= 2;
        while (n && (*a == L' ' || *a == L'\t')) { a++; n--; }
        while (n && (a[n - 1] == L' ' || a[n - 1] == L'\t')) n--;
    }
    if (n == 0 || n >= sizeof buf / sizeof buf[0]) return 0;
    for (size_t i = 0; i < n; i++) buf[i] = (wchar_t) towlower((wint_t) a[i]);
    buf[n] = 0;
    return !wcscmp(buf, word);
}
#endif
