// Native check (no Windows, no wine) of the argument rules of moe-cache.exe, tools/win_launcher_args.h: `moe-cache.exe --version` must answer itself however the
// caller spelled the command line (v0.3.9.2 / v0.3.10.2 PC smoke: --version fell through to the control page's argparse, exit 2, "Press any key").
//   cc -std=c11 -Wall -Wextra -Werror -Itools tests/win_launcher_args_test.c -o /tmp/wl_args_test && /tmp/wl_args_test
#include "win_launcher_args.h"
#include <stdio.h>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

static int ver(const wchar_t *cmdline) { return mc_arg_is(mc_skip_program_name(cmdline), L"--version") || mc_arg_is(mc_skip_program_name(cmdline), L"-v"); }

int main(void) {
    // the shapes a caller can produce (Start-Process, cmd, a shim, a script with a stray blank)
    CHECK(ver(L"moe-cache.exe --version"));
    CHECK(ver(L"\"D:\\kits\\a b\\moe-cache.exe\" --version"));
    CHECK(ver(L"\"D:\\kits\\moe-cache.exe\"  --version"));
    CHECK(ver(L"\"D:\\kits\\moe-cache.exe\" --version "));          // trailing blank: used to fall through to the batch file
    CHECK(ver(L"\"D:\\kits\\moe-cache.exe\" --version\t"));
    CHECK(ver(L"\"D:\\kits\\moe-cache.exe\" --version\r\n"));
    CHECK(ver(L"\"D:\\kits\\moe-cache.exe\"  --version  "));
    CHECK(ver(L"\"D:\\kits\\moe-cache.exe\" \"--version\""));       // the argument quoted by the caller
    CHECK(ver(L"\"D:\\kits\\moe-cache.exe\" \"--version \""));       // a quoted argument with a blank inside (how a shim or wine passes "--version ")
    CHECK(ver(L"\"D:\\kits\\moe-cache.exe\" \" --version\""));
    CHECK(ver(L"\"D:\\kits\\moe-cache.exe\" --VERSION"));
    CHECK(ver(L"\"D:\\kits\\moe-cache.exe\" -V"));
    CHECK(ver(L"\"D:\\kits\\moe-cache.exe\" -v"));
    CHECK(mc_arg_is(mc_skip_program_name(L"moe-cache.exe /?"), L"/?"));
    CHECK(mc_arg_is(mc_skip_program_name(L"moe-cache.exe --help "), L"--help"));
    // the exact command lines the PC gave cmdline_echo.exe under Start-Process -ArgumentList (chain31 probe 2026-12-12, len 47 / 40 / 44): the path in quotes, one blank,
    // the argument, and ONE TRAILING BLANK (0x0020) that Start-Process adds. The old exact comparison failed on that blank and fell through to the control page.
    CHECK(ver(L"\"C:\\dl\\c31_winexe1\\cmdline_echo.exe\" --version "));
    CHECK(mc_arg_is(mc_skip_program_name(L"\"C:\\dl\\c31_winexe1\\cmdline_echo.exe\" -V "), L"-v"));
    CHECK(mc_arg_is(mc_skip_program_name(L"\"C:\\dl\\c31_winexe1\\cmdline_echo.exe\" --help "), L"--help"));
    CHECK(wcslen(L"\"C:\\dl\\c31_winexe1\\cmdline_echo.exe\" --version ") == 47);
    // what must still go to the batch file (the control page and its options)
    CHECK(!ver(L"moe-cache.exe"));
    CHECK(!ver(L"moe-cache.exe --ui-port 8071"));
    CHECK(!ver(L"moe-cache.exe --version-x"));
    CHECK(!ver(L"moe-cache.exe --version 1"));
    CHECK(!ver(L"moe-cache.exe pick --version"));
    CHECK(!ver(L"moe-cache.exe \"--version"));                      // an unbalanced quote is not --version
    CHECK(!mc_arg_is(L"", L"--version"));
    CHECK(!mc_arg_is(L"   ", L"--version"));
    CHECK(!mc_arg_is(L"\"\"", L"--version"));
    wchar_t longarg[200];
    for (int i = 0; i < 199; i++) longarg[i] = L'a';
    longarg[199] = 0;
    CHECK(!mc_arg_is(longarg, L"--version"));
    // the rest of the command line the batch file gets is unchanged by the trimming (only the version / help test trims)
    CHECK(wcscmp(mc_skip_program_name(L"\"C:\\x y\\moe-cache.exe\" pick --use agents "), L"pick --use agents ") == 0);
    if (fails) return 1;
    printf("win_launcher_args_test: all ok\n");
    return 0;
}
