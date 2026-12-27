/* moe-cache.exe: the Windows kit's command for package managers (winget's portable installs need an .exe; they start it through a symlink).
   It finds its own real folder (through any symlink) and runs moe-cache.bat from there with the same arguments, then returns its exit code.
   Built by tools/make_windows_kit.sh:  x86_64-w64-mingw32-g++ -x c -O2 -municode -static -o moe-cache.exe tools/win_launcher.c   (system DLLs only) */
#include <windows.h>
#include <wchar.h>
#include <stdio.h>

#ifndef MC_VERSION
#define MC_VERSION "unknown"      /* tools/make_windows_kit.sh passes -DMC_VERSION='"X.Y.Z"' */
#endif

#include "win_launcher_args.h"

/* LAUNCHER-1802: Ctrl+C and Ctrl+Break reach every process of the console. The launcher (moe_cache.py, LAUNCHER-1787) takes both as its stop and runs its exit work;
   this program only waits for it and passes its exit code on, so it must not end first. SetConsoleCtrlHandler(NULL, TRUE) ignores Ctrl+C only: Ctrl+Break
   ended this program with 0xC000013A while the launcher was still stopping (the prompt came back in the middle of its exit lines, the exit code was lost).
   A handler routine is not inherited by cmd.exe or the launcher (the NULL form's ignore flag is), so their own handling is unchanged. A console close or a
   log-off is left to Windows' default (it ends every process of the console anyway). */
static BOOL WINAPI mc_ctrl(DWORD ev) {
    return ev == CTRL_C_EVENT || ev == CTRL_BREAK_EVENT;
}

int wmain(void) {
    wchar_t self[32768], real[32768], sysdir[MAX_PATH], cmd[40000];
    DWORD n = GetModuleFileNameW(NULL, self, 32768);
    if (!n || n >= 32768) { fwprintf(stderr, L"moe-cache: cannot find this program's path\n"); return 1; }
    /* resolve a symlink (winget's Links folder) to the kit's own folder */
    HANDLE h = CreateFileW(self, 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
    const wchar_t *p = self;
    if (h != INVALID_HANDLE_VALUE) {
        DWORD m = GetFinalPathNameByHandleW(h, real, 32768, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
        CloseHandle(h);
        if (m && m < 32768) {
            p = real;
            if (!wcsncmp(p, L"\\\\?\\UNC\\", 8)) { real[6] = L'\\'; p = real + 6; }   /* \\?\UNC\server\x -> \\server\x */
            else if (!wcsncmp(p, L"\\\\?\\", 4)) p = real + 4;                      /* \\?\C:\x -> C:\x */
        }
    }
    /* WINDOWS-675: --version and --help answer here and exit; every other argument goes to moe-cache.bat (which opens the control page) */
    {
        const wchar_t *a = mc_skip_program_name(GetCommandLineW());
        if (mc_arg_is(a, L"--version") || mc_arg_is(a, L"-v")) { printf("moe-cache %s\n", MC_VERSION); return 0; }
        if (mc_arg_is(a, L"--help") || mc_arg_is(a, L"-h") || mc_arg_is(a, L"/?")) {
            printf("moe-cache %s\n\n"
                   "moe-cache.exe starts the moe-cache control page (the same as moe-cache.bat) and passes its arguments on.\n"
                   "  moe-cache.exe --version   print the version and exit\n"
                   "  moe-cache.exe --help      print this and exit\n"
                   "The command line is python\\python.exe bin\\moe_cache.py (add --help to list the commands).\n", MC_VERSION);
            return 0;
        }
    }
    wchar_t dir[32768];
    wcsncpy(dir, p, 32767); dir[32767] = 0;
    wchar_t *slash = wcsrchr(dir, L'\\');
    if (!slash) { fwprintf(stderr, L"moe-cache: odd program path %ls\n", p); return 1; }
    slash[1] = 0;
    UINT s = GetSystemDirectoryW(sysdir, MAX_PATH);
    if (!s || s >= MAX_PATH) return 1;
    /* cmd /d /c ""DIR\moe-cache.bat" ARGS": /d skips AutoRun; the outer quotes are the ones cmd /c strips */
    int k = _snwprintf(cmd, 40000, L"\"%ls\\cmd.exe\" /d /c \"\"%lsmoe-cache.bat\" %ls\"", sysdir, dir, mc_skip_program_name(GetCommandLineW()));
    if (k < 0 || k >= 40000) { fwprintf(stderr, L"moe-cache: command line too long\n"); return 1; }
    wchar_t app[MAX_PATH + 16];
    _snwprintf(app, MAX_PATH + 16, L"%ls\\cmd.exe", sysdir);
    STARTUPINFOW si = { sizeof si };
    PROCESS_INFORMATION pi;
    /* pass our own stdin/stdout/stderr on: without this a redirect or pipe (moe-cache.exe models > f.txt, echo y | moe-cache.exe ...) does not reach cmd.exe.
       Handles are inherited only when all three are real (a GUI-started process may have none); a console is inherited anyway. */
    HANDLE hin = GetStdHandle(STD_INPUT_HANDLE), hout = GetStdHandle(STD_OUTPUT_HANDLE), herr = GetStdHandle(STD_ERROR_HANDLE);
    BOOL inherit = FALSE;
    if (hin && hin != INVALID_HANDLE_VALUE && hout && hout != INVALID_HANDLE_VALUE && herr && herr != INVALID_HANDLE_VALUE) {
        SetHandleInformation(hin, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
        SetHandleInformation(hout, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
        SetHandleInformation(herr, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
        si.dwFlags |= STARTF_USESTDHANDLES;
        si.hStdInput = hin; si.hStdOutput = hout; si.hStdError = herr;
        inherit = TRUE;
    }
    SetConsoleCtrlHandler(mc_ctrl, TRUE);    /* before the child starts: a key pressed while it starts must not end this program either */
    if (!CreateProcessW(app, cmd, NULL, NULL, inherit, 0, NULL, dir, &si, &pi)) {
        fwprintf(stderr, L"moe-cache: cannot start %lsmoe-cache.bat (error %lu)\n", dir, GetLastError());
        return 1;
    }
    /* Ctrl+C and Ctrl+Break go to the batch file and the launcher; we wait for them and pass their exit code on (mc_ctrl above) */
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
    return (int)code;
}
