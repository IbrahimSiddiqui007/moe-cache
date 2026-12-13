/* SERVER-1375 Windows half (R22): the mechanism moe_cache.py's tie_setup_children_to_launcher_windows() uses: a process puts ITSELF into a job object with
   KILL_ON_JOB_CLOSE; a child it starts afterwards dies when the process is terminated. Modes: (none) driver, "tied" the launcher stand-in, "sleep" the probe stand-in.
   Same API calls and the same limit flag as the Python code (checked by setup_job_wiring_test.py). Runs under wine on a laptop only (CI has no wine: the .sh skips there). */
#include <windows.h>
#include <stdio.h>
#include <string.h>
static void self_cmd(char *buf, size_t n, const char *mode, const char *arg);
static int scenario(int release);
static void self_cmd(char *buf, size_t n, const char *mode, const char *arg) {
    char me[MAX_PATH]; GetModuleFileNameA(NULL, me, MAX_PATH);
    snprintf(buf, n, "\"%s\" %s %s", me, mode, arg);
}
int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "sleep")) { Sleep(60000); return 0; }
    if (argc > 2 && !strcmp(argv[1], "tied")) {
        const int release = argc > 3 && !strcmp(argv[3], "release");
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION info; memset(&info, 0, sizeof info);
        HANDLE job = CreateJobObjectW(NULL, NULL);
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (!job || !SetInformationJobObject(job, JobObjectExtendedLimitInformation, &info, sizeof info) || !AssignProcessToJobObject(job, GetCurrentProcess())) {
            printf("FAIL: job setup %lu\n", GetLastError()); return 3;
        }
        if (release) {          /* setup is over: the flag is cleared (what release_setup_job_windows does), then a child is started */
            info.BasicLimitInformation.LimitFlags = 0;
            if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &info, sizeof info)) { printf("FAIL: release %lu\n", GetLastError()); return 5; }
        }
        char cmd[MAX_PATH + 64]; self_cmd(cmd, sizeof cmd, "sleep", "");
        STARTUPINFOA si; memset(&si, 0, sizeof si); si.cb = sizeof si; PROCESS_INFORMATION pi;
        if (!CreateProcessA(NULL, cmd, NULL, NULL, FALSE, 0, NULL, NULL, &si, &pi)) { printf("FAIL: child %lu\n", GetLastError()); return 4; }
        FILE *f = fopen(argv[2], "w"); fprintf(f, "%lu\n", pi.dwProcessId); fclose(f);
        Sleep(60000); return 0;
    }
    int a = scenario(0), b = scenario(1);
    return a || b;
}

static int scenario(int release) {
    char pidfile[MAX_PATH]; snprintf(pidfile, sizeof pidfile, "setup_job_child.pid"); DeleteFileA(pidfile);
    char cmd[MAX_PATH + 64]; self_cmd(cmd, sizeof cmd, "tied", pidfile); if (release) { strncat(cmd, " release", sizeof cmd - strlen(cmd) - 1); }
    STARTUPINFOA si; memset(&si, 0, sizeof si); si.cb = sizeof si; PROCESS_INFORMATION pi;
    if (!CreateProcessA(NULL, cmd, NULL, NULL, FALSE, 0, NULL, NULL, &si, &pi)) { printf("FAIL: tied %lu\n", GetLastError()); return 1; }
    DWORD cpid = 0;
    for (int i = 0; i < 100 && !cpid; i++) { FILE *f = fopen(pidfile, "r"); if (f) { if (fscanf(f, "%lu", &cpid) != 1) cpid = 0; fclose(f); } if (!cpid) Sleep(100); }
    if (!cpid) { printf("FAIL: no child pid\n"); TerminateProcess(pi.hProcess, 1); return 1; }
    HANDLE ch = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_INFORMATION | PROCESS_TERMINATE, FALSE, cpid);
    if (!ch) { printf("FAIL: OpenProcess %lu\n", GetLastError()); return 1; }
    if (WaitForSingleObject(ch, 300) != WAIT_TIMEOUT) { printf("FAIL: child already dead\n"); return 1; }
    TerminateProcess(pi.hProcess, 1);            /* the launcher is killed */
    if (WaitForSingleObject(pi.hProcess, 5000) != WAIT_OBJECT_0) { printf("FAIL: the launcher stand-in did not end\n"); TerminateProcess(ch, 1); return 1; }   /* critic f4fdfd51: a survival check means nothing unless the launcher really ended */
    if (release) {                               /* N5: the job was released after setup, THEN the child was started: it must survive its launcher */
        DWORD w = WaitForSingleObject(ch, 3000);
        printf(w == WAIT_TIMEOUT ? "ok: a child started after the release survives its launcher\n" : "FAIL: a child started after the release died with its launcher\n");
        TerminateProcess(ch, 1);
        return w == WAIT_TIMEOUT ? 0 : 1;
    }
    DWORD w = WaitForSingleObject(ch, 10000);
    printf(w == WAIT_OBJECT_0 ? "ok: the child died with its launcher\n" : "FAIL: the child outlived its launcher\n");
    if (w != WAIT_OBJECT_0) TerminateProcess(ch, 1);
    return w == WAIT_OBJECT_0 ? 0 : 1;
}
