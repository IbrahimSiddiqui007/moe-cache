// Tests the operating-system layer (src/platform.h): reserve/commit/decommit, unbuffered reads, limits, file helpers.
//   g++ -std=c++17 -Isrc tests/platform_test.cpp -o /tmp/platform_test && /tmp/platform_test        (Linux)
//   x86_64-w64-mingw32-g++ -std=c++17 -Isrc tests/platform_test.cpp -o platform_test.exe             (Windows, or run under wine)
#include "platform.h"
#include <vector>
static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } else { printf("ok   %s\n", #c); } } while (0)

int main(int argc, char ** argv) {
    const size_t MB = 1 << 20;
    // reserve, commit, write, decommit, commit again (content must be gone or zero, never an old value after decommit on Windows)
    char * p = (char *) plat::mem_reserve(64 * MB);
    CHECK(p != nullptr);
    plat::mem_commit(p + 4096, 8192);
    memset(p + 4096, 0xAB, 8192);
    CHECK((unsigned char) p[4096] == 0xAB && (unsigned char) p[4096 + 8191] == 0xAB);
    plat::mem_decommit(p + 4096, 8192);
    plat::mem_commit(p + 4096, 8192);
    CHECK(p[4096] == 0 && p[4096 + 8191] == 0);
    plat::mem_commit(p + 100, 10);                         // unaligned range is rounded outwards
    p[100] = 7; plat::mem_commit(p + 100, 10); CHECK(p[100] == 7);   // committing again keeps the content
    plat::mem_release(p, 64 * MB);

    // a commit that runs past the end of the reservation must still commit the pages inside it (Windows: one VirtualAlloc call fails as a whole;
    // the last expert of a buffer plus the extra page did exactly that and the next write crashed, RESULTS 50)
    char * q = (char *) plat::mem_reserve(64 * 1024);
    CHECK(q != nullptr);
    plat::mem_commit(q + 60 * 1024, 8192);
    q[60 * 1024] = 5; q[64 * 1024 - 1] = 6;
    CHECK(q[60 * 1024] == 5 && q[64 * 1024 - 1] == 6);
    plat::mem_release(q, 64 * 1024);
    { char * s = (char *) plat::mem_reserve(4096); CHECK(s != nullptr && plat::mem_commit(s, 4096)); plat::mem_release(s, 4096); }   // a plain commit reports success
#ifdef _WIN32
    // ...but never into the reservation right after it (another buffer: its evicted experts would read as zeros instead of faulting)
    {
        char * r = (char *) VirtualAlloc(nullptr, 128 * 1024, MEM_RESERVE, PAGE_NOACCESS);
        VirtualFree(r, 0, MEM_RELEASE);
        char * r1 = (char *) VirtualAlloc(r, 64 * 1024, MEM_RESERVE, PAGE_READWRITE);
        char * r2 = (char *) VirtualAlloc(r + 64 * 1024, 64 * 1024, MEM_RESERVE, PAGE_READWRITE);
        if (r1 == r && r2 == r + 64 * 1024) {
            CHECK(plat::mem_commit(r1 + 60 * 1024, 8192));
            MEMORY_BASIC_INFORMATION mi;
            CHECK(VirtualQuery(r2, &mi, sizeof(mi)) == sizeof(mi) && mi.State == MEM_RESERVE);
            r1[64 * 1024 - 1] = 1;
            CHECK(r1[64 * 1024 - 1] == 1);
        } else {
            printf("note: could not place two adjacent reservations, neighbour check skipped\n");
        }
        if (r1) VirtualFree(r1, 0, MEM_RELEASE);
        if (r2) VirtualFree(r2, 0, MEM_RELEASE);
    }
#endif

    // Windows command-line splitting (the C runtime's rules): --no-repack after an argument with escaped quotes must still be its own word
    {
        const auto v = plat::split_windows_args(L"llama-server.exe --alias \"a\\\"b\" -m \"C:\\My Models\\x.gguf\" a\\\\\"b c\" d\\e \"x\"\"y\" --no-repack");
        CHECK(v.size() == 9);
        CHECK(v.size() == 9 && v[2] == L"a\"b" && v[4] == L"C:\\My Models\\x.gguf" && v[5] == L"a\\b c" && v[6] == L"d\\e" && v[7] == L"x\"y" && v[8] == L"--no-repack");
    }

    // aligned buffer + unbuffered read at an offset
    std::string path = "moe_cache_platform_test.bin";
    { FILE * f = fopen(path.c_str(), "wb"); std::vector<unsigned char> d(MB); for (size_t i = 0; i < d.size(); i++) d[i] = (unsigned char) (i * 31 + 7); fwrite(d.data(), 1, d.size(), f); fclose(f); }
    plat::file_t fd = plat::file_open(path.c_str(), true);
    if (!fd.ok()) { printf("note: direct open not supported on this file system, using buffered\n"); fd = plat::file_open(path.c_str(), false); }
    CHECK(fd.ok());
    char * buf = (char *) plat::aligned_alloc_page(16384);
    CHECK(buf != nullptr);
    ptrdiff_t got = plat::file_pread(fd, buf, 8192, 4096 * 3);
    CHECK(got == 8192);
    bool same = true; for (size_t i = 0; i < 8192; i++) if ((unsigned char) buf[i] != (unsigned char) ((4096 * 3 + i) * 31 + 7)) same = false;
    CHECK(same);
    got = plat::file_pread(fd, buf, 8192, MB - 4096);      // crosses the end of the file: must return the short count, not an error
    CHECK(got == 4096);
    got = plat::file_pread(fd, buf, 4096, MB);             // at the end: 0
    CHECK(got == 0);
    plat::aligned_free_page(buf);
    {   // size and time of the open handle (the pack check): the file's own size, a real time; on POSIX equal to stat's (Windows: windows.yml's pack step compares with Python)
        uint64_t sz = 0, mt = 0;
        CHECK(plat::file_size_mtime(fd, sz, mt) && sz == MB && mt > 0);
#ifndef _WIN32
        struct stat st; CHECK(stat(path.c_str(), &st) == 0 && mt == (uint64_t) st.st_mtim.tv_sec * 1000000000ull + (uint64_t) st.st_mtim.tv_nsec);
        // through a symlink: the target's size and time, as os.stat gives them (a download cache snapshot links its model files)
        const std::string ln = path + ".link";
        unlink(ln.c_str());
        if (symlink(path.c_str(), ln.c_str()) == 0) {
            plat::file_t lf = plat::file_open(ln.c_str(), false);
            uint64_t lsz = 0, lmt = 0;
            CHECK(lf.ok() && plat::file_size_mtime(lf, lsz, lmt) && lsz == sz && lmt == mt);
            if (lf.ok()) { close(lf.fd); }
            unlink(ln.c_str());
        }
#endif
        plat::file_t none;
        CHECK(!plat::file_size_mtime(none, sz, mt));           // a handle that is not open is a failure, never size 0
    }

#ifdef _WIN32
    // I37: views of a model file are taken out of the working set, private memory is not (the plugin's cache must stay)
    {
        HANDLE fh = CreateFileW(plat::widen(path.c_str()).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        HANDLE mh = fh != INVALID_HANDLE_VALUE ? CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
        const unsigned char * v = mh ? (const unsigned char *) MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0) : nullptr;
        CHECK(v != nullptr);
        char * priv = (char *) plat::aligned_alloc_page(MB);
        memset(priv, 3, MB);
        unsigned sum = 0;
        for (size_t i = 0; v && i < MB; i += 4096) { sum += v[i]; }
        size_t views = 0;
        const size_t freed = plat::trim_file_pages({ path }, &views);
        printf("note: %zu view(s), %zu KiB released (checksum %u)\n", views, freed / 1024, sum);
        CHECK(views == 1);
        PSAPI_WORKING_SET_EX_INFORMATION wi;
        memset(&wi, 0, sizeof(wi));
        wi.VirtualAddress = priv;
        CHECK(QueryWorkingSetEx(GetCurrentProcess(), &wi, sizeof(wi)) && wi.VirtualAttributes.Valid);   // private page still resident
        plat::aligned_free_page(priv);
        if (v) { UnmapViewOfFile(v); }
        if (mh) { CloseHandle(mh); }
        if (fh != INVALID_HANDLE_VALUE) { CloseHandle(fh); }
    }
#endif
    // limits and accounting
    CHECK(plat::mem_limit() > 100 * MB);
    CHECK(plat::rss_private() > 0);
    // directories and replacing a file
    plat::make_dir("moe_cache_pt_dir");
    { FILE * f = fopen("moe_cache_pt_dir/a.tmp", "wb"); fputs("new", f); fclose(f); }
    { FILE * f = fopen("moe_cache_pt_dir/a", "wb"); fputs("old", f); fclose(f); }
    plat::replace_file("moe_cache_pt_dir/a.tmp", "moe_cache_pt_dir/a");
    { char b[8] = { 0 }; FILE * f = fopen("moe_cache_pt_dir/a", "rb"); size_t n = fread(b, 1, 7, f); (void) n; fclose(f); CHECK(strcmp(b, "new") == 0); }
    remove("moe_cache_pt_dir/a"); remove(path.c_str());

    // non-ASCII paths (C:\Users\José\...): the environment gives UTF-8, and every file helper takes it (Windows converts to UTF-16 at the call)
    const char * jose = "moe_cache_pt_dir/Jos\xc3\xa9 \xe6\xa8\xa1\xe5\x9e\x8b";        // "José 模型": not representable in one ANSI code page
#ifdef _WIN32
    SetEnvironmentVariableW(L"MOE_CACHE_PT_PATH", plat::widen(jose).c_str());
#else
    setenv("MOE_CACHE_PT_PATH", jose, 1);
#endif
    std::string ev;
    CHECK(plat::env_utf8("MOE_CACHE_PT_PATH", ev) && ev == jose);
    CHECK(!plat::env_utf8("MOE_CACHE_PT_UNSET_VARIABLE", ev));
    // RELEASE-1853: NJAE_X and MOE_CACHE_X are one setting (NJAE wins); the patch-read name (DECODE_STATS) reads only the old name
    {
        auto put = [](const char * k, const char * v) {
#ifdef _WIN32
            _putenv_s(k, v);
#else
            setenv(k, v, 1);
#endif
        };
        put("NJAE_PT_BOTH", "new"); put("MOE_CACHE_PT_BOTH", "old");
        CHECK(strcmp(njae_getenv("MOE_CACHE_PT_BOTH"), "new") == 0);
        std::string b; CHECK(plat::env_utf8("MOE_CACHE_PT_BOTH", b) && b == "new");
        put("MOE_CACHE_PT_OLDONLY", "old");
        CHECK(strcmp(njae_getenv("MOE_CACHE_PT_OLDONLY"), "old") == 0);
        put("NJAE_PT_NEWONLY", "new");
        CHECK(strcmp(njae_getenv("MOE_CACHE_PT_NEWONLY"), "new") == 0);
        put("NJAE_DECODE_STATS", "new"); put("MOE_CACHE_DECODE_STATS", "old");        // the patch-read name: the old one only (one warning on stderr)
        CHECK(strcmp(njae_getenv("MOE_CACHE_DECODE_STATS"), "old") == 0);
        put("NJAE_WARMUP", "new"); put("MOE_CACHE_WARMUP", "old");        // llama.cpp reads LLAMA_MOE_CACHE_WARMUP; the launcher-side name MOE_CACHE_WARMUP is an ordinary setting: NJAE wins
        CHECK(strcmp(njae_getenv("MOE_CACHE_WARMUP"), "new") == 0);
        put("NJAE_HYBRID", "new");                                          // read by the plugin only: the new name works
        CHECK(strcmp(njae_getenv("MOE_CACHE_HYBRID"), "new") == 0);
        CHECK(njae_getenv("MOE_CACHE_PT_NOTSET") == nullptr);
        // RELEASE-2063 R1-C: asked as NJAE_X the answer is the same (NJAE wins, else the old name); the patch-read name still reads only the old one
        CHECK(strcmp(njae_getenv("NJAE_PT_BOTH"), "new") == 0);
        CHECK(strcmp(njae_getenv("NJAE_PT_OLDONLY"), "old") == 0);
        CHECK(strcmp(njae_getenv("NJAE_PT_NEWONLY"), "new") == 0);
        CHECK(strcmp(njae_getenv("NJAE_DECODE_STATS"), "old") == 0);
        CHECK(njae_getenv("NJAE_PT_NOTSET") == nullptr && njae_getenv("PT_PLAIN_UNSET") == nullptr);
        std::string b2; CHECK(plat::env_utf8("NJAE_PT_BOTH", b2) && b2 == "new");
        std::string b3; CHECK(plat::env_utf8("NJAE_PT_OLDONLY", b3) && b3 == "old");
        std::string b4; CHECK(!plat::env_utf8("NJAE_PT_NOTSET", b4));
    }
    plat::make_dir(ev.c_str());
    const std::string jf = ev + "/p", jt = ev + "/p.tmp";
    { FILE * f = plat::fopen_utf8(jt.c_str(), "wb"); CHECK(f != nullptr); if (f) { fputs("utf8", f); fclose(f); } }
    CHECK(plat::replace_file(jt.c_str(), jf.c_str()));
    { char b[8] = { 0 }; FILE * f = plat::fopen_utf8(jf.c_str(), "rb"); CHECK(f != nullptr); if (f) { size_t n = fread(b, 1, 7, f); (void) n; fclose(f); } CHECK(strcmp(b, "utf8") == 0); }
    { plat::file_t g = plat::file_open(jf.c_str(), false); CHECK(g.ok()); char b[8] = { 0 }; CHECK(g.ok() && plat::file_pread(g, b, 4, 0) == 4 && memcmp(b, "utf8", 4) == 0);
#ifdef _WIN32
      if (g.ok()) { CloseHandle(g.h); } }
    _wremove(plat::widen(jf.c_str()).c_str()); _wrmdir(plat::widen(ev.c_str()).c_str());
#else
      if (g.ok()) { close(g.fd); } }
    remove(jf.c_str()); rmdir(ev.c_str());
#endif

    // the process's own command line (the plugin looks for --no-repack and --cache-ram in llama-server's)
    const std::vector<std::string> cl = plat::command_line();
    CHECK(cl.size() == (size_t) argc && cl[0] == argv[0] && (argc < 2 || cl[1] == argv[1]));
    printf(fails ? "FAILED: %d\n" : "ALL OK\n", fails);
    return fails ? 1 : 0;
}
