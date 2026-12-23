// 0110 (DECODE-1385): the pure helpers of patches/llama.cpp/0110-vk-pipeline-cache.patch, cut out of the patch text by tests/apply_llama_patches_test.sh
// and compiled against stand-ins for the Vulkan types. Checks: the file name names the device and driver; only a header for this device and driver is
// used; the frame (length + checksum) rejects a file that is cut short, damaged or mixed; the write leaves no temporary file and a 0600 file; two
// processes saving at the same time never leave a file that passes the checks with the wrong bytes; the folder check refuses shared folders.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#define VK_UUID_SIZE 16
#define VK_PIPELINE_CACHE_HEADER_VERSION_ONE 1
namespace vk { struct PhysicalDeviceProperties { uint32_t vendorID = 0, deviceID = 0, driverVersion = 0; uint8_t pipelineCacheUUID[VK_UUID_SIZE] = {}; }; }
#include VK_PC_BODY

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

static std::vector<char> header(uint32_t size, uint32_t ver, uint32_t vendor, uint32_t dev, const uint8_t * uuid, size_t extra = 100) {
    std::vector<char> d(16 + VK_UUID_SIZE + extra, 0);
    const uint32_t w[4] = { size, ver, vendor, dev };
    memcpy(d.data(), w, sizeof(w));
    memcpy(d.data() + 16, uuid, VK_UUID_SIZE);
    return d;
}

static std::vector<char> slurp(const std::string & path) {
    std::vector<char> v;
    if (FILE * f = fopen(path.c_str(), "rb")) {
        char buf[1 << 16];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), f)) > 0) { v.insert(v.end(), buf, buf + n); }
        fclose(f);
    }
    return v;
}

static std::vector<uint8_t> payload(char c, size_t n) { return std::vector<uint8_t>(n, (uint8_t) c); }

static size_t count_tmp(const std::string & dir) {
    size_t n = 0;
    for (const auto & e : std::filesystem::directory_iterator(dir)) {
        if (e.path().extension() == ".tmp") { n++; }
    }
    return n;
}

int main() {
    vk::PhysicalDeviceProperties p;
    p.vendorID = 0x1002; p.deviceID = 0x7550; p.driverVersion = 0x8000123;
    for (int i = 0; i < VK_UUID_SIZE; i++) { p.pipelineCacheUUID[i] = (uint8_t) (i * 17); }
    const std::string n = ggml_vk_pipeline_cache_name(p);
    CHECK(n == "ggml-vk-1002-7550-08000123-00112233445566778899aabbccddeeff.cache");

    // the driver header
    CHECK(ggml_vk_pipeline_cache_header_ok(header(32, 1, 0x1002, 0x7550, p.pipelineCacheUUID), p));
    uint8_t other[VK_UUID_SIZE];
    memcpy(other, p.pipelineCacheUUID, VK_UUID_SIZE); other[5] ^= 1;
    CHECK(!ggml_vk_pipeline_cache_header_ok(header(32, 1, 0x1002, 0x7550, other), p));          // another driver build
    CHECK(!ggml_vk_pipeline_cache_header_ok(header(32, 1, 0x10de, 0x7550, p.pipelineCacheUUID), p));   // another vendor
    CHECK(!ggml_vk_pipeline_cache_header_ok(header(32, 1, 0x1002, 0x7551, p.pipelineCacheUUID), p));   // another device
    CHECK(!ggml_vk_pipeline_cache_header_ok(header(32, 2, 0x1002, 0x7550, p.pipelineCacheUUID), p));   // another header version
    CHECK(!ggml_vk_pipeline_cache_header_ok(header(8, 1, 0x1002, 0x7550, p.pipelineCacheUUID), p));    // a header length below the minimum
    std::vector<char> cut = header(32, 1, 0x1002, 0x7550, p.pipelineCacheUUID, 0); cut.resize(20);
    CHECK(!ggml_vk_pipeline_cache_header_ok(cut, p));                                             // a truncated file
    CHECK(!ggml_vk_pipeline_cache_header_ok(std::vector<char>(), p));                             // no file

    // our frame around the driver's bytes
    const std::vector<char> h = header(32, 1, 0x1002, 0x7550, p.pipelineCacheUUID, 5000);
    const std::vector<uint8_t> raw(h.begin(), h.end());
    const std::vector<uint8_t> w8 = ggml_vk_pipeline_cache_wrap(raw);
    std::vector<char> framed(w8.begin(), w8.end()), out;
    CHECK(ggml_vk_pipeline_cache_unwrap(framed, out) && out == h);
    std::vector<char> bad = framed; bad.pop_back();
    CHECK(!ggml_vk_pipeline_cache_unwrap(bad, out) && out.empty());                               // cut short by one byte (crash, full disk)
    bad = framed; bad.push_back(0);
    CHECK(!ggml_vk_pipeline_cache_unwrap(bad, out));                                              // one byte too many
    bad = framed; bad[framed.size() / 2] ^= 0x40;
    CHECK(!ggml_vk_pipeline_cache_unwrap(bad, out));                                              // one damaged byte in the body
    bad = framed; bad[0] = 'G';
    CHECK(!ggml_vk_pipeline_cache_unwrap(bad, out));                                              // another magic
    CHECK(!ggml_vk_pipeline_cache_unwrap(h, out));                                                // the first 0110 format (driver bytes alone)
    {   // the old failure: two writers on one temporary name left the first writer's frame over a mix of both bodies
        const std::vector<uint8_t> a8 = ggml_vk_pipeline_cache_wrap(payload('A', 4000)), b8 = ggml_vk_pipeline_cache_wrap(payload('B', 4000));
        std::vector<char> mix(a8.begin(), a8.end());
        std::copy(b8.begin() + 2000, b8.end(), mix.begin() + 2000);
        CHECK(!ggml_vk_pipeline_cache_unwrap(mix, out));
    }
    CHECK(!ggml_vk_pipeline_cache_unwrap(std::vector<char>(), out));

    std::string tmpl_s = (std::filesystem::temp_directory_path() / "vk_pc_test_XXXXXX").string();
    std::vector<char> tmpl(tmpl_s.begin(), tmpl_s.end()); tmpl.push_back(0);
    const char * base = mkdtemp(tmpl.data());
    CHECK(base != nullptr);
    if (!base) { printf("vk_pipeline_cache: %d FAILED\n", fails); return 1; }
    const std::string root = base;

    // the folder check: a new folder is made private; a folder others can write to, or a shared one such as /tmp, is refused
    const std::string dir = root + "/cache/sub";
    CHECK(ggml_vk_pipeline_cache_dir_check(dir).empty());
    struct stat st;
    CHECK(stat(dir.c_str(), &st) == 0 && (st.st_mode & 0777) == 0700);
    const std::string open_dir = root + "/open";
    mkdir(open_dir.c_str(), 0700); chmod(open_dir.c_str(), 0777);
    CHECK(!ggml_vk_pipeline_cache_dir_check(open_dir).empty());
    const std::string group_dir = root + "/group";
    mkdir(group_dir.c_str(), 0700); chmod(group_dir.c_str(), 0770);
    CHECK(!ggml_vk_pipeline_cache_dir_check(group_dir).empty());
    const std::string read_dir = root + "/readable";
    mkdir(read_dir.c_str(), 0700); chmod(read_dir.c_str(), 0755);
    CHECK(ggml_vk_pipeline_cache_dir_check(read_dir).empty());                                    // readable by others is fine: nobody else can plant a file
    CHECK(!ggml_vk_pipeline_cache_dir_check("/tmp").empty());
    const std::string file_dir = root + "/plain_file";
    if (FILE * f = fopen(file_dir.c_str(), "wb")) { fclose(f); }
    CHECK(!ggml_vk_pipeline_cache_dir_check(file_dir).empty());

    // one write: a whole framed file, mode 0600, no temporary file left
    const std::string path = dir + "/" + n;
    CHECK(ggml_vk_pipeline_cache_write(path, raw).empty());
    CHECK(ggml_vk_pipeline_cache_unwrap(slurp(path), out) && out == h);
    CHECK(stat(path.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);
    CHECK(count_tmp(dir) == 0);
    // an unwritable folder: an error text, no file, no temporary file
    const std::string ro_dir = root + "/ro";
    mkdir(ro_dir.c_str(), 0500);
    if (geteuid() != 0) {
        CHECK(!ggml_vk_pipeline_cache_write(ro_dir + "/" + n, raw).empty());
        CHECK(count_tmp(ro_dir) == 0);
    }

    // two writer processes save different caches into the same file at once while this process reads it: every read is a whole cache of one
    // writer (or the first one, before either renamed), never a file that passes the frame with wrong bytes
    const size_t na = 300000, nb = 170000;
    const int rounds = 400;
    pid_t kids[2];
    for (int k = 0; k < 2; k++) {
        kids[k] = fork();
        if (kids[k] == 0) {
            const std::vector<uint8_t> mine = payload(k == 0 ? 'A' : 'B', k == 0 ? na : nb);
            int bad_writes = 0;
            for (int r = 0; r < rounds; r++) { bad_writes += !ggml_vk_pipeline_cache_write(path, mine).empty(); }
            _exit(bad_writes == 0 ? 0 : 3);
        }
    }
    long reads = 0, seen_a = 0, seen_b = 0, wrong = 0;
    int status[2] = { -1, -1 }, left = 2;
    while (left > 0 && reads < 200000) {
        for (int k = 0; k < 2; k++) {
            int st = 0;
            if (kids[k] != 0 && waitpid(kids[k], &st, WNOHANG) == kids[k]) { status[k] = st; kids[k] = 0; left--; }
        }
        const std::vector<char> f = slurp(path);
        reads++;
        if (!ggml_vk_pipeline_cache_unwrap(f, out)) {
            wrong++;                                       // a rename replaces the file in one step: a reader never sees half a file
        } else if (out.size() == na && std::all_of(out.begin(), out.end(), [](char c) { return c == 'A'; })) {
            seen_a++;
        } else if (out.size() == nb && std::all_of(out.begin(), out.end(), [](char c) { return c == 'B'; })) {
            seen_b++;
        } else if (out != h) {
            wrong++;
        }
    }
    int ok_kids = 0;
    for (int k = 0; k < 2; k++) {
        if (kids[k] != 0) { waitpid(kids[k], &status[k], 0); }
        ok_kids += WIFEXITED(status[k]) && WEXITSTATUS(status[k]) == 0;
    }
    CHECK(ok_kids == 2);                                   // no write failed (an exclusive create never met another writer's name)
    CHECK(wrong == 0);
    CHECK(count_tmp(dir) == 0);
    {
        const std::vector<char> last = slurp(path);
        CHECK(ggml_vk_pipeline_cache_unwrap(last, out) && (out.size() == na || out.size() == nb));
    }
    printf("vk_pipeline_cache: two writers x %d saves, %ld reads (%ld of A, %ld of B), %ld wrong\n", rounds, reads, seen_a, seen_b, wrong);

    // DECODE-1662: the sweep at open removes our own temporary files older than the limit, nothing else
    {
        const std::string sd = root + "/sweep";
        mkdir(sd.c_str(), 0700);
        auto touch = [&](const std::string & name, int age_min) {
            const std::string fp = sd + "/" + name;
            if (FILE * f = fopen(fp.c_str(), "wb")) { fputs("x", f); fclose(f); }
            std::error_code e;
            std::filesystem::last_write_time(fp, std::filesystem::file_time_type::clock::now() - std::chrono::minutes(age_min), e);
            return fp;
        };
        const std::string old1 = touch(n + ".1234-0.tmp", 120);                  // a save killed 2 h ago
        const std::string old2 = touch("ggml-vk-10de-2684-00000001-ff.cache.99-7.tmp", 600);     // another device's, 10 h old
        const std::string fresh = touch(n + ".5678-3.tmp", 5);                   // another server saving right now
        const std::string cache = touch(n, 600);                                  // the cache file itself
        const std::string other = touch("notes.tmp", 600);                        // not ours
        const std::string odd1 = touch(n + ".12x4-0.tmp", 600);                   // not our counter shape
        const std::string odd2 = touch(n + ".1234.tmp", 600);
        const std::string odd3 = touch("other-" + n + ".1-1.tmp", 600);
        const size_t removed = ggml_vk_pipeline_cache_sweep(sd, std::chrono::hours(1));
        auto there = [](const std::string & fp) { struct stat b; return stat(fp.c_str(), &b) == 0; };
        CHECK(removed == 2);
        CHECK(!there(old1) && !there(old2));
        CHECK(there(fresh) && there(cache) && there(other) && there(odd1) && there(odd2) && there(odd3));
        CHECK(ggml_vk_pipeline_cache_sweep(root + "/no_such_folder", std::chrono::hours(1)) == 0);     // a missing folder: nothing, no throw
    }

    std::error_code ec;
    chmod(ro_dir.c_str(), 0700);
    std::filesystem::remove_all(root, ec);
    if (fails) { printf("vk_pipeline_cache: %d FAILED\n", fails); return 1; }
    printf("vk_pipeline_cache: PASS\n");
    return 0;
}
