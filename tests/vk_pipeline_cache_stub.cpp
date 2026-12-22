// 0110 (DECODE-1385): the two pure helpers of patches/llama.cpp/0110-vk-pipeline-cache.patch, cut out of the patch text by tests/apply_llama_patches_test.sh
// and compiled against stand-ins for the Vulkan types: the file name names the device and driver, and only a header for this device and driver is used.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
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

int main() {
    vk::PhysicalDeviceProperties p;
    p.vendorID = 0x1002; p.deviceID = 0x7550; p.driverVersion = 0x8000123;
    for (int i = 0; i < VK_UUID_SIZE; i++) { p.pipelineCacheUUID[i] = (uint8_t) (i * 17); }
    const std::string n = ggml_vk_pipeline_cache_name(p);
    CHECK(n == "ggml-vk-1002-7550-08000123-00112233445566778899aabbccddeeff.cache");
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
    if (fails) { printf("vk_pipeline_cache: %d FAILED\n", fails); return 1; }
    printf("vk_pipeline_cache: PASS\n");
    return 0;
}
