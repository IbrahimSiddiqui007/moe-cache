// MULTIGPU-026: the long-prompt block never targets an OpenVINO device or an NPU (src/mc_devpick.h). No ggml, no GPU.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/devpick_test.cpp -o /tmp/devpick_test && /tmp/devpick_test
#include "mc_devpick.h"
#include <cstdio>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

int main() {
    CHECK(mcdev::usable_for_gpu_block("Vulkan", "AMD Radeon RX 9070"));
    CHECK(mcdev::usable_for_gpu_block("CUDA", "NVIDIA GeForce RTX 4090"));
    CHECK(mcdev::usable_for_gpu_block("SYCL", "Intel(R) Arc(TM) A770"));
    CHECK(mcdev::usable_for_gpu_block("Metal", nullptr) && mcdev::usable_for_gpu_block(nullptr, nullptr));
    CHECK(!mcdev::usable_for_gpu_block("OpenVINO", "Intel(R) AI Boost"));       // the registry name decides
    CHECK(!mcdev::usable_for_gpu_block("openvino", "x") && !mcdev::usable_for_gpu_block("GGML-OPENVINO", nullptr));
    CHECK(!mcdev::usable_for_gpu_block("Vulkan", "Intel(R) NPU"));              // a device that calls itself an NPU
    CHECK(mcdev::usable_for_gpu_block("Vulkan", "Radeon Pro VII"));             // "NPU" must be a substring match of the description only
    CHECK(!mcdev::contains_nocase("abc", "") && !mcdev::contains_nocase(nullptr, "a") && mcdev::contains_nocase("xOpenVINOx", "openvino"));
    {   // TRAPS-B: llama.cpp's device order and --main-gpu with --split-mode none
        using mcdev::dev_info_t;
        int r1 = 0, r2 = 0;
        const std::vector<dev_info_t> mixed = {
            { mcdev::DK_OTHER, false, "", nullptr },     // CPU
            { mcdev::DK_IGPU, false, "igpu", &r1 },
            { mcdev::DK_GPU, false, "a", &r1 },
            { mcdev::DK_GPU, true, "", &r2 },             // RPC goes first
            { mcdev::DK_GPU, false, "b", &r2 },
            { mcdev::DK_GPU, false, "a", &r2 },           // same device seen by a second backend: skipped
        };
        const std::vector<size_t> o = mcdev::llama_device_order(mixed);
        CHECK(o.size() == 3 && o[0] == 3 && o[1] == 2 && o[2] == 4);    // iGPU left out while a GPU exists
        CHECK(mcdev::main_gpu_entry(o, 1) == 2 && mcdev::main_gpu_entry(o, 2) == 4);
        CHECK(mcdev::main_gpu_entry(o, 3) == -1 && mcdev::main_gpu_entry(o, -1) == -1);
        const std::vector<dev_info_t> apu = {
            { mcdev::DK_IGPU, false, "", &r1 }, { mcdev::DK_IGPU, false, "", &r2 }, { mcdev::DK_IGPU, false, "", &r1 },
        };
        const std::vector<size_t> o2 = mcdev::llama_device_order(apu);
        CHECK(o2.size() == 2 && o2[0] == 0 && o2[1] == 2);              // only the first iGPU's backend
        CHECK(mcdev::llama_device_order({}).empty());
    }
    if (fails) { fprintf(stderr, "%d checks failed\n", fails); return 1; }
    printf("devpick checks passed\n");
    return 0;
}
