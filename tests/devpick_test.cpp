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
    {   // ENGINE-2051: the hand-over's device line (two fake devices; no ggml)
        using mcdev::sched_gpu_entry;
        const std::vector<size_t> order = { 2, 0 };          // llama.cpp's list: device 2 first, then device 0
        CHECK(sched_gpu_entry(order, false, 0) == 2);          // layer split: the first entry
        CHECK(sched_gpu_entry(order, true, 1) == 0);           // --split-mode none --main-gpu 1
        CHECK(sched_gpu_entry(order, true, 5) == -1 && sched_gpu_entry({}, false, 0) == -1);
        const std::string l = mcdev::ho_device_mismatch_line("Vulkan1", "Vulkan0");
        CHECK(l.find("on Vulkan1") != std::string::npos && l.find("runs the model on Vulkan0") != std::string::npos);
        CHECK(l.find("will not be able to engage") != std::string::npos && l.find("check") == std::string::npos);       // critic F1: a prediction, no check number
        CHECK(l.find("--device Vulkan1") != std::string::npos && l.find("--no-handover (njae)") != std::string::npos
              && l.find("unset GGML_SCHED_HANDOVER") != std::string::npos);                                             // critic F2: both switches
        const std::string e = mcdev::ho_device_mismatch_line("Vulkan1", "Vulkan0", true);
        CHECK(e.find("were on Vulkan1") != std::string::npos && e.find("ran the model on Vulkan0") != std::string::npos
              && e.find("hand-over summary line for whether it engaged") != std::string::npos && e.find("--device Vulkan1") != std::string::npos);
        CHECK(e.find("could not") == std::string::npos && e.find("engage (") == std::string::npos && e.find("%") == std::string::npos);  // critic F3: no claim the plugin did not read
        CHECK(mcdev::ho_device_mismatch_line("Vulkan0", "Vulkan0", true).empty());
        CHECK(mcdev::ho_device_mismatch_line("Vulkan0", "Vulkan0").empty());       // the same device: no line
        CHECK(mcdev::ho_device_mismatch_line(nullptr, "Vulkan0").empty() && mcdev::ho_device_mismatch_line("Vulkan0", nullptr).empty()
              && mcdev::ho_device_mismatch_line("", "Vulkan0").empty());         // not known: no line (nothing claimed that was not read)
    }
    {   // ENGINE-2052: ggml-vulkan makes every pinned host buffer on its device 0 (n0102ho2052 / ho2052d: 0 % at check 12 behind a visible iGPU)
        using mcdev::ho_vk_first_device_line;
        const char * IGPU = "AMD Radeon(TM) Graphics";
        const char * CARD = "AMD Radeon RX 9070 XT";
        const std::string l = ho_vk_first_device_line("Vulkan1", CARD, "Vulkan0", IGPU);       // our PC: both AMD
        CHECK(l.find("runs the model on Vulkan1") != std::string::npos && l.find("Vulkan0 (AMD Radeon(TM) Graphics)") != std::string::npos);
        CHECK(l.find("keep the normal path on every graph") != std::string::npos && l.find("does not import host memory on AMD") != std::string::npos);
        CHECK(l.find("check") == std::string::npos && l.find("%") == std::string::npos);                       // a prediction: no check number, no share
        CHECK(l.find("list Vulkan1 first (GGML_VK_VISIBLE_DEVICES=<its index in Vulkan's own device order>,<the other indices>, in the order vulkaninfo --summary lists them; the other devices stay visible)") != std::string::npos
              && l.find("or make it the only visible Vulkan device") != std::string::npos && l.find("list Vulkan1 first") < l.find("only visible")
              && l.find("--device alone is not enough") != std::string::npos && l.find("--no-handover (njae)") != std::string::npos
              && l.find("unset GGML_SCHED_HANDOVER") != std::string::npos);
        CHECK(l.find("run with --device") == std::string::npos);                                                // the ENGINE-2051 fix that ho2052 arm B / ho2052d D refuted
        const std::string e = ho_vk_first_device_line("Vulkan1", CARD, "Vulkan0", IGPU, true);
        CHECK(e.find("ran the model on Vulkan1") != std::string::npos && e.find("hand-over summary line for whether it engaged") != std::string::npos
              && e.find("%") == std::string::npos && e.find("could not") == std::string::npos && e.find("if it did not") == std::string::npos);
        // critic 9dc86eaa: the certain line when EITHER device is AMD (AMD never imports, ggml-vulkan.cpp:5370)
        CHECK(ho_vk_first_device_line("Vulkan1", CARD, "Vulkan0", "Intel(R) UHD Graphics 770").find("on every graph") != std::string::npos);   // AMD card behind an Intel iGPU
        CHECK(ho_vk_first_device_line("Vulkan1", "NVIDIA GeForce RTX 4060", "Vulkan0", "Radeon Vega 8 Graphics").find("on every graph") != std::string::npos);  // "Radeon" alone
        // neither AMD: import may work, so the "not known" line, never the certain one
        const std::string n = ho_vk_first_device_line("Vulkan1", "NVIDIA GeForce RTX 4060 Laptop GPU", "Vulkan0", "Intel(R) UHD Graphics 770");
        CHECK(n.find("cannot see") != std::string::npos && n.find("on every graph") == std::string::npos && n.find("if llama.cpp's hand-over summary") != std::string::npos);
        CHECK(ho_vk_first_device_line("Vulkan1", "NVIDIA GeForce RTX 4060", "Vulkan0", "Intel(R) UHD Graphics 770", true).find("if it did not") != std::string::npos);
        CHECK(ho_vk_first_device_line("Vulkan1", nullptr, "Vulkan0", nullptr).find("cannot see") != std::string::npos);   // names not known: not known
        // ENGINE-2068: the first fix lists the card first (n0102ho2067a: GGML_VK_VISIBLE_DEVICES=1,0 engaged 100 %), exact from the user's own list
        {
            using mcdev::vk_list_first;
            CHECK(vk_list_first("0,1", "Vulkan1", 2).first == "1,0" && vk_list_first("0,1", "Vulkan1", 2).only == "1" && vk_list_first("0,1", "Vulkan1", 2).exact);
            CHECK(vk_list_first("2, 0,1", "Vulkan2", 3).first == "1,2,0" && vk_list_first("2, 0,1", "Vulkan2", 3).only == "1");   // ggml's device i = the i-th entry
            CHECK(vk_list_first(nullptr, "Vulkan1", 2).first == "1,0" && !vk_list_first(nullptr, "Vulkan1", 2).exact);          // no list: the usual value only
            CHECK(vk_list_first("", "Vulkan1", 2).first == "1,0" && !vk_list_first("", "Vulkan1", 2).exact);
            CHECK(vk_list_first("0,x", "Vulkan1", 2).first.empty() && vk_list_first("0", "Vulkan1", 2).first.empty());        // not numbers / index past the list
            CHECK(vk_list_first(nullptr, "Vulkan1", 1).first.empty() && vk_list_first(nullptr, "CUDA1", 2).first.empty() && vk_list_first(nullptr, "Vulkan", 2).first.empty()
                  && vk_list_first(nullptr, "Vulkan1x", 2).first.empty());
            const std::string x = ho_vk_first_device_line("Vulkan1", CARD, "Vulkan0", IGPU, false, "0,1", 2);
            CHECK(x.find("list Vulkan1 first (GGML_VK_VISIBLE_DEVICES=1,0; the other devices stay visible)") != std::string::npos
                  && x.find("(GGML_VK_VISIBLE_DEVICES=1; the njae launcher") != std::string::npos);
            const std::string u = ho_vk_first_device_line("Vulkan1", CARD, "Vulkan0", IGPU, false, nullptr, 2);
            CHECK(u.find("<the other indices>, in the order vulkaninfo --summary lists them; the other devices stay visible") != std::string::npos
                  && u.find("<its index alone>") != std::string::npos && u.find("usually") == std::string::npos && u.find("=1,0") == std::string::npos);   // critic e748a1fe: no number without a user list
            CHECK(vk_list_first("0,1", "Vulkan2", 2).first.empty() && vk_list_first("0,1", "Vulkan-1", 2).first.empty()
                  && vk_list_first("0,1", "Vulkan99999999999999999999", 2).first.empty());       // index past the list, negative, overflow
            // a duplicate list (ggml-vulkan keeps every entry, b13565 ggml-vulkan.cpp:6875-6883, so ggml's Vulkan2 is the same card again): the user's
            // entries are kept as given, only the named one moves to the front (main 01-02 on critic 08e00a64's nit)
            CHECK(vk_list_first("0,1,1", "Vulkan1", 3).first == "1,0,1" && vk_list_first("0,1,1", "Vulkan1", 3).only == "1" && vk_list_first("0,1,1", "Vulkan1", 3).exact);
            CHECK(vk_list_first("0,1,1", "Vulkan2", 3).first == "1,0,1" && vk_list_first("0,1,1", "Vulkan0", 3).first == "0,1,1");
            CHECK(ho_vk_first_device_line("Vulkan1", CARD, "Vulkan0", IGPU, true, "0,1", 2).find("Fix: list Vulkan1 first (GGML_VK_VISIBLE_DEVICES=1,0") != std::string::npos);
        }
        CHECK(ho_vk_first_device_line("Vulkan0", CARD, "Vulkan0", CARD).empty());     // llama.cpp on device 0: the pinned memory is its own, no line
        CHECK(ho_vk_first_device_line("CUDA0", "x", "Vulkan0", IGPU).empty());       // not a Vulkan device: not this rule
        CHECK(ho_vk_first_device_line(nullptr, CARD, "Vulkan0", IGPU).empty() && ho_vk_first_device_line("Vulkan1", CARD, nullptr, IGPU).empty()
              && ho_vk_first_device_line("", CARD, "Vulkan0", IGPU).empty());        // device names not known: no line
    }
    if (fails) { fprintf(stderr, "%d checks failed\n", fails); return 1; }
    printf("devpick checks passed\n");
    return 0;
}
