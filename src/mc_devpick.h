// Which ggml devices the plugin may use for the long-prompt GPU block (MULTIGPU-026). Header-only, no ggml: tests/devpick_test.cpp includes it.
// ggml-openvino reports the device chosen by GGML_OPENVINO_DEVICE (for example the NPU of a handheld) as type GPU. The NPU runs static shapes and turns
// weights into constants when they are uploaded, so every block would be a new compile and a new conversion (backends audit, finding 4): never a block target.
#pragma once
#include <cctype>
#include <cstring>
#include <string>
#include <vector>

namespace mcdev {

inline bool contains_nocase(const char * hay, const char * needle) {
    if (!hay || !needle || !*needle) {
        return false;
    }
    const size_t nl = strlen(needle);
    for (; *hay; hay++) {
        size_t i = 0;
        while (i < nl && hay[i] && tolower((unsigned char) hay[i]) == tolower((unsigned char) needle[i])) {
            i++;
        }
        if (i == nl) {
            return true;
        }
    }
    return false;
}

// reg_name: ggml_backend_reg_name of the device's registry; desc: ggml_backend_dev_description (either may be null)
inline bool usable_for_gpu_block(const char * reg_name, const char * desc) {
    return !contains_nocase(reg_name, "openvino") && !contains_nocase(desc, "NPU");
}

// TRAPS-B: --main-gpu. llama.cpp (src/llama.cpp, llama_model_load_from_file_impl, read in the pinned b12969 source) builds its device list as:
// --device A,B when given, else every non-CPU, non-ACCEL device in ggml order: RPC devices first, then the GPUs (one per device_id), then the iGPUs
// only when there is no GPU (and only those of the first iGPU's backend). main_gpu is used only with --split-mode none: the list is cut to its
// entry main_gpu (main_gpu < 0: no device at all). With the default --split-mode layer, main_gpu is not read (in that source), so it changes nothing.
enum dev_kind { DK_OTHER = 0, DK_GPU = 1, DK_IGPU = 2 };
struct dev_info_t {
    int kind;                   // dev_kind
    bool rpc;                   // the device's registry is "RPC"
    std::string device_id;      // ggml_backend_dev_props.device_id ("" = unknown: never merged)
    const void * reg;           // the device's registry (iGPUs of one backend)
};

// indices into devs, in llama.cpp's order (no --device)
inline std::vector<size_t> llama_device_order(const std::vector<dev_info_t> & devs) {
    std::vector<size_t> rpc, gpus, igpus;
    for (size_t i = 0; i < devs.size(); i++) {
        const dev_info_t & d = devs[i];
        if (d.kind == DK_GPU) {
            if (d.rpc) {
                rpc.push_back(i);
                continue;
            }
            bool dup = false;
            for (size_t g : gpus) {
                dup = dup || (!d.device_id.empty() && devs[g].device_id == d.device_id);
            }
            if (!dup) {
                gpus.push_back(i);
            }
        } else if (d.kind == DK_IGPU) {
            if (igpus.empty() || devs[igpus.back()].reg == d.reg) {
                igpus.push_back(i);
            }
        }
    }
    std::vector<size_t> out = rpc;
    out.insert(out.end(), gpus.begin(), gpus.end());
    if (gpus.empty()) {
        out.insert(out.end(), igpus.begin(), igpus.end());
    }
    return out;
}

// --split-mode none: the entry of `order` that main_gpu names, -1 for none (main_gpu < 0, or past the end: llama.cpp refuses to load then)
inline long main_gpu_entry(const std::vector<size_t> & order, int main_gpu) {
    return (main_gpu >= 0 && (size_t) main_gpu < order.size()) ? (long) order[(size_t) main_gpu] : -1;
}

}  // namespace mcdev
