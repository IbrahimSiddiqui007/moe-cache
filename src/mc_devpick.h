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

// ENGINE-2051 (rule 8, main 01-01): the entry of llama.cpp's device list its scheduler runs the model on: with --split-mode none the --main-gpu entry,
// else the first entry (with two or more GPUs the hand-over already keeps the normal path at its check 2). -1 for none.
inline long sched_gpu_entry(const std::vector<size_t> & order, bool split_none, int main_gpu) {
    if (split_none) {
        return main_gpu_entry(order, main_gpu);
    }
    return order.empty() ? -1 : (long) order[0];
}

// ENGINE-2051: patch 0099 keeps every graph on the normal path when the GPU llama.cpp runs on is not the one our compute buffers are pinned on (check 12
// with one GPU backend, check 2 with two), and the user saw only "kept the normal path" and "engaged on 0.0 %". The line naming both devices and the fix;
// "" when they are the same device or either is not known (no line: nothing is claimed that was not read). critic f00e15a4 F1: the start line runs
// before any graph check, so it is a prediction and names no check; at_end (the finish() repeat) states the two devices only and points at
// llama.cpp's own hand-over summary for whether it engaged (the plugin does not read the share; critic b1eaabaa F3). F2: --no-handover is the launcher's switch; a direct llama-server run unsets
// GGML_SCHED_HANDOVER.
inline std::string ho_device_mismatch_line(const char * pin_dev, const char * sched_dev, bool at_end = false) {
    if (!pin_dev || !sched_dev || !*pin_dev || !*sched_dev || std::strcmp(pin_dev, sched_dev) == 0) {
        return "";
    }
    const std::string fix = std::string("run with --device ") + pin_dev + " (the GPU the plugin uses; or make it the only visible one, e.g. GGML_VK_VISIBLE_DEVICES), "
                            "or turn the hand-over off: --no-handover (njae), or unset GGML_SCHED_HANDOVER for a direct llama-server run";
    if (at_end) {
        // critic b1eaabaa F3: the plugin never reads the engaged share, so the end line states the device fact only
        return std::string("njae: hand-over: the pinned compute buffers were on ") + pin_dev + " and llama.cpp ran the model on " + sched_dev +
               "; see llama.cpp's hand-over summary line for whether it engaged. Fix: " + fix;
    }
    return std::string("njae: hand-over: the plugin's pinned compute buffers are on ") + pin_dev + ", but llama.cpp runs the model on " + sched_dev +
           ": the hand-over will not be able to engage (every graph will keep the normal path). Fix: " + fix;
}

}  // namespace mcdev
