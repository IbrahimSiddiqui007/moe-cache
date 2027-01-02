// Which ggml devices the plugin may use for the long-prompt GPU block (MULTIGPU-026). Header-only, no ggml: tests/devpick_test.cpp includes it.
// ggml-openvino reports the device chosen by GGML_OPENVINO_DEVICE (for example the NPU of a handheld) as type GPU. The NPU runs static shapes and turns
// weights into constants when they are uploaded, so every block would be a new compile and a new conversion (backends audit, finding 4): never a block target.
#pragma once
#include <cctype>
#include <cstdlib>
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

// ENGINE-2052 (rule 8, main 01-02; n0102ho2052 / ho2052d on our PC): ggml-vulkan has ONE host buffer type for all its devices, and unless it imports
// host memory on several devices (its multi_device mode) every pinned host buffer is made on Vulkan device 0, the first visible one, and only that device
// can reach it (llama.cpp b13565, our base: ggml-vulkan-buffers.cpp:281-326 ggml_vk_host_malloc, :355-384 ggml_vk_host_get; patches 0099 and 0131 leave both). So when llama.cpp runs the model on any other Vulkan device, patch
// 0099 keeps every graph on the normal path (check 12), whichever device the plugin asked to pin on: on our PC, the RX 9070 XT behind a visible iGPU
// (Vulkan0) gave 0 % in all three such runs and 100 % with the iGPU hidden. The line names the device llama.cpp runs on and the first Vulkan device;
// "" when llama.cpp runs on Vulkan0, is not on Vulkan, or either is not known. Import (main 01-02 condition; critic 9dc86eaa): another device gets its own
// view only when multi_device (import usable on two or more devices AND on device 0, ggml-vulkan.cpp:7045) and import is usable on that device too
// (ggml-vulkan-buffers.cpp:368); ggml_vk_host_buffer_import_usable (ggml-vulkan.cpp:5370) refuses every AMD device. So if device 0 OR the device
// llama.cpp runs on is AMD (its name holds "AMD" or "Radeon"), the hand-over certainly keeps the normal path: the certain line. With neither AMD
// the plugin cannot see the drivers' import support: the "not known" line says so and points at the summary. A prediction (the start line runs before
// any graph): it names no check. at_end: the same fact beside llama.cpp's hand-over summary.
inline bool vk_name_is_amd(const char * desc) {
    return desc && (std::strstr(desc, "AMD") != nullptr || std::strstr(desc, "Radeon") != nullptr);
}
// ENGINE-2068: the GGML_VK_VISIBLE_DEVICES value that lists sched_dev ("Vulkan<i>", ggml's numbering) first and keeps the others visible (n0102ho2067a:
// with the card first the hand-over engaged). ggml-vulkan's device i is the i-th entry of the user's list (b13565 ggml-vulkan.cpp:6867); with no list it
// is every discrete and integrated GPU in Vulkan's own order, with duplicate drivers merged (:6889-), so then no value is known (exact=false; the line prints none).
// "" when it cannot be worked out. only: the same device alone.
struct VkListFirst { std::string first, only; bool exact = false; };
inline VkListFirst vk_list_first(const char * visible, const char * sched_dev, int n_vk) {
    VkListFirst r;
    if (!sched_dev || std::strncmp(sched_dev, "Vulkan", 6) != 0 || !std::isdigit((unsigned char) sched_dev[6])) {
        return r;
    }
    char * e = nullptr;
    const long i = std::strtol(sched_dev + 6, &e, 10);
    if (*e) {
        return r;
    }
    std::vector<std::string> ids;
    if (visible && *visible) {
        std::string cur;
        for (const char * c = visible;; c++) {
            if (*c == ',' || *c == ' ' || *c == '\0') {
                if (!cur.empty()) {
                    ids.push_back(cur);
                }
                cur.clear();
                if (!*c) {
                    break;
                }
            } else if (std::isdigit((unsigned char) *c)) {
                cur += *c;
            } else {
                return r;             // not a list of numbers: ggml-vulkan's parse stops there (ss >> tmp), so the value is not known
            }
        }
        r.exact = true;
    } else {
        for (int k = 0; k < n_vk; k++) {
            ids.push_back(std::to_string(k));
        }
    }
    if (i < 0 || (size_t) i >= ids.size() || ids.size() < 2) {
        return VkListFirst{};
    }
    r.first = r.only = ids[(size_t) i];
    for (size_t k = 0; k < ids.size(); k++) {
        if (k != (size_t) i) {
            r.first += "," + ids[k];
        }
    }
    return r;
}
inline std::string ho_vk_first_device_line(const char * sched_dev, const char * sched_desc, const char * first_vk_dev, const char * first_vk_desc, bool at_end = false,
                                           const char * visible = nullptr, int n_vk = 0) {
    if (!sched_dev || !first_vk_dev || !*sched_dev || !*first_vk_dev || std::strncmp(sched_dev, "Vulkan", 6) != 0 || std::strcmp(sched_dev, first_vk_dev) == 0) {
        return "";
    }
    const bool certain = vk_name_is_amd(first_vk_desc) || vk_name_is_amd(sched_desc);
    const std::string first = std::string(first_vk_dev) + (first_vk_desc && *first_vk_desc ? std::string(" (") + first_vk_desc + ")" : std::string());
    const VkListFirst lf = vk_list_first(visible, sched_dev, n_vk);
    // ENGINE-2068: the first fix lists the card first and keeps the other devices visible; making it the only visible one is the second
    // critic e748a1fe: with no user list, ggml's numbering skips devices ggml-vulkan leaves out (:6889-6975), so no number is printed then
    const std::string list = lf.exact && !lf.first.empty() ? "GGML_VK_VISIBLE_DEVICES=" + lf.first
                           : std::string("GGML_VK_VISIBLE_DEVICES=<its index in Vulkan's own device order>,<the other indices>, in the order vulkaninfo --summary lists them");
    const std::string only = lf.exact && !lf.only.empty() ? "GGML_VK_VISIBLE_DEVICES=" + lf.only : std::string("GGML_VK_VISIBLE_DEVICES=<its index alone>");
    const std::string fix = std::string("list ") + sched_dev + " first (" + list + "; the other devices stay visible), or make it the only visible Vulkan device (" + only +
                            "; the njae launcher does this by itself unless you set GGML_VK_VISIBLE_DEVICES or --device), or turn the hand-over off: "
                            "--no-handover (njae), or unset GGML_SCHED_HANDOVER for a direct llama-server run. --device alone is not enough";
    if (at_end) {
        return std::string("njae: hand-over: llama.cpp ran the model on ") + sched_dev + ", while Vulkan made its pinned host memory on " + first +
               "; see llama.cpp's hand-over summary line for whether it engaged. Fix" + (certain ? "" : ", if it did not") + ": " + fix;
    }
    if (!certain) {
        return std::string("njae: hand-over: llama.cpp runs the model on ") + sched_dev + ", but Vulkan makes its pinned host memory on the first visible device, " + first +
               "; " + sched_dev + " can use it only if the Vulkan drivers import host memory on both devices, which the plugin cannot see: if llama.cpp's hand-over "
               "summary line shows it did not engage, fix: " + fix;
    }
    return std::string("njae: hand-over: llama.cpp runs the model on ") + sched_dev + ", but Vulkan makes its pinned host memory on the first visible device, " + first +
           ", which " + sched_dev + " cannot use directly (Vulkan does not import host memory on AMD devices): the hand-over will keep the normal path on every graph. Fix: " + fix;
}

}  // namespace mcdev
