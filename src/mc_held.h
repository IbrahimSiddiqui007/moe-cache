// PLUGIN-1430 (critic 6404c994): the GPU_KEEP held copy of a whole expert tensor. Header-only, no ggml: tests/held_test.cpp includes it.
// `filled` says the device copy holds the tensor's bytes. It may be published only AFTER the bytes are really there: a wait for a read in flight that is cancelled, or an upload
// that throws, must leave it false, or the next block skips the upload and computes from uninitialised device memory.
#pragma once
namespace mcheld {

enum class result { saved, uploaded, cancelled };

// wait() -> true when the experts are complete (false: cancelled, nothing may be copied); upload() copies them to the device. Throws from upload() leave `filled` false.
template <class Wait, class Upload>
result upload_once(bool & filled, Wait wait, Upload upload) {
    if (filled) {
        return result::saved;
    }
    if (!wait()) {
        return result::cancelled;
    }
    upload();
    filled = true;
    return result::uploaded;
}

}  // namespace mcheld
