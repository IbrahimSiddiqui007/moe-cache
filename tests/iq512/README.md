# iq512: bit-identity test for patch 0108 (AVX-512 IQ3_XXS / IQ3_S / IQ2_XXS / IQ2_XS / IQ2_S dot kernels, ENGINE-1569)

Compares the new kernels bit for bit with verbatim copies of the pin AVX2 kernels (ref_avx2.inc, extracted by script from the pin's quants.c), on quantised rows, random blocks and raw q8 (including -128), row lengths 1 to 16 blocks (odd counts test the IQ2 pair tail).
- Without AVX-512: kernels run through iq512_shim.h (scalar emulation). Catches logic errors, not a misreading shared by kernel and shim.
- On Zen 4 (-march=znver4): native; that run is the real check.

Build against a patched pin tree L: gcc -O2 -mavx2 -mfma -mf16c -std=gnu11 iq512_test.c -I. -IL/ggml/include -IL/ggml/src -IL/ggml/src/ggml-cpu/arch/x86 -LL/build/bin -lggml -lggml-base -lggml-cpu -lm (emulated); clang -march=znver4 for native.
Run: ./a.out [trials]; exit 0 only with 0 mismatches; env T=1 adds an A B B A per-core timing.
Windows exes (mingw-w64 gcc, for the PC item): build the pin's ggml and the test with `-Wa,-muse-unaligned-vector-move` and a toolchain file that sets `CMAKE_SYSTEM_PROCESSOR x86_64`. Without the first, gcc on Win64 spills AVX locals with aligned moves to a 16-byte-aligned stack and the exe crashes (seen under wine, 12-19); without the second, ggml silently builds the generic C code.

PATCH-1336 (2026-12-21): the pin moved to b13565. Its quants.c differs from b12969 only by one added function (ggml_vec_dot_f8_e4m3_f32, `git diff b12969 b13565 -- ggml/src/ggml-cpu/arch/x86/quants.c`: 47 lines added, none changed), so the AVX2 branches in ref_avx2.inc are still the pin's, byte for byte.
