#!/usr/bin/env python3
"""TOOLS-1769 (C.2): run a model straight from its Hugging Face safetensors folder (config.json + *.safetensors) before community GGUFs exist.

   moe_cache.py ingest DIR [--quant TYPE] [--cache-dir DIR] [--force] [--verify] [--dry-run] [--print-path]
   moe_cache.py server DIR [options]        (a safetensors folder where the model file goes: it is ingested first, then started)

First run: detects the architecture from config.json, checks the converter knows it, checks the disk, hashes the inputs (SHA-256), converts to a
temporary bf16 GGUF, quantizes it, hashes the result and moves it into `<cache>/models/<input sha256>/` (atomic rename; the temporary file is deleted, so
there is one copy of the weights on disk besides the source). Second run: the cached GGUF is found by the same input hash and reused (size, mtime and the
recorded output SHA-256 are checked; --verify rehashes the output).

It only works for architectures the converter (llama.cpp's convert_hf_to_gguf.py and its conversion/ folder) already knows.
The quant follows the model size (the start line prints the rule that picked it): up to ~80B parameters 4-bit (IQ4_XS), above that 3-bit (IQ3_XXS with the folder's importance matrix when it ships one, else Q3_K_S: llama.cpp makes IQ3_XXS only with a matrix), much larger
2-bit (Q2_K, no importance matrix needed; where "much larger" starts is an assumption, 300B); a dense model of 20-35B parameters takes the largest of 4-bit down to
2-bit that fits the GPU memory without spilling (3-bit when the memory is unknown); a source already packed as MXFP4 (GPT-OSS) is kept as its native MXFP4 file.
--imatrix build (MOE_CACHE_INGEST_IMATRIX=build; --ingest-imatrix build on server) builds the matrix with llama-imatrix on a small calibration text first (long; the time is printed) so the 3-bit pick can be IQ3_XXS (and a 2-bit Q2_K pick uses it too); --quant or MOE_CACHE_INGEST_QUANT overrides and says so; on `server` / `learn` / `pack` the flag is --ingest-quant.
Needs: python3 with numpy, torch, transformers and gguf (the converter's own requirements), the converter script (MOE_CACHE_CONVERT, or found
next to llama-server / in ~/llama.cpp) and llama-quantize (MOE_CACHE_QUANTIZE, or next to llama-server, or on PATH)."""
import glob, hashlib, json, os, re, shutil, struct, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))) if sys.path[:1] != [os.path.dirname(os.path.abspath(__file__))] else None   # its own folder FIRST: its includes' loader comes from here whatever the caller's path (python -I, any cwd, a host with the cwd ahead; critic N1 on a57ac98b)
from moe_cache_codecache import _code_of  # noqa: E402  (CLEANUP-1709: include files bin/mcmod_ingest_<area>.py run into these globals)
_INC_DIR = os.path.dirname(os.path.realpath(__file__))   # realpath: a module reached through a file symlink finds its includes

GIB = 1 << 30
DISK_MARGIN_GIB = 2.0
SMALL_B, LARGE_B = 80.0, 300.0            # up to ~80B 4-bit; above 3-bit; "much larger" 2-bit. ASSUMED: the 300B edge (the owner has not given a number; open question)
DENSE_MIN_B, DENSE_MAX_B = 20.0, 35.0     # the dense-model exception: the quant that fits without spill
DENSE_OVERHEAD_GIB = 3.0                  # ASSUMED: GPU memory the context and compute buffers take besides the weights
LADDER = ["IQ4_XS", "Q3_K_S", "Q2_K"]
# llama.cpp refuses these types without an importance matrix (tensor_requires_imatrix in llama-quant.cpp): never made without one
IMATRIX_TYPES = {"IQ3_XXS", "IQ3_XS", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ1_S", "IQ1_M", "Q2_K_S"}
NO_MATRIX_TYPES = {"F32", "F16", "BF16", "Q8_0"}    # llama-quantize ignores a matrix for these (and a bad one would only stop it): never passed
# What llama.cpp prints when the matrix is the problem, matched in lower case (pin 223a76a1, b13565): src/llama-quant.cpp:3867 (the throw "imatrix size %d is different from tensor size", logged by
# llama_model_quantize at :4000 as "failed to quantize: ..."; the same words at :3859 are a harmless INFO line for token_embd, so the "failed to quantize: " prefix is part of the match), :3453
# ("imatrix contains non-finite value"), tools/quantize/quantize.cpp:216 ("failed to load imatrix from") and :221 ("missing imatrix metadata in file"). Anything else that stops the tool is not retried.
MATRIX_ERRORS = ("failed to quantize: imatrix size", "failed to quantize: imatrix contains non-finite", "failed to load imatrix from", "missing imatrix metadata in file")
FALLBACK_QUANT = "Q3_K_S"
MATRIX_OPTIONAL = {"Q2_K"}         # llama-quantize takes --imatrix for these but does not need one: used when the folder ships one or --imatrix build was asked for
PACKED_METHODS = ("compressed-tensors", "modelopt", "modelopt_mixed", "bitnet", "gptq")      # sources whose parameter count is estimated from packed tensors
WIN_MEMO_MIN = 64 << 20                   # Windows: st_ctime is the creation time, so a file under this size is hashed again each time (cheap)
TMP_MAX_AGE = 24 * 3600
NEXTN_TYPE, NEXTN_BPW = "q4_k", 4.5           # the NextN / MTP layers: a type that needs no importance matrix (about half the size of Q8_0); 4.5 bits per weight is an estimate for the disk check
IMATRIX_CTX, IMATRIX_CHUNKS = 512, 40      # llama-imatrix: 512-token chunks (its default), at most 40 of them (20,480 tokens of the bundled ~30,000) so the build time stays bounded
IMATRIX_MIN_TOKENS = 2 * IMATRIX_CTX         # llama-imatrix refuses a text under two chunks ("you need at least 1024 tokens")
CALIB_MIN_CHARS = 4 * IMATRIX_MIN_TOKENS     # a file under this is refused before anything is converted (4 characters per token is the usual English figure; the check is an estimate)


def _jload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _jdump(obj, path, **kw):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, **kw)


def _read_text(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def _write_text(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def calibration_text():
    """The bundled calibration text (bin/moe_cache_ingest_calib.py, about 30,000 tokens), imported only when an importance matrix is built."""
    import moe_cache_ingest_calib
    return moe_cache_ingest_calib.TEXT + "\n"

# quant -> bits per weight (llama.cpp's own figures, for the disk estimate only)
BPW = {"IQ4_XS": 4.25, "Q4_K_M": 4.85, "Q4_K_S": 4.58, "IQ3_XXS": 3.06, "Q3_K_S": 3.44, "Q3_K_M": 3.91, "Q2_K": 2.63, "Q5_K_M": 5.69, "Q6_K": 6.56, "Q8_0": 8.5}
INPUT_EXT = (".json", ".safetensors", ".model", ".txt", ".jinja", ".tiktoken", ".imatrix")
DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}


class Refuse(SystemExit):
    """A clear refusal: the message is the whole answer."""
    def __init__(self, msg):
        super().__init__("moe-cache ingest: " + msg)


QUIET = [False]          # --print-path: progress goes to stderr, stdout carries only the path


def say(msg):
    print(msg, file=sys.stderr if QUIET[0] else sys.stdout, flush=True)


exec(_code_of(os.path.join(_INC_DIR, "mcmod_ingest_find.py"), "mcmod_ingest_find"), globals())


exec(_code_of(os.path.join(_INC_DIR, "mcmod_ingest_make.py"), "mcmod_ingest_make"), globals())


if __name__ == "__main__":
    _here = os.path.dirname(os.path.abspath(__file__))      # the sibling modules (moe_cache, ...) are imported lazily from here
    sys.path[:] = [_here] + [e for e in trusted_pythonpath(sys.path) if e != _here]      # no "" or cwd entry (Codex review cfc5c2fa #3)
    sys.exit(main(sys.argv[1:]))
