#!/usr/bin/env python3
"""Run LLAMA_SRC's convert_hf_to_gguf.py on a checkpoint that ships no tokenizer (arch-kit test models): the model class the
converter picks keeps everything it does, except set_vocab, which writes tokenizer model "none" plus vocab_size (llama.cpp
sizes the vocab from it, llama-vocab.cpp "adding N dummy tokens"). The upstream files are not edited.

  convert_dummy_vocab.py LLAMA_SRC HF_DIR [convert_hf_to_gguf.py options...]
"""
import os
import runpy
import sys

if len(sys.argv) < 3:
    print(__doc__, file=sys.stderr)
    sys.exit(2)
src = os.path.abspath(sys.argv[1])
sys.path.insert(0, src)
sys.path.insert(0, os.path.join(src, "gguf-py"))

import conversion  # noqa: E402

_orig = conversion.get_model_class


def _dummy_vocab_class(name, mmproj=False):
    cls = _orig(name, mmproj=mmproj)
    if mmproj:
        return cls

    def set_vocab(self):
        self._set_vocab_none()
        self.gguf_writer.add_vocab_size(int(self.hparams["vocab_size"]))

    return type(cls.__name__, (cls,), {"set_vocab": set_vocab, "__module__": cls.__module__, "model_arch": cls.model_arch})


conversion.get_model_class = _dummy_vocab_class
sys.argv = [os.path.join(src, "convert_hf_to_gguf.py")] + sys.argv[2:]
# convert_hf_to_gguf does "from conversion import get_model_class" at import, so the patched name is the one it binds
runpy.run_path(sys.argv[0], run_name="__main__")
