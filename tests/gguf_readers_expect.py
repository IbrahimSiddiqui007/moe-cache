"""Today's behaviour of the four GGUF header readers on the generated cases of gguf_readers_diff_test.py (CLEANUP-1087). A merge of readers must change this table on purpose.
"""
EXPECT = {
    "v3_basic": {'mm.parse_header': 'ok', 'pack.read_header': 'ok', 'gp.read_meta': 'ok', 'gp.read_tensors': 'ok', 'gp.model_key': 'demo-4x8', 'plan.MiniGGUF': 'ok'},
    "v2_basic": {'mm.parse_header': 'ok', 'pack.read_header': 'ok', 'gp.read_meta': 'ok', 'gp.read_tensors': 'ok', 'gp.model_key': 'demo-4x8', 'plan.MiniGGUF': 'ok'},
    "v1_old": {'mm.parse_header': 'ValueError', 'pack.read_header': 'SystemExit', 'gp.read_meta': 'ok', 'gp.read_tensors': 'ok', 'gp.model_key': 'demo-4x8', 'plan.MiniGGUF': 'ValueError'},
    "v4_new": {'mm.parse_header': 'ValueError', 'pack.read_header': 'SystemExit', 'gp.read_meta': 'ok', 'gp.read_tensors': 'ok', 'gp.model_key': 'demo-4x8', 'plan.MiniGGUF': 'ok'},
    "bad_magic": {'mm.parse_header': 'ValueError', 'pack.read_header': 'SystemExit', 'gp.read_meta': 'ValueError', 'gp.read_tensors': 'ValueError', 'gp.model_key': 'None', 'plan.MiniGGUF': 'ValueError'},
    "truncated_in_string": {'mm.parse_header': 'ValueError', 'pack.read_header': 'SystemExit', 'gp.read_meta': 'ValueError', 'gp.read_tensors': 'ValueError', 'gp.model_key': 'ValueError', 'plan.MiniGGUF': 'ValueError'},
    "truncated_mid_kv": {'mm.parse_header': 'ValueError', 'pack.read_header': 'SystemExit', 'gp.read_meta': 'ValueError', 'gp.read_tensors': 'ValueError', 'gp.model_key': 'ValueError', 'plan.MiniGGUF': 'ValueError'},
    "align_u32_64": {'mm.parse_header': 'ok', 'pack.read_header': 'ok', 'gp.read_meta': 'ok', 'gp.read_tensors': 'ok', 'gp.model_key': 'demo-4x8', 'plan.MiniGGUF': 'ok'},
    "align_u64_64": {'mm.parse_header': 'ok', 'pack.read_header': 'ok', 'gp.read_meta': 'ok', 'gp.read_tensors': 'ok', 'gp.model_key': 'demo-4x8', 'plan.MiniGGUF': 'ok'},
    "align_zero": {'mm.parse_header': 'ValueError', 'pack.read_header': 'SystemExit', 'gp.read_meta': 'ok', 'gp.read_tensors': 'ValueError', 'gp.model_key': 'demo-4x8', 'plan.MiniGGUF': 'ValueError'},
    "align_48": {'mm.parse_header': 'ValueError', 'pack.read_header': 'SystemExit', 'gp.read_meta': 'ok', 'gp.read_tensors': 'ValueError', 'gp.model_key': 'demo-4x8', 'plan.MiniGGUF': 'ValueError'},
    "array_small_num": {'mm.parse_header': 'ok', 'pack.read_header': 'ok', 'gp.read_meta': 'ok', 'gp.read_tensors': 'ok', 'gp.model_key': 'demo-4x8', 'plan.MiniGGUF': 'ok'},
    "array_strings": {'mm.parse_header': 'ok', 'pack.read_header': 'ok', 'gp.read_meta': 'ok', 'gp.read_tensors': 'ok', 'gp.model_key': 'demo-4x8', 'plan.MiniGGUF': 'ok'},
    "array_5000_num": {'mm.parse_header': 'ok', 'pack.read_header': 'ok', 'gp.read_meta': 'ok', 'gp.read_tensors': 'ok', 'gp.model_key': 'demo-4x8', 'plan.MiniGGUF': 'ok'},
    "arch_with_dotdot": {'mm.parse_header': 'ok', 'pack.read_header': 'ok', 'gp.read_meta': 'ok', 'gp.read_tensors': 'ok', 'gp.model_key': 'None', 'plan.MiniGGUF': 'ok'},
    "no_arch": {'mm.parse_header': 'ok', 'pack.read_header': 'ok', 'gp.read_meta': 'ok', 'gp.read_tensors': 'ok', 'gp.model_key': 'None', 'plan.MiniGGUF': 'ok'},
    "truncated_in_tensors": {'mm.parse_header': 'ValueError', 'pack.read_header': 'SystemExit', 'gp.read_meta': 'ok', 'gp.read_tensors': 'ValueError', 'gp.model_key': 'demo-4x8', 'plan.MiniGGUF': 'ValueError'},
    "tensor_9_dims": {'mm.parse_header': 'ValueError', 'pack.read_header': 'SystemExit', 'gp.read_meta': 'ok', 'gp.read_tensors': 'ValueError', 'gp.model_key': 'demo-4x8', 'plan.MiniGGUF': 'ValueError'},
}
