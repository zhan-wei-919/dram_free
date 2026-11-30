"""Idempotent patcher adding wait_for_layer_load() to vLLM Qwen Gated DeltaNet ops.

Why needed:
  vLLM's standard Full Attention layers call `connector.wait_for_layer_load(layer_name)`
  via `@maybe_transfer_kv_layer`, whereas `QwenGatedDeltaNetAttention` (used in
  Qwen3.5 / Qwen3.6 hybrid linear+full attention models) runs via the custom ops
  `qwen_gdn_attention_core` and `qwen_gdn_attention_core_fused_norm_packed` without
  waiting for layer KV/Mamba-state loads.

  Injecting a 5-line check right after `layer_name = _resolve_layer_name(layer_name)`
  ensures `sync_layerwise` waits for segment `s` before the very first GDN layer of
  segment `s` touches its recurrent state. When no sync load is active (e.g. decode
  or CUDA graph capture), `wait_for_layer_load` returns immediately with zero CUDA ops.

Usage (non-destructive overlay mount):
  python3 patch_qwen_gdn_attention.py <orig_qwen_gdn_linear_attn.py> <out_patched.py>
"""

from __future__ import annotations

from pathlib import Path
import sys

MARKER = "# [DramFreeSSD] layerwise sync hook"

_HOOK_SNIPPET = f"""    {MARKER}
    from vllm.distributed.kv_transfer import (
        get_kv_transfer_group,
        has_kv_transfer_group,
        is_v1_kv_transfer_group,
    )
    if has_kv_transfer_group() and is_v1_kv_transfer_group():
        _df_conn = get_kv_transfer_group()
        if _df_conn.has_connector_metadata():
            _df_conn.wait_for_layer_load(layer_name)
"""

_ANCHOR = "    layer_name = _resolve_layer_name(layer_name)\n"


def patch_gdn_source(src: str) -> str:
    if MARKER in src:
        return src
    if _ANCHOR not in src:
        raise ValueError(
            "Could not locate `layer_name = _resolve_layer_name(layer_name)` "
            "inside qwen_gdn_linear_attn.py"
        )
    return src.replace(_ANCHOR, _ANCHOR + _HOOK_SNIPPET)


def patch_file(src_path: str | Path, dst_path: str | Path) -> bool:
    src_p = Path(src_path)
    dst_p = Path(dst_path)
    orig = src_p.read_text(encoding="utf-8")
    patched = patch_gdn_source(orig)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    dst_p.write_text(patched, encoding="utf-8")
    return patched != orig


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(
            f"Usage: {sys.argv[0]} <orig_qwen_gdn_linear_attn.py> <out_patched.py>",
            file=sys.stderr,
        )
        sys.exit(2)
    changed = patch_file(sys.argv[1], sys.argv[2])
    print(f"Patched {sys.argv[1]} -> {sys.argv[2]} (changed={changed})")
