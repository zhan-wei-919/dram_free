"""Idempotent patcher for vllm/models/deepseek_v4/attention.py.

Adds a single layerwise KV-load synchronization call right at the entry of
`DeepseekV4Attention._sparse_indexer_and_attn` (which is already decorated with
`@eager_break_during_capture`, so CUDA graph capture remains intact!).

Because prefix blocks loaded from SSD are strictly block-aligned and disjoint
from newly computed token slots, all Q/KV input projections, RMSNorm, RoPE,
SWA insert, and compressor writes for layer `k` overlap freely with layer `k`'s
SSD/H2D load, and `_sparse_indexer_and_attn` waits ONLY on layer `k`'s segment
event right before `indexer_op` and `forward_mqa` read the prefix KV caches.

Unified diff applied to vllm/models/deepseek_v4/attention.py:
-------------------------------------------------------------
@@ class DeepseekV4Attention
     @eager_break_during_capture
     def _sparse_indexer_and_attn(
         self,
         ...
     ) -> None:
+        from vllm.distributed.kv_transfer import (
+            get_kv_transfer_group,
+            has_kv_transfer_group,
+            is_v1_kv_transfer_group,
+        )
+        if has_kv_transfer_group() and is_v1_kv_transfer_group():
+            _kv_conn = get_kv_transfer_group()
+            if _kv_conn.has_connector_metadata():
+                _kv_conn.wait_for_layer_load(self.prefix)
         if self.indexer is not None and index_q is not None:
"""

from __future__ import annotations

from pathlib import Path
import sys

MARKER = "# [dram_free_ssd] layerwise KV wait hook"

TARGET_ANCHOR = """        out: torch.Tensor,
    ) -> None:
        if self.indexer is not None and index_q is not None:"""

PATCHED_BLOCK = f"""        out: torch.Tensor,
    ) -> None:
        {MARKER}
        from vllm.distributed.kv_transfer import (
            get_kv_transfer_group,
            has_kv_transfer_group,
            is_v1_kv_transfer_group,
        )
        if has_kv_transfer_group() and is_v1_kv_transfer_group():
            _kv_conn = get_kv_transfer_group()
            if _kv_conn.has_connector_metadata():
                _kv_conn.wait_for_layer_load(self.prefix)
        if self.indexer is not None and index_q is not None:"""


def patch_attention_source(src_text: str) -> str:
    if MARKER in src_text:
        return src_text
    count = src_text.count(TARGET_ANCHOR)
    if count != 1:
        raise RuntimeError(
            f"Expected exactly 1 occurrence of TARGET_ANCHOR in attention.py, found {count}"
        )
    return src_text.replace(TARGET_ANCHOR, PATCHED_BLOCK, 1)


def main() -> None:
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <src_attention.py> <dst_patched_attention.py>")
        sys.exit(2)
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    patched = patch_attention_source(src.read_text(encoding="utf-8"))
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(patched, encoding="utf-8")
    print(f"Patched {src} -> {dst} ({len(patched)} bytes)")


if __name__ == "__main__":
    main()
