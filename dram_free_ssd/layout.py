"""Tensor-major, segment-oriented, 4KB-aligned KV layout builder for DeepSeek-V4 & general models.

Disk layout (segment-major, tensor-major inside each segment):
    Segment 0:
        Tensor 0: [slot 0, slot 1, ..., slot S-1]  (stride = align_up(bpb_0, 4096))
        Tensor 1: [slot 0, slot 1, ..., slot S-1]  (stride = align_up(bpb_1, 4096))
        ...
    Segment 1:
        ...

Why tensor-major inside each segment?
1. On NVMe (Stage 1): contiguous disk slots of each tensor coalesce into large
   multi-MB O_DIRECT extents (6-7 GB/s on PCIe 4.0 NVMe).
2. Over PCIe (Stage 2): contiguous GPU blocks of each tensor transfer via ONE
   single cudaMemcpyAsync / cudaMemcpy2DAsync hardware DMA command instead of
   tens of thousands of tiny per-block descriptors (~48-55 GB/s vs ~4 GB/s!).
3. Segment partitioning balances byte load across `n` contiguous layer groups
   (critical for DeepSeek-V4's alternating compress_ratio=4 / 128 layers).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Mapping

from .odirect_io import ALIGNMENT, align_up

_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def extract_layer_index(name: str) -> int | None:
    """Extract numeric transformer layer index from a vLLM layer/tensor prefix."""
    m = _LAYER_IDX_RE.search(name)
    return int(m.group(1)) if m else None


@dataclass(frozen=True)
class TensorSliceSpec:
    """One unique GPU KV tensor view ([num_blocks, bpb] uint8) within a segment."""

    name: str
    bpb: int  # Exact GPU payload bytes per block
    disk_slot_stride: int  # align_up(bpb, 4096) for strict O_DIRECT alignment
    disk_base_offset: int  # Byte offset where this tensor's disk slab begins


@dataclass(frozen=True)
class SegmentLayout:
    """One pipeline segment: a contiguous group of transformer layers."""

    seg_id: int
    layer_indices: tuple[int, ...]
    tensors: tuple[TensorSliceSpec, ...]
    raw_bpb: int  # Sum of exact GPU payload bytes per block across tensors
    disk_slot_stride: int  # Sum of per-tensor 4KB-aligned strides per block
    disk_base_offset: int  # Starting byte offset of this segment in pool file


@dataclass(frozen=True)
class DiskPoolLayout:
    """Full segment-major, tensor-major 4KB-aligned disk pool layout."""

    segments: tuple[SegmentLayout, ...]
    num_disk_slots: int
    total_raw_bpb: int
    total_disk_stride_bpb: int
    total_file_bytes: int
    layer_prefix_to_seg: dict[str, int]
    layer_idx_to_seg: dict[int, int]

    @property
    def num_segments(self) -> int:
        return len(self.segments)

    def resolve_segment(self, layer_name: str) -> int | None:
        seg = self.layer_prefix_to_seg.get(layer_name)
        if seg is not None:
            return seg
        idx = extract_layer_index(layer_name)
        if idx is not None:
            return self.layer_idx_to_seg.get(idx)
        return None


def _partition_layers_balanced(
    layer_ids: list[int], layer_weights: list[int], n_segs: int
) -> list[list[int]]:
    """Partition ordered layers into `n_segs` contiguous groups minimizing max segment bytes."""
    m = len(layer_ids)
    if n_segs <= 1:
        return [list(layer_ids)]
    if n_segs >= m:
        return [[lid] for lid in layer_ids]

    # Exact DP for contiguous balanced partitioning (m <= 200, instant < 0.2 ms).
    prefix = [0] * (m + 1)
    for i, w in enumerate(layer_weights):
        prefix[i + 1] = prefix[i] + w

    inf = 1 << 62
    dp = [[inf] * (m + 1) for _ in range(n_segs + 1)]
    split = [[0] * (m + 1) for _ in range(n_segs + 1)]
    dp[0][0] = 0

    for k in range(1, n_segs + 1):
        for i in range(k, m - (n_segs - k) + 1):
            best_val = inf
            best_j = k - 1
            for j in range(k - 1, i):
                seg_w = prefix[i] - prefix[j]
                cand = dp[k - 1][j] if dp[k - 1][j] > seg_w else seg_w
                if cand < best_val:
                    best_val = cand
                    best_j = j
            dp[k][i] = best_val
            split[k][i] = best_j

    groups: list[list[int]] = []
    cur = m
    for k in range(n_segs, 0, -1):
        prev = split[k][cur]
        groups.append(layer_ids[prev:cur])
        cur = prev
    groups.reverse()
    return groups


def build_disk_pool_layout(
    tensor_bpb: Mapping[str, int],
    disk_capacity_bytes: int,
    pipeline_segments: int = 0,
    explicit_num_slots: int | None = None,
    layer_aliases: Mapping[str, str] | None = None,
) -> DiskPoolLayout:
    """Partition KV tensors into `n` byte-balanced layer segments with tensor-major slabs."""
    if not tensor_bpb:
        raise ValueError("tensor_bpb must be non-empty")

    grouped: dict[int, list[tuple[str, int]]] = {}
    fallback_idx = 10_000
    for name, bpb in tensor_bpb.items():
        if bpb <= 0:
            raise ValueError(f"Invalid bpb={bpb} for tensor {name!r}")
        idx = extract_layer_index(name)
        if idx is None:
            idx = fallback_idx
            fallback_idx += 1
        grouped.setdefault(idx, []).append((name, int(bpb)))

    sorted_layer_ids = sorted(grouped.keys())
    num_layers = len(sorted_layer_ids)
    layer_weights = [
        sum(align_up(bpb, ALIGNMENT) for _, bpb in grouped[lid])
        for lid in sorted_layer_ids
    ]

    if pipeline_segments <= 0 or pipeline_segments >= num_layers:
        n_segs = num_layers
    else:
        n_segs = pipeline_segments

    raw_seg_layers = _partition_layers_balanced(
        sorted_layer_ids, layer_weights, n_segs
    )

    total_raw_bpb = sum(
        bpb for lid in sorted_layer_ids for _, bpb in grouped[lid]
    )
    total_disk_stride_bpb = sum(layer_weights)

    if explicit_num_slots is not None:
        num_disk_slots = max(1, int(explicit_num_slots))
    else:
        num_disk_slots = max(1, int(disk_capacity_bytes) // total_disk_stride_bpb)

    segments: list[SegmentLayout] = []
    layer_prefix_to_seg: dict[str, int] = {}
    layer_idx_to_seg: dict[int, int] = {}

    file_offset = 0
    for seg_id, layer_ids in enumerate(raw_seg_layers):
        seg_base = file_offset
        slices: list[TensorSliceSpec] = []
        seg_raw = 0
        seg_stride_sum = 0
        for lid in layer_ids:
            for tname, bpb in grouped[lid]:
                t_stride = align_up(bpb, ALIGNMENT)
                slices.append(
                    TensorSliceSpec(
                        name=tname,
                        bpb=bpb,
                        disk_slot_stride=t_stride,
                        disk_base_offset=file_offset,
                    )
                )
                file_offset += num_disk_slots * t_stride
                seg_raw += bpb
                seg_stride_sum += t_stride

        segments.append(
            SegmentLayout(
                seg_id=seg_id,
                layer_indices=tuple(layer_ids),
                tensors=tuple(slices),
                raw_bpb=seg_raw,
                disk_slot_stride=seg_stride_sum,
                disk_base_offset=seg_base,
            )
        )
        for lid in layer_ids:
            layer_idx_to_seg[lid] = seg_id
        for sl in slices:
            layer_prefix_to_seg[sl.name] = seg_id
            for suffix in (".swa_cache", ".indexer.k_cache", ".0", ".1"):
                if sl.name.endswith(suffix):
                    layer_prefix_to_seg.setdefault(sl.name[: -len(suffix)], seg_id)

    # Register all aliased layer names that share a physical HMA backing storage
    # (e.g., Qwen3.5/3.6 Gated DeltaNet + Full-Attention hybrid memory pools).
    if layer_aliases:
        for alias_name, rep_name in layer_aliases.items():
            seg_id = layer_prefix_to_seg.get(rep_name)
            if seg_id is None:
                continue
            layer_prefix_to_seg[alias_name] = seg_id
            for suffix in (".swa_cache", ".indexer.k_cache", ".0", ".1"):
                if alias_name.endswith(suffix):
                    layer_prefix_to_seg.setdefault(alias_name[: -len(suffix)], seg_id)
            a_idx = extract_layer_index(alias_name)
            if a_idx is not None:
                prev = layer_idx_to_seg.get(a_idx)
                layer_idx_to_seg[a_idx] = seg_id if prev is None else max(prev, seg_id)

    return DiskPoolLayout(
        segments=tuple(segments),
        num_disk_slots=num_disk_slots,
        total_raw_bpb=total_raw_bpb,
        total_disk_stride_bpb=total_disk_stride_bpb,
        total_file_bytes=file_offset,
        layer_prefix_to_seg=layer_prefix_to_seg,
        layer_idx_to_seg=layer_idx_to_seg,
    )
