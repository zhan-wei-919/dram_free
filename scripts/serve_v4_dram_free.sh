#!/usr/bin/env bash
# Launch DeepSeek-V4-Flash-NVFP4 (284B) on 8x RTX 5090 with native DramFreeSSDConnector.
#
# Usage:
#   ./scripts/serve_v4_dram_free.sh <topology> <mode> [pipeline_segments]
#
# Examples:
#   ./scripts/serve_v4_dram_free.sh dp2_tp4_ep8 sync_layerwise 8
#   ./scripts/serve_v4_dram_free.sh dp2_tp4_ep8 sync_bulk 1
#   ./scripts/serve_v4_dram_free.sh dp2_tp4_ep8 dram_cache 43
#   ./scripts/serve_v4_dram_free.sh dp8_tp1_ep8 async_prefetch 8

set -euo pipefail

TOPOLOGY="${1:-dp2_tp4_ep8}"
MODE="${2:-sync_layerwise}"
SEGMENTS="${3:-8}"

IMAGE="${VLLM_IMAGE:-deepseek-v4-flash-auto:v1.0.0}"
MODEL_DIR="${MODEL_DIR:-/data1/models/DeepSeek-V4-Flash-NVFP4}"
EXP_DIR="${EXP_DIR:-/data1/dram_free_exp}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
DISK_CAP_BYTES="${DISK_CAP_BYTES:-107374182400}" # 100 GiB per rank

case "${TOPOLOGY}" in
  dp2_tp4_ep8)
    PARALLEL_ARGS=(
      --data-parallel-size 2
      --tensor-parallel-size 4
      --enable-expert-parallel
      --all2all-backend allgather_reducescatter
    )
    ;;
  dp8_tp1_ep8)
    PARALLEL_ARGS=(
      --data-parallel-size 8
      --tensor-parallel-size 1
      --enable-expert-parallel
      --all2all-backend allgather_reducescatter
    )
    ;;
  tp8_ep8)
    PARALLEL_ARGS=(
      --tensor-parallel-size 8
      --enable-expert-parallel
      --all2all-backend allgather_reducescatter
    )
    ;;
  *)
    echo "Unknown topology: ${TOPOLOGY} (expected dp2_tp4_ep8 | dp8_tp1_ep8 | tp8_ep8)" >&2
    exit 2
    ;;
esac

mkdir -p "${EXP_DIR}/kv_pool" "${EXP_DIR}/logs" "${EXP_DIR}/patches"

# 1. Extract and patch DeepseekV4Attention from image into overlay file (non-destructive!)
PATCHED_ATTN="${EXP_DIR}/patches/deepseek_v4_attention.py"
if [[ ! -f "${PATCHED_ATTN}" ]]; then
  docker run --rm --network none \
    -v "${EXP_DIR}:/exp" \
    --entrypoint python3 "${IMAGE}" \
    /exp/src/dram_free_ssd/patches/patch_deepseek_v4_attention.py \
    /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/attention.py \
    /exp/patches/deepseek_v4_attention.py
fi

KV_CFG=$(cat <<EOF
{
  "kv_connector": "DramFreeSSDConnector",
  "kv_connector_module_path": "dram_free_ssd.connector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "mode": "${MODE}",
    "disk_path": "/exp/kv_pool/kv_${TOPOLOGY}_${MODE}_r{rank}.bin",
    "disk_capacity_bytes": ${DISK_CAP_BYTES},
    "pipeline_segments": ${SEGMENTS},
    "ring_slots": 3,
    "max_staging_bytes": 268435456,
    "max_write_buf_bytes": 536870912,
    "read_io_threads": 12,
    "write_io_threads": 4,
    "pin_numa_start_cpu": 32,
    "pin_numa_num_cpus": 32,
    "use_odirect": true,
    "trace_path": "/exp/logs/trace_${TOPOLOGY}_${MODE}_r{rank}.jsonl"
  }
}
EOF
)

echo "Launching DeepSeek-V4-Flash-NVFP4 (${TOPOLOGY}, mode=${MODE}, n=${SEGMENTS}) on port ${PORT}..."

exec docker run --rm --name "vllm-v4-${MODE}" \
  --network host \
  --ipc host \
  --gpus all \
  -e PYTHONPATH="/exp/src" \
  -v "${MODEL_DIR}:/model:ro" \
  -v "${EXP_DIR}:/exp" \
  -v "${PATCHED_ATTN}:/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/attention.py:ro" \
  --entrypoint vllm \
  "${IMAGE}" \
  serve /model \
    --served-model-name deepseek-v4-flash \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --trust-remote-code \
    --max-model-len "${MAX_MODEL_LEN}" \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching \
    "${PARALLEL_ARGS[@]}" \
    --kv-transfer-config "${KV_CFG}"
