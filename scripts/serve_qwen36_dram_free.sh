#!/usr/bin/env bash
# Launch Qwen3.6-35B-A3B-NVFP4-Fast (35B-A3B MoE + Gated DeltaNet + Full-Attn)
# on 2x RTX 5090 (GPU 4,5 on NUMA 1, local to NVMe) with native DramFreeSSDConnector.
#
# Usage:
#   ./scripts/serve_qwen36_dram_free.sh <mode> [pipeline_segments]
#
# Modes:
#   hbm_baseline   - Pure vLLM prefix caching (no connector)
#   dram_cache     - 1-hop pinned DRAM KV cache baseline (T_v = 0)
#   sync_bulk      - DRAM-Free SSD bulk load (n = 1)
#   sync_layerwise - DRAM-Free SSD 3-stage layerwise pipeline (default n = 8)
#   async_prefetch - DRAM-Free SSD inter-step async prefetch (W > 0)

set -euo pipefail

MODE="${1:-sync_layerwise}"
SEGMENTS="${2:-8}"

IMAGE="${VLLM_IMAGE:-deepseek-v4-flash-auto:v1.0.0}"
MODEL_DIR="${MODEL_DIR:-/data1/models/unsloth/Qwen3.6-27B-NVFP4}"
SERVED_NAME="${SERVED_NAME:-qwen36-27b}"
EXP_DIR="${EXP_DIR:-/data1/dram_free_exp}"
PORT="${PORT:-8123}"
CUDA_DEVS="${CUDA_DEVS:-4,5}"
TP_SIZE="${TP_SIZE:-2}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
GPU_UTIL="${GPU_UTIL:-0.85}"
DISK_CAP_BYTES="${DISK_CAP_BYTES:-34359738368}" # 32 GiB per rank
MAX_STAGING_BYTES="${MAX_STAGING_BYTES:-268435456}" # 256 MiB ring
MAX_WRITE_BUF_BYTES="${MAX_WRITE_BUF_BYTES:-536870912}" # 512 MiB write buffer
READ_THREADS="${READ_THREADS:-8}"
WRITE_THREADS="${WRITE_THREADS:-4}"
CONTAINER_NAME="${CONTAINER_NAME:-vllm-qwen36-${MODE}}"
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"
# Each run gets its own trace directory and pool files, so earlier raw data is kept.
RUN_ID="${RUN_ID:-$(date +%Y%m%d-%H%M%S)}"
TRACE_SUBDIR="logs/${RUN_ID}"

mkdir -p "${EXP_DIR}/kv_pool" "${EXP_DIR}/${TRACE_SUBDIR}" "${EXP_DIR}/patches" \
  "${EXP_DIR}/vllm_cache" "${EXP_DIR}/flashinfer_cache" "${EXP_DIR}/triton_cache"

PATCHED_GDN="${EXP_DIR}/patches/qwen_gdn_linear_attn.py"
if [[ ! -f "${PATCHED_GDN}" ]]; then
  docker run --rm --network none \
    -v "${EXP_DIR}:/exp" \
    --entrypoint python3 "${IMAGE}" \
    /exp/src/dram_free_ssd/patches/patch_qwen_gdn_attention.py \
    /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py \
    /exp/patches/qwen_gdn_linear_attn.py
fi

CONN_ARGS=()
if [[ "${MODE}" != "hbm_baseline" ]]; then
  if compgen -G "${EXP_DIR}/${TRACE_SUBDIR}/trace_qwen36_${MODE}_n${SEGMENTS}_r*.jsonl" >/dev/null; then
    echo "Traces for RUN_ID=${RUN_ID}, mode=${MODE} already exist; use a new RUN_ID." >&2
    exit 1
  fi
  KV_CFG=$(cat <<EOF
{
  "kv_connector": "DramFreeSSDConnector",
  "kv_connector_module_path": "dram_free_ssd.connector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "mode": "${MODE}",
    "disk_path": "/exp/kv_pool/kv_qwen36_${RUN_ID}_${MODE}_n${SEGMENTS}_r{rank}.bin",
    "disk_capacity_bytes": ${DISK_CAP_BYTES},
    "pipeline_segments": ${SEGMENTS},
    "ring_slots": 3,
    "max_staging_bytes": ${MAX_STAGING_BYTES},
    "max_write_buf_bytes": ${MAX_WRITE_BUF_BYTES},
    "read_io_threads": ${READ_THREADS},
    "write_io_threads": ${WRITE_THREADS},
    "pin_numa_start_cpu": 32,
    "pin_numa_num_cpus": 32,
    "use_odirect": true,
    "trace_path": "/exp/${TRACE_SUBDIR}/trace_qwen36_${MODE}_n${SEGMENTS}_r{rank}.jsonl"
  }
}
EOF
  )
  CONN_ARGS=(--kv-transfer-config "${KV_CFG}")
fi

echo "Launching ${SERVED_NAME} (CUDA_VISIBLE_DEVICES=${CUDA_DEVS}, TP=${TP_SIZE}, mode=${MODE}, n=${SEGMENTS}) on port ${PORT}..."

# shellcheck disable=SC2086
exec docker run --rm --name "${CONTAINER_NAME}" \
  --network host \
  --ipc host \
  --gpus all \
  -e CUDA_VISIBLE_DEVICES="${CUDA_DEVS}" \
  -e PYTHONPATH="/exp/src" \
  -v "${MODEL_DIR}:/model:ro" \
  -v "${EXP_DIR}:/exp" \
  -v "${EXP_DIR}/vllm_cache:/root/.cache/vllm" \
  -v "${EXP_DIR}/flashinfer_cache:/root/.cache/flashinfer" \
  -v "${EXP_DIR}/triton_cache:/root/.triton" \
  -v "${PATCHED_GDN}:/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:ro" \
  --entrypoint vllm \
  "${IMAGE}" \
  serve /model \
    --served-model-name "${SERVED_NAME}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --trust-remote-code \
    --safetensors-load-strategy prefetch \
    --tensor-parallel-size "${TP_SIZE}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --gpu-memory-utilization "${GPU_UTIL}" \
    --enable-prefix-caching \
    --enable-prompt-tokens-details \
    --mamba-cache-mode align \
    --limit-mm-per-prompt '{"image": 0, "video": 0}' \
    --enable-chunked-prefill \
    --compilation-config '{"cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32]}' \
    ${EXTRA_VLLM_ARGS} \
    "${CONN_ARGS[@]}"
