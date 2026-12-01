#!/usr/bin/env bash
# Run the microbenchmark and the 4-mode end-to-end benchmark on the GPU server.
#
#   RUN_ID=rerun1 ./scripts/run_rerun.sh            # full run
#   RUN_ID=smoke1 SMOKE=1 ./scripts/run_rerun.sh    # quick check, not for reporting
#
# Expects the repository at ${EXP_DIR}/src, ${EXP_DIR}/scripts and ${EXP_DIR}/tests.
# It never deletes results and only stops the container it started itself.

set -euo pipefail

EXP_DIR="${EXP_DIR:-/data1/dram_free_exp_rerun}"
IMAGE="${VLLM_IMAGE:-deepseek-v4-flash-auto:v1.0.0}"
PORT="${PORT:-8123}"
CUDA_DEVS="${CUDA_DEVS:-4,5}"
MICRO_GPU="${MICRO_GPU:-5}"
MODES="${MODES:-dram_cache sync_bulk sync_layerwise async_prefetch}"
export RUN_ID="${RUN_ID:-$(date +%Y%m%d-%H%M%S)}"
export EXP_DIR PORT CUDA_DEVS VLLM_IMAGE="${IMAGE}"

OUT="${EXP_DIR}/results/${RUN_ID}"
LOGS="${EXP_DIR}/logs/${RUN_ID}"
MICRO_TRIALS=4
MICRO_REPLICATES=5
BENCH_ARGS=(--trials 10 --exact-trials 5)
if [[ "${SMOKE:-0}" == "1" ]]; then
  MICRO_TRIALS=1
  MICRO_REPLICATES=1
  BENCH_ARGS=(--trials 1 --exact-trials 1)
fi

if [[ -e "${OUT}" || -e "${LOGS}" ]]; then
  echo "RUN_ID=${RUN_ID} already exists; choose a new one." >&2
  exit 1
fi
busy="$(nvidia-smi -i "${CUDA_DEVS},${MICRO_GPU}" --query-compute-apps=pid,used_memory --format=csv,noheader)"
if [[ -n "${busy}" ]]; then
  echo "GPUs ${CUDA_DEVS},${MICRO_GPU} are in use; not starting:" >&2
  echo "${busy}" >&2
  exit 1
fi
if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:${PORT}/"; then
  echo "Port ${PORT} is already in use; not starting." >&2
  exit 1
fi
mkdir -p "${OUT}" "${LOGS}" "${EXP_DIR}/patches" "${EXP_DIR}/kv_pool"
nvidia-smi > "${OUT}/nvidia-smi.txt"
{ ps -eo pid,stat,etime,args | grep "[m]odelscope download" || true; } > "${OUT}/other_downloads.txt"

# Record other traffic on the shared NVMe (e.g. model downloads) next to the results.
NVME_DEV="${NVME_DEV:-nvme0n1}"
log_background_io() {
  local r0 w0 r1 w1
  read -r r0 w0 < <(awk -v d="${NVME_DEV}" '$3==d {print $6, $10}' /proc/diskstats)
  sleep 60 # bursts can be ~20 s apart, so a short sample can miss them
  read -r r1 w1 < <(awk -v d="${NVME_DEV}" '$3==d {print $6, $10}' /proc/diskstats)
  awk -v l="$1" -v r="$((r1 - r0))" -v w="$((w1 - w0))" \
    'BEGIN {printf "%s: read %.1f MB/s, write %.1f MB/s\n", l, r*512/6e7, w*512/6e7}' \
    | tee -a "${OUT}/background_io.txt"
}
log_background_io "before microbenchmark"

SERVER_PID=""
SERVER_NAME=""
stop_server() {
  if [[ -n "${SERVER_PID}" ]]; then
    docker stop -t 60 "${SERVER_NAME}" >/dev/null 2>&1 || true
    wait "${SERVER_PID}" 2>/dev/null || true
    SERVER_PID=""
  fi
}
trap stop_server EXIT

echo "=== Microbenchmark (RUN_ID=${RUN_ID}) ==="
docker run --rm --network none --gpus "device=${MICRO_GPU}" \
  -v "${EXP_DIR}:/exp" \
  -e PYTHONPATH=/exp/src -e TMPDIR=/exp/kv_pool \
  -e MICROBENCH_OUT="/exp/results/${RUN_ID}/microbench.json" \
  -e MICROBENCH_TRIALS="${MICRO_TRIALS}" \
  -e MICROBENCH_REPLICATES="${MICRO_REPLICATES}" \
  -e NVME_DEV="${NVME_DEV}" \
  --entrypoint python3 "${IMAGE}" \
  /exp/tests/test_gongsi_vllm_integration.py 2>&1 | tee "${LOGS}/microbench.log"

for mode in ${MODES}; do
  segments=8
  [[ "${mode}" == "sync_bulk" ]] && segments=1
  echo "=== ${mode} (n=${segments}) ==="
  log_background_io "before ${mode}"
  SERVER_NAME="dramfree-${RUN_ID}-${mode}"
  CONTAINER_NAME="${SERVER_NAME}" \
    DISK_CAP_BYTES=17179869184 MAX_MODEL_LEN=24576 GPU_UTIL=0.75 \
    EXTRA_VLLM_ARGS="--num-gpu-blocks-override 48 --max-num-seqs 32" \
    "${EXP_DIR}/scripts/serve_qwen36_dram_free.sh" "${mode}" "${segments}" \
    > "${LOGS}/serve_${mode}.log" 2>&1 &
  SERVER_PID=$!

  ready=0
  for _ in $(seq 1 180); do # up to 30 minutes
    if curl -sf -o /dev/null --max-time 5 "http://127.0.0.1:${PORT}/health"; then
      ready=1
      break
    fi
    kill -0 "${SERVER_PID}" 2>/dev/null || break
    sleep 10
  done
  if [[ "${ready}" != "1" ]]; then
    echo "Server for ${mode} did not start; see ${LOGS}/serve_${mode}.log" >&2
    exit 1
  fi

  python3 "${EXP_DIR}/scripts/bench_qwen36_e2e.py" \
    --port "${PORT}" --mode "${mode}" --segments "${segments}" \
    --trace-dir "${LOGS}" --trace-prefix "trace_qwen36_${mode}_n${segments}_" \
    --out-json "${OUT}/e2e_${mode}.json" "${BENCH_ARGS[@]}" \
    2>&1 | tee "${LOGS}/bench_${mode}.log"
  stop_server
done

echo "=== Summary ==="
python3 "${EXP_DIR}/scripts/summarize_qwen36_e2e.py" "${OUT}"/e2e_*.json \
  | tee "${OUT}/summary.md"
