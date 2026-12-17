#!/bin/bash
# Example Slurm array: every array task takes one node, serves the model there and drains the WellLogBench work queue.
# Adapt the #SBATCH header to your cluster (partition, account, GPUs, time). Submit after `queue build` (docs/cluster.md):
#
#   welllogbench queue build --profile welllog-llm-grpo --run-dir $RUN --tokenizer /models/WellLogLLM-3.7B
#   RUN=$RUN VLLM_CONFIG=configs/vllm/nvidia/k2-horizon-3.7b-grpo.yaml MODEL=/models/WellLogLLM-3.7B \
#       sbatch --array=0-15 scripts/cluster/slurm_workers.sbatch
#
#   # any other server: SERVE_CMD with the placeholders {port} {gpus} {tp} {replica}
#   RUN=$RUN SERVE_CMD="vllm serve /models/x --served-model-name my-model --port {port} --tensor-parallel-size {tp}" \
#       sbatch --array=0-15 scripts/cluster/slurm_workers.sbatch
#
# Every node: REPLICAS servers of GPUS_PER_REPLICA GPUs (ports BASE_PORT..), SLOTS_PER_SERVER cells in flight per server.
# Nodes join and leave freely: add array tasks at any time; a killed node's cells are reclaimed after STALE_MINUTES.
# A node whose servers never come up exits 41; resubmit those tasks (e.g. with --exclude=<node>).
#SBATCH --job-name=welllogbench
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --time=24:00:00
#SBATCH --output=logs/welllogbench_%A_%a.log
set -uo pipefail
: "${RUN:?set RUN to the run directory (shared filesystem)}"
REPLICAS=${REPLICAS:-4}; BASE_PORT=${BASE_PORT:-8100}; SLOTS_PER_SERVER=${SLOTS_PER_SERVER:-4}; STALE_MINUTES=${STALE_MINUTES:-30}
VISIBLE_DEVICES_ENV=${VISIBLE_DEVICES_ENV:-CUDA_VISIBLE_DEVICES}      # HIP_VISIBLE_DEVICES on ROCm
if [ -n "${VLLM_CONFIG:-}" ]; then
  SERVER=(--vllm-config "$VLLM_CONFIG")
  [ -n "${MODEL:-}" ] && SERVER+=(--model "$MODEL")
  [ -n "${GPUS_PER_REPLICA:-}" ] && SERVER+=(--gpus-per-replica "$GPUS_PER_REPLICA")   # default: the config's tensor_parallel_size
else
  : "${SERVE_CMD:?set VLLM_CONFIG (configs/vllm/*.yaml) or SERVE_CMD}"
  SERVER=(--serve-cmd "$SERVE_CMD" --gpus-per-replica "${GPUS_PER_REPLICA:-2}")
fi
cd "${WELLLOGBENCH_HOME:-${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}}"   # the repository (submit from its root)
mkdir -p logs
exec python -m welllogbench worker --run-dir "$RUN" "${SERVER[@]}" --replicas "$REPLICAS" --visible-devices-env "$VISIBLE_DEVICES_ENV" \
  --base-port "$BASE_PORT" --slots-per-server "$SLOTS_PER_SERVER" --stale-minutes "$STALE_MINUTES"
