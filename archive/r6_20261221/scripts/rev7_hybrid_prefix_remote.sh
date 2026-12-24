#!/usr/bin/env bash
set -euo pipefail
ROOT=${ROOT:-/home/msi/llm_svd}
PACK=${PACK:-$ROOT/dist/SubMerge_PeerJ_replication}
RUN=${RUN:?set RUN to a prepared hybrid experiment directory}
PY=${PY:-$ROOT/.venv/bin/python}
VPY=$ROOT/.venv-vllm/bin/python
MODEL=${MODEL:-$ROOT/models_local/qwen35-4b-bf16-text}
THRESHOLDS=${THRESHOLDS:-$ROOT/results_rev7/e11_criterion/frozen_thresholds.json}
export PYTORCH_NO_CUDA_MEMORY_CACHING=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME=$ROOT/data/hf_cache
cd "$PACK"
test "$(sha256sum "$THRESHOLDS" | cut -d' ' -f1)" = 5398a6940a77594e189ce1c0131505dfd06a7ce2fa59bbe3ddf4b405472b5e49
test "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 100
PAIR_IDS=$($PY -c 'import json,sys; print(",".join(row["pair_id"] for row in map(json.loads,open(sys.argv[1]))))' "$RUN/dataset/pairs.jsonl")
exec > >(tee -a "$RUN/remote_driver.log") 2>&1
trap 'date -Is; nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits' EXIT
date -Is
if [ "${PREPARED:-0}" != 1 ]; then
  $PY scripts/rev7_course_qa_features.py --model "$MODEL" --dataset "$RUN/dataset" --split validation --selection pairs --pair_ids "$PAIR_IDS" --include_isolation --out_dir "$RUN/features" --rank 96 --max_tokens 16384 --without_embeddings
  $PY scripts/rev7_course_qa_plan.py --dataset "$RUN/dataset" --feature_dir "$RUN/features" --frozen_thresholds "$THRESHOLDS" --split validation --selection pairs --pair_ids "$PAIR_IDS" --include_isolation --out_dir "$RUN/plan" --rank 96
  $PY scripts/rev7_hybrid_prefix_experiment.py finalize --out_dir "$RUN" --plan_dir "$RUN/plan"
fi
test "$(sha256sum "$RUN/registry_final.json" | cut -d' ' -f1)" = "$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["registry_final_sha256"])' "$RUN/manifest.json")"
N_REQUESTS=$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["n_measurement"])' "$RUN/manifest.json")
WARMUP=$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["n_warmup"])' "$RUN/manifest.json")
wait_idle() {
  for attempt in $(seq 1 30); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    if [ "$used" -lt 100 ]; then
      return 0
    fi
    sleep 2
  done
  return 1
}
common=(--model "$MODEL" --hybrid_workload "$RUN/workload.jsonl" --prompt_mode course_qa --n_requests "$N_REQUESTS" --warmup_requests "$WARMUP" --max_tokens 128 --ignore_eos --disable_thinking --max_model_len 4096 --gpu_memory_utilization 0.85 --max_input_tokens 16384 --concurrency "${CONCURRENCY:-2}")
if [ "$($PY -c 'import json,sys; print(json.load(open(sys.argv[1])).get("native_cache_eviction",False))' "$RUN/manifest.json")" = True ]; then
  common+=(--native_cache_eviction)
elif [ -f "$RUN/registry_prefix_audit.json" ]; then
  common+=(--cold_cohort)
fi
SUBMERGE_NAME=${SUBMERGE_NAME:-submerge_only}
HYBRID_NAME=${HYBRID_NAME:-hybrid}
if [ "${SKIP_PREFIX:-0}" != 1 ]; then
  if [ -f "$RUN/registry_prefix_audit.json" ]; then
    $VPY scripts/rev7_vllm_server_bench.py "${common[@]}" --out_dir "$RUN/prefix_only" --port 8120 --submerge_mode active --submerge_multi_independent --submerge_cohort --submerge_prefix_first --submerge_prefix_audit --submerge_prune_finished --prompt_registry "$RUN/registry_prefix_audit.json" --enable_prefix_caching
  else
    $VPY scripts/rev7_vllm_server_bench.py "${common[@]}" --out_dir "$RUN/prefix_only" --port 8120 --submerge_mode native --enable_prefix_caching
  fi
  wait_idle
fi
if [ "${SKIP_SUBMERGE:-0}" != 1 ]; then
  $VPY scripts/rev7_vllm_server_bench.py "${common[@]}" --out_dir "$RUN/$SUBMERGE_NAME" --port 8121 --submerge_mode active --submerge_multi_independent --submerge_cohort --submerge_prune_finished --prompt_registry "$RUN/registry_final.json" --no-enable_prefix_caching
  wait_idle
fi
$VPY scripts/rev7_vllm_server_bench.py "${common[@]}" --out_dir "$RUN/$HYBRID_NAME" --port 8122 --submerge_mode active --submerge_multi_independent --submerge_cohort --submerge_prefix_first --submerge_prune_finished --prompt_registry "$RUN/registry_final.json" --enable_prefix_caching
wait_idle
date -Is
