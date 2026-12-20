#!/usr/bin/env bash
set -euo pipefail
ROOT=${ROOT:-/home/msi/llm_svd}
PACK=${PACK:-$ROOT/dist/SubMerge_PeerJ_replication}
OUT=${OUT:?set OUT to the prepared review4 experiment directory}
MODE=${MODE:?set MODE to quality or repeat}
MICRO_INDICES=${MICRO_INDICES:-0,1,2,3,4,5}
PY=$ROOT/.venv/bin/python
VPY=$ROOT/.venv-vllm/bin/python
MODEL=$ROOT/models_local/qwen35-4b-bf16-text
WARNING_MIB=14336
CPU_OFFLOAD_GB=${CPU_OFFLOAD_GB:-0}
OFFLOAD_BACKEND=${OFFLOAD_BACKEND:-auto}
export PYTORCH_NO_CUDA_MEMORY_CACHING=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME=$ROOT/data/hf_cache
cd "$PACK"
if [ "$MODE" = repeat_sliced ]; then
  test -f "$OUT/preparation_sliced_manifest.json"
  test "$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$OUT/preparation_sliced_manifest.json")" = review4_sliced_preparation_frozen
  test "$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$OUT/protocol.json")" = frozen_before_sliced_runtime_repeat
else
  test -f "$OUT/preparation_manifest.json"
  test "$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$OUT/preparation_manifest.json")" = review4_closure_preparation_frozen
  test "$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$OUT/protocol.json")" = frozen_before_review4_closure_experiments
fi
$PY -c 'import json,sys; fixed=json.load(open(sys.argv[1]))["unchanged_fixed_inference"]; requested=float(sys.argv[2]); expected=float(fixed.get("cpu_offload_gb",0)); assert requested >= 0 and requested == expected, (requested,expected); backend=sys.argv[3]; assert backend in ("auto","uva","prefetch"); assert requested == 0 or backend == fixed.get("cpu_offload_backend","auto")' "$OUT/protocol.json" "$CPU_OFFLOAD_GB" "$OFFLOAD_BACKEND"
IFS=',' read -r -a INDICES <<< "$MICRO_INDICES"
exec > >(tee -a "$OUT/driver_${MODE}.log") 2>&1
trap 'date -Is; nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits' EXIT
date -Is

wait_idle() {
  for attempt in $(seq 1 30); do
    if [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 100 ]; then
      return 0
    fi
    sleep 2
  done
  return 1
}

check_peak() {
  $PY -c 'import json,sys; value=json.load(open(sys.argv[1]))["gpu_memory_used_mib_max"]; print(f"whole_card_peak_mib={value}"); raise SystemExit(value > int(sys.argv[2]))' "$1" "$WARNING_MIB"
}

run_vllm() {
  local micro=$1
  local name=$2
  local output=$3
  local registry="$micro/registry_final.json"
  local workload_path="$micro/workload.jsonl"
  local caching=--enable_prefix_caching
  local nreq warmup component
  nreq=$($PY -c 'import json,sys; print(json.load(open(sys.argv[1])).get("n_measurement",3))' "$micro/manifest.json")
  warmup=$($PY -c 'import json,sys; print(json.load(open(sys.argv[1])).get("n_warmup",1))' "$micro/manifest.json")
  component=$($PY -c 'import json,sys; print(json.load(open(sys.argv[1])).get("component","original"))' "$micro/manifest.json")
  local concurrency=2
  if [ "$nreq" -eq 1 ]; then
    concurrency=1
  fi
  local options=(--submerge_mode active --submerge_multi_independent --submerge_cohort
    --submerge_prefix_first --submerge_prune_finished)
  case "$name" in
    prefix_only)
      registry="$micro/registry_prefix_audit.json"
      options+=(--submerge_prefix_audit)
      ;;
    full_kv)
      registry="$micro/registry_prefix_audit.json"
      caching=--no-enable_prefix_caching
      options+=(--submerge_prefix_audit)
      ;;
    independent_fuzzy)
      registry="$micro/registry_independent_fuzzy.json"
      options+=(--submerge_allow_all_independent)
      ;;
    submerge_only)
      caching=--no-enable_prefix_caching
      options=(--submerge_mode active --submerge_multi_independent --submerge_cohort --submerge_prune_finished)
      if [ "$component" = fuzzy ]; then
        warmup=0
        workload_path="$micro/workload_no_warmup.jsonl"
      fi
      ;;
    hybrid)
      ;;
    *)
      echo "unknown vLLM arm: $name" >&2
      return 2
      ;;
  esac
  if [ "$component" = fuzzy ] && [ "$name" = prefix_only ]; then
    caching=--no-enable_prefix_caching
  fi
  if [ "$component" = prefix ] && [ "$name" = hybrid ]; then
    registry="$micro/registry_prefix_audit.json"
    options+=(--submerge_prefix_audit)
  fi
  wait_idle
  "$VPY" scripts/rev7_vllm_server_bench.py \
    --model "$MODEL" --hybrid_workload "$workload_path" --prompt_mode course_qa \
    --n_requests "$nreq" --warmup_requests "$warmup" --max_tokens 128 --ignore_eos --disable_thinking \
    --max_model_len 4096 --gpu_memory_utilization 0.85 --max_input_tokens 16384 \
    --cpu_offload_gb "$CPU_OFFLOAD_GB" --offload_backend "$OFFLOAD_BACKEND" \
    --concurrency "$concurrency" --native_cache_eviction --out_dir "$output" --port 8320 \
    --prompt_registry "$registry" "$caching" "${options[@]}"
  check_peak "$output/summary.json"
  $PY -c 'import json,sys; s=json.load(open(sys.argv[1])); assert s["status"] == "production_server_smoke_pass"; assert s["n_ok"] == int(sys.argv[2]) and s["n_failed"] == 0' "$output/summary.json" "$nreq"
  $PY -c 'import datetime,hashlib,json,sys; from pathlib import Path; summary=Path(sys.argv[3])/"summary.json"; row={"timestamp":datetime.datetime.now(datetime.timezone.utc).isoformat(),"mode":sys.argv[1],"arm":sys.argv[2],"output":sys.argv[3],"summary_sha256":hashlib.sha256(summary.read_bytes()).hexdigest()}; Path(sys.argv[4]).open("a").write(json.dumps(row,sort_keys=True)+"\n")' "$MODE" "$name" "$output" "$OUT/execution_${MODE}.jsonl"
  wait_idle
}

run_quality() {
  local micro=$1
  local output=$2
  local arm=$3
  local pair_id
  pair_id=$($PY -c 'import json,sys; rows=[json.loads(line) for line in open(sys.argv[1])]; assert len(rows)==1; print(rows[0]["cohort_id"])' "$micro/plan/plans.jsonl")
  wait_idle
  "$PY" scripts/rev7_course_qa_quality.py --model "$MODEL" --dataset "$micro/dataset" \
    --split validation --arm "$arm" --selection pairs --pair_ids "$pair_id" \
    --out_dir "$output" --rK 96 --rV 128 --eta 0.15 \
    --kivi_group_size 32 --kivi_residual_length 32 --max_new_tokens 128 --ignore_eos
  check_peak "$output/summary.json"
  $PY -c 'import json,sys; s=json.load(open(sys.argv[1])); assert s["status"] == "course_qa_quality_arm_complete"; assert s["n_samples"] == 2 and s["ignore_eos"] is True' "$output/summary.json"
  wait_idle
}

case "$MODE" in
  quality)
    for index in "${INDICES[@]}"; do
      micro="$OUT/prepared/micro_$(printf '%02d' "$index")"
      run_vllm "$micro" full_kv "$OUT/quality/micro_$(printf '%02d' "$index")/full_kv"
      run_vllm "$micro" independent_fuzzy "$OUT/quality/micro_$(printf '%02d' "$index")/independent_fuzzy"
      run_quality "$micro" "$OUT/quality/micro_$(printf '%02d' "$index")/kivi2" kivi2
      run_quality "$micro" "$OUT/quality/micro_$(printf '%02d' "$index")/kivi4" kivi4
    done
    ;;
  repeat)
    arms=(prefix_only submerge_only hybrid)
    for round in $(seq 0 4); do
      for index in "${INDICES[@]}"; do
        rotation=$(((round + index) % 3))
        for offset in 0 1 2; do
          arm=${arms[$(((rotation + offset) % 3))]}
          output="$OUT/repeats/round_$(printf '%02d' "$round")/micro_$(printf '%02d' "$index")/$arm"
          run_vllm "$OUT/prepared/micro_$(printf '%02d' "$index")" "$arm" "$output"
        done
      done
    done
    ;;
  repeat_sliced)
    arms=(prefix_only submerge_only hybrid)
    round_limit=${SMOKE_ROUNDS:-5}
    if [ "$round_limit" -lt 1 ] || [ "$round_limit" -gt 5 ]; then
      echo "repeat_sliced requires five rounds; only an explicit smoke pilot may use one" >&2
      exit 2
    fi
    for round in $(seq 0 $((round_limit - 1))); do
      for index in "${INDICES[@]}"; do
        for component in prefix fuzzy; do
          rotation=$(((round + index) % 3))
          for offset in 0 1 2; do
            arm=${arms[$(((rotation + offset) % 3))]}
            micro=micro_$(printf '%02d' "$index")_${component}
            output="$OUT/repeats/round_$(printf '%02d' "$round")/$micro/$arm"
            run_vllm "$OUT/prepared_sliced/$micro" "$arm" "$output"
          done
        done
      done
    done
    ;;
  *)
    echo "MODE must be quality, repeat or repeat_sliced" >&2
    exit 2
    ;;
esac
date -Is
