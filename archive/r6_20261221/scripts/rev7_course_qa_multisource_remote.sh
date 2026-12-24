#!/usr/bin/env bash
set -euo pipefail
ROOT=${ROOT:-/home/msi/llm_svd}
PACK=${PACK:-$ROOT/dist/SubMerge_PeerJ_replication}
RUN=${RUN:-$ROOT/results_rev7/course_qa_v1/optimization_v3/multisource}
PY=${PY:-$ROOT/.venv/bin/python}
MODEL=${MODEL:-$ROOT/models_local/qwen35-4b-bf16-text}
THRESHOLDS=${THRESHOLDS:-$ROOT/results_rev7/e11_criterion/frozen_thresholds.json}
export PYTORCH_NO_CUDA_MEMORY_CACHING=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
cd "$PACK"
test "$(sha256sum "$THRESHOLDS" | cut -d' ' -f1)" = 5398a6940a77594e189ce1c0131505dfd06a7ce2fa59bbe3ddf4b405472b5e49
test "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 100
PAIR_IDS=$($PY -c 'import json,sys; print(",".join(json.load(open(sys.argv[1]))["selected_pair_ids"]))' "$RUN/selection_manifest.json")
GROUP4_IDS=$($PY -c 'import json,sys; print(",".join(json.load(open(sys.argv[1]))["selected_group4_ids"]))' "$RUN/selection_manifest.json")
exec > >(tee -a "$RUN/remote_driver.log") 2>&1
trap 'date -Is; nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits' EXIT
date -Is
$PY scripts/rev7_course_qa_features.py --model "$MODEL" --dataset "$RUN/dataset" --split validation --selection cohorts --cohort_ids "$GROUP4_IDS" --out_dir "$RUN/features" --rank 96 --max_tokens 16384
$PY scripts/rev7_course_qa_plan.py --dataset "$RUN/dataset" --feature_dir "$RUN/features" --frozen_thresholds "$THRESHOLDS" --split validation --selection pairs --pair_ids "$PAIR_IDS" --out_dir "$RUN/pairs_plan" --rank 96
$PY scripts/rev7_course_qa_plan.py --dataset "$RUN/dataset" --feature_dir "$RUN/features" --frozen_thresholds "$THRESHOLDS" --split validation --selection cohorts --group_size 4 --cohort_ids "$GROUP4_IDS" --out_dir "$RUN/group4_plan" --rank 96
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
run_arm() {
  design=$1
  arm=$2
  date -Is
  args=(--model "$MODEL" --dataset "$RUN/dataset" --split validation --arm "$arm" --out_dir "$RUN/${design}_quality/$arm" --rK 96 --rV 128 --eta 0.15 --max_new_tokens 128 --require_nonempty)
  if [ "$design" = pairs ]; then
    args+=(--selection pairs --pair_ids "$PAIR_IDS")
  else
    args+=(--selection all_cohorts --cohort_ids "$GROUP4_IDS")
  fi
  if [ "$arm" = submerge ]; then
    args+=(--plan_dir "$RUN/${design}_plan")
  fi
  $PY scripts/rev7_course_qa_quality.py "${args[@]}"
  wait_idle
}
for arm in fullkv svd_only submerge merge_reference; do
  run_arm pairs "$arm"
done
for arm in fullkv svd_only submerge; do
  run_arm group4 "$arm"
done
$PY scripts/rev7_course_qa_analyze.py --root "$RUN/pairs_quality" --n_boot 2000 --seed 42
$PY scripts/rev7_course_qa_analyze.py --root "$RUN/group4_quality" --n_boot 2000 --seed 42
$PY scripts/rev7_course_qa_multisource.py audit --run_root "$RUN" --selection "$RUN/selection_manifest.json" --out "$RUN/multisource_audit.json"
date -Is
