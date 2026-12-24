#!/usr/bin/env bash
set -euo pipefail
ROOT=${ROOT:-/home/msi/llm_svd}
PACK=${PACK:-$ROOT/dist/SubMerge_PeerJ_replication}
BASE=${BASE:-$ROOT/results_rev7/course_qa_v1/optimization_v3/multisource}
RUN=${RUN:-$ROOT/results_rev7/course_qa_v1/optimization_v4/auxiliary}
PY=${PY:-$ROOT/.venv/bin/python}
MODEL=${MODEL:-$ROOT/models_local/qwen35-4b-bf16-text}
THRESHOLDS=${THRESHOLDS:-$ROOT/results_rev7/e11_criterion/frozen_thresholds.json}
DATASET=$BASE/dataset
export PYTORCH_NO_CUDA_MEMORY_CACHING=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
cd "$PACK"
test "$(sha256sum "$THRESHOLDS" | cut -d' ' -f1)" = 5398a6940a77594e189ce1c0131505dfd06a7ce2fa59bbe3ddf4b405472b5e49
test "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 100
$PY scripts/rev7_course_qa_auxiliary.py freeze --dataset "$DATASET" --base_selection "$BASE/selection_manifest.json" --out "$RUN/selection.json"
ids() {
  $PY -c 'import json,sys; value=json.load(open(sys.argv[1])); key=sys.argv[2]; rows=value["controls_pair_ids"] if key == "controls" else value.get(key) or value["selected_pair_ids"][key]; print(",".join(rows))' "$RUN/selection.json" "$1"
}
C2_IDS=$(ids C2_same_document_lead)
C3_IDS=$(ids C3_same_document_shift)
CONTROL_IDS=$(ids controls)
D4_IDS=$(ids D4_pair_ids)
D5_IDS=$(ids D5_group4_ids)
exec > >(tee -a "$RUN/remote_driver.log") 2>&1
trap 'date -Is; nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits' EXIT
date -Is
$PY -c 'import json,sys; v=json.load(open(sys.argv[1])); print(",".join(v["selected_pair_ids"]["C2_same_document_lead"]+v["selected_pair_ids"]["C3_same_document_shift"]+v["controls_pair_ids"]))' "$RUN/selection.json" > "$RUN/feature_pair_ids.txt"
FEATURE_IDS=$(<"$RUN/feature_pair_ids.txt")
$PY scripts/rev7_course_qa_features.py --model "$MODEL" --dataset "$DATASET" --split validation --selection pairs --pair_ids "$FEATURE_IDS" --include_isolation --out_dir "$RUN/features_aux" --rank 96 --max_tokens 16384 --without_embeddings
$PY scripts/rev7_course_qa_plan.py --dataset "$DATASET" --feature_dir "$RUN/features_aux" --frozen_thresholds "$THRESHOLDS" --split validation --selection pairs --pair_ids "$C2_IDS" --out_dir "$RUN/c2_plan" --rank 96
$PY scripts/rev7_course_qa_plan.py --dataset "$DATASET" --feature_dir "$RUN/features_aux" --frozen_thresholds "$THRESHOLDS" --split validation --selection pairs --pair_ids "$C3_IDS" --out_dir "$RUN/c3_plan" --rank 96
$PY scripts/rev7_course_qa_plan.py --dataset "$DATASET" --feature_dir "$RUN/features_aux" --frozen_thresholds "$THRESHOLDS" --split validation --selection pairs --pair_ids "$CONTROL_IDS" --include_isolation --out_dir "$RUN/controls_plan" --rank 96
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
run_variant() {
  kind=$1
  ids=$2
  arm=$3
  date -Is
  args=(--model "$MODEL" --dataset "$DATASET" --split validation --arm "$arm" --selection pairs --pair_ids "$ids" --out_dir "$RUN/${kind}_quality/$arm" --rK 96 --rV 128 --eta 0.15 --max_new_tokens 128 --require_nonempty)
  if [ "$arm" = submerge ]; then
    args+=(--plan_dir "$RUN/${kind}_plan")
  fi
  if [ "$kind" = controls ]; then
    args+=(--include_isolation)
  fi
  $PY scripts/rev7_course_qa_quality.py "${args[@]}"
  wait_idle
}
for kind in c2 c3; do
  if [ "$kind" = c2 ]; then ids=$C2_IDS; else ids=$C3_IDS; fi
  for arm in fullkv svd_only submerge; do
    run_variant "$kind" "$ids" "$arm"
  done
done
run_variant controls "$CONTROL_IDS" submerge
for arm in kivi2 kivi4; do
  date -Is
  $PY scripts/rev7_course_qa_quality.py --model "$MODEL" --dataset "$DATASET" --split validation --arm "$arm" --selection pairs --pair_ids "$D4_IDS" --out_dir "$BASE/pairs_quality/$arm" --rK 96 --rV 128 --eta 0.15 --max_new_tokens 128 --require_nonempty
  wait_idle
  date -Is
  $PY scripts/rev7_course_qa_quality.py --model "$MODEL" --dataset "$DATASET" --split validation --arm "$arm" --selection all_cohorts --cohort_ids "$D5_IDS" --out_dir "$BASE/group4_quality/$arm" --rK 96 --rV 128 --eta 0.15 --max_new_tokens 128 --require_nonempty
  wait_idle
done
$PY scripts/rev7_course_qa_analyze.py --root "$RUN/c2_quality" --n_boot 2000 --seed 42
$PY scripts/rev7_course_qa_analyze.py --root "$RUN/c3_quality" --n_boot 2000 --seed 42
$PY scripts/rev7_course_qa_analyze.py --root "$BASE/pairs_quality" --out "$BASE/pairs_quality/comparison_with_kivi.json" --n_boot 2000 --seed 42 --require_kivi
$PY scripts/rev7_course_qa_analyze.py --root "$BASE/group4_quality" --out "$BASE/group4_quality/comparison_with_kivi.json" --n_boot 2000 --seed 42 --require_kivi
$PY scripts/rev7_course_qa_auxiliary.py audit --run_root "$RUN" --base_root "$BASE" --selection "$RUN/selection.json" --out "$RUN/auxiliary_audit.json"
date -Is
