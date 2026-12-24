#!/usr/bin/env bash
set -euo pipefail
ROOT=${ROOT:-/home/msi/llm_svd}
PACK=${PACK:-$ROOT/dist/SubMerge_PeerJ_replication}
RUN=${RUN:?set RUN to a new cold-cohort experiment directory}
DOCUMENT_IDS=${DOCUMENT_IDS:-multisource_00_cache_hierarchy,multisource_01_attention_mechanisms}
PY=$ROOT/.venv/bin/python
MODEL=${MODEL:-$ROOT/models_local/qwen35-4b-bf16-text}
THRESHOLDS=$ROOT/results_rev7/e11_criterion/frozen_thresholds.json
export PYTORCH_NO_CUDA_MEMORY_CACHING=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME=$ROOT/data/hf_cache
cd "$PACK"
test "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 100
EXTRA=()
if [ "${EVICTION_MODE:-0}" = 1 ]; then
  EXTRA=(--eviction_mode)
fi
if [ "${PREPARED:-0}" != 1 ]; then
  $PY scripts/rev7_hybrid_cold_experiment.py build \
    --dataset "$ROOT/results_rev7/course_qa_v1/optimization_v3/multisource/dataset" \
    --base_selection "$ROOT/results_rev7/course_qa_v1/optimization_v3/multisource/selection_manifest.json" \
    --model "$MODEL" --document_ids "$DOCUMENT_IDS" --out_dir "$RUN" "${EXTRA[@]}"
  PAIR_IDS=$($PY -c 'import json,sys; print(",".join(row["pair_id"] for row in map(json.loads,open(sys.argv[1]))))' "$RUN/dataset/pairs.jsonl")
  $PY scripts/rev7_course_qa_features.py --model "$MODEL" --dataset "$RUN/dataset" \
    --split validation --selection pairs --pair_ids "$PAIR_IDS" --include_isolation \
    --out_dir "$RUN/features" --rank 96 --max_tokens 16384 --without_embeddings
  $PY scripts/rev7_course_qa_plan.py --dataset "$RUN/dataset" --feature_dir "$RUN/features" \
    --frozen_thresholds "$THRESHOLDS" --split validation --selection pairs \
    --pair_ids "$PAIR_IDS" --include_isolation --out_dir "$RUN/plan" --rank 96
  $PY scripts/rev7_hybrid_cold_experiment.py finalize --out_dir "$RUN" --plan_dir "$RUN/plan"
fi
test -f "$RUN/registry_prefix_audit.json"
RUN="$RUN" PREPARED=1 CONCURRENCY=2 bash scripts/rev7_hybrid_prefix_remote.sh
$PY scripts/rev7_hybrid_prefix_analyze.py --root "$RUN" --out "$RUN/comparison.json" \
  --submerge_name "${SUBMERGE_NAME:-submerge_only}" --hybrid_name "${HYBRID_NAME:-hybrid}"
