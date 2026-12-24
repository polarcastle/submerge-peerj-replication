#!/usr/bin/env bash
set -euo pipefail
ROOT=${ROOT:-/home/msi/llm_svd}
PACK=${PACK:-$ROOT/dist/SubMerge_PeerJ_replication}
OUT=${OUT:?set OUT to a new micro-batch experiment root}
PY=$ROOT/.venv/bin/python
DOCUMENT_IDS=${DOCUMENT_IDS:?set DOCUMENT_IDS to all 12 frozen document IDs}
IFS=',' read -r -a DOCS <<< "$DOCUMENT_IDS"
if [ "${#DOCS[@]}" -ne 12 ]; then
  echo "expected all 12 documents" >&2
  exit 1
fi
mkdir -p "$OUT"
if [ -f "$OUT/comparison.json" ]; then
  echo "refuse to overwrite an existing micro-batch comparison" >&2
  exit 1
fi
exec > >(tee -a "$OUT/remote_driver.log") 2>&1
export HF_HOME=$ROOT/data/hf_cache HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
cd "$PACK"
for ((i=0; i<12; i+=2)); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  if [ "$used" -ge 100 ]; then
    echo "GPU is not idle before micro_$((i/2))" >&2
    exit 1
  fi
  RUN="$OUT/micro_$(printf '%02d' $((i/2)))" EVICTION_MODE=1 \
    DOCUMENT_IDS="${DOCS[$i]},${DOCS[$((i+1))]}" \
    bash scripts/rev7_hybrid_cold_remote.sh
done
$PY scripts/rev7_hybrid_micro_analyze.py --root "$OUT" --out "$OUT/comparison.json"
$PY scripts/rev7_hybrid_vector_index.py \
  --dataset "${VECTOR_DATASET:?set VECTOR_DATASET to the matching all-document dataset}" \
  --base_dataset "$ROOT/results_rev7/course_qa_v1/optimization_v3/multisource/dataset" \
  --registry "${VECTOR_REGISTRY:?set VECTOR_REGISTRY to the matching all-document registry}" \
  --out_dir "$OUT/vector_index" --native_eviction --n_vectors 10000 --n_queries 100
