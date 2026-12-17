# SubMerge release candidate

This package contains the source code and selected derived records needed to reproduce three central results from the SubMerge manuscript: the 200-sample untruncated Qasper QA-F1 comparison, the 12-point A1 rank-allocation scan, and the 20-document real-text threshold-transfer check. The public repository is https://github.com/polarcastle/submerge-peerj-replication and the immutable release is tag v1.0.2.

## Contents

- `code/submerge/`: core Python package and unit tests.
- `code/scripts/`: experiment and audit drivers, excluding transient debug tooling and scripts with machine-specific absolute paths.
- `evidence/`: selected machine-readable comparison and protocol-audit records, A1 rank-allocation CSV/JSONL and run log, threshold-transfer curves and statistics, plus the Qwen3.5-4B model configuration snapshot.
- `environment.json`: authoritative runtime, CUDA, and GPU versions captured with the original experiments.
- `pyproject.toml`: package metadata and vLLM plugin entry point.
- `reproduce_core_result.py`: recomputes the reported QA-F1 difference from the 200 released records.
- `reproduce_a1_design_space.py`: recomputes the 12-point nominal-budget A1 table and greedy-uniform PPL range.
- `reproduce_threshold_transfer.py`: verifies the 900-pair threshold-transfer counts and window definitions.
- `manifest.sha256`: checksums for the package contents.
- `LICENSE`: MIT license for the included source code.

## Reproduce the core result

Python 3.12 with the standard library is sufficient:

```bash
python3 reproduce_core_result.py
python3 reproduce_a1_design_space.py
python3 reproduce_threshold_transfer.py
```

Expected core result: 200 samples, FullKV mean QA-F1 0.370308, continuous-SVD mean QA-F1 0.238349, difference -0.131959, paired-bootstrap 95% CI [-0.177063, -0.089292], exact token match 0.435, and release mean difference -0.131959. The script exits with `core result reproduction: PASS`.

Full GPU experiments require the versions in `environment.json`, an NVIDIA RTX 5080-class GPU, and model weights obtained separately. The released evidence verifies the published aggregate and confidence interval; it does not rerun inference.

## Third-party inputs and exclusions

- LongBench: https://github.com/THUDM/LongBench
- RULER: https://github.com/NVIDIA/RULER
- WikiText-2: https://huggingface.co/datasets/Salesforce/wikitext
- Qwen weights: obtain from the upstream Qwen repositories cited in the manuscript.

No third-party dataset files, model weights, environment secrets, caches, or large transient result directories are included. Consult each upstream source for its license and download instructions. Fixed-seed workload construction and experimental protocol details are listed in the manuscript and supplementary information.

## Publication status

This repository is publicly accessible and tag v1.0.2 is the immutable version cited in the manuscript. Author identities and CRediT roles are supplied by the corresponding author in the submission metadata; they are not inferred from the repository owner.
