# SubMerge release candidate

This package contains the source code and selected derived records needed to reproduce one central result from the SubMerge manuscript: the 200-sample untruncated Qasper QA-F1 comparison. It is a local release candidate prepared for public deposition.

## Contents

- `code/submerge/`: core Python package and unit tests.
- `code/scripts/`: experiment and audit drivers, excluding transient debug tooling and scripts with machine-specific absolute paths.
- `evidence/`: selected machine-readable comparison and protocol-audit records, plus the Qwen3.5-4B model configuration snapshot.
- `environment.json`: authoritative runtime, CUDA, and GPU versions captured with the original experiments.
- `pyproject.toml`: package metadata and vLLM plugin entry point.
- `reproduce_core_result.py`: standalone check that recomputes the reported QA-F1 difference from the 200 released records.
- `manifest.sha256`: checksums for the package contents.
- `LICENSE`: MIT license for the included source code.

## Reproduce the core result

Python 3.12 with the standard library is sufficient:

```bash
python3 reproduce_core_result.py
```

Expected result: 200 samples, FullKV mean QA-F1 0.370308, continuous-SVD mean QA-F1 0.238349, difference -0.131959, paired-bootstrap 95% CI [-0.177063, -0.089292], exact token match 0.435, and release mean difference -0.131959. The script exits with `core result reproduction: PASS`.

Full GPU experiments require the versions in `environment.json`, an NVIDIA RTX 5080-class GPU, and model weights obtained separately. The released evidence verifies the published aggregate and confidence interval; it does not rerun inference.

## Third-party inputs and exclusions

- LongBench: https://github.com/THUDM/LongBench
- RULER: https://github.com/NVIDIA/RULER
- WikiText-2: https://huggingface.co/datasets/Salesforce/wikitext
- Qwen weights: obtain from the upstream Qwen repositories cited in the manuscript.

No third-party dataset files, model weights, environment secrets, caches, or large transient result directories are included. Consult each upstream source for its license and download instructions. Fixed-seed workload construction and experimental protocol details are listed in the manuscript and supplementary information.

## Publication status

This directory is the curated local release candidate. A public repository URL, immutable release tag, and persistent archive identifier must be created by the authors or a repository maintainer before the manuscript's Data and Code Availability statement can be made factual. Author identities and CRediT roles are supplied by the corresponding author.
