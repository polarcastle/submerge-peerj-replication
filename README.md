# SubMerge replication package

This package contains the source code, tests, environment snapshot, and experimental evidence for the prefix-first hybrid manuscript. The current r6 revision retains the r5 direct FullKV, actual independent-fuzzy SVD, matched KIVI, per-layer screening, closed-set retrieval and read-only conversion audit, and adds targeted CPU model-weight offload memory controls. Its five-round runtime protocol remains incomplete; two original single-document rounds are explicitly partial diagnostics, and offload timings are excluded. The earlier r4 result combines native prefix reuse, SubMerge recovery after controlled native-prefix eviction and BGE/FAISS candidate retrieval. It also retains the original 200-sample untruncated Qasper QA-F1 comparison, the 12-point single-estimate A1 rank-allocation scan, the 20-document constructed-pair threshold-transfer check and all cited negative controls.

Public repository: https://github.com/polarcastle/submerge-peerj-replication. The original immutable release is tag v1.0.2. This working revision contains post-v1.0.2 review fixes; the current review state is identified by the included SHA-256 manifests, with no new immutable release or DOI claimed.

## Working versions and test matrix

| Version / environment | Status | Recorded tests |
| --- | --- | --- |
| Public v1.0.2 | Earlier immutable baseline | Not the current working snapshot |
| First review revision | Local / remote | 404 passed, 2 skipped / 405 passed, 1 skipped |
| Second review r2 | Local / remote | 410 passed, 2 skipped / 411 passed, 1 skipped |
| Third review r3 | Local / remote | 414 passed, 2 skipped / 415 passed, 1 skipped |
| Prefix-first hybrid r4 | Local / remote | 438 passed, 3 skipped / 440 passed, 1 skipped |
| Review4 closure r5 | Local / remote | 455 passed, 3 skipped / 457 passed, 1 skipped |
| Memory-only offload r6 | Earlier local / remote | 462 passed, 3 skipped / 464 passed, 1 skipped |
| Reader-focused r6 | Earlier local / remote | 464 passed, 3 skipped / 466 passed, 1 skipped |
| Figure-checked r6 | Current local / remote | 465 passed, 3 skipped / 467 passed, 1 skipped |
| r4 reviewer sandbox | Separate environment reported in the r4 review | 433 passed, 8 skipped |
| Third-review sandbox | Socket-restricted reviewer environment | 405 passed, 7 skipped |
| First-review sandbox | Earlier socket-restricted reviewer environment | 399 passed, 2 skipped, 5 failed before explicit socket skips |

The r4 manuscript introduced the prefix-first/native-eviction hybrid prototype. Its actual logs are `evidence/hybrid_native_eviction/pytest_local.txt` and `pytest_remote.txt`: 438 passed, 3 skipped locally and 440 passed, 1 skipped remotely. The r3 logs remain separate historical records. Each row above is a separate environment or revision; counts are not interchangeable. The current hybrid evidence index is `evidence/hybrid_native_eviction/full/index.json`, and `reproduction.json` records independent recomputation from raw records. This working snapshot has no new immutable tag, release or DOI.

## Contents

- `submerge/`: core Python package and unit tests.
- `scripts/`: importable experiment and audit drivers, including all modules imported by the test suite.
- `evidence/`: machine-readable comparison and protocol-audit records, A1 rank-allocation CSV/JSONL and run log, threshold-transfer curves, per-request candidate records, stratified confusion matrices and Wilson intervals, model-configuration snapshots, the four-model architecture/scope matrix, and 32 real-tensor theory-check rows with per-layer summaries.
- `environment.json`: runtime, CUDA, and GPU versions captured with the original experiments.
- `evidence/input_provenance.json`: upstream sources, verified licenses, available revisions/hashes, local LongBench content checks, modifications, and explicitly missing historical download metadata.
- `pyproject.toml`: package metadata, vLLM plugin entry point, and installation of both `submerge` and `scripts` packages.
- `requirements-test.txt`: dependencies for the complete CPU test suite.
- `reproduce_core_result.py`: recomputes the reported QA-F1 difference from the 200 released records.
- `reproduce_a1_design_space.py`: recomputes the 12-point nominal-budget A1 table and greedy-minus-uniform PPL range.
- `reproduce_threshold_transfer.py`: verifies the 900-pair threshold-transfer counts and window definitions.
- `reproduce_threshold_strata.py`: recomputes overall, task, document, candidate-variant, and single-length confusion matrices with Wilson intervals at thresholds 0.90 and 0.997.
- `reproduce_model_matrix.py`: verifies all four model configurations, local source-evidence links, and BF16 KV-byte arithmetic.
- `reproduce_theory_checks.py`: recomputes per-layer residual distributions and Theorem 2 bound violations for 32 real-tensor cases; it records that Theorem 1 gap/perturbation conditions are unavailable.
- `reproduce_accounting_examples.py`: builds, serializes, reloads, and exactly decodes corrected group-accounting examples; reports per-group component bytes, independent-SVD denominators, savings, and reconstruction errors. This additional check requires PyTorch.
- `evidence/accounting_examples/summary.json`: deterministic six-group corrected-accounting output, including negative-saving cases and the 2 MiB per-member 4B Value-basis arithmetic reference.
- `reproduce_risk_comparison.py`: recomputes frozen E11 decision metrics, source-connected cluster bootstrap intervals, effect sizes, and exact McNemar results from 1,233 pair decisions. This check requires NumPy and SciPy.
- `evidence/risk_comparison/`: frozen thresholds, labels protocol, pair decisions, summary, bootstrap, and recomputed output. The 400-safe/400-unsafe gate failed.
- `manifest.sha256`: SHA-256 checksums for the package contents.
- `verify_package.py`: standard-library verification of the curated package's required files, JSON/JSONL syntax and SHA-256 manifest. This is the package-specific gate; `scripts/rev7_offline_gate.py` requires the full research workspace and is not a standalone-package check.
- `REMOTE_TESTING.md`: remote GPU-host installation, test, safety, and result-recording protocol.
- `submerge/workloads/course_qa.py`: source-isolated CourseQA documents/questions/reviews, evidence-preserving 2K/4K/8K/16K requests, HardMerge-compatible pairs and cohort plans.
- `scripts/rev7_course_qa_*.py`: dataset preparation/audit, E11 feature extraction, frozen RC-PSM replay, matched PyTorch quality, vLLM registry and paired analysis.
- `submerge/baselines/kivi.py`: KIVI-style asymmetric 2/4-bit KV quantization with BF16 recent state and packed-byte accounting; `reproduce_kivi_reference.py` checks public CPU tensors against the official MIT implementation.
- `results_rev7/course_qa_v1/` (outside the package): authoritative protocol, frozen data, remote logs and pilot outputs; no model weights, feature caches or third-party archives are bundled.
- `evidence/course_qa_optimization/`: selected development/vLLM/external comparisons, frozen calibration and protocols, the root offline-gate report, and actual local/remote pytest output. `submerge/tests/test_course_qa_evidence.py` checks the packaged numbers and negative results. `scripts/rev7_course_qa_figure.py` regenerates the corresponding figure from these JSON files. `paper_revision_verification.json` records the first revision; `paper_revision_round2_verification.json` records the historical second-review manuscript/supplement hashes, page counts and structural checks. `second_review_summary.json` is the second-review experiment and delivery index.
- `evidence/course_qa_optimization/multisource_*`: second-review 12-source synthetic source records, exhaustive candidate/exclusion manifest, D4/D5 paired records, per-source outcomes, frozen replay hashes, feature summary and audit. `reproduce_multisource_result.py` recomputes both source-cluster analyses; `scripts/rev7_course_qa_multisource.py` provides source construction, selection freezing and execution audit. The second-round response is `../../archives/SubMerge_review_history_20261219/SubMerge_PeerJ_SCI_response_round2.md`.
- `evidence/course_qa_optimization/auxiliary_*`: third-review exhaustive C2/C3 and C6/C8 selections, matched D4/D5 KIVI-2/KIVI-4, 60 control records, preserved driver failures and the auxiliary audit. `reproduce_auxiliary_result.py` recomputes all four paired analyses and rechecks the controls. `paper_revision_round3_verification.json` and `third_review_summary.json` record the historical r3 document and delivery checks; the response is `../../archives/SubMerge_review_history_20261220/SubMerge_PeerJ_SCI_response_round3.md`.
- `LICENSE`: MIT license for the included source code.

## Clean installation

Python 3.12 or newer is required. From the package root:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e .
```

The six core reproduction scripts use only the Python standard library. They recompute statistics from the released derived records; they do not rerun model inference.

```bash
.venv/bin/python reproduce_core_result.py
.venv/bin/python reproduce_a1_design_space.py
.venv/bin/python reproduce_threshold_transfer.py
.venv/bin/python reproduce_threshold_strata.py
.venv/bin/python reproduce_model_matrix.py
.venv/bin/python reproduce_theory_checks.py
```

Expected core result: 200 samples, FullKV mean QA-F1 0.370308, continuous-SVD mean QA-F1 0.238349, difference -0.131959, paired-bootstrap 95% CI [-0.177063, -0.089292], exact token match 0.435, and release mean difference -0.131959. The script exits with `core result reproduction: PASS`.

## Complete CPU test suite

Install the declared test dependencies after the editable package installation:

```bash
.venv/bin/python -m pip install -r requirements-test.txt
.venv/bin/python reproduce_accounting_examples.py
.venv/bin/python reproduce_risk_comparison.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider
python3 verify_package.py
sha256sum -c manifest.sha256
```

Second-review r2 verification, including CourseQA and packaged-evidence tests: **410 passed, 2 skipped**; the remote r2 package run recorded **411 passed, 1 skipped**. Historical r3 local/remote results are **414 passed, 2 skipped** and **415 passed, 1 skipped**, recorded in `pytest_round3_local.txt` and `pytest_round3_remote.txt`. Current r4 local/remote results are **438 passed, 3 skipped** and **440 passed, 1 skipped**, recorded in `evidence/hybrid_native_eviction/pytest_local.txt` and `pytest_remote.txt`. The previous revision's 404/405 logs remain preserved separately. Locally, one skip was the optional LongBench JSONL integration test because third-party data are not bundled; the other was the optional FAISS candidate-index test because `faiss-cpu` was unavailable in that environment. The CI dependency list installs `faiss-cpu`; actual CI counts must be read from the CI run rather than inferred.

The repository workflow `.github/workflows/replication.yml` covers editable installation, all six standard-library reproduction scripts, PyTorch accounting/serialization examples, the frozen NumPy/SciPy risk comparison, the complete CPU test suite, and manifest verification. GPU-only vLLM integration and inference experiments are not represented by the CPU test result. Use `REMOTE_TESTING.md` for those tests and record their actual outputs separately.

Do not commit `.venv/`, `__pycache__/`, `.pytest_cache/`, or other test side effects. Regenerate `manifest.sha256` after any intentional package change and verify it from a clean extraction.

The SCI review environment separately recorded 399 passed, 2 skipped and 5 failed tests. Those five failures were `ThreadingHTTPServer` socket-permission errors in that sandbox, not algorithm assertions. The test helper now converts only that specific socket-creation `PermissionError` into an explicit pytest skip; the original report remains disclosed, and all other exceptions still fail. The current local and remote outputs are separate runs stored in `evidence/course_qa_optimization/pytest_round2_local.txt` and `pytest_round2_remote.txt`; the earlier `pytest_local.txt` and `pytest_remote.txt` remain unchanged. Each environment should use its own recorded counts. Run `python3 verify_package.py` for the curated-package gate rather than interpreting the full-workspace `rev7_offline_gate.py` as a package-only result.

The working revision uses source base commit `e0d4eeb73d2291ac281b53a71a60539184a6e6f9` plus the current manifest. No new immutable tag or DOI is claimed for this working tree; the authors must create the publication-matched immutable release before final publication.

## Optional official KIVI CPU tensor reference

The optional comparison requires a local checkout of the official MIT-licensed KIVI repository at commit `876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6`:

```bash
python3 reproduce_kivi_reference.py \
  --reference_repo /path/to/KIVI \
  --out /tmp/submerge_kivi_reference.json
```

The script verifies the commit and compares small CPU tensors. The saved comparison is `evidence/course_qa_optimization/kivi_reference.json`. This is not an official Qwen3.5/CUDA-kernel equivalence or performance test.

## CourseQA experimental track

The CourseQA track evaluates `SubMerge − independent SVD` on course/document-held-out requests, with task quality, seven-component logical bytes and physical/serving measurements reported separately. A formal run requires at least four internal courses plus an external source, two distinct teacher/TA approvals per question, and frozen calibration thresholds before test inference. Draft or synthetic data cannot pass the formal gate.

Typical commands from this package root are:

```bash
python3 scripts/rev7_course_qa_prepare.py \
  --source_dir /path/to/courseqa_source --model /path/to/qwen35-4b-bf16-text \
  --out_dir results_rev7/course_qa_v1/dataset --context_policy shared_document --formal
python3 scripts/rev7_course_qa_audit.py \
  --dataset results_rev7/course_qa_v1/dataset --model /path/to/qwen35-4b-bf16-text \
  --out results_rev7/course_qa_v1/dataset_audit.json
```

`question_centered` is the default context policy. `shared_document` uses one evidence-covering window per document and length for the shared-material scenario; the audit requires aligned prefix/lead contexts and distinct full prompts. It does not waive source isolation, human review, calibration or test guards.

`rev7_course_qa_features.py` extracts E11 pair features or cohort moments, `rev7_course_qa_plan.py` freezes RC-PSM masks, and `rev7_course_qa_quality.py` runs FullKV, independent SVD, frozen-plan SubMerge, forced-merge reference, KIVI-2 and KIVI-4 with matched prompts and greedy decoding. `rev7_course_qa_analyze.py` aligns request IDs and computes source-cluster bootstrap intervals. `rev7_course_qa_vllm_workload.py` creates a vLLM registry carrying the frozen plan and per-layer masks. See `REMOTE_TESTING.md` for the serial GPU protocol.

The current remote pilot is explicitly non-formal. It includes exact-length synthetic smoke, public TQA non-diagram QA and short-context vLLM native/independent/cohort runs. Its outputs are under `results_rev7/course_qa_v1/`; the draft status, small sample sizes, fallback behavior and failed long-context vLLM configurations are retained rather than converted into performance claims. The TQA registry lists CC BY-SA, whereas the bundled README states CC BY-NC 3.0; this discrepancy remains unresolved and current use follows the stricter non-commercial terms. `evidence/course_qa_optimization/tqa_license_audit.json` records both sources, the exact bundled excerpt, archive/member hashes and the historical label correction; no third-party source archive is redistributed.

The shared-document follow-up measured 4.976% logical-byte savings over independent SVD on eight synthetic development questions with unchanged QA-F1 and exact outputs. A matched vLLM development pair recorded 5.111% savings, but lower throughput and retained dense references. Two successive sets of new TQA lessons did not establish external savings (0.246% with an interval crossing zero, then 0% after calibration-only adjustment). These draft results are bounded by `optimization_v1/` and `optimization_v2/`; they do not support natural-course, physical-memory or production claims.

For the second review, a pre-specified family of 12 deterministic synthetic-template documents from one generator contains 48 questions. D4 exhaustively evaluates all 24 eligible disjoint C1 prefix/prefix pairs with identical shared contexts at the 2,048-token target (2,020–2,024 actual chat tokens) and measures **3.074871%** logical-byte savings over independent SVD (within-generator 95% percentile bootstrap interval **[2.698120%, 3.532848%]**), with 74/192 merged member layers. D5 is same-request group-size sensitivity using all 12 four-request cohorts and measures **5.562248%** (95% PBI **[4.980975%, 6.101668%]**), with 134/288 merged member layers. Both designs have SubMerge-minus-SVD QA-F1 = 0 and 48/48 exact token agreement. The original two-template interval is exploratory only. These PBIs are not population confidence intervals and do not cover generator selection, natural sources, course distributions or human answer correctness.

Recompute both analyses and regenerate the revised figure from packaged evidence:

```bash
python3 reproduce_multisource_result.py
python3 scripts/rev7_course_qa_figure.py \
  --audit evidence/course_qa_optimization/multisource_audit.json \
  --out /tmp/fig_shared_material_r2.png
python3 verify_package.py
```

For the third review, auxiliary C2 lead pairs all fall back with zero saving, whereas C3 shift pairs save **3.075106%** (within-generator 95% PBI **[2.824916%, 3.407988%]**). All 24 actual C6 cross-tenant members policy-reject without merging, and all 12 C8 unrelated-document records fall back. Matched KIVI-2/KIVI-4 on both D4 and D5 use **621,293,568 / 1,015,173,120 B** and score **0.817843 / 0.845604**. Both use fewer logical bytes than SubMerge; KIVI-4 also scores above SubMerge = 0.819444. These are same-generator controls and do not support general method superiority.

Run `python3 reproduce_auxiliary_result.py` to recompute all four paired analyses and recheck the 60 control observations. The selection, four comparisons, controls, initial driver failure and corrected remote log are in `evidence/course_qa_optimization/auxiliary_*`. The r3 figure command adds `--terminology review3` and uses `fig_shared_material_r3.png` as its output. The historical r3 point-by-point response is `../../archives/SubMerge_review_history_20261220/SubMerge_PeerJ_SCI_response_round3.md`; the historical r4 summary is `../../archives/SubMerge_review_history_20261220/SubMerge_PeerJ_SCI_response_round4.md`; the historical r5 response is `../../archives/SubMerge_review_history_20261220/SubMerge_PeerJ_SCI_response_round5.md`; the current r6 response is `../SubMerge_PeerJ_SCI_response_round6.md`.

## Prefix-first hybrid prototype (r4)

The current manuscript adds exact native-prefix reuse, SubMerge recovery after controlled native-prefix eviction, and a persistent BGE/FAISS candidate index. Six disjoint two-document micro-batches cover all 12 deterministic synthetic-template documents. All six fuzzy cohorts merged, totaling 23 member layers. Across 18 measured requests, hybrid logical bytes were 861,032,256 versus 1,312,555,008 for prefix-only (34.400292% lower); versus native prefix reuse plus independent fuzzy SVD, the additional reduction was 2.296516%. All six prefix outputs matched native token IDs, and all 12 fuzzy outputs matched SubMerge-only. The canonicalized context-only index recovered all six target members at top-1, with 0.458 ms median candidate-query latency excluding BGE encoding. The original context/question max-pooling baseline recovered 4/6 at top-8 and is preserved.

This is a controlled cache-eviction, same-generator logical-representation result. Dense references remain allocated, and the observed hybrid/prefix request-throughput ratio was 0.568635. There is no claim of physical-memory release, natural-course generalization, human answer correctness or production speedup. The ANN measurements use a separate coordinator; active vLLM serving consumes the frozen policy-screened registry.

```bash
python3 reproduce_hybrid_result.py
python3 verify_package.py
```

The entry point is `evidence/hybrid_native_eviction/full/index.json`. It links the frozen protocol, all six raw micro-batches, actual output IDs, prefix events, reset acknowledgements, per-layer state, both retrieval baselines and the final canonicalized context-only index. Model weights and feature caches are not bundled. `scripts/rev7_hybrid_micro_remote.sh` reruns the GPU protocol on the remote host; `scripts/rev7_hybrid_evidence.py` packages the audited outputs; `scripts/rev7_hybrid_delivery_audit.py` checks the r4 manuscript and SI.

## Review4 closure and the r6 memory-only supplement

The r5 revision narrows the claim to logical KV accounting on controlled synthetic shared-document workloads. It adds a direct no-cache FullKV arm, a real all-independent fuzzy SVD arm and matched PyTorch KIVI-2/4 on the same 12 fuzzy requests. Native-prefix and direct FullKV token IDs agree for all 18 requests; independent-SVD/SubMerge fuzzy paths have 0/12 exact FullKV matches. KIVI uses fewer prefill-state bytes than hybrid, so no quantization superiority is claimed. `evidence/review4_closure/quality_comparison.json` reports every request, exact raw-token agreement, normalized token-F1, raw token-ID F1 and synthetic reference-answer diagnostics. No human review was performed.

All 48 fuzzy member-layer decisions are exported with similarity, projection residual, thresholds, mask, rejection reasons and actual bytes. Twenty-three admitted layers have positive actual byte gains; 25 fall below tau_s. The 412-pair calibration set has no document/pair ID overlap with the 12 templates. The formal 400-safe/400-unsafe gate failed, with McNemar p = 0.383310. RC-PSM is therefore described as frozen policy screening, not safety certification.

Canonical context-only retrieval is a closed-set check. Fresh BGE encoding exactly matched the cached float32 vectors; all 24 candidate sequences matched the original run. Embedding-plus-prepare latency was 95.903 ms median and 111.553 ms p95. In the document-exclusion control, each of 12 fuzzy queries returned eight coarse candidates and none survived scope/frozen-mask eligibility. This is a filtering control, not an open-set recall estimate. `retrieval/retrieval_vectors.json` exports exact float32 vectors without bundling model weights or feature caches.

The read-only FP8-to-BF16 audit verifies 426 text tensors, 207 quantized source tensors and eight deterministic exact tensor samples. It records source-index SHA-256 `f74a64a9134444c5157d7ef6a796081b830ac6aa35f533643f692714bc66dc8b` and converted-model SHA-256 `d5f8567001452f9cf403ea6249f2104658154d37109fec5823a30a5f7e4a774c`. No separate official BF16 checkpoint comparison or matched cross-architecture claim is available.

The original two-document repeat stopped at 65/90 processes after hybrid reached 14,354 MiB. The separately frozen single-document component protocol stopped at 77/180 processes after SubMerge-only reached 14,354 MiB. Only two sliced rounds are complete; Table 8 reports their diagnostic mean, sample standard deviation and request-level percentiles, without a five-round interval or SLO claim. The original trigger-label error is preserved and corrected by `sliced_protocol_correction.json`, using the actual hybrid summary hash. `runtime_partial_comparison.json` includes the actual SubMerge-only failure hash. The partial reproduction status is `review4_closure_reproduction_partial_memory_blocked`; this is not a completed serving evaluation.

The r6 memory-only supplement applies 2 GiB of vLLM model-weight CPU offload to all arms. Every server reports UVAOffloader and 2.04 GiB offloaded. Repeating the original two-document hybrid warning arm gives **14,208 MiB** instead of 14,354 MiB, with 3/3 original-path token matches and unchanged merged layers and prefix/reset behavior. The corresponding sliced SubMerge-only fuzzy component gives **14,258 MiB**. An aborted five-round offload attempt retains 30 logged processes with 45/45 original-path token matches and a maximum of **14,280 MiB**; its timing is excluded and the full protocol remains incomplete. One shutdown-time summary without an execution event is also excluded. Raw evidence and corrections are in `evidence/review4_cpu_offload/`. The r6 delivery audit separately records eight fully addressed mandatory review items, partially addressed runtime repetition, and acceptance of the current working set without claiming a new immutable release or DOI.

The reader-focused r6 revision condenses the manuscript around the current hybrid result, adds a four-step routing roadmap and formal logical-byte definition, and moves historical protocol detail into the existing supplementary sections. The final main document has 27 pages, a 257-word abstract, 8,947 main-body words (9,686 including table cells), 50 cited references and 315 mathematical objects after the Fig. 3 correction; the 16-page SI has none. Run `python3 scripts/rev7_reader_revision_audit.py` to check these constraints and citation coverage. No experimental value or runtime-completion status changed.

For the figure-checked revision, `scripts/rev7_e22_figure.py` rebuilds Fig. 2 from `evidence/e22/compare_{original,pair1,pair2}.json`; `fig2_layout_audit.json` records zero title/legend/bar intersections. Fig. 5 was regenerated with `rev7_course_qa_figure.py --terminology review3` using shorter, separated x-axis labels. `evidence/review4_cpu_offload/figure_visual_audit.json` records the manual review of all seven figures, and the reader audit checks the embedded PNG hashes against the released sources. The three-pair Fig. 2 caption uses overall projection = 0.248 and 50%-recomputation copying = 0.349.

Run `python3 reproduce_review4_result.py` to recompute the original review-4 evidence and partial runtime status, then `python3 scripts/rev7_review4_cpu_offload_delivery_audit.py` to recompute the r6 memory-only controls and document checks. The package-level `verify_package.py` checks required files, hashes and structured records, not production readiness. Current figure-checked r6 full tests are **465 passed, 3 skipped locally** and **467 passed, 1 skipped remotely**, recorded in `evidence/review4_cpu_offload/pytest_local.txt` and `pytest_remote.txt`; r5 logs remain in `evidence/review4_closure/`. The r4 reviewer sandbox's 433 passed, 8 skipped is a separate environment. The failed schedule-guard logs are retained alongside the corrected runs. No new immutable release, DOI, physical-memory saving or production-performance claim is made.

## Third-party inputs and exclusions

- LongBench: https://github.com/THUDM/LongBench
- RULER: https://github.com/NVIDIA/RULER
- WikiText-2: https://huggingface.co/datasets/Salesforce/wikitext
- Qwen weights: obtain from the upstream Qwen repositories cited in the manuscript.

No third-party dataset files, model weights, environment secrets, caches, or large transient result directories are included. `evidence/input_provenance.json` records verified licenses and every available source revision, content hash, access date, and modification. A null revision/date means the historical experiment did not record it; it is not an inferred value. LongBench is MIT; RULER is Apache-2.0; Qwen3.5-2B/4B and Qwen2.5-1.5B are Apache-2.0; Qwen2.5-3B uses the qwen-research license. The WikiText card's YAML and prose license versions differ and are both disclosed in the provenance record. Consult each upstream source before reuse. Fixed-seed workload construction and experimental protocol details are listed in the manuscript and supplementary information.

Full GPU experiments require the versions in `environment.json`, an NVIDIA RTX 5080-class GPU, separately obtained model weights, and sufficient storage for the selected models and generated outputs. Measured local snapshot sizes are 9.34 GB for Qwen3.5-4B and 4.57 GB for Qwen3.5-2B; the two Qwen2.5-3B weight files total 6.17 GB. The WikiText-2 raw configuration's upstream dataset-info download size is 7,747,362 bytes. A single measured end-to-end runtime for the complete multi-model suite is unavailable; use `REMOTE_TESTING.md` to record runtime and disk usage for the selected protocol. The released CPU evidence checks verify published aggregates and confidence intervals; they do not establish physical-memory or serving performance and do not rerun inference.

## Authors and contributions

- Xingyan Long: Formal Analysis (theoretical research).
- Dan Chen: Investigation (experimental design and execution), corresponding author, chendan@lzpu.edu.cn.

Author affiliations and declarations are given in the manuscript. ORCID identifiers are not listed.
