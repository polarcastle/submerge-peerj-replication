# SubMerge prefix-first policy-screened KV sharing replication package

This package reproduces the evidence used by `SubMerge_PeerJ_Aligned_Classroom_MultiTopic_Final.docx` (located at the repository root on GitHub, or one directory above this package at `../SubMerge_PeerJ_Aligned_Classroom_MultiTopic_Final.docx` in the research workspace). It preserves the original method: prefix-first coordination, single-request pre-RoPE SVD, frozen RC-PSM layer-wise Key-subspace sharing, complete logical-byte accounting, VDC state and fallback. CPU/SSD, FP8 and Qwen3.5 NIXL PD records evaluate the experimental serving environment. The aligned PD extension includes actual independent-latent and packed-cohort transfer, a same-transport sharing control, reduced-pool feasibility and a replicated held-out merge-quality failure.

## Offline verification

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider
python3 reproduce_pd_result.py
python3 reproduce_aligned_pd_result.py
python3 reproduce_submerge_next_result.py
python3 reproduce_submerge_next_holdout.py
python3 verify_package.py
```

`reproduce_pd_result.py` reads preserved records and does not load a model. It recomputes the D4/D5 document-cluster bootstrap intervals from 48 paired outputs, matched KIVI totals, the frozen 1,233-pair RC-PSM boundary, the three-pair/36-case projection ablation, six native-eviction hybrid micro-batches, every repeated native/PD mean and sample SD, output tokens, eight compatibility-routing controls and seven answer-quality scores. `reproduce_multisource_result.py`, `reproduce_hybrid_result.py` and `reproduce_risk_comparison.py` expose the primary SubMerge, hybrid and RC-PSM audits separately.

`reproduce_aligned_pd_result.py` reads `evidence/pd_aligned/` and recomputes actual payload reductions, partial-prefix hits, same-transport cohort sharing, 224-MiB reserved-pool feasibility and the three-run frozen-validation failure. It checks NIXL plus control-byte accounting, output stability and dense-reference release without loading a model. The frozen validation remains a negative result; the reproduction gate verifies its evidence integrity, not a quality pass.

`reproduce_submerge_next_result.py` reads `evidence/submerge_next/` and independently recomputes the final exact-alignment PD comparison, including row-map accounting, payload savings, native/independent token agreements and timing fields. It also validates three additional process pairs per final independent/aligned-allocated arm and the retrospective 24-pair summary. The final native-quality gate fails in every arm; the reproduction pass certifies stable evidence and no additional change relative to independent SVD.

`reproduce_submerge_next_holdout.py` reads `evidence/submerge_next_holdout/` and recomputes the six-case native-quality, application-payload, mapping-hash and timing audits from raw per-request records. It reconciles admitted-layer, fallback and total online member bytes against per-layer records and run-state totals, separately compares offline planned budgets with actual online admitted bytes, and verifies that every allocated protocol's complete eta map, admitted submap and plan hash match the frozen plan. Intervals use 10,000 cluster resamples with seed 20261224 and linear-interpolated 2.5th/97.5th percentiles, explicitly as exploratory six-case summaries. The six document clusters are the prompt-level inference unit; process repetition does not increase sample size. The quality safeguard is not validated: five of six allocated pairs pass the 0.90 diagnostic gate, B-tree remains 7/8 in every arm, and the earlier shifted pair fails in every arm. Only one of six online allocated pairs remains within its offline admitted-layer planning value. The reproduction pass preserves these negative results and supports record-level audit reproduction, not full regeneration from excluded tensors.

## Primary measured results

- D4 24 two-request cohorts within 12 document clusters: FullKV/independent SVD/SubMerge logical bytes are 3,181,510,656/1,568,071,680/1,519,855,504. Sharing saves 3.07% over independent SVD, with document-cluster 95% interval 2.70–3.53%.
- D5 four-request cohorts: SubMerge uses 1,480,851,652 bytes and saves 5.56% over independent SVD (4.98–6.10%). Both designs match independent SVD for 48/48 output token sequences.
- Shared-basis projection has mean attention-output error 0.248 versus 2.097 for direct copying and wins 36/36 cases.
- Prefix-first hybrid execution after controlled eviction uses 861,032,256 logical bytes versus 1,312,555,008 for prefix-only and 881,270,784 for native prefix plus independent fuzzy SVD. Dense validation references remain allocated.
- Matched KIVI-2/4 controls use 621,293,568/1,015,173,120 logical bytes with QA F1=0.8178/0.8456; both use fewer bytes than SubMerge. The frozen RC-PSM test has 1,233 pairs (298 safe/935 unsafe), McNemar p=0.383310 against the rev6 rule and a failed formal safety gate.
- Actual independent-SVD PD payload is 82,454,011 B: 23.75% below native BF16 and 5.40% below native FP8. Ten rounds have exact eight-layer latent transfer, no consumer prefill or dense references, and native-reference outputs.
- Packed independent/cohort pairs use 101,540,985/98,964,122 B under the same HTTP+GDN-only transport. Sharing saves 2,576,863 B (2.54%) across ten rounds per arm.
- Partial native-prefix PD uses 70,385,664 B after 1,152 local hits per side, 34.91% below BF16 cold. It is not a zero-transfer full hit.
- The compressed arm completes ten rounds at 224 MiB per engine, 12.5% below the native 256-MiB reservation; native 224 MiB fails before inference. This is reserved-pool feasibility only.
- On held-out prompts, the frozen merged member has 5/8 token agreement in all three runs, while independent controls match both native outputs in all three. This merge-induced drift fails the quality gate and remains visible in `validation_negative_audit.json`.
- On the final shifted cache-hierarchy pair, exact alignment plus fixed-budget allocation reduces aggregate Key error from 0.53772 (unaligned longest) to 0.29537 and actual packed PD payload from 117,298,894 to 114,622,084 B (2.28%). Consumers avoid model prefill and dense references. All merged outputs match independent SVD, but every arm has native agreement 1.00/0.25 and fails the 0.90 gate; three additional process pairs replicate the payload and failure exactly. Repeated mean TPOT increases from 54.49 to 56.66 ms.
- The six new held-out topics are a controlled mechanism and negative-result study at ranks 160/224, not a population-level quality evaluation. Pair-pass counts are 4/6, 4/6 and 5/6. Allocation repairs the observed backpropagation and fixed-rate RAID failures, while B-tree remains 7/8 in every arm. Total aligned-sharing versus independent payload decreases from 755,180,973 to 745,955,031 B (1.2217%), with six-cluster interval 0.9094%–1.5486%. Separately, allocated versus fixed online member bytes decrease by 0.1230%, with an interval crossing zero. Actual fixed/allocated admitted-layer member bytes are 32,705,384/32,445,640 B, fallback bytes are 178,415,616 B in both arms, and totals are 211,121,000/210,861,256 B. The allocator increment is inconclusive. Its captured-state budget is an offline plan, not an online hard cap; only one of six online allocated pairs remains within that offline value. Mean TPOT increases from 53.07 to 54.82 ms.

## Serving-control entry points

Run from this directory on the prepared remote host. Use a new output directory for every run.

```bash
# Native prefix and FP8 capability protocol
.venv-vllm/bin/python scripts/rev7_classroom_kv_smoke.py --protocol <protocol.json> --out_dir <new-output>

# Ten independent native processes per selected arm
.venv-vllm/bin/python scripts/rev7_classroom_repeat.py --protocol <protocol.json> --out_dir <new-output> --rounds 10 --arms <comma-separated-arm-ids>

# Qwen3.5 NIXL P/D protocol; this protocol explicitly permits two concurrent engines
.venv-vllm/bin/python scripts/rev7_pd_nixl_smoke.py --protocol <protocol.json> --out_dir <new-output>

# Ten independent P/D process pairs, followed by aggregate distributions
.venv-vllm/bin/python scripts/rev7_pd_nixl_repeat.py --protocol <protocol.json> --out_dir <new-output> --rounds 10

# Score an executed seven-question ClassroomQA trace
.venv-vllm/bin/python scripts/rev7_classroom_quality.py --root <trace-output> --arm trace_prefix --out <new-quality.json>
```

The packaged JSON contains remote absolute paths for the original host. Adjust them only in a newly frozen protocol when reproducing on another host. Do not overwrite preserved evidence.

## Scope

The evidence uses controlled synthetic requests and draft classroom materials. The original fuzzy quality path performs full prefill and retains dense validation references; the new PD paths release dense references but still do not provide a dynamically resizing physical allocator. Actual PD payload and reserved-pool feasibility are reported separately. Qwen2.5 LMCache records are compatibility diagnostics and are excluded from the Qwen3.5 main results. The temporary disk and GDS paths do not provide cache-server-restart persistence. Author metadata and public archival links require author completion.
