---
title: "SubMerge: Alignment-Aware Low-Rank KV Compression and Cross-Request Sharing in Controlled PD Serving"
---

**Authors:** [To be completed by the authors]

**Affiliations, email addresses, ORCID and CRediT roles:** [To be completed by the authors]

# Abstract

SubMerge combines native exact-prefix reuse, pre-RoPE Key/Value singular value decomposition (SVD), and policy-screened cross-request Key-subspace sharing. We evaluate exact token-row alignment, mandatory independent residuals for unmatched rows, and an admitted-layer capture-plan allocator as a representation and transport mechanism, not as a validated quality-safe admission policy. In the six-case controlled mechanism study, the primary quality finding is negative: B-tree retained only 7/8 native tokens in every arm, and an earlier shifted pair failed the 0.90 gate in every arm. Backpropagation and RAID provide positive case-level changes, but they do not make the screen dependable. For aligned sharing versus independent SVD under the same transport, actual application payload decreased from 755.181 to 745.955 MB (1.2217%; exploratory six-cluster percentile-bootstrap interval 0.9094%–1.5486%). The allocator's incremental effect over fixed-rate sharing is inconclusive: online member bytes changed by 0.1230%, with an interval crossing zero, and its budget is an offline captured-state plan rather than an online hard cap. All consumers avoided model prefill and dense references; mean time per output token increased from 53.07 to 54.82 ms. Earlier controls retain 50.71% logical compression, 3.07%/5.56% incremental logical sharing and reduced-pool feasibility. The supported claims are controlled reconstruction and application-payload measurements with explicit quality failures; natural-classroom effectiveness, comparative superiority and production speedups remain unevaluated.

**Keywords:** KV cache compression; exact token alignment; singular value decomposition; principal subspaces; budgeted correction; prefill–decode disaggregation

# 1. Introduction

Large language model (LLM) inference retains Key/Value (KV) state that grows with sequence length and concurrency (Vaswani et al. 2017; Kwon et al. 2023). Classroom-inspired shared-document serving makes two forms of redundancy visible. A single long lecture produces redundant feature dimensions within each request, while different questions over related course material produce redundant subspaces across requests. Exact-prefix caching captures only token-identical prefixes; low-rank compression alone does not remove duplication between requests.

SubMerge has two algorithmic levels. Per-request SVD compresses each request's Key/Value activations; cross-request sharing then removes some duplication between their Key subspaces. A compatible resident exact prefix takes priority and bypasses both approximations. After a miss or controlled eviction, the coordinator independently compresses the request and uses embedding retrieval only to nominate sharing candidates (Chen et al. 2024; Johnson et al. 2019). Principal angles and projection residuals drive a frozen layer-wise screen, followed by positive-gain accounting. An admitted cohort stores a shared Key basis and master representation, member-specific coefficient corrections and residual rows. Value latents and bases remain request-private; rejected layers retain independent SVD, and incompatible requests use FullKV.

Compatibility-scoped routing, a complete logical-byte ledger and versioned cohort state record basis versions, member references, layer masks and deferred release. These audit mechanisms prevent an active member from silently changing basis in the design, but the current frozen-registry replay does not validate a production lifecycle.

We evaluate the method with native, tiered and prefill–decode (PD) disaggregated serving controls. PD, FP8 and CPU/SSD restoration define the experimental deployment environment and its ownership, transfer and storage costs; they do not create the SVD representation or the cross-request gain. Native prefix hits avoid repeated prefill for token-identical material, whereas fuzzy SubMerge members still compute request-specific Keys through full prefill. The aligned PD implementation covers independent low-rank pages and packed master/member state with explicit row maps, actual NIXL bytes and control-channel bytes. New shifted-document controls separate three outcomes that are easily conflated: reconstruction improvement over an unaligned merge, output agreement with independent SVD, and output agreement with native FullKV.

This paper evaluates four integrated components and their controlled evidence:

1. **Prefix-first coordination:** native exact-prefix reuse takes precedence, while compatibility-scoped compressed candidates remain available after eviction; failed compatibility or admission checks fall back to independent SVD or FullKV.
2. **Single-request SVD compression:** a pre-RoPE, per-head Key/Value latent representation with explicit basis amortization, uniform layer-wise ranks and request-private Value bases.
3. **An alignment-aware sharing implementation:** exact token-sequence matching maps member rows to master rows before shared-right-singular-basis correction; unmatched rows retain independent reconstructions. A greedy allocator distributes admitted-layer correction capacity within a captured-state planning budget, with a fixed-error fallback. This is a design and audit implementation, not a claim to invent alignment, selective repair, low-rank compression or greedy allocation. Its incremental benefit over fixed-rate sharing remains inconclusive. The layer screen, positive-gain accounting and versioned cohort bookkeeping are controls, not validated quality safeguards.
4. **Controlled deployment evaluation:** the method is examined alongside native prefix, CPU/SSD restoration, FP8 and Qwen3.5 NIXL PD controls. Six newly authored course topics form a small mechanism and negative-result study separating alignment error, independent-SVD quality loss, merge-induced drift, actual application payload and consumer-side prefill elimination. Logical bytes, application payload, TTFT, capacity and process memory remain separate. The absence of matched third-party non-prefix reuse baselines is a principal limitation.

# 2. Related work

## 2.1 Low-rank KV compression

Palu compresses KV projection weights with low-rank decomposition (Chang et al. 2025), and Eigen Attention performs attention in a learned low-rank space (Saxena et al. 2024). These methods motivate hidden-dimension compression within a request. SubMerge instead compresses measured pre-RoPE activation matrices and uses their right singular subspaces as the unit of cross-request sharing. Its design-space result favors uniform layer-wise allocation and request-private Value bases for the evaluated Qwen3.5 configuration.

## 2.2 Prefix and non-prefix cross-request reuse

PagedAttention provides block-level KV memory management (Kwon et al. 2023), while RadixAttention reuses token-identical prefixes (Zheng et al. 2024). These exact paths preserve the original computation but lose reuse when an early token changes. Prompt modules and non-prefix caches extend reuse to fixed blocks, but independently computed blocks also require position and cross-block attention repair.

The closest methods differ at the level of concrete operations:

- **RadixAttention:** the reuse object is a token-identical continuous prefix; positions are unchanged, no composition repair or training is needed, and prefill is avoided only for the resident matching prefix. A cold prefix still requires prefill (Zheng et al. 2024).
- **CacheBlend:** the objects are identical precomputed non-prefix chunks; positions are reassigned after concatenation, high-deviation tokens are selectively recomputed without training, and initial chunk encoding remains necessary (Yao et al. 2025).
- **EPIC/LegoLink:** the objects are independently encoded position-independent chunks; position handling is explicit and static boundary tokens are recomputed to mitigate attention sinks, without training but after initial chunk encoding (Hu et al. 2025).
- **KVLink:** the objects are independently encoded documents; positions are adjusted and trainable link tokens restore cross-document attention. It therefore requires additional training as well as initial document encoding (Yang et al. 2025).
- **SemShareKV:** the objects are token segments in semantically similar but lexically different prompts; embedding-LSH supplies fuzzy matches, with position adjustment and selective recomputation rather than training (Zhao and Mastorakis 2025).
- **SubMerge:** the reuse object is a request-level right-singular Key subspace; a monotonic exact token-row map aligns coefficients, matched rows receive low-rank coefficient corrections, unmatched rows retain independent residuals, and rejected layers retain independent SVD. It is training-free, but every fuzzy member still undergoes full producer prefill. The map determines correspondence, not semantic equivalence.

Exact sequence alignment, selective repair, low-rank compression and greedy allocation are established operations when considered separately. We therefore present their composition—monotonic exact row mapping into a shared right-singular Key basis, mandatory independent residuals for unmatched rows, and policy-gated admitted-layer correction allocation—as a design hypothesis and auditable implementation. No matched CacheBlend, EPIC, KVLink or SemShareKV implementation was evaluated on the same prompts and hardware, so this operation-level distinction does not establish comparative superiority or a validated novelty advance. Native prefix reuse remains the first-choice exact path because it avoids prefill directly; exact alignment is not a semantic-quality guarantee.

## 2.3 Tiered KV storage and quantization

FlexGen demonstrates model-state offload under limited GPU memory (Sheng et al. 2023), CacheGen compresses and streams KV state for context loading (Liu Y et al. 2024), and InfiniGen manages KV across memory tiers (Lee et al. 2024). LMCache provides CPU, disk and multi-process cache services (LMCache 2026). KIVI and KVQuant reduce KV precision (Liu Z et al. 2024; Hooper et al. 2024). These techniques are orthogonal controls in our evaluation. Offload replicas are counted as storage, and FP8 capacity effects are measured rather than inferred from a theoretical two-fold ratio.

## 2.4 Prefill–decode disaggregation and hybrid models

Splitwise, DistServe and Mooncake study phase separation, placement and KV-centric transfer (Patel et al. 2024; Zhong et al. 2024; Qin et al. 2026). PD provides a deployment boundary for compressed or reused state, but does not itself create a low-rank representation or cross-request sharing. Qwen3.5 combines full-attention layers with Gated DeltaNet layers (Qwen Team 2026; Yang et al. 2025), so our PD experiments explicitly audit both GDN state and attention KV transfer. They are compatibility evidence for the serving substrate, not a new PD scheduler.

# 3. SubMerge method

## 3.1 Prefix-first request layout and compatibility domain

Each classroom-inspired request contains a fixed system instruction, lecture material and a question suffix. The compatibility key includes model revision, tokenizer and chat-template hashes, tenant, course or system scope, RoPE configuration, KV dtype and compression configuration. Reuse is permitted only inside the same domain. This rule applies to native prefix blocks, compressed bases and transferred PD state.

The routing hierarchy is part of the method rather than a deployment afterthought: (1) serve a compatible resident exact prefix natively; (2) after a miss, construct an independent compressed representation; (3) retrieve prior compressed candidates and apply the frozen layer-wise policy; (4) share only admitted Key subspaces, retain private Values and corrections, and fall back layer by layer when admission fails. An evicted exact prefix may be restored from an external tier before fuzzy processing. This ordering preserves exact prefill reuse and keeps semantic retrieval subordinate to compatibility and policy checks.

For a prompt of $N$ tokens and $H$ verified native-prefix hits, the measured hit fraction and remaining prefill work are

$$R_{\mathrm{hit}} = \frac{H}{N}, \qquad N_{\mathrm{compute}} = N - H.$$

This prefill equation applies to exact native-prefix hits. A fuzzy SubMerge candidate does not set $N_{\mathrm{compute}}$ to zero because its member Keys are still obtained by prefill.

## 3.2 Single-request SVD compression

For layer $\ell$ and KV head $h$, let $K_{\ell,h},V_{\ell,h}\in\mathbb{R}^{T\times d}$ be pre-RoPE activations. Rank-$r_K$ and rank-$r_V$ truncated SVD give orthonormal right bases $U^K_{\ell,h}\in\mathbb{R}^{d\times r_K}$ and $U^V_{\ell,h}\in\mathbb{R}^{d\times r_V}$. The stored latent states are

$$Z^K_{\ell,h}=K_{\ell,h}U^K_{\ell,h},\qquad Z^V_{\ell,h}=V_{\ell,h}U^V_{\ell,h},$$

The reconstructions are

$$\widetilde{K}=Z^{K}{(U^{K})}^{\top},\qquad \widetilde{V}=Z^{V}{(U^{V})}^{\top}.$$

SVD and eigendecomposition are performed in FP32; stored latents use the configured cache precision. RoPE is applied only after Key reconstruction, preventing the rotary transform from changing the basis being shared.

For $H_{\mathrm{kv}}$ heads and $b$ bytes per stored element, independent SVD logical bytes per layer are

$$B_{\mathrm{SVD}}=H_{\mathrm{kv}}(T+d)(r_K+r_V)b,$$

compared with $B_{\mathrm{FullKV}}=2H_{\mathrm{kv}}Tdb$. The $(T+d)$ term includes both token latents and their amortized bases. We report actual per-request ranks and state bytes rather than applying an asymptotic ratio that omits bases.

## 3.3 Exact row alignment before RC-PSM sharing

BGE embeddings and FAISS retrieve candidate requests; they do not certify merging. For two rank-$r$ Key bases $U_a,U_b$, principal-subspace similarity is

$$s(U_a,U_b)=\frac{\lVert U_a^\top U_b\rVert_F^2}{r}.$$

The score compares feature subspaces without comparing token positions, but the subsequent coefficient correction requires an explicit row correspondence. The original positional-prefix rule fails when different-length student profiles shift an otherwise identical course document. At the actual call boundary, each prompt is normalized by `tokenizer.apply_chat_template([{"role":"user","content":prompt}], add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=True)`; its `input_ids` are converted to a flat Python integer list. We then use Python `difflib.SequenceMatcher` with `autojunk=False`. Its dynamic program selects a longest common contiguous block; ties choose the earliest master start, followed by the earliest member start. It recursively matches the left and right regions and merges adjacent equal blocks. The resulting member-to-master map is

$$a_j\in\{0,\ldots,T_a-1\}\cup\{-1\},\qquad a_j=i\ \text{only if }x^a_i=x^b_j,$$

where $j$ indexes a member row and $-1$ denotes no matched block. Matched master indices are strictly increasing, so the map is monotonic and one-to-one. For example, master `[42,7,7,7,99]` and member `[5,7,7,7,88]` produce `[-1,1,2,3,-1]`. A two-sided repeated-block test fixes the tie behavior: master `[1,2,8,1,2]` and member `[1,2,7,1,2]` produce `[0,1,-1,3,4]`, selecting the first `[1,2]` block and then recursing into the right region. This exact expectation is included in the package tests.

The mapping hash is SHA-256 over `json.dumps(mapping, separators=(",", ":"))` encoded as UTF-8; the packed per-layer row map uses int32 values. For matched rows, the aligned master coefficient is $C_j^a=C_{a_j}^a$; for unmatched rows it is zero. The member is projected into the master Key basis, and a second SVD encodes coefficient differences only at matched positions. Every unmatched member row receives a mandatory correction to its independent-SVD reconstruction. The map costs $4T_b$ bytes per layer and is included in the residual-index component.

For candidate Key matrix $K$ and shared basis $\widehat U$, RC-PSM retains the normalized projection residual

$$\rho(K,\widehat U)=\frac{\lVert K(I-\widehat U\widehat U^\top)\rVert_F}{\lVert K\rVert_F+\varepsilon_0},$$

and the frozen layer mask combines similarity, residual and positive-gain tests:

$$m_\ell=\mathbb{1}[s_\ell\geq\tau_s]\,\mathbb{1}[\rho_\ell\leq\tau_\rho]\,\mathbb{1}[B_{\mathrm{member},\ell}<B_{\mathrm{independent},\ell}].$$

Neither spectral similarity nor exact row alignment is a generation-quality certificate. Value latents and Value bases remain request-private, and rejected layers retain independent SVD. The complete ledger includes the master cache, shared Key basis, correction factors, sparse residuals, residual and alignment indices, Value latents and private Value bases:

$$B_{\mathrm{cohort}}=B_{\mathrm{shared\ basis}}+B_{\mathrm{master}}+\sum_{j=1}^{m-1}B_{\mathrm{correction},j}+\sum_{j=1}^{m}B_{\mathrm{private\ Value},j}+B_{\mathrm{residual}}+B_{\mathrm{alignment}}.$$

## 3.4 Capture-plan-budgeted cross-layer correction allocation

The original encoder uses one $\eta$ for every layer, coupling correction rank and residual-row budget. We instead evaluate a frozen grid $\eta_\ell\in\{0.05,0.10,0.15,0.20,0.30\}$ on captured pre-RoPE states. Starting from the lowest rate, the allocator repeatedly selects the next layer upgrade with the largest absolute squared-Key-error reduction per additional byte,

$$\Delta_\ell=\frac{E_\ell(\eta_\ell)-E_\ell(\eta_\ell^{+})}{B_\ell(\eta_\ell^{+})-B_\ell(\eta_\ell)}.$$

Only positive-error-reduction upgrades affordable within the remaining plan are eligible. Lexicographically maximizing `(gain/max(cost,1), gain, -cost, -layer)` makes ties deterministic; iteration stops when no eligible upgrade remains. The fixed-rate plan replaces the greedy result only when it fits the plan and has strictly lower squared error.

Here $B_\ell$ is the serializable member-side logical representation: FP32 correction factors, BF16 tail and sparse residual values, residual-row indices, the $4T_b$ alignment map, and private Value latent and basis. It excludes the master representation and shared basis, which are charged once per pair rather than hidden from the cohort ledger. Let $G$ be the layers actually admitted by RC-PSM. The budget is computed over exactly that set:

$$\sum_{\ell\in G}B_\ell(\eta_\ell)\leq B_0=\sum_{\ell\in G}B_\ell^{\mathrm{aligned,longest}}(0.15).$$

The frozen `layer_eta` object is the complete eight-layer map supplied to the runtime: selected admitted layers use their allocated values, while rejected layers carry a default 0.15 but execute independent SVD. The `allocated_layer_eta` object is only the admitted-layer view. The audit requires exact equality of the runtime protocol's full map with `layer_eta`, equality of `allocated_layer_eta` with the admitted submap, and matching plan hashes.

This is a planning cap on captured-state correction representations at admitted layers. Rejected layers contribute independent-SVD bytes outside $B_0$. If the greedy plan has larger squared reconstruction error, the fixed-rate plan is restored; this deterministic per-pair rule is called a **fixed-error fallback**, not a statistical noninferiority test. Prompt, mapping and plan hashes are frozen before online inference. Actual online residual realizations can produce different byte counts from the captured-state plan, so $B_0$ is **neither an online hard cap nor a complete-member or network-traffic cap**. We therefore report offline planned bytes and actual admitted, fallback, member, master and application-payload bytes as separate measurements.

## 3.5 Prefix-first coordination, VDC state and deployment accounting

The coordinator first attempts an exact resident prefix. After GPU eviction, a compatible exact prefix may be restored from CPU or SSD. A non-prefix request enters candidate retrieval and the SubMerge screen; an incompatible request uses FullKV. Normalized context-only vectors nominate up to eight candidates, but vLLM consumes a frozen registry and policy-screened plan in the reported hybrid experiment. This ordering preserves exact prefill reuse while preventing semantic similarity from bypassing compatibility checks.

VDC bookkeeping binds each cohort to a tenant, basis version, master, member references and layer masks. Join, leave, master-switch and drain operations must preserve the version read by active decodes; a new basis becomes visible only after validation, and old versions are released after their references disappear. The implementation exposes version and transition records, while the present serving replay uses frozen plans and limited logical retirement. It does not establish dynamic master-switch performance or a complete five-round lifecycle.

For the PD data plane, independent requests store BF16 latent pages that NIXL transfers directly, while their Key/Value bases use a separately measured, integrity-checked binary control payload. The packed-cohort implementation stores the master's low-rank state once and serializes only the member's correction factors, tail coefficients, private Value state, selected residual rows and, when enabled, the member-to-master alignment map. The consumer gathers master coefficients by this map before adding correction factors and residuals. It excludes the member's full historical Key coefficients and dense zero-filled residual allocation. Rejected layers serialize independent-SVD states instead of forcing a merge. These are implementation realizations of the existing VDC/RC-PSM design, rather than new PD scheduling contributions.

Our **actual application-payload** metric is the NIXL-reported transfer bytes plus the binary compressed-state HTTP response-body length. It excludes HTTP and TCP/IP headers and framing, retries, engine registration, health checks and other control chatter; it is not a NIC wire-byte counter. The same rule is used for every packed independent/fixed/allocated comparison. Native-only controls have no compressed-state body, while the packed pair arms share the same NIXL-plus-body boundary. Logical representation bytes and serialized application payload are therefore related but distinct.

![](../figures/submerge_pd_data_path.drawio.png){height=5.7in}

**Figure 1.** Implemented compressed-state PD data plane. Independent SVD uses NIXL latent pages and a measured basis payload. Packed cohorts serialize shared-basis corrections and sparse residuals, with independent-SVD fallback on rejected layers. Native GDN state remains on NIXL, and dense references are not retained on the consumer.

We distinguish logical representation bytes, resident KV blocks, reserved KV-pool bytes, whole-card GPU memory and host/SSD replicas. For producer $P$, consumer $D$ and cache service $S$, end-to-end storage is $M_{\mathrm{total}}=M_P+M_D+M_S+M_{\mathrm{metadata}}$. Replicas are summed. The current fuzzy prototype retains dense references for validation, so its logical-byte reduction is not presented as a physical allocator saving. PD changes ownership and placement in the experimental environment; it does not alter this accounting rule or create an algorithmic saving by itself.

# 4. Implementation

SubMerge uses per-request compressors for the eight full-attention layers of Qwen3.5-4B; the remaining 24 Gated DeltaNet layers retain their recurrent state. The cohort implementation supports versioned master bases, basis-transition records, layer masks and independent-SVD fallback. `PromptEnvelope.compatibility_key`, `TokenPrefixIndex` and `CacheCoordinator.prepare` implement the routing predicate and FullKV fallback.

The native serving controls use vLLM 0.35.0 (vLLM Project 2026). `SimpleCPUOffloadConnector` supplies CPU and process-local temporary-disk restoration. The disk backend removes its slab during shutdown. PD transfer uses NIXL 1.6.0 with the `NixlConnector` pull path and UCX transport. It transfers the GDN convolution state and attention KV between independently budgeted producer and consumer engines.

FP8 weights use the preserved Qwen3.5-4B-FP8 checkpoint, and KV dtype is varied independently. These controls test whether the surrounding serving stack preserves outputs and how it changes reported capacity. They do not replace the SVD-versus-FullKV and SubMerge-versus-independent-SVD comparisons.

![](../figures/submerge_svd_reuse_architecture.drawio.png){height=5.6in}

**Figure 2.** Original prefix-first SubMerge method and its experimental deployment environment. Native exact-prefix reuse precedes single-request pre-RoPE SVD; BGE/FAISS only nominates candidates, and frozen RC-PSM layer masks control shared Key bases, member corrections and independent-SVD fallback. VDC records basis versions and cohort lifetime. FP8, CPU/SSD and NIXL PD are experimental serving controls and do not supply the algorithmic gain.

# 5. Workloads and measurement contract

## 5.1 Shared-document compression workloads

The primary D4/D5 workloads contain 48 questions over 12 deterministic synthetic documents, using ranks $r_K=96$ and $r_V=128$. D4 forms 24 two-request cohorts within 12 document clusters (two cohorts per document); D5 regroups the same 48 requests into 12 four-request cohorts and is therefore a same-request sensitivity analysis. Every eligible pair from the frozen selection is included. FullKV, independent SVD and SubMerge execute the same questions and decoding configuration. The primary byte metric is one minus aggregate SubMerge bytes divided by aggregate independent-SVD bytes. Percentile bootstrap intervals resample the 12 document clusters, not the 48 questions as independent natural-course observations.

The native-eviction hybrid workload reuses the same 12 documents in six disjoint two-document serial micro-batches. Each micro-batch contains an exact-prefix request and fuzzy requests after controlled native-cache resets. The ledger separates native prefix hits, independent fuzzy SVD and the incremental effect of cross-request merging.

## 5.2 Classroom-inspired scenario draft

A separate eight-row trace covers teacher preload, a shared-lecture question, three unrelated-course pressure requests, target return after eviction, a repeated FAQ and a new question over the original course. Every row stores actual prompt token IDs, source hashes, course identity, compatibility scope, a question and reference answers. The source reviews are empty, so the trace is labeled `draft_requires_teacher_and_second_review`.

## 5.3 PD-disaggregated experimental environment and repeated controls

The native-prefix experiment uses one warmup and two measurement requests per process, each with a 1,444-token prompt and eight greedy output tokens. Each no-prefix/prefix arm is repeated in ten independent processes. The eviction experiment inserts six unrelated 1,247-token prompts, uses a 256-MiB GPU KV pool and repeats no-prefix, native-prefix, CPU and temporary-SSD arms in ten independent processes. Warmups are excluded; TTFT and TPOT are summarized by observation count, mean, sample standard deviation, median and range.

The FP8 study separates weight and KV precision, reads token capacity from `vllm:cache_config_info`, samples whole-card memory with `nvidia-smi` and preserves all six pairwise comparisons among four prefix precision arms. The final Qwen3.5 PD protocol (`qwen35_nixl_pd_fp8kv_producer_exit_v8`) uses FP8 weights and KV, a 1,536-token limit, a 0.45 memory budget and a 224-MiB KV pool per engine, with PyTorch CUDA caching disabled. Ten independent producer/consumer pairs provide timing and memory distributions. The producer exits only after remote decode and releases its KV pool.

Within one model and precision configuration, outputs are compared using raw token IDs. Cross-precision comparisons are descriptive. TTFT includes lookup, transfer and restoration costs. Logical compression, output equivalence and answer quality are reported as separate outcomes.

## 5.4 Shifted non-prefix course-note controls

Two additional controlled synthetic pairs isolate the alignment mechanism. The diagnostic virtual-memory pair contains 1,818/1,831 tokens; the final cache-hierarchy pair contains 1,981/2,003 tokens. Different student profiles occur before a shared course note, shifting document rows and interrupting exact prefix reuse; the two questions also differ. The diagnostic pair contributed to the alignment design and is labeled accordingly; its current/aligned/allocated errors (0.53975/0.33718/0.30282) are retained only as mechanism diagnostics and are not pooled into the final result. The final pair was frozen after the alignment rule, rate grid, fixed-error fallback and 0.90 native-output agreement threshold were fixed. Neither pair is a natural classroom trace or a teacher-reviewed dataset. Native FP8 references, independent-SVD packed controls, unaligned longest-master controls, aligned fixed-rate controls and aligned budgeted controls all use eight greedy output tokens and the same NIXL plus packed-control transport.

## 5.5 Multi-topic held-out protocol

Six additional prompt pairs use six newly authored course topics: deadlock, database normalization, backpropagation, RAID, scheduling and B-tree indexing. “Newly authored” means that these prompts were withheld from method and rank calibration; it does not mean independent data collection. All six follow the same controlled synthetic construction protocol. Each pair has a beginner and an advanced request with different-length profiles before the shared document, producing 1,116–1,350-token prompts. This gives six document clusters and 12 requests; process repetitions are not counted as additional prompt samples.

Rank selection used only the earlier virtual-memory and cache-hierarchy calibration pairs. The B tier (96/128) failed calibration, while A (128/192) and D160 (160/224) each failed one calibration request. D160 minimized calibration reconstruction error and was frozen for the new topics; no held-out output was used to choose ranks, mappings or allocation rules. The 0.90 native-token agreement threshold remained fixed as a diagnostic acceptance criterion. It is evaluated after generation and is not an online quality predictor or validated admission safeguard. Each pair runs independent SVD, aligned fixed-$\eta$ and aligned allocated PD arms under the same transport. Intervals are exploratory cluster percentile bootstrap summaries: 10,000 resamples with replacement over the six prompt-pair means, seed 20261224, with NumPy linear-interpolated 2.5th and 97.5th percentiles. They describe resampling among these six cases, not a precise population uncertainty estimate. Timing means and sample standard deviations describe request observations only.

# 6. Results

## 6.1 Single-request compression and multi-request sharing

Table 1 gives the primary algorithmic result. Independent SVD reduced aggregate logical KV bytes from 3,181,510,656 to 1,568,071,680, a 50.71% reduction. The 24 two-request SubMerge cohorts used 1,519,855,504 bytes: 3.07% fewer than independent SVD and 52.23% fewer than FullKV. Four-request cohorts used 1,480,851,652 bytes: 5.56% fewer than independent SVD and 53.45% fewer than FullKV. The corresponding document-cluster 95% intervals for incremental savings were 2.70–3.53% and 4.98–6.10%. D4 merged 74 of 192 member layers and D5 merged 134 of 288.

| Design | FullKV bytes | Independent SVD bytes | SubMerge bytes | SubMerge saving vs SVD |
|:---|---:|---:|---:|---:|
| D4: 24 pairs / 12 clusters | 3,181,510,656 | 1,568,071,680 | 1,519,855,504 | 3.07% [2.70%, 3.53%] |
| D5: 12 groups of four | 3,181,510,656 | 1,568,071,680 | 1,480,851,652 | 5.56% [4.98%, 6.10%] |

**Table 1.** Primary SVD compression and cross-request sharing results on 48 synthetic shared-document questions. Brackets are document-cluster bootstrap 95% intervals over 12 generator outputs. These are logical representation bytes, not physical allocator savings.

SubMerge and independent SVD produced identical token IDs for 48/48 questions in both designs, with mean QA F1=0.8194 in each arm. FullKV obtained 0.8238; the SubMerge-minus-FullKV difference was −0.0043 with a document-cluster 95% interval of −0.0404 to 0.0337. Exact token agreement with FullKV was 44/48. The merge therefore adds no further output change relative to independent SVD on this workload, while the underlying SVD approximation still differs from FullKV on four questions.

Matched KIVI controls remain part of the original evaluation. KIVI-2 and KIVI-4 used 621,293,568 and 1,015,173,120 logical bytes, respectively, with QA F1=0.8178 and 0.8456. Both required fewer logical bytes than SubMerge, and KIVI-4 scored above SubMerge. These controls bound the claim to incremental sharing over independent SVD rather than superiority to quantization.

![](../figures/classroom_submerge_main_results.png)

**Figure 3.** Main SubMerge results. Left: aggregate logical KV bytes for FullKV, independent SVD and multi-request SubMerge in D4/D5. Right: mean attention-output L2 error for direct copying, 50% selective recomputation and shared-basis projection across three request pairs. Projection is below copying in all 36 layer/head cases and below 50% recomputation in all three pair means.

## 6.2 Why projection is preferable to direct reuse

Across three Qwen3.5-4B request pairs, 36 layer/head cases compared direct copying of another request's state with projection into a shared right-singular basis. Mean attention-output L2 error was 2.097 for direct copying and 0.248 for projection, an 8.46-fold reduction. Projection had lower error in 36/36 cases. The pair-specific projection errors were 0.305, 0.247 and 0.192, compared with 1.916, 2.112 and 2.264 for copying. A stronger selective-recompute control was also evaluated. Averaged over the same three pairs, recomputing 5%, 10%, 20% and 50% of the shared span produced errors of 0.920, 0.798, 0.640 and 0.349, respectively. Projection remained lower than the 50% recompute control for each pair (mean 0.248 versus 0.349), although the margin was smaller than against direct copying. This error-only control has no matched byte or latency measurement. Overall, the ablation supports retaining member-specific coefficients and corrections instead of treating similar requests as interchangeable.

## 6.3 Prefix-first hybrid execution after eviction

Six disjoint micro-batches covered all 12 documents, 18 measurement requests and 12 fuzzy requests. Every one of six fuzzy cohorts merged at least one layer, giving 23 admitted member layers. Native prefix events reused 11,520 tokens. Prefix-only execution accounted for 1,312,555,008 logical bytes; the hybrid of native exact reuse and SubMerge used 861,032,256 bytes, a 34.40% reduction. Native prefix plus independent fuzzy SVD used 881,270,784 bytes, so cross-request merging contributed an additional 2.30% reduction. Within fuzzy requests, sharing reduced bytes by 4.89% relative to independent SVD and by 53.43% relative to their dense equivalent.

Of 48 fuzzy member-layer decisions, 23 were admitted with positive gain and 25 were rejected by the frozen layer-wise screen. RC-PSM remains an exploratory policy: its separate source-separated test contained 1,233 pairs (298 safe and 935 unsafe), failed the formal 400-safe/400-unsafe gate, and did not significantly improve decisions over the rev6 two-stage rule (McNemar exact p=0.383310). The hybrid therefore validates the routing and accounting mechanism, not a universal safety guarantee.

Context-only retrieval recovered all six target members at top 1 and recall@8 in the frozen closed set, with 24/24 identical snapshot queries. A separate 10,000-vector, 100-query synthetic stress test obtained FAISS recall@10=0.506 versus 1.0 for exact Python search. Thus the closed-set candidate recovery does not demonstrate open-set or large-scale retrieval reliability; cohort formation still depends on the frozen eligible set and subsequent layer-wise certification.

The output-path controls matched native prefix for 6/6 exact-prefix requests and SubMerge-only for 12/12 fuzzy requests. Dense references remained allocated on fuzzy paths. Hybrid request throughput was 0.569 times prefix-only, and median TTFT was 624.85 versus 313.72 ms. These results establish the representation and routing mechanism while exposing prototype latency and physical-memory limitations.

## 6.4 Executed classroom trace and compatibility control

All eight classroom-trace requests completed with and without native prefix caching. The seven measurement outputs matched token-for-token. Native caching recorded 5,184 hits among 14,155 measured prompt tokens (36.6%); the post-eviction return without an external tier required recomputation. Both arms obtained mean reference-answer token F1=0.857 and 4/7 exact matches. Three non-exact responses were “16 hours” against reference “16”. This single synthetic execution is a serving-output control, not teacher-reviewed educational quality.

The actual coordinator accepted an exact same-domain request and reused four prefix tokens. Seven negative controls—wrong tenant, course scope, model, tokenizer, chat template, RoPE configuration and dtype—each returned FullKV with zero reused tokens. These cases validate the routing predicate and fallback behavior at control-plane level.

## 6.5 Native GPU reuse and tiered restoration

Across ten independent processes, native prefix caching produced 2,304 local hits among 2,888 measured prompt tokens per process (79.8%). Mean TTFT decreased from 111.53±0.75 ms without caching to 32.65±1.06 ms with native hits (20 requests per arm). Output token IDs matched between arms for every request.

After natural eviction, native-prefix local hits were zero. CPU and SSD restoration each supplied 1,152 external-hit tokens for the 1,444-token target, leaving 292 tokens to compute. Across ten target observations per arm, mean TTFT was 108.62±0.10 ms without caching, 109.38±0.37 ms after native eviction, 35.18±0.18 ms for CPU and 67.35±4.06 ms for SSD. All repeated target outputs matched across arms. The original single-round temporary SSD file occupied 660,606,976 allocated bytes during execution and was deleted during shutdown.

| Path | Processes / target observations | Hit tokens per process | TTFT mean±SD (ms) |
|:---|---:|---:|---:|
| Resident, no cache | 10 / 20 | 0 | 111.53±0.75 |
| Resident, GPU prefix | 10 / 20 | 2,304 local | 32.65±1.06 |
| Evicted, no cache | 10 / 10 | 0 | 108.62±0.10 |
| Evicted, native prefix | 10 / 10 | 0 | 109.38±0.37 |
| Evicted, CPU restore | 10 / 10 | 1,152 external | 35.18±0.18 |
| Evicted, SSD restore | 10 / 10 | 1,152 external | 67.35±4.06 |

**Table 2.** Exact-prefix reuse and restoration controls across independent processes. These measurements quantify native prefill avoidance and are excluded from the SubMerge logical-byte gains.

![](../figures/classroom_kv_measured_repeat.png)

**Figure 4.** Serving controls. Left: TTFT mean±sample SD with every request observation overlaid; ten independent processes per arm. “Evicted” denotes native prefix caching with zero hits after eviction. Right: single-process reported KV capacity under four precision combinations.

## 6.6 FP8 weight and KV controls

With BF16 KV, FP8 weights reduced whole-card peak memory from 10,952 to 9,924 MiB and increased reported KV capacity from 19,062 to 34,028 tokens. Peak process-tree RSS was 10,217.8 MiB for BF16 weights/BF16 KV and 7,283.6 MiB for FP8 weights/BF16 KV. FP8-weight outputs matched exactly between BF16 and FP8 KV (2/2). With BF16 weights, changing KV to FP8 matched only 1/2 outputs exactly (mean token F1=0.90), demonstrating output drift in this smoke.

Default FP8 KV did not increase capacity: it produced 15,080 tokens with BF16 weights and 33,698 with FP8 weights, compared with 19,062 and 34,028 under BF16 KV. The cache block size changed from 576 to 1,088 tokens. Full-attention FP8 savings therefore cannot be extrapolated directly to Qwen3.5's fixed recurrent state and hybrid block alignment.

| Weights | KV dtype | KV capacity (tokens) | Block size | Whole-card peak (MiB) |
|:---|:---|---:|---:|---:|
| BF16 | BF16 | 19,062 | 576 | 10,952 |
| BF16 | FP8 | 15,080 | 1,088 | 10,938 |
| FP8 | BF16 | 34,028 | 576 | 9,924 |
| FP8 | FP8 | 33,698 | 1,088 | 9,912 |

**Table 3.** Single-process weight and KV precision factorization. Capacity values are engine-reported hybrid-cache capacities, not theoretical FullKV ratios.

## 6.7 PD experimental-environment transfer and ownership checks

Across ten independent process pairs, NIXL exchanged remote engine/request and block identifiers. `remote_prefill_cached_tokens=0` confirmed that the consumer obtained producer state rather than finding a local prefix. Every consumer returned eight output tokens matching the aggregated FP8-weight/FP8-KV reference, and outputs were stable across rounds.

Each engine used a 224-MiB KV pool. Whole-card peak was 14,191.6±105.1 MiB (range 13,931–14,317 MiB), with all ten rounds below the 14,336-MiB operational warning line. Producer exit released the producer KV pool in every round; whole-card occupation decreased by 6,588.4±122.1 MiB, including producer weights and runtime.

Matched native no-prefix and prefix TTFT were 153.59±5.63 and 98.41±2.72 ms. PD TTFT was 145.35±4.20 ms: 5.4% below native cold but 1.48 times native prefix. PD TPOT was 20.14±0.26 ms, compared with 18.72±0.14 and 18.94±0.32 ms for native cold and prefix. The three paths shared the same first-request output token IDs.

| Metric | Native no-prefix | Native prefix | NIXL PD |
|:---|---:|---:|---:|
| TTFT (ms) | 153.59±5.63 | 98.41±2.72 | 145.35±4.20 |
| TPOT (ms) | 18.72±0.14 | 18.94±0.32 | 20.14±0.26 |
| End-to-end (ms) | 284.62±5.99 | 231.01±4.82 | 286.33±5.16 |
| Whole-card peak (MiB) | 7,381.2±59.9 | 7,368.8±52.3 | 14,191.6±105.1 |

**Table 4.** Matched FP8-weight/FP8-KV deployment controls with a 1,536-token limit, 224-MiB KV pool and disabled CUDA caching. Native entries summarize 20 requests from ten processes per arm; PD entries summarize ten process pairs. Concurrent P/D raises whole-card peak relative to one native engine.

## 6.8 Compressed-state PD transfer, sharing and capacity boundaries

We next measured the actual P-to-D payload rather than treating logical bytes as network savings. The native BF16 and FP8 cold arms used ten independent process pairs each. Independent SVD used BF16 low-rank pages over NIXL plus a measured basis payload; its consumer performed no model prefill, retained zero dense-reference bytes, and reproduced all eight producer latent layers exactly. Its outputs matched the native BF16 reference in all ten rounds. Table 5 reports decimal MB for readability, while the replication files retain exact bytes.

| Arm | N | NIXL (MB) | Control (MB) | Total (MB) | Reduction |
|:---|---:|---:|---:|---:|---:|
| Native BF16 cold | 1 | 108.134 | 0 | 108.134 | reference |
| Native FP8 cold | 1 | 87.163 | 0 | 87.163 | precision control |
| Independent SVD | 1 | 78.774 | 3.680 | 82.454 | 23.75% vs BF16; 5.40% vs FP8 |
| Native partial prefix | 1 | 70.386 | 0 | 70.386 | 34.91% vs BF16 cold |
| Packed independent pair | 2 | 52.691 | 48.850 | 101.541 | same-transport reference |
| Packed SubMerge cohort | 2 | 52.691 | 46.273 | 98.964 | 2.54% over independent pair |

**Table 5.** Actual application payload from ten independent process pairs per arm; N is the number of requests per pair. The boundary is NIXL transfer bytes plus binary response-body bytes, excluding wire framing and other control chatter (§3.5). The first four rows are single-request controls and the last two are paired controls. Prefix hits were partial (1,152 tokens per side), so the prefix arm has positive transfer. Pair comparisons use the same packed HTTP plus GDN-only NIXL transport. Latency costs and fixed-pool memory are reported separately.

Latency is also reported for the packed pair arms. Over 20 member decodes, the independent pair had TTFT=591.51±87.68 ms and TPOT=52.39±0.95 ms; the packed cohort had TTFT=590.36±79.56 ms and TPOT=56.27±2.55 ms. Thus the 2.54% payload reduction is accompanied by slower per-token decoding, not a speedup claim.

The packed cohort merged five layers (3, 7, 11, 15, 27) and retained independent SVD on layers 19, 23 and 31. Both development-pair outputs matched native references in all ten rounds. However, a frozen-mask check on a new prompt pair exposed quality drift: one member matched native output, while the other matched only 5/8 tokens. This pattern repeated in all three independent executions, while the all-independent control matched both native outputs in all three executions. Thus the drift is merge-induced in this case. The validation arm fails the 0.90 agreement gate and is retained as a replicated negative result rather than counted as a successful compression arm.

The compressed single-request arm also completed ten rounds with 224-MiB pools per engine. Native BF16 failed before inference with that pool size, whereas the native reference used 256 MiB. The compressed 224-MiB arm retained exact latent transfer and native-reference output, giving a 12.5% smaller reserved pool per engine. This is a feasibility result under a smaller configured reservation, not proof of equivalent allocator savings. Its TTFT and TPOT were 326.06±5.36 and 52.37±0.49 ms, respectively, so reduced transfer did not imply faster inference.

![](../figures/pd_transfer_measured.png)

**Figure 5.** Measured PD payload for completed, output-audited arms. The sharing comparison uses the same packed transport for independent and merged pairs; the failed native-pair output diagnostic and failed frozen validation are excluded from the plotted positive arms.

Earlier LMCache multi-process and GDS checks used Qwen2.5-3B solely to isolate adapter behavior and are excluded from the Qwen3.5 main results. Neither the temporary disk backend nor the tested GDS service retained its slab after cache-service shutdown.

## 6.9 Exact alignment and capture-plan-budgeted correction on shifted documents

We first replayed all 24 original pairs using the same captured states. On the secondary document split, current and aligned-longest aggregate Key errors were 0.17051 and 0.17043, respectively; this small change is expected because these requests were already almost positionally aligned. Budgeted aligned-longest sharing reduced the error to 0.16863 and total member bytes from 329,737,728 to 326,636,016, with every allocated pair within its current byte budget. The full analysis contains 24 pair records in 12 document clusters; the secondary split contains 12 pair records in six clusters. The paired candidate-minus-current difference was −0.0018815. Resampling the six document clusters, rather than treating pairs as independent, gave a 95% interval of [−0.0021109, −0.0016565]. These 24-pair results are retrospective mechanism evidence because the documents were inspected during earlier joint-basis experiments.

The final shifted cache-hierarchy pair is a single-pair mechanism diagnostic. Unaligned longest-master correction produced aggregate Key error 0.53772. Exact alignment reduced it to 0.32357, and capture-plan-budgeted allocation further reduced it to 0.29537. The allocated plan used $\eta=0.05$ on layers 3 and 7, 0.10 on layer 11 and 0.20 on layers 15, 19, 23, 27 and 31; its 27,086,128-byte all-layer offline member plan remained below the 27,287,680-byte current budget. The online principal-angle gate admitted layers 3 and 7 and independently retained the other six layers. This legacy plan used an all-layer, current-order offline budget; it is retained only as a mechanism diagnostic and is not used as evidence for the policy-gated budget constraint defined in §3.4.

![](../figures/submerge-aligned-pd.drawio.png)

**Figure 6.** Implemented alignment-aware packed PD path. Exact token blocks determine the row map; matched rows use shared-subspace corrections and unmatched rows retain independent residuals. The alignment map is serialized and charged, and rejected layers use independent SVD.

| Arm | Merged layers | Total payload (MB) | Saving vs independent | Native agreement | Independent-SVD agreement |
|:---|:---|---:|---:|---:|---:|
| Independent SVD | none | 117.299 | reference | 1.00 / 0.25 | 1.00 / 1.00 |
| Unaligned longest, fixed $\eta$ | 3 | 116.658 | 0.55% | 1.00 / 0.25 | 1.00 / 1.00 |
| Aligned longest, fixed $\eta$ | 3, 7 | 116.033 | 1.08% | 1.00 / 0.25 | 1.00 / 1.00 |
| Aligned longest, allocated | 3, 7 | 114.622 | 2.28% | 1.00 / 0.25 | 1.00 / 1.00 |

**Table 6.** Final shifted-pair PD results. Token agreements are reported in beginner/advanced order regardless of master order. Every consumer avoided model prefill and retained zero dense-reference bytes. Independent and aligned-allocated payloads and outputs were stable across three additional independent process pairs per arm. The native 0.90 gate fails for every arm because the advanced request retains only 2/8 native tokens.

![](../figures/aligned-pd-final-results.png)

**Figure 7.** Final shifted-pair reconstruction error and application-payload saving versus independent SVD. Both panels use a zero-based vertical axis; the right panel shows exact percentages rather than magnifying small payload differences with a truncated raw-byte axis. All merged outputs match independent SVD, while the shared native-quality failure remains visible.

Three additional process pairs gave mean TTFT=715.46 ms and TPOT=54.49 ms for independent SVD, versus TTFT=707.23 ms and TPOT=56.66 ms for aligned allocation. Payloads were exactly stable at 117,298,894 and 114,622,084 bytes, respectively, and the same native-output failure occurred in every round. The 2.28% payload reduction therefore accompanies higher mean TPOT and no native-quality pass. Alignment reduces the observed row-mismatch error and adds no further output change relative to independent SVD in that legacy pair; it does not repair every underlying fixed-rank SVD approximation.

## 6.10 Six-topic held-out quality and policy-gated accounting

The primary quality result is that the current screen is not a dependable native-quality safeguard: one of six allocated pairs fails, and the earlier shifted pair fails in every arm. This six-case controlled mechanism and negative-result study uses prompt-level rather than process-repetition evidence. For descriptive completeness, mean native agreement was 0.93750 for independent SVD, 0.96875 for aligned fixed-rate sharing and 0.98958 for aligned allocation, with exploratory six-cluster percentile-bootstrap 95% intervals of [0.83333,1.0], [0.92708,1.0] and [0.96875,1.0]. The corresponding 0.90 pair-pass counts were 4/6, 4/6 and 5/6, with wide case-level intervals. The individual outcomes are more informative than the averages: backpropagation changed from 3/8 advanced tokens under independent SVD to 8/8 under both aligned arms; fixed-rate sharing introduced a 6/8 RAID failure, while allocation restored 8/8; B-tree retained 7/8 beginner tokens in every arm and therefore remained a shared failure.

| Topic | Independent exact tokens | Aligned fixed | Aligned allocated | Payload saving vs independent | Allocated vs fixed member saving |
|:---|:---|:---|:---|---:|---:|
| Deadlock | 8/8, 8/8 | 8/8, 8/8 | 8/8, 8/8 | 0.7830% | 0.0000% |
| Normalization | 8/8, 8/8 | 8/8, 8/8 | 8/8, 8/8 | 0.7679% | 0.0000% |
| Backprop. | 8/8, 3/8 | 8/8, 8/8 | 8/8, 8/8 | 0.7805% | 0.0000% |
| RAID | 8/8, 8/8 | 8/8, 6/8 | 8/8, 8/8 | 1.7770% | 0.7647% |
| Scheduling | 8/8, 8/8 | 8/8, 8/8 | 8/8, 8/8 | 1.5767% | −0.0058% |
| B-tree | 7/8, 8/8 | 7/8, 8/8 | 7/8, 8/8 | 1.6011% | −0.0055% |

**Table 7.** Six-case controlled mechanism results at ranks 160/224. Token counts use beginner/advanced order. “Payload saving vs independent” compares total aligned-allocated application payload with independent SVD. The last column separately compares actual online member logical bytes with aligned fixed-rate sharing under the same admitted layers. These six synthetic cases do not support a population-level quality conclusion; negative values are retained.

Across all six pairs, total aligned-allocated versus independent-SVD application payload decreased from 755,180,973 to 745,955,031 B, a 1.2217% aggregate reduction; the mean pair saving was 1.2143% with an exploratory six-cluster percentile-bootstrap 95% interval of [0.9094%,1.5486%]. In the separate allocator-versus-fixed comparison, actual online member bytes decreased from 211,121,000 to 210,861,256 B (259,744 B; 0.1230%), but the cluster interval [−0.00381%,0.38144%] crosses zero. The first denominator compares aligned sharing with independent SVD; the second isolates allocation over fixed-rate sharing. The allocator's incremental empirical benefit is **inconclusive**: the observed deltas are small and heterogeneous, and the interval includes zero.

| Actual online arm | Admitted-layer member bytes | Fallback member bytes | Total member bytes | Total master bytes |
|:---|---:|---:|---:|---:|
| Independent SVD | 0 | 220,102,656 | 220,102,656 | 218,185,728 |
| Aligned fixed | 32,705,384 | 178,415,616 | 211,121,000 | 218,185,728 |
| Aligned allocated | 32,445,640 | 178,415,616 | 210,861,256 | 218,185,728 |

**Table 8.** Actual online logical-byte components summed over six pairs, obtained by unpacking each arm's `packed_cohort_payload.bin` and grouping its per-layer `member_bytes` by `layer_mode`. Admitted plus fallback equals total member bytes for every arm. Fallback bytes are identical between fixed and allocated arms and lie outside the offline planning value $B_0$. Thus the 259,744-B difference arises entirely in admitted layers, while the 0.1230% denominator is total online member bytes; this is distinct from the total-payload comparison above.

A worked RAID pair makes the accounting concrete. Its admitted set is layers {7,27}. The frozen captured-state plan has $B_0$=7,084,712 B and allocated admitted bytes=6,810,216 B, so the offline plan passes. Actual online allocated admitted bytes are 3,006,064+3,879,688=6,885,752 B; adding 27,353,088 B of six-layer independent-SVD fallback gives 34,238,840 member bytes. The eight master states, including the shared Key bases, are charged once per layer for 36,126,720 B, giving 70,365,560 total logical bytes. Separately, its application payload is 52,690,944 NIXL bytes plus a 70,491,645-B packed response body, totaling 123,182,589 B. Actual admitted bytes differ from the captured-state plan; only one of the six online allocated pairs remains at or below its offline $B_0$. The experiment therefore does not implement an online fixed-byte guarantee.

All 18 consumer arms avoided model prefill, retained zero dense-reference bytes, used the planned ranks and matched the frozen mapping hashes. Mean TTFT was 777.72±98.44 ms for independent SVD, 777.90±82.95 ms for aligned fixed and 768.45±72.50 ms for aligned allocation. Mean TPOT was 53.07±1.36, 54.69±1.57 and 54.82±1.40 ms, respectively. These are 12 request observations with sample SD, not prompt-level uncertainty or a production speedup.

![](../figures/holdout-multitopic-results.png)

**Figure 8.** Six-case controlled native agreement and actual application payload. In panel A, each point is the lower of the two per-request native-agreement scores in one pair, so a point at or above 0.90 is exactly the pair-pass rule; individual token counts appear in Table 7. B-tree remains below the gate in every arm, while allocation repairs the observed backpropagation and RAID failures. Panel B compares aligned-allocated sharing with independent SVD under the same transport; its exploratory six-cluster percentile-bootstrap interval is distinct from the allocator-versus-fixed member-byte comparison in Table 8.

# 7. Discussion

The evaluated design integrates prefix-first reuse, per-request compression and cross-request sharing. Exact resident prefixes bypass compression; after a miss, single-request SVD supplies the default representation and exposes right-singular subspaces for layer-wise screening. Exact row alignment makes coefficient correction meaningful under shifted shared documents, while the greedy allocator uses an offline admitted-layer planning budget. It does not enforce an online or complete-member cap. Shared Key bases, member corrections, private Values and positive-gain fallback provide selective reuse. Versioned cohort records make ownership explicit, although the evaluated replay does not validate the full dynamic lifecycle.

D4/D5 separate compression from sharing. The 50.71% aggregate reduction belongs to single-request SVD. Multi-request sharing removes an additional 3.07% and 5.56% of independent-SVD bytes, equivalent to 1.52 and 2.74 percentage points of the original FullKV footprint. Exact agreement with independent SVD shows that merging did not introduce additional token changes on this synthetic workload. The projection ablation explains why coefficient-aware sharing is preferable to directly copying a similar request's KV state. The smaller incremental gain, private-Value overhead and stronger KIVI byte controls limit the strength of the claim.

A principal limitation is the absence of matched third-party non-prefix reuse experiments. The operation-level comparison motivates the composition as a design hypothesis, but does not rank it against CacheBlend, EPIC, KVLink or SemShareKV for quality, transfer, prefill or latency. No comparative superiority is claimed.

The six-case experiment shows that alignment can change output quality in both directions. It repaired independent-SVD drift in backpropagation, introduced a fixed-rate RAID failure, and repaired that failure after budget allocation. B-tree remained below the quality gate in every arm. Together with the earlier shifted-pair failure, this makes the quality screen's unreliability a central finding; the positive cases do not validate a sharing safeguard. The 1.2217% application-payload reduction compares aligned sharing with independent SVD. The separate allocator-versus-fixed member-byte effect is inconclusive, with a 0.1230% aggregate change and an interval crossing zero.

The scope of these gains is specific. All six prompt pairs follow one controlled synthetic construction protocol, so their cluster intervals measure resampling variability among these cases rather than external natural-course variability. Logical bytes include all seven components, but the original vLLM quality path retains dense validation references; the new PD paths explicitly release them, yet do not implement a dynamically resizing physical cohort allocator. Fuzzy members still undergo full prefill. The measured prefill reduction belongs to exact native-prefix hits and external restoration. Prototype merging and reconstruction reduce throughput, and the formal RC-PSM safety gate failed. The held-out frozen-mask output drift provides a concrete quality failure that must constrain any sharing claim.

PD disaggregation is the experimental deployment environment for testing ownership transfer and producer release. Its slower TTFT than native prefix and higher two-engine memory are deployment costs, not SubMerge gains. The implemented paths now transfer both independent latent state and packed cohort state with exact transport checks, but their prototype latency is higher than native PD. The 23.75% single-request and 2.54% same-transport sharing reductions concern actual application payload, while the 12.5% result concerns reserved-pool feasibility. None establishes production throughput or a physical allocator saving. CPU and SSD tiers likewise preserve exact-prefix benefits after eviction while adding host/disk replicas.

Quality boundaries remain explicit. The ClassroomQA trace and D4/D5 references are synthetic and lack teacher plus second-person review. FullKV token agreement is 44/48 in D4/D5, and BF16-weight FP8-KV shows output drift. The earlier frozen-mask validation fails on one member while its independent control remains native-identical; the new shifted-pair control fails differently, with independent SVD and every merged arm retaining only 2/8 native tokens on the advanced request. Alignment therefore improves the merge representation but cannot be presented as a fix for independent compression. Future work requires conservative or full-precision fallback calibrated on independent-SVD quality risk, a physically resizing low-rank allocator, broader natural workloads, realistic arrivals and teacher-reviewed classroom evaluation.

# 8. Conclusions

SubMerge integrates prefix-first reuse, independent pre-RoPE SVD, exact row alignment, capture-plan-budgeted correction and policy-screened cross-request sharing. On controlled Qwen3.5-4B shared-document workloads, independent SVD halved logical KV bytes, and earlier two-/four-request cohorts added 3.07%/5.56% logical savings. The primary quality finding is negative: B-tree retained 7/8 beginner tokens in every arm, the earlier shifted pair failed in every arm, and the current screen is not a dependable native-quality safeguard. Backpropagation and RAID remain useful positive mechanism cases rather than validation of a general policy. The aligned mapping, offline admitted-layer plan and packed state were verified, and consumers avoided model prefill and dense references.

For aligned sharing versus independent SVD, actual application payload decreased by 1.2217%. The allocator's incremental effect over fixed-rate sharing is inconclusive: online member bytes changed by 0.1230%, the interval crosses zero, fallback bytes are identical, and the offline plan is not an online byte guarantee. Mean time per output token increased from 53.07 to 54.82 ms. Matched third-party non-prefix reuse baselines are absent, so comparative superiority is not established. Earlier quality failures, matched KIVI controls, the failed formal layer-screen gate and fuzzy full producer prefill remain binding limitations. Physical allocator savings, natural classroom effectiveness and production throughput require further work.

# Data availability

The versioned `SubMerge_PD_replication` package accompanying this submission supports **record-level audit reproduction**. It contains the SVD/SubMerge comparisons, native-eviction records, projection ablation, protocols, selected native/PD raw records, audit scripts, figures and SHA-256 manifests. `reproduce_pd_result.py` and `reproduce_aligned_pd_result.py` retain the earlier audits. `reproduce_submerge_next_result.py` checks the final packed-PD records, alignment analysis and replicated negative result. `reproduce_submerge_next_holdout.py` recomputes the six-case quality and application-payload summaries, reconciles admitted/fallback/total online member-byte components against per-layer records and run-state totals, and compares actual online admitted bytes with the offline planning values.

For the multi-topic experiment, the package includes all six frozen `pair_*.json` prompt specification files under `evidence/submerge_next_holdout/`, along with native output token IDs, per-arm protocols and run states, per-request decode records, mapping and plan hashes, rank settings, output-agreement calculations, packed-payload hashes, per-layer byte components and cluster-level analysis. These prompt specifications and both holdout analysis files are required by `verify_package.py`. These checks recompute derived results from included records; they do not regenerate the captured activations or rerun serving. Full regeneration requires the excluded large K/V tensors and complete logs, the preserved Qwen3.5-4B-FP8 model weights and tokenizer, and the remote GPU environment with vLLM 0.35.0 and NIXL 1.6.0. The original trees remain under `results_rev7/submerge_next_v1/` and the referenced CourseQA result trees, with excluded artifacts linked by snapshot-manifest hashes. A stable public, versioned archival URL or DOI, together with the author, funding, competing-interest, contribution and acknowledgement fields, remains an author-side publication requirement.

# Ethics statement

The reported experiments use synthetic classroom-inspired prompts and reference answers. No real student logs, human participants or identifiable personal data were used. Any future study using authentic student interactions will require authorization, anonymization and the appropriate institutional ethics review.

# Funding

[To be completed by the authors]

# Competing interests

[To be completed by the authors]

# Author contributions

[To be completed by the authors]

# Acknowledgements

[To be completed by the authors]

# References

Chang C-C, Lin W-C, Lin C-Y, Chen C-Y, Hu Y-F, Wang P-S, Huang N-C, Ceze L, Abdelfattah MS, Wu K-C. 2025. Palu: Compressing KV-cache with low-rank projection. In: The Thirteenth International Conference on Learning Representations. Available at https://proceedings.iclr.cc/paper_files/paper/2025/hash/7da6e0e00702c60607a6ae05c802ef85-Abstract-Conference.html (accessed 24 December 2026).

Chen J, Xiao S, Zhang P, Luo K, Lian D, Liu Z. 2024. BGE M3-Embedding: Multi-lingual, multi-functionality, multi-granularity text embeddings through self-knowledge distillation. In: Findings of the Association for Computational Linguistics: ACL 2024, 2318–2335. DOI: 10.18653/v1/2024.findings-acl.137.

Hooper C, Kim S, Mohammadzadeh H, Mahoney MW, Shao YS, Keutzer K, Gholami A. 2024. KVQuant: Towards 10 million context length LLM inference with KV cache quantization. In: Advances in Neural Information Processing Systems 37, 1270–1303. DOI: 10.48550/arXiv.2401.18079.

Hu J, Huang W, Wang W, Wang H, Hu T, Qin Z, Feng H, Chen X, Shan Y, Xie T. 2025. EPIC: Efficient Position-Independent Caching for Serving Large Language Models. In: Proceedings of the 42nd International Conference on Machine Learning. Proceedings of Machine Learning Research 267:24391–24402. Available at https://proceedings.mlr.press/v267/hu25j.html (accessed 24 December 2026).

Johnson J, Douze M, Jégou H. 2019. Billion-scale similarity search with GPUs. IEEE Transactions on Big Data 7(3):535–547. DOI: 10.1109/TBDATA.2019.2921572.

Kwon W, Li Z, Zhuang S, Sheng Y, Zheng L, Yu CH, González JE, Park H, Stoica I. 2023. Efficient memory management for large language model serving with PagedAttention. In: Proceedings of the 29th Symposium on Operating Systems Principles, 611–626. DOI: 10.1145/3600006.3613165.

Lee W, Lee J, Lee J, Seo J, Kim J. 2024. InfiniGen: Efficient generative inference of large language models with dynamic KV cache management. In: Proceedings of the 18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24), 145–165. Available at https://www.usenix.org/conference/osdi24/presentation/lee (accessed 23 December 2026).

Liu Y, Li H, Cheng Y, Ray S, Huang Y, Zhang Q, Du K, Yao J, Lu S, Ananthanarayanan G, Maire M, Hoffmann H, Holtzman A, Jiang J. 2024. CacheGen: KV cache compression and streaming for fast large language model serving. In: Proceedings of the ACM SIGCOMM 2024 Conference, 38–56. DOI: 10.1145/3651890.3672274.

Liu Z, Yuan J, Jin H, Zhong S, Xu Z, Braverman V, Chen B, Hu X. 2024. KIVI: A tuning-free asymmetric 2bit quantization for KV cache. In: Proceedings of the 41st International Conference on Machine Learning. Proceedings of Machine Learning Research 235:32332–32344. Available at https://proceedings.mlr.press/v235/liu24bz.html (accessed 23 December 2026).

LMCache. 2026. LMCache multi-process architecture and local storage documentation. Available at https://docs.lmcache.ai/mp/index.html and https://docs.lmcache.ai/kv_cache/local_storage.html (accessed 23 December 2026).

Patel P, Choukse E, Zhang C, Shah A, Goiri Í, Maleki S, Bianchini R. 2024. Splitwise: Efficient generative LLM inference using phase splitting. In: 2024 ACM/IEEE 51st Annual International Symposium on Computer Architecture (ISCA), 118–132. DOI: 10.1109/ISCA59077.2024.00019.

Qin R, Li Z, He W, Jia J, Tang H, Ren F, Ma T, Cai S, Zhang Y, Zhang M, Wu Y, Zheng W. 2026. Mooncake: A KVCache-centric disaggregated architecture for LLM serving. ACM Transactions on Storage 22(4):Article 37, 1–38. DOI: 10.1145/3773772.

Qwen Team. 2026. Qwen3.5-4B. Hugging Face model card. Available at https://huggingface.co/Qwen/Qwen3.5-4B (accessed 23 December 2026).

Saxena U, Saha G, Choudhary S, Roy K. 2024. Eigen Attention: Attention in Low-Rank Space for KV Cache Compression. In: Findings of the Association for Computational Linguistics: EMNLP 2024, 15332–15344. Available at https://arxiv.org/abs/2408.05646 (accessed 24 December 2026).

Sheng Y, Zheng L, Yuan B, Li Z, Ryabinin M, Chen B, Liang P, Ré C, Stoica I, Zhang C. 2023. FlexGen: High-throughput generative inference on a single GPU. In: Proceedings of the 40th International Conference on Machine Learning. Proceedings of Machine Learning Research 202:31094–31116. Available at https://proceedings.mlr.press/v202/sheng23a.html (accessed 23 December 2026).

Vaswani A, Shazeer N, Parmar N, Uszkoreit J, Jones L, Gomez AN, Kaiser Ł, Polosukhin I. 2017. Attention is all you need. In: Advances in Neural Information Processing Systems 30, 5998–6008. DOI: 10.48550/arXiv.1706.03762.

vLLM Project. 2026. Disaggregated prefilling and NIXL connector documentation. Available at https://docs.vllm.ai/en/latest/features/disagg_prefill/ (accessed 23 December 2026).

Yang S, Kautz J, Hatamizadeh A. 2025. Gated Delta Networks: Improving Mamba2 with delta rule. In: The Thirteenth International Conference on Learning Representations. Available at https://proceedings.iclr.cc/paper_files/paper/2025/hash/4904fad153f6434a7bcf04465d4be2cc-Abstract-Conference.html (accessed 23 December 2026).

Yang J, Hou B, Wei W, Bao Y, Chang S. 2025. KVLink: Accelerating Large Language Models via Efficient KV Cache Reuse. In: Advances in Neural Information Processing Systems 38. Available at https://papers.nips.cc/paper_files/paper/2025/hash/c217d123885341853cecbdd2be809983-Abstract-Conference.html (accessed 24 December 2026).

Yao J, Li H, Liu Y, Ray S, Cheng Y, Zhang Q, Du K, Lu S, Ananthanarayanan G, Hoffmann H, Patterson DA, Choi KK. 2025. CacheBlend: Fast large language model serving for RAG with cached knowledge fusion. In: Proceedings of the Twentieth European Conference on Computer Systems, 94–109. DOI: 10.1145/3689031.3696098.

Zhao X, Mastorakis S. 2025. SemShareKV: Efficient KVCache Sharing for Semantically Similar Prompts via Token-Level LSH Matching. In: Proceedings of the 14th International Joint Conference on Natural Language Processing and the 4th Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics, 432–445. DOI: 10.18653/v1/2025.findings-ijcnlp.25.

Zheng L, Yin L, Xie Z, Sun C, Huang J, Yu CH, Cao S, Kozyrakis C, Stoica I, Patterson DA, Barham P. 2024. SGLang: Efficient execution of structured language model programs. In: Advances in Neural Information Processing Systems 37, 62557–62583. DOI: 10.48550/arXiv.2312.07104.

Zhong Y, Liu S, Chen J, Hu J, Zhu Y, Liu X, Jin X, Zhang H. 2024. DistServe: Disaggregating prefill and decoding for goodput-optimized large language model serving. In: 18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24). Available at https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin (accessed 23 December 2026).
