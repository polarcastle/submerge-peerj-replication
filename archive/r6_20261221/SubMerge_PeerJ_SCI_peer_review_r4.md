# SCI 审稿意见

## 审稿结论

**建议：大修（Major Revision）**

稿件提出了一个 prefix-first KV cache 复用原型。系统首先复用 token-identical prefix，在 native prefix 被逐出后使用 BGE/FAISS 生成候选，再用 RC-PSM 和 Key 子空间相似性决定逐层共享。论文还包括 Key/Value 分离的低秩表示、成员系数修正和稀疏残差。

发布包的代码完整性、证据索引和数字复现性较好。当前证据可以支持一个范围较窄的工程观察。在 Qwen3.5-4B、Key/Value rank 96/128、约 2K token、同一合成文档窗口和受控 native-prefix eviction 条件下，hybrid 路径的逻辑表示字节数低于 prefix-only 和 native prefix 加独立 fuzzy SVD 的对照。证据尚不足以支持自然课程流量有效性、人工任务质量保持、物理显存节省、吞吐提升、RC-PSM 安全性或生产部署收益。

建议作者将稿件明确定位为受控合成工作负载上的逻辑 KV 表示原型，并按下列意见修订。当前版本不适合直接接收。

---

## 1. 材料检查与复现结果

我检查了主文、Supplementary Information、Theoretical Supplemental Article S1、r4 审稿回复、源代码、测试、复现脚本、混合实验协议和原始证据。

当前环境中的检查结果如下：

- `verify_package.py` 通过，850 个 manifest 文件的 SHA-256 校验通过。
- 424 个 JSON 和 87 个 JSONL 文件解析通过。
- `reproduce_hybrid_result.py`、`reproduce_multisource_result.py`、`reproduce_auxiliary_result.py` 和 `reproduce_core_result.py` 均通过。
- 当前沙箱重新运行得到 **433 passed, 8 skipped**。
- 发布包记录的 r4 结果为本机 **438 passed, 3 skipped**，远程 **440 passed, 1 skipped**。

复现确认了以下结果：

- hybrid 相对 prefix-only 的逻辑字节下降为 **34.400292%**。
- hybrid 相对 native prefix 加独立 fuzzy SVD 的额外下降为 **2.296516%**。
- 6/6 fuzzy cohort 至少合并一层，共合并 23 个成员层。
- prefix 路径与 native 输出 token IDs 在 6/6 请求中一致。
- fuzzy 路径与 SubMerge-only 输出 token IDs 在 12/12 请求中一致。
- canonicalized context-only retrieval 的 top-1 和 recall@8 均为 6/6。
- hybrid/prefix request-throughput ratio 为 **0.568635**。
- hybrid 的 TPOT p50 为 **60.457 ms**，prefix-only 为 **30.044 ms**。
- hybrid 的 TTFT p50 为 **624.846 ms**，prefix-only 为 **313.725 ms**。

这些检查支持发布包内部记录的一致性，但没有证明物理显存释放或生产性能收益。

---

# 2. 主要问题

## 2.1 主要结果来自单一确定性合成生成器

12 个“文档”由同一个确定性模板生成器产生，共享相同的结构、段落模式、证据句位置、问题模板和答案生成逻辑。记录中 `n_reviews=0`，没有人工审核或双人评分。

因此，D4、D5 和 r4 hybrid 结果只能描述该生成器内部的变化，不能估计真实课程、自然文档或真实请求分布中的不确定性。12 个模板实例不等于 12 个独立外部来源。

建议：

- 在标题、摘要、表题、图注和结论中统一使用 `deterministic synthetic-template documents from one generator`。
- 将 bootstrap 区间统一称为 `within-generator percentile bootstrap interval`。
- 明确区间不覆盖生成器选择、自然文档分布、课程分布或人工评分不确定性。
- 若保留 `shared-course question answering` 应用场景，应补充多个真实课程、独立文本来源和人工审核。

## 2.2 r4 主结果是高度受控的 identical shared-context 实验

主要正结果同时依赖以下条件：Qwen3.5-4B、8 个 full-attention layers、rank 96/128、约 2K token 输入、同一文档的同一 evidence-covering context、仅改变问题、人工调用 `Scheduler.reset_prefix_cache()`、6 个 fuzzy cohort 和固定 128-token 输出。

这些条件会提高 Key 子空间重复和合并机会。该实验可以验证指定构造中的账本行为，不能代表一般的非 prefix 请求。摘要、Highlights、Table 3、Fig. 5 和 Conclusion 应明确注明 C1 prefix/prefix、identical shared context、2,048-token construction target、实际 2,020–2,024 chat tokens、controlled eviction 和 one synthetic generator。

## 2.3 retrieval 结果是 closed-set 检查，不能支持一般召回结论

FAISS index 使用了与实验目标相同的 12 个 synthetic-template prompt identities。目标成员已经存在于索引覆盖集合中，context-only canonicalization 还移除了初始 instruction marker。6/6 top-1 因而主要说明当前闭集上的检索可行。

发布包还记录了原始 context/question baseline 的 top-1 为 0/6、top-8 为 4/6，canonicalized context-only 版本为 6/6，10,000-vector synthetic test 的 recall@10 为 0.506。BGE encoding 总耗时为 2.950 s，被排除在 0.458 ms query latency 之外。

建议增加完全 disjoint 的 index-build、calibration 和 test 文档，执行 leave-one-document-out 或 leave-one-template-out 检索，并报告候选召回、误召回、候选数量、RC-PSM 过滤后的最终覆盖率以及包含 embedding 的端到端延迟。无法补充时，应把 6/6 结果称为 `closed-set candidate retrieval check`。

## 2.4 RC-PSM 的“认证”表述超出证据范围

风险比较记录了 1,233 个 frozen test pairs，其中 safe 仅 298 个，unsafe 为 935 个，预设的 400-safe 和 400-unsafe gate 均未通过。RC-PSM 相比两阶段判据的 McNemar 检验为 `p = 0.383310`，safe-recall 和 false-merge-rate 差异区间均跨越零。

因此 RC-PSM 是冻结的策略筛选器，不是已经验证的安全保证。建议将 `certify` 或 `certification` 改为 `policy screening`、`frozen merge mask` 或等价术语，在摘要和结论中注明 formal safety gate 未通过，并报告每个 r4 layer 的 similarity、projection residual、阈值、拒绝原因和正收益判断。还应说明阈值 calibration split 是否与当前 12 文档存在文档或模板重叠。

## 2.5 logical bytes 不等于实际运行时存储

`merge_member()` 生成 delta-C 因子、稀疏 Key residual、row indices、Value latent 和 private Value basis，但当前 vLLM runtime 使用带零行的 dense residual tensor，且 dense references 仍然保留。861,032,256 B 是可序列化逻辑账本，不是 GPU allocator 中实际释放的存储，也不是实际 KV read traffic。

建议补充 dense-reference release、逐 tensor allocated/reserved/resident memory、block occupancy、KV read traffic 和真实 compressed-residual decode kernel。若暂时无法实现，应将系统定位为 offline logical accounting prototype，并把所有显存、容量和 serving 表述限制为 logical representation accounting。

## 2.6 r4 runtime 结果显示当前系统变慢

| 指标 | Prefix-only | Hybrid |
|---|---:|---:|
| TTFT p50 | 313.725 ms | 624.846 ms |
| TPOT p50 | 30.044 ms | 60.457 ms |
| 请求吞吐 | 0.2458 req/s | 0.1397 req/s |
| whole-card peak | 13,960 MiB | 14,270 MiB |

当前 hybrid 路径增加了 TTFT 和 TPOT，吞吐低于 prefix-only。早期 D2 也记录 active/native throughput 为 0.503×，cohort/independent throughput 为 0.893073。

这不否定逻辑字节账本，但要求作者把系统贡献限定为 representation accounting 和 cache coordination prototype。若保留 serving-system 定位，应补充至少 3–5 轮交错重复、多种 concurrency 和 context length、p95/p99 latency、SLO goodput，以及 BGE、SVD、basis comparison、residual selection、RoPE reconstruction 和 memory copy 的端到端时间分解。

## 2.7 缺少同一 hybrid 场景下的强基线

主 hybrid 实验没有在同一请求、长度、输出和 eviction 协议下运行 KIVI 或其他成熟量化基线。已发布的 D4/D5 matched KIVI 结果显示：

- KIVI-2 logical bytes：**621,293,568**
- KIVI-4 logical bytes：**1,015,173,120**
- SubMerge D4 logical bytes：**1,519,855,504**
- SubMerge D5 logical bytes：**1,480,851,652**
- KIVI-4 QA-F1：**0.845604**
- SubMerge QA-F1：**0.819444**

这些结果不支持 SubMerge 在质量—逻辑字节折中上具有普遍优势。建议把 matched KIVI 放入主比较，或删除方法优越性表述。

## 2.8 质量结果需要直接呈现

r4 fuzzy 请求的 reference-answer scorer 为 prefix-only 0.100289、SubMerge-only 0.046696、hybrid 0.046696。hybrid 的固定输出 scorer 低于 prefix-only。当前 fuzzy output 只与 SubMerge-only 比较，prefix output 只与 native prefix 比较，因此 path agreement 不能证明与 FullKV 的任务输出一致。

建议对全部 18 个请求同时报告 FullKV、native prefix、independent SVD、SubMerge-only 和 hybrid 的 exact token agreement、token-F1、reference-answer scorer，并进行人工抽样审核。无法人工审核时，应将这些指标命名为 synthetic reference-answer token-overlap diagnostics，避免使用质量保持或非劣效表述。

## 2.9 长上下文实验暴露固定 rank 的质量风险

Qwen2.5-3B 全上下文 Qasper 结果为 FullKV QA-F1 0.370308、continuous SVD 0.238349，差值 −0.131959，95% 区间为 [-0.177063, -0.089292]，exact token match 为 87/200，consistency floor 未通过。2,048-token 截断协议的差值为 −0.031275。两套协议的 output cap 和停止规则不同，不能做严格长度因果比较，但结果已经显示固定 rank 96/128 存在明显长上下文质量风险。

建议增加统一 output cap、停止规则、样本顺序和 rank 的长度对照，测试 rank 随 context length 的缩放，并对 hybrid 路径单独进行长上下文评估。

## 2.10 单模型、单 GPU 和 dequantized weights 限制外部有效性

主要结果来自单个 Qwen3.5-4B、单张 RTX 5080、CUDA 12.8、offline dequantized FP8 weights 和一种 hybrid architecture，仅 8 层产生 growing KV cache。其他模型的检查属于不同任务和样本范围，不能构成匹配的跨模型泛化矩阵。

建议提供 FP8 到 BF16 的完整转换和校验流程，报告 dequantized 与官方 BF16 checkpoint 的输出差异，至少在两个结构不同的 full-attention 模型上运行相同协议，并将当前结论标为 architecture-specific。

---

# 3. 理论部分评价

## 3.1 Theorem 1 是条件结果，实验支持不足

Theorem 1 依赖 `M_b = M_a + E`、正的截断 spectral gap 和 `||E||_2 < delta`。在这些条件下，principal-subspace stability bound 的形式基本清楚，但作者没有保存足够的 per-layer/per-head second moments、delta 和 E，因而无法估计实际样本满足条件的比例。建议将其明确标为 conditional perturbation lemma，避免将它表述为实验质量保证。

## 3.2 Theorem 2 只覆盖共享投影误差

Theorem 2 只分析 Key 投影到共享 basis 的 logit 和 attention output error，没有覆盖初始 Key SVD truncation、delta-C 低秩重构、稀疏 residual 选择、Value SVD、Value basis 误差、RoPE reconstruction、GDN recurrent state、运行时量化和 BF16 roundoff。32 个 real-tensor checks 只能支持一个 same-document、512-token、rank 96 条件下的局部 projection bound，不能证明完整 SubMerge path 的端到端误差上界。

## 3.3 数学记号需要修正

论文将 principal-angle similarity 写成 `s in [0,1)`。两个子空间完全相同时 `s = 1`，因此应改为 `s in [0,1]`。

---

# 4. 统计与实验设计问题

## 4.1 D4 和 D5 不是独立证据集

D4 和 D5 使用相同的 48 个请求、相同文档、模型输出和独立 SVD 结果。D5 只改变 cohort grouping，从 pair 变为 group of four。因此 3.074871% 和 5.562248% 应被视为同一实验家庭中的 group-size sensitivity，而不是两次独立验证。

Table 3 和 Fig. 5 应将 D5 标为 `same-request group-size sensitivity`，不能把两个结果相加。

## 4.2 bootstrap 区间需要统一解释

cluster bootstrap 的 12 个 cluster 都来自同一确定性生成器。它可以描述模板实例间的变化，不能解释为自然总体置信区间。每个表注应说明 cluster 数量、单一生成器来源，以及区间不覆盖自然文档、课程、任务分布和人工正确性。

## 4.3 runtime 缺少统计重复

r4 runtime 数字来自单次短进程采样，whole-card peak 也是短时过程中的一次最大采样值，不能代表稳定容量或运行间方差。建议至少完成 5 次交错重复，并报告均值、标准差、中位数、p95/p99 和区间估计。

---

# 5. 可重复性和发布问题

发布包的 hash、结构化记录和 CPU 测试表现较好，但仍有以下问题：

1. 当前工作版本没有新的 immutable tag、release 或 DOI。
2. 公共仓库 v1.0.2 是较早基线，不是当前 r4 工作树。
3. TQA 数据的 CC BY-SA 与 CC BY-NC 3.0 信息仍存在冲突。
4. 模型权重和部分外部数据不在发布包中，GPU 复现实验依赖作者指定环境。
5. README 需要继续区分本机、远程和沙箱测试计数。
6. 作者 ORCID、通讯作者信息和贡献声明需要最终核对。

投稿前应将确切主文、SI、代码、证据、环境文件和 manifest 保存为同一个不可变版本，并提供 DOI 或等价的长期归档地址。

---

# 6. 优先修订事项

## 必须修改

1. 将主要结果限定为单一 synthetic generator 和 C1 identical shared-context workload。
2. 将 r4 retrieval 改称 closed-set retrieval check，或补充 disjoint held-out retrieval。
3. 将 RC-PSM 从安全认证改称 frozen policy screening，并公开未通过的 formal gate。
4. 明确逻辑字节与物理内存的差异。
5. 在主文加入 r4 的质量结果和与 FullKV 的直接比较。
6. 将 matched KIVI 放入主要比较，或删除方法优越性表述。
7. 增加重复 runtime 统计。
8. 修正 `s in [0,1)` 为 `s in [0,1]`。
9. 统一 D4/D5 的 within-generator bootstrap terminology。
10. 创建与当前工作树对应的 immutable release 或 DOI。

## 强烈建议

1. 增加真实课程或自然文档，并进行人工答案审核。
2. 增加跨模型和跨架构实验。
3. 实现 dense reference release 和 compressed residual kernel。
4. 报告 embedding、SVD、screening、reconstruction 和 decoding 的端到端开销。
5. 增加 512、2K、4K、8K 和更长上下文的 rank scaling。
6. 对 retrieval、RC-PSM 和 merged output 做 leave-one-document-out 测试。
7. 为主要质量和性能数字提供统计区间。

---

# 7. 最终评价

稿件的代码组织、证据索引、失败结果保留和逻辑字节复现做得较好。当前最可信的结论是：

> 在 Qwen3.5-4B、rank 96/128、约 2K token、同一合成文档窗口和受控 native-prefix eviction 条件下，prefix-first hybrid prototype 相比 prefix-only 产生了 34.400292% 的逻辑表示字节下降，相比 native prefix 加独立 fuzzy SVD 产生了 2.296516% 的额外逻辑字节下降。该结果伴随较高的 TTFT/TPOT，且 dense references 仍然保留。

当前证据尚未建立：

- 自然课程或真实流量有效性
- 人工答案质量保持
- 长上下文质量保持
- 物理显存节省
- 稳定 serving capacity
- 吞吐或 SLO 改善
- RC-PSM 的安全优势
- 相对 KIVI 或其他成熟 KV 方法的普遍优势

因此建议 **Major Revision**。修订重点应放在缩小主张范围、加强独立数据和 matched baselines、补充实际运行时验证，并清楚区分逻辑账本原型与可部署 serving 系统。
