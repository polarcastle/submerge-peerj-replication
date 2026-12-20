# SubMerge r6 SCI 审稿意见

## 审稿结论

**建议：小修后接收（Minor Revision）**

作者对前轮意见进行了系统而充分的修订。当前稿件已经从一个容易被理解为普遍 KV 压缩或 serving 加速方法的版本，明确收敛为**受控场景下的 prefix-first 逻辑 KV 记账原型**。修订后的标题、摘要、方法、结果、讨论和结论之间保持一致，论文主张边界清楚，读者能够准确理解方法做了什么、结果支持什么，以及哪些结论仍未建立。

本轮审阅重点放在修改完成度、论文叙事、方法呈现、结论边界和前轮问题的处理效果。按照审阅要求，本意见不评价数据集是否具有外部代表性，也不对数据集合理性作新的判断。

前轮提出的主要问题已经得到实质性处理。论文目前具备继续发表评估的完整性和清晰度，未发现需要重新开展大规模修订的实质性缺陷。

---

## 1. 对大修完成度的总体评价

本轮修订的最大优点是作者没有仅在回复信中解释限制，而是将关键边界直接写入论文主文。读者不需要查阅审稿回复或实验日志，就能够从正文中看到以下信息：

- 研究对象是逻辑 KV 表示，而非物理显存分配。
- native exact-prefix reuse 优先于压缩和跨请求共享。
- prefix eviction 之后，候选检索只负责提名，RC-PSM 只负责 policy screening。
- Value latents 和请求特定修正保持私有。
- compressed path 与 FullKV 的一致性和 compressed-arm 之间的路径一致性被明确区分。
- retrieval 是 closed-set target-recovery check，不是 open-set recall 证明。
- formal RC-PSM safety gate 未通过。
- 五轮 runtime evaluation 尚未完成。
- dense references 仍然保留。
- 当前结果不支持 physical-memory、natural-course、quality-preservation 或 production-serving 结论。

这种处理方式显著提高了论文的可信度，也避免了读者对核心比例结果产生过度外推。

---

## 2. 前轮主要问题的修订评价

### 2.1 论文定位已经清楚且前后一致

修订后的标题为：

> *SubMerge: Prefix-first logical KV accounting with policy-screened KV sharing in controlled synthetic workloads*

标题已经准确交代了方法顺序、评价口径、共享策略和工作负载范围。它没有继续使用容易暗示普遍系统收益的表达，能够正确引导读者理解全文。

摘要同样完成了定位收缩。摘要先说明 exact-prefix reuse，再说明 eviction 后的低秩共享和 policy screen，随后定义 logical representation bytes，最后主动报告 FullKV、KIVI、retrieval、RC-PSM 和 runtime 的边界。

这种摘要结构比前一版本更适合 SCI 读者，也让核心结果和限制处于同一个叙事框架中。

### 2.2 logical bytes 的定义已经足够明确

作者在 Problem Formulation and Notation 开头直接定义 logical representation bytes 包括 serialized bases、latents、correction factors 和 residual indices，并明确说明它们不等于 resident GPU allocation。

这是非常重要的修订。它解决了读者可能混淆 logical ledger、serialized storage、runtime state 和 physical memory 的问题。后续结果段落也持续使用 logical representation 或 logical bytes 的口径，概念使用比前一版本更加稳定。

### 2.3 prefix-first 方法流程已经能够被读者直接理解

方法部分新增了清晰的 routing logic 概览，明确给出四个步骤：

1. resident exact prefix 使用 native caching。
2. prefix miss 后对请求执行 independent SVD。
3. candidate index 提供候选，policy screen 决定是否允许 Key sharing 进入 logical accounting path。
4. admitted group 只共享 Key directions，Values 和 request-specific corrections 保持私有，拒绝请求回退 independent SVD。

这段流程概览有效降低了公式和算法的进入门槛。读者在阅读后续 principal-angle similarity、delta-C、residual 和 RC-PSM 细节前，已经能够形成正确的整体模型。

### 2.4 RC-PSM 的表述已经从“安全认证”正确改为 policy screen

修订稿明确写出：

> RC-PSM is an empirical policy screen, not a quality certificate.

正文和结论均进一步说明 formal 400-safe/400-unsafe gate failed，并报告与两阶段规则比较的统计结果。这个改动解决了前轮最重要的术语风险。当前稿件没有把 RC-PSM 误写成质量保证、部署安全保证或普遍优于其他判据的机制。

### 2.5 检索结果的边界已经充分披露

修订稿将检索结果明确称为 closed-set check，并说明它不是 open-set recall estimate。正文进一步说明最终检查只使用 normalized context，context/question variant 作为独立 baseline 保留，ANN coordinator 与 vLLM frozen registry 分离。

这种写法使检索模块的作用和评价范围都很清楚。读者不会把 6/6 target recovery 理解为开放世界检索性能证明。

### 2.6 FullKV、独立 SVD 和 compressed-arm agreement 已经分开

摘要、Highlights、结果和结论都明确区分了两类一致性：

- native-prefix 与 direct no-cache FullKV 的一致性。
- independent SVD、SubMerge 和 hybrid compressed paths 之间的路径一致性。

修订稿特别指出 compressed fuzzy paths 与 FullKV 之间没有 exact match，并将 reference-answer scorer 限定为固定输出诊断。这一改动避免了将 token agreement 错误解释成完整质量保持。

### 2.7 KIVI 对照的处理已经足够诚实

修订稿在摘要、Highlights、Results 和 Conclusion 中都明确说明 matched KIVI 使用更少的 prefill-state logical bytes，并不主张 SubMerge 优于量化。

这比仅把 KIVI 放在补充材料中更符合读者对公平比较的期待。当前主张已经收缩为 SubMerge 相对 independent SVD 的 incremental logical-representation effect，而不是普遍的 quality-storage superiority。

### 2.8 runtime 和 memory 限制已经进入主文

修订稿没有隐藏五轮 runtime evaluation 未完成的事实，而是在摘要、Highlights、Results、Discussion 和 Conclusions 中分别说明：

- 五轮运行时协议未完成。
- 现有完整轮次只作为 diagnostics。
- memory-gate failures 被保留。
- dense references remain allocated。
- 当前结果不支持 physical-memory 或 production-serving benefit。

从审稿角度看，这种处理比删除失败运行或只保留成功补偿更可靠。r6 将 CPU weight offload 作为显存专项诊断，且没有把它描述成完整 runtime validation，这一边界处理是恰当的。

### 2.9 长上下文质量风险已经明确呈现

修订稿在 Results、Discussion 和 Conclusion 中保留了 fixed-rank long-context quality 的负结果，并明确说明 rank 没有随上下文长度缩放。文章没有再使用可能暗示长上下文质量保持的表述。

这使读者能够正确理解单请求压缩结果和跨请求共享结果之间的关系，不会把短上下文或受控场景下的逻辑记账效果外推成长上下文质量结论。

### 2.10 D4/D5 的实验关系已经解释清楚

修订稿明确说明 D5 reuses D4 requests、source templates、independent-SVD records and outputs，D5 是 group-size sensitivity 而不是 independent replication。Table 3A 和 Fig. 5 的表注也重复了这一点。

这解决了前轮对独立证据集和 bootstrap 解释的担忧。当前读者能够理解 D4 和 D5 是同一实验家庭的两个 cohort-size 设定。

---

## 3. 论文结构和叙事评价

### 3.1 引言的研究问题更加集中

引言现在围绕一个清晰问题展开，即在 exact prefix 不再 resident 后，哪些表示部分仍然可以跨请求复用。

正文随后自然引出：

- Key 和 Value 的不同处理。
- token coordinates 与 feature directions 的分离。
- candidate retrieval 与 policy screening 的分工。
- independent compression 与 cross-request sharing 的对照关系。

这一逻辑链条完整且容易追踪。

### 3.2 方法部分的读者入口明显改善

作者在数学符号之前提供 routing overview，在 Algorithm 2 中把 native hit、candidate retrieval、prefill、layer-wise screening、fallback 和 decoding 顺序写清楚。

特别是以下信息的顺序安排较好：

1. 先说明 exact prefix 的优先级。
2. 再说明压缩和候选提名。
3. 然后说明 Key-only sharing。
4. 最后说明 residual、Value 和 decode。

这比直接进入 SVD 和 principal-angle 公式更适合跨系统、机器学习和推理优化方向的读者。

### 3.3 结果部分的证据层级更加清楚

当前结果部分已经形成较清晰的层级：

- 单请求压缩结果
- targeted shared-material results
- ablation and sensitivity
- system measurements
- threshold transfer
- long-context quality
- runtime-state and serving diagnostics
- final hybrid native-eviction experiment

读者能够区分主结果、辅助结果和诊断结果。特别是最终 hybrid experiment 被放在结果后段，并在摘要与结论中再次概括，保证了主线不会被早期历史实验完全遮蔽。

### 3.4 Discussion 对方法意义的解释是有效的

Discussion 不再只强调压缩比例，而是解释了：

- exact prefix 和 compressed candidate 代表不同 cache availability 状态。
- Key direction sharing 与 Value private storage 的分工。
- group size 和 correction cost 对收益的影响。
- logical accounting 到 serving implementation 之间的距离。

这使文章从“报告一个比例”提升为“解释一个缓存协调设计”。

### 3.5 结论克制且与正文一致

结论对以下边界作了完整回收：

- 受控 synthetic shared-document workload。
- 约 2K identical-context C1 inputs。
- controlled eviction。
- logical accounting。
- closed-set retrieval。
- RC-PSM 不是 safety guarantee。
- runtime evaluation incomplete。
- 不支持 natural-course、human-quality、long-context-quality、physical-memory 或 production-serving 结论。

结论没有出现超出正文证据范围的新主张，符合 SCI 修订稿的规范。

---

## 4. 主要优点

### 4.1 研究问题有明确的系统动机

文章没有把 exact prefix caching 与 approximate sharing 混为一谈，而是围绕 cache availability 组织系统流程。这一角度使 prefix-first coordinator、compressed candidate retention 和 policy-screened sharing 形成了统一设计。

### 4.2 方法分解清楚

Key、Value、coordinate correction、sparse residual、candidate retrieval 和 policy screen 的职责分离明确。读者可以理解哪些组件贡献 representation accounting，哪些组件保留请求私有信息。

### 4.3 主张边界高度透明

修订后的论文主动保留了负结果、失败 gate、未完成 runtime、低 compressed-path FullKV agreement 和 dense-reference limitation。这种透明性显著提升了稿件的可信度。

### 4.4 对照逻辑清楚

FullKV 用于显示压缩路径与未压缩路径的差异，independent SVD 用于隔离 sharing 的增量效果，matched KIVI 用于说明当前方法不构成量化优越性。这个对照关系在 r6 中解释得比前轮清楚。

### 4.5 可复现性叙述完整

摘要和正文都说明 released package 会重算主要 byte totals 和 layer decisions。实验协议、manifest、复现脚本和失败记录的角色在文章中交代得比较完整。

---

## 5. 仍可进行的小幅编辑

这些意见不构成实质性拒稿或大修理由，只属于投稿前的小幅编辑。

### 5.1 统一少量术语

建议全文尽量统一以下术语：

- `logical representation bytes`
- `policy screen`
- `closed-set retrieval check`
- `independent SVD`
- `direct no-cache FullKV`

避免在相邻段落中交替使用多个近义表达，以降低读者的术语记忆负担。

### 5.2 适当压缩历史实验标签

D1–D3、TQA-0、TQA-1 和 TQA-2 仍然具有记录价值，但主文中可以在首次出现时加一句总括说明，将它们归为 historical development or diagnostic records。这样能够进一步突出 r6 的 current main experiment。

### 5.3 简化 Highlights 的信息密度

Highlights 已经准确，但信息密度略高。可以保留三项核心亮点，再用一条统一边界说明概括 closed-set retrieval、policy-screen limitation、dense references 和 incomplete runtime。

### 5.4 检查排版中的公式和符号显示

从 DOCX 文本提取结果看，部分公式对象在纯文本环境中不会显示变量符号。这更像是提取工具的表现，但建议投稿前再做一次 PDF 视觉检查，确认公式、上下标、希腊字母和算法行号在最终版中均清晰可读。

### 5.5 作者信息仍需由作者最终确认

作者单位、通讯作者、ORCID、CRediT 和许可声明需要由作者本人完成最终核对。这属于投稿准备事项，不影响本文的学术修订评价。

---

## 6. 最终审稿意见

本轮修订已经实质性解决前轮提出的主要问题。作者完成了以下关键改进：

- 重新定义论文定位，使其成为受控场景下的逻辑 KV 记账原型。
- 明确区分 native prefix reuse、compressed sharing、FullKV agreement 和 compressed-arm path agreement。
- 将 RC-PSM 正确表述为 policy screen，而不是质量或安全证书。
- 明确 logical bytes 不等于 resident GPU allocation。
- 把 closed-set retrieval、KIVI 对照、低 compressed-path FullKV agreement 和 runtime 不完整性写入主文。
- 解释 D4/D5 的同请求复用关系，避免把 group-size sensitivity 当作独立重复。
- 保留负结果、失败 gate、memory-gate failure 和未完成五轮 runtime 事实。
- 使摘要、Highlights、方法、结果、讨论和结论的主张边界保持一致。

当前稿件已经达到可以被读者正确理解和进一步引用的程度。核心贡献可以被准确概括为：

> 在受控 shared-document、identical-context、native-prefix eviction 场景下，SubMerge 的 prefix-first hybrid representation 相比 prefix-only 减少 34.400292% logical representation bytes，相比 native prefix 加 independent fuzzy SVD 额外减少 2.296516%。该结果属于可复核的逻辑表示记账效果，不构成物理显存、人工质量或生产 serving 收益证明。

我建议 **小修后接收（Minor Revision）**。剩余工作主要是术语统一、历史实验标签压缩、Highlights 轻量编辑和最终排版检查，不需要新的大规模实验或结构性重写。
