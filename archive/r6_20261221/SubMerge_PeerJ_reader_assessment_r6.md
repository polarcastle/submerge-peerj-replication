# SubMerge r6 读者视角评价

## 评价范围

本文只从普通 SCI 读者的阅读体验出发，评价稿件的定位、叙事、结构、术语、信息密度和说服力，不核对实验数据，也不重新评价实验结果的统计有效性。

## 总体阅读印象

r6 已经明显改善。文章现在不再给人“结果先行、边界后来补充”的感觉，而是从标题、摘要到结论都明确说明这是一个**受控合成工作负载上的逻辑 KV 记账原型**。读者能够较早知道研究对象、适用范围和不能推出的结论，整体可信度比之前高很多。

目前稿件传达出的核心故事是：

> SubMerge 是一个 prefix-first 的 KV 表示和缓存协调原型。它优先使用原生 prefix cache，在 prefix 被逐出后，通过候选检索和策略筛选尝试复用压缩后的 Key 子空间，并以逻辑字节账本评估复用效果。

这个主线已经可以被读者理解。论文不再像是在证明一种普遍有效的 KV 压缩方法，而是在展示一个边界清楚的系统设计和受控实验原型。

## 做得比较好的地方

### 1. 标题和摘要准确表达了论文定位

标题中的 `Prefix-first`、`logical KV accounting`、`policy-screened cohorts` 和 `controlled synthetic workloads` 已经把方法、评价口径和实验边界交代清楚。读者不会自然地把文章理解成生产系统性能论文或自然课程 QA 论文。

摘要的叙述顺序也比较合理：

1. 先说明 native prefix 和压缩候选的关系。
2. 再说明 RC-PSM 的作用。
3. 接着交代工作负载和模型条件。
4. 然后给出核心逻辑字节结果。
5. 最后明确 retrieval、FullKV、质量、安全筛选和 runtime 的限制。

以下表述对读者尤其有帮助：

- `closed-set check, not an open-set recall estimate`
- `the formal RC-PSM safety gate failed`
- `Dense references remain allocated`
- `without claiming natural-course, physical-memory, quality-preservation or production-serving benefits`

这些表述降低了读者误读数字的可能性。

### 2. “核心成果”和“研究边界”的关系处理得比较成熟

读者现在能够区分三个层次：

- 核心成果是逻辑字节记账效果。
- token agreement 是路径一致性检查。
- runtime、物理显存、自然课程质量和生产收益仍然没有建立。

文章不再把所有结果混在“压缩有效”这一句话中。结论部分尤其清楚，能够回答读者最关心的三个问题：方法做了什么、在哪个范围内有效、哪些结论不能从当前文章推出。

### 3. 主实验场景交代得足够具体

文章明确写出：

- 12 个 synthetic-template documents
- one generator
- C1 prefix/prefix
- identical shared contexts
- 2,048-token construction target
- 2,020–2,024 actual chat tokens
- Qwen3.5-4B
- rank 96/128
- controlled native-prefix resets

这使主结果具有可理解的上下文，不再像脱离实验设置的单独比例数字。

### 4. 结论适合作为投稿稿件的收束

结论不是简单重复“节省了多少字节”，而是将结果放回正确的研究层次中。读者读完后会得到一个准确判断：

- 这是一个 logical KV accounting prototype。
- 当前结果只覆盖指定模型、长度和共享上下文。
- 代码和账本可以复核。
- 物理内存和生产性能仍然是未来工作。

这种收束方式符合工程原型论文的读者预期。

---

# 仍然影响阅读效果的地方

## 1. 历史实验档案过多进入主叙事

从读者角度看，文章最大的阅读负担不是方法本身，而是同时出现了很多实验标识：

- D1、D2、D3、D4、D5
- TQA-0、TQA-1、TQA-2
- C1、C2、C3、C6、C8
- r4、r5、r6
- CPU offload
- review4 closure

这些名称对作者和审稿人有追踪价值，但普通读者很难在第一次阅读时建立完整的层级关系。Table 3B 将历史开发实验、TQA pilot、vLLM 集成和当前主结果放在同一视觉区域，也会打断主线。

建议在主文中使用三层结构：

1. **Current main result**

   r6 controlled prefix-first hybrid experiment

2. **Supporting evidence**

   D4/D5、C2/C3、KIVI comparison、retrieval 和 token agreement

3. **Historical or diagnostic evidence**

   D1/D2/D3、TQA-0/TQA-1/TQA-2、partial runtime 和 memory diagnostics

历史标识可以保留在表格和补充材料中，但主文首次出现时应先用自然语言说明其功能。例如：

> The current main experiment evaluates the prefix-first hybrid path. Earlier D1–D3 records are retained as development and integration diagnostics.

这样读者不需要先掌握项目历史才能理解当前论文。

## 2. “现在最重要的结果”仍然不够突出

文章现在很诚实，但限制信息数量较多，削弱了读者对核心贡献的记忆。读者读完摘要后，最好只需要记住三件事：

1. 原生 prefix 优先。
2. prefix 逐出后尝试压缩候选共享。
3. 在受控合成场景中，逻辑字节相对 prefix-only 减少 34.400292%，相对 native prefix 加独立 fuzzy SVD 额外减少 2.296516%。

当前摘要和引言还让读者同时记住 18 requests、23 merged member layers、18/18 token agreement、0/12 FullKV exact matches、KIVI、retrieval、RC-PSM gate、dense references、runtime increase 和 natural-course limitation。信息都重要，但首轮阅读密度偏高。

建议保留所有信息，同时减少摘要中的并列项目，把部分内容移到结果段落第一段或限制段落。

## 3. 引言逻辑清楚，但篇幅略长并且有限定重复

引言的直觉例子很好地解释了为什么“相同内容”不等于“可以直接复制 KV”。这是全文最适合普通读者的部分。

但后半段多次重复以下观点：

- 不是一般 non-prefix prompts。
- 不是自然课程流量。
- 不是物理显存节省。
- 不是生产 serving 收益。
- 只支持 evaluated hybrid setting。

单独看每一处都合理，连续阅读时会显得过于防御性。建议引言只保留一次完整边界说明，后文使用较短的指代，在 Results 的 protocol 段落给出完整限定，结论再简要回收。

## 4. 方法部分首次进入的认知负担偏高

读者需要同时理解：

- pre-RoPE Key
- Value latent
- right singular basis
- principal angles
- shared basis
- delta-C
- sparse residual
- protected rows
- RC-PSM
- candidate index
- native reset
- state ID
- dense reference

这些概念单独都能理解，连在一起时负担较大。建议在 Section 3 开头增加一个非常短的 reader roadmap：

1. exact prefix hit 直接走 native path。
2. prefix miss 后对请求做独立 SVD。
3. 检索只负责提供候选，policy screen 决定是否共享。
4. 共享只发生在 Key 方向，Value 和请求差异保持私有。

这四句话会降低后面公式和算法的进入门槛。

## 5. `logical bytes` 的直观定义可以更早出现

读者会看到 `logical KV bytes`、`logical representation`、`logical ledger`、`logical storage`、`serialized logical bytes`、`physical memory`、`dense reference` 和 `runtime residual` 等术语。虽然文中都有解释，但第一次阅读时仍容易疑惑论文到底测量了什么。

建议在摘要之后或 Section 3.1 第一段增加一句正式定义：

> In this paper, logical bytes denote the serialized components required by the proposed representation, including amortized bases, latents, correction factors and residual indices. They do not denote resident GPU allocation.

后文尽量统一使用 `logical representation bytes`，减少 `logical bytes`、`logical storage` 和 `logical ledger` 的频繁切换。

## 6. `screening` 已经比 `certification` 好，但仍可进一步固定含义

r6 已经把 RC-PSM 改成了 `policy screen`，这是明显改善。不过全文仍保留一些容易产生强保证联想的表达，例如 `frozen RC-PSM masks`、`screening`、`admission` 和 `layer decisions`。

建议在第一次定义 RC-PSM 时直接写：

> RC-PSM is an empirical policy screen used to decide whether a layer may enter the logical accounting path. It is not a quality certificate.

这样读者在后文看到 `admitted layers` 时，不会误解为这些层已经获得了模型质量保证。

## 7. Table 3A 是最重要的表，可进一步提升可读性

Table 3A 同时包含主要结果、实验条件、模板来源、逻辑字节、PBI、QA-F1 和 token agreement，内容完整但表头较密集。

从读者角度，列顺序可以改为：

1. Design
2. Context condition
3. Requests/cohorts
4. Independent SVD bytes
5. SubMerge bytes
6. Saving
7. Output agreement

`Source templates` 和 PBI 可以保留，但放到表注或辅助列中。当前 `Design / condition` 一列承载的信息较多，读者需要在长单元格中寻找 C1、identical context 和 group-size sensitivity。

## 8. 主结果和限制有时放在同一段

例如 D4/D5 段落先报告逻辑字节，再连续说明同一生成器、不是总体区间、没有人工审核、不能说明非劣效、FullKV 不完全一致和不能说明 teaching quality。限制都应该保留，但主结果刚出现就被多项限定打断，重点不够鲜明。

建议采用两段结构：

- 第一段只解释主结果和它回答的问题。
- 第二段使用 `Interpretation boundary` 之类的首句，集中说明它不回答的问题。

这样既不会隐藏限制，也不会让主结果在句法上被限制信息打断。

## 9. Discussion 稳健，但与 Results 的限制重复

Discussion 能够解释：

- 为什么 prefix-first 有意义。
- 为什么共享 Key 方向仍然需要成员修正。
- 为什么 group size 影响结果。
- 为什么 logical bytes 不等于 serving gain。

这些解释是有价值的。但 Discussion 也再次重复 runtime、retrieval、dense reference 和自然流量限制，读者会感觉它主要在重新审阅实验限制，而不是帮助理解方法意义。

建议 Discussion 集中回答三个问题：

1. SubMerge 解决了哪一种 cache availability problem。
2. 为什么 Key-only sharing 的增量收益受到 private Value 的限制。
3. 该设计未来需要什么系统实现，才能从 logical accounting 走向 serving。

具体实验限制保留一段即可，避免与 Section 4.10 和 Conclusion 重复。

---

# 阅读流程方面的建议

## 首次阅读时最容易产生的疑问

普通读者大概率会依次产生以下问题：

1. SubMerge 与普通 prefix caching 的差异是什么？
2. prefix 被逐出后，系统到底保存了什么？
3. 检索候选是否直接决定合并？
4. 合并后哪个部分共享，哪个部分私有？
5. 34.400292% 是什么类型的节省？
6. 这个节省是否意味着 GPU 显存或吞吐改善？
7. 当前结果是否来自真实课程或真实请求？
8. 这个方法是否优于量化？

稿件已经回答了第 5–8 个问题，但第 1–4 个问题最好在 Figure 1 和 Section 3 开头用更简洁的流程说明直接回答。

## 建议增加一个简短的流程概览

可以在引言末尾或 Section 3 开头增加如下文字：

> SubMerge has three routing outcomes. A resident exact prefix uses native caching. After a prefix miss, the request is independently compressed and the candidate index proposes prior compressed states. The policy screen may share the Key basis and store member corrections, while Values remain request-private. If screening fails or accounting is non-positive, the request keeps independent SVD storage.

这段文字能让读者在进入公式前先建立整体模型。

---

# 对标题、摘要和结论的具体评价

## 标题

目前标题准确，但略偏工程记账术语。`logical KV accounting` 对缓存和系统研究读者清楚，对一般机器学习读者稍微抽象。当前标题不会夸大，保留也可以。若希望更易读，可以将 `policy-screened cohorts` 换成更直观的 `policy-screened KV sharing`。这属于风格选择，不是必须修改。

## 摘要

摘要已经达到“读者不会误解主要结论”的水平。主要问题是信息密度偏高。建议只做轻微压缩，不必重新设计。可以减少具体 reset 数量和多个并列否定性限定，把这些内容留给 Results 和 Conclusion。

## Highlights

Highlights 现在非常透明，但更像审稿回复摘要，不像面向读者的文章亮点。它同时包含主要数字、FullKV 对照、KIVI 对照、retrieval 限定、RC-PSM gate failure、memory-gate failures 和 dense-reference limitation。

建议保留三条正向亮点，再增加一条统一的边界说明，不要在每一条中都加入限制。

## 结论

结论是全文最成熟的部分之一。它给出了结果，也清楚说明了：

- 这是 controlled synthetic workload。
- 这是 logical accounting。
- retrieval 是 closed-set check。
- RC-PSM 不是 safety guarantee。
- runtime evaluation incomplete。
- 不支持 natural-course、human-quality、physical-memory 或 production-serving 结论。

从读者角度，结论已经足够稳健，建议只做语言压缩，不需要继续增加限制。

---

# 作为读者的最终评价

从纯阅读效果看，当前 r6 已经可以被读者正确理解，不需要依赖审稿回复或实验日志才能知道论文在主张什么。核心成果也已经从大量历史实验中凸显出来：

> 在受控共享文档和 native-prefix eviction 场景下，SubMerge 的 prefix-first hybrid 表示相对 prefix-only 减少 34.400292% 逻辑字节，相对 native prefix 加独立 fuzzy SVD 额外减少 2.296516%。

文章当前最需要的不是继续增加限制性内容，而是进一步减少历史实验标签和重复免责声明，让读者更快抓住这一条主线。

| 维度 | 读者视角评价 |
|---|---|
| 研究定位 | 清楚 |
| 核心故事 | 成立 |
| 方法流程 | 可以理解，但首次阅读负担偏高 |
| 摘要 | 准确，但信息过密 |
| 结果叙事 | 透明，但主结果和历史诊断混杂 |
| 讨论 | 稳健，但重复限制较多 |
| 结论 | 清楚、克制、适合投稿 |
| 总体阅读效果 | 已达到可读、可信、边界明确的水平 |

如果只做一轮面向读者的润色，建议优先处理三件事：

1. 在 Section 3 开头增加四句流程概览。
2. 把 D1–D3、TQA-0/1/2 和历史 runtime 诊断从主叙事中进一步降级。
3. 将摘要和 Highlights 各压缩约 15%–20%，让核心成果更突出。
