# 远程主机测试说明

本文档说明如何在远程 GPU 主机上验证 SubMerge 发布包。本文档仅提供操作步骤，不代表这些测试已经在远程主机执行或通过。测试人员应保存实际命令、控制台输出和结果文件，并据实填写测试结论。

## 1. 主机与目录

- 远程主机：`msi@192.168.1.32`
- 远程项目根目录：`/home/msi/llm_svd`
- 本地发布包：`/home/lxy/llm_svd/dist/SubMerge_PeerJ_replication/`
- 远程发布包目标目录：`/home/msi/llm_svd/dist/SubMerge_PeerJ_replication/`
- CPU/审计环境：`/home/msi/llm_svd/.venv/bin/python`
- vLLM 环境：`/home/msi/llm_svd/.venv-vllm/bin/python`
- GPU：NVIDIA RTX 5080 16GB；告警线 14336 MiB，红线 16384 MiB。

## 2. 同步发布包

在本地项目根目录执行：

```bash
cd /home/lxy/llm_svd
rsync -av \
  --exclude '__pycache__/' \
  --exclude '.pytest_cache/' \
  --exclude '.venv*/' \
  dist/SubMerge_PeerJ_replication/ \
  msi@192.168.1.32:/home/msi/llm_svd/dist/SubMerge_PeerJ_replication/
```

不使用 `--delete`。模型权重、第三方数据缓存、`feature_cache/`、`*.pt` 和 `*.npy` 不由该命令同步。

## 3. 干净环境安装与 CPU 验证

在远程主机创建独立临时环境。若 Python 3.12 不在默认 `PATH`，应使用远程主机已有的 Python 3.12 可执行文件。

```bash
ssh msi@192.168.1.32
cd /home/msi/llm_svd/dist/SubMerge_PeerJ_replication
python3.12 -m venv /tmp/submerge-release-venv
/tmp/submerge-release-venv/bin/python -m pip install --upgrade pip
/tmp/submerge-release-venv/bin/python -m pip install -e .
/tmp/submerge-release-venv/bin/python -m pip install -r requirements-test.txt
```

依次执行并保存输出：

```bash
cd /home/msi/llm_svd/dist/SubMerge_PeerJ_replication
/tmp/submerge-release-venv/bin/python reproduce_core_result.py
/tmp/submerge-release-venv/bin/python reproduce_a1_design_space.py
/tmp/submerge-release-venv/bin/python reproduce_threshold_transfer.py
/tmp/submerge-release-venv/bin/python reproduce_threshold_strata.py
/tmp/submerge-release-venv/bin/python reproduce_model_matrix.py
/tmp/submerge-release-venv/bin/python reproduce_theory_checks.py
/tmp/submerge-release-venv/bin/python reproduce_accounting_examples.py
/tmp/submerge-release-venv/bin/python reproduce_risk_comparison.py
/tmp/submerge-release-venv/bin/python reproduce_multisource_result.py
/tmp/submerge-release-venv/bin/python reproduce_auxiliary_result.py
/tmp/submerge-release-venv/bin/python -m pytest -q
/tmp/submerge-release-venv/bin/python verify_package.py
sha256sum -c manifest.sha256
```

六个核心复现脚本均应输出对应的 `PASS`。完整测试应记录实际的通过、跳过和失败数量；不得将历史测试结果写成当前发布包的结果。若出现收集错误，应先修复包结构或缺失模块，再重新从干净环境执行全部命令。

测试后清理临时环境和测试副作用：

```bash
rm -rf /tmp/submerge-release-venv
find . -type d -name '__pycache__' -prune -exec rm -rf {} +
rm -rf .pytest_cache
```

## 4. GPU 测试范围

以下项目需要在 GPU 主机单独执行并记录实际结果：

- Qwen 模型加载、BF16 推理和贪婪解码。
- pre-RoPE Key/Value SVD 压缩与输出一致性检查。
- dense/native、continuous SVD、release 和 merge 各臂的对照。
- 物理峰值显存、分配器统计、TTFT、TPOT、尾延迟、稳态吞吐和 SLO goodput。
- 不同输入长度、rank、group size、eta 和并发度下的时间与显存扫描。

GPU 测试使用 `.venv-vllm/bin/python`，具体实验入口见 `scripts/`。每次实验必须记录脚本名称、完整参数、模型版本、数据版本、随机种子、输出目录和 Git commit。

## 5. GPU 安全与协议约束

1. 同一时刻只允许一个 vLLM 引擎占卡。每臂结束后确认 GPU 占用回到约 34 MiB，再启动下一臂。
2. 质量协议使用串行 `max_num_seqs=1`、BF16、`torch.inference_mode()` 和贪婪解码。
3. 所有生成臂统一使用 `apply_chat_template` 和 `enable_thinking=False`。
4. 长上下文测试使用 `PYTORCH_NO_CUDA_MEMORY_CACHING=1`、`gpu_memory_utilization=0.46`、`max_model_len=22208`，并显式记录 `cuda_allocator_env`。
5. 超过 14336 MiB 时只降低并发、cohort 或 micro-batch；不得放宽既定质量门槛、风险阈值或样本集。
6. chunked prefill 只能作为单独冻结的协议变更，不得在同一对照中悄然启用。
7. 失败目录、错误日志、负结果和协议偏差均须保留，并写入远程 `results_rev7/NOTES.md`。

## 6. 审稿意见要求的新增实验协议

以下实验用于补足当前稿件的证据缺口。它们尚未通过本说明文件执行，只有实际输出满足协议后才可写入论文。

### 6.1 严格等长的上下文质量对照

- 使用同一批 Qasper 样本、相同样本顺序、rank 96/128、贪婪解码、聊天模板和停止规则。
- 所有长度臂统一输出上限为 128 token，并统一 EOS 处理；不得让长度臂使用不同输出预算。
- 长度条件可设为 2048、4096、8192 和原始完整输入；截断位置策略必须在所有臂中一致。
- 每个样本保存 FullKV 与 SVD 的 QA-F1、token-F1、exact match、输出 token 数和是否达到 0.90 一致性。
- 按文档和输入长度给出配对差值、bootstrap 95% CI、一致性通过率及实际逻辑字节。

### 6.2 正交消融与统计重复

- 在相同 rank、数据和实现下交叉设置层分配（uniform/greedy）与 Value basis（private/calibrated global），形成完整因子矩阵。
- A1 使用多个独立随机种子或独立 WikiText 分片，报告均值、标准差和 bootstrap 区间，保留所有点。
- 加入至少一个近期 KV 压缩基线，并统一输入、输出上限、停止规则、评分器和逻辑/物理记账。

### 6.3 dense 释放与端到端 serving

- 分别记录 dense reference retained 与真正释放后的 GPU 时间序列、PyTorch allocated/reserved、整卡峰值和可调度块数。
- 在同一稳态负载下测量 prefill、SVD/eigh、embedding/ANN、basis 比较、残差选择、decode 重构、RoPE 和复制开销。
- 扫描 T、rank、group size、eta 和并发度，记录 TTFT、TPOT、尾延迟、稳态吞吐和 SLO goodput。
- serving 至少进行五轮交错重复，报告中位数、离散程度和适当 bootstrap 区间；保留失败与 OOM 臂。

### 6.4 理论条件与真实编码器边界

- 对每层每头保存 δ、||E||₂、σ_perp 和 e<δ 的布尔结果，报告分布与违反比例。
- 覆盖不同 rank、文档、长度和模型；相似度主夹角分数不得替代投影残差。
- 为不同长度 member、前缀插入导致的行移位和超出 master 的 tail 分别保存测试样例、重构误差和实际字节。

### 6.5 外部有效性

- 使用自然请求或至少独立文档、不同问题生成器、不同共享比例和 group size 做外部验证。
- 在标准全注意力模型及不同 GQA/MQA 配置上运行一致的质量、逻辑存储和 serving 矩阵。
- 不上传第三方模型、数据缓存或实验结果；仅记录合法上游来源、版本、哈希和许可证。

所有新实验写入新的 `results_rev7/` 子目录，并在 `NOTES.md` 中记录协议、完整输出和负结果。

### 6.6 CourseQA-v1 实验入口

- 输入源目录必须包含 `documents.jsonl`、`questions.jsonl` 和 `reviews.jsonl`。正式集按 `course_id` 分为 development/calibration/validation/test，并加入独立 external；每门课程至少四个文档，每题两名不同教师或助教批准。`rev7_course_qa_prepare.py --formal` 强制这些门槛。
- 所有上下文长度由 tokenizer offset 保留答案证据；运行 `rev7_course_qa_audit.py --model <实际模型>` 检查课程隔离、prompt 哈希、证据保留和主样本覆盖。draft/synthetic/TQA pilot 的 `formal_claim_allowed=false`。
- `rev7_course_qa_prepare.py --context_policy shared_document` 为同文档、同长度请求冻结共同证据窗口：保留该文档所有问题的证据，prefix/lead 的 context hash 必须一致，问题及完整 prompt 必须不同。默认 `question_centered` 保留原构造；新实验使用新目录，不覆盖旧结果。`rev7_course_qa_plan.py --selection primary` 直接冻结主 workload 的同文档双请求组。
- `rev7_course_qa_features.py` 复用 E11 特征与 `KᵀK` 缓存；`rev7_course_qa_calibrate.py` 只用对齐的 calibration 参考标签校准 RC-PSM，不要求无关的嵌入判据；`rev7_course_qa_plan.py` 从冻结阈值生成逐层计划。test/external 必须同时提供 `--allow_test` 与 `--frozen_thresholds`。小样本 draft 的 FMR 点估计与 400/400 正式门槛必须分开报告。
- `rev7_course_qa_quality.py` 在同一 PyTorch cohort 路径运行 fullkv/svd_only/submerge/merge_reference/kivi2/kivi4。质量 decode 固定 micro-batch 1；记录输入 token IDs、输出 IDs、七分量、GDN 状态、实际输入/输出长度和整卡峰值。
- `rev7_course_qa_optimization_audit.py` 在优化实验结束后核对冻结协议、六臂完整性、源聚类区间、负对照和整卡显存；失败时写出审计并返回非零状态，不能修改样本来取得通过。
- `rev7_course_qa_vllm_workload.py` 生成携带 RC-PSM 计划哈希和逐层 mask 的 registry；`rev7_vllm_server_bench.py --prompt_mode course_qa` 运行 native/independent/cohort。允许冻结计划全部回退，不要求为了 smoke 人为产生合并。
- 当前 latent pool 仍禁止 cohort，因此 SubMerge dense-release 不能从 retained 结果推断。长上下文 hybrid 4B 的 0.46 配置在 22208 和精确 16512 上限两次启动均无 KV blocks，失败目录保留；短上下文三臂使用 0.85。
- TQA 的注册页与随包 README 许可证不一致，当前按 README 的 CC BY-NC 3.0 非商业条款处理；公开再发布前必须完成许可证复核。2026-12-20 复核记录见 `evidence/course_qa_optimization/tqa_license_audit.json`，包含注册页、包内原文、archive/README SHA-256 和历史标签修正；该记录不表示冲突已解决。
- `vllm_env.configure_vllm_environment` 先查包内 `.venv-vllm`，不存在时使用当前 vLLM 解释器所属环境，支持远程包位于 `dist/` 而共享环境位于项目根目录的布局。

### 6.7 第二轮审稿的 12 文档合成补充实验（已执行）

- 权威输出：`results_rev7/course_qa_v1/optimization_v3/multisource/`；协议、冻结选择、数据审计、各臂摘要、配对记录和 `multisource_audit.json` 均保留。精选副本位于包内 `evidence/course_qa_optimization/multisource_*`。
- 数据构造后在任何特征或模型生成前执行 `rev7_course_qa_multisource.py freeze`；实际执行 IDs 必须与冻结清单一致。
- 完整远程串行管道保存为 `scripts/rev7_course_qa_multisource_remote.sh`。该管道固定 rank 96/128、eta=0.15、128-token 自然 EOS、旧冻结阈值和 no-cache 分配器；每臂退出后确认 GPU 回到空闲再启动下一臂。若需复跑，必须为 `RUN` 指定新的结果目录，不能覆盖失败或已完成证据。
- 本次 D4/D5 均为 48/48 完成，文档聚类区间和逐文档结果由 `multisource_audit.json` 验收。该通过仅限 12 个合成源文档，不是自然课程、人工质量、外部迁移或 serving 性能通过。
- 精选包 CPU 完整性另运行 `python3 verify_package.py`；完整工作仓库才使用根目录 `rev7_offline_gate.py`。socket 受限沙箱中，测试只对本地 socket 创建的 `PermissionError` 明确跳过，原失败记录不删除。

### 6.8 第三轮审稿的 C2/C3、负对照与匹配 KIVI（已执行）

- 权威目录为 `results_rev7/course_qa_v1/optimization_v4/auxiliary_v2/`，协议为 `optimization_v4/protocol_v2.json`；`protocol.json` 和 `auxiliary/` 保留首次驱动失败前的选择记录。
- `rev7_course_qa_auxiliary.py freeze` 在辅助特征/生成前固定全部 24 个 C2、24 个 C3、24 个 C6 和 6 个 C8 目标 pair。C2/C3 各运行 FullKV/SVD/SubMerge；控制臂运行 SubMerge；D4/D5 分别增加 matched KIVI-2/KIVI-4。
- `rev7_course_qa_auxiliary_remote.sh` 保存完整串行管道。首次驱动因读取选择字段层级错误而在模型 IO 前退出；随后一次启动命令的本机工作目录错误，未启动远程任务。两者均保留记录，修正后的 `auxiliary_v2` 结果不覆盖旧目录。
- 实测 C2 全部回退、零节省；C3 节省 3.075106%，PBI [2.824916%,3.407988%]；24 个 C6 实际成员均 policy_reject，12 个 C8 记录均回退。D4/D5 的 KIVI-2/KIVI-4 均完整，KIVI-4 字节和 QA-F1 均强于 SubMerge，不能宣称量化优势。
- `reproduce_auxiliary_result.py` 重算四组配对分析并复核 60 条控制；所有结果仍属同一确定性合成生成器，不是自然课程或独立外部验证。

### 6.9 r4 审稿补强与单文档分片协议（已执行，运行时部分中止）

- 直接质量证据位于 `results_rev7/course_qa_v1/optimization_v6/review4_closure_v1/`：直接 no-cache FullKV、真实全独立 fuzzy SVD、同 12 fuzzy 请求的 PyTorch KIVI-2/4 均完成，并保存原始 token IDs、registry、reset 与逐层状态。质量对照覆盖原 18 请求；KIVI 的 group_size/residual_length 均为 32，固定 128 输出且 ignore_eos。
- 原两文档 repeat 在 65/90 进程后停止，实际 hybrid 峰值为 14354 MiB。随后冻结单文档 prefix/fuzzy 分片，样本、阈值、秩和输出长度不变；prefix 分片只有单测量请求，客户端并发为 1。SubMerge fuzzy 分片显式 warmup_requests=0，调度器仅在该标志下允许零 warmup，且只接受真实 measurement 行。
- 分片 smoke `review4_sliced_pilot_v4` 完成 6 进程、9/9 输出与原路径一致，最高 14288 MiB。正式分片 `review4_sliced_v1` 在 77/180 进程后停止，实际 SubMerge-only 峰值为 14354 MiB；仅两轮完整。不能把该目录写成完成五轮或稳定容量验证。
- 原协议中的失败臂标签误写为 submerge_only，实际原 repeat 超线臂为 hybrid；`sliced_protocol_correction.json` 保留原标签并记录双 summary 哈希。新分片超线臂是 SubMerge-only，不与原 hybrid 失败混写。

准备和运行示例（每次必须使用新的输出目录）：

```bash
cd /home/msi/llm_svd/dist/SubMerge_PeerJ_replication
PY=/home/msi/llm_svd/.venv/bin/python
BASE=/home/msi/llm_svd/results_rev7/course_qa_v1/optimization_v6
OUT=$BASE/review4_sliced_v2   # 仅示意；若目录存在则换新目录
$PY scripts/rev7_review4_sliced_prepare.py --out "$OUT"
OUT="$OUT" MODE=repeat_sliced bash scripts/rev7_review4_remote.sh
$PY scripts/rev7_review4_sliced_runtime.py --run "$OUT" --out "$OUT/runtime_repeats.json"
# 若中止，只能对新快照做 partial 诊断，不得作为五轮结果：
$PY scripts/rev7_review4_sliced_runtime.py --run "$OUT" --allow_partial --out "$OUT/runtime_partial_comparison.json"
```

检索与转换审计在 GPU 空闲后执行，避免污染运行时：

```bash
HF_HOME=/home/msi/llm_svd/data/hf_cache HF_HUB_OFFLINE=1 \
$PY scripts/rev7_review4_retrieval.py \
  --vectors /home/msi/llm_svd/results_rev7/course_qa_v1/optimization_v5/native_eviction_micro_v1/vector_index_context_only_canonical/embeddings.npz \
  --out_dir "$OUT/retrieval_audit" --measure_encoding
$PY scripts/rev7_model_conversion_audit.py \
  --source /home/msi/models/Qwen3.5-4B-FP8 \
  --destination /home/msi/llm_svd/models_local/qwen35-4b-bf16-text \
  --out "$OUT/model_conversion_audit.json"
```

实际检索的 24/24 候选序列与原记录一致，文档排除后 12 个 fuzzy 查询均返回 8 个粗候选，但最终 scope/frozen-mask 合格数为 0；这仍是同生成器闭集检查。转换审计通过 426 个文本张量、207 个量化源张量和 8 个固定位置的逐值一致性。只读源文件未被修改，不包含官方 BF16 checkpoint 等价性或跨模型泛化主张。

当前完整测试为本机 **455 passed、3 skipped**，远程 **457 passed、1 skipped**。修正 schedule-guard 前的双端失败日志以 `pytest_*_failed_schedule_v1.txt` 保留，不能用最终通过日志覆盖。包内 `reproduce_review4_result.py` 的当前状态为 `review4_closure_reproduction_partial_memory_blocked`，文档审计为 `review4_revision_memory_blocked`。完整五轮需要更大显存环境或实际内存高效实现，当前逻辑账本不替代该要求。

### 6.10 r6 CPU 权重 offload 显存专项（已执行；五轮计时中止）

- 远程主机实测 124 GiB RAM。所有 offload 臂使用 `cpu_offload_gb=2.0`、`offload_backend=auto`，服务器日志逐个确认 `UVAOffloader` 和 2.04 GiB 实际卸载参数。SubMerge latent 与 dense reference 的设备存放不变，14336 MiB 告警线不变。
- `rev7_vllm_server_bench.py` 的 offload 默认值为 0；只有显式设置才向 vLLM 添加参数。`rev7_review4_remote.sh` 可用 `CPU_OFFLOAD_GB` 和 `OFFLOAD_BACKEND`，并检查它们与冻结协议一致。
- 三臂 smoke 完成 6/6 进程、9/9 原路径 token 一致，峰值最大 14258 MiB。原两文档 micro_03 hybrid 告警臂从 14354 MiB 变为 14208 MiB，3/3 token 一致、合并层和 prefix/reset 行为不变。该臂的完整实际启动命令保存在 `memory_only/driver_memory_only.log`。
- 五轮 offload 运行因预计仍需 3.25 小时而中止；30 个有执行事件的进程全部未超线，45/45 输出一致。这些记录只作显存诊断，不进入时间表或统计区间。关闭期间另一个 prefix hybrid summary 完成但没有 execution event，未计入上述 30 进程。初版 partial 审计把未完成状态混入一致性字段，`partial_audit_correction.json` 和 v2 审计保留并纠正该解释。

从发布包根目录复核全部新增证据：

```bash
PY=python3   # 远程可使用 /home/msi/llm_svd/.venv/bin/python
$PY scripts/rev7_review4_cpu_offload_audit.py \
  --run evidence/review4_cpu_offload/smoke \
  --out /tmp/review4_cpu_offload_smoke.json
$PY scripts/rev7_review4_cpu_offload_audit.py \
  --allow_partial --run evidence/review4_cpu_offload/full_partial \
  --out /tmp/review4_cpu_offload_partial.json
$PY scripts/rev7_review4_cpu_offload_audit.py \
  --memory_only --run evidence/review4_cpu_offload/memory_only \
  --original evidence/review4_cpu_offload/memory_only/original_failed_arm \
  --out /tmp/review4_cpu_offload_memory.json
$PY scripts/rev7_review4_cpu_offload_delivery_audit.py
```

前三个命令应分别得到 smoke pass、runtime partial 和 memory-only pass；partial 不是五轮通过。图片复核后的 r6 最终完整测试为本机 **465 passed、3 skipped**，远程 **467 passed、1 skipped**，日志位于 `evidence/review4_cpu_offload/pytest_{local,remote}.txt`；此前 memory-only r6 的双端 462/464 计数保留在 README 测试矩阵。另运行 `python3 scripts/rev7_reader_revision_audit.py` 检查 27 页、257 词摘要、8,947 词正文（含表格 9,686）、50 篇参考文献、引用覆盖和 315 个数学对象。新实验仍须使用新的 `results_rev7/` 输出目录，不覆盖本次 smoke、显存专项或中止目录。

## 7. 结果记录模板

每次远程验证至少记录：

```text
日期与时区：
远程主机：
Git commit：
发布包 SHA-256：
Python/依赖环境：
GPU 与驱动：
执行命令：
实际通过/跳过/失败数量：
核心复现输出：
manifest 校验输出：
GPU 实验输出目录：
失败、偏差与负结果：
测试人员：
```

只有实际执行并保存输出的项目才能标记为通过。未执行的项目应明确标记为“未测试”，不得以本文档或历史结果替代。
