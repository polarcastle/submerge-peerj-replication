"""T7 基线（实验说明书 Sec. 3 T7）。

实现路径说明：
- **FullKV**：transformers 原生路径（不 patch），见 Harness.set_mode("full")；
- **StreamingLLM 式 sink+窗口**：EvictionKVLayer（cache/submerge_cache.py），
  配置 streaming_w1024 / streaming_w2048；
- **均匀低秩单层 SVD 基线**：CacheFactory.create("uniform_svd")——均匀逐层秩、
  无 Value 校准基、与配置 B 等总预算；
- **KIVI-style PyTorch**：`baselines/kivi.py` 提供 Key 按通道、Value 按 token
  的 2/4-bit 打包量化、recent BF16 和实际字节记账，经 SubMergeCache 接入现有
  pre-RoPE 注意力路径。官方 CUDA 实现仍只支持其声明的模型架构，不用于本混合架构。
- **SnapKV / H2O**：官方实现假设标准注意力并改写 attention forward；本模型混合
  Gated DeltaNet，官方代码无法直接加载，兼容性验证记录见
  results/e2_single/baseline_compat.md（E2 阶段生成）。
"""
