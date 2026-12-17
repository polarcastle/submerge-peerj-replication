"""T7 基线（实验说明书 Sec. 3 T7）。

实现路径说明：
- **FullKV**：transformers 原生路径（不 patch），见 Harness.set_mode("full")；
- **StreamingLLM 式 sink+窗口**：EvictionKVLayer（cache/submerge_cache.py），
  配置 streaming_w1024 / streaming_w2048；
- **均匀低秩单层 SVD 基线**：CacheFactory.create("uniform_svd")——均匀逐层秩、
  无 Value 校准基、与配置 B 等总预算；
- **SnapKV / H2O / KIVI（条件性）**：官方实现均假设所有层为标准注意力并改写
  attention forward；本模型 32 层中 24 层为 Gated DeltaNet 线性注意力，官方代码
  无法直接加载该架构（不兼容），按说明书 T7 流程降级为上述三个可实现基线，
  在结果表中注明"官方实现不兼容混合架构，未纳入对比"。兼容性验证记录见
  results/e2_single/baseline_compat.md（E2 阶段生成）。
"""
