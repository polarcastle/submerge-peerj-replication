"""全局常量与配置预设（实验说明书 Sec. 5 表 3 口径）。"""

MODEL_PATH = "models_local/qwen35-4b-bf16-text"
RESULTS_DIR = "results"
DATA_DIR = "data"

# 模型结构期望（运行时以 config.json 断言复核，见 scripts/check_model.py）
NUM_LAYERS = 32
FULL_ATTN_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31]
NUM_KV_HEADS = 4
HEAD_DIM = 256
ROTARY_DIM = 64          # partial_rotary_factor=0.25 × 256
KV_BYTES_PER_TOKEN = 2 * 8 * NUM_KV_HEADS * HEAD_DIM * 2  # 32768 B = 32 KiB

# 三档压缩配置（平均秩；逐层分配表由 T3/E1 离线生成，此处为解析默认值）
# rK/rV 为"8 层 × 4 头"总预算下的平均秩
CONFIGS = {
    "full": None,
    "A": {"rK": 128, "rV": 192},   # 保守 ρ=0.625 → 20 KiB/token
    "B": {"rK": 96, "rV": 128},    # 均衡 ρ=0.4375 → 14 KiB/token
    "C": {"rK": 64, "rV": 128},    # 激进 ρ=0.375 → 12 KiB/token
}

# StreamingLLM 基线
STREAMING_CONFIGS = {
    "streaming_w1024": {"sink": 4, "window": 1024},
    "streaming_w2048": {"sink": 4, "window": 2048},
}

SEED = 42
