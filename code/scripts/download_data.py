#!/usr/bin/env python
"""download_data.py — 通过 hf-mirror 下载实验所需数据集与嵌入模型。

产出（均在 ./data/ 下）:
  data/hf_cache/            HF 缓存（datasets + hub 共用）
  下载项: zai-org/LongBench, Salesforce/wikitext(wikitext-2-raw-v1), BAAI/bge-base-en-v1.5
"""
import os
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
cache = Path("data/hf_cache").resolve()
cache.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(cache)

from datasets import load_dataset  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

import time


def retry(fn, name, n=5):
    for attempt in range(n):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            print(f"{name} attempt {attempt+1} failed: {e}")
            time.sleep(10)
    raise SystemExit(f"{name} failed after {n} attempts")


print("== LongBench (zai-org/LongBench, raw jsonl files) ==")
# datasets 5.x 不再支持加载脚本，直接下载仓库内 data/*.jsonl 原始文件
lb = retry(lambda: snapshot_download("zai-org/LongBench", repo_type="dataset",
                                     allow_patterns=["data.zip", "data/*"]),
           "longbench")
from pathlib import Path as _P
print("longbench files:", len(list(_P(lb).glob("data/*.jsonl"))), "at", lb)

print("== WikiText-2 raw ==")
def _wt():
    try:
        return load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    except Exception as e:  # noqa: BLE001
        print("Salesforce/wikitext failed:", e, "-> fallback to community mirror")
        return load_dataset("wikitext", "wikitext-2-raw-v1", trust_remote_code=True)
wt = retry(_wt, "wikitext")
print(wt)

print("== BGE embedding model ==")
import time
for attempt in range(5):
    try:
        p = snapshot_download("BAAI/bge-base-en-v1.5")
        print("bge at", p)
        break
    except Exception as e:  # noqa: BLE001
        print(f"bge attempt {attempt+1} failed: {e}")
        time.sleep(10)
else:
    raise SystemExit("BGE download failed after 5 attempts")

print("ALL DOWNLOADS DONE")
