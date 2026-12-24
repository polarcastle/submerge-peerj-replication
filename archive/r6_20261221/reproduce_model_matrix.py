#!/usr/bin/env python3
"""Verify the model architecture matrix and BF16 KV-byte arithmetic."""
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "evidence" / "model_architectures.json"


def main():
    matrix = json.loads(DATA.read_text())
    assert len(matrix["models"]) == 4
    for model in matrix["models"]:
        expected = (2 * model["full_attention_layers"] * model["kv_heads"]
                    * model["head_dim"] * 2)
        assert model["kv_bytes_per_token"] == expected
        assert model["full_attention_layers"] <= model["num_layers"]
        assert model["inference_dtype"] == "BF16"
        for source in model["sources"]:
            if source.startswith("evidence/"):
                assert (DATA.parent / source.removeprefix("evidence/")).is_file(), source
        print(f"{model['name']}: layers={model['num_layers']}, full-attention={model['full_attention_layers']}, "
              f"Q/KV={model['query_heads']}/{model['kv_heads']}, head_dim={model['head_dim']}, "
              f"KV={expected} B/token ({expected / 1024:.2f} KiB/token)")
        print(f"  scope: {model['quality_scope']}")
    print(matrix["cross_model_limitation"])
    print("model architecture matrix: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
