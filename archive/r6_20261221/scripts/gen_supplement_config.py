"""生成增补实验（E7–E10）自备配置，落盘 results/env/supplement/（非冻结集）。

产物（增补手册 §2.2 步骤 0）：
  rank_table_uniform.json —— rev4 口径均匀逐层分配表（由代码导出，禁止手填）：
      allocation="uniform"，8 个全注意力层每层 {rK:96, rV:128}（rev4 Sec 4.2 结论(3)
      推荐操作点，即基座 uniform_svd 路径 / constants.CONFIGS["B"] 的平均秩预算）。
  merge_config.json —— {"tau":0.997, "tau_e":0.8, "eta":0.15, "eps":0.9, "eps_c":0.9}
      τ 取自冻结标定产物 results/e3_merge/tau_calib.json，校验 |Δτ|≤0.002 后写入。
"""
import argparse
import json
import os

from submerge.constants import CONFIGS, FULL_ATTN_LAYERS

TAU_CALIB_PATH = "results/e3_merge/tau_calib.json"  # 冻结标定产物（只读）
TAU_REF = 0.997
TAU_TOL = 0.002


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="results/env/supplement/")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. 均匀逐层秩表（rev4 Sec 4.2 推荐操作点 = CONFIGS["B"] 平均秩预算，逐层均匀）
    rk_bar, rv_bar = CONFIGS["B"]["rK"], CONFIGS["B"]["rV"]
    rank_table = {
        "allocation": "uniform",
        "rK_bar": float(rk_bar),
        "rV_bar": float(rv_bar),
        "eps": 0.9,
        "source": "rev4 Sec 4.2 conclusion (3): uniform allocation + per-request Value "
                  "basis; ranks = CONFIGS['B'] budget applied uniformly per layer; "
                  "exported by scripts/gen_supplement_config.py",
        "layers": {str(l): {"rK": rk_bar, "rV": rv_bar} for l in FULL_ATTN_LAYERS},
    }
    rt_path = os.path.join(args.out_dir, "rank_table_uniform.json")
    with open(rt_path, "w") as f:
        json.dump(rank_table, f, indent=2)

    # 2. 合并判据配置：τ 从冻结标定产物读取校验，不重新标定
    with open(TAU_CALIB_PATH) as f:
        tau_calib = json.load(f)
    tau_measured = float(tau_calib["tau"])
    assert abs(tau_measured - TAU_REF) <= TAU_TOL, (
        f"冻结标定 τ={tau_measured} 与 rev4 口径 {TAU_REF} 差超过 {TAU_TOL}，中止")
    merge_config = {
        "tau": TAU_REF,
        "tau_e": 0.8,
        "eta": 0.15,
        "eps": 0.9,
        "eps_c": 0.9,
        "tau_source": f"{TAU_CALIB_PATH} (frozen, calibrated tau={tau_measured:.6f}, "
                      f"|dtau|={abs(tau_measured - TAU_REF):.6f} <= {TAU_TOL})",
    }
    mc_path = os.path.join(args.out_dir, "merge_config.json")
    with open(mc_path, "w") as f:
        json.dump(merge_config, f, indent=2)

    print(f"wrote {rt_path} (uniform rK={rk_bar}/rV={rv_bar} x {len(FULL_ATTN_LAYERS)} layers)")
    print(f"wrote {mc_path} (tau={TAU_REF}, verified against frozen calib {tau_measured:.6f})")


if __name__ == "__main__":
    main()
