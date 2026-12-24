#!/usr/bin/env python
"""Create deterministic CourseQA RC-PSM replay plans from frozen features and thresholds."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submerge.eval.course_qa_quality import select_quality_cohorts
from submerge.eval.hardmerge_runner import as_compressed_request, load_hardmerge, prompt_sha256
from submerge.merge.rc_psm import RCPSMConfig, certify_member_from_moments
from submerge.workloads.course_qa import read_jsonl


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _load_features(requests: dict[str, dict], feature_dir: Path, rank: int) -> tuple[dict, str]:
    features = {}
    config_hashes = set()
    for request_id in sorted(requests):
        path = feature_dir / f"{request_id}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"missing request feature: {path}")
        import torch
        feature = torch.load(path, map_location="cpu", weights_only=True)
        if feature["request_id"] != request_id \
                or feature["prompt_sha256"] != prompt_sha256(requests[request_id]["prompt_text"]):
            raise ValueError(f"feature identity mismatch: {request_id}")
        if feature["config"]["rank"] != rank:
            raise ValueError("feature rank differs from the frozen operating point")
        if feature["input_length"] != requests[request_id]["input_length"]:
            raise ValueError(f"feature extraction truncated {request_id}")
        config_hashes.add(_hash(feature["config"]))
        features[request_id] = feature
    if len(config_hashes) != 1:
        raise ValueError("feature cache contains inconsistent configurations")
    return features, next(iter(config_hashes))


def build_plans(requests: dict[str, dict], cohorts: list[dict], features: dict,
                config: RCPSMConfig) -> list[dict]:
    plans = []
    for cohort in cohorts:
        request_ids = list(cohort["request_ids"])
        energies = {request_id: sum(float(value) for value in
                                    features[request_id]["spectral_energy_per_token"].values())
                    for request_id in request_ids}
        master_id = request_ids[0] if cohort.get("master_request_id") is None else cohort["master_request_id"]
        if cohort.get("master_request_id") is None:
            master_id = max(enumerate(request_ids), key=lambda item: (energies[item[1]], -item[0]))[1]
        if master_id not in request_ids:
            raise ValueError("planned master is not a cohort member")
        master = as_compressed_request(requests[master_id], features[master_id])
        members = {}
        for request_id in request_ids:
            request = requests[request_id]
            if request_id == master_id:
                members[request_id] = {"role": "master", "layer_mask": None,
                                       "decision": "master", "evidence_by_layer": None}
                continue
            policy_reject = request["tenant_id"] != requests[master_id]["tenant_id"] \
                or request["system_scope_id"] != requests[master_id]["system_scope_id"]
            if policy_reject:
                layers = sorted(int(layer) for layer in features[request_id]["layers"])
                mask = {layer: False for layer in layers}
                evidence = {}
                decision = "reject_isolation_policy"
            else:
                member = as_compressed_request(request, features[request_id])
                moments = {int(layer): values["moment"]
                           for layer, values in features[request_id]["layers"].items()}
                mask, layer_evidence = certify_member_from_moments(member, master, moments, config)
                evidence = {str(layer): value.to_dict() for layer, value in layer_evidence.items()}
                decision = "merge_partial" if any(mask.values()) else "fallback_independent"
            members[request_id] = {"role": "member", "layer_mask": {str(layer): bool(keep)
                                                                    for layer, keep in mask.items()},
                                   "decision": decision, "evidence_by_layer": evidence}
        plans.append({"cohort_id": cohort["cohort_id"], "split": cohort["split"],
                      "group_size": len(request_ids), "request_ids": request_ids,
                      "master_request_id": master_id, "members": members,
                      "source_group_ids": sorted({group for request_id in request_ids
                                                  for group in requests[request_id]["construction"]["source_group_ids"]}),
                      "labels_used": False})
    return plans


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--feature_dir", required=True,
                        help="E11 output directory containing feature_cache/")
    parser.add_argument("--frozen_thresholds", required=True)
    parser.add_argument("--split", required=True,
                        choices=("development", "calibration", "validation", "test", "external"))
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--rank", type=int, default=96)
    parser.add_argument("--selection", default="cohorts", choices=("cohorts", "pairs", "primary"))
    parser.add_argument("--cohort_ids", default=None)
    parser.add_argument("--pair_ids", default=None)
    parser.add_argument("--include_isolation", action="store_true")
    parser.add_argument("--group_size", type=int, default=None)
    parser.add_argument("--max_cohorts", type=int, default=None)
    parser.add_argument("--allow_test", action="store_true")
    args = parser.parse_args()
    if args.split in ("test", "external") and not args.allow_test:
        raise SystemExit("test/external plans require --allow_test and frozen thresholds")
    requests, _ = load_hardmerge(args.dataset)
    if args.selection in ("pairs", "primary"):
        _, cohorts, _ = select_quality_cohorts(
            args.dataset, args.split, selection=args.selection,
            pair_ids=set(args.pair_ids.split(",")) if args.pair_ids else None,
            include_isolation=args.include_isolation)
    else:
        cohorts = [row for row in read_jsonl(Path(args.dataset) / "cohorts.jsonl")
                   if row["split"] == args.split]
    if args.group_size is not None:
        cohorts = [row for row in cohorts if row["group_size"] == args.group_size]
    if args.cohort_ids:
        wanted = set(args.cohort_ids.split(","))
        cohorts = [row for row in cohorts if row["cohort_id"] in wanted]
        if len(cohorts) != len(wanted):
            raise ValueError("missing or ineligible cohort IDs")
    if args.max_cohorts is not None:
        if args.max_cohorts < 1:
            raise ValueError("max_cohorts must be positive")
        cohorts = cohorts[:args.max_cohorts]
    if not cohorts:
        raise ValueError("no CourseQA cohorts selected")
    frozen_path = Path(args.frozen_thresholds)
    frozen_bytes = frozen_path.read_bytes()
    frozen = json.loads(frozen_bytes)
    if frozen.get("test_tuning_allowed") is not False \
            or not frozen.get("calibration_pair_ids_sha256") \
            or frozen.get("status") != "frozen_from_calibration":
        raise ValueError("thresholds are not frozen from a calibration-only evaluation")
    rc = frozen["configs"]["rc_psm"]
    config = RCPSMConfig(tau_s=float(rc["tau_s"]), tau_rho=float(rc["tau_rho"]))
    selected_requests = {request_id: requests[request_id] for cohort in cohorts
                         for request_id in cohort["request_ids"]}
    features, feature_config_hash = _load_features(selected_requests, Path(args.feature_dir) / "feature_cache",
                                                   args.rank)
    plans = build_plans(selected_requests, cohorts, features, config)
    manifest = {
        "status": "course_qa_replay_plan_frozen", "split": args.split,
        "selection": args.selection,
        "dataset_config_hash": json.loads((Path(args.dataset) / "protocol.json").read_text())["config_hash"],
        "feature_config_hash": feature_config_hash,
        "frozen_thresholds_sha256": hashlib.sha256(frozen_bytes).hexdigest(),
        "calibration_pair_ids_sha256": frozen["calibration_pair_ids_sha256"],
        "rc_psm": {"tau_s": config.tau_s, "tau_rho": config.tau_rho},
        "rank": args.rank, "cohort_ids": [row["cohort_id"] for row in cohorts],
        "n_cohorts": len(cohorts), "plans_sha256": _hash(plans),
        "labels_used": False, "test_tuning_allowed": False,
        "smoke_selection": args.max_cohorts is not None or args.cohort_ids is not None
            or args.pair_ids is not None,
    }
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("refuse to overwrite a non-empty plan directory")
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    with (out / "plans.jsonl").open("w", encoding="utf-8") as handle:
        for plan in plans:
            handle.write(json.dumps(plan, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
