"""CourseQA quality workload selection and pre-registered answer metrics."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from ..analysis.eta_sweep import token_f1
from .datasets import _normalize_answer
from .hardmerge_runner import load_hardmerge


def prompt_token_sha256(token_ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(token_ids, separators=(",", ":")).encode()).hexdigest()


def score_answer(prediction: str, answers: list[str], question_type: str,
                 *, numeric_tolerance: float = 0.0) -> dict:
    if not answers or numeric_tolerance < 0 or not math.isfinite(numeric_tolerance):
        raise ValueError("answers must be non-empty and numeric tolerance non-negative")
    normalized = _normalize_answer(prediction)
    exact = max(float(normalized == _normalize_answer(str(answer))) for answer in answers)
    numeric = None
    if question_type == "calculation":
        try:
            predicted_value = float(prediction.strip())
            numeric = max(float(math.isclose(predicted_value, float(str(answer).strip()),
                                             rel_tol=0.0, abs_tol=numeric_tolerance))
                          for answer in answers)
        except ValueError:
            numeric = 0.0
    return {"qa_f1": max(token_f1(prediction, str(answer)) for answer in answers),
            "exact_match": exact, "numeric_exact_match": numeric,
            "human_score": None, "scoring_rule": "longbench_normalized_token_f1"}


def _cohort_from_pair(pair: dict, requests: dict[str, dict]) -> dict:
    ids = [pair["request_id_a"], pair["request_id_b"]]
    return {"cohort_id": pair["pair_id"], "split": pair["split"], "group_size": 2,
            "length_target": requests[ids[0]]["construction"]["length_target"],
            "scenario": pair["pair_type"], "request_ids": ids,
            "master_request_id": None, "evaluation_request_ids": ids,
            "pair_type": pair["pair_type"]}


def select_quality_cohorts(dataset: str | Path, split: str, *, selection: str = "primary",
                           cohort_ids: set[str] | None = None, pair_ids: set[str] | None = None,
                           max_cohorts: int | None = None, include_isolation: bool = False
                           ) -> tuple[dict[str, dict], list[dict], list[dict]]:
    requests, pairs = load_hardmerge(dataset)
    root = Path(dataset)
    cohorts = []
    workload = []
    if selection == "pairs":
        eligible = [pair for pair in pairs if pair["split"] == split
                    and (include_isolation or pair["evaluation_scope"] != "isolation_only")]
        if pair_ids is not None:
            by_id = {pair["pair_id"]: pair for pair in eligible}
            missing = pair_ids - set(by_id)
            if missing:
                raise ValueError(f"missing or ineligible pair IDs: {sorted(missing)}")
            eligible = [by_id[pair_id] for pair_id in sorted(pair_ids)]
        cohorts = [_cohort_from_pair(pair, requests) for pair in eligible]
    else:
        import json
        cohorts = [json.loads(line) for line in (root / "cohorts.jsonl").open()
                   if line.strip() and json.loads(line)["split"] == split]
        workload = [json.loads(line) for line in (root / "workload.jsonl").open()
                    if line.strip() and json.loads(line)["split"] == split]
        if selection not in ("primary", "length_panel", "all_cohorts"):
            raise ValueError("unknown CourseQA quality selection")
        if selection != "all_cohorts":
            selected = {row["request_id"] for row in workload if row["role"] == selection}
            eligible = []
            coverage = Counter()
            for cohort in cohorts:
                if cohort["group_size"] != 2 or cohort["scenario"] != "same_student_burst":
                    continue
                evaluation = [request_id for request_id in cohort["request_ids"] if request_id in selected]
                if evaluation:
                    cohort = dict(cohort)
                    cohort["evaluation_request_ids"] = evaluation
                    eligible.append(cohort)
                    coverage.update(evaluation)
            if any(count != 1 for count in coverage.values()):
                raise ValueError("a selected request appears in multiple quality cohorts")
            covered = set(coverage)
            for request_id in sorted(selected - covered):
                request = requests[request_id]
                eligible.append({"cohort_id": f"singleton_{request_id}", "split": split,
                                 "group_size": 1, "length_target": request["construction"]["length_target"],
                                 "scenario": "unpaired_fallback", "request_ids": [request_id],
                                 "master_request_id": request_id,
                                 "evaluation_request_ids": [request_id]})
            cohorts = eligible
    if cohort_ids is not None:
        by_id = {cohort["cohort_id"]: cohort for cohort in cohorts}
        missing = cohort_ids - set(by_id)
        if missing:
            raise ValueError(f"missing or ineligible cohort IDs: {sorted(missing)}")
        cohorts = [by_id[cohort_id] for cohort_id in sorted(cohort_ids)]
    cohorts = sorted(cohorts, key=lambda row: row["cohort_id"])
    if max_cohorts is not None:
        if max_cohorts < 1:
            raise ValueError("max_cohorts must be positive")
        cohorts = cohorts[:max_cohorts]
    if not cohorts:
        raise ValueError("no CourseQA quality cohorts selected")
    for cohort in cohorts:
        if len(cohort["request_ids"]) != cohort["group_size"]:
            raise ValueError("cohort size mismatch")
        if any(requests[request_id]["split"] != split for request_id in cohort["request_ids"]):
            raise ValueError("quality cohort crosses data splits")
    return requests, cohorts, workload
