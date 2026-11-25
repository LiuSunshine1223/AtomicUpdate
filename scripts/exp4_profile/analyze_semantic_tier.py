#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline three-tier endpoint decomposition (Y_strict, Y_sem, Z) for exp4_profile.

Reads frozen exp4_profile outputs read-only and writes additive summaries under
outputs/exp4_profile/semantic_tier/. Supports --check for read-only verification.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Mapping, Sequence, Tuple

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "atomic_memory").is_dir())
sys.path.insert(0, str(ROOT))

from atomic_memory import paths
from atomic_memory.core import canonical_json
from atomic_memory.semantic_endpoint import classify_three_tier, evaluate_semantic_state

SOURCE = paths.PROFILE
OUT = SOURCE / "semantic_tier"

MODELS = (
    "llama3.1:8b-instruct-q4_K_M",
    "qwen2.5:7b-instruct-q4_K_M",
    "gemma3:12b-it-q4_K_M",
)
CONDITIONS = ("L1_select", "L1_patch", "L3_select", "L3_patch")
BOOTSTRAP_SEED = 20261012
BOOTSTRAP_REPS = 20000


def read_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile_ci(values: Sequence[float], alpha: float = 0.05) -> Tuple[float, float]:
    ordered = sorted(values)
    n = len(ordered)
    lo_idx = int((alpha / 2.0) * (n - 1))
    hi_idx = int((1.0 - alpha / 2.0) * (n - 1))
    return float(ordered[lo_idx]), float(ordered[hi_idx])


def _case_mean_by_key(
    rows: Sequence[Mapping[str, Any]],
    metric_fn,
) -> Dict[str, float]:
    grouped: Dict[str, List[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row["case_id"])].append(float(metric_fn(row)))
    return {cid: sum(vals) / len(vals) for cid, vals in grouped.items()}


def bootstrap_stat(
    case_ids: Sequence[str],
    per_case_values: Mapping[str, float],
    resamples: Sequence[Sequence[str]],
) -> Dict[str, float]:
    n = len(case_ids)
    point = sum(per_case_values[c] for c in case_ids) / n
    draws = [
        sum(per_case_values[c] for c in sample) / n
        for sample in resamples
    ]
    lo, hi = percentile_ci(draws)
    return {
        "estimate_pp": round(point * 100.0, 4),
        "ci95_low_pp": round(lo * 100.0, 4),
        "ci95_high_pp": round(hi * 100.0, 4),
    }


def compute_analysis() -> Dict[str, Any]:
    cases = {c["case_id"]: c for c in read_jsonl(SOURCE / "formal_cases.jsonl")}
    updaters = read_jsonl(SOURCE / "updater_results.jsonl")
    readers = {
        r["source_updater_request_id"]: r
        for r in read_jsonl(SOURCE / "actual_reader_results.jsonl")
    }
    if len(updaters) != 1200 or len(readers) != 1200:
        raise RuntimeError("Expected 1,200 frozen updater and reader rows.")

    enriched_rows: List[dict] = []
    for u in updaters:
        req_id = str(u["request_id"])
        r = readers[req_id]
        case = cases[str(u["case_id"])]
        update = next(
            item for item in case["updates"] if str(item["update_id"]) == str(u["update_id"])
        )
        exp_membership = {
            str(unit["memory_id"]): list(unit["fact_ids"])
            for unit in u["execution"]["final_memory"]
        }
        sem = evaluate_semantic_state(
            final_memory=u["executed_public_memory"],
            update=update,
            legal_action=bool(u["execution"]["legal_action"]),
            execution_success=bool(u["execution"]["execution_success"]),
            strict_state_success=bool(u["strict_state_success"]),
            expected_unit_membership=exp_membership,
        )
        y_strict = bool(u["strict_state_success"])
        y_sem = bool(sem["semantic_state_success"])
        y_sem_set = bool(sem["semantic_set_success"])
        z_prof = bool(r["functional_task_pass"])
        if y_strict and not y_sem:
            raise RuntimeError("Monotonicity violated on row: " + req_id)
        enriched_rows.append(
            {
                "request_id": req_id,
                "case_id": str(u["case_id"]),
                "update_id": str(u["update_id"]),
                "task_id": str(u["task_id"]),
                "model": str(u["model"]),
                "condition": str(u["condition"]),
                "grouping": str(u["grouping"]),
                "interface": str(u["interface"]),
                "y_strict": y_strict,
                "y_sem": y_sem,
                "y_sem_set": y_sem_set,
                "z_profile": z_prof,
                "three_tier_bucket": classify_three_tier(y_strict, y_sem, z_prof),
                "format_only_strict_failure": bool(sem["format_only_strict_failure"]),
                "semantic_failure_reasons": list(sem["semantic_failure_reasons"]),
                "recovered_sentence_count": int(sem["recovered_sentence_count"]),
                "duplicate_fact_count": int(sem["duplicate_fact_count"]),
            }
        )

    case_ids = sorted(cases.keys())
    rng = random.Random(BOOTSTRAP_SEED)
    resamples = [
        [rng.choice(case_ids) for _ in range(len(case_ids))]
        for _ in range(BOOTSTRAP_REPS)
    ]

    overall_counts = Counter(row["three_tier_bucket"] for row in enriched_rows)
    condition_rows: List[dict] = []
    decomposition_rows: List[dict] = []
    decomposition_allow_dup_rows: List[dict] = []

    for model in MODELS:
        for condition in CONDITIONS:
            cell = [
                row
                for row in enriched_rows
                if row["model"] == model and row["condition"] == condition
            ]
            assert len(cell) == 100
            y_strict_sum = sum(row["y_strict"] for row in cell)
            y_sem_sum = sum(row["y_sem"] for row in cell)
            y_sem_set_sum = sum(row["y_sem_set"] for row in cell)
            z_sum = sum(row["z_profile"] for row in cell)
            format_only_sum = sum(
                (not row["y_strict"]) and row["y_sem"] and row["z_profile"] for row in cell
            )
            sem_masked_sum = sum(
                (not row["y_sem"]) and row["z_profile"] for row in cell
            )
            sem_masked_no_dup_sum = sum(
                (not row["y_sem_set"]) and row["z_profile"] for row in cell
            )
            condition_rows.append(
                {
                    "model": model,
                    "condition": condition,
                    "n": len(cell),
                    "y_strict_count": y_strict_sum,
                    "y_sem_count": y_sem_sum,
                    "y_sem_set_count": y_sem_set_sum,
                    "z_profile_count": z_sum,
                    "format_only_disagreement": format_only_sum,
                    "semantic_check_fail_profile_pass": sem_masked_sum,
                    "semantic_set_fail_profile_pass_excl_dup_only": sem_masked_no_dup_sum,
                    "y_strict_ci": bootstrap_stat(
                        case_ids, _case_mean_by_key(cell, lambda x: x["y_strict"]), resamples
                    ),
                    "y_sem_ci": bootstrap_stat(
                        case_ids, _case_mean_by_key(cell, lambda x: x["y_sem"]), resamples
                    ),
                    "z_profile_ci": bootstrap_stat(
                        case_ids, _case_mean_by_key(cell, lambda x: x["z_profile"]), resamples
                    ),
                }
            )

        for iface, left_cond, right_cond in (
            ("Patch", "L1_patch", "L3_patch"),
            ("Select", "L1_select", "L3_select"),
        ):
            left_rows = [
                row for row in enriched_rows if row["model"] == model and row["condition"] == left_cond
            ]
            right_rows = [
                row for row in enriched_rows if row["model"] == model and row["condition"] == right_cond
            ]
            l_strict = _case_mean_by_key(left_rows, lambda x: x["y_strict"])
            r_strict = _case_mean_by_key(right_rows, lambda x: x["y_strict"])
            l_sem = _case_mean_by_key(left_rows, lambda x: x["y_sem"])
            r_sem = _case_mean_by_key(right_rows, lambda x: x["y_sem"])
            l_sem_set = _case_mean_by_key(left_rows, lambda x: x["y_sem_set"])
            r_sem_set = _case_mean_by_key(right_rows, lambda x: x["y_sem_set"])
            l_prof = _case_mean_by_key(left_rows, lambda x: x["z_profile"])
            r_prof = _case_mean_by_key(right_rows, lambda x: x["z_profile"])

            g_strict = {c: l_strict[c] - r_strict[c] for c in case_ids}
            g_sem = {c: l_sem[c] - r_sem[c] for c in case_ids}
            g_sem_set = {c: l_sem_set[c] - r_sem_set[c] for c in case_ids}
            f_prof = {c: l_prof[c] - r_prof[c] for c in case_ids}

            total_shift = {c: f_prof[c] - g_strict[c] for c in case_ids}
            format_shift = {c: g_sem[c] - g_strict[c] for c in case_ids}
            semantic_mask_shift = {c: f_prof[c] - g_sem[c] for c in case_ids}

            format_shift_set = {c: g_sem_set[c] - g_strict[c] for c in case_ids}
            semantic_mask_shift_set = {c: f_prof[c] - g_sem_set[c] for c in case_ids}

            # Verify exact algebraic decomposition per case
            for c in case_ids:
                if abs((format_shift[c] + semantic_mask_shift[c]) - total_shift[c]) > 1e-12:
                    raise RuntimeError("Decomposition identity violated for case " + c)
                if abs((format_shift_set[c] + semantic_mask_shift_set[c]) - total_shift[c]) > 1e-12:
                    raise RuntimeError("Sensitivity decomposition identity violated for case " + c)

            decomposition_rows.append(
                {
                    "model": model,
                    "interface": iface,
                    "G_strict": bootstrap_stat(case_ids, g_strict, resamples),
                    "G_sem": bootstrap_stat(case_ids, g_sem, resamples),
                    "F_profile": bootstrap_stat(case_ids, f_prof, resamples),
                    "total_shift_F_minus_Gstrict": bootstrap_stat(case_ids, total_shift, resamples),
                    "format_strictness_shift_Gsem_minus_Gstrict": bootstrap_stat(
                        case_ids, format_shift, resamples
                    ),
                    "semantic_masking_shift_F_minus_Gsem": bootstrap_stat(
                        case_ids, semantic_mask_shift, resamples
                    ),
                }
            )
            decomposition_allow_dup_rows.append(
                {
                    "model": model,
                    "interface": iface,
                    "G_strict": bootstrap_stat(case_ids, g_strict, resamples),
                    "G_sem_allow_dup": bootstrap_stat(case_ids, g_sem_set, resamples),
                    "F_profile": bootstrap_stat(case_ids, f_prof, resamples),
                    "total_shift_F_minus_Gstrict": bootstrap_stat(case_ids, total_shift, resamples),
                    "format_or_dup_shift": bootstrap_stat(case_ids, format_shift_set, resamples),
                    "semantic_masking_shift_excl_dup_only": bootstrap_stat(
                        case_ids, semantic_mask_shift_set, resamples
                    ),
                }
            )

    masked_rows = [
        row for row in enriched_rows if (not row["y_sem"]) and row["z_profile"]
    ]
    masked_reason_counts = Counter(
        tuple(row["semantic_failure_reasons"]) for row in masked_rows
    )
    updaters_by_id = {str(u["request_id"]): u for u in updaters}
    manual_audit_rows = [
        {
            "request_id": row["request_id"],
            "case_id": row["case_id"],
            "update_id": row["update_id"],
            "model": row["model"],
            "condition": row["condition"],
            "three_tier_bucket": row["three_tier_bucket"],
            "y_strict": row["y_strict"],
            "y_sem": row["y_sem"],
            "y_sem_set": row["y_sem_set"],
            "z_profile": row["z_profile"],
            "semantic_failure_reasons": row["semantic_failure_reasons"],
            "evidence_text": updaters_by_id[row["request_id"]]["evidence_text"],
            "contract_valid": updaters_by_id[row["request_id"]]["evaluation"]["contract_valid"],
            "executed_public_memory": updaters_by_id[row["request_id"]]["executed_public_memory"],
            "reader_parsed_response": readers[row["request_id"]]["parsed_response"],
            "oracle_expected_values": readers[row["request_id"]]["oracle_expected_values"],
        }
        for row in enriched_rows
        if (not row["y_strict"]) and row["z_profile"]
    ]

    return {
        "protocol_version": "exp4-three-tier-endpoint-decomposition-v1",
        "statistical_unit": "50 base cases (cluster bootstrap over cases; 2 targets x 4 conditions x 3 updaters = 1,200 rows)",
        "source_hashes": {
            "formal_cases.jsonl": sha256_file(SOURCE / "formal_cases.jsonl"),
            "updater_results.jsonl": sha256_file(SOURCE / "updater_results.jsonl"),
            "actual_reader_results.jsonl": sha256_file(SOURCE / "actual_reader_results.jsonl"),
        },
        "bootstrap": {"seed": BOOTSTRAP_SEED, "reps": BOOTSTRAP_REPS},
        "overall": {
            "total_rows": len(enriched_rows),
            "y_strict_pass": sum(row["y_strict"] for row in enriched_rows),
            "y_sem_pass": sum(row["y_sem"] for row in enriched_rows),
            "y_sem_set_pass_allow_duplicates": sum(row["y_sem_set"] for row in enriched_rows),
            "z_profile_pass": sum(row["z_profile"] for row in enriched_rows),
            "strict_fail_profile_pass": sum(
                (not row["y_strict"]) and row["z_profile"] for row in enriched_rows
            ),
            "format_only_strict_fail_profile_pass": sum(
                (not row["y_strict"]) and row["y_sem"] and row["z_profile"]
                for row in enriched_rows
            ),
            "semantic_check_fail_profile_pass": len(masked_rows),
            "semantic_check_fail_profile_pass_duplicate_only": sum(
                row["semantic_failure_reasons"] == ["duplicate_fact"] for row in masked_rows
            ),
            "semantic_set_fail_profile_pass_excl_dup_only": sum(
                (not row["y_sem_set"]) and row["z_profile"] for row in enriched_rows
            ),
            "bucket_counts": dict(sorted(overall_counts.items())),
            "semantic_masked_reason_combinations": {
                "+".join(k): v for k, v in sorted(masked_reason_counts.items())
            },
        },
        "conditions": condition_rows,
        "decomposition": decomposition_rows,
        "decomposition_allow_duplicates_sensitivity": decomposition_allow_dup_rows,
        "manual_audit_rows": manual_audit_rows,
        "rows": enriched_rows,
    }


def render_csv_decomposition(decomposition: Sequence[Mapping[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "model",
            "interface",
            "G_strict_pp",
            "G_strict_ci95",
            "G_sem_pp",
            "G_sem_ci95",
            "F_profile_pp",
            "F_profile_ci95",
            "total_shift_pp",
            "total_shift_ci95",
            "format_shift_pp",
            "format_shift_ci95",
            "semantic_mask_shift_pp",
            "semantic_mask_shift_ci95",
        ]
    )

    def fmt_ci(d: Mapping[str, float]) -> str:
        return "[{:.1f}, {:.1f}]".format(d["ci95_low_pp"], d["ci95_high_pp"])

    for item in decomposition:
        writer.writerow(
            [
                item["model"],
                item["interface"],
                "{:.1f}".format(item["G_strict"]["estimate_pp"]),
                fmt_ci(item["G_strict"]),
                "{:.1f}".format(item["G_sem"]["estimate_pp"]),
                fmt_ci(item["G_sem"]),
                "{:.1f}".format(item["F_profile"]["estimate_pp"]),
                fmt_ci(item["F_profile"]),
                "{:.1f}".format(item["total_shift_F_minus_Gstrict"]["estimate_pp"]),
                fmt_ci(item["total_shift_F_minus_Gstrict"]),
                "{:.1f}".format(item["format_strictness_shift_Gsem_minus_Gstrict"]["estimate_pp"]),
                fmt_ci(item["format_strictness_shift_Gsem_minus_Gstrict"]),
                "{:.1f}".format(item["semantic_masking_shift_F_minus_Gsem"]["estimate_pp"]),
                fmt_ci(item["semantic_masking_shift_F_minus_Gsem"]),
            ]
        )
    return buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze three-tier endpoints for exp4_profile.")
    parser.add_argument("--check", action="store_true", help="Verify saved outputs without writing.")
    args = parser.parse_args()

    result = compute_analysis()
    summary = {k: v for k, v in result.items() if k not in ("rows", "manual_audit_rows")}
    rows_text = "".join(canonical_json(row) + "\n" for row in result["rows"])
    audit_text = "".join(canonical_json(row) + "\n" for row in result["manual_audit_rows"])
    summary_text = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    csv_text = render_csv_decomposition(result["decomposition"])

    summary_path = OUT / "three_tier_analysis.json"
    rows_path = OUT / "three_tier_rows.jsonl"
    audit_path = OUT / "manual_audit_53_disagreements.jsonl"
    csv_path = OUT / "three_tier_decomposition.csv"

    if args.check:
        for path, expected in (
            (summary_path, summary_text),
            (rows_path, rows_text),
            (audit_path, audit_text),
            (csv_path, csv_text),
        ):
            if not path.is_file():
                raise RuntimeError("Missing saved analysis file: " + str(path))
            actual = path.read_text(encoding="utf-8")
            if actual != expected:
                raise RuntimeError("Saved analysis differs from recomputation: " + str(path))
        print(json.dumps({"status": "OK", "files_written": 0, "overall": result["overall"]}, indent=2))
        return

    OUT.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(summary_text, encoding="utf-8")
    rows_path.write_text(rows_text, encoding="utf-8")
    audit_path.write_text(audit_text, encoding="utf-8")
    csv_path.write_text(csv_text, encoding="utf-8")
    print(json.dumps({"status": "WRITTEN", "files_written": 4, "overall": result["overall"]}, indent=2))
    print("\n--- Decomposition CSV ---")
    print(csv_text)


if __name__ == "__main__":
    main()
