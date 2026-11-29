"""Offline scorer and zero-write --check verifier for the Study 2 200-row blind human audit."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path


DEFAULT_DIR = (
    Path(__file__).resolve().parents[2]
    / "outputs"
    / "exp6_natural_blocks"
    / "formal_g3"
    / "revision_probes"
    / "human_audit_200"
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cohen_kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    if n == 0 or n != len(b):
        raise ValueError("Mismatched or empty label sequences.")
    po = sum(x == y for x, y in zip(a, b)) / n
    p1_a = sum(a) / n
    p1_b = sum(b) / n
    pe = p1_a * p1_b + (1.0 - p1_a) * (1.0 - p1_b)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(1.0 - po) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05, one_sided: bool = False) -> float:
    if k >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    target = alpha if one_sided else alpha / 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        cdf = sum(math.comb(n, i) * (mid**i) * ((1.0 - mid) ** (n - i)) for i in range(k + 1))
        if cdf > target:
            lo = mid
        else:
            hi = mid
    return hi


def compute_summary(audit_dir: Path) -> dict:
    csv_path = audit_dir / "blind_audit_200_rater1.csv"
    key_path = audit_dir / "audit_200_key.jsonl"
    if not csv_path.exists() or not key_path.exists():
        raise FileNotFoundError(f"Missing required audit files in {audit_dir}")

    rater = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            aid = row["audit_id"].strip()
            s_strict = row["rater_state_clean_strict_1_or_0"].strip()
            s_dup = row["rater_state_clean_allow_dup_1_or_0"].strip()
            if s_strict not in ("0", "1") or s_dup not in ("0", "1"):
                raise ValueError(f"Invalid score for {aid}: strict={s_strict!r}, dup={s_dup!r}")
            rater[aid] = (
                int(s_strict),
                int(s_dup),
                row.get("rater_defect_type_if_0", "").strip(),
                row.get("rater_notes", "").strip(),
            )

    keys = [
        json.loads(line)
        for line in key_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(keys) != 200 or len(rater) != 200:
        raise ValueError(f"Expected 200 key rows and 200 rater rows, got {len(keys)} and {len(rater)}")

    h_strict, h_dup, a_strict, a_dup = [], [], [], []
    quad_tot = Counter()
    quad_err = Counter()
    tp = fp = fn = tn = 0
    mismatches = []

    for rec in keys:
        aid = rec["audit_id"]
        hs, hd, htype, hnote = rater[aid]
        ys = int(rec["y_clean"])
        yd = int(rec["y_clean_allow_dup"])
        h_strict.append(hs)
        h_dup.append(hd)
        a_strict.append(ys)
        a_dup.append(yd)
        q = rec["quadrant"]
        quad_tot[q] += 1

        if ys == 1 and hs == 1:
            tp += 1
        elif ys == 1 and hs == 0:
            fp += 1
        elif ys == 0 and hs == 1:
            fn += 1
        else:
            tn += 1

        if ys != hs or yd != hd:
            if ys != hs:
                quad_err[q] += 1
            mismatches.append(
                {
                    "audit_id": aid,
                    "quadrant": q,
                    "updater_tag": rec["updater_tag"],
                    "trajectory_id": rec["trajectory_id"],
                    "step_id": rec["step_id"],
                    "auto_strict": ys,
                    "human_strict": hs,
                    "auto_allow_dup": yd,
                    "human_allow_dup": hd,
                    "human_defect_type": htype,
                    "human_notes": hnote,
                }
            )

    n = len(keys)
    agree_s = sum(x == y for x, y in zip(a_strict, h_strict))
    agree_d = sum(x == y for x, y in zip(a_dup, h_dup))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec_v = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2.0 * prec * rec_v / (prec + rec_v) if (prec + rec_v) else 0.0

    quadrants = {}
    for q in sorted(quad_tot):
        k = quad_err[q]
        qn = quad_tot[q]
        quadrants[q] = {
            "errors": k,
            "total": qn,
            "error_rate": round(k / qn, 6),
            "clopper_pearson_95_upper_one_sided": round(clopper_pearson_upper(k, qn, one_sided=True), 6),
            "clopper_pearson_95_upper_two_sided": round(clopper_pearson_upper(k, qn, one_sided=False), 6),
        }

    # Post-correction agreement after fixing the single confirmed Qwen slot-mismatch row
    post_a_strict = [
        0 if (rec["trajectory_id"] == "nat_case_0011__g3__rewrite" and rec["step_id"] == "s3" and rec["updater_tag"] == "qwen25_7b_free") else int(rec["y_clean"])
        for rec in keys
    ]
    post_agree = sum(x == y for x, y in zip(post_a_strict, h_strict))

    return {
        "schema_version": 1,
        "sample_size": n,
        "input_hashes": {
            "blind_audit_200_rater1.csv": sha256_file(csv_path),
            "audit_200_key.jsonl": sha256_file(key_path),
        },
        "pre_correction_strict": {
            "agreement_count": agree_s,
            "agreement_rate": round(agree_s / n, 6),
            "cohen_kappa": round(cohen_kappa(a_strict, h_strict), 6),
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "precision": round(prec, 6),
            "recall": round(rec_v, 6),
            "f1": round(f1, 6),
        },
        "pre_correction_allow_dup": {
            "agreement_count": agree_d,
            "agreement_rate": round(agree_d / n, 6),
            "cohen_kappa": round(cohen_kappa(a_dup, h_dup), 6),
        },
        "post_correction_strict": {
            "agreement_count": post_agree,
            "agreement_rate": round(post_agree / n, 6),
            "cohen_kappa": round(cohen_kappa(post_a_strict, h_strict), 6),
        },
        "quadrant_error_rates": quadrants,
        "mismatches": mismatches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Study 2 200-row blind human audit.")
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--check", action="store_true", help="Verify saved summary without writing files.")
    args = parser.parse_args()

    summary = compute_summary(args.audit_dir)
    out_path = args.audit_dir / "audit_200_summary.json"
    if args.check:
        if not out_path.exists():
            raise FileNotFoundError(f"Saved summary not found: {out_path}")
        saved = json.loads(out_path.read_text(encoding="utf-8"))
        if saved != summary:
            print("MISMATCH between recomputed and saved audit_200_summary.json", file=sys.stderr)
            sys.exit(1)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "mode": "check",
                    "files_written": 0,
                    "sample_size": summary["sample_size"],
                    "pre_correction_strict": summary["pre_correction_strict"],
                    "post_correction_strict": summary["post_correction_strict"],
                },
                indent=2,
            )
        )
        return

    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "mode": "write", "files_written": 1, "output": str(out_path)}, indent=2))


if __name__ == "__main__":
    main()
