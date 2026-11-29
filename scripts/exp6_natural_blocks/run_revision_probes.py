#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Additive revision probes for CL Squib Major Revision (M4 distance/timestamp controls & M7 reader test-retest).

Strictly additive: reads frozen exp5_validation and exp6_natural_blocks/formal_g3 files
read-only, and writes all new records under:
    outputs/exp6_natural_blocks/formal_g3/revision_probes/

Subcommands:
  1. reader-retest:
     Deterministically samples 200 unique Study 2 reader inputs (100 clean Y=1,
     50 target-contradiction Y=0, 50 other Y=0; seed=20261202), re-queries them
     at temperature=0.0, seed=42, and computes exact raw/parsed/score agreement.
  2. order-controls:
     Constructs two controlled variants of Study 1's 50 paired contradiction cases:
       - separated_no / separated_on: two intervening sentences between N and O
       - timestamped_no / timestamped_on: explicit [2026-03] (new) vs [2025-09] (old/baseline) dates
     Evaluates any reader model and reports exact 4-way answer distributions (new, old,
     UNKNOWN, other/both) and order-flip counts.

Both subcommands support --check for zero-write offline verification.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "atomic_memory").is_dir())
sys.path.insert(0, str(ROOT))

from atomic_memory import paths
from atomic_memory.backend import GenerationConfig, OllamaBackend
from atomic_memory.core import ATTRIBUTE_SPECS, canonical_json
from atomic_memory.openai_backend import (
    OpenAICompatibleBackend,
    resolve_endpoint_spec,
    strip_markdown_json_fence,
)
from atomic_memory.reader import (
    build_reader_user_prompt,
    exact_profile_match,
    parse_reader_response,
)

FORMAL_G3_DIR = paths.OUTPUT_ROOT / "exp6_natural_blocks" / "formal_g3"
EXP5_DIR = paths.OUTPUT_ROOT / "exp5_validation"
PROBES_DIR = FORMAL_G3_DIR / "revision_probes"

RETEST_SEED = 20261202


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> List[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256_obj(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def build_backend(args: argparse.Namespace) -> Any:
    if args.backend == "ollama":
        kwargs = {"timeout_seconds": float(args.timeout)}
        if args.ollama_url:
            kwargs["base_url"] = str(args.ollama_url)
        return OllamaBackend(**kwargs)
    spec = resolve_endpoint_spec(
        provider=str(args.provider),
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        disable_thinking=not bool(args.allow_thinking),
    )
    return OpenAICompatibleBackend(spec, timeout_seconds=float(args.timeout))


def _load_rnb():
    spec = importlib.util.spec_from_file_location(
        "rnb", str(ROOT / "scripts/exp6_natural_blocks/run_natural_blocks.py")
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


# ============================================================
# SUBCOMMAND 1: READER TEST-RETEST CONSISTENCY (M7)
# ============================================================
def _build_retest_sample(reader_tag: str) -> Tuple[List[dict], Dict[str, dict]]:
    rnb = _load_rnb()
    manifest = read_json(FORMAL_G3_DIR / "batch_manifest.json")
    cases_by_id = {c["case_id"]: c for c in read_jsonl(FORMAL_G3_DIR / "cases.jsonl")}
    reader_dir = FORMAL_G3_DIR / "readers" / reader_tag
    rmeta = read_json(reader_dir / "reader_meta.json")
    orig_cache = {r["input_sha256"]: r for r in read_jsonl(reader_dir / "responses.jsonl")}
    jobs = rnb._build_reader_jobs(FORMAL_G3_DIR, manifest, cases_by_id, rmeta["reader_model"])

    # Map each trajectory step's state_eval
    step_eval_map: Dict[Tuple[str, str, str], dict] = {}
    for fp in sorted((FORMAL_G3_DIR / "updaters").glob("*.jsonl")):
        for tr in read_jsonl(fp):
            for st in tr["steps"]:
                step_eval_map[(tr["updater_tag"], tr["trajectory_id"], st["step_id"])] = st["state_eval"]

    # Classify each unique input hash deterministically by its strongest state stratum
    # Priority: target_contradiction > other_defect > clean
    prio = {"clean": 0, "other_defect": 1, "target_contradiction": 2}
    hash_to_job: Dict[str, dict] = {}
    hash_to_stratum: Dict[str, str] = {}
    for j in jobs:
        h = j["input_sha256"]
        ev = step_eval_map[(j["updater_tag"], j["trajectory_id"], j["step_id"])]
        if ev["state_clean"]:
            st_cat = "clean"
        elif ev["target_contradiction"]:
            st_cat = "target_contradiction"
        else:
            st_cat = "other_defect"
        if h not in hash_to_job:
            hash_to_job[h] = j
            hash_to_stratum[h] = st_cat
        elif prio[st_cat] > prio[hash_to_stratum[h]]:
            hash_to_stratum[h] = st_cat

    by_stratum: Dict[str, List[str]] = defaultdict(list)
    for h, st_cat in sorted(hash_to_stratum.items()):
        by_stratum[st_cat].append(h)

    rng = random.Random(RETEST_SEED)
    quotas = [("clean", 100), ("target_contradiction", 50), ("other_defect", 50)]
    selected_items: List[dict] = []
    for st_cat, quota in quotas:
        pool = list(by_stratum[st_cat])
        rng.shuffle(pool)
        for h in pool[:quota]:
            j = hash_to_job[h]
            selected_items.append(
                {
                    "input_sha256": h,
                    "stratum": st_cat,
                    "reader_model": rmeta["reader_model"],
                    "expected_values": j["expected_values"],
                    "payload": j["payload"],
                }
            )
    selected_items.sort(key=lambda x: (x["stratum"], x["input_sha256"]))
    return selected_items, orig_cache


def cmd_reader_retest(args: argparse.Namespace) -> None:
    reader_tag = str(args.reader_tag)
    out_dir = PROBES_DIR / ("retest_" + reader_tag)
    resp_path = out_dir / "retest_responses.jsonl"
    report_path = out_dir / "retest_report.json"

    items, orig_cache = _build_retest_sample(reader_tag)
    existing = {r["input_sha256"]: r for r in read_jsonl(resp_path)}

    if not args.check:
        out_dir.mkdir(parents=True, exist_ok=True)
        pending = [it for it in items if it["input_sha256"] not in existing]
        print(
            "Retest {!r}: total={}, cached={}, pending={}".format(
                reader_tag, len(items), len(existing), len(pending)
            )
        )
        if pending:
            backend = build_backend(args)
            snapshot = backend.describe(items[0]["reader_model"])

            def run_one(it: dict) -> dict:
                payload = it["payload"]
                cfg = GenerationConfig(**payload["generation_config"])
                t0 = time.perf_counter()
                resp = backend.generate(
                    system_prompt=payload["system_prompt"],
                    user_prompt=payload["user_prompt"],
                    config=cfg,
                    response_schema=payload["response_schema"],
                    request_id="retest_" + it["input_sha256"][:12],
                )
                return {
                    "input_sha256": it["input_sha256"],
                    "stratum": it["stratum"],
                    "reader_model": it["reader_model"],
                    "response_text": resp.text,
                    "usage": dict(resp.usage),
                    "metadata": dict(resp.metadata),
                    "model_snapshot": snapshot,
                    "latency_seconds": round(time.perf_counter() - t0, 4),
                    "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                }

            done = 0
            t0 = time.perf_counter()
            with resp_path.open("a", encoding="utf-8") as fh:
                if args.workers <= 1:
                    for it in pending:
                        rec = run_one(it)
                        fh.write(canonical_json(rec) + "\n")
                        fh.flush()
                        existing[rec["input_sha256"]] = rec
                        done += 1
                        if done % 25 == 0 or done == len(pending):
                            print("Retest progress {}/{} ({:.1f}s)".format(done, len(pending), time.perf_counter() - t0))
                else:
                    with ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
                        futs = [pool.submit(run_one, it) for it in pending]
                        for fut in as_completed(futs):
                            rec = fut.result()
                            fh.write(canonical_json(rec) + "\n")
                            fh.flush()
                            existing[rec["input_sha256"]] = rec
                            done += 1
                            if done % 25 == 0 or done == len(pending):
                                print("Retest progress {}/{} ({:.1f}s)".format(done, len(pending), time.perf_counter() - t0))

    missing = [it["input_sha256"] for it in items if it["input_sha256"] not in existing]
    if missing:
        raise RuntimeError("Missing {} retest responses for {!r}".format(len(missing), reader_tag))

    overall = Counter()
    by_st: Dict[str, Counter] = defaultdict(Counter)
    disagreements: List[dict] = []
    for it in items:
        h = it["input_sha256"]
        st_cat = it["stratum"]
        schema = it["payload"]["response_schema"]
        exp = it["expected_values"]
        raw1 = orig_cache[h]["response_text"]
        raw2 = existing[h]["response_text"]
        p1 = parse_reader_response(strip_markdown_json_fence(raw1), schema)
        p2 = parse_reader_response(strip_markdown_json_fence(raw2), schema)
        ok1 = exact_profile_match(p1, exp)
        ok2 = exact_profile_match(p2, exp)

        raw_eq = raw1 == raw2
        parsed_eq = p1 == p2
        score_eq = ok1 == ok2

        for c in (overall, by_st[st_cat]):
            c["n"] += 1
            c["raw_exact_match"] += int(raw_eq)
            c["parsed_exact_match"] += int(parsed_eq)
            c["score_agreement"] += int(score_eq)

        if not parsed_eq or not score_eq:
            disagreements.append(
                {
                    "input_sha256": h,
                    "stratum": st_cat,
                    "expected_values": exp,
                    "orig_parsed": p1,
                    "retest_parsed": p2,
                    "orig_score": ok1,
                    "retest_score": ok2,
                }
            )

    def _fmt(c: Counter) -> dict:
        n = c["n"]
        return {
            "n": n,
            "raw_exact_match": c["raw_exact_match"],
            "raw_exact_match_pct": round(100.0 * c["raw_exact_match"] / n, 2) if n else 0.0,
            "parsed_exact_match": c["parsed_exact_match"],
            "parsed_exact_match_pct": round(100.0 * c["parsed_exact_match"] / n, 2) if n else 0.0,
            "score_agreement": c["score_agreement"],
            "score_agreement_pct": round(100.0 * c["score_agreement"] / n, 2) if n else 0.0,
        }

    report = {
        "probe": "reader_test_retest_consistency",
        "reader_tag": reader_tag,
        "reader_model": items[0]["reader_model"],
        "sample_seed": RETEST_SEED,
        "overall": _fmt(overall),
        "by_stratum": {k: _fmt(v) for k, v in sorted(by_st.items())},
        "disagreements": disagreements,
    }
    report_text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.check:
        if not report_path.is_file() or report_path.read_text(encoding="utf-8") != report_text:
            raise RuntimeError("Saved retest report differs from recomputation: " + str(report_path))
        print(json.dumps({"status": "OK", "files_written": 0, "overall": report["overall"]}, indent=2))
        return
    report_path.write_text(report_text, encoding="utf-8")
    print(report_text)


# ============================================================
# SUBCOMMAND 2: STUDY 1 DISTANCE & TIMESTAMP CONTROLS (M4)
# ============================================================
def _build_order_control_jobs(reader_model: str) -> List[dict]:
    cases_by_id = {c["case_id"]: c for c in read_jsonl(EXP5_DIR / "cases.jsonl")}
    exp5_plan = [r for r in read_jsonl(EXP5_DIR / "reader_plan.jsonl") if r.get("variant") == "contradiction"]
    exp5_plan.sort(key=lambda r: r["case_id"])

    jobs: List[dict] = []
    for row in exp5_plan:
        cid = row["case_id"]
        case = cases_by_id[cid]
        new_sent = case["update"]["new_fact"]["current_text"]
        old_sent = case["update"]["old_fact"]["current_text"]
        sys_prompt = row["payload"]["system_prompt"]
        schema = row["payload"]["response_schema"]
        attrs = row["attributes"]
        labels = {a: str(ATTRIBUTE_SPECS[a]["label"]) for a in attrs}
        subj = row["subject"]

        # Find the unit containing the contradicting pair (new_sent, old_sent)
        orig_mem = row["memory"]
        variants_mem: Dict[str, List[dict]] = {}

        # Split each unit cleanly into sentences
        def _split_sents(txt: str) -> List[str]:
            parts = [p.strip() for p in txt.split(". ") if p.strip()]
            return [p if p.endswith(".") else p + "." for p in parts]

        # 1) separated_no ([new, u1, u2, old]) and separated_on ([old, u1, u2, new])
        sep_no: List[dict] = []
        sep_on: List[dict] = []
        # 2) timestamped_no ([2026-03] new, [2025-09] old adjacent) and timestamped_on ([2025-09] old, [2026-03] new adjacent)
        ts_no: List[dict] = []
        ts_on: List[dict] = []

        found_pair = False
        for unit in orig_mem:
            sents = _split_sents(unit["text"])
            if new_sent in sents and old_sent in sents:
                found_pair = True
                others = [s for s in sents if s not in (new_sent, old_sent)]
                assert len(others) == 2, f"Expected 2 other sents in {cid}, got {others}"
                sep_no.append({"memory_id": unit["memory_id"], "text": " ".join([new_sent, others[0], others[1], old_sent])})
                sep_on.append({"memory_id": unit["memory_id"], "text": " ".join([old_sent, others[0], others[1], new_sent])})

                # Keep exact original positions of non-target sentences for timestamped!
                ts_sents_no = []
                ts_sents_on = []
                i = 0
                while i < len(sents):
                    if sents[i] == new_sent and i + 1 < len(sents) and sents[i + 1] == old_sent:
                        ts_sents_no.append("[2026-03] " + new_sent)
                        ts_sents_no.append("[2025-09] " + old_sent)
                        ts_sents_on.append("[2025-09] " + old_sent)
                        ts_sents_on.append("[2026-03] " + new_sent)
                        i += 2
                    else:
                        ts_sents_no.append("[2025-09] " + sents[i])
                        ts_sents_on.append("[2025-09] " + sents[i])
                        i += 1
                ts_no.append({"memory_id": unit["memory_id"], "text": " ".join(ts_sents_no)})
                ts_on.append({"memory_id": unit["memory_id"], "text": " ".join(ts_sents_on)})
            else:
                sep_no.append(dict(unit))
                sep_on.append(dict(unit))
                ts_unit_txt = " ".join("[2025-09] " + s for s in sents)
                ts_no.append({"memory_id": unit["memory_id"], "text": ts_unit_txt})
                ts_on.append({"memory_id": unit["memory_id"], "text": ts_unit_txt})

        assert found_pair, f"Did not find adjacent contradiction pair in {cid}"
        variants_mem = {
            "separated_no": sep_no,
            "separated_on": sep_on,
            "timestamped_no": ts_no,
            "timestamped_on": ts_on,
        }

        for vname, vmem in variants_mem.items():
            user_prompt = build_reader_user_prompt(
                memory=vmem, subject=subj, attributes=attrs, labels=labels
            )
            payload = {
                "system_prompt": sys_prompt,
                "user_prompt": user_prompt,
                "generation_config": {
                    "model": str(reader_model),
                    "temperature": 0.0,
                    "seed": 42,
                    "max_output_tokens": 96,
                    "context_window": 8192,
                },
                "response_schema": schema,
            }
            jobs.append(
                {
                    "job_id": f"{cid}__{vname}",
                    "case_id": cid,
                    "variant": vname,
                    "subject": subj,
                    "target_attribute": case["update"]["new_fact"]["attribute"],
                    "new_value": case["update"]["new_fact"]["value"],
                    "old_value": case["update"]["old_fact"]["value"],
                    "expected_values": row["expected_values"],
                    "input_sha256": sha256_obj(payload),
                    "payload": payload,
                }
            )
    return jobs


def cmd_order_controls(args: argparse.Namespace) -> None:
    reader_tag = str(args.reader_tag)
    out_dir = PROBES_DIR / ("order_controls_" + reader_tag)
    resp_path = out_dir / "responses.jsonl"
    report_path = out_dir / "order_controls_report.json"
    if args.model:
        reader_model = str(args.model)
    elif args.check and report_path.is_file():
        reader_model = str(json.loads(report_path.read_text(encoding="utf-8"))["reader_model"])
    else:
        raise ValueError("--model is required unless --check finds an existing report.")

    jobs = _build_order_control_jobs(reader_model)
    existing = {r["input_sha256"]: r for r in read_jsonl(resp_path)}

    if not args.check:
        out_dir.mkdir(parents=True, exist_ok=True)
        pending = [j for j in jobs if j["input_sha256"] not in existing]
        print(
            "Order controls {!r} ({}): total={}, cached={}, pending={}".format(
                reader_tag, reader_model, len(jobs), len(existing), len(pending)
            )
        )
        if pending:
            backend = build_backend(args)
            snapshot = backend.describe(reader_model)

            def run_one(j: dict) -> dict:
                payload = j["payload"]
                cfg = GenerationConfig(**payload["generation_config"])
                t0 = time.perf_counter()
                resp = backend.generate(
                    system_prompt=payload["system_prompt"],
                    user_prompt=payload["user_prompt"],
                    config=cfg,
                    response_schema=payload["response_schema"],
                    request_id="ord_" + j["input_sha256"][:12],
                )
                return {
                    "input_sha256": j["input_sha256"],
                    "job_id": j["job_id"],
                    "reader_model": reader_model,
                    "response_text": resp.text,
                    "usage": dict(resp.usage),
                    "metadata": dict(resp.metadata),
                    "model_snapshot": snapshot,
                    "latency_seconds": round(time.perf_counter() - t0, 4),
                    "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                }

            done = 0
            t0 = time.perf_counter()
            with resp_path.open("a", encoding="utf-8") as fh:
                if args.workers <= 1:
                    for j in pending:
                        rec = run_one(j)
                        fh.write(canonical_json(rec) + "\n")
                        fh.flush()
                        existing[rec["input_sha256"]] = rec
                        done += 1
                        if done % 25 == 0 or done == len(pending):
                            print("Order controls progress {}/{} ({:.1f}s)".format(done, len(pending), time.perf_counter() - t0))
                else:
                    with ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
                        futs = [pool.submit(run_one, j) for j in pending]
                        for fut in as_completed(futs):
                            rec = fut.result()
                            fh.write(canonical_json(rec) + "\n")
                            fh.flush()
                            existing[rec["input_sha256"]] = rec
                            done += 1
                            if done % 25 == 0 or done == len(pending):
                                print("Order controls progress {}/{} ({:.1f}s)".format(done, len(pending), time.perf_counter() - t0))

    missing = [j["input_sha256"] for j in jobs if j["input_sha256"] not in existing]
    if missing:
        raise RuntimeError("Missing {} order-control responses for {!r}".format(len(missing), reader_tag))

    by_variant_dist: Dict[str, Counter] = defaultdict(Counter)
    by_variant_em: Dict[str, int] = defaultdict(int)
    by_case_var: Dict[Tuple[str, str], Tuple[bool, dict]] = {}

    for j in jobs:
        raw = strip_markdown_json_fence(existing[j["input_sha256"]]["response_text"])
        parsed = parse_reader_response(raw, j["payload"]["response_schema"])
        em = exact_profile_match(parsed, j["expected_values"])
        by_variant_em[j["variant"]] += int(em)
        by_case_var[(j["case_id"], j["variant"])] = (em, parsed or {})

        val = (parsed or {}).get(j["target_attribute"])
        if val == j["new_value"]:
            cat = "new_val"
        elif val == j["old_value"]:
            cat = "old_val"
        elif val == "UNKNOWN":
            cat = "UNKNOWN"
        else:
            cat = "other_or_both"
        by_variant_dist[j["variant"]][cat] += 1

    pair_summary = {}
    case_ids = sorted({j["case_id"] for j in jobs})
    for prefix in ("separated", "timestamped"):
        v_no = prefix + "_no"
        v_on = prefix + "_on"
        trans = Counter()
        changed_profiles = 0
        for cid in case_ids:
            em1, p1 = by_case_var[(cid, v_no)]
            em2, p2 = by_case_var[(cid, v_on)]
            trans[f"{int(em1)}->{int(em2)}"] += 1
            if p1 != p2:
                changed_profiles += 1
        pair_summary[prefix] = {
            "n": len(case_ids),
            "no_exact_match": by_variant_em[v_no],
            "on_exact_match": by_variant_em[v_on],
            "net_shift_pp": round(100.0 * (by_variant_em[v_on] - by_variant_em[v_no]) / len(case_ids), 2),
            "changed_profiles": changed_profiles,
            "transitions": dict(sorted(trans.items())),
            "no_answer_dist": dict(sorted(by_variant_dist[v_no].items())),
            "on_answer_dist": dict(sorted(by_variant_dist[v_on].items())),
        }

    report = {
        "probe": "study1_order_distance_and_timestamp_controls",
        "reader_tag": reader_tag,
        "reader_model": reader_model,
        "results": pair_summary,
    }
    report_text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.check:
        if not report_path.is_file() or report_path.read_text(encoding="utf-8") != report_text:
            raise RuntimeError("Saved order-controls report differs from recomputation: " + str(report_path))
        print(json.dumps({"status": "OK", "files_written": 0, "results": pair_summary}, indent=2))
        return
    report_path.write_text(report_text, encoding="utf-8")
    print(report_text)


def main() -> None:
    parser = argparse.ArgumentParser(description="CL Squib Major Revision probes.")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_backend_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--backend", choices=("ollama", "openai"), default="openai")
        p.add_argument("--provider", default="deepseek")
        p.add_argument("--base-url", default=None)
        p.add_argument("--api-key-env", default=None)
        p.add_argument("--ollama-url", default=None)
        p.add_argument("--allow-thinking", action="store_true")
        p.add_argument("--timeout", type=float, default=120.0)
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--check", action="store_true")

    p_rt = sub.add_parser("reader-retest")
    p_rt.add_argument("--reader-tag", required=True)
    add_backend_args(p_rt)

    p_oc = sub.add_parser("order-controls")
    p_oc.add_argument("--reader-tag", required=True)
    p_oc.add_argument("--model", default=None)
    add_backend_args(p_oc)

    args = parser.parse_args()
    if args.command == "reader-retest":
        cmd_reader_retest(args)
    elif args.command == "order-controls":
        cmd_order_controls(args)


if __name__ == "__main__":
    main()
