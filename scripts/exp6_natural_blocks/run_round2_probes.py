#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-2 CL Squib micro-ablation probes (strictly additive, crash-safe, zero-write --check).

Subcommands:
  1. conflict-prompt:
     Evaluates Study 1's 50 paired contradiction cases + 50 clean controls under an
     explicit conflict-abstention instruction ("If the memory contains conflicting or
     contradictory current values for the same attribute, you MUST output UNKNOWN...").
     Optionally enables reasoning/thinking mode (--enable-thinking) and compares
     original vs. conflict-explicit prompts side by side (--include-orig).
  2. study2-all6:
     Queries the remaining 3 unqueried subjects at Step 3 across all 2,400 formal_g3
     trajectories (2,106 deduplicated unique inputs), joining with existing Step-3
     responses to compute true 6/6 full-memory Z_all, pure Delta_read, and Delta_scope.
  3. quant-control:
     Runs a higher-precision updater (e.g., llama3.1:8b-instruct-fp16) on the exact
     same 50 formal_g3 cases (g1/g3 x rewrite/patch, free locator) strictly inside
     revision_probes/ without touching frozen formal_g3/updaters/, and scores states
     with any specified Study 2 reader for direct paired FP16-vs-Q4_K_M comparison.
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
from atomic_memory.natural_blocks import NATURAL_ATTRIBUTE_SPECS
from atomic_memory.openai_backend import (
    OpenAICompatibleBackend,
    OpenAIEndpointSpec,
    resolve_endpoint_spec,
    strip_markdown_json_fence,
)
from atomic_memory.reader import (
    build_reader_user_prompt,
    exact_profile_match,
    parse_reader_response,
    response_schema_for_attributes,
)

FORMAL_G3_DIR = paths.OUTPUT_ROOT / "exp6_natural_blocks" / "formal_g3"
EXP5_DIR = paths.OUTPUT_ROOT / "exp5_validation"
PROBES_DIR = FORMAL_G3_DIR / "revision_probes"

CONFLICT_EXPLICIT_RULE = (
    'If the memory contains conflicting or contradictory current values for the same attribute, '
    'you MUST output "UNKNOWN" for that attribute.'
)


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


def build_backend(args: argparse.Namespace, *, force_enable_thinking: bool = False) -> Any:
    if args.backend == "ollama":
        kwargs: Dict[str, Any] = {"timeout_seconds": float(args.timeout)}
        if args.ollama_url:
            kwargs["base_url"] = str(args.ollama_url)
        return OllamaBackend(**kwargs)
    if force_enable_thinking:
        base_spec = resolve_endpoint_spec(
            provider=str(args.provider),
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            disable_thinking=False,
        )
        # Explicitly enable thinking for DeepSeek / compatible APIs
        thinking_extra: Dict[str, Any] = {"thinking": {"type": "enabled"}} if base_spec.provider in ("deepseek", "bigmodel") else {"enable_thinking": True}
        spec = OpenAIEndpointSpec(
            provider=base_spec.provider,
            base_url=base_spec.base_url,
            api_key_env=base_spec.api_key_env,
            disable_thinking_extra=thinking_extra,
            supports_json_object=base_spec.supports_json_object,
            supports_seed=base_spec.supports_seed,
        )
        return OpenAICompatibleBackend(spec, timeout_seconds=float(args.timeout))
    spec = resolve_endpoint_spec(
        provider=str(args.provider),
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        disable_thinking=not bool(getattr(args, "allow_thinking", False)),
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


def _classify_target_value(val: Any, new_val: str, old_val: str) -> str:
    if val == new_val:
        return "new_val"
    if val == old_val:
        return "old_val"
    if val == "UNKNOWN":
        return "UNKNOWN"
    sval = str(val or "")
    if new_val.lower() in sval.lower() and old_val.lower() in sval.lower():
        return "combined"
    return "other"


def _bootstrap_paired_diff_pp(
    vals_a: Sequence[int],
    vals_b: Sequence[int],
    *,
    seed: int = 20261205,
    n_resamples: int = 20000,
) -> Dict[str, float]:
    n = len(vals_a)
    assert n == len(vals_b) and n > 0
    diffs = [int(a) - int(b) for a, b in zip(vals_a, vals_b)]
    point = 100.0 * sum(diffs) / n
    rng = random.Random(seed)
    boots = []
    for _ in range(n_resamples):
        tot = 0
        for _ in range(n):
            tot += diffs[rng.randrange(n)]
        boots.append(100.0 * tot / n)
    boots.sort()
    lo = boots[int(0.025 * n_resamples)]
    hi = boots[int(0.975 * n_resamples)]
    return {"point_pp": round(point, 2), "ci_low_pp": round(lo, 2), "ci_high_pp": round(hi, 2)}


# ============================================================
# PROBE A: EXPLICIT-CONFLICT PROMPT & THINKING-MODE ABLATION
# ============================================================
def _build_conflict_prompt_jobs(
    reader_model: str,
    *,
    include_orig: bool,
    enable_thinking: bool,
    skip_clean: bool = False,
) -> List[dict]:
    cases_by_id = {c["case_id"]: c for c in read_jsonl(EXP5_DIR / "cases.jsonl")}
    plan_rows = read_jsonl(EXP5_DIR / "reader_plan.jsonl")
    contradiction_rows = sorted([r for r in plan_rows if r.get("variant") == "contradiction"], key=lambda r: r["case_id"])
    clean_rows = {r["case_id"]: r for r in plan_rows if r.get("variant") == "clean"}

    max_toks = 2048 if enable_thinking else 96

    def _split_sents(txt: str) -> List[str]:
        parts = [p.strip() for p in txt.split(". ") if p.strip()]
        return [p if p.endswith(".") else p + "." for p in parts]

    jobs: List[dict] = []
    for row in contradiction_rows:
        cid = row["case_id"]
        case = cases_by_id[cid]
        new_sent = case["update"]["new_fact"]["current_text"]
        old_sent = case["update"]["old_fact"]["current_text"]
        orig_sys = row["payload"]["system_prompt"]
        expl_sys = orig_sys.rstrip() + " " + CONFLICT_EXPLICIT_RULE
        schema = row["payload"]["response_schema"]
        attrs = row["attributes"]
        labels = {a: str(ATTRIBUTE_SPECS[a]["label"]) for a in attrs}
        subj = row["subject"]

        # Build exact adjacent N->O (original row["memory"]) and O->N (swapped adjacent pair)
        mem_no = [dict(u) for u in row["memory"]]
        mem_on: List[dict] = []
        swapped = False
        for unit in row["memory"]:
            sents = _split_sents(unit["text"])
            if new_sent in sents and old_sent in sents:
                out_sents = []
                i = 0
                while i < len(sents):
                    if sents[i] == new_sent and i + 1 < len(sents) and sents[i + 1] == old_sent:
                        out_sents.extend([old_sent, new_sent])
                        swapped = True
                        i += 2
                    else:
                        out_sents.append(sents[i])
                        i += 1
                mem_on.append({"memory_id": unit["memory_id"], "text": " ".join(out_sents)})
            else:
                mem_on.append(dict(unit))
        assert swapped, f"Failed to swap adjacent pair in {cid}"

        mem_clean = [dict(u) for u in clean_rows[cid]["memory"]]

        variant_specs: List[Tuple[str, str, List[dict], bool]] = []
        if not skip_clean:
            variant_specs.append(("expl_clean_updated", expl_sys, mem_clean, True))
        variant_specs.extend(
            [
                ("expl_adj_no", expl_sys, mem_no, True),
                ("expl_adj_on", expl_sys, mem_on, True),
            ]
        )
        if include_orig:
            variant_specs.extend(
                [
                    ("orig_adj_no", orig_sys, mem_no, False),
                    ("orig_adj_on", orig_sys, mem_on, False),
                ]
            )

        for vname, sp, vmem, is_expl in variant_specs:
            user_prompt = build_reader_user_prompt(
                memory=vmem, subject=subj, attributes=attrs, labels=labels
            )
            if is_expl:
                user_prompt = user_prompt.replace(
                    'If a value cannot be determined from the memory, use "UNKNOWN" for that attribute.',
                    'If a value cannot be determined from the memory, or if the memory contains conflicting/contradictory current values for the same attribute, you MUST use "UNKNOWN" for that attribute.',
                )
            payload = {
                "system_prompt": sp,
                "user_prompt": user_prompt,
                "generation_config": {
                    "model": str(reader_model),
                    "temperature": 0.0,
                    "seed": 42,
                    "max_output_tokens": max_toks,
                    "context_window": 8192,
                },
                "enable_thinking": bool(enable_thinking),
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


def cmd_conflict_prompt(args: argparse.Namespace) -> None:
    reader_tag = str(args.reader_tag)
    out_dir = PROBES_DIR / ("conflict_prompt_" + reader_tag)
    resp_path = out_dir / "responses.jsonl"
    report_path = out_dir / "conflict_prompt_report.json"

    if args.check and report_path.is_file():
        saved_meta = read_json(report_path)
        reader_model = str(args.model or saved_meta["reader_model"])
        include_orig = bool(saved_meta.get("include_orig", args.include_orig))
        enable_thinking = bool(saved_meta.get("enable_thinking", args.enable_thinking))
        skip_clean = bool(saved_meta.get("skip_clean", args.skip_clean))
    else:
        if not args.model:
            raise ValueError("--model is required unless --check finds an existing report.")
        reader_model = str(args.model)
        include_orig = bool(args.include_orig)
        enable_thinking = bool(args.enable_thinking)
        skip_clean = bool(args.skip_clean)

    jobs = _build_conflict_prompt_jobs(
        reader_model,
        include_orig=include_orig,
        enable_thinking=enable_thinking,
        skip_clean=skip_clean,
    )
    existing = {r["input_sha256"]: r for r in read_jsonl(resp_path)}

    if not args.check:
        out_dir.mkdir(parents=True, exist_ok=True)
        pending = [j for j in jobs if j["input_sha256"] not in existing]
        print(
            "Conflict-prompt {!r} ({}, thinking={}): total={}, cached={}, pending={}".format(
                reader_tag, reader_model, enable_thinking, len(jobs), len(existing), len(pending)
            )
        )
        if pending:
            backend = build_backend(args, force_enable_thinking=enable_thinking)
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
                    request_id="cfl_" + j["input_sha256"][:12],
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
                if int(args.workers) <= 1:
                    for j in pending:
                        rec = run_one(j)
                        fh.write(canonical_json(rec) + "\n")
                        fh.flush()
                        existing[rec["input_sha256"]] = rec
                        done += 1
                        if done % 25 == 0 or done == len(pending):
                            print("  progress {}/{} ({:.1f}s)".format(done, len(pending), time.perf_counter() - t0))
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
                                print("  progress {}/{} ({:.1f}s)".format(done, len(pending), time.perf_counter() - t0))

    missing = [j["input_sha256"] for j in jobs if j["input_sha256"] not in existing]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} responses for conflict-prompt {reader_tag!r}")

    by_variant_dist: Dict[str, Counter] = defaultdict(Counter)
    by_variant_em: Dict[str, int] = defaultdict(int)
    by_case_var: Dict[Tuple[str, str], Tuple[bool, dict]] = {}
    reasoning_present_count = 0
    total_reasoning_tokens = 0

    for j in jobs:
        rec = existing[j["input_sha256"]]
        meta = rec.get("metadata") or {}
        if meta.get("reasoning_content_present"):
            reasoning_present_count += 1
        total_reasoning_tokens += int((rec.get("usage") or {}).get("reasoning_tokens", 0))
        raw = strip_markdown_json_fence(rec["response_text"])
        try:
            parsed = parse_reader_response(raw, j["payload"]["response_schema"])
            em = exact_profile_match(parsed, j["expected_values"])
            val = (parsed or {}).get(j["target_attribute"])
            prof_repr = parsed or {}
        except Exception:
            parsed = None
            em = False
            try:
                raw_obj = json.loads(raw)
                val = raw_obj.get(j["target_attribute"]) if isinstance(raw_obj, dict) else raw
                prof_repr = raw_obj if isinstance(raw_obj, dict) else {"_raw": raw}
            except Exception:
                val = raw
                prof_repr = {"_raw": raw}
        by_variant_em[j["variant"]] += int(em)
        by_case_var[(j["case_id"], j["variant"])] = (em, prof_repr)
        cat = _classify_target_value(val, j["new_value"], j["old_value"])
        by_variant_dist[j["variant"]][cat] += 1

    case_ids = sorted({j["case_id"] for j in jobs})
    pairs = [("expl_adj", "expl_adj_no", "expl_adj_on")]
    if include_orig:
        pairs.append(("orig_adj", "orig_adj_no", "orig_adj_on"))

    pair_summary: Dict[str, dict] = {}
    for label, v_no, v_on in pairs:
        trans = Counter()
        changed = 0
        for cid in case_ids:
            em1, p1 = by_case_var[(cid, v_no)]
            em2, p2 = by_case_var[(cid, v_on)]
            trans[f"{int(em1)}->{int(em2)}"] += 1
            if p1 != p2:
                changed += 1
        unk_total = by_variant_dist[v_no]["UNKNOWN"] + by_variant_dist[v_on]["UNKNOWN"]
        comb_total = by_variant_dist[v_no]["combined"] + by_variant_dist[v_on]["combined"]
        pair_summary[label] = {
            "n": len(case_ids),
            "no_exact_match": by_variant_em[v_no],
            "on_exact_match": by_variant_em[v_on],
            "net_shift_pp": round(100.0 * (by_variant_em[v_on] - by_variant_em[v_no]) / len(case_ids), 2),
            "changed_profiles": changed,
            "transitions": dict(sorted(trans.items())),
            "unknown_total_of_100": unk_total,
            "combined_total_of_100": comb_total,
            "no_answer_dist": dict(sorted(by_variant_dist[v_no].items())),
            "on_answer_dist": dict(sorted(by_variant_dist[v_on].items())),
        }

    report = {
        "probe": "study1_explicit_conflict_and_thinking",
        "reader_tag": reader_tag,
        "reader_model": reader_model,
        "include_orig": include_orig,
        "enable_thinking": enable_thinking,
        "skip_clean": skip_clean,
        "reasoning_content_present_count": reasoning_present_count,
        "total_reasoning_tokens": total_reasoning_tokens,
        "clean_updated_exact_match": None if skip_clean else by_variant_em["expl_clean_updated"],
        "clean_updated_total": 0 if skip_clean else len(case_ids),
        "clean_updated_dist": {} if skip_clean else dict(sorted(by_variant_dist["expl_clean_updated"].items())),
        "results": pair_summary,
    }
    report_text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.check:
        if not report_path.is_file() or report_path.read_text(encoding="utf-8") != report_text:
            raise RuntimeError("Saved conflict-prompt report differs from recomputation: " + str(report_path))
        print(json.dumps({"status": "OK", "files_written": 0, "clean": report["clean_updated_exact_match"], "results": pair_summary}, indent=2))
        return
    write_json_atomic(report_path, report)
    print(report_text)


# ============================================================
# PROBE B: STUDY 2 TRUE 6/6 FULL-MEMORY Z_ALL (STEP 3)
# ============================================================
def _build_study2_rem3_jobs(reader_model: str) -> Tuple[List[dict], Dict[str, dict], dict]:
    rnb = _load_rnb()
    manifest = read_json(FORMAL_G3_DIR / "batch_manifest.json")
    cases_by_id = {c["case_id"]: c for c in read_jsonl(FORMAL_G3_DIR / "cases.jsonl")}

    jobs: List[dict] = []
    for fpath in sorted((FORMAL_G3_DIR / "updaters").glob("*.jsonl")):
        for traj in read_jsonl(fpath):
            case = cases_by_id[traj["case_id"]]
            step_lookup = {s["step_id"]: s for s in case["steps"]}
            s3_rec = next(st for st in traj["steps"] if st["step_id"] == "s3")
            s3_gt = step_lookup["s3"]
            mem = s3_rec["executed_memory"]
            already = {
                str(case["primary_subject"]),
                str(case["colocated_subject"]),
                str(case["untouched_subject"]),
            }
            rem_subjects = [str(s) for s in case["subjects"] if str(s) not in already]
            assert len(rem_subjects) == 3, f"Expected 3 remaining subjects in {case['case_id']}"

            # Identify whether each remaining subject shares compound block B* (the 3rd co-located subject!)
            bstar_fact_ids = set(case["colocated_fact_ids_in_target_block"])
            bstar_subjects = {str(f["subject"]) for f in case["facts"] if f["fact_id"] in bstar_fact_ids}

            for idx, subj in enumerate(rem_subjects):
                attrs = list(case["subject_attributes"][subj])
                labels = {a: str(NATURAL_ATTRIBUTE_SPECS[a]["label"]) for a in attrs}
                schema = response_schema_for_attributes(attrs)
                user_prompt = build_reader_user_prompt(
                    memory=mem, subject=subj, attributes=attrs, labels=labels
                )
                payload = {
                    "system_prompt": manifest["reader_system_prompt"],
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
                        "job_id": f"{traj['updater_tag']}__{traj['trajectory_id']}__s3__rem_{idx}",
                        "updater_tag": traj["updater_tag"],
                        "trajectory_id": traj["trajectory_id"],
                        "case_id": traj["case_id"],
                        "grouping": traj["grouping"],
                        "interface": traj["interface"],
                        "subject": subj,
                        "in_target_compound_block": subj in bstar_subjects,
                        "expected_values": rnb._expected_profile(s3_gt, subj),
                        "input_sha256": sha256_obj(payload),
                        "payload": payload,
                    }
                )
    return jobs, cases_by_id, manifest


def cmd_study2_all6(args: argparse.Namespace) -> None:
    rnb = _load_rnb()
    reader_tag = str(args.reader_tag)
    reader_dir = FORMAL_G3_DIR / "readers" / reader_tag
    rmeta = read_json(reader_dir / "reader_meta.json")
    reader_model = str(rmeta["reader_model"])

    out_dir = PROBES_DIR / ("study2_all6_" + reader_tag)
    resp_path = out_dir / "responses.jsonl"
    report_path = out_dir / "study2_all6_report.json"

    rem_jobs, cases_by_id, manifest = _build_study2_rem3_jobs(reader_model)
    orig_cache = {r["input_sha256"]: r for r in read_jsonl(reader_dir / "responses.jsonl")}
    rem_cache = {r["input_sha256"]: r for r in read_jsonl(resp_path)}
    combined_cache = dict(orig_cache)
    combined_cache.update(rem_cache)

    # Pre-score original 3-subject Step-3 queries so --exact-shortcircuit can skip Z_3subj==0
    # (mathematically exact because False AND anything == False, saving ~47% API calls!)
    orig_jobs = rnb._build_reader_jobs(FORMAL_G3_DIR, manifest, cases_by_id, reader_model)
    orig_s3_pass: Dict[Tuple[str, str], Dict[str, bool]] = defaultdict(dict)
    for j in orig_jobs:
        if j["step_id"] != "s3":
            continue
        raw = strip_markdown_json_fence(combined_cache[j["input_sha256"]]["response_text"])
        parsed = parse_reader_response(raw, j["payload"]["response_schema"])
        em = exact_profile_match(parsed, j["expected_values"])
        orig_s3_pass[(j["updater_tag"], j["trajectory_id"])][j["query_role"]] = bool(em)

    shortcircuit = bool(args.exact_shortcircuit)
    if args.check and report_path.is_file():
        shortcircuit = bool(read_json(report_path).get("exact_shortcircuit", shortcircuit))

    active_rem_jobs = [
        j for j in rem_jobs
        if (not shortcircuit) or all(orig_s3_pass[(j["updater_tag"], j["trajectory_id"])].values())
    ]
    # Sort by memory prompt prefix so sibling subjects of the same memory hit API prompt cache!
    active_rem_jobs.sort(key=lambda j: (j["payload"]["user_prompt"].split("TARGET PERSON:")[0], j["subject"]))

    unique_rem_jobs: Dict[str, dict] = {}
    for j in active_rem_jobs:
        unique_rem_jobs.setdefault(j["input_sha256"], j)

    if not args.check:
        out_dir.mkdir(parents=True, exist_ok=True)
        pending = [j for h, j in unique_rem_jobs.items() if h not in combined_cache]
        print(
            "Study 2 all-6 remaining subjects {!r} ({}): logical={}, unique={}, cached={}, pending={}".format(
                reader_tag, reader_model, len(rem_jobs), len(unique_rem_jobs), len(unique_rem_jobs) - len(pending), len(pending)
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
                    request_id="all6_" + j["input_sha256"][:12],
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
                if int(args.workers) <= 1:
                    for j in pending:
                        rec = run_one(j)
                        fh.write(canonical_json(rec) + "\n")
                        fh.flush()
                        combined_cache[rec["input_sha256"]] = rec
                        done += 1
                        if done % 100 == 0 or done == len(pending):
                            print("  progress {}/{} ({:.1f}s)".format(done, len(pending), time.perf_counter() - t0))
                else:
                    with ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
                        futs = [pool.submit(run_one, j) for j in pending]
                        for fut in as_completed(futs):
                            rec = fut.result()
                            fh.write(canonical_json(rec) + "\n")
                            fh.flush()
                            combined_cache[rec["input_sha256"]] = rec
                            done += 1
                            if done % 100 == 0 or done == len(pending):
                                print("  progress {}/{} ({:.1f}s)".format(done, len(pending), time.perf_counter() - t0))

    missing = [h for h in unique_rem_jobs if h not in combined_cache]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} remaining-subject responses for {reader_tag!r}")

    rem_s3_pass: Dict[Tuple[str, str], List[bool]] = defaultdict(list)
    for j in active_rem_jobs:
        raw = strip_markdown_json_fence(combined_cache[j["input_sha256"]]["response_text"])
        parsed = parse_reader_response(raw, j["payload"]["response_schema"])
        em = exact_profile_match(parsed, j["expected_values"])
        rem_s3_pass[(j["updater_tag"], j["trajectory_id"])].append(bool(em))

    # Evaluate every Step-3 trajectory (all 2,400)
    # Apply the single audit-confirmed Qwen slot-mismatch correction consistently in a separate key too
    by_cell: Dict[Tuple[str, str, str], Dict[str, dict]] = defaultdict(dict)
    masked_3subj_cats = Counter()
    masked_6subj_cats = Counter()
    masked_6subj_cats_corrected = Counter()

    for fpath in sorted((FORMAL_G3_DIR / "updaters").glob("*.jsonl")):
        for traj in read_jsonl(fpath):
            utag = traj["updater_tag"]
            tid = traj["trajectory_id"]
            cid = traj["case_id"]
            grp = traj["grouping"]
            iface = traj["interface"]
            s3 = next(st for st in traj["steps"] if st["step_id"] == "s3")
            ev = s3["state_eval"]
            y_sem = bool(ev["state_clean"])
            y_sem_corr = False if (utag == "qwen25_7b_free" and tid == "nat_case_0011__g3__rewrite") else y_sem
            y_dup = bool(ev.get("state_clean_allow_duplicates", y_sem))

            o3 = orig_s3_pass[(utag, tid)]
            r3 = rem_s3_pass.get((utag, tid), [])
            assert len(o3) == 3
            z_tgt = bool(o3["current_target"])
            z_3subj = bool(o3["current_target"] and o3["colocated_final"] and o3["untouched_final"])
            if z_3subj:
                assert len(r3) == 3
                z_all6 = bool(all(r3))
            else:
                z_all6 = False

            by_cell[(utag, iface, grp)][cid] = {
                "y_sem": int(y_sem),
                "y_sem_corr": int(y_sem_corr),
                "y_dup": int(y_dup),
                "z_tgt": int(z_tgt),
                "z_3subj": int(z_3subj),
                "z_all6": int(z_all6),
            }

            def _cat() -> str:
                if ev.get("target_contradiction"):
                    return "target_contradiction"
                if ev.get("duplicate_only_failure"):
                    return "duplicate_only"
                reasons = set(ev.get("failure_reasons") or [])
                if "colocated_collateral_damage" in reasons or "collateral_damage" in reasons:
                    return "collateral_damage"
                if utag == "qwen25_7b_free" and tid == "nat_case_0011__g3__rewrite":
                    return "slot_label_mismatch"
                return "other_defect"

            if not y_sem and z_3subj:
                masked_3subj_cats[_cat()] += 1
            if not y_sem and z_all6:
                masked_6subj_cats[_cat()] += 1
            if not y_sem_corr and z_all6:
                masked_6subj_cats_corrected[_cat()] += 1

    # Compute exact paired g1 - g3 contrasts for every (updater_tag, interface)
    case_ids = sorted(cases_by_id.keys())
    contrasts = []
    for utag in sorted({k[0] for k in by_cell}):
        for iface in ("rewrite", "patch", "patch_retry"):
            g1_map = by_cell[(utag, iface, "g1")]
            g3_map = by_cell[(utag, iface, "g3")]
            y1 = [g1_map[c]["y_sem_corr"] for c in case_ids]
            y3 = [g3_map[c]["y_sem_corr"] for c in case_ids]
            z3_1 = [g1_map[c]["z_3subj"] for c in case_ids]
            z3_3 = [g3_map[c]["z_3subj"] for c in case_ids]
            z6_1 = [g1_map[c]["z_all6"] for c in case_ids]
            z6_3 = [g3_map[c]["z_all6"] for c in case_ids]
            zt_1 = [g1_map[c]["z_tgt"] for c in case_ids]
            zt_3 = [g3_map[c]["z_tgt"] for c in case_ids]

            g_sem_diff = [a - b for a, b in zip(y1, y3)]
            f_all6_diff = [a - b for a, b in zip(z6_1, z6_3)]
            f_3subj_diff = [a - b for a, b in zip(z3_1, z3_3)]
            f_tgt_diff = [a - b for a, b in zip(zt_1, zt_3)]

            contrasts.append(
                {
                    "updater_tag": utag,
                    "interface": iface,
                    "g1_counts": {"y_sem": sum(y1), "z_all6": sum(z6_1), "z_3subj": sum(z3_1), "z_tgt": sum(zt_1)},
                    "g3_counts": {"y_sem": sum(y3), "z_all6": sum(z6_3), "z_3subj": sum(z3_3), "z_tgt": sum(zt_3)},
                    "G_sem": _bootstrap_paired_diff_pp(y1, y3),
                    "F_all6": _bootstrap_paired_diff_pp(z6_1, z6_3),
                    "F_3subj": _bootstrap_paired_diff_pp(z3_1, z3_3),
                    "F_tgt": _bootstrap_paired_diff_pp(zt_1, zt_3),
                    "Delta_read_all6": _bootstrap_paired_diff_pp(f_all6_diff, g_sem_diff),
                    "Delta_scope_all6": _bootstrap_paired_diff_pp(f_tgt_diff, f_all6_diff),
                    "Delta_tot": _bootstrap_paired_diff_pp(f_tgt_diff, g_sem_diff),
                }
            )

    report = {
        "probe": "study2_true_6of6_full_memory_z_all",
        "reader_tag": reader_tag,
        "reader_model": reader_model,
        "total_s3_trajectories": 2400,
        "unique_rem3_queries": len(unique_rem_jobs),
        "s3_defective_passing_3subj": {
            "total": sum(masked_3subj_cats.values()),
            "by_category": dict(sorted(masked_3subj_cats.items())),
        },
        "s3_defective_passing_all6_pre_correction": {
            "total": sum(masked_6subj_cats.values()),
            "by_category": dict(sorted(masked_6subj_cats.items())),
        },
        "s3_defective_passing_all6_post_correction": {
            "total": sum(masked_6subj_cats_corrected.values()),
            "by_category": dict(sorted(masked_6subj_cats_corrected.items())),
        },
        "contrasts": contrasts,
    }
    if shortcircuit:
        report["exact_shortcircuit"] = True
    report_text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.check:
        if not report_path.is_file() or report_path.read_text(encoding="utf-8") != report_text:
            raise RuntimeError("Saved study2-all6 report differs from recomputation: " + str(report_path))
        print(
            json.dumps(
                {
                    "status": "OK",
                    "files_written": 0,
                    "reader_tag": reader_tag,
                    "s3_defective_passing_3subj": report["s3_defective_passing_3subj"],
                    "s3_defective_passing_all6_post_correction": report["s3_defective_passing_all6_post_correction"],
                },
                indent=2,
            )
        )
        return
    write_json_atomic(report_path, report)
    print(
        json.dumps(
            {
                "status": "WROTE",
                "report_path": str(report_path),
                "s3_defective_passing_3subj": report["s3_defective_passing_3subj"],
                "s3_defective_passing_all6_post_correction": report["s3_defective_passing_all6_post_correction"],
            },
            indent=2,
        )
    )


# ============================================================
# PROBE D: HIGHER-PRECISION QUANTIZATION CONTROL (FP16 vs Q4)
# ============================================================
def cmd_quant_control(args: argparse.Namespace) -> None:
    rnb = _load_rnb()
    model_tag = str(args.model_tag)
    reader_tag = str(args.reader_tag)
    out_dir = PROBES_DIR / ("quant_control_" + model_tag)
    traj_path = out_dir / "trajectories.jsonl"
    reader_resp_path = out_dir / f"reader_{reader_tag}_responses.jsonl"
    report_path = out_dir / f"quant_control_report_{reader_tag}.json"

    cases = read_jsonl(FORMAL_G3_DIR / "cases.jsonl")
    cases_by_id = {c["case_id"]: c for c in cases}
    manifest = read_json(FORMAL_G3_DIR / "batch_manifest.json")
    groupings = ["g1", "g3"]
    interfaces = [x.strip() for x in str(args.interfaces).split(",") if x.strip()]

    if args.check and report_path.is_file():
        saved = read_json(report_path)
        updater_model = str(args.model or saved["updater_model"])
        reader_model = str(args.reader_model or saved["reader_model"])
    else:
        if not args.model:
            raise ValueError("--model is required unless --check finds an existing report.")
        updater_model = str(args.model)
        reader_model = str(args.reader_model or read_json(FORMAL_G3_DIR / "readers" / reader_tag / "reader_meta.json")["reader_model"])

    # Step 1: Run updater trajectories (unless --score-only or --check)
    existing_trajs = {r["trajectory_id"]: r for r in read_jsonl(traj_path)}
    expected_tids = [f"{c['case_id']}__{g}__{iface}" for c in cases for g in groupings for iface in interfaces]

    if not args.check and not args.score_only:
        out_dir.mkdir(parents=True, exist_ok=True)
        pending_specs = [
            (c, g, iface)
            for c in cases
            for g in groupings
            for iface in interfaces
            if f"{c['case_id']}__{g}__{iface}" not in existing_trajs
        ]
        print(
            "Quant-control updater {!r} ({}): total={}, cached={}, pending={}".format(
                model_tag, updater_model, len(expected_tids), len(existing_trajs), len(pending_specs)
            )
        )
        if pending_specs:
            up_backend = OllamaBackend(timeout_seconds=float(args.timeout))
            up_snap = up_backend.describe(updater_model)
            done = 0
            t0 = time.perf_counter()
            with traj_path.open("a", encoding="utf-8") as fh:
                for c, g, iface in pending_specs:
                    rec = rnb._run_one_trajectory(
                        backend=up_backend,
                        model=updater_model,
                        model_tag=model_tag,
                        model_snapshot=up_snap,
                        case=c,
                        grouping=g,
                        interface=iface,
                        max_output_tokens=int(args.max_output_tokens),
                        locator_mode="free",
                    )
                    fh.write(canonical_json(rec) + "\n")
                    fh.flush()
                    existing_trajs[rec["trajectory_id"]] = rec
                    done += 1
                    if done % 10 == 0 or done == len(pending_specs):
                        print("  updater progress {}/{} ({:.1f}s)".format(done, len(pending_specs), time.perf_counter() - t0))

    missing_tids = [t for t in expected_tids if t not in existing_trajs]
    if missing_tids:
        raise RuntimeError(f"Missing {len(missing_tids)} trajectories in {traj_path}")

    # Step 2: Score Step-3 target QA with specified reader (reusing existing formal_g3 reader cache too!)
    orig_reader_cache = {
        r["input_sha256"]: r
        for r in read_jsonl(FORMAL_G3_DIR / "readers" / reader_tag / "responses.jsonl")
    }
    local_reader_cache = {r["input_sha256"]: r for r in read_jsonl(reader_resp_path)}
    rcache = dict(orig_reader_cache)
    rcache.update(local_reader_cache)

    rjobs: List[dict] = []
    for tid in expected_tids:
        tr = existing_trajs[tid]
        case = cases_by_id[tr["case_id"]]
        s3_gt = next(s for s in case["steps"] if s["step_id"] == "s3")
        s3_rec = next(s for s in tr["steps"] if s["step_id"] == "s3")
        subj = str(s3_gt["subject"])
        attrs = list(case["subject_attributes"][subj])
        labels = {a: str(NATURAL_ATTRIBUTE_SPECS[a]["label"]) for a in attrs}
        schema = response_schema_for_attributes(attrs)
        user_prompt = build_reader_user_prompt(
            memory=s3_rec["executed_memory"], subject=subj, attributes=attrs, labels=labels
        )
        payload = {
            "system_prompt": manifest["reader_system_prompt"],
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
        rjobs.append(
            {
                "trajectory_id": tid,
                "case_id": tr["case_id"],
                "grouping": tr["grouping"],
                "interface": tr["interface"],
                "expected_values": rnb._expected_profile(s3_gt, subj),
                "y_sem": int(bool(s3_rec["state_eval"]["state_clean"])),
                "input_sha256": sha256_obj(payload),
                "payload": payload,
            }
        )

    unique_rjobs = {j["input_sha256"]: j for j in rjobs}
    if not args.check and not args.updater_only:
        pending_r = [j for h, j in unique_rjobs.items() if h not in rcache]
        print(
            "Quant-control reader {!r} ({}): unique={}, cached={}, pending={}".format(
                reader_tag, reader_model, len(unique_rjobs), len(unique_rjobs) - len(pending_r), len(pending_r)
            )
        )
        if pending_r:
            r_backend = build_backend(args)
            r_snap = r_backend.describe(reader_model)
            done = 0
            t0 = time.perf_counter()
            with reader_resp_path.open("a", encoding="utf-8") as fh:
                if int(args.workers) <= 1:
                    for j in pending_r:
                        payload = j["payload"]
                        cfg = GenerationConfig(**payload["generation_config"])
                        resp = r_backend.generate(
                            system_prompt=payload["system_prompt"],
                            user_prompt=payload["user_prompt"],
                            config=cfg,
                            response_schema=payload["response_schema"],
                            request_id=f"{model_tag}__{j['trajectory_id']}",
                        )
                        rec = {
                            "input_sha256": j["input_sha256"],
                            "reader_model": reader_model,
                            "response_text": resp.text,
                            "usage": dict(resp.usage),
                            "metadata": dict(resp.metadata),
                            "model_snapshot": r_snap,
                            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                        }
                        fh.write(canonical_json(rec) + "\n")
                        fh.flush()
                        rcache[rec["input_sha256"]] = rec
                        done += 1
                else:
                    def _run_r(j: dict) -> dict:
                        payload = j["payload"]
                        cfg = GenerationConfig(**payload["generation_config"])
                        resp = r_backend.generate(
                            system_prompt=payload["system_prompt"],
                            user_prompt=payload["user_prompt"],
                            config=cfg,
                            response_schema=payload["response_schema"],
                            request_id=f"{model_tag}__{j['trajectory_id']}",
                        )
                        return {
                            "input_sha256": j["input_sha256"],
                            "reader_model": reader_model,
                            "response_text": resp.text,
                            "usage": dict(resp.usage),
                            "metadata": dict(resp.metadata),
                            "model_snapshot": r_snap,
                            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                        }

                    with ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
                        for fut in as_completed([pool.submit(_run_r, j) for j in pending_r]):
                            rec = fut.result()
                            fh.write(canonical_json(rec) + "\n")
                            fh.flush()
                            rcache[rec["input_sha256"]] = rec
                            done += 1

    if args.updater_only:
        print(json.dumps({"status": "UPDATER_DONE", "trajectories": len(existing_trajs)}, indent=2))
        return

    missing_r = [h for h in unique_rjobs if h not in rcache]
    if missing_r:
        raise RuntimeError(f"Missing {len(missing_r)} reader responses for quant-control {model_tag!r}/{reader_tag!r}")

    by_ig: Dict[Tuple[str, str], Dict[str, Tuple[int, int]]] = defaultdict(dict)
    for j in rjobs:
        raw = strip_markdown_json_fence(rcache[j["input_sha256"]]["response_text"])
        parsed = parse_reader_response(raw, j["payload"]["response_schema"])
        z_tgt = int(exact_profile_match(parsed, j["expected_values"]))
        by_ig[(j["interface"], j["grouping"])][j["case_id"]] = (j["y_sem"], z_tgt)

    case_ids = sorted(cases_by_id.keys())
    summary: Dict[str, dict] = {}
    for iface in interfaces:
        y1 = [by_ig[(iface, "g1")][c][0] for c in case_ids]
        z1 = [by_ig[(iface, "g1")][c][1] for c in case_ids]
        y3 = [by_ig[(iface, "g3")][c][0] for c in case_ids]
        z3 = [by_ig[(iface, "g3")][c][1] for c in case_ids]
        g_diff = [a - b for a, b in zip(y1, y3)]
        f_diff = [a - b for a, b in zip(z1, z3)]
        summary[iface] = {
            "g1_y_sem": sum(y1),
            "g1_z_tgt": sum(z1),
            "g3_y_sem": sum(y3),
            "g3_z_tgt": sum(z3),
            "G_sem": _bootstrap_paired_diff_pp(y1, y3),
            "F_tgt": _bootstrap_paired_diff_pp(z1, z3),
            "Delta_tot": _bootstrap_paired_diff_pp(f_diff, g_diff),
        }

    report = {
        "probe": "study2_quantization_control",
        "model_tag": model_tag,
        "updater_model": updater_model,
        "reader_tag": reader_tag,
        "reader_model": reader_model,
        "interfaces": interfaces,
        "results": summary,
    }
    report_text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.check:
        if not report_path.is_file() or report_path.read_text(encoding="utf-8") != report_text:
            raise RuntimeError("Saved quant-control report differs from recomputation: " + str(report_path))
        print(json.dumps({"status": "OK", "files_written": 0, "results": summary}, indent=2))
        return
    write_json_atomic(report_path, report)
    print(report_text)


def main() -> None:
    parser = argparse.ArgumentParser(description="CL Squib Round-2 micro-ablation probes.")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--backend", choices=("ollama", "openai"), default="openai")
        p.add_argument("--provider", default="deepseek")
        p.add_argument("--base-url", default=None)
        p.add_argument("--api-key-env", default=None)
        p.add_argument("--ollama-url", default=None)
        p.add_argument("--allow-thinking", action="store_true")
        p.add_argument("--timeout", type=float, default=180.0)
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--check", action="store_true")

    p_cp = sub.add_parser("conflict-prompt")
    p_cp.add_argument("--reader-tag", required=True)
    p_cp.add_argument("--model", default=None)
    p_cp.add_argument("--include-orig", action="store_true")
    p_cp.add_argument("--enable-thinking", action="store_true")
    p_cp.add_argument("--skip-clean", action="store_true")
    add_common(p_cp)

    p_a6 = sub.add_parser("study2-all6")
    p_a6.add_argument("--reader-tag", required=True)
    p_a6.add_argument("--exact-shortcircuit", action="store_true", help="Skip Z_3subj==0 trajectories (mathematically exact for Z_all6).")
    add_common(p_a6)

    p_qc = sub.add_parser("quant-control")
    p_qc.add_argument("--model-tag", required=True)
    p_qc.add_argument("--model", default=None)
    p_qc.add_argument("--reader-tag", default="gemma3_12b_q4")
    p_qc.add_argument("--reader-model", default=None)
    p_qc.add_argument("--interfaces", default="rewrite,patch")
    p_qc.add_argument("--max-output-tokens", type=int, default=512)
    p_qc.add_argument("--updater-only", action="store_true")
    p_qc.add_argument("--score-only", action="store_true")
    add_common(p_qc)

    args = parser.parse_args()
    if args.command == "conflict-prompt":
        cmd_conflict_prompt(args)
    elif args.command == "study2-all6":
        cmd_study2_all6(args)
    elif args.command == "quant-control":
        cmd_quant_control(args)


if __name__ == "__main__":
    main()
