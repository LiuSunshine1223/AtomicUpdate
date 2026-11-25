#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Additive strong-reader evaluation across exp4 (target + other subject) and exp5 (constructed + swap).

Supports both local Ollama models and OpenAI-compatible APIs (DeepSeek, DashScope,
SiliconFlow, BigModel, etc.). Reads frozen exp4_profile and exp5_validation files
strictly read-only and stores all new artifacts under:
    outputs/exp4_profile/followup_strong_readers/<reader_tag>/

Usage examples:
  # List available models from DeepSeek API:
  python scripts/exp4_profile/followup_strong_readers/run_strong_readers.py list-models --provider deepseek

  # Freeze deterministic plan for a reader (zero API calls):
  python scripts/exp4_profile/followup_strong_readers/run_strong_readers.py freeze \
      --reader-tag deepseek_chat --backend openai --provider deepseek --model deepseek-chat

  # Execute uncached calls with crash-safe resume:
  python scripts/exp4_profile/followup_strong_readers/run_strong_readers.py run \
      --reader-tag deepseek_chat --backend openai --provider deepseek --model deepseek-chat --workers 4

  # Analyze (or --check offline):
  python scripts/exp4_profile/followup_strong_readers/run_strong_readers.py analyze \
      --reader-tag deepseek_chat [--check]
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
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
from atomic_memory.profile_state_audit import fact_multiset, reverse_presentation
from atomic_memory.reader import (
    all_unknown,
    build_reader_user_prompt,
    exact_profile_match,
    parse_reader_response,
    response_schema_for_attributes,
)
from atomic_memory.semantic_endpoint import evaluate_semantic_state

EXP4_DIR = paths.PROFILE
EXP5_DIR = paths.OUTPUT_ROOT / "exp5_validation"
EXP5_SWAP_DIR = EXP5_DIR / "order_check"
BASE_OUT = EXP4_DIR / "followup_strong_readers"

UPDATER_MODELS = (
    "llama3.1:8b-instruct-q4_K_M",
    "qwen2.5:7b-instruct-q4_K_M",
    "gemma3:12b-it-q4_K_M",
)
CONDITIONS = ("L1_select", "L1_patch", "L3_select", "L3_patch")
BOOTSTRAP_SEED = 20261012
BOOTSTRAP_REPS = 20000
QUALIFICATION_MIN_PER_ARM = 95


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_jsonl_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(canonical_json(row) + "\n")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_obj(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sanitize_tag(tag: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", tag):
        raise ValueError("reader_tag must match [A-Za-z0-9._-]+, got: {!r}".format(tag))
    return tag


def _subject_profiles_from_facts(facts: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, str]]:
    profiles: Dict[str, Dict[str, str]] = defaultdict(dict)
    for f in facts:
        profiles[str(f["subject"])][str(f["attribute"])] = str(f["value"])
    return dict(profiles)


def _subject_attr_order(facts: Sequence[Mapping[str, Any]], subject: str) -> List[str]:
    attrs: List[str] = []
    for f in facts:
        if str(f["subject"]) == subject:
            a = str(f["attribute"])
            if a not in attrs:
                attrs.append(a)
    return attrs


def build_backend(args: argparse.Namespace):
    if args.backend == "ollama":
        return OllamaBackend(args.ollama_url or paths.OLLAMA_URL)
    spec = resolve_endpoint_spec(
        args.provider,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        disable_thinking=not args.allow_thinking,
    )
    return OpenAICompatibleBackend(spec, timeout_seconds=args.timeout)


def _make_payload(
    *,
    system_prompt: str,
    user_prompt: str,
    model: str,
    response_schema: Mapping[str, Any],
    max_output_tokens: int = 96,
) -> Dict[str, Any]:
    return {
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "generation_config": {
            "model": str(model),
            "temperature": 0.0,
            "seed": 42,
            "max_output_tokens": int(max_output_tokens),
            "context_window": 8192,
        },
        "response_schema": dict(response_schema),
    }


def cmd_freeze(args: argparse.Namespace) -> None:
    tag = sanitize_tag(args.reader_tag)
    out_dir = BASE_OUT / tag
    manifest_path = out_dir / "freeze_manifest.json"
    if manifest_path.exists():
        print(json.dumps({"status": "ALREADY_FROZEN", "out_dir": str(out_dir)}, indent=2))
        return
    if (out_dir / "responses.jsonl").exists():
        raise RuntimeError("responses.jsonl exists without freeze_manifest.json in " + str(out_dir))

    exp4_freeze = read_json(EXP4_DIR / "freeze_manifest.json")
    system_prompt = str(exp4_freeze["reader_system_prompt"])
    cases = {c["case_id"]: c for c in read_jsonl(EXP4_DIR / "formal_cases.jsonl")}
    updaters = {r["request_id"]: r for r in read_jsonl(EXP4_DIR / "updater_results.jsonl")}
    actual_plan = read_jsonl(EXP4_DIR / "actual_reader_plan.jsonl")
    controls = read_jsonl(EXP4_DIR / "reader_control_plan.jsonl")
    exp5_plan = read_jsonl(EXP5_DIR / "reader_plan.jsonl")
    exp5_swap_plan = read_jsonl(EXP5_SWAP_DIR / "reader_plan.jsonl")

    assert len(updaters) == 1200 and len(actual_plan) == 1200
    assert len(controls) == 500
    assert len(exp5_plan) == 300 and len(exp5_swap_plan) == 50

    model = str(args.model)
    max_tokens = int(args.max_output_tokens)
    rows: List[dict] = []

    def add_row(
        *,
        stage: str,
        user_prompt: str,
        response_schema: Mapping[str, Any],
        subject: str,
        required_attributes: Sequence[str],
        expected_values: Optional[Mapping[str, str]],
        **extra: Any,
    ) -> None:
        payload = _make_payload(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=model,
            response_schema=response_schema,
            max_output_tokens=max_tokens,
        )
        rows.append(
            {
                "plan_id": "sr_{:05d}".format(len(rows)),
                "stage": stage,
                "reader_model": model,
                "subject": str(subject),
                "required_attributes": list(required_attributes),
                "expected_values": None if expected_values is None else dict(expected_values),
                "input_sha256": sha256_obj(payload),
                "payload": payload,
                **extra,
            }
        )

    # Stage A: 500 qualification control rows
    for c in controls:
        add_row(
            stage="control",
            user_prompt=c["user_prompt"],
            response_schema=c["response_schema"],
            subject=c["subject"],
            required_attributes=c["required_attributes"],
            expected_values=c.get("expected_values"),
            case_id=c["case_id"],
            task_id=c["task_id"],
            update_id=c["update_id"],
            arm=c["arm"],
            grouping=c["grouping"],
            control_id=c["control_id"],
        )

    # Stage B & C: 1,200 exp4 target-subject + 1,200 exp4 other-subject rows
    contradiction_rows: List[dict] = []
    for p in actual_plan:
        uid = str(p["source_updater_request_id"])
        u = updaters[uid]
        case = cases[str(p["case_id"])]
        update = next(
            item for item in case["updates"] if str(item["update_id"]) == str(p["update_id"])
        )
        # Stage B: exact same target-subject query
        add_row(
            stage="exp4_target",
            user_prompt=p["user_prompt"],
            response_schema=p["response_schema"],
            subject=p["subject"],
            required_attributes=p["required_attributes"],
            expected_values=p["oracle_expected_values"],
            case_id=p["case_id"],
            task_id=p["task_id"],
            update_id=p["update_id"],
            source_updater_request_id=uid,
            updater_model=p["updater_model"],
            condition=p["condition"],
        )

        # Stage C: un-updated OTHER subject query on the exact same executed memory
        profiles = _subject_profiles_from_facts(update["expected_current_facts"])
        other_subjects = [s for s in profiles.keys() if s != str(p["subject"])]
        assert len(other_subjects) == 1
        other_subj = other_subjects[0]
        other_attrs = _subject_attr_order(update["expected_current_facts"], other_subj)
        other_labels = {a: str(ATTRIBUTE_SPECS[a]["label"]) for a in other_attrs}
        other_schema = response_schema_for_attributes(other_attrs)
        other_prompt = build_reader_user_prompt(
            memory=p["reader_memory"],
            subject=other_subj,
            attributes=other_attrs,
            labels=other_labels,
        )
        add_row(
            stage="exp4_other",
            user_prompt=other_prompt,
            response_schema=other_schema,
            subject=other_subj,
            required_attributes=other_attrs,
            expected_values=profiles[other_subj],
            case_id=p["case_id"],
            task_id=p["task_id"],
            update_id=p["update_id"],
            source_updater_request_id=uid,
            updater_model=p["updater_model"],
            condition=p["condition"],
        )

        ev = u["evaluation"]
        if ev.get("target_new_current") is True and ev.get("target_old_not_current") is False:
            contradiction_rows.append(p)

    assert len(contradiction_rows) == 30

    # Stage D: exp5 300 constructed states + 50 adjacent swap states
    for row in exp5_plan:
        add_row(
            stage="exp5_constructed",
            user_prompt=row["payload"]["user_prompt"],
            response_schema=row["payload"]["response_schema"],
            subject=row["subject"],
            required_attributes=row["attributes"],
            expected_values=row["expected_values"],
            case_id=row["case_id"],
            exp5_row_id=row["row_id"],
            variant=row["variant"],
        )

    for row in exp5_swap_plan:
        add_row(
            stage="exp5_swap",
            user_prompt=row["payload"]["user_prompt"],
            response_schema=row["payload"]["response_schema"],
            subject=row["subject"],
            required_attributes=row["attributes"],
            expected_values=row["expected_values"],
            case_id=row["case_id"],
            exp5_row_id=row["row_id"],
            original_exp5_row_id=row["original_row_id"],
            variant=row["variant"],
        )

    # Stage E: exp4 30 real contradictions order probes (original vs reversed on actual/oracle/stale)
    c_lookup = {(c["task_id"], c["arm"], c["grouping"]): c for c in controls}
    for p in contradiction_rows:
        uid = str(p["source_updater_request_id"])
        for state in ("actual", "oracle", "stale"):
            base = p if state == "actual" else c_lookup[(p["task_id"], state, p["grouping"])]
            mem = base.get("reader_memory", base.get("memory"))
            swapped = reverse_presentation(mem)
            assert fact_multiset(swapped) == fact_multiset(mem)
            for order_name, view in (("original", mem), ("reversed", swapped)):
                user_prompt = build_reader_user_prompt(
                    memory=view,
                    subject=base["subject"],
                    attributes=base["required_attributes"],
                    labels=base["memory_labels"],
                )
                add_row(
                    stage="exp4_order_probe",
                    user_prompt=user_prompt,
                    response_schema=base["response_schema"],
                    subject=base["subject"],
                    required_attributes=base["required_attributes"],
                    expected_values=base.get("oracle_expected_values", base.get("expected_values")),
                    case_id=base["case_id"],
                    task_id=base["task_id"],
                    update_id=base["update_id"],
                    source_updater_request_id=uid,
                    updater_model=p["updater_model"],
                    condition=p["condition"],
                    probe_state=state,
                    presentation=order_name,
                )

    unique_hashes = sorted({r["input_sha256"] for r in rows})
    stage_counts = Counter(r["stage"] for r in rows)

    # Optional: describe model if backend is reachable without forcing API key during offline freeze
    model_snapshot: Dict[str, Any] = {
        "backend": args.backend,
        "provider": args.provider if args.backend == "openai" else "ollama",
        "model": model,
    }
    if not args.skip_describe:
        try:
            backend = build_backend(args)
            model_snapshot = backend.describe(model)
        except Exception as exc:
            model_snapshot["describe_note"] = "deferred_at_freeze: {}".format(exc)

    out_dir.mkdir(parents=True, exist_ok=True)
    plan_path = out_dir / "plan.jsonl"
    write_jsonl_atomic(plan_path, rows)

    code_files = (
        "atomic_memory/openai_backend.py",
        "atomic_memory/semantic_endpoint.py",
        "scripts/exp4_profile/followup_strong_readers/run_strong_readers.py",
    )
    manifest = {
        "protocol_version": "strong-reader-followup-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "reader_tag": tag,
        "backend": args.backend,
        "provider": args.provider if args.backend == "openai" else "ollama",
        "reader_model": model,
        "generation_config": {
            "model": model,
            "temperature": 0.0,
            "seed": 42,
            "max_output_tokens": max_tokens,
            "context_window": 8192,
            "disable_thinking": not bool(args.allow_thinking),
        },
        "model_snapshot": model_snapshot,
        "logical_rows": len(rows),
        "unique_physical_inputs": len(unique_hashes),
        "stage_counts": dict(sorted(stage_counts.items())),
        "plan_sha256": sha256_file(plan_path),
        "code_sha256": {rel: sha256_file(ROOT / rel) for rel in code_files},
        "source_hashes": {
            "exp4_freeze_manifest.json": sha256_file(EXP4_DIR / "freeze_manifest.json"),
            "exp4_actual_reader_plan.jsonl": sha256_file(EXP4_DIR / "actual_reader_plan.jsonl"),
            "exp4_reader_control_plan.jsonl": sha256_file(EXP4_DIR / "reader_control_plan.jsonl"),
            "exp5_reader_plan.jsonl": sha256_file(EXP5_DIR / "reader_plan.jsonl"),
            "exp5_order_check_reader_plan.jsonl": sha256_file(EXP5_SWAP_DIR / "reader_plan.jsonl"),
        },
    }
    write_json_atomic(manifest_path, manifest)
    print(json.dumps({"status": "FROZEN", "out_dir": str(out_dir), "manifest": manifest}, indent=2))


def _load_existing_cache(responses_path: Path) -> Dict[str, dict]:
    cache: Dict[str, dict] = {}
    if not responses_path.exists():
        return cache
    for row in read_jsonl(responses_path):
        key = str(row["input_sha256"])
        cache[key] = row
    return cache


def cmd_run(args: argparse.Namespace) -> None:
    tag = sanitize_tag(args.reader_tag)
    out_dir = BASE_OUT / tag
    manifest = read_json(out_dir / "freeze_manifest.json")
    plan = read_jsonl(out_dir / "plan.jsonl")
    if sha256_file(out_dir / "plan.jsonl") != manifest["plan_sha256"]:
        raise RuntimeError("plan.jsonl hash mismatch against freeze_manifest.json.")

    # Strict freeze integrity validation on backend, provider, model, thinking flag, and code hashes
    expected_backend = manifest["backend"]
    expected_provider = manifest["provider"]
    actual_provider = args.provider if args.backend == "openai" else "ollama"
    if args.backend != expected_backend:
        raise RuntimeError(
            "Backend mismatch for frozen reader {!r}: frozen={!r}, cli={!r}".format(
                tag, expected_backend, args.backend
            )
        )
    if actual_provider != expected_provider:
        raise RuntimeError(
            "Provider mismatch for frozen reader {!r}: frozen={!r}, cli={!r}".format(
                tag, expected_provider, actual_provider
            )
        )
    if args.model is not None and str(args.model) != str(manifest["reader_model"]):
        raise RuntimeError(
            "Model mismatch for frozen reader {!r}: frozen={!r}, cli={!r}".format(
                tag, manifest["reader_model"], args.model
            )
        )
    gen_cfg = manifest.get("generation_config", {})
    if "disable_thinking" in gen_cfg and (not bool(args.allow_thinking)) != bool(gen_cfg["disable_thinking"]):
        raise RuntimeError(
            "Thinking-mode mismatch for frozen reader {!r}: frozen disable_thinking={!r}".format(
                tag, gen_cfg["disable_thinking"]
            )
        )
    for rel, expected_hash in manifest.get("code_sha256", {}).items():
        actual_hash = sha256_file(ROOT / rel)
        if actual_hash != expected_hash:
            raise RuntimeError(
                "Code version changed after freeze for {!r}: {} ({} != {}). Re-freeze in a new reader-tag.".format(
                    tag, rel, actual_hash[:12], expected_hash[:12]
                )
            )

    backend = build_backend(args)
    model_snapshot = backend.describe(manifest["reader_model"])

    responses_path = out_dir / "responses.jsonl"
    cache = _load_existing_cache(responses_path)
    for key, rec in cache.items():
        if str(rec.get("reader_model")) != str(manifest["reader_model"]):
            raise RuntimeError(
                "Existing responses.jsonl contains mixed model {!r} != frozen {!r} (key={})".format(
                    rec.get("reader_model"), manifest["reader_model"], key[:12]
                )
            )

    # Deduplicate pending tasks preserving deterministic plan order
    stage_filter = set(args.stages.split(",")) if args.stages else None
    pending: List[Tuple[str, dict]] = []
    seen: set = set(cache.keys())
    for row in plan:
        if stage_filter and row["stage"] not in stage_filter:
            continue
        key = str(row["input_sha256"])
        if key in seen:
            continue
        seen.add(key)
        pending.append((key, row["payload"]))

    if args.max_calls is not None and args.max_calls > 0:
        pending = pending[: args.max_calls]

    print(
        "Reader {!r}: cached={}, pending={}, workers={}".format(
            tag, len(cache), len(pending), args.workers
        )
    )
    if not pending:
        print("Nothing pending to run.")
        return

    def execute_one(item: Tuple[str, dict]) -> dict:
        key, payload = item
        cfg = GenerationConfig(**payload["generation_config"])
        t0 = time.perf_counter()
        resp = backend.generate(
            system_prompt=payload["system_prompt"],
            user_prompt=payload["user_prompt"],
            config=cfg,
            response_schema=payload["response_schema"],
            request_id=key[:16],
        )
        elapsed = time.perf_counter() - t0
        return {
            "input_sha256": key,
            "reader_model": manifest["reader_model"],
            "response_text": resp.text,
            "usage": dict(resp.usage),
            "response_id": resp.response_id,
            "metadata": dict(resp.metadata),
            "model_snapshot": model_snapshot,
            "latency_seconds": round(elapsed, 4),
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        }

    completed = 0
    total_in_tok = 0
    total_out_tok = 0
    total_cache_hit = 0
    t_start = time.perf_counter()

    with responses_path.open("a", encoding="utf-8") as handle:
        if args.workers <= 1:
            for item in pending:
                rec = execute_one(item)
                handle.write(canonical_json(rec) + "\n")
                handle.flush()
                completed += 1
                total_in_tok += int(rec["usage"].get("input_tokens", 0))
                total_out_tok += int(rec["usage"].get("output_tokens", 0))
                total_cache_hit += int(rec["usage"].get("prompt_cache_hit_tokens", 0))
                if completed % 25 == 0 or completed == len(pending):
                    print(
                        "Progress {}/{} ({:.1f}s) | in_tok={} (cache_hit={}) out_tok={}".format(
                            completed,
                            len(pending),
                            time.perf_counter() - t_start,
                            total_in_tok,
                            total_cache_hit,
                            total_out_tok,
                        )
                    )
        else:
            with ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
                futures = [pool.submit(execute_one, item) for item in pending]
                for fut in as_completed(futures):
                    rec = fut.result()
                    handle.write(canonical_json(rec) + "\n")
                    handle.flush()
                    completed += 1
                    total_in_tok += int(rec["usage"].get("input_tokens", 0))
                    total_out_tok += int(rec["usage"].get("output_tokens", 0))
                    total_cache_hit += int(rec["usage"].get("prompt_cache_hit_tokens", 0))
                    if completed % 25 == 0 or completed == len(pending):
                        print(
                            "Progress {}/{} ({:.1f}s) | in_tok={} (cache_hit={}) out_tok={}".format(
                                completed,
                                len(pending),
                                time.perf_counter() - t_start,
                                total_in_tok,
                                total_cache_hit,
                                total_out_tok,
                            )
                        )

    final_cache = _load_existing_cache(responses_path)
    summary = {
        "reader_tag": tag,
        "reader_model": manifest["reader_model"],
        "unique_physical_inputs_required": manifest["unique_physical_inputs"],
        "unique_physical_inputs_completed": len(final_cache),
        "status": (
            "COMPLETE"
            if len(final_cache) >= manifest["unique_physical_inputs"]
            else "PARTIAL"
        ),
        "total_input_tokens_all_cached": sum(
            int(r["usage"].get("input_tokens", 0)) for r in final_cache.values()
        ),
        "total_output_tokens_all_cached": sum(
            int(r["usage"].get("output_tokens", 0)) for r in final_cache.values()
        ),
        "total_cache_hit_tokens_all_cached": sum(
            int(r["usage"].get("prompt_cache_hit_tokens", 0)) for r in final_cache.values()
        ),
    }
    write_json_atomic(out_dir / "run_summary.json", summary)
    print(json.dumps(summary, indent=2))


def _score_reader_row(row: Mapping[str, Any], raw_text: str) -> Dict[str, Any]:
    schema = row["payload"]["response_schema"]
    cleaned = strip_markdown_json_fence(raw_text)
    parsed = None
    parse_error = None
    try:
        parsed = parse_reader_response(cleaned, schema)
    except Exception as exc:
        parse_error = str(exc)

    attrs = row["required_attributes"]
    expected = row.get("expected_values")
    if row["stage"] == "control" and row.get("arm") == "no_memory":
        passed = bool(parsed is not None and all_unknown(parsed, attrs))
    elif expected is not None:
        passed = bool(parsed is not None and exact_profile_match(parsed, expected))
    else:
        passed = False

    return {
        "valid_json": parsed is not None,
        "parse_error": parse_error,
        "parsed_response": parsed,
        "exact_match_pass": passed,
        "all_unknown": bool(parsed is not None and all_unknown(parsed, attrs)),
    }


def _percentile_ci(values: Sequence[float], alpha: float = 0.05) -> Tuple[float, float]:
    ordered = sorted(values)
    n = len(ordered)
    return float(ordered[int((alpha / 2.0) * (n - 1))]), float(ordered[int((1.0 - alpha / 2.0) * (n - 1))])


def _bootstrap_pp(
    case_ids: Sequence[str],
    per_case: Mapping[str, float],
    resamples: Sequence[Sequence[str]],
) -> Dict[str, float]:
    n = len(case_ids)
    point = sum(per_case[c] for c in case_ids) / n
    draws = [sum(per_case[c] for c in sample) / n for sample in resamples]
    lo, hi = _percentile_ci(draws)
    return {
        "estimate_pp": round(point * 100.0, 2),
        "ci95_low_pp": round(lo * 100.0, 2),
        "ci95_high_pp": round(hi * 100.0, 2),
    }


def _case_means(rows: Sequence[Mapping[str, Any]], fn) -> Dict[str, float]:
    bucket: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        bucket[str(r["case_id"])].append(float(fn(r)))
    return {k: sum(v) / len(v) for k, v in bucket.items()}


def cmd_analyze(args: argparse.Namespace) -> None:
    tag = sanitize_tag(args.reader_tag)
    out_dir = BASE_OUT / tag
    manifest = read_json(out_dir / "freeze_manifest.json")
    plan = read_jsonl(out_dir / "plan.jsonl")
    cache = _load_existing_cache(out_dir / "responses.jsonl")
    missing = [r["input_sha256"] for r in plan if r["input_sha256"] not in cache]
    if missing:
        raise RuntimeError(
            "Incomplete responses for {!r}: {} missing logical rows ({} unique). Run 'run' first.".format(
                tag, len(missing), len(set(missing))
            )
        )

    scored_rows: List[dict] = []
    for row in plan:
        rec = cache[row["input_sha256"]]
        score = _score_reader_row(row, rec["response_text"])
        scored_rows.append({**{k: v for k, v in row.items() if k != "payload"}, **score})

    # 1. Qualification controls (500 rows)
    ctrl_rows = [r for r in scored_rows if r["stage"] == "control"]
    ctrl_arms: Dict[str, Dict[str, int]] = {}
    for arm_key in sorted({(r["arm"], r["grouping"]) for r in ctrl_rows}):
        arm, grp = arm_key
        sub = [r for r in ctrl_rows if r["arm"] == arm and r["grouping"] == grp]
        label = "{}_{}".format(arm, grp)
        ctrl_arms[label] = {
            "n": len(sub),
            "passed": sum(r["exact_match_pass"] for r in sub),
            "valid_json": sum(r["valid_json"] for r in sub),
        }
    qualified = (
        all(v["valid_json"] == v["n"] for v in ctrl_arms.values())
        and all(v["passed"] >= QUALIFICATION_MIN_PER_ARM for v in ctrl_arms.values())
    )

    # 2. Four-tier exp4 evaluation (Y_strict, Y_sem, Z_all, Z_target)
    cases = {c["case_id"]: c for c in read_jsonl(EXP4_DIR / "formal_cases.jsonl")}
    updaters = {r["request_id"]: r for r in read_jsonl(EXP4_DIR / "updater_results.jsonl")}
    primary_reader = {
        r["source_updater_request_id"]: r
        for r in read_jsonl(EXP4_DIR / "actual_reader_results.jsonl")
    }
    target_by_uid = {
        r["source_updater_request_id"]: r for r in scored_rows if r["stage"] == "exp4_target"
    }
    other_by_uid = {
        r["source_updater_request_id"]: r for r in scored_rows if r["stage"] == "exp4_other"
    }

    joined: List[dict] = []
    for uid, u in updaters.items():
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
        rt = target_by_uid[uid]
        ro = other_by_uid[uid]
        pr = primary_reader[uid]
        z_t = bool(rt["exact_match_pass"])
        z_o = bool(ro["exact_match_pass"])
        z_all = bool(z_t and z_o)
        joined.append(
            {
                "source_updater_request_id": uid,
                "case_id": str(u["case_id"]),
                "updater_model": str(u["model"]),
                "condition": str(u["condition"]),
                "y_strict": bool(u["strict_state_success"]),
                "y_sem": bool(sem["semantic_state_success"]),
                "z_all": z_all,
                "z_target": z_t,
                "z_other": z_o,
                "primary_llama_z_target": bool(pr["functional_task_pass"]),
            }
        )

    case_ids = sorted(cases.keys())
    rng = random.Random(BOOTSTRAP_SEED)
    resamples = [
        [rng.choice(case_ids) for _ in range(len(case_ids))]
        for _ in range(BOOTSTRAP_REPS)
    ]

    contrasts: List[dict] = []
    for model in UPDATER_MODELS:
        for iface, lc, rc in (("Patch", "L1_patch", "L3_patch"), ("Select", "L1_select", "L3_select")):
            l_rows = [r for r in joined if r["updater_model"] == model and r["condition"] == lc]
            r_rows = [r for r in joined if r["updater_model"] == model and r["condition"] == rc]
            g_strict = {c: _case_means(l_rows, lambda x: x["y_strict"])[c] - _case_means(r_rows, lambda x: x["y_strict"])[c] for c in case_ids}
            g_sem = {c: _case_means(l_rows, lambda x: x["y_sem"])[c] - _case_means(r_rows, lambda x: x["y_sem"])[c] for c in case_ids}
            f_all = {c: _case_means(l_rows, lambda x: x["z_all"])[c] - _case_means(r_rows, lambda x: x["z_all"])[c] for c in case_ids}
            f_tgt = {c: _case_means(l_rows, lambda x: x["z_target"])[c] - _case_means(r_rows, lambda x: x["z_target"])[c] for c in case_ids}
            contrasts.append(
                {
                    "updater_model": model,
                    "interface": iface,
                    "G_strict": _bootstrap_pp(case_ids, g_strict, resamples),
                    "G_sem": _bootstrap_pp(case_ids, g_sem, resamples),
                    "F_all_subjects": _bootstrap_pp(case_ids, f_all, resamples),
                    "F_target_subject": _bootstrap_pp(case_ids, f_tgt, resamples),
                    "shift_format": _bootstrap_pp(case_ids, {c: g_sem[c] - g_strict[c] for c in case_ids}, resamples),
                    "shift_scope_blindness": _bootstrap_pp(case_ids, {c: f_tgt[c] - f_all[c] for c in case_ids}, resamples),
                    "shift_contradiction_and_reader": _bootstrap_pp(case_ids, {c: f_all[c] - g_sem[c] for c in case_ids}, resamples),
                }
            )

    # 3. exp5 constructed states & adjacent swap
    exp5_rows = [r for r in scored_rows if r["stage"] == "exp5_constructed"]
    exp5_swap_rows = [r for r in scored_rows if r["stage"] == "exp5_swap"]
    exp5_summary: Dict[str, Any] = {}
    for variant in sorted({r["variant"] for r in exp5_rows}):
        sub = [r for r in exp5_rows if r["variant"] == variant]
        exp5_summary[variant] = {
            "n": len(sub),
            "exact_match": sum(r["exact_match_pass"] for r in sub),
            "all_unknown": sum(r["all_unknown"] for r in sub),
            "valid_json": sum(r["valid_json"] for r in sub),
        }
    orig_contra_by_case = {r["case_id"]: r for r in exp5_rows if r["variant"] == "contradiction"}
    swap_by_case = {r["case_id"]: r for r in exp5_swap_rows}
    exp5_case_ids = sorted(orig_contra_by_case.keys())
    swap_rng = random.Random(20261016)
    swap_resamples = [
        [swap_rng.choice(exp5_case_ids) for _ in range(len(exp5_case_ids))]
        for _ in range(BOOTSTRAP_REPS)
    ]
    swap_diff = {
        cid: float(swap_by_case[cid]["exact_match_pass"]) - float(orig_contra_by_case[cid]["exact_match_pass"])
        for cid in exp5_case_ids
    }
    changed_profiles = sum(
        swap_by_case[cid]["parsed_response"] != orig_contra_by_case[cid]["parsed_response"]
        for cid in exp5_case_ids
    )

    # 4. exp4 30 real contradictions order probe
    probe_rows = [r for r in scored_rows if r["stage"] == "exp4_order_probe"]
    probe_summary: Dict[str, Any] = {}
    for state in ("actual", "oracle", "stale"):
        orig_p = {r["source_updater_request_id"]: r for r in probe_rows if r["probe_state"] == state and r["presentation"] == "original"}
        rev_p = {r["source_updater_request_id"]: r for r in probe_rows if r["probe_state"] == state and r["presentation"] == "reversed"}
        probe_summary[state] = {
            "n": len(orig_p),
            "original_exact_match": sum(r["exact_match_pass"] for r in orig_p.values()),
            "reversed_exact_match": sum(r["exact_match_pass"] for r in rev_p.values()),
            "changed_profiles": sum(
                orig_p[k]["parsed_response"] != rev_p[k]["parsed_response"] for k in orig_p
            ),
        }

    analysis = {
        "protocol_version": "strong-reader-followup-v1",
        "reader_tag": tag,
        "reader_model": manifest["reader_model"],
        "qualification": {
            "passed_gate": qualified,
            "min_per_arm_required": QUALIFICATION_MIN_PER_ARM,
            "arms": ctrl_arms,
        },
        "exp4_overall": {
            "total_rows": len(joined),
            "y_strict_pass": sum(r["y_strict"] for r in joined),
            "y_sem_pass": sum(r["y_sem"] for r in joined),
            "z_all_pass": sum(r["z_all"] for r in joined),
            "z_target_pass": sum(r["z_target"] for r in joined),
            "strict_pass_but_z_target_fail": sum(r["y_strict"] and (not r["z_target"]) for r in joined),
            "sem_fail_but_z_target_pass": sum((not r["y_sem"]) and r["z_target"] for r in joined),
            "sem_fail_but_z_all_pass": sum((not r["y_sem"]) and r["z_all"] for r in joined),
            "agreement_with_primary_llama_z_target": sum(
                r["z_target"] == r["primary_llama_z_target"] for r in joined
            ),
        },
        "exp4_four_tier_contrasts": contrasts,
        "exp5_constructed": exp5_summary,
        "exp5_adjacent_swap": {
            "n": len(exp5_case_ids),
            "new_to_old_exact_match": sum(r["exact_match_pass"] for r in orig_contra_by_case.values()),
            "old_to_new_exact_match": sum(r["exact_match_pass"] for r in swap_by_case.values()),
            "changed_profiles": changed_profiles,
            "paired_gain": _bootstrap_pp(exp5_case_ids, swap_diff, swap_resamples),
        },
        "exp4_contradiction_order_probes": probe_summary,
    }

    analysis_text = json.dumps(analysis, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    analysis_path = out_dir / "analysis.json"
    if args.check:
        if not analysis_path.is_file():
            raise RuntimeError("Missing saved analysis.json in " + str(out_dir))
        if analysis_path.read_text(encoding="utf-8") != analysis_text:
            raise RuntimeError("Saved analysis.json differs from recomputation.")
        print(json.dumps({"status": "OK", "files_written": 0, "reader_tag": tag}, indent=2))
        return

    write_json_atomic(analysis_path, analysis)
    print(analysis_text)


def cmd_list_models(args: argparse.Namespace) -> None:
    spec = resolve_endpoint_spec(
        args.provider,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
    )
    backend = OpenAICompatibleBackend(spec, timeout_seconds=args.timeout)
    print(json.dumps({"provider": spec.provider, "models": backend.list_models()}, indent=2))


def cmd_probe_api(args: argparse.Namespace) -> None:
    """Send one real control query to verify thinking-off, finish_reason, JSON validity, and token usage."""
    exp4_freeze = read_json(EXP4_DIR / "freeze_manifest.json")
    controls = read_jsonl(EXP4_DIR / "reader_control_plan.jsonl")
    sample = controls[0]
    backend = build_backend(args)
    cfg = GenerationConfig(
        model=str(args.model),
        temperature=0.0,
        seed=42,
        max_output_tokens=int(args.max_output_tokens),
        context_window=8192,
    )
    resp = backend.generate(
        system_prompt=str(exp4_freeze["reader_system_prompt"]),
        user_prompt=sample["user_prompt"],
        config=cfg,
        response_schema=sample["response_schema"],
        request_id="probe_control_0000",
    )
    cleaned = strip_markdown_json_fence(resp.text)
    parsed = None
    parse_error = None
    try:
        parsed = parse_reader_response(cleaned, sample["response_schema"])
    except Exception as exc:
        parse_error = str(exc)

    in_tok = int(resp.usage.get("input_tokens", 0))
    out_tok = int(resp.usage.get("output_tokens", 0))
    report = {
        "requested_model": args.model,
        "returned_model": resp.model,
        "finish_reason": resp.metadata.get("finish_reason"),
        "reasoning_content_present": resp.metadata.get("reasoning_content_present"),
        "reasoning_content_chars": resp.metadata.get("reasoning_content_chars"),
        "thinking_disabled_param_sent": resp.metadata.get("thinking_disabled_param_sent"),
        "response_text": resp.text,
        "valid_json": parsed is not None,
        "parse_error": parse_error,
        "matches_expected": bool(parsed is not None and exact_profile_match(parsed, sample["expected_values"])),
        "usage": dict(resp.usage),
        "projected_tokens_for_1205_unique_calls": {
            "approx_input_tokens": in_tok * 1205,
            "approx_output_tokens": out_tok * 1205,
            "note": "Estimate assumes similar length per call; actual cache-hit ratio reduces effective input cost.",
        },
        "warnings": [
            w
            for w, bad in (
                ("finish_reason is NOT 'stop' — possible truncation!", resp.metadata.get("finish_reason") != "stop"),
                ("reasoning_content returned despite disable_thinking!", bool(resp.metadata.get("reasoning_content_present"))),
                ("Response failed strict JSON schema parsing!", parsed is None),
            )
            if bad
        ],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Strong-reader follow-up for exp4 and exp5.")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_backend_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--backend", choices=("ollama", "openai"), default="openai")
        p.add_argument("--provider", default="deepseek")
        p.add_argument("--base-url", default=None)
        p.add_argument("--api-key-env", default=None)
        p.add_argument("--ollama-url", default=None)
        p.add_argument("--allow-thinking", action="store_true")
        p.add_argument("--timeout", type=float, default=120.0)

    p_list = sub.add_parser("list-models")
    add_backend_args(p_list)

    p_probe = sub.add_parser("probe-api")
    p_probe.add_argument("--model", required=True)
    p_probe.add_argument("--max-output-tokens", type=int, default=96)
    add_backend_args(p_probe)

    p_freeze = sub.add_parser("freeze")
    p_freeze.add_argument("--reader-tag", required=True)
    p_freeze.add_argument("--model", required=True)
    p_freeze.add_argument("--max-output-tokens", type=int, default=96)
    p_freeze.add_argument("--skip-describe", action="store_true")
    add_backend_args(p_freeze)

    p_run = sub.add_parser("run")
    p_run.add_argument("--reader-tag", required=True)
    p_run.add_argument(
        "--model",
        default=None,
        help="Optional safety check; if passed, must exactly match the frozen manifest reader_model.",
    )
    p_run.add_argument("--workers", type=int, default=4)
    p_run.add_argument("--max-calls", type=int, default=None)
    p_run.add_argument("--stages", default=None, help="Optional comma-separated stage filter.")
    add_backend_args(p_run)

    p_an = sub.add_parser("analyze")
    p_an.add_argument("--reader-tag", required=True)
    p_an.add_argument("--check", action="store_true")

    args = parser.parse_args()
    if args.command == "list-models":
        cmd_list_models(args)
    elif args.command == "probe-api":
        cmd_probe_api(args)
    elif args.command == "freeze":
        cmd_freeze(args)
    elif args.command == "run":
        cmd_run(args)
    elif args.command == "analyze":
        cmd_analyze(args)


if __name__ == "__main__":
    main()
