#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Study 2 (exp6_natural_blocks): Letta-style natural-language multi-step block editing.

Evaluates Atomic (g=1) vs. Compound (g=3 or g=6) Markdown memory blocks across
three real-world write interfaces (rewrite, patch, patch_retry) over 3 sequential
updates, pairing deterministic state-integrity audits with downstream QA readouts
and multi-step error-compounding analysis.

All outputs live cleanly under outputs/exp6_natural_blocks/<batch_tag>/ without
touching any frozen exp1..exp5 artifacts.

Usage examples:
  # 1. Build 10-case pilot batch (g=1 vs g=3 or g=6):
  python scripts/exp6_natural_blocks/run_natural_blocks.py build \
      --batch-tag pilot_g3 --num-cases 10 --seed 20261124 --compound-load 3

  # 2. Run one updater model (crash-safe resume per trajectory):
  python scripts/exp6_natural_blocks/run_natural_blocks.py run-updaters \
      --batch-tag pilot_g3 --model-tag deepseek_chat --backend openai \
      --provider deepseek --model deepseek-chat --workers 4

  # 3. Run downstream reader on executed states:
  python scripts/exp6_natural_blocks/run_natural_blocks.py run-readers \
      --batch-tag pilot_g3 --reader-tag deepseek_chat --backend openai \
      --provider deepseek --model deepseek-chat --workers 4

  # 4. Analyze (or --check offline) and export audit table:
  python scripts/exp6_natural_blocks/run_natural_blocks.py analyze \
      --batch-tag pilot_g3 --reader-tag deepseek_chat [--check]
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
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
from atomic_memory.core import canonical_json
from atomic_memory.natural_blocks import (
    INTERFACES,
    INTERFACE_PATCH,
    INTERFACE_PATCH_RETRY,
    INTERFACE_REWRITE,
    NATURAL_ATTRIBUTE_SPECS,
    SYSTEM_PROMPT_PATCH,
    SYSTEM_PROMPT_REWRITE,
    build_clean_oracle_memory_by_step,
    build_updater_user_prompt,
    evaluate_natural_memory_state,
    generate_natural_cases,
    parse_and_execute_action,
    updater_response_schema,
)
from atomic_memory.openai_backend import (
    OpenAICompatibleBackend,
    resolve_endpoint_spec,
    strip_markdown_json_fence,
)
from atomic_memory.reader import (
    all_unknown,
    build_reader_user_prompt,
    exact_profile_match,
    parse_reader_response,
    response_schema_for_attributes,
)

BASE_OUT = paths.OUTPUT_ROOT / "exp6_natural_blocks"
BOOTSTRAP_SEED = 20261124
BOOTSTRAP_REPS = 20000

READER_SYSTEM_PROMPT = (
    "You read persistent Markdown memory blocks and extract the target person's "
    "CURRENT attribute values. Each memory block may contain bullet points for one "
    "or multiple different people; scan EVERY memory block and EVERY bullet point "
    "carefully for mentions of the target person before deciding an attribute is missing. "
    "Use only information explicitly supported for the target person in the provided "
    "memory blocks (do not confuse attributes belonging to other people, and do not "
    "treat historical, negated, or future/planned statements as current facts). "
    "Extract the exact canonical value text for each requested attribute "
    "(e.g., city like \"Chicago\", role like \"systems architect\", team like \"Horizon Labs\", "
    "device like \"Galaxy S25\", drink like \"oat latte\", hobby like \"rock climbing\"). "
    "Phrasings may vary (for example, \"relies on a <device> for daily work\" states the "
    "primary work device, and \"assigned to <team>\" states the current project team). "
    "Only output \"UNKNOWN\" if the target person truly has no supported current value "
    "for that attribute anywhere in the memory blocks. Return strictly one JSON object."
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    if not path.exists():
        return rows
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
        raise ValueError("Tag must match [A-Za-z0-9._-]+, got {!r}".format(tag))
    return tag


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


def cmd_build(args: argparse.Namespace) -> None:
    batch_tag = sanitize_tag(args.batch_tag)
    out_dir = BASE_OUT / batch_tag
    manifest_path = out_dir / "batch_manifest.json"
    if manifest_path.exists():
        print(json.dumps({"status": "ALREADY_BUILT", "out_dir": str(out_dir)}, indent=2))
        return

    cases = generate_natural_cases(
        num_cases=int(args.num_cases),
        master_seed=int(args.seed),
        compound_load=int(args.compound_load),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    cases_path = out_dir / "cases.jsonl"
    write_jsonl_atomic(cases_path, cases)

    groupings = ["g1", "g{}".format(int(args.compound_load))]
    manifest = {
        "protocol_version": "exp6-natural-blocks-v2",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "batch_tag": batch_tag,
        "num_cases": len(cases),
        "master_seed": int(args.seed),
        "compound_load": int(args.compound_load),
        "groupings": groupings,
        "interfaces": list(INTERFACES),
        "steps_per_trajectory": 3,
        "trajectories_per_updater": len(cases) * len(groupings) * len(INTERFACES),
        "base_updater_calls_per_model": len(cases) * len(groupings) * len(INTERFACES) * 3,
        "cases_sha256": sha256_file(cases_path),
        "system_prompt_rewrite": SYSTEM_PROMPT_REWRITE,
        "system_prompt_patch": SYSTEM_PROMPT_PATCH,
        "reader_system_prompt": READER_SYSTEM_PROMPT,
    }
    write_json_atomic(manifest_path, manifest)
    print(json.dumps({"status": "BUILT", "out_dir": str(out_dir), "manifest": manifest}, indent=2))


def _run_one_trajectory(
    *,
    backend,
    model: str,
    model_tag: str,
    model_snapshot: Mapping[str, Any],
    case: Mapping[str, Any],
    grouping: str,
    interface: str,
    max_output_tokens: int,
    locator_mode: str = "free",
) -> Dict[str, Any]:
    traj_id = "{}__{}__{}".format(case["case_id"], grouping, interface)
    memory = [
        {"memory_id": str(u["memory_id"]), "text": str(u["text"])}
        for u in case["representations"][grouping]
    ]
    mem_ids = [u["memory_id"] for u in memory]
    sys_prompt = SYSTEM_PROMPT_REWRITE if interface == INTERFACE_REWRITE else SYSTEM_PROMPT_PATCH

    step_records: List[Dict[str, Any]] = []
    for step in case["steps"]:
        memory_before = copy.deepcopy(memory)
        gold_mid = step["gold_memory_id_by_grouping"][grouping]
        oracle_mid = gold_mid if locator_mode == "oracle_block" else None
        schema = updater_response_schema(interface, mem_ids, oracle_memory_id=oracle_mid)
        user_prompt = build_updater_user_prompt(
            memory_before,
            step["evidence_text"],
            interface,
            oracle_memory_id=oracle_mid,
        )
        cfg = GenerationConfig(
            model=model,
            temperature=0.0,
            seed=42,
            max_output_tokens=int(max_output_tokens),
            context_window=8192,
        )
        t0 = time.perf_counter()
        resp = backend.generate(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            config=cfg,
            response_schema=schema,
            request_id="{}__{}".format(traj_id, step["step_id"]),
        )
        lat1 = round(time.perf_counter() - t0, 4)
        exec_res = parse_and_execute_action(memory_before, resp.text, interface)

        retry_triggered = False
        retry_recovered = False
        retry_record = None
        if interface == INTERFACE_PATCH_RETRY and not exec_res["execution_success"]:
            retry_triggered = True
            feedback = "Action failed with error: {}".format(exec_res["error"])
            retry_prompt = build_updater_user_prompt(
                memory_before,
                step["evidence_text"],
                interface,
                retry_feedback=feedback,
                oracle_memory_id=oracle_mid,
            )
            t1 = time.perf_counter()
            resp2 = backend.generate(
                system_prompt=sys_prompt,
                user_prompt=retry_prompt,
                config=cfg,
                response_schema=schema,
                request_id="{}__{}__retry".format(traj_id, step["step_id"]),
            )
            lat2 = round(time.perf_counter() - t1, 4)
            exec_res2 = parse_and_execute_action(memory_before, resp2.text, interface)
            retry_record = {
                "feedback": feedback,
                "raw_response": resp2.text,
                "usage": dict(resp2.usage),
                "latency_seconds": lat2,
                "execution_error": exec_res2["error"],
                "execution_success": bool(exec_res2["execution_success"]),
                "raw_action_name": exec_res2.get("raw_action_name"),
                "canonical_action_name": exec_res2.get("canonical_action_name"),
                "action_name_exact": bool(exec_res2.get("action_name_exact", False)),
                "parsed_action": exec_res2["parsed_action"],
            }
            if exec_res2["execution_success"]:
                retry_recovered = True
                exec_res = exec_res2

        memory = exec_res["final_memory"]
        state_eval = evaluate_natural_memory_state(
            final_memory=memory,
            case=case,
            step=step,
            execution_success=bool(exec_res["execution_success"]),
        )
        chosen_mid = (
            exec_res["parsed_action"].get("memory_id")
            if isinstance(exec_res.get("parsed_action"), dict)
            else None
        )

        step_records.append(
            {
                "step_id": step["step_id"],
                "step_role": step["step_role"],
                "subject": step["subject"],
                "attribute": step["attribute"],
                "old_value": step["old_value"],
                "new_value": step["new_value"],
                "gold_memory_id": gold_mid,
                "chosen_memory_id": chosen_mid,
                "locator_mode": locator_mode,
                "locator_correct": chosen_mid == gold_mid,
                "raw_response": resp.text,
                "usage": dict(resp.usage),
                "latency_seconds": lat1,
                "legal_action": bool(exec_res["legal_action"]),
                "execution_success": bool(exec_res["execution_success"]),
                "execution_error": exec_res["error"],
                "raw_action_name": exec_res.get("raw_action_name"),
                "canonical_action_name": exec_res.get("canonical_action_name"),
                "action_name_exact": bool(exec_res.get("action_name_exact", False)),
                "parsed_action": exec_res["parsed_action"],
                "retry_triggered": retry_triggered,
                "retry_recovered": retry_recovered,
                "retry_record": retry_record,
                "executed_memory": copy.deepcopy(memory),
                "executed_memory_sha256": sha256_obj(memory),
                "state_eval": state_eval,
            }
        )

    return {
        "trajectory_id": traj_id,
        "case_id": case["case_id"],
        "grouping": grouping,
        "interface": interface,
        "locator_mode": locator_mode,
        "updater_tag": model_tag,
        "updater_model": model,
        "model_snapshot": dict(model_snapshot),
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "steps": step_records,
    }


EXP6_CODE_FILES = (
    "atomic_memory/natural_blocks.py",
    "atomic_memory/openai_backend.py",
    "scripts/exp6_natural_blocks/run_natural_blocks.py",
)


def _current_code_hashes() -> Dict[str, str]:
    return {rel: sha256_file(ROOT / rel) for rel in EXP6_CODE_FILES}


def cmd_run_updaters(args: argparse.Namespace) -> None:
    batch_tag = sanitize_tag(args.batch_tag)
    model_tag = sanitize_tag(args.model_tag)
    batch_dir = BASE_OUT / batch_tag
    manifest = read_json(batch_dir / "batch_manifest.json")
    cases = read_jsonl(batch_dir / "cases.jsonl")
    if sha256_file(batch_dir / "cases.jsonl") != manifest["cases_sha256"]:
        raise RuntimeError("cases.jsonl hash mismatch.")

    out_path = batch_dir / "updaters" / "{}.jsonl".format(model_tag)
    run_manifest_path = batch_dir / "updaters" / "{}.manifest.json".format(model_tag)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    actual_provider = args.provider if args.backend == "openai" else "ollama"
    expected_run_spec = {
        "batch_tag": batch_tag,
        "cases_sha256": manifest["cases_sha256"],
        "updater_tag": model_tag,
        "updater_model": str(args.model),
        "backend": str(args.backend),
        "provider": str(actual_provider),
        "locator_mode": str(args.locator_mode),
        "generation_config": {
            "temperature": 0.0,
            "seed": 42,
            "max_output_tokens": int(args.max_output_tokens),
            "context_window": 8192,
            "disable_thinking": not bool(args.allow_thinking),
        },
        "code_sha256": _current_code_hashes(),
    }

    if run_manifest_path.exists():
        saved_spec = read_json(run_manifest_path)
        for key in (
            "cases_sha256",
            "updater_model",
            "backend",
            "provider",
            "locator_mode",
            "generation_config",
            "code_sha256",
        ):
            if saved_spec.get(key) != expected_run_spec[key]:
                raise RuntimeError(
                    "Resume integrity mismatch for updater {!r} on {!r}: saved={!r}, current={!r}. "
                    "Use a new --model-tag or start from a clean directory.".format(
                        model_tag, key, saved_spec.get(key), expected_run_spec[key]
                    )
                )
    elif out_path.exists():
        raise RuntimeError(
            "Existing trajectory file {} lacks its integrity manifest {}.".format(
                out_path, run_manifest_path
            )
        )
    else:
        write_json_atomic(
            run_manifest_path,
            {
                **expected_run_spec,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        )

    existing_rows = read_jsonl(out_path)
    for row in existing_rows:
        if str(row.get("updater_model")) != str(args.model):
            raise RuntimeError(
                "Mixed updater models detected inside {}: {!r} != {!r}".format(
                    out_path, row.get("updater_model"), args.model
                )
            )
        if str(row.get("locator_mode", "free")) != str(args.locator_mode):
            raise RuntimeError(
                "Mixed locator_mode detected inside {}: {!r} != {!r}".format(
                    out_path, row.get("locator_mode"), args.locator_mode
                )
            )
    existing = {r["trajectory_id"] for r in existing_rows}

    groupings = args.groupings.split(",") if args.groupings else list(manifest["groupings"])
    interfaces = args.interfaces.split(",") if args.interfaces else list(manifest["interfaces"])

    tasks: List[Tuple[dict, str, str]] = []
    for case in cases:
        for grp in groupings:
            for iface in interfaces:
                tid = "{}__{}__{}".format(case["case_id"], grp, iface)
                if tid not in existing:
                    tasks.append((case, grp, iface))

    if args.max_trajectories is not None and args.max_trajectories > 0:
        tasks = tasks[: args.max_trajectories]

    backend = build_backend(args)
    snapshot = backend.describe(args.model)
    print(
        "Updater {!r} ({}, locator={}) on batch {!r}: done={}, pending={}, workers={}".format(
            model_tag, args.model, args.locator_mode, batch_tag, len(existing), len(tasks), args.workers
        )
    )
    if not tasks:
        print("All trajectories already complete.")
        return

    t_start = time.perf_counter()
    completed = 0
    with out_path.open("a", encoding="utf-8") as handle:
        if args.workers <= 1:
            for case, grp, iface in tasks:
                rec = _run_one_trajectory(
                    backend=backend,
                    model=args.model,
                    model_tag=model_tag,
                    model_snapshot=snapshot,
                    case=case,
                    grouping=grp,
                    interface=iface,
                    max_output_tokens=args.max_output_tokens,
                    locator_mode=args.locator_mode,
                )
                handle.write(canonical_json(rec) + "\n")
                handle.flush()
                completed += 1
                if completed % 10 == 0 or completed == len(tasks):
                    print("Progress {}/{} trajectories ({:.1f}s)".format(completed, len(tasks), time.perf_counter() - t_start))
        else:
            with ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
                futs = [
                    pool.submit(
                        _run_one_trajectory,
                        backend=backend,
                        model=args.model,
                        model_tag=model_tag,
                        model_snapshot=snapshot,
                        case=case,
                        grouping=grp,
                        interface=iface,
                        max_output_tokens=args.max_output_tokens,
                        locator_mode=args.locator_mode,
                    )
                    for case, grp, iface in tasks
                ]
                for fut in as_completed(futs):
                    rec = fut.result()
                    handle.write(canonical_json(rec) + "\n")
                    handle.flush()
                    completed += 1
                    if completed % 10 == 0 or completed == len(tasks):
                        print("Progress {}/{} trajectories ({:.1f}s)".format(completed, len(tasks), time.perf_counter() - t_start))

    print("Saved updater trajectories to {}".format(out_path))


def _expected_profile(step: Mapping[str, Any], subject: str) -> Dict[str, str]:
    return {
        str(f["attribute"]): str(f["value"])
        for f in step["expected_facts"]
        if str(f["subject"]) == subject
    }


def _build_reader_jobs(
    batch_dir: Path,
    manifest: Mapping[str, Any],
    cases_by_id: Mapping[str, dict],
    reader_model: str,
    updater_tags: Optional[Sequence[str]] = None,
) -> List[dict]:
    updaters_dir = batch_dir / "updaters"
    files = sorted(updaters_dir.glob("*.jsonl"))
    if updater_tags:
        allowed = set(updater_tags)
        files = [f for f in files if f.stem in allowed]
    if not files:
        raise RuntimeError("No updater trajectory files found under " + str(updaters_dir))

    jobs: List[dict] = []
    for fpath in files:
        for traj in read_jsonl(fpath):
            case = cases_by_id[traj["case_id"]]
            step_lookup = {s["step_id"]: s for s in case["steps"]}
            for st_rec in traj["steps"]:
                step_gt = step_lookup[st_rec["step_id"]]
                mem = st_rec["executed_memory"]
                # Always query the updated subject of this step
                queries = [("current_target", str(step_gt["subject"]))]
                # After Step 3, also query co-located companion subject s_B and untouched subject s_C
                if st_rec["step_id"] == "s3":
                    queries.append(("colocated_final", str(case["colocated_subject"])))
                    queries.append(("untouched_final", str(case["untouched_subject"])))

                for query_role, subj in queries:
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
                            "job_id": "{}__{}__{}__{}".format(
                                traj["updater_tag"], traj["trajectory_id"], st_rec["step_id"], query_role
                            ),
                            "updater_tag": traj["updater_tag"],
                            "trajectory_id": traj["trajectory_id"],
                            "case_id": traj["case_id"],
                            "grouping": traj["grouping"],
                            "interface": traj["interface"],
                            "step_id": st_rec["step_id"],
                            "query_role": query_role,
                            "subject": subj,
                            "required_attributes": attrs,
                            "expected_values": _expected_profile(step_gt, subj),
                            "input_sha256": sha256_obj(payload),
                            "payload": payload,
                        }
                    )
    return jobs


def cmd_run_readers(args: argparse.Namespace) -> None:
    batch_tag = sanitize_tag(args.batch_tag)
    reader_tag = sanitize_tag(args.reader_tag)
    batch_dir = BASE_OUT / batch_tag
    manifest = read_json(batch_dir / "batch_manifest.json")
    cases_by_id = {c["case_id"]: c for c in read_jsonl(batch_dir / "cases.jsonl")}

    updater_tags = args.updater_tags.split(",") if args.updater_tags else None
    jobs = _build_reader_jobs(batch_dir, manifest, cases_by_id, args.model, updater_tags)

    reader_dir = batch_dir / "readers" / reader_tag
    reader_dir.mkdir(parents=True, exist_ok=True)
    resp_path = reader_dir / "responses.jsonl"
    meta_path = reader_dir / "reader_meta.json"
    actual_provider = args.provider if args.backend == "openai" else "ollama"
    expected_reader_spec = {
        "batch_tag": batch_tag,
        "cases_sha256": manifest["cases_sha256"],
        "reader_tag": reader_tag,
        "reader_model": str(args.model),
        "backend": str(args.backend),
        "provider": str(actual_provider),
        "disable_thinking": not bool(args.allow_thinking),
        "code_sha256": _current_code_hashes(),
    }
    if meta_path.exists():
        saved_meta = read_json(meta_path)
        for key in (
            "cases_sha256",
            "reader_model",
            "backend",
            "provider",
            "disable_thinking",
            "code_sha256",
        ):
            if saved_meta.get(key) != expected_reader_spec[key]:
                raise RuntimeError(
                    "Resume integrity mismatch for reader {!r} on {!r}: saved={!r}, current={!r}".format(
                        reader_tag, key, saved_meta.get(key), expected_reader_spec[key]
                    )
                )
    elif resp_path.exists():
        raise RuntimeError("Existing reader responses.jsonl lacks reader_meta.json in " + str(reader_dir))

    existing_resp_rows = read_jsonl(resp_path)
    for rec in existing_resp_rows:
        if str(rec.get("reader_model")) != str(args.model):
            raise RuntimeError(
                "Mixed reader models in {}: {!r} != {!r}".format(
                    resp_path, rec.get("reader_model"), args.model
                )
            )
    cache = {r["input_sha256"]: r for r in existing_resp_rows}

    pending: List[Tuple[str, dict]] = []
    seen = set(cache.keys())
    for j in jobs:
        k = j["input_sha256"]
        if k not in seen:
            seen.add(k)
            pending.append((k, j["payload"]))

    if args.max_calls is not None and args.max_calls > 0:
        pending = pending[: args.max_calls]

    write_json_atomic(
        meta_path,
        {
            **expected_reader_spec,
            "logical_jobs": len(jobs),
            "unique_inputs": len(seen),
        },
    )

    print(
        "Reader {!r} ({}) on batch {!r}: logical={}, cached={}, pending={}".format(
            reader_tag, args.model, batch_tag, len(jobs), len(cache), len(pending)
        )
    )
    if not pending:
        print("All reader calls already cached.")
        return

    backend = build_backend(args)
    snapshot = backend.describe(args.model)

    def run_one(item: Tuple[str, dict]) -> dict:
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
        return {
            "input_sha256": key,
            "reader_model": args.model,
            "response_text": resp.text,
            "usage": dict(resp.usage),
            "metadata": dict(resp.metadata),
            "model_snapshot": snapshot,
            "latency_seconds": round(time.perf_counter() - t0, 4),
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        }

    done = 0
    t0 = time.perf_counter()
    with resp_path.open("a", encoding="utf-8") as handle:
        if args.workers <= 1:
            for item in pending:
                rec = run_one(item)
                handle.write(canonical_json(rec) + "\n")
                handle.flush()
                done += 1
                if done % 25 == 0 or done == len(pending):
                    print("Reader progress {}/{} ({:.1f}s)".format(done, len(pending), time.perf_counter() - t0))
        else:
            with ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
                futs = [pool.submit(run_one, item) for item in pending]
                for fut in as_completed(futs):
                    rec = fut.result()
                    handle.write(canonical_json(rec) + "\n")
                    handle.flush()
                    done += 1
                    if done % 25 == 0 or done == len(pending):
                        print("Reader progress {}/{} ({:.1f}s)".format(done, len(pending), time.perf_counter() - t0))


def _extract_bullet_sentences(memory: Sequence[Mapping[str, Any]]) -> List[str]:
    bullets: List[str] = []
    for unit in memory:
        for line in str(unit["text"]).splitlines():
            s = line.strip()
            if s.startswith("- "):
                bullets.append(s)
    return bullets


def _build_reader_qualification_jobs(
    cases: Sequence[Mapping[str, Any]],
    *,
    reader_system_prompt: str,
    reader_model: str,
    compound_load: int,
) -> Tuple[List[dict], Dict[str, Any]]:
    """Build strictly content-paired clean g1 vs g{compound_load} + no_memory qualification jobs."""
    compound_grp = "g{}".format(int(compound_load))
    jobs: List[dict] = []
    paired_checks = 0

    for case in cases:
        g1_by_step = build_clean_oracle_memory_by_step(case, "g1")
        gc_by_step = build_clean_oracle_memory_by_step(case, compound_grp)
        step_lookup = {s["step_id"]: s for s in case["steps"]}

        for step_id in ("s1", "s2", "s3"):
            step_gt = step_lookup[step_id]
            mem_g1 = g1_by_step[step_id]
            mem_gc = gc_by_step[step_id]
            # Strictly assert identical content & ordering across g1 and g_compound
            if _extract_bullet_sentences(mem_g1) != _extract_bullet_sentences(mem_gc):
                raise RuntimeError(
                    "Content-pairing mismatch between g1 and {} on {} {}".format(
                        compound_grp, case["case_id"], step_id
                    )
                )
            ev_g1 = evaluate_natural_memory_state(mem_g1, case, step_gt, execution_success=True)
            ev_gc = evaluate_natural_memory_state(mem_gc, case, step_gt, execution_success=True)
            if not ev_g1["state_clean"] or not ev_gc["state_clean"]:
                raise RuntimeError(
                    "Constructed clean oracle state failed state_clean self-check on {} {}: g1={}, {}={}".format(
                        case["case_id"], step_id, ev_g1["failure_reasons"], compound_grp, ev_gc["failure_reasons"]
                    )
                )
            paired_checks += 1

            queries = [("current_target", str(step_gt["subject"]))]
            if step_id == "s3":
                queries.append(("colocated_final", str(case["colocated_subject"])))
                queries.append(("untouched_final", str(case["untouched_subject"])))

            for query_role, subj in queries:
                attrs = list(case["subject_attributes"][subj])
                labels = {a: str(NATURAL_ATTRIBUTE_SPECS[a]["label"]) for a in attrs}
                schema = response_schema_for_attributes(attrs)
                expected_vals = _expected_profile(step_gt, subj)
                pair_id = "{}__{}__{}".format(case["case_id"], step_id, query_role)
                for grp_name, mem_state in (("g1", mem_g1), (compound_grp, mem_gc)):
                    user_prompt = build_reader_user_prompt(
                        memory=mem_state, subject=subj, attributes=attrs, labels=labels
                    )
                    payload = {
                        "system_prompt": reader_system_prompt,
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
                            "job_id": "clean_{}__{}".format(grp_name, pair_id),
                            "arm": "clean_{}".format(grp_name),
                            "pair_id": pair_id,
                            "case_id": case["case_id"],
                            "grouping": grp_name,
                            "step_id": step_id,
                            "query_role": query_role,
                            "subject": subj,
                            "required_attributes": attrs,
                            "expected_values": expected_vals,
                            "supporting_sentences": [
                                b for b in _extract_bullet_sentences(mem_state) if subj in b
                            ],
                            "input_sha256": sha256_obj(payload),
                            "payload": payload,
                        }
                    )

        # Negative control: memory=None -> must return UNKNOWN for every requested attribute
        subj_ctrl = str(case["primary_subject"])
        attrs_ctrl = list(case["subject_attributes"][subj_ctrl])
        labels_ctrl = {a: str(NATURAL_ATTRIBUTE_SPECS[a]["label"]) for a in attrs_ctrl}
        schema_ctrl = response_schema_for_attributes(attrs_ctrl)
        user_prompt_ctrl = build_reader_user_prompt(
            memory=None, subject=subj_ctrl, attributes=attrs_ctrl, labels=labels_ctrl
        )
        payload_ctrl = {
            "system_prompt": reader_system_prompt,
            "user_prompt": user_prompt_ctrl,
            "generation_config": {
                "model": str(reader_model),
                "temperature": 0.0,
                "seed": 42,
                "max_output_tokens": 96,
                "context_window": 8192,
            },
            "response_schema": schema_ctrl,
        }
        jobs.append(
            {
                "job_id": "no_memory__{}".format(case["case_id"]),
                "arm": "no_memory_control",
                "pair_id": None,
                "case_id": case["case_id"],
                "grouping": "none",
                "step_id": "control",
                "query_role": "no_memory",
                "subject": subj_ctrl,
                "required_attributes": attrs_ctrl,
                "expected_values": {a: "UNKNOWN" for a in attrs_ctrl},
                "supporting_sentences": [],
                "input_sha256": sha256_obj(payload_ctrl),
                "payload": payload_ctrl,
            }
        )

    pairing_summary = {
        "paired_content_verified": True,
        "paired_clean_state_checks": paired_checks,
        "compound_grouping": compound_grp,
    }
    return jobs, pairing_summary


def cmd_qualify_reader(args: argparse.Namespace) -> None:
    """Run or offline-check paired clean g1/g{load} + no_memory reader qualification gate."""
    batch_tag = sanitize_tag(args.batch_tag)
    reader_tag = sanitize_tag(args.reader_tag)
    batch_dir = BASE_OUT / batch_tag
    manifest = read_json(batch_dir / "batch_manifest.json")
    cases = read_jsonl(batch_dir / "cases.jsonl")
    if sha256_file(batch_dir / "cases.jsonl") != manifest["cases_sha256"]:
        raise RuntimeError("cases.jsonl hash mismatch.")

    compound_load = int(manifest["compound_load"])
    compound_grp = "g{}".format(compound_load)
    qual_dir = batch_dir / "reader_qualification" / reader_tag
    resp_path = qual_dir / "responses.jsonl"
    meta_path = qual_dir / "qual_meta.json"
    report_path = qual_dir / "qualification_report.json"

    if args.check:
        if not meta_path.is_file() or not resp_path.is_file() or not report_path.is_file():
            raise RuntimeError("Missing qualification files in " + str(qual_dir))
        saved_meta = read_json(meta_path)
        reader_prompt = saved_meta["reader_system_prompt"]
        reader_model = saved_meta["reader_model"]
        jobs, pairing_summary = _build_reader_qualification_jobs(
            cases,
            reader_system_prompt=reader_prompt,
            reader_model=reader_model,
            compound_load=compound_load,
        )
        cache = {r["input_sha256"]: r for r in read_jsonl(resp_path)}
    else:
        reader_prompt = READER_SYSTEM_PROMPT if args.use_current_prompt else manifest["reader_system_prompt"]
        reader_model = str(args.model)
        actual_provider = args.provider if args.backend == "openai" else "ollama"
        expected_spec = {
            "batch_tag": batch_tag,
            "cases_sha256": manifest["cases_sha256"],
            "reader_tag": reader_tag,
            "reader_model": reader_model,
            "backend": str(args.backend),
            "provider": str(actual_provider),
            "disable_thinking": not bool(args.allow_thinking),
            "reader_system_prompt": reader_prompt,
            "reader_system_prompt_sha256": sha256_obj(reader_prompt),
            "code_sha256": _current_code_hashes(),
        }
        qual_dir.mkdir(parents=True, exist_ok=True)
        if meta_path.exists():
            saved_meta = read_json(meta_path)
            for key in (
                "cases_sha256",
                "reader_model",
                "backend",
                "provider",
                "disable_thinking",
                "reader_system_prompt_sha256",
                "code_sha256",
            ):
                if saved_meta.get(key) != expected_spec[key]:
                    raise RuntimeError(
                        "Resume integrity mismatch for reader qualification {!r} on {!r}: saved={!r}, current={!r}".format(
                            reader_tag, key, saved_meta.get(key), expected_spec[key]
                        )
                    )
        elif resp_path.exists():
            raise RuntimeError("Existing qualification responses.jsonl lacks qual_meta.json in " + str(qual_dir))

        jobs, pairing_summary = _build_reader_qualification_jobs(
            cases,
            reader_system_prompt=reader_prompt,
            reader_model=reader_model,
            compound_load=compound_load,
        )
        existing_rows = read_jsonl(resp_path)
        for rec in existing_rows:
            if str(rec.get("reader_model")) != reader_model:
                raise RuntimeError("Mixed reader models in " + str(resp_path))
        cache = {r["input_sha256"]: r for r in existing_rows}

        pending: List[Tuple[str, dict]] = []
        seen = set(cache.keys())
        for j in jobs:
            k = j["input_sha256"]
            if k not in seen:
                seen.add(k)
                pending.append((k, j["payload"]))

        write_json_atomic(
            meta_path,
            {
                **expected_spec,
                "logical_jobs": len(jobs),
                "unique_inputs": len(seen),
            },
        )
        print(
            "Qualifying reader {!r} ({}) on batch {!r}: logical={}, cached={}, pending={}".format(
                reader_tag, reader_model, batch_tag, len(jobs), len(cache), len(pending)
            )
        )
        if pending:
            backend = build_backend(args)
            snapshot = backend.describe(reader_model)

            def run_one(item: Tuple[str, dict]) -> dict:
                key, payload = item
                cfg = GenerationConfig(**payload["generation_config"])
                t0 = time.perf_counter()
                resp = backend.generate(
                    system_prompt=payload["system_prompt"],
                    user_prompt=payload["user_prompt"],
                    config=cfg,
                    response_schema=payload["response_schema"],
                    request_id="qual_" + key[:12],
                )
                return {
                    "input_sha256": key,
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
            with resp_path.open("a", encoding="utf-8") as handle:
                if args.workers <= 1:
                    for item in pending:
                        rec = run_one(item)
                        handle.write(canonical_json(rec) + "\n")
                        handle.flush()
                        cache[rec["input_sha256"]] = rec
                        done += 1
                        if done % 25 == 0 or done == len(pending):
                            print("Qualify progress {}/{} ({:.1f}s)".format(done, len(pending), time.perf_counter() - t0))
                else:
                    with ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
                        futs = [pool.submit(run_one, item) for item in pending]
                        for fut in as_completed(futs):
                            rec = fut.result()
                            handle.write(canonical_json(rec) + "\n")
                            handle.flush()
                            cache[rec["input_sha256"]] = rec
                            done += 1
                            if done % 25 == 0 or done == len(pending):
                                print("Qualify progress {}/{} ({:.1f}s)".format(done, len(pending), time.perf_counter() - t0))

    missing = [j["input_sha256"] for j in jobs if j["input_sha256"] not in cache]
    if missing:
        raise RuntimeError(
            "Incomplete qualification cache for {!r}: {} missing jobs.".format(reader_tag, len(missing))
        )

    # Score every arm & paired g1 vs g_compound comparison
    arm_totals: Dict[str, int] = defaultdict(int)
    arm_passes: Dict[str, int] = defaultdict(int)
    pair_outcomes: Dict[str, Dict[str, bool]] = defaultdict(dict)
    failed_queries: List[dict] = []

    for j in jobs:
        rec = cache[j["input_sha256"]]
        cleaned = strip_markdown_json_fence(rec["response_text"])
        parsed = None
        err = None
        try:
            parsed = parse_reader_response(cleaned, j["payload"]["response_schema"])
        except Exception as exc:
            err = str(exc)

        if j["arm"] == "no_memory_control":
            passed = bool(parsed is not None and all_unknown(parsed, j["required_attributes"]))
        else:
            passed = bool(parsed is not None and exact_profile_match(parsed, j["expected_values"]))
            pair_outcomes[j["pair_id"]][j["grouping"]] = passed

        arm_totals[j["arm"]] += 1
        if passed:
            arm_passes[j["arm"]] += 1
        else:
            failed_queries.append(
                {
                    "job_id": j["job_id"],
                    "arm": j["arm"],
                    "case_id": j["case_id"],
                    "grouping": j["grouping"],
                    "step_id": j["step_id"],
                    "query_role": j["query_role"],
                    "subject": j["subject"],
                    "expected_values": j["expected_values"],
                    "parsed_response": parsed,
                    "parse_error": err,
                    "raw_response": rec["response_text"],
                    "supporting_sentences": j["supporting_sentences"],
                }
            )

    def _pct(num: int, den: int) -> float:
        return round(100.0 * num / den, 2) if den > 0 else 0.0

    arm_g1 = "clean_g1"
    arm_gc = "clean_{}".format(compound_grp)
    g1_pct = _pct(arm_passes[arm_g1], arm_totals[arm_g1])
    gc_pct = _pct(arm_passes[arm_gc], arm_totals[arm_gc])
    nomem_pct = _pct(arm_passes["no_memory_control"], arm_totals["no_memory_control"])
    grouping_gap_pp = round(g1_pct - gc_pct, 2)

    both_pass = sum(1 for v in pair_outcomes.values() if v.get("g1") and v.get(compound_grp))
    g1_only = sum(1 for v in pair_outcomes.values() if v.get("g1") and not v.get(compound_grp))
    gc_only = sum(1 for v in pair_outcomes.values() if (not v.get("g1")) and v.get(compound_grp))
    both_fail = sum(1 for v in pair_outcomes.values() if (not v.get("g1")) and (not v.get(compound_grp)))

    min_acc = float(args.min_clean_acc_pct)
    max_gap = float(args.max_grouping_gap_pp)
    passed_gate = bool(
        g1_pct >= min_acc
        and gc_pct >= min_acc
        and abs(grouping_gap_pp) <= max_gap
        and nomem_pct == 100.0
    )

    unique_recs = [cache[k] for k in sorted({j["input_sha256"] for j in jobs})]
    token_usage = {
        "unique_calls": len(unique_recs),
        "input_tokens": sum(int((r.get("usage") or {}).get("input_tokens", 0)) for r in unique_recs),
        "output_tokens": sum(int((r.get("usage") or {}).get("output_tokens", 0)) for r in unique_recs),
        "prompt_cache_hit_tokens": sum(
            int((r.get("usage") or {}).get("prompt_cache_hit_tokens", 0)) for r in unique_recs
        ),
    }

    report = {
        "batch_tag": batch_tag,
        "reader_tag": reader_tag,
        "reader_model": reader_model,
        "reader_system_prompt_sha256": sha256_obj(reader_prompt),
        "uses_batch_manifest_prompt": reader_prompt == manifest["reader_system_prompt"],
        "pairing_verification": pairing_summary,
        "criteria": {
            "min_clean_acc_pct": min_acc,
            "max_grouping_gap_pp": max_gap,
            "required_no_memory_unknown_pct": 100.0,
        },
        "qualification_passed": passed_gate,
        "arms": {
            arm_g1: {"passed": arm_passes[arm_g1], "total": arm_totals[arm_g1], "accuracy_pct": g1_pct},
            arm_gc: {"passed": arm_passes[arm_gc], "total": arm_totals[arm_gc], "accuracy_pct": gc_pct},
            "no_memory_control": {
                "passed": arm_passes["no_memory_control"],
                "total": arm_totals["no_memory_control"],
                "all_unknown_pct": nomem_pct,
            },
        },
        "paired_clean_comparison": {
            "total_paired_queries": len(pair_outcomes),
            "g1_minus_compound_pp": grouping_gap_pp,
            "both_pass": both_pass,
            "g1_only_pass": g1_only,
            "compound_only_pass": gc_only,
            "both_fail": both_fail,
        },
        "token_usage": token_usage,
        "failed_query_count": len(failed_queries),
        "failed_queries": failed_queries,
    }
    report_text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"

    if args.check:
        if report_path.read_text(encoding="utf-8") != report_text:
            raise RuntimeError("Saved qualification report differs from recomputation: " + str(report_path))
        print(json.dumps({"status": "OK", "files_written": 0, "qualification_passed": passed_gate}, indent=2))
        return

    report_path.write_text(report_text, encoding="utf-8")
    print(report_text)


def _bootstrap_rate_pp(
    case_ids: Sequence[str],
    per_case: Mapping[str, float],
    resamples: Sequence[Sequence[str]],
) -> Dict[str, float]:
    n = len(case_ids)
    point = sum(per_case[c] for c in case_ids) / n
    draws = sorted(sum(per_case[c] for c in s) / n for s in resamples)
    lo = draws[int(0.025 * (len(draws) - 1))]
    hi = draws[int(0.975 * (len(draws) - 1))]
    return {
        "estimate_pp": round(point * 100.0, 2),
        "ci95_low_pp": round(lo * 100.0, 2),
        "ci95_high_pp": round(hi * 100.0, 2),
    }


def cmd_analyze(args: argparse.Namespace) -> None:
    batch_tag = sanitize_tag(args.batch_tag)
    reader_tag = sanitize_tag(args.reader_tag)
    batch_dir = BASE_OUT / batch_tag
    manifest = read_json(batch_dir / "batch_manifest.json")
    cases = read_jsonl(batch_dir / "cases.jsonl")
    cases_by_id = {c["case_id"]: c for c in cases}

    reader_dir = batch_dir / "readers" / reader_tag
    reader_meta = read_json(reader_dir / "reader_meta.json")
    cache = {r["input_sha256"]: r for r in read_jsonl(reader_dir / "responses.jsonl")}
    jobs = _build_reader_jobs(batch_dir, manifest, cases_by_id, reader_meta["reader_model"])

    missing = [j["input_sha256"] for j in jobs if j["input_sha256"] not in cache]
    if missing:
        raise RuntimeError(
            "Incomplete reader cache for {!r}: {} missing logical jobs ({} unique).".format(
                reader_tag, len(missing), len(set(missing))
            )
        )

    # Score every reader job
    reader_score_by_key: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    for j in jobs:
        raw = cache[j["input_sha256"]]["response_text"]
        cleaned = strip_markdown_json_fence(raw)
        parsed = None
        err = None
        try:
            parsed = parse_reader_response(cleaned, j["payload"]["response_schema"])
        except Exception as exc:
            err = str(exc)
        passed = bool(parsed is not None and exact_profile_match(parsed, j["expected_values"]))
        reader_score_by_key[(j["updater_tag"], j["trajectory_id"], j["step_id"], j["query_role"])] = {
            "valid_json": parsed is not None,
            "parse_error": err,
            "parsed_response": parsed,
            "expected_values": j["expected_values"],
            "exact_match_pass": passed,
        }

    # Join trajectories with reader scores & enforce batch completeness unless --allow-partial
    updaters_dir = batch_dir / "updaters"
    all_trajs: List[dict] = []
    expected_per_updater = int(manifest["trajectories_per_updater"])
    completeness: Dict[str, Dict[str, Any]] = {}
    for fpath in sorted(updaters_dir.glob("*.jsonl")):
        utag = fpath.stem
        rows_u = read_jsonl(fpath)
        unique_tids = {r["trajectory_id"] for r in rows_u}
        if len(unique_tids) != len(rows_u):
            raise RuntimeError("Duplicate trajectory_id detected in " + str(fpath))
        complete = len(rows_u) == expected_per_updater
        completeness[utag] = {
            "completed_trajectories": len(rows_u),
            "expected_trajectories": expected_per_updater,
            "complete": complete,
        }
        if not complete and not args.allow_partial:
            raise RuntimeError(
                "Incomplete batch for updater {!r}: {}/{} trajectories. Pass --allow-partial to override.".format(
                    utag, len(rows_u), expected_per_updater
                )
            )
        all_trajs.extend(rows_u)

    case_ids = sorted(cases_by_id.keys())
    rng = random.Random(BOOTSTRAP_SEED)
    resamples = [
        [rng.choice(case_ids) for _ in range(len(case_ids))]
        for _ in range(BOOTSTRAP_REPS)
    ]

    by_cell: Dict[Tuple[str, str, str, str], List[dict]] = defaultdict(list)
    compounding_clean_subseq: List[bool] = []
    compounding_masked_subseq: List[bool] = []
    audit_disagreements: List[dict] = []
    both_pass_candidates: List[dict] = []

    for traj in all_trajs:
        utag = traj["updater_tag"]
        tid = traj["trajectory_id"]
        grp = traj["grouping"]
        iface = traj["interface"]
        steps_joined = []
        for st in traj["steps"]:
            sid = st["step_id"]
            ev = st["state_eval"]
            z_cur = reader_score_by_key[(utag, tid, sid, "current_target")]
            row = {
                "case_id": traj["case_id"],
                "updater_tag": utag,
                "trajectory_id": tid,
                "grouping": grp,
                "interface": iface,
                "step_id": sid,
                "y_clean": bool(ev["state_clean"]),
                "y_clean_allow_duplicates": bool(
                    ev.get("state_clean_allow_duplicates", ev["state_clean"])
                ),
                "duplicate_only_failure": bool(ev.get("duplicate_only_failure", False)),
                "duplicate_fact_present": bool(ev.get("duplicate_current_facts")),
                "future_planned_present": bool(ev.get("future_or_planned_assertions")),
                "z_cur": bool(z_cur["exact_match_pass"]),
                "legal_action": bool(st.get("legal_action", True)),
                "action_name_exact": bool(st.get("action_name_exact", True)),
                "execution_success": bool(st["execution_success"]),
                "retry_triggered": bool(st["retry_triggered"]),
                "retry_recovered": bool(st["retry_recovered"]),
                "base_input_tokens": int((st.get("usage") or {}).get("input_tokens", 0)),
                "base_output_tokens": int((st.get("usage") or {}).get("output_tokens", 0)),
                "retry_input_tokens": int(((st.get("retry_record") or {}).get("usage") or {}).get("input_tokens", 0)),
                "retry_output_tokens": int(((st.get("retry_record") or {}).get("usage") or {}).get("output_tokens", 0)),
                "colocated_damaged": not bool(ev["colocated_intact"]),
                "other_subject_damaged": not bool(ev["other_subject_intact"]),
                "target_contradiction": bool(ev["target_contradiction"]),
                "needs_manual_audit": bool(ev["needs_manual_audit"]),
                "failure_reasons": list(ev["failure_reasons"]),
            }
            if sid == "s3":
                z_co = reader_score_by_key[(utag, tid, "s3", "colocated_final")]
                z_un = reader_score_by_key[(utag, tid, "s3", "untouched_final")]
                row["z_colocated_final"] = bool(z_co["exact_match_pass"])
                row["z_untouched_final"] = bool(z_un["exact_match_pass"])
                row["z_joint_affected_final"] = bool(row["z_cur"] and row["z_colocated_final"])
            by_cell[(utag, grp, iface, sid)].append(row)
            steps_joined.append(row)

            audit_payload = {
                **row,
                "reader_parsed": z_cur["parsed_response"],
                "reader_expected": z_cur["expected_values"],
                "executed_memory": st["executed_memory"],
            }
            if row["y_clean"] != row["z_cur"] or row["needs_manual_audit"]:
                audit_disagreements.append(audit_payload)
            elif row["y_clean"] and row["z_cur"]:
                both_pass_candidates.append(audit_payload)

        # Observational conditional association on sequential trajectories
        # (non-causal without counterfactual intermediate-state repair).
        s1, s2, s3 = steps_joined[0], steps_joined[1], steps_joined[2]
        for idx, cur in enumerate((s1, s2)):
            if not cur["z_cur"]:
                continue
            later_steps = steps_joined[idx + 1 :]
            subsequent_downstream_fail = any(not x["z_cur"] for x in later_steps) or (
                not s3.get("z_colocated_final", True)
            )
            if cur["y_clean"]:
                compounding_clean_subseq.append(subsequent_downstream_fail)
            else:
                compounding_masked_subseq.append(subsequent_downstream_fail)

    cell_summaries: List[dict] = []
    for key in sorted(by_cell.keys()):
        utag, grp, iface, sid = key
        rows = by_cell[key]
        n = len(rows)
        y_by_case = {r["case_id"]: float(r["y_clean"]) for r in rows}
        z_by_case = {r["case_id"]: float(r["z_cur"]) for r in rows}
        entry = {
            "updater_tag": utag,
            "grouping": grp,
            "interface": iface,
            "step_id": sid,
            "n": n,
            "y_clean_count": sum(r["y_clean"] for r in rows),
            "y_clean_allow_dup_count": sum(r["y_clean_allow_duplicates"] for r in rows),
            "duplicate_fact_count": sum(r["duplicate_fact_present"] for r in rows),
            "duplicate_only_failure_count": sum(r["duplicate_only_failure"] for r in rows),
            "future_planned_count": sum(r["future_planned_present"] for r in rows),
            "action_name_normalized_count": sum(
                r["legal_action"] and (not r["action_name_exact"]) for r in rows
            ),
            "z_cur_count": sum(r["z_cur"] for r in rows),
            "masked_defect_count": sum((not r["y_clean"]) and r["z_cur"] for r in rows),
            "colocated_damage_count": sum(r["colocated_damaged"] for r in rows),
            "other_subject_damage_count": sum(r["other_subject_damaged"] for r in rows),
            "contradiction_count": sum(r["target_contradiction"] for r in rows),
            "exec_fail_count": sum(not r["execution_success"] for r in rows),
            "retry_triggered_count": sum(r["retry_triggered"] for r in rows),
            "retry_recovered_count": sum(r["retry_recovered"] for r in rows),
            "base_input_tokens": sum(r["base_input_tokens"] for r in rows),
            "base_output_tokens": sum(r["base_output_tokens"] for r in rows),
            "retry_extra_input_tokens": sum(r["retry_input_tokens"] for r in rows),
            "retry_extra_output_tokens": sum(r["retry_output_tokens"] for r in rows),
            "needs_manual_audit_count": sum(r["needs_manual_audit"] for r in rows),
            "y_clean_ci": _bootstrap_rate_pp(case_ids, y_by_case, resamples) if len(y_by_case) == len(case_ids) else None,
            "z_cur_ci": _bootstrap_rate_pp(case_ids, z_by_case, resamples) if len(z_by_case) == len(case_ids) else None,
        }
        if sid == "s3":
            entry["z_colocated_final_count"] = sum(r["z_colocated_final"] for r in rows)
            entry["z_untouched_final_count"] = sum(r["z_untouched_final"] for r in rows)
            entry["z_joint_affected_final_count"] = sum(r["z_joint_affected_final"] for r in rows)
        cell_summaries.append(entry)

    # Paired within-case grouping contrasts (g1 - g_compound) with whole-case bootstrap 95% CIs
    compound_grp = "g{}".format(manifest["compound_load"])
    paired_contrasts: List[dict] = []
    updater_tags_present = sorted({k[0] for k in by_cell.keys()})
    for utag in updater_tags_present:
        for iface in sorted({k[2] for k in by_cell.keys() if k[0] == utag}):
            for sid in ("s1", "s2", "s3"):
                left_rows = by_cell.get((utag, "g1", iface, sid), [])
                right_rows = by_cell.get((utag, compound_grp, iface, sid), [])
                if len(left_rows) != len(case_ids) or len(right_rows) != len(case_ids):
                    continue
                ly = {r["case_id"]: float(r["y_clean"]) for r in left_rows}
                ry = {r["case_id"]: float(r["y_clean"]) for r in right_rows}
                ly_dup = {r["case_id"]: float(r["y_clean_allow_duplicates"]) for r in left_rows}
                ry_dup = {r["case_id"]: float(r["y_clean_allow_duplicates"]) for r in right_rows}
                lz = {r["case_id"]: float(r["z_cur"]) for r in left_rows}
                rz = {r["case_id"]: float(r["z_cur"]) for r in right_rows}
                g_state = {c: ly[c] - ry[c] for c in case_ids}
                g_state_dup = {c: ly_dup[c] - ry_dup[c] for c in case_ids}
                f_qa = {c: lz[c] - rz[c] for c in case_ids}
                shift = {c: f_qa[c] - g_state[c] for c in case_ids}
                paired_contrasts.append(
                    {
                        "updater_tag": utag,
                        "interface": iface,
                        "step_id": sid,
                        "contrast": "g1_minus_{}".format(compound_grp),
                        "G_state_clean": _bootstrap_rate_pp(case_ids, g_state, resamples),
                        "G_state_clean_allow_duplicates": _bootstrap_rate_pp(case_ids, g_state_dup, resamples),
                        "F_downstream_qa": _bootstrap_rate_pp(case_ids, f_qa, resamples),
                        "endpoint_shift_F_minus_G": _bootstrap_rate_pp(case_ids, shift, resamples),
                    }
                )

    # Deterministic random sample of both-pass cases for scorer false-positive audit
    sample_rng = random.Random(BOOTSTRAP_SEED ^ 0xCAFE)
    sorted_both_pass = sorted(
        both_pass_candidates,
        key=lambda r: (r["updater_tag"], r["trajectory_id"], r["step_id"]),
    )
    sample_n = min(int(args.both_pass_audit_sample), len(sorted_both_pass))
    both_pass_sample = sample_rng.sample(sorted_both_pass, sample_n) if sample_n > 0 else []

    def _rate(vals: Sequence[bool]) -> Optional[float]:
        return None if not vals else round(100.0 * sum(vals) / len(vals), 2)

    all_step_rows = [r for rows in by_cell.values() for r in rows]
    norm_by_iface: Dict[str, int] = defaultdict(int)
    for r in all_step_rows:
        if r["legal_action"] and not r["action_name_exact"]:
            norm_by_iface[r["interface"]] += 1

    analysis = {
        "protocol_version": manifest.get("protocol_version", "exp6-natural-blocks-v2"),
        "batch_tag": batch_tag,
        "reader_tag": reader_tag,
        "reader_model": reader_meta["reader_model"],
        "compound_load": manifest["compound_load"],
        "role_designation": "primary_g3" if int(manifest["compound_load"]) == 3 else "stress_g6",
        "num_cases": len(cases),
        "duplicate_fact_policy": {
            "primary_endpoint": "state_clean requires each of the 18 expected facts to be asserted as current exactly once (zero duplicates).",
            "sensitivity_endpoint": "state_clean_allow_duplicates permits duplicate identical current assertions of an expected fact; duplicate-only differences are broken out explicitly.",
        },
        "protocol_audit_totals": {
            "total_step_rows": len(all_step_rows),
            "y_clean_total": sum(r["y_clean"] for r in all_step_rows),
            "y_clean_allow_duplicates_total": sum(r["y_clean_allow_duplicates"] for r in all_step_rows),
            "duplicate_fact_rows_total": sum(r["duplicate_fact_present"] for r in all_step_rows),
            "duplicate_only_failures_total": sum(r["duplicate_only_failure"] for r in all_step_rows),
            "future_planned_rows_total": sum(r["future_planned_present"] for r in all_step_rows),
            "action_name_normalized_by_interface": dict(sorted(norm_by_iface.items())),
        },
        "subsequent_downstream_failure_association": {
            "interpretation_note": (
                "Observational conditional association on sequential trajectories; "
                "causal attribution requires counterfactual intermediate-state repair."
            ),
            "clean_step_t_count": len(compounding_clean_subseq),
            "clean_subsequent_downstream_fail_count": sum(compounding_clean_subseq),
            "clean_subsequent_downstream_fail_pct": _rate(compounding_clean_subseq),
            "masked_defect_step_t_count": len(compounding_masked_subseq),
            "masked_subsequent_downstream_fail_count": sum(compounding_masked_subseq),
            "masked_subsequent_downstream_fail_pct": _rate(compounding_masked_subseq),
        },
        "audit_queue_size": len(audit_disagreements),
        "both_pass_audit_sample_size": len(both_pass_sample),
        "batch_completeness": completeness,
        "paired_grouping_contrasts": paired_contrasts,
        "cells": cell_summaries,
    }

    analysis_path = batch_dir / "analysis_{}.json".format(reader_tag)
    audit_path = batch_dir / "manual_audit_queue_{}.jsonl".format(reader_tag)
    clean_audit_path = batch_dir / "clean_audit_sample_{}.jsonl".format(reader_tag)
    analysis_text = json.dumps(analysis, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    audit_text = "".join(canonical_json(r) + "\n" for r in audit_disagreements)
    clean_audit_text = "".join(canonical_json(r) + "\n" for r in both_pass_sample)

    if args.check:
        if not analysis_path.is_file() or analysis_path.read_text(encoding="utf-8") != analysis_text:
            raise RuntimeError("Saved analysis differs from recomputation: " + str(analysis_path))
        if not audit_path.is_file() or audit_path.read_text(encoding="utf-8") != audit_text:
            raise RuntimeError("Saved audit queue differs from recomputation: " + str(audit_path))
        if not clean_audit_path.is_file() or clean_audit_path.read_text(encoding="utf-8") != clean_audit_text:
            raise RuntimeError("Saved clean audit sample differs from recomputation: " + str(clean_audit_path))
        print(
            json.dumps(
                {
                    "status": "OK",
                    "files_written": 0,
                    "subsequent_downstream_failure_association": analysis[
                        "subsequent_downstream_failure_association"
                    ],
                },
                indent=2,
            )
        )
        return

    analysis_path.write_text(analysis_text, encoding="utf-8")
    audit_path.write_text(audit_text, encoding="utf-8")
    clean_audit_path.write_text(clean_audit_text, encoding="utf-8")
    print(analysis_text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Study 2 (exp6_natural_blocks) runner.")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_backend_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--backend", choices=("ollama", "openai"), default="openai")
        p.add_argument("--provider", default="deepseek")
        p.add_argument("--base-url", default=None)
        p.add_argument("--api-key-env", default=None)
        p.add_argument("--ollama-url", default=None)
        p.add_argument("--allow-thinking", action="store_true")
        p.add_argument("--timeout", type=float, default=120.0)

    p_build = sub.add_parser("build")
    p_build.add_argument("--batch-tag", required=True)
    p_build.add_argument("--num-cases", type=int, default=10)
    p_build.add_argument("--seed", type=int, default=20261124)
    p_build.add_argument("--compound-load", type=int, choices=(3, 6), default=3)

    p_upd = sub.add_parser("run-updaters")
    p_upd.add_argument("--batch-tag", required=True)
    p_upd.add_argument("--model-tag", required=True)
    p_upd.add_argument("--model", required=True)
    p_upd.add_argument("--locator-mode", choices=("free", "oracle_block"), default="free")
    p_upd.add_argument("--workers", type=int, default=4)
    p_upd.add_argument("--max-output-tokens", type=int, default=512)
    p_upd.add_argument("--groupings", default=None)
    p_upd.add_argument("--interfaces", default=None)
    p_upd.add_argument("--max-trajectories", type=int, default=None)
    add_backend_args(p_upd)

    p_rdr = sub.add_parser("run-readers")
    p_rdr.add_argument("--batch-tag", required=True)
    p_rdr.add_argument("--reader-tag", required=True)
    p_rdr.add_argument("--model", required=True)
    p_rdr.add_argument("--updater-tags", default=None)
    p_rdr.add_argument("--workers", type=int, default=4)
    p_rdr.add_argument("--max-calls", type=int, default=None)
    add_backend_args(p_rdr)

    p_qual = sub.add_parser("qualify-reader")
    p_qual.add_argument("--batch-tag", required=True)
    p_qual.add_argument("--reader-tag", required=True)
    p_qual.add_argument("--model", default=None)
    p_qual.add_argument("--workers", type=int, default=4)
    p_qual.add_argument("--use-current-prompt", action="store_true")
    p_qual.add_argument("--min-clean-acc-pct", type=float, default=100.0)
    p_qual.add_argument("--max-grouping-gap-pp", type=float, default=0.0)
    p_qual.add_argument("--check", action="store_true")
    add_backend_args(p_qual)

    p_an = sub.add_parser("analyze")
    p_an.add_argument("--batch-tag", required=True)
    p_an.add_argument("--reader-tag", required=True)
    p_an.add_argument("--both-pass-audit-sample", type=int, default=20)
    p_an.add_argument("--allow-partial", action="store_true")
    p_an.add_argument("--check", action="store_true")

    args = parser.parse_args()
    if args.command == "build":
        cmd_build(args)
    elif args.command == "run-updaters":
        cmd_run_updaters(args)
    elif args.command == "run-readers":
        cmd_run_readers(args)
    elif args.command == "qualify-reader":
        if not args.check and not args.model:
            parser.error("qualify-reader requires --model unless --check is passed.")
        cmd_qualify_reader(args)
    elif args.command == "analyze":
        cmd_analyze(args)


if __name__ == "__main__":
    main()
