#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run Study 2 (formal_g3, 50 cases) updater trajectories in native BF16 via local HF weights.

Strictly additive: writes trajectories to
  outputs/exp6_natural_blocks/formal_g3/revision_probes/quant_control_<model_tag>/trajectories.jsonl
so frozen formal_g3/updaters/ is untouched, and pairs directly with:
  run_round2_probes.py quant-control --model-tag <model_tag> --score-only --reader-tag <reader_tag> [--check]
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "atomic_memory").is_dir())
sys.path.insert(0, str(ROOT))

from atomic_memory import paths
from atomic_memory.core import canonical_json
from atomic_memory.natural_blocks import (
    INTERFACE_REWRITE,
    SYSTEM_PROMPT_PATCH,
    SYSTEM_PROMPT_REWRITE,
    build_updater_user_prompt,
    evaluate_natural_memory_state,
    parse_and_execute_action,
)

FORMAL_G3_DIR = paths.OUTPUT_ROOT / "exp6_natural_blocks" / "formal_g3"
PROBES_DIR = FORMAL_G3_DIR / "revision_probes"


def read_jsonl(path: Path) -> List[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Native BF16 Study 2 quantization control.")
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--hf-model", required=True, help="Local HF model id or snapshot path")
    parser.add_argument("--locator-mode", choices=["free", "oracle_block"], default="free")
    parser.add_argument("--interfaces", default="rewrite,patch")
    parser.add_argument("--groupings", default="g1,g3")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--gpu-max-gib", type=float, default=0.0, help="0.0 loads 100% on cuda:0 with no CPU offload")
    args = parser.parse_args()

    out_dir = PROBES_DIR / ("quant_control_" + str(args.model_tag))
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = out_dir / "trajectories.jsonl"

    cases = read_jsonl(FORMAL_G3_DIR / "cases.jsonl")
    groupings = [x.strip() for x in args.groupings.split(",") if x.strip()]
    interfaces = [x.strip() for x in args.interfaces.split(",") if x.strip()]

    existing = {r["trajectory_id"]: r for r in read_jsonl(traj_path)}
    pending = [
        (c, g, iface)
        for c in cases
        for g in groupings
        for iface in interfaces
        if f"{c['case_id']}__{g}__{iface}" not in existing
    ]
    print(
        f"Native BF16 quant-control {args.model_tag!r} ({args.hf_model}, loc={args.locator_mode}): "
        f"pending={len(pending)}/{len(cases)*len(groupings)*len(interfaces)}",
        flush=True,
    )
    if not pending:
        print("All trajectories already complete.", flush=True)
        return

    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.hf_model, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: Dict[str, Any] = {
        "dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "local_files_only": True,
    }
    if float(args.gpu_max_gib) <= 0.0:
        load_kwargs["device_map"] = {"": 0}
    else:
        load_kwargs["device_map"] = "auto"
        load_kwargs["max_memory"] = {0: f"{args.gpu_max_gib}GiB", "cpu": "40GiB"}

    model = AutoModelForCausalLM.from_pretrained(args.hf_model, **load_kwargs)
    model.eval()
    dm = getattr(model, "hf_device_map", {})
    cpu_layers = [k for k, v in dm.items() if str(v) == "cpu"]
    print(
        f"Loaded {args.hf_model} in BF16 in {time.perf_counter() - t_load:.1f}s | "
        f"cpu_layers={len(cpu_layers)} | vram={torch.cuda.memory_allocated()/1024**3:.2f}GiB",
        flush=True,
    )

    snapshot = {
        "backend": "hf_transformers_local_bf16",
        "hf_model": str(args.hf_model),
        "dtype": "bfloat16",
        "locator_mode": str(args.locator_mode),
        "torch_version": torch.__version__,
        "do_sample": False,
    }

    states: List[Dict[str, Any]] = []
    for c, g, iface in pending:
        mem = [
            {"memory_id": str(u["memory_id"]), "text": str(u["text"])}
            for u in c["representations"][g]
        ]
        states.append(
            {
                "case": c,
                "grouping": g,
                "interface": iface,
                "trajectory_id": f"{c['case_id']}__{g}__{iface}",
                "memory": mem,
                "step_records": [],
            }
        )

    def generate_batch(prompts: List[str]) -> List[str]:
        enc = tokenizer(prompts, return_tensors="pt", padding=True)
        input_ids = enc["input_ids"].to("cuda:0")
        attention_mask = enc["attention_mask"].to("cuda:0")
        in_len = input_ids.shape[1]
        with torch.no_grad():
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=int(args.max_new_tokens),
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                logits_to_keep=1,
            )
        gen_ids = out[:, in_len:]
        return [tokenizer.decode(ids, skip_special_tokens=True).strip() for ids in gen_ids]

    bs = int(args.batch_size)
    t0 = time.perf_counter()
    for step_idx in range(3):
        for start in range(0, len(states), bs):
            batch = states[start : start + bs]
            prompts: List[str] = []
            for st in batch:
                step = st["case"]["steps"][step_idx]
                sys_p = SYSTEM_PROMPT_REWRITE if st["interface"] == INTERFACE_REWRITE else SYSTEM_PROMPT_PATCH
                oracle_mid = (
                    step["gold_memory_id_by_grouping"][st["grouping"]]
                    if args.locator_mode == "oracle_block"
                    else None
                )
                user_p = build_updater_user_prompt(
                    st["memory"],
                    step["evidence_text"],
                    st["interface"],
                    oracle_memory_id=oracle_mid,
                )
                chat = tokenizer.apply_chat_template(
                    [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                prompts.append(chat)

            t_b = time.perf_counter()
            raws = generate_batch(prompts)
            dt = (time.perf_counter() - t_b) / max(1, len(batch))

            for st, raw in zip(batch, raws):
                step = st["case"]["steps"][step_idx]
                mem_before = copy.deepcopy(st["memory"])
                exec_res = parse_and_execute_action(mem_before, raw, st["interface"])
                mem_after = exec_res["final_memory"]
                state_eval = evaluate_natural_memory_state(
                    final_memory=mem_after,
                    case=st["case"],
                    step=step,
                    execution_success=bool(exec_res["execution_success"]),
                )
                chosen_mid = (
                    exec_res["parsed_action"].get("memory_id")
                    if isinstance(exec_res.get("parsed_action"), dict)
                    else None
                )
                gold_mid = step["gold_memory_id_by_grouping"][st["grouping"]]
                st["step_records"].append(
                    {
                        "step_id": step["step_id"],
                        "step_role": step["step_role"],
                        "subject": step["subject"],
                        "attribute": step["attribute"],
                        "old_value": step["old_value"],
                        "new_value": step["new_value"],
                        "gold_memory_id": gold_mid,
                        "chosen_memory_id": chosen_mid,
                        "locator_mode": str(args.locator_mode),
                        "locator_correct": chosen_mid == gold_mid,
                        "raw_response": raw,
                        "legal_action": bool(exec_res["legal_action"]),
                        "execution_success": bool(exec_res["execution_success"]),
                        "error": exec_res["error"],
                        "raw_action_name": exec_res["raw_action_name"],
                        "canonical_action_name": exec_res["canonical_action_name"],
                        "action_name_exact": bool(exec_res["action_name_exact"]),
                        "parsed_action": exec_res["parsed_action"],
                        "executed_memory": mem_after,
                        "state_eval": state_eval,
                        "latency_seconds": round(dt, 4),
                        "usage": {},
                    }
                )
                st["memory"] = mem_after

            done = min(start + bs, len(states))
            if done % 32 == 0 or done == len(states):
                clean_so_far = sum(int(s["step_records"][step_idx]["state_eval"]["state_clean"]) for s in states[:done])
                valid_so_far = sum(int(s["step_records"][step_idx]["legal_action"]) for s in states[:done])
                print(
                    f"  step {step_idx+1}: {done}/{len(states)} | legal={valid_so_far}/{done} | clean={clean_so_far}/{done} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    with traj_path.open("a", encoding="utf-8") as fh:
        for st in states:
            rec = {
                "trajectory_id": st["trajectory_id"],
                "case_id": st["case"]["case_id"],
                "grouping": st["grouping"],
                "interface": st["interface"],
                "locator_mode": str(args.locator_mode),
                "updater_tag": str(args.model_tag),
                "updater_model": str(args.hf_model) + " (bf16)",
                "model_snapshot": snapshot,
                "steps": st["step_records"],
                "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            fh.write(canonical_json(rec) + "\n")
    print(f"Saved {len(states)} BF16 trajectories to {traj_path} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
