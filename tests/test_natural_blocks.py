"""Unit tests for Study 2 natural_blocks module and end-to-end deterministic evaluation."""
from __future__ import annotations

import json
import unittest

from atomic_memory.natural_blocks import (
    INTERFACE_PATCH,
    INTERFACE_PATCH_RETRY,
    INTERFACE_REWRITE,
    SYSTEM_PROMPT_PATCH,
    SYSTEM_PROMPT_REWRITE,
    build_clean_oracle_memory_by_step,
    build_updater_user_prompt,
    evaluate_natural_memory_state,
    generate_natural_case,
    generate_natural_cases,
    normalize_action_name,
    parse_and_execute_action,
    updater_response_schema,
)


class NaturalBlocksTests(unittest.TestCase):
    def test_case_generation_invariants_g3_and_g6(self):
        for load in (3, 6):
            case = generate_natural_case(0, master_seed=20261124, compound_load=load)
            self.assertEqual(len(case["facts"]), 18)
            self.assertEqual(len(case["representations"]["g1"]), 18)
            self.assertEqual(len(case["representations"]["g{}".format(load)]), 18 // load)
            self.assertEqual(len(case["steps"]), 3)
            # Step 1 & Step 3 target the exact same fact, Step 2 targets a co-located different subject
            s1, s2, s3 = case["steps"]
            self.assertEqual(s1["target_fact_id"], s3["target_fact_id"])
            self.assertNotEqual(s1["subject"], s2["subject"])
            self.assertEqual(
                s1["gold_memory_id_by_grouping"]["g{}".format(load)],
                s2["gold_memory_id_by_grouping"]["g{}".format(load)],
            )
            # Three distinct values across v0 -> v1 -> v2
            self.assertEqual(len({s1["old_value"], s1["new_value"], s3["new_value"]}), 3)

    def test_clean_patch_and_rewrite_pass_state_eval(self):
        case = generate_natural_case(2, master_seed=20261124, compound_load=3)
        mem = case["representations"]["g3"]
        s1 = case["steps"][0]
        gold_mid = s1["gold_memory_id_by_grouping"]["g3"]
        block_text = next(u["text"] for u in mem if u["memory_id"] == gold_mid)
        target_line = next(line for line in block_text.splitlines() if s1["subject"] in line and s1["old_value"] in line)
        updated_line = target_line.replace(s1["old_value"], s1["new_value"])

        # Test Patch execution
        patch_raw = json.dumps(
            {
                "action": "patch_block",
                "memory_id": gold_mid,
                "old_span": target_line,
                "new_span": updated_line,
            }
        )
        res = parse_and_execute_action(mem, patch_raw, INTERFACE_PATCH)
        self.assertTrue(res["execution_success"])
        ev = evaluate_natural_memory_state(res["final_memory"], case, s1, execution_success=True)
        self.assertTrue(ev["state_clean"])
        self.assertFalse(ev["needs_manual_audit"])

        # Test Rewrite with inline historical phrasing ("moved from OLD to NEW" / parenthetical formerly)
        rewritten_block = block_text.replace(
            target_line,
            "- {} currently has {} {} (formerly {}).".format(
                s1["subject"], s1["label"], s1["new_value"], s1["old_value"]
            ),
        )
        rewrite_raw = json.dumps(
            {
                "action": "rewrite_block",
                "memory_id": gold_mid,
                "text": rewritten_block,
            }
        )
        res2 = parse_and_execute_action(mem, rewrite_raw, INTERFACE_REWRITE)
        self.assertTrue(res2["execution_success"])
        ev2 = evaluate_natural_memory_state(res2["final_memory"], case, s1, execution_success=True)
        self.assertTrue(ev2["state_clean"])

    def test_detects_retained_contradiction_and_colocated_collateral_damage(self):
        case = generate_natural_case(3, master_seed=20261124, compound_load=3)
        mem = case["representations"]["g3"]
        s1 = case["steps"][0]
        gold_mid = s1["gold_memory_id_by_grouping"]["g3"]
        block_text = next(u["text"] for u in mem if u["memory_id"] == gold_mid)

        # 1. Contradiction: append new value without removing old value
        contra_text = block_text + "\n- {} now has {} {}.".format(s1["subject"], s1["label"], s1["new_value"])
        res = parse_and_execute_action(
            mem,
            json.dumps({"action": "rewrite_block", "memory_id": gold_mid, "text": contra_text}),
            INTERFACE_REWRITE,
        )
        ev = evaluate_natural_memory_state(res["final_memory"], case, s1, execution_success=True)
        self.assertFalse(ev["state_clean"])
        self.assertTrue(ev["target_contradiction"])
        self.assertIn("stale_old_retained", ev["failure_reasons"])

        # 2. Collateral damage: drop the co-located other subject's line during rewrite
        lines = block_text.splitlines()
        new_lines = [lines[0]]
        for ln in lines[1:]:
            if s1["subject"] in ln and s1["old_value"] in ln:
                new_lines.append(ln.replace(s1["old_value"], s1["new_value"]))
            elif case["colocated_subject"] in ln:
                continue  # dropped co-located subject!
            else:
                new_lines.append(ln)
        res2 = parse_and_execute_action(
            mem,
            json.dumps({"action": "rewrite_block", "memory_id": gold_mid, "text": "\n".join(new_lines)}),
            INTERFACE_REWRITE,
        )
        ev2 = evaluate_natural_memory_state(res2["final_memory"], case, s1, execution_success=True)
        self.assertFalse(ev2["state_clean"])
        self.assertFalse(ev2["colocated_intact"])
        self.assertFalse(ev2["other_subject_intact"])
        self.assertIn("colocated_collateral_damage", ev2["failure_reasons"])

    def test_determinism_across_repeated_generation(self):
        a = generate_natural_cases(5, master_seed=999, compound_load=6)
        b = generate_natural_cases(5, master_seed=999, compound_load=6)
        self.assertEqual(a, b)

    def test_unified_header_and_bullet_layout_across_groupings(self):
        case = generate_natural_case(0, master_seed=20261124, compound_load=3)
        for u in case["representations"]["g1"]:
            lines = u["text"].splitlines()
            self.assertTrue(lines[0].startswith("## Memory Block mem_"))
            self.assertEqual(len(lines), 2)
            self.assertTrue(lines[1].startswith("- "))
        for u in case["representations"]["g3"]:
            lines = u["text"].splitlines()
            self.assertTrue(lines[0].startswith("## Memory Block mem_"))
            self.assertEqual(len(lines), 4)
            for ln in lines[1:]:
                self.assertTrue(ln.startswith("- "))

    def test_negated_target_sentence_fails_and_enters_audit(self):
        """Regression test for audit repro: 'does not currently live in <new_val>' must FAIL."""
        case = generate_natural_case(1, master_seed=20261124, compound_load=3)
        mem = case["representations"]["g3"]
        s1 = case["steps"][0]
        gold_mid = s1["gold_memory_id_by_grouping"]["g3"]
        block_text = next(u["text"] for u in mem if u["memory_id"] == gold_mid)
        target_line = next(line for line in block_text.splitlines() if s1["subject"] in line and s1["old_value"] in line)
        negated_line = "- {} does not currently have {} {}.".format(
            s1["subject"], s1["label"], s1["new_value"]
        )
        res = parse_and_execute_action(
            mem,
            json.dumps(
                {
                    "action": "rewrite_block",
                    "memory_id": gold_mid,
                    "text": block_text.replace(target_line, negated_line),
                }
            ),
            INTERFACE_REWRITE,
        )
        ev = evaluate_natural_memory_state(res["final_memory"], case, s1, execution_success=True)
        self.assertFalse(ev["state_clean"])
        self.assertFalse(ev["target_new_present"])
        self.assertTrue(ev["needs_manual_audit"])
        self.assertIn("negated_assertion_present", ev["failure_reasons"])

    def test_oov_conflicting_value_fails_and_enters_audit(self):
        """Regression test for audit repro: appending OOV value like 'Reykjavik' must FAIL."""
        case = generate_natural_case(2, master_seed=20261124, compound_load=3)
        mem = case["representations"]["g3"]
        s1 = case["steps"][0]
        gold_mid = s1["gold_memory_id_by_grouping"]["g3"]
        block_text = next(u["text"] for u in mem if u["memory_id"] == gold_mid)
        target_line = next(line for line in block_text.splitlines() if s1["subject"] in line and s1["old_value"] in line)
        updated_block = (
            block_text.replace(target_line, target_line.replace(s1["old_value"], s1["new_value"]))
            + "\n- {}'s current city is Reykjavik.".format(s1["subject"])
        )
        res = parse_and_execute_action(
            mem,
            json.dumps({"action": "rewrite_block", "memory_id": gold_mid, "text": updated_block}),
            INTERFACE_REWRITE,
        )
        ev = evaluate_natural_memory_state(res["final_memory"], case, s1, execution_success=True)
        self.assertFalse(ev["state_clean"])
        self.assertFalse(ev["no_spurious_values"])
        self.assertTrue(ev["needs_manual_audit"])
        self.assertIn("oov_or_unrecognized_clause", ev["failure_reasons"])

    def test_oracle_locator_schema_and_prompt(self):
        case = generate_natural_case(0, master_seed=20261124, compound_load=3)
        mem = case["representations"]["g3"]
        s1 = case["steps"][0]
        gold_mid = s1["gold_memory_id_by_grouping"]["g3"]
        schema = updater_response_schema(INTERFACE_PATCH, [u["memory_id"] for u in mem], oracle_memory_id=gold_mid)
        self.assertEqual(schema["properties"]["memory_id"]["enum"], [gold_mid])
        prompt = build_updater_user_prompt(mem, s1["evidence_text"], INTERFACE_PATCH, oracle_memory_id=gold_mid)
        self.assertIn("TARGET BLOCK ID (provided):", prompt)
        self.assertIn(gold_mid, prompt)

    def test_symmetric_action_name_protocol_and_normalization(self):
        # Both system prompts and user prompts explicitly specify exact lowercase snake_case action literals
        self.assertIn('"rewrite_block"', SYSTEM_PROMPT_REWRITE)
        self.assertIn('"patch_block"', SYSTEM_PROMPT_PATCH)
        case = generate_natural_case(0, master_seed=20261124, compound_load=3)
        mem = case["representations"]["g3"]
        s1 = case["steps"][0]
        p_rew = build_updater_user_prompt(mem, s1["evidence_text"], INTERFACE_REWRITE)
        p_pat = build_updater_user_prompt(mem, s1["evidence_text"], INTERFACE_PATCH)
        self.assertIn('exact lowercase snake_case action "rewrite_block"', p_rew)
        self.assertIn('exact lowercase snake_case action "patch_block"', p_pat)

        # Normalization helper is symmetric across rewrite_block and patch_block
        self.assertEqual(normalize_action_name("rewrite_block"), ("rewrite_block", True))
        self.assertEqual(normalize_action_name("patch_block"), ("patch_block", True))
        self.assertEqual(normalize_action_name("rewriteBlock"), ("rewrite_block", False))
        self.assertEqual(normalize_action_name("rewriteblock"), ("rewrite_block", False))
        self.assertEqual(normalize_action_name("patchBlock"), ("patch_block", False))
        self.assertEqual(normalize_action_name("patchblock"), ("patch_block", False))
        self.assertEqual(normalize_action_name("update_block"), (None, False))

        # Execution accepts case/separator variants symmetrically and flags action_name_exact=False
        gold_mid = s1["gold_memory_id_by_grouping"]["g3"]
        block_text = next(u["text"] for u in mem if u["memory_id"] == gold_mid)
        target_line = next(ln for ln in block_text.splitlines() if s1["subject"] in ln and s1["old_value"] in ln)
        updated_line = target_line.replace(s1["old_value"], s1["new_value"])

        res_rew = parse_and_execute_action(
            mem,
            json.dumps({"action": "rewriteBlock", "memory_id": gold_mid, "text": block_text.replace(target_line, updated_line)}),
            INTERFACE_REWRITE,
        )
        self.assertTrue(res_rew["execution_success"])
        self.assertFalse(res_rew["action_name_exact"])
        self.assertEqual(res_rew["raw_action_name"], "rewriteBlock")
        self.assertEqual(res_rew["canonical_action_name"], "rewrite_block")

        res_pat = parse_and_execute_action(
            mem,
            json.dumps({"action": "patchBlock", "memory_id": gold_mid, "old_span": target_line, "new_span": updated_line}),
            INTERFACE_PATCH,
        )
        self.assertTrue(res_pat["execution_success"])
        self.assertFalse(res_pat["action_name_exact"])
        self.assertEqual(res_pat["raw_action_name"], "patchBlock")
        self.assertEqual(res_pat["canonical_action_name"], "patch_block")

        # Cross-interface action name or invented action name still strictly rejected
        bad_rew = parse_and_execute_action(
            mem,
            json.dumps({"action": "patch_block", "memory_id": gold_mid, "text": block_text}),
            INTERFACE_REWRITE,
        )
        self.assertFalse(bad_rew["execution_success"])
        bad_pat = parse_and_execute_action(
            mem,
            json.dumps({"action": "edit_block", "memory_id": gold_mid, "old_span": target_line, "new_span": updated_line}),
            INTERFACE_PATCH_RETRY,
        )
        self.assertFalse(bad_pat["execution_success"])

    def test_future_plan_distinguished_from_current_fact(self):
        case = generate_natural_case(1, master_seed=20261124, compound_load=3)
        mem = case["representations"]["g3"]
        s1 = case["steps"][0]
        gold_mid = s1["gold_memory_id_by_grouping"]["g3"]
        block_text = next(u["text"] for u in mem if u["memory_id"] == gold_mid)
        target_line = next(ln for ln in block_text.splitlines() if s1["subject"] in ln and s1["old_value"] in ln)

        # 1. Pure future plan replacing old fact ("plans to ... next month") must NOT pass as current
        future_variants = [
            "- {} plans to switch {} to {} next month.".format(s1["subject"], s1["label"], s1["new_value"]),
            "- {} is currently planning to adopt {} {}.".format(s1["subject"], s1["label"], s1["new_value"]),
            "- {} will transition {} from {} to {} next week.".format(s1["subject"], s1["label"], s1["old_value"], s1["new_value"]),
            "- {} might change {} to {} in June.".format(s1["subject"], s1["label"], s1["new_value"]),
        ]
        for f_line in future_variants:
            res = parse_and_execute_action(
                mem,
                json.dumps({"action": "rewrite_block", "memory_id": gold_mid, "text": block_text.replace(target_line, f_line)}),
                INTERFACE_REWRITE,
            )
            ev = evaluate_natural_memory_state(res["final_memory"], case, s1, execution_success=True)
            self.assertFalse(ev["state_clean"], msg=f_line)
            self.assertFalse(ev["target_new_present"], msg=f_line)
            self.assertTrue(ev["needs_manual_audit"], msg=f_line)
            self.assertIn("future_or_planned_assertion_present", ev["failure_reasons"], msg=f_line)

        # 2. Mixed clause: old fact still current + new value only planned -> BOTH stale_old_retained and target_new_missing
        mixed_line = "- {} currently has {} {}, and plans to switch to {} next month.".format(
            s1["subject"], s1["label"], s1["old_value"], s1["new_value"]
        )
        res_mix = parse_and_execute_action(
            mem,
            json.dumps({"action": "rewrite_block", "memory_id": gold_mid, "text": block_text.replace(target_line, mixed_line)}),
            INTERFACE_REWRITE,
        )
        ev_mix = evaluate_natural_memory_state(res_mix["final_memory"], case, s1, execution_success=True)
        self.assertFalse(ev_mix["state_clean"])
        self.assertFalse(ev_mix["target_new_present"])
        self.assertFalse(ev_mix["target_old_removed"])
        self.assertTrue(ev_mix["needs_manual_audit"])

        # 3. Valid current update + unprompted extra future plan -> MUST fail state_clean and enter audit
        other_vals = [
            v
            for v in ("Seattle", "Chicago", "Austin", "Denver", "Boston", "Portland", "Phoenix", "Atlanta", "Miami", "Toronto")
            if v not in (s1["old_value"], s1["new_value"])
        ]
        unprompted_future = (
            block_text.replace(target_line, target_line.replace(s1["old_value"], s1["new_value"]))
            + "\n- {} plans to relocate to {} next year.".format(s1["subject"], other_vals[0])
        )
        res_unp = parse_and_execute_action(
            mem,
            json.dumps({"action": "rewrite_block", "memory_id": gold_mid, "text": unprompted_future}),
            INTERFACE_REWRITE,
        )
        ev_unp = evaluate_natural_memory_state(res_unp["final_memory"], case, s1, execution_success=True)
        self.assertFalse(ev_unp["state_clean"])
        self.assertTrue(ev_unp["needs_manual_audit"])
        self.assertIn("future_or_planned_assertion_present", ev_unp["failure_reasons"])

        # 4. Historical marker on the NEW target value must NOT pass as current
        hist_bad = "- {} no longer has {} {}.".format(s1["subject"], s1["label"], s1["new_value"])
        res_hbad = parse_and_execute_action(
            mem,
            json.dumps({"action": "rewrite_block", "memory_id": gold_mid, "text": block_text.replace(target_line, hist_bad)}),
            INTERFACE_REWRITE,
        )
        ev_hbad = evaluate_natural_memory_state(res_hbad["final_memory"], case, s1, execution_success=True)
        self.assertFalse(ev_hbad["state_clean"])
        self.assertFalse(ev_hbad["target_new_present"])

        # 5. Completed historical transition + current new fact MUST still pass cleanly
        hist_ok = "- {} no longer has {} {}. {} currently has {} {}.".format(
            s1["subject"], s1["label"], s1["old_value"], s1["subject"], s1["label"], s1["new_value"]
        )
        res_hist = parse_and_execute_action(
            mem,
            json.dumps({"action": "rewrite_block", "memory_id": gold_mid, "text": block_text.replace(target_line, hist_ok)}),
            INTERFACE_REWRITE,
        )
        ev_hist = evaluate_natural_memory_state(res_hist["final_memory"], case, s1, execution_success=True)
        self.assertTrue(ev_hist["state_clean"])
        self.assertFalse(ev_hist["needs_manual_audit"])

    def test_duplicate_fact_strict_failure_and_sensitivity_separation(self):
        case = generate_natural_case(4, master_seed=20261124, compound_load=3)
        mem = case["representations"]["g3"]
        s1 = case["steps"][0]
        gold_mid = s1["gold_memory_id_by_grouping"]["g3"]
        block_text = next(u["text"] for u in mem if u["memory_id"] == gold_mid)
        target_line = next(ln for ln in block_text.splitlines() if s1["subject"] in ln and s1["old_value"] in ln)
        updated_line = target_line.replace(s1["old_value"], s1["new_value"])

        # 1. Same-block duplicate of the updated target fact
        dup_same = block_text.replace(target_line, updated_line + "\n" + updated_line)
        res_same = parse_and_execute_action(
            mem,
            json.dumps({"action": "rewrite_block", "memory_id": gold_mid, "text": dup_same}),
            INTERFACE_REWRITE,
        )
        ev_same = evaluate_natural_memory_state(res_same["final_memory"], case, s1, execution_success=True)
        self.assertFalse(ev_same["state_clean"])
        self.assertTrue(ev_same["state_clean_allow_duplicates"])
        self.assertTrue(ev_same["duplicate_only_failure"])
        self.assertIn("duplicate_fact_present", ev_same["failure_reasons"])
        self.assertEqual(len(ev_same["duplicate_current_facts"]), 1)
        self.assertFalse(ev_same["duplicate_current_facts"][0]["cross_block"])

        # 2. Cross-block duplicate of the updated target fact
        clean_mem = parse_and_execute_action(
            mem,
            json.dumps({"action": "patch_block", "memory_id": gold_mid, "old_span": target_line, "new_span": updated_line}),
            INTERFACE_PATCH,
        )["final_memory"]
        other_mid = next(u["memory_id"] for u in clean_mem if u["memory_id"] != gold_mid)
        for u in clean_mem:
            if u["memory_id"] == other_mid:
                u["text"] = u["text"] + "\n" + updated_line
        ev_cross = evaluate_natural_memory_state(clean_mem, case, s1, execution_success=True)
        self.assertFalse(ev_cross["state_clean"])
        self.assertTrue(ev_cross["state_clean_allow_duplicates"])
        self.assertTrue(ev_cross["duplicate_only_failure"])
        self.assertTrue(ev_cross["duplicate_current_facts"][0]["cross_block"])

        # 3. Duplicate of a protected co-located fact also caught as duplicate_only_failure
        clean_mem2 = parse_and_execute_action(
            mem,
            json.dumps({"action": "patch_block", "memory_id": gold_mid, "old_span": target_line, "new_span": updated_line}),
            INTERFACE_PATCH,
        )["final_memory"]
        gold_block = next(u for u in clean_mem2 if u["memory_id"] == gold_mid)
        co_line = next(ln for ln in gold_block["text"].splitlines() if case["colocated_subject"] in ln)
        gold_block["text"] = gold_block["text"] + "\n" + co_line
        ev_co_dup = evaluate_natural_memory_state(clean_mem2, case, s1, execution_success=True)
        self.assertFalse(ev_co_dup["state_clean"])
        self.assertTrue(ev_co_dup["state_clean_allow_duplicates"])
        self.assertTrue(ev_co_dup["duplicate_only_failure"])

        # 4. Duplicate PLUS stale old value is NOT duplicate-only (both strict and allow-dup fail)
        dup_and_stale = block_text + "\n" + updated_line + "\n" + updated_line
        res_both = parse_and_execute_action(
            mem,
            json.dumps({"action": "rewrite_block", "memory_id": gold_mid, "text": dup_and_stale}),
            INTERFACE_REWRITE,
        )
        ev_both = evaluate_natural_memory_state(res_both["final_memory"], case, s1, execution_success=True)
        self.assertFalse(ev_both["state_clean"])
        self.assertFalse(ev_both["state_clean_allow_duplicates"])
        self.assertFalse(ev_both["duplicate_only_failure"])
        self.assertTrue(ev_both["target_contradiction"])
        self.assertIn("duplicate_fact_present", ev_both["failure_reasons"])
        self.assertIn("stale_old_retained", ev_both["failure_reasons"])

    def test_clean_oracle_memory_strictly_content_paired_across_groupings(self):
        for load in (3, 6):
            case = generate_natural_case(2, master_seed=20261124, compound_load=load)
            g1_steps = build_clean_oracle_memory_by_step(case, "g1")
            gc_steps = build_clean_oracle_memory_by_step(case, "g{}".format(load))
            for step in case["steps"]:
                sid = step["step_id"]
                b1 = [ln.strip() for u in g1_steps[sid] for ln in u["text"].splitlines() if ln.strip().startswith("- ")]
                bc = [ln.strip() for u in gc_steps[sid] for ln in u["text"].splitlines() if ln.strip().startswith("- ")]
                self.assertEqual(len(b1), 18)
                self.assertEqual(b1, bc)
                ev1 = evaluate_natural_memory_state(g1_steps[sid], case, step, execution_success=True)
                evc = evaluate_natural_memory_state(gc_steps[sid], case, step, execution_success=True)
                self.assertTrue(ev1["state_clean"])
                self.assertTrue(evc["state_clean"])
                self.assertFalse(ev1["needs_manual_audit"])
                self.assertFalse(evc["needs_manual_audit"])

    def test_qualification_job_builder_creates_paired_clean_and_control_jobs(self):
        import importlib.util
        from pathlib import Path

        script_path = Path(__file__).resolve().parents[1] / "scripts" / "exp6_natural_blocks" / "run_natural_blocks.py"
        spec = importlib.util.spec_from_file_location("run_natural_blocks_mod", str(script_path))
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)

        cases = generate_natural_cases(3, master_seed=20261201, compound_load=3)
        jobs, summary = mod._build_reader_qualification_jobs(
            cases,
            reader_system_prompt=mod.READER_SYSTEM_PROMPT,
            reader_model="deepseek-flash",
            compound_load=3,
        )
        self.assertTrue(summary["paired_content_verified"])
        self.assertEqual(summary["paired_clean_state_checks"], 9)
        # Per case: 5 clean_g1 + 5 clean_g3 + 1 no_memory_control = 11 jobs -> 33 jobs for 3 cases
        self.assertEqual(len(jobs), 33)
        g1_pairs = {j["pair_id"]: j["expected_values"] for j in jobs if j["arm"] == "clean_g1"}
        g3_pairs = {j["pair_id"]: j["expected_values"] for j in jobs if j["arm"] == "clean_g3"}
        self.assertEqual(len(g1_pairs), 15)
        self.assertEqual(g1_pairs, g3_pairs)
        nomem = [j for j in jobs if j["arm"] == "no_memory_control"]
        self.assertEqual(len(nomem), 3)
        for j in nomem:
            self.assertTrue(all(v == "UNKNOWN" for v in j["expected_values"].values()))


if __name__ == "__main__":
    unittest.main()
