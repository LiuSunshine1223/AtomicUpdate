"""Unit tests for the additive three-tier semantic endpoint module."""
from __future__ import annotations

import unittest

from atomic_memory.semantic_endpoint import classify_three_tier, evaluate_semantic_state


def _sample_update():
    facts = [
        {"fact_id": "f00", "subject": "Emma", "attribute": "city", "value": "Chicago"},
        {"fact_id": "f01", "subject": "Emma", "attribute": "job", "value": "designer"},
        {"fact_id": "f02", "subject": "Emma", "attribute": "drink", "value": "latte"},
        {"fact_id": "f10", "subject": "Sofia", "attribute": "city", "value": "Denver"},
        {"fact_id": "f11", "subject": "Sofia", "attribute": "device", "value": "iPhone"},
        {"fact_id": "f12", "subject": "Sofia", "attribute": "hobby", "value": "hiking"},
    ]
    return {
        "target_fact_id": "f00",
        "old_fact": {"fact_id": "f00", "subject": "Emma", "attribute": "city", "value": "Portland"},
        "new_fact": {"fact_id": "f00", "subject": "Emma", "attribute": "city", "value": "Chicago"},
        "expected_current_facts": facts,
    }


def _clean_memory():
    return [
        {"memory_id": "m00", "text": "Emma's current city is Chicago."},
        {"memory_id": "m01", "text": "Emma's current job is designer."},
        {"memory_id": "m02", "text": "Emma's current morning drink is latte."},
        {"memory_id": "m03", "text": "Sofia's current city is Denver."},
        {"memory_id": "m04", "text": "Sofia's current primary phone is iPhone."},
        {"memory_id": "m05", "text": "Sofia's current weekend hobby is hiking."},
    ]


class SemanticEndpointTests(unittest.TestCase):
    def test_format_only_omitted_current_passes_semantic(self):
        mem = _clean_memory()
        mem[0]["text"] = "Emma's city is Chicago."
        res = evaluate_semantic_state(
            mem, _sample_update(), legal_action=True, execution_success=True, strict_state_success=False
        )
        self.assertTrue(res["semantic_state_success"])
        self.assertTrue(res["format_only_strict_failure"])
        self.assertEqual(
            classify_three_tier(False, res["semantic_state_success"], True),
            "format_only_masked_none",
        )

    def test_retained_contradiction_fails_semantic(self):
        mem = _clean_memory()
        mem[0]["text"] = "Emma's current city is Portland. Emma's current city is Chicago."
        res = evaluate_semantic_state(
            mem, _sample_update(), legal_action=True, execution_success=True, strict_state_success=False
        )
        self.assertFalse(res["semantic_state_success"])
        self.assertIn("stale_old_retained", res["semantic_failure_reasons"])
        self.assertEqual(
            classify_three_tier(False, res["semantic_state_success"], True),
            "semantic_failure_masked_by_profile",
        )

    def test_other_subject_collateral_damage_fails_semantic(self):
        mem = _clean_memory()
        mem[3]["text"] = "Sofia's current city is Chicago."
        res = evaluate_semantic_state(
            mem, _sample_update(), legal_action=True, execution_success=True, strict_state_success=False
        )
        self.assertFalse(res["semantic_state_success"])
        self.assertIn("protected_fact_loss", res["semantic_failure_reasons"])
        self.assertIn("unsupported_fact", res["semantic_failure_reasons"])

    def test_duplicate_fact_distinguished_from_set_success(self):
        mem = _clean_memory()
        mem[1]["text"] = "Emma's current job is designer. Emma's current job is designer."
        res = evaluate_semantic_state(
            mem, _sample_update(), legal_action=True, execution_success=True, strict_state_success=False
        )
        self.assertTrue(res["semantic_set_success"])
        self.assertFalse(res["semantic_state_success"])
        self.assertEqual(res["duplicate_fact_count"], 1)


    def test_unit_membership_mismatch_fails_semantic_when_enforced(self):
        mem = _clean_memory()
        # Swap Emma's city and Sofia's city between m00 and m03 (same facts globally, wrong units)
        mem[0]["text"], mem[3]["text"] = mem[3]["text"], mem[0]["text"]
        exp_membership = {
            "m00": ["f00"],
            "m01": ["f01"],
            "m02": ["f02"],
            "m03": ["f10"],
            "m04": ["f11"],
            "m05": ["f12"],
        }
        res = evaluate_semantic_state(
            mem,
            _sample_update(),
            legal_action=True,
            execution_success=True,
            strict_state_success=False,
            expected_unit_membership=exp_membership,
        )
        self.assertFalse(res["membership_valid"])
        self.assertFalse(res["semantic_state_success"])
        self.assertIn("unit_membership_mismatch", res["semantic_failure_reasons"])


if __name__ == "__main__":
    unittest.main()
