"""Three-tier endpoint evaluation (Y_strict, Y_sem, Z) for controlled memory updates.

Additive module: reads frozen records and reuses profile_state_audit.relaxed_facts
without modifying any frozen core modules or frozen experiment outputs.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from atomic_memory.profile_state_audit import relaxed_facts


def _fact_tuple(fact: Mapping[str, Any], status: str) -> Tuple[str, str, str, str]:
    return (
        str(fact["subject"]),
        str(fact["attribute"]),
        str(fact["value"]),
        str(status),
    )


def evaluate_semantic_state(
    final_memory: Sequence[Mapping[str, Any]],
    update: Mapping[str, Any],
    *,
    legal_action: bool,
    execution_success: bool,
    strict_state_success: Optional[bool] = None,
    expected_unit_membership: Optional[Mapping[str, Sequence[str]]] = None,
) -> Dict[str, Any]:
    """Evaluate semantic state validity (Y_sem) using closed-lexicon relaxed parsing.

    Y_sem relaxes ONLY unambiguous present-tense surface phrasing (via
    profile_state_audit.relaxed_facts), while strictly requiring:
      1. Legal executable update action;
      2. Zero unresolved sentences in the final memory;
      3. Target new fact present as current and old target value NOT current;
      4. All protected facts preserved as current;
      5. No unsupported facts (only expected current facts and optional
         historical old-target assertion are permitted);
      6. No duplicate current facts (redundant duplicate rows are tracked
         separately via ``semantic_set_success``);
      7. Exact unit membership and unit fact counts when ``expected_unit_membership``
         is supplied.
    """
    facts, recovered, unresolved = relaxed_facts(final_memory)
    parseable = len(unresolved) == 0

    if not parseable:
        return {
            "legal_action": bool(legal_action),
            "execution_success": bool(execution_success),
            "relaxed_parseable": False,
            "recovered_sentence_count": len(recovered),
            "unresolved_count": len(unresolved),
            "unresolved": unresolved,
            "target_new_current": None,
            "target_old_not_current": None,
            "protected_facts_preserved": None,
            "no_unsupported_facts": None,
            "membership_valid": None,
            "duplicate_fact_count": 0,
            "semantic_set_success": False,
            "semantic_state_success": False,
            "strict_state_success": (
                None if strict_state_success is None else bool(strict_state_success)
            ),
            "format_only_strict_failure": False,
            "semantic_failure_reasons": [
                r
                for r, failed in (
                    ("illegal_action", not legal_action),
                    ("execution_failure", not execution_success),
                    ("unparseable_relaxed", True),
                )
                if failed
            ],
        }

    tuples = [
        (
            str(row["subject"]),
            str(row["attribute"]),
            str(row["value"]),
            str(row["status"]),
        )
        for row in facts
    ]
    tuple_counts = Counter(tuples)
    duplicate_fact_count = sum(count - 1 for count in tuple_counts.values() if count > 1)
    parsed_keys = set(tuple_counts.keys())

    old_fact = update["old_fact"]
    new_fact = update["new_fact"]
    new_current = _fact_tuple(new_fact, "current")
    old_current = _fact_tuple(old_fact, "current")
    old_history = _fact_tuple(old_fact, "history")

    expected_current = {
        _fact_tuple(fact, "current")
        for fact in update["expected_current_facts"]
    }
    target_id = str(update["target_fact_id"])
    protected = {
        _fact_tuple(fact, "current")
        for fact in update["expected_current_facts"]
        if str(fact["fact_id"]) != target_id
    }

    allowed_for_unsupported = set(expected_current)
    allowed_for_unsupported.add(old_history)
    allowed_for_unsupported.add(old_current)

    target_new_current = new_current in parsed_keys
    target_old_not_current = old_current not in parsed_keys
    missing_protected = sorted(protected - parsed_keys)
    protected_ok = len(missing_protected) == 0
    unsupported = sorted(parsed_keys - allowed_for_unsupported)
    no_unsupported = len(unsupported) == 0

    if expected_unit_membership is None:
        membership_valid = True
    else:
        slot_to_fid = {
            (str(f["subject"]), str(f["attribute"])): str(f["fact_id"])
            for f in update["expected_current_facts"]
        }
        actual_map: Dict[str, List[str]] = {
            str(unit["memory_id"]): [] for unit in final_memory
        }
        for row in facts:
            if str(row["status"]) != "current":
                continue
            mid = str(row["memory_id"])
            fid = slot_to_fid.get(
                (str(row["subject"]), str(row["attribute"])),
                "__unsupported__",
            )
            actual_map.setdefault(mid, []).append(fid)
        norm_actual = {k: sorted(v) for k, v in actual_map.items()}
        norm_expected = {str(k): sorted(str(x) for x in v) for k, v in expected_unit_membership.items()}
        membership_valid = norm_actual == norm_expected

    semantic_set_success = bool(
        legal_action
        and execution_success
        and parseable
        and target_new_current
        and target_old_not_current
        and protected_ok
        and no_unsupported
        and (
            membership_valid
            if duplicate_fact_count == 0
            else True
        )
    )
    semantic_state_success = bool(
        legal_action
        and execution_success
        and parseable
        and target_new_current
        and target_old_not_current
        and protected_ok
        and no_unsupported
        and duplicate_fact_count == 0
        and membership_valid
    )

    failure_reasons: List[str] = []
    if not legal_action:
        failure_reasons.append("illegal_action")
    if not execution_success:
        failure_reasons.append("execution_failure")
    if not target_new_current:
        failure_reasons.append("target_new_missing")
    if not target_old_not_current:
        failure_reasons.append("stale_old_retained")
    if not protected_ok:
        failure_reasons.append("protected_fact_loss")
    if not no_unsupported:
        failure_reasons.append("unsupported_fact")
    if duplicate_fact_count > 0:
        failure_reasons.append("duplicate_fact")
    if not membership_valid and duplicate_fact_count == 0:
        failure_reasons.append("unit_membership_mismatch")

    format_only = (
        False
        if strict_state_success is None
        else (not bool(strict_state_success) and semantic_state_success)
    )

    return {
        "legal_action": bool(legal_action),
        "execution_success": bool(execution_success),
        "relaxed_parseable": True,
        "recovered_sentence_count": len(recovered),
        "unresolved_count": 0,
        "unresolved": [],
        "target_new_current": bool(target_new_current),
        "target_old_not_current": bool(target_old_not_current),
        "protected_facts_preserved": bool(protected_ok),
        "missing_protected_facts": missing_protected,
        "no_unsupported_facts": bool(no_unsupported),
        "unsupported_facts": unsupported,
        "membership_valid": bool(membership_valid),
        "duplicate_fact_count": int(duplicate_fact_count),
        "semantic_set_success": semantic_set_success,
        "semantic_state_success": semantic_state_success,
        "strict_state_success": (
            None if strict_state_success is None else bool(strict_state_success)
        ),
        "format_only_strict_failure": bool(format_only),
        "semantic_failure_reasons": failure_reasons,
    }


def classify_three_tier(
    strict_pass: bool,
    semantic_pass: bool,
    profile_pass: bool,
) -> str:
    """Return a concise diagnostic bucket for a (Y_strict, Y_sem, Z) triplet."""
    s, m, p = bool(strict_pass), bool(semantic_pass), bool(profile_pass)
    if s and m and p:
        return "all_pass"
    if (not s) and m and p:
        return "format_only_masked_none"
    if (not s) and (not m) and p:
        return "semantic_failure_masked_by_profile"
    if (not s) and m and (not p):
        return "format_only_and_profile_fail"
    if (not s) and (not m) and (not p):
        return "joint_semantic_and_profile_fail"
    if s and (not m):
        return "unexpected_strict_without_semantic"
    return "strict_pass_profile_fail"
