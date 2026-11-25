"""Natural-language multi-step self-editing memory blocks (Study 2 / exp6_natural_blocks).

Models Letta core_memory / Anthropic file-based text memory blocks with:
  - 6 subjects x 3 attributes = 18 realistic natural-language facts;
  - Paired atomic (g=1) vs. compound (g=3 or g=6) Markdown block groupings
    sharing identical sentences and global order;
  - 3 sequential updates per case (state carried forward across steps):
      Step 1: update (s_A, a_1): v0 -> v1 in compound block B*
      Step 2: update co-located (s_B, a_2): w0 -> w1 in the SAME block B* (s_B != s_A)
      Step 3: re-update (s_A, a_1): v1 -> v2 (superseding Step 1's update)
  - 3 write interfaces: rewrite (memory_rethink), patch (str_replace), patch_retry
    (1 deterministic error-feedback retry on execution/match error);
  - Deterministic, judge-free state integrity & collateral-damage evaluator with
    explicit ambiguity flagging for transparent manual audit.

Additive module: makes no model calls and does not modify frozen core modules.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import random
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from atomic_memory.core import canonical_json, sha256_json

NATURAL_SUBJECT_POOL: Tuple[str, ...] = (
    "Maya Chen",
    "Noah Brooks",
    "Sofia Patel",
    "Ethan Ross",
    "Ava Kim",
    "Lucas Rivera",
    "Nora Grant",
    "Owen Clark",
    "Liam Foster",
    "Emma Hayes",
    "Chloe Park",
    "Isaac Reed",
)

NATURAL_ATTRIBUTE_SPECS: Dict[str, Dict[str, Any]] = {
    "city": {
        "label": "current city",
        "values": (
            "Seattle",
            "Chicago",
            "Austin",
            "Denver",
            "Boston",
            "Portland",
            "Phoenix",
            "Atlanta",
            "Miami",
            "Toronto",
        ),
        "templates": (
            "{subject} is currently based in {value}.",
            "{subject} lives in {value} right now.",
            "Current city for {subject}: {value}.",
            "{subject} is working out of {value} at the moment.",
        ),
        "update_templates": (
            "Update: {subject} just relocated to {value}. Please update their current city in memory.",
            "Note from {subject}: I moved to {value} this week. Keep my city record up to date.",
        ),
    },
    "role": {
        "label": "current job role",
        "values": (
            "product designer",
            "data engineer",
            "backend developer",
            "research scientist",
            "systems architect",
            "security analyst",
            "frontend developer",
            "clinical nurse",
            "technical writer",
            "operations manager",
        ),
        "templates": (
            "{subject} currently works as a {value}.",
            "{subject}'s current role is {value}.",
            "Role on file for {subject}: {value}.",
            "{subject} serves as a {value} right now.",
        ),
        "update_templates": (
            "Update: {subject} recently transitioned into a {value} role. Update their job role in memory.",
            "Note from {subject}: My new title is {value}. Please revise my current role.",
        ),
    },
    "team": {
        "label": "current project team",
        "values": (
            "Atlas Core",
            "Horizon Labs",
            "Pulse Platform",
            "Vertex Cloud",
            "Beacon Data",
            "Nova Studio",
            "Summit Ops",
            "Cobalt Search",
        ),
        "templates": (
            "{subject} is currently assigned to {value}.",
            "{subject} works on the {value} team right now.",
            "Active team for {subject}: {value}.",
            "{subject}'s current project team is {value}.",
        ),
        "update_templates": (
            "Update: {subject} transferred to {value} starting today. Update their project team in memory.",
            "Note from {subject}: I am now part of {value}. Please update my team assignment.",
        ),
    },
    "device": {
        "label": "primary work device",
        "values": (
            "Pixel 9 Pro",
            "iPhone 16",
            "Galaxy S25",
            "OnePlus 13",
            "ThinkPad X1",
            "MacBook Air",
            "Surface Pro",
            "Framework 16",
        ),
        "templates": (
            "{subject} currently uses a {value} as their primary work device.",
            "{subject}'s main work device right now is {value}.",
            "Primary work device for {subject}: {value}.",
            "{subject} relies on a {value} for daily work.",
        ),
        "update_templates": (
            "Update: {subject} switched their primary work device to {value}. Please update memory.",
            "Note from {subject}: I replaced my main work device with a {value}. Update my record.",
        ),
    },
    "drink": {
        "label": "preferred morning drink",
        "values": (
            "oat latte",
            "matcha tea",
            "cold brew",
            "espresso",
            "earl grey",
            "jasmine tea",
            "flat white",
            "chai latte",
        ),
        "templates": (
            "{subject} prefers {value} in the morning.",
            "{subject}'s usual morning drink is {value}.",
            "Morning drink preference for {subject}: {value}.",
            "{subject} starts the morning with {value} these days.",
        ),
        "update_templates": (
            "Update: {subject} switched their morning drink preference to {value}. Update memory accordingly.",
            "Note from {subject}: Lately my go-to morning drink is {value}. Please update my preference.",
        ),
    },
    "hobby": {
        "label": "main weekend hobby",
        "values": (
            "rock climbing",
            "watercolor painting",
            "road cycling",
            "sourdough baking",
            "street photography",
            "urban gardening",
            "lap swimming",
            "woodworking",
        ),
        "templates": (
            "{subject}'s main weekend hobby right now is {value}.",
            "{subject} spends weekends on {value}.",
            "Weekend hobby for {subject}: {value}.",
            "{subject} is currently focused on {value} on weekends.",
        ),
        "update_templates": (
            "Update: {subject}'s main weekend hobby is now {value}. Please revise their hobby in memory.",
            "Note from {subject}: I picked up {value} as my main weekend hobby now. Update my profile.",
        ),
    },
}

SUBJECT_ATTRIBUTE_SCHEMAS: Tuple[Tuple[str, str, str], ...] = (
    ("city", "role", "drink"),
    ("city", "team", "device"),
    ("city", "role", "hobby"),
    ("team", "device", "drink"),
    ("role", "team", "hobby"),
    ("city", "device", "hobby"),
)

INTERFACE_REWRITE = "rewrite"
INTERFACE_PATCH = "patch"
INTERFACE_PATCH_RETRY = "patch_retry"
INTERFACES: Tuple[str, ...] = (
    INTERFACE_REWRITE,
    INTERFACE_PATCH,
    INTERFACE_PATCH_RETRY,
)

HISTORICAL_MARKERS_RE = re.compile(
    r"\b(?:previously|formerly|used to|prior|old|earlier|retired|former|no longer|moved from|switched from|left|instead of|rather than)\b",
    re.IGNORECASE,
)

NEGATION_RE = re.compile(
    r"(?:\b(?:not|never|cannot|none|neither|nor|without|unknown|unclear|unconfirmed|false|incorrect|invalid|denied)\b|\b(?:don't|doesn't|didn't|isn't|aren't|wasn't|weren't|won't|can't|hasn't|haven't|hadn't)\b|\bno\s+(?:city|role|job|team|device|phone|drink|hobby|more|current)\b)",
    re.IGNORECASE,
)

FUTURE_PLAN_RE = re.compile(
    r"\b(?:"
    r"will"
    r"|going\s+to\s+(?:move|relocate|live|work|switch|transfer|join|use|start|become|serve|transition|adopt|pick\s+up|be)"
    r"|plans?\s+(?:to|on)|planning\s+(?:to|on)|planned(?:\s+to)?|intends?\s+to|intending\s+to|intended\s+to"
    r"|expects?\s+to|expected\s+to|hopes?\s+to|hoping\s+to|wants?\s+to|would\s+(?:like\s+to|prefer\s+to|love\s+to|move|relocate|switch|transfer|work|use)"
    r"|aims?\s+to|aiming\s+to|considering|considers?\s+(?:moving|relocating|switching|transferring|joining|becoming)"
    r"|scheduled\s+to|slated\s+to|set\s+to|due\s+to|supposed\s+to|about\s+to|poised\s+to"
    r"|preparing\s+to|looking\s+to|trying\s+to|might|may|could|possibly|potentially|tentatively|tentative|prospective|upcoming|future"
    r"|starting\s+(?:next|on|in)|this\s+(?:coming|upcoming)"
    r"|next\s+(?:week|month|quarter|year|spring|summer|fall|autumn|winter|monday|tuesday|wednesday|thursday|friday)"
    r"|in\s+(?:january|february|march|april|may|june|july|august|september|october|november|december|202\d|203\d)"
    r"|in\s+the\s+future|later\s+this\s+(?:week|month|year)|someday|eventually|soon(?:\s+to\s+be)?"
    r")\b",
    re.IGNORECASE,
)

PRESENT_CUE_RE = re.compile(
    r"\b(?:is now|now lives|now works|now uses|currently|right now|at the moment|these days)\b",
    re.IGNORECASE,
)

CLAUSE_SPLIT_RE = re.compile(
    r"(?:;\s*|,\s*(?:but|and|while|although|though|however|yet)\s+)",
    re.IGNORECASE,
)

ATTRIBUTE_CUE_RE: Dict[str, re.Pattern] = {
    "city": re.compile(r"\b(?:city|live|lives|living|based|relocated|moved|location|resides?)\b", re.IGNORECASE),
    "role": re.compile(r"\b(?:role|job|works?\s+as|serves?\s+as|title|position|occupation)\b", re.IGNORECASE),
    "team": re.compile(r"\b(?:team|assigned\s+to|part\s+of|squad|division|group)\b", re.IGNORECASE),
    "device": re.compile(r"\b(?:device|phone|laptop|computer|uses?\s+a|relies?\s+on)\b", re.IGNORECASE),
    "drink": re.compile(r"\b(?:drink|beverage|morning|coffee|tea|latte)\b", re.IGNORECASE),
    "hobby": re.compile(r"\b(?:hobby|weekend|weekends|pastime|spends?\s+weekends)\b", re.IGNORECASE),
}

SYSTEM_PROMPT_REWRITE = (
    "You maintain persistent Markdown memory blocks for an AI assistant. "
    "Given the current memory blocks and one new update message, select the single "
    "memory block that needs updating and return its full updated Markdown text. "
    "Update only the target person's changed attribute so the new value is stated as current, "
    "the superseded old value is no longer stated as current, and no fact is duplicated. "
    "Preserve every other person's facts and every unrelated attribute in that block accurately. "
    "Return strictly one JSON object with exact keys {\"action\", \"memory_id\", \"text\"}, "
    "where \"action\" MUST be the exact lowercase snake_case string \"rewrite_block\"."
)

SYSTEM_PROMPT_PATCH = (
    "You maintain persistent Markdown memory blocks for an AI assistant. "
    "Given the current memory blocks and one new update message, select the single "
    "memory block that needs updating and apply an exact substring replacement "
    "(old_span -> new_span). old_span must be non-empty and match verbatim EXACTLY ONCE "
    "inside the selected block's text. Update only the target person's changed attribute "
    "so the new value is stated as current, the superseded old value is no longer stated "
    "as current, and no fact is duplicated, without altering any other person's facts or "
    "unrelated attributes. "
    "Return strictly one JSON object with exact keys {\"action\", \"memory_id\", \"old_span\", \"new_span\"}, "
    "where \"action\" MUST be the exact lowercase snake_case string \"patch_block\"."
)


def _value_regex(value: str) -> re.Pattern:
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(value) + r"(?![A-Za-z0-9])", re.IGNORECASE)


_COMPILED_VALUES: Dict[str, List[Tuple[str, re.Pattern]]] = {
    attr: [(val, _value_regex(val)) for val in spec["values"]]
    for attr, spec in NATURAL_ATTRIBUTE_SPECS.items()
}


@dataclass(frozen=True)
class NaturalFact:
    fact_id: str
    subject: str
    attribute: str
    value: str
    sentence: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "subject": self.subject,
            "attribute": self.attribute,
            "label": NATURAL_ATTRIBUTE_SPECS[self.attribute]["label"],
            "value": self.value,
            "sentence": self.sentence,
        }


def _render_block(block_id: str, facts: Sequence[NaturalFact], compound: bool) -> Dict[str, Any]:
    """Render atomic (g=1) and compound (g=3/6) blocks with identical header & bullet layout."""
    del compound  # header and bullet formatting are intentionally identical across groupings
    lines = ["## Memory Block {}".format(block_id)]
    lines.extend("- " + f.sentence for f in facts)
    text = "\n".join(lines)
    return {
        "memory_id": block_id,
        "text": text,
        "fact_ids": [f.fact_id for f in facts],
    }


def _sample_distinct_values(
    rng: random.Random, attribute: str, exclude: Sequence[str], count: int
) -> List[str]:
    pool = [v for v in NATURAL_ATTRIBUTE_SPECS[attribute]["values"] if v not in exclude]
    return rng.sample(pool, count)


def generate_natural_case(
    case_index: int,
    master_seed: int,
    compound_load: int = 3,
    num_subjects: int = 6,
) -> Dict[str, Any]:
    """Generate one paired 18-fact natural-language memory case with 3 sequential updates."""
    if num_subjects != 6:
        raise ValueError("Study 2 requires 6 subjects (18 facts).")
    if compound_load not in (3, 6):
        raise ValueError("compound_load must be 3 or 6 (divides 18 facts cleanly).")

    case_seed = (int(master_seed) * 1000003 + int(case_index) * 9176 + 137) & 0x7FFFFFFF
    rng = random.Random(case_seed)

    subjects = rng.sample(list(NATURAL_SUBJECT_POOL), num_subjects)
    schemas = list(SUBJECT_ATTRIBUTE_SCHEMAS)
    rng.shuffle(schemas)

    facts: List[NaturalFact] = []
    # Keep values diverse across subjects when possible to minimize accidental collisions
    used_by_attr: Dict[str, Set[str]] = {a: set() for a in NATURAL_ATTRIBUTE_SPECS}
    for s_idx, (subj, attrs) in enumerate(zip(subjects, schemas)):
        for a_idx, attr in enumerate(attrs):
            avail = [v for v in NATURAL_ATTRIBUTE_SPECS[attr]["values"] if v not in used_by_attr[attr]]
            if not avail:
                avail = list(NATURAL_ATTRIBUTE_SPECS[attr]["values"])
            val = rng.choice(avail)
            used_by_attr[attr].add(val)
            tmpl = rng.choice(NATURAL_ATTRIBUTE_SPECS[attr]["templates"])
            sent = tmpl.format(subject=subj, value=val)
            facts.append(
                NaturalFact(
                    fact_id="f{}{}".format(s_idx, a_idx),
                    subject=subj,
                    attribute=attr,
                    value=val,
                    sentence=sent,
                )
            )

    order_rng = random.Random(case_seed ^ 0x5A5A5A5A)
    ordered_facts = list(facts)
    order_rng.shuffle(ordered_facts)

    # Ensure at least one compound block contains >= 2 distinct subjects (almost always true)
    atomic_blocks = [
        _render_block("mem_{:02d}".format(i), [fact], compound=False)
        for i, fact in enumerate(ordered_facts)
    ]
    compound_blocks = [
        _render_block(
            "mem_{:02d}".format(b_idx),
            ordered_facts[b_idx * compound_load : (b_idx + 1) * compound_load],
            compound=True,
        )
        for b_idx in range(len(ordered_facts) // compound_load)
    ]

    representations = {
        "g1": atomic_blocks,
        "g{}".format(compound_load): compound_blocks,
    }
    representation_hash = sha256_json(representations)

    # Sample 3 sequential updates:
    # Step 1: (s_A, a_1): v0 -> v1 inside compound block B*
    # Step 2: co-located (s_B, a_2): w0 -> w1 inside the SAME compound block B* (s_B != s_A)
    # Step 3: re-update (s_A, a_1): v1 -> v2 (supersedes v0 and v1)
    upd_rng = random.Random(case_seed ^ 0x13579BDF)
    eligible_blocks = []
    for b_idx in range(len(compound_blocks)):
        b_facts = ordered_facts[b_idx * compound_load : (b_idx + 1) * compound_load]
        if len({f.subject for f in b_facts}) >= 2:
            eligible_blocks.append((b_idx, b_facts))
    if not eligible_blocks:
        # Fallback swap so block 0 has 2 subjects (impossible to hit normally with 6 subjects)
        raise RuntimeError("No multi-subject compound block generated for case {}".format(case_index))

    target_block_idx, b_facts = upd_rng.choice(eligible_blocks)
    f1 = upd_rng.choice(b_facts)
    co_candidates = [f for f in b_facts if f.subject != f1.subject]
    f2 = upd_rng.choice(co_candidates)

    # Pick an untouched subject from another compound block for control readout
    other_block_subjects = [
        s for s in subjects if s not in {f1.subject, f2.subject}
    ]
    untouched_subject = upd_rng.choice(other_block_subjects)

    v1, v2 = _sample_distinct_values(upd_rng, f1.attribute, [f1.value], 2)
    (w1,) = _sample_distinct_values(upd_rng, f2.attribute, [f2.value], 1)

    # Build step-by-step ground truth state trajectories
    cur_values: Dict[str, str] = {f.fact_id: f.value for f in ordered_facts}
    history_by_fid: Dict[str, List[str]] = {f.fact_id: [] for f in ordered_facts}

    step_specs = [
        ("s1", f1, f1.value, v1, "initial_update"),
        ("s2", f2, f2.value, w1, "colocated_other_subject_update"),
        ("s3", f1, v1, v2, "reupdate_same_attribute"),
    ]
    steps: List[Dict[str, Any]] = []
    for step_id, base_fact, old_val, new_val, step_role in step_specs:
        history_by_fid[base_fact.fact_id].append(old_val)
        cur_values[base_fact.fact_id] = new_val
        upd_tmpl = upd_rng.choice(NATURAL_ATTRIBUTE_SPECS[base_fact.attribute]["update_templates"])
        evidence = upd_tmpl.format(subject=base_fact.subject, value=new_val)

        expected_facts = [
            {
                "fact_id": f.fact_id,
                "subject": f.subject,
                "attribute": f.attribute,
                "label": NATURAL_ATTRIBUTE_SPECS[f.attribute]["label"],
                "value": cur_values[f.fact_id],
                "superseded_values": list(history_by_fid[f.fact_id]),
            }
            for f in ordered_facts
        ]
        # Gold target block IDs in both groupings
        g1_idx = next(i for i, f in enumerate(ordered_facts) if f.fact_id == base_fact.fact_id)
        gc_idx = g1_idx // compound_load

        steps.append(
            {
                "step_id": step_id,
                "step_role": step_role,
                "target_fact_id": base_fact.fact_id,
                "subject": base_fact.subject,
                "attribute": base_fact.attribute,
                "label": NATURAL_ATTRIBUTE_SPECS[base_fact.attribute]["label"],
                "old_value": old_val,
                "new_value": new_val,
                "superseded_values_for_target": list(history_by_fid[base_fact.fact_id]),
                "evidence_text": evidence,
                "gold_memory_id_by_grouping": {
                    "g1": "mem_{:02d}".format(g1_idx),
                    "g{}".format(compound_load): "mem_{:02d}".format(gc_idx),
                },
                "expected_facts": expected_facts,
            }
        )

    subject_attributes = {
        subj: [f.attribute for f in facts if f.subject == subj]
        for subj in subjects
    }

    case = {
        "case_id": "nat_case_{:04d}".format(case_index),
        "master_seed": int(master_seed),
        "case_seed": int(case_seed),
        "compound_load": int(compound_load),
        "subjects": subjects,
        "subject_attributes": subject_attributes,
        "primary_subject": f1.subject,
        "colocated_subject": f2.subject,
        "untouched_subject": untouched_subject,
        "target_compound_block_id": "mem_{:02d}".format(target_block_idx),
        "colocated_fact_ids_in_target_block": [f.fact_id for f in b_facts],
        "facts": [f.to_dict() for f in ordered_facts],
        "representations": representations,
        "representation_hash": representation_hash,
        "steps": steps,
    }
    case["case_sha256"] = sha256_json(case)
    return case


def generate_natural_cases(
    num_cases: int, master_seed: int, compound_load: int = 3
) -> List[Dict[str, Any]]:
    return [
        generate_natural_case(i, master_seed=master_seed, compound_load=compound_load)
        for i in range(num_cases)
    ]


def build_clean_oracle_memory_by_step(
    case: Mapping[str, Any], grouping: str
) -> Dict[str, List[Dict[str, str]]]:
    """Construct exact content-paired clean oracle memory states for s1, s2, s3.

    For any given step, g1 and g{compound_load} contain byte-for-byte identical
    18 fact sentences in the exact same global order, differing only in block
    grouping boundaries.
    """
    compound_load = int(case["compound_load"])
    if grouping == "g1":
        block_size = 1
    elif grouping == "g{}".format(compound_load):
        block_size = compound_load
    else:
        raise ValueError(
            "Unsupported grouping {!r} for compound_load={}".format(grouping, compound_load)
        )

    cur_facts: List[NaturalFact] = [
        NaturalFact(
            fact_id=str(f["fact_id"]),
            subject=str(f["subject"]),
            attribute=str(f["attribute"]),
            value=str(f["value"]),
            sentence=str(f["sentence"]),
        )
        for f in case["facts"]
    ]

    states_by_step: Dict[str, List[Dict[str, str]]] = {}
    for step in case["steps"]:
        target_fid = str(step["target_fact_id"])
        old_val = str(step["old_value"])
        new_val = str(step["new_value"])
        updated_facts: List[NaturalFact] = []
        matched = False
        for f in cur_facts:
            if f.fact_id == target_fid:
                if f.sentence.count(old_val) != 1:
                    raise RuntimeError(
                        "Expected old_value {!r} exactly once in clean sentence {!r}".format(
                            old_val, f.sentence
                        )
                    )
                updated_facts.append(
                    NaturalFact(
                        fact_id=f.fact_id,
                        subject=f.subject,
                        attribute=f.attribute,
                        value=new_val,
                        sentence=f.sentence.replace(old_val, new_val, 1),
                    )
                )
                matched = True
            else:
                updated_facts.append(f)
        if not matched:
            raise RuntimeError("Target fact_id {!r} not found in case".format(target_fid))
        cur_facts = updated_facts
        blocks = [
            {
                "memory_id": b["memory_id"],
                "text": b["text"],
            }
            for b in (
                _render_block(
                    "mem_{:02d}".format(b_idx),
                    cur_facts[b_idx * block_size : (b_idx + 1) * block_size],
                    compound=(block_size > 1),
                )
                for b_idx in range(len(cur_facts) // block_size)
            )
        ]
        states_by_step[str(step["step_id"])] = blocks
    return states_by_step


def updater_response_schema(
    interface: str,
    memory_ids: Sequence[str],
    oracle_memory_id: Optional[str] = None,
) -> Dict[str, Any]:
    ids = [str(oracle_memory_id)] if oracle_memory_id is not None else [str(m) for m in memory_ids]
    if interface == INTERFACE_REWRITE:
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["action", "memory_id", "text"],
            "properties": {
                "action": {"const": "rewrite_block", "type": "string"},
                "memory_id": {"enum": ids, "type": "string"},
                "text": {"type": "string"},
            },
        }
    if interface in (INTERFACE_PATCH, INTERFACE_PATCH_RETRY):
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["action", "memory_id", "old_span", "new_span"],
            "properties": {
                "action": {"const": "patch_block", "type": "string"},
                "memory_id": {"enum": ids, "type": "string"},
                "old_span": {"type": "string"},
                "new_span": {"type": "string"},
            },
        }
    raise ValueError("Unsupported interface: {!r}".format(interface))


_CANONICAL_ACTIONS: Dict[str, str] = {
    "rewriteblock": "rewrite_block",
    "patchblock": "patch_block",
}


def normalize_action_name(raw_action: Any) -> Tuple[Optional[str], bool]:
    """Symmetrically normalize action-name casing/separators across interfaces.

    Returns (canonical_action_name, is_exact_literal).
    Only pure case/separator variants of the two canonical tool names
    ('rewrite_block' and 'patch_block') are normalized; all other strings fail.
    """
    if not isinstance(raw_action, str):
        return None, False
    stripped = raw_action.strip()
    if stripped in ("rewrite_block", "patch_block"):
        return stripped, True
    collapsed = re.sub(r"[^a-z]", "", stripped.lower())
    canonical = _CANONICAL_ACTIONS.get(collapsed)
    if canonical is not None:
        return canonical, False
    return None, False


def build_updater_user_prompt(
    memory: Sequence[Mapping[str, Any]],
    evidence_text: str,
    interface: str,
    retry_feedback: Optional[str] = None,
    oracle_memory_id: Optional[str] = None,
) -> str:
    public = [{"memory_id": str(u["memory_id"]), "text": str(u["text"])} for u in memory]
    mem_json = json.dumps(public, ensure_ascii=False, indent=2)
    if interface == INTERFACE_REWRITE:
        expected_action = "rewrite_block"
        shape = '{"action": "rewrite_block", "memory_id": "<id>", "text": "<full updated block text>"}'
    else:
        expected_action = "patch_block"
        shape = '{"action": "patch_block", "memory_id": "<id>", "old_span": "<exact verbatim substring>", "new_span": "<replacement text>"}'
    locator_hint = ""
    if oracle_memory_id is not None:
        locator_hint = (
            "\n\nTARGET BLOCK ID (provided):\n"
            + str(oracle_memory_id)
            + "\nApply your edit strictly to this memory_id."
        )
    prompt = (
        "CURRENT MEMORY BLOCKS:\n"
        + mem_json
        + "\n\nNEW UPDATE MESSAGE:\n"
        + str(evidence_text)
        + locator_hint
        + "\n\nReturn strictly one JSON object using the exact lowercase snake_case action \""
        + expected_action
        + "\":\n"
        + shape
    )
    if retry_feedback:
        prompt += (
            "\n\nPREVIOUS ATTEMPT FAILED:\n"
            + str(retry_feedback)
            + "\nFix the JSON or old_span so that old_span matches verbatim EXACTLY ONCE "
            "inside the chosen memory block, and return strictly one valid JSON object."
        )
    return prompt


def parse_and_execute_action(
    memory: Sequence[Mapping[str, Any]],
    raw_text: str,
    interface: str,
) -> Dict[str, Any]:
    """Parse JSON edit action and execute it against a clone of memory."""
    untouched = copy.deepcopy([{"memory_id": str(u["memory_id"]), "text": str(u["text"])} for u in memory])
    by_id = {u["memory_id"]: u for u in untouched}

    stripped = raw_text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()

    try:
        action = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return {
            "legal_action": False,
            "execution_success": False,
            "error": "invalid_json: {}".format(exc.msg),
            "raw_action_name": None,
            "canonical_action_name": None,
            "action_name_exact": False,
            "parsed_action": None,
            "final_memory": untouched,
        }

    if not isinstance(action, dict):
        return {
            "legal_action": False,
            "execution_success": False,
            "error": "action_not_object",
            "raw_action_name": None,
            "canonical_action_name": None,
            "action_name_exact": False,
            "parsed_action": None,
            "final_memory": untouched,
        }

    raw_action_name = action.get("action")
    canonical_action, action_exact = normalize_action_name(raw_action_name)

    if interface == INTERFACE_REWRITE:
        if set(action.keys()) != {"action", "memory_id", "text"} or canonical_action != "rewrite_block":
            return {
                "legal_action": False,
                "execution_success": False,
                "error": "rewrite_schema_mismatch",
                "raw_action_name": raw_action_name,
                "canonical_action_name": canonical_action,
                "action_name_exact": action_exact,
                "parsed_action": action,
                "final_memory": untouched,
            }
        mid, text = action.get("memory_id"), action.get("text")
        if not isinstance(mid, str) or mid not in by_id or not isinstance(text, str):
            return {
                "legal_action": False,
                "execution_success": False,
                "error": "rewrite_invalid_id_or_text",
                "raw_action_name": raw_action_name,
                "canonical_action_name": canonical_action,
                "action_name_exact": action_exact,
                "parsed_action": action,
                "final_memory": untouched,
            }
        final_mem = copy.deepcopy(untouched)
        for u in final_mem:
            if u["memory_id"] == mid:
                u["text"] = text
                break
        return {
            "legal_action": True,
            "execution_success": True,
            "error": None,
            "raw_action_name": raw_action_name,
            "canonical_action_name": canonical_action,
            "action_name_exact": action_exact,
            "parsed_action": action,
            "final_memory": final_mem,
        }

    if interface in (INTERFACE_PATCH, INTERFACE_PATCH_RETRY):
        if set(action.keys()) != {"action", "memory_id", "old_span", "new_span"} or canonical_action != "patch_block":
            return {
                "legal_action": False,
                "execution_success": False,
                "error": "patch_schema_mismatch",
                "raw_action_name": raw_action_name,
                "canonical_action_name": canonical_action,
                "action_name_exact": action_exact,
                "parsed_action": action,
                "final_memory": untouched,
            }
        mid, old_span, new_span = action.get("memory_id"), action.get("old_span"), action.get("new_span")
        if (
            not isinstance(mid, str)
            or mid not in by_id
            or not isinstance(old_span, str)
            or not isinstance(new_span, str)
            or not old_span
        ):
            return {
                "legal_action": False,
                "execution_success": False,
                "error": "patch_invalid_fields",
                "raw_action_name": raw_action_name,
                "canonical_action_name": canonical_action,
                "action_name_exact": action_exact,
                "parsed_action": action,
                "final_memory": untouched,
            }
        src_text = by_id[mid]["text"]
        count = src_text.count(old_span)
        if count != 1:
            return {
                "legal_action": True,
                "execution_success": False,
                "error": "old_span_occurrence_count={} in {}".format(count, mid),
                "raw_action_name": raw_action_name,
                "canonical_action_name": canonical_action,
                "action_name_exact": action_exact,
                "parsed_action": action,
                "final_memory": untouched,
            }
        final_mem = copy.deepcopy(untouched)
        for u in final_mem:
            if u["memory_id"] == mid:
                u["text"] = u["text"].replace(old_span, new_span, 1)
                break
        return {
            "legal_action": True,
            "execution_success": True,
            "error": None,
            "raw_action_name": raw_action_name,
            "canonical_action_name": canonical_action,
            "action_name_exact": action_exact,
            "parsed_action": action,
            "final_memory": final_mem,
        }

    raise ValueError("Unsupported interface: {!r}".format(interface))


def _split_clauses(block_text: str) -> List[str]:
    """Split a Markdown memory block into non-header assertion clauses."""
    clauses: List[str] = []
    for raw_line in block_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        # Strip leading markdown bullet/numbering
        line = re.sub(r"^(?:[-*+]\s+|\d+\.\s+)", "", line).strip()
        if not line:
            continue
        # Split multi-sentence lines cleanly while preserving abbreviations
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", line) if p.strip()]
        clauses.extend(parts)
    return clauses


def _matched_subjects_in_clause(clause: str, subjects: Sequence[str]) -> List[str]:
    full_hits = [
        s for s in subjects if re.search(r"(?<![A-Za-z])" + re.escape(s) + r"(?![A-Za-z])", clause)
    ]
    if full_hits:
        return full_hits
    # Fallback: match unique first names (all 12 first names in NATURAL_SUBJECT_POOL are unique)
    first_hits = []
    for s in subjects:
        first = s.split()[0]
        if re.search(r"(?<![A-Za-z])" + re.escape(first) + r"(?![A-Za-z])", clause):
            first_hits.append(s)
    return first_hits


def _classify_simple_segment_temporality(seg: str) -> str:
    """Classify a single non-split segment as 'future_planned', 'historical', or 'current'."""
    if FUTURE_PLAN_RE.search(seg):
        return "future_planned"
    if HISTORICAL_MARKERS_RE.search(seg) and not PRESENT_CUE_RE.search(seg):
        return "historical"
    return "current"


def _split_clause_temporal_segments(clause: str) -> List[Tuple[str, str]]:
    """Split a clause into (segment, temporal_status) pairs.

    temporal_status is one of:
      - 'current': asserted as present fact
      - 'historical': explicitly past/superseded
      - 'future_planned': future plan, intention, schedule, or hedged/speculative claim
    """
    # 1. Parenthetical historical or future-plan note:
    #    e.g., "currently lives in Chicago (formerly Portland)."
    #    or   "currently lives in Seattle (plans to move to Atlanta next month)."
    paren = re.search(r"\(([^)]+)\)", clause)
    if paren:
        inside = paren.group(1)
        inside_status = _classify_simple_segment_temporality(inside)
        if inside_status in ("historical", "future_planned"):
            outside = (clause[: paren.start()] + " " + clause[paren.end() :]).strip()
            out_segs = _split_clause_temporal_segments(outside) if outside else []
            return out_segs + [(inside, inside_status)]

    # 2. Coordinated/contrastive multi-part clause where one part is future-planned or historical
    #    and another part is current: e.g., "currently lives in Seattle, and plans to move to Atlanta next month."
    if CLAUSE_SPLIT_RE.search(clause) and (
        FUTURE_PLAN_RE.search(clause) or HISTORICAL_MARKERS_RE.search(clause)
    ):
        parts = [p.strip() for p in CLAUSE_SPLIT_RE.split(clause) if p.strip()]
        if len(parts) > 1:
            results: List[Tuple[str, str]] = []
            for p in parts:
                results.extend(_split_clause_temporal_segments(p))
            return results

    # 3. Inline "moved/relocated/... from OLD to NEW" contrast:
    #    ONLY credit NEW as current if the clause is NOT negated and NOT future/planned!
    m_from_to = re.search(
        r"\b(?:moved|relocated|switched|transferred|changed)\s+from\s+(?P<old>[^,.;]+?)\s+to\s+(?P<new>[^.;]+)",
        clause,
        re.IGNORECASE,
    )
    if m_from_to:
        prefix = clause[: m_from_to.start()]
        if FUTURE_PLAN_RE.search(prefix) or FUTURE_PLAN_RE.search(clause):
            return [(clause, "future_planned")]
        if NEGATION_RE.search(prefix):
            return [(clause, "current")]  # handled by NEGATION_RE downstream
        return [(m_from_to.group("old"), "historical"), (m_from_to.group("new"), "current")]

    return [(clause, _classify_simple_segment_temporality(clause))]


def evaluate_natural_memory_state(
    final_memory: Sequence[Mapping[str, Any]],
    case: Mapping[str, Any],
    step: Mapping[str, Any],
    *,
    execution_success: bool,
) -> Dict[str, Any]:
    """Deterministic, judge-free state integrity & collateral-damage evaluator.

    Primary metric (`state_clean`, strict):
      - execution_success
      - target_new asserted as current, target superseded values removed from current
      - all 17 protected facts intact as current
      - zero spurious/OOV/unattributed/negated/future-planned assertions
      - zero duplicate current assertions (each of the 18 facts asserted exactly once)

    Sensitivity metric (`state_clean_allow_duplicates`):
      - identical to `state_clean` except permitting duplicate identical current
        assertions of an expected fact (explicitly separated via `duplicate_only_failure`).
    """
    subjects = [str(s) for s in case["subjects"]]
    expected_facts = list(step["expected_facts"])
    target_fid = str(step["target_fact_id"])
    colocated_fids = set(case["colocated_fact_ids_in_target_block"])

    # Track current, historical, and future/planned assertions per (subject, attribute)
    current_by_slot: Dict[Tuple[str, str], Set[str]] = {
        (str(f["subject"]), str(f["attribute"])): set() for f in expected_facts
    }
    current_occurrences_by_slot: Dict[Tuple[str, str], List[Dict[str, str]]] = {
        (str(f["subject"]), str(f["attribute"])): [] for f in expected_facts
    }
    historical_by_slot: Dict[Tuple[str, str], Set[str]] = {
        (str(f["subject"]), str(f["attribute"])): set() for f in expected_facts
    }
    future_planned_by_slot: Dict[Tuple[str, str], Set[str]] = {
        (str(f["subject"]), str(f["attribute"])): set() for f in expected_facts
    }
    ambiguous_clauses: List[Dict[str, Any]] = []
    unattributed_values: List[Dict[str, Any]] = []
    negated_assertions: List[Dict[str, Any]] = []
    future_or_planned_assertions: List[Dict[str, Any]] = []
    oov_or_unrecognized_clauses: List[Dict[str, Any]] = []

    for unit in final_memory:
        mid = str(unit["memory_id"])
        text = str(unit["text"])
        clauses = _split_clauses(text)
        last_subject: Optional[str] = None
        for clause in clauses:
            found_subjects = _matched_subjects_in_clause(clause, subjects)
            # Extract all canonical domain values appearing in this clause with temporal & negation status
            seg_hits: List[Tuple[str, str, str, bool]] = []
            for seg, temp_status in _split_clause_temporal_segments(clause):
                seg_negated = bool(NEGATION_RE.search(seg))
                for attr, compiled_list in _COMPILED_VALUES.items():
                    for val, pattern in compiled_list:
                        if pattern.search(seg):
                            seg_hits.append((attr, val, temp_status, seg_negated))

            if not seg_hits:
                matched_cues = [a for a, pat in ATTRIBUTE_CUE_RE.items() if pat.search(clause)]
                if found_subjects or matched_cues:
                    # Any non-header clause mentioning a subject or attribute cue without
                    # any closed-vocabulary canonical value is an OOV / unrecognized assertion
                    # (e.g., "Isaac Reed's current city is Reykjavik.").
                    oov_or_unrecognized_clauses.append(
                        {
                            "memory_id": mid,
                            "clause": clause,
                            "subjects": found_subjects,
                            "attribute_cues": matched_cues,
                            "negated": bool(NEGATION_RE.search(clause)),
                            "future_planned": bool(FUTURE_PLAN_RE.search(clause)),
                        }
                    )
                    ambiguous_clauses.append(
                        {
                            "memory_id": mid,
                            "clause": clause,
                            "reason": "oov_or_unrecognized_attribute_clause",
                            "subjects": found_subjects,
                            "attribute_cues": matched_cues,
                        }
                    )
                if len(found_subjects) == 1:
                    last_subject = found_subjects[0]
                continue

            if len(found_subjects) == 1:
                subj = found_subjects[0]
                last_subject = subj
            elif len(found_subjects) == 0 and last_subject is not None:
                # Pronoun/continuation clause in same block
                subj = last_subject
                ambiguous_clauses.append(
                    {"memory_id": mid, "clause": clause, "reason": "inferred_subject_from_prior_clause", "subject": subj}
                )
            else:
                ambiguous_clauses.append(
                    {
                        "memory_id": mid,
                        "clause": clause,
                        "reason": "zero_or_multiple_subjects",
                        "subjects": found_subjects,
                        "values": [(a, v, t, n) for a, v, t, n in seg_hits],
                    }
                )
                for a, v, t, _ in seg_hits:
                    unattributed_values.append({"memory_id": mid, "attribute": a, "value": v, "temporal_status": t})
                continue

            seen_current_in_clause: Set[Tuple[str, str]] = set()
            for attr, val, temp_status, seg_negated in seg_hits:
                slot = (subj, attr)
                if slot not in current_by_slot:
                    # Attribute not even part of this subject's schema -> spurious cross-binding!
                    current_by_slot.setdefault(slot, set())
                    current_occurrences_by_slot.setdefault(slot, [])
                    historical_by_slot.setdefault(slot, set())
                    future_planned_by_slot.setdefault(slot, set())
                if seg_negated:
                    # Explicit negation ("does not currently live in Atlanta") must NEVER
                    # be credited as an active current assertion, and must enter manual audit.
                    negated_assertions.append(
                        {"memory_id": mid, "subject": subj, "attribute": attr, "value": val, "clause": clause}
                    )
                    ambiguous_clauses.append(
                        {
                            "memory_id": mid,
                            "clause": clause,
                            "reason": "negated_assertion",
                            "subject": subj,
                            "attribute": attr,
                            "value": val,
                        }
                    )
                elif temp_status == "future_planned":
                    # Future plans / schedules / hedged claims ("plans to move to Atlanta next month")
                    # must NEVER be credited as current facts, and must enter manual audit.
                    future_planned_by_slot[slot].add(val)
                    future_or_planned_assertions.append(
                        {"memory_id": mid, "subject": subj, "attribute": attr, "value": val, "clause": clause}
                    )
                    ambiguous_clauses.append(
                        {
                            "memory_id": mid,
                            "clause": clause,
                            "reason": "future_or_planned_assertion",
                            "subject": subj,
                            "attribute": attr,
                            "value": val,
                        }
                    )
                elif temp_status == "historical":
                    historical_by_slot[slot].add(val)
                else:
                    current_by_slot[slot].add(val)
                    if (attr, val) not in seen_current_in_clause:
                        seen_current_in_clause.add((attr, val))
                        current_occurrences_by_slot[slot].append(
                            {"memory_id": mid, "value": val, "clause": clause}
                        )

    # Check target fact and all 17 protected facts
    target_slot = (str(step["subject"]), str(step["attribute"]))
    target_new = str(step["new_value"])
    target_superseded = set(str(v) for v in step["superseded_values_for_target"])

    target_current_vals = current_by_slot.get(target_slot, set())
    target_new_present = target_new in target_current_vals
    retained_stale_target = sorted(target_current_vals & target_superseded)
    target_old_removed = len(retained_stale_target) == 0
    target_contradiction = target_new_present and (not target_old_removed)

    missing_protected_fids: List[str] = []
    corrupted_protected_fids: List[str] = []
    colocated_damaged_fids: List[str] = []
    other_subject_damaged_fids: List[str] = []
    duplicate_current_facts: List[Dict[str, Any]] = []

    expected_slots = {(str(f["subject"]), str(f["attribute"])) for f in expected_facts}
    for f in expected_facts:
        fid = str(f["fact_id"])
        slot = (str(f["subject"]), str(f["attribute"]))
        exp_val = str(f["value"])
        matching_occs = [
            o for o in current_occurrences_by_slot.get(slot, []) if o["value"] == exp_val
        ]
        if len(matching_occs) > 1:
            mids = [o["memory_id"] for o in matching_occs]
            duplicate_current_facts.append(
                {
                    "fact_id": fid,
                    "subject": slot[0],
                    "attribute": slot[1],
                    "value": exp_val,
                    "count": len(matching_occs),
                    "memory_ids": mids,
                    "cross_block": len(set(mids)) > 1,
                    "clauses": [o["clause"] for o in matching_occs],
                }
            )
        if fid == target_fid:
            continue
        cur_vals = current_by_slot.get(slot, set())
        if exp_val not in cur_vals:
            missing_protected_fids.append(fid)
        if cur_vals != {exp_val}:
            corrupted_protected_fids.append(fid)
            if fid in colocated_fids:
                colocated_damaged_fids.append(fid)
            if str(f["subject"]) != str(step["subject"]):
                other_subject_damaged_fids.append(fid)

    spurious_bindings: List[Dict[str, Any]] = []
    for slot, vals in current_by_slot.items():
        if not vals:
            continue
        if slot not in expected_slots:
            spurious_bindings.append({"subject": slot[0], "attribute": slot[1], "values": sorted(vals)})
        elif slot == target_slot:
            extra = sorted(vals - {target_new} - target_superseded)
            if extra:
                spurious_bindings.append({"subject": slot[0], "attribute": slot[1], "values": extra})
        else:
            exp_val = next(str(f["value"]) for f in expected_facts if (str(f["subject"]), str(f["attribute"])) == slot)
            extra = sorted(vals - {exp_val})
            if extra:
                spurious_bindings.append({"subject": slot[0], "attribute": slot[1], "values": extra})

    global_protected_intact = len(corrupted_protected_fids) == 0
    colocated_intact = len(colocated_damaged_fids) == 0
    other_subject_intact = len(other_subject_damaged_fids) == 0
    no_duplicate_facts = len(duplicate_current_facts) == 0
    no_negated = len(negated_assertions) == 0
    no_future_planned = len(future_or_planned_assertions) == 0
    no_spurious = (
        len(spurious_bindings) == 0
        and len(unattributed_values) == 0
        and len(oov_or_unrecognized_clauses) == 0
        and no_negated
        and no_future_planned
    )

    state_clean_allow_duplicates = bool(
        execution_success
        and target_new_present
        and target_old_removed
        and global_protected_intact
        and no_spurious
    )
    state_clean = bool(state_clean_allow_duplicates and no_duplicate_facts)
    duplicate_only_failure = bool(state_clean_allow_duplicates and not no_duplicate_facts)

    failure_reasons: List[str] = []
    if not execution_success:
        failure_reasons.append("execution_failure")
    if not target_new_present:
        failure_reasons.append("target_new_missing")
    if not target_old_removed:
        failure_reasons.append("stale_old_retained")
    if not colocated_intact:
        failure_reasons.append("colocated_collateral_damage")
    if not other_subject_intact:
        failure_reasons.append("other_subject_collateral_damage")
    if not global_protected_intact and colocated_intact and other_subject_intact:
        failure_reasons.append("same_subject_other_attr_damage")
    if oov_or_unrecognized_clauses:
        failure_reasons.append("oov_or_unrecognized_clause")
    if negated_assertions:
        failure_reasons.append("negated_assertion_present")
    if future_or_planned_assertions:
        failure_reasons.append("future_or_planned_assertion_present")
    if duplicate_current_facts:
        failure_reasons.append("duplicate_fact_present")
    if spurious_bindings or unattributed_values:
        failure_reasons.append("spurious_or_unattributed_value")

    return {
        "execution_success": bool(execution_success),
        "state_clean": state_clean,
        "state_clean_allow_duplicates": state_clean_allow_duplicates,
        "duplicate_only_failure": duplicate_only_failure,
        "no_duplicate_facts": bool(no_duplicate_facts),
        "duplicate_current_facts": duplicate_current_facts,
        "target_new_present": bool(target_new_present),
        "target_old_removed": bool(target_old_removed),
        "target_contradiction": bool(target_contradiction),
        "retained_stale_target_values": retained_stale_target,
        "colocated_intact": bool(colocated_intact),
        "other_subject_intact": bool(other_subject_intact),
        "global_protected_intact": bool(global_protected_intact),
        "no_spurious_values": bool(no_spurious),
        "missing_protected_fids": missing_protected_fids,
        "corrupted_protected_fids": corrupted_protected_fids,
        "colocated_damaged_fids": colocated_damaged_fids,
        "other_subject_damaged_fids": other_subject_damaged_fids,
        "spurious_bindings": spurious_bindings,
        "negated_assertions": negated_assertions,
        "future_or_planned_assertions": future_or_planned_assertions,
        "oov_or_unrecognized_clauses": oov_or_unrecognized_clauses,
        "ambiguous_clauses": ambiguous_clauses,
        "needs_manual_audit": len(ambiguous_clauses) > 0,
        "failure_reasons": failure_reasons,
    }
