"""Shared scoring helpers and domain detection.

Domain detection is keyed on source_instance naming conventions so the same
instance is treated as the same domain across extraction and scoring.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def detect_domain(source_instance: str) -> str:
    if source_instance.endswith(".sm"):    return "rcpsp_sm"
    if source_instance.endswith(".mm"):    return "rcpsp_mm"
    if source_instance.endswith(".ctt"):   return "itc"
    if source_instance.endswith(".txt"):   return "inrc"
    if source_instance.startswith("n25_"): return "nsplib"
    return "jssp"


@dataclass
class Violation:
    type: str        # short stable identifier (e.g., "precedence", "machine_overlap")
    detail: str      # human-readable description for inspection

    def to_dict(self) -> dict:
        return {"type": self.type, "detail": self.detail}


@dataclass
class ScoreResult:
    """One per LLM output file."""
    instance: int
    source_instance: str
    parsed: bool                       # any schedule lines extracted at all
    feasible: bool                     # all hard constraints satisfied
    objective: float | int | None      # makespan or total penalty, None if not feasible
    canonical_optimal: float | int | None
    bks: float | int | None
    gap_percent: float | None
    n_schedule_lines: int
    violations: list[Violation] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "instance": self.instance,
            "source_instance": self.source_instance,
            "parsed": self.parsed,
            "feasible": self.feasible,
            "objective": self.objective,
            "canonical_optimal": self.canonical_optimal,
            "bks": self.bks,
            "gap_percent": self.gap_percent,
            "n_violations": len(self.violations),
            "violations": [v.to_dict() for v in self.violations],
            "n_schedule_lines": self.n_schedule_lines,
        }


def gap_percent(objective: float | None, canonical: float | None) -> float | None:
    """Return ((objective - canonical) / canonical) * 100, or None if not computable."""
    if objective is None or canonical is None or canonical == 0:
        return None
    return ((objective - canonical) / canonical) * 100.0


def identity_mapping(source_keys: list[str]) -> dict[str, str]:
    """Plain-translation variants don't carry a `mapping` field.
    The model saw literal source identifiers, so the reverse mapping is identity."""
    return {key: key for key in source_keys}


# Generic terms models commonly substitute for the canonical first/last
# (start/finish milestone) activity in RCPSP problems.
MILESTONE_START_ALIASES = frozenset({
    "start", "project start", "start milestone", "project kickoff",
    "kickoff", "begin", "beginning", "initial milestone", "project initiation",
    "initial", "initiation",
})
MILESTONE_END_ALIASES = frozenset({
    "finish", "finish milestone", "project finish", "final", "final milestone",
    "project completion", "completion", "end", "end milestone", "project end",
    "project closure", "closure", "termination", "project termination",
    "project final",
})


def _word_bounded_in(needle: str, haystack: str) -> bool:
    """Does `needle` appear in `haystack` at word boundaries (start/end of string
    or surrounded by spaces)?"""
    if needle == haystack:
        return True
    return (haystack.startswith(needle + " ")
            or haystack.endswith(" " + needle)
            or (" " + needle + " ") in haystack)


def match_name(
    llm_name: str,
    canonical: dict[str, int],
    milestone_start_id: int | None = None,
    milestone_end_id: int | None = None,
) -> tuple[int | None, str]:
    """Resolve an LLM-emitted name to a source-id from the canonical mapping.

    Matching is case-insensitive and bidirectional:
      - exact:           lowercase(llm) == lowercase(canonical)
      - soft:            lowercase(llm) is a word-bounded substring of exactly one
                         canonical name (model dropped a prefix word like "Build"),
                         OR a word-bounded superstring of exactly one canonical
                         (model added a prefix like "Completion of")
      - milestone_alias: llm matches a generic start/end milestone alias and a
                         milestone id was supplied (RCPSP variants only).
                         Only applies when no canonical match succeeded.
      - ambiguous:       multiple canonical names match
      - unknown:         no match at all

    Caller should cache the resolution so subsequent occurrences within the
    same instance are forced to map consistently.
    """
    llm_lower = llm_name.lower().strip()

    # Build a case-insensitive view of the canonical mapping for comparison
    canonical_lower = {k.lower(): v for k, v in canonical.items()}

    # 1. Exact (case-insensitive)
    if llm_lower in canonical_lower:
        return canonical_lower[llm_lower], "exact"

    # 2. Word-bounded substring/superstring matching, both directions
    matched_ids: set[int] = set()
    for k_lower, v in canonical_lower.items():
        # canonical is word-bounded substring of llm (model added a prefix/wrapper)
        if _word_bounded_in(k_lower, llm_lower):
            matched_ids.add(v)
            continue
        # llm is word-bounded substring of canonical (model dropped a prefix)
        if _word_bounded_in(llm_lower, k_lower):
            matched_ids.add(v)
    if len(matched_ids) == 1:
        return next(iter(matched_ids)), "soft"
    if len(matched_ids) > 1:
        return None, "ambiguous"

    # 3. Milestone alias fallback (RCPSP variants only — caller passes IDs)
    if milestone_start_id is not None and llm_lower in MILESTONE_START_ALIASES:
        return milestone_start_id, "milestone_alias"
    if milestone_end_id is not None and llm_lower in MILESTONE_END_ALIASES:
        return milestone_end_id, "milestone_alias"

    # 4. Fuzzy fallback — covers single-edit typos like "Nicholas" vs canonical
    # "Nicolas", or trailing-punctuation tokens like "service window 1)".
    # Only applied when no structural match worked; cutoff is high enough that
    # similar-but-distinct names ("Sara" vs "Cara") stay unmatched.
    # Numeric guard: if both names end in different numbers ("Job 30" vs
    # "Job 3"), reject — the differing digit is the model's identifier, not
    # a typo.
    if len(llm_lower) >= 4:
        from difflib import get_close_matches
        import re as _re
        def _trailing_num(s: str) -> str | None:
            m = _re.search(r"(\d+)\s*\)?$", s.strip())
            return m.group(1) if m else None
        llm_num = _trailing_num(llm_lower)
        candidates = list(canonical_lower.keys())
        if llm_num is not None:
            candidates = [c for c in candidates
                          if _trailing_num(c) is None or _trailing_num(c) == llm_num]
        matches = get_close_matches(llm_lower, candidates, n=2, cutoff=0.85)
        if len(matches) == 1:
            return canonical_lower[matches[0]], "fuzzy"
        if len(matches) > 1:
            ids = {canonical_lower[m] for m in matches}
            if len(ids) == 1:
                return next(iter(ids)), "fuzzy"
            return None, "ambiguous"

    return None, "unknown"
