"""NSPLib problem-data extraction. Wraps existing parsers + reconstructs the
theme-derived worker/shift naming the LLM was shown in the prompt."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.domains.nsplib.translate import (
    parse_nsp_file, parse_case_file,
    build_worker_names, choose_theme, THEMES, shift_reference,
)


@dataclass
class NspLibProblem:
    source_instance: str         # "n25_<group>_case<N>"
    group: str                   # "N25"
    case_num: int

    n_nurses: int
    n_days: int
    n_shifts: int                # total shift columns incl. off
    coverage: list[list[int]]    # [day][shift] → required count
    preferences: list[list[int]] # [nurse][day*n_shifts + shift] → cost

    # case rules
    min_total_assign: int
    max_total_assign: int
    min_consec_work: int
    max_consec_work: int
    shift_rules: list[dict]      # per-shift: {shift, min_consec_same, max_consec_same, min_assignments, max_assignments}

    # canonical naming (theme-derived, exactly what the LLM saw)
    worker_names: list[str]      # worker_names[i] = name for worker idx i (0-based)
    shift_labels: list[str]      # shift_labels[s] = label for shift idx s (0-based)
    off_shift_label: str         # the label for the off shift (== shift_labels[n_shifts-1])

    def worker_name_to_idx(self) -> dict[str, int]:
        return {n: i for i, n in enumerate(self.worker_names)}

    def shift_label_to_idx(self) -> dict[str, int]:
        return {lbl: i for i, lbl in enumerate(self.shift_labels)}


def from_source(source_instance: str,
                root: Path = Path("data/nsplib/instances")) -> NspLibProblem:
    """source_instance is 'n25_<X>_case<Y>' (e.g. 'n25_1_case3').

    Locates the matching .nsp and case file, parses both, reconstructs the
    canonical worker/shift names the LLM was shown, and returns a Problem.
    """
    # parse "n25_1_case3" → group="N25", nsp_idx=1, case_num=3
    parts = source_instance.split("_")
    group = parts[0].upper()
    nsp_idx = int(parts[1])
    case_num = int(parts[2].lstrip("case"))

    nsp_path  = root / group / f"{nsp_idx}.nsp"
    case_path = root / "cases" / f"{case_num}.gen"
    if not nsp_path.exists():
        # some NSPLib layouts use .cc instead
        alt = root / group / f"{nsp_idx}.cc"
        if alt.exists(): nsp_path = alt
    if not nsp_path.exists():
        raise FileNotFoundError(f"NSP file not found for {source_instance}: {nsp_path}")
    if not case_path.exists():
        raise FileNotFoundError(f"case file not found for {source_instance}: {case_path}")

    nsp  = parse_nsp_file(nsp_path)
    case = parse_case_file(case_path)

    # Reconstruct the theme-derived names the LLM was shown.
    # source_key matches what translate.py builds in parse_instance_facts so
    # the deterministic theme/name selection lands on the same theme.
    source_key = f"{source_instance}::{nsp_path.name}::{case_path.name}"
    theme_key = choose_theme(source_key)
    theme = THEMES[theme_key]
    worker_names = build_worker_names(source_key, nsp["n_nurses"], theme)

    # shift labels: 1..n_shifts-1 are working (e.g. "service window 1"),
    # last index is off (e.g. "standby off window")
    shift_labels = [shift_reference(i + 1, nsp["n_shifts"], theme)
                    for i in range(nsp["n_shifts"])]

    return NspLibProblem(
        source_instance=source_instance,
        group=group,
        case_num=case_num,
        n_nurses=nsp["n_nurses"],
        n_days=nsp["n_days"],
        n_shifts=nsp["n_shifts"],
        coverage=nsp["coverage"],
        preferences=nsp["preferences"],
        min_total_assign=case["min_total_assign"],
        max_total_assign=case["max_total_assign"],
        min_consec_work=case["min_consec_work"],
        max_consec_work=case["max_consec_work"],
        shift_rules=case["shift_rules"],
        worker_names=worker_names,
        shift_labels=shift_labels,
        off_shift_label=theme["off_shift_label"],
    )
