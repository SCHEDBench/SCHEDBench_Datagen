"""RCPSP multi-mode problem-data extraction. Wraps existing parsers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.domains.rcpsp.multimode.translate import parse_single_instance


@dataclass
class RcpspMmProblem:
    source_instance: str
    n_jobs: int                           # incl. dummy start (1) and dummy finish (n_jobs)
    horizon: int
    precedence: dict[int, dict]           # job -> {"modes": int, "successors": [int]}
    requests: dict[int, list[dict]]       # job -> [{"mode": int, "duration": int, "resources": [int]}, ...]
    capacities: list[int]
    resource_labels: list[str]            # e.g., ["R 1", "R 2", "N 1"] — distinguishes renewable from nonrenewable

    def renewable_indices(self) -> list[int]:
        # Solver applies per-time-period cumulative capacity for both "R" and "D"
        return [i for i, lbl in enumerate(self.resource_labels)
                if lbl.upper().startswith(("R", "D"))]

    def nonrenewable_indices(self) -> list[int]:
        # Solver applies total-consumption capacity for both "N" and "D"
        return [i for i, lbl in enumerate(self.resource_labels)
                if lbl.upper().startswith(("N", "D"))]

    @classmethod
    def from_file(cls, path: Path) -> "RcpspMmProblem":
        text = path.read_text(encoding="utf-8", errors="replace")
        parsed = parse_single_instance(text)
        return cls(
            source_instance=path.name,
            n_jobs=parsed["jobs_total"],
            horizon=parsed["horizon"],
            precedence=parsed["precedence"],
            requests=parsed["requests"],
            capacities=parsed["capacities"],
            resource_labels=parsed["resource_labels"],
        )
