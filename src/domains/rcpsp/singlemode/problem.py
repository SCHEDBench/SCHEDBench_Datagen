"""RCPSP single-mode problem-data extraction. Wraps the existing parsers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.domains.rcpsp.singlemode.translate import (
    parse_capacities, parse_header_value,
    parse_precedence_relations, parse_requests,
)


@dataclass
class RcpspSmProblem:
    source_instance: str
    n_jobs: int                          # incl. dummy start (1) and dummy finish (n_jobs)
    horizon: int
    precedence: dict[int, list[int]]     # job -> list of successor jobs
    requests: dict[int, tuple[int, list[int]]]   # job -> (duration, resource_demands)
    capacities: list[int]                # one per resource

    @classmethod
    def from_file(cls, path: Path) -> "RcpspSmProblem":
        text = path.read_text(encoding="utf-8", errors="replace")
        return cls(
            source_instance=path.name,
            n_jobs=parse_header_value(text, "jobs (incl. supersource/sink )"),
            horizon=parse_header_value(text, "horizon"),
            precedence=parse_precedence_relations(text),
            requests=parse_requests(text),
            capacities=parse_capacities(text),
        )
