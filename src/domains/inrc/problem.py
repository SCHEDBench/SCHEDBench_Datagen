"""INRC-I problem-data extraction. Wraps the existing parser."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from src.domains.inrc.translate import parse_instance_facts


@dataclass
class InrcProblem:
    source_instance: str
    start_date: str
    n_days: int

    skills: list[str]
    shift_types: dict       # code -> {code, name, start, end, n_skills, skills}
    contracts: dict         # contract_id -> {..., constraints, pattern_ids, weekend_definition}
    patterns: dict          # pattern_id -> {id, weight, declared_length, sequence: [{shift, day}]}
    employees: dict         # emp_id -> {..., contract_id, skills}
    dow_cover: list         # [{day_of_week, shift_code, skill, count}]
    date_cover: list        # [{date, shift_code, skill, count}]

    # request lists each = [{employee_id, date, shift_code?, weight}]
    day_off_requests: list
    day_on_requests: list
    shift_off_requests: list
    shift_on_requests: list

    def shift_code_set(self) -> set[str]:
        return set(self.shift_types.keys())

    def employee_id_set(self) -> set[str]:
        return set(self.employees.keys())

    def day_of_week_for(self, day_of_month_1based: int) -> str:
        """Convert day-of-month (1-based, relative to start_date) to ISO weekday name."""
        try:
            d0 = date.fromisoformat(self.start_date)
            d  = d0 + timedelta(days=day_of_month_1based - 1)
            return d.strftime("%A")
        except Exception:
            return "Unknown"

    @classmethod
    def from_file(cls, path: Path) -> "InrcProblem":
        facts = parse_instance_facts(path)
        return cls(
            source_instance=facts["source_instance"],
            start_date=facts["start_date"],
            n_days=int(facts.get("n_days") or 28),
            skills=facts["skills"],
            shift_types=facts["shift_types"],
            contracts=facts["contracts"],
            patterns=facts.get("patterns", {}),
            employees=facts["employees"],
            dow_cover=facts["dow_cover"],
            date_cover=facts["date_cover"],
            day_off_requests=facts["day_off_requests"],
            day_on_requests=facts["day_on_requests"],
            shift_off_requests=facts["shift_off_requests"],
            shift_on_requests=facts["shift_on_requests"],
        )
