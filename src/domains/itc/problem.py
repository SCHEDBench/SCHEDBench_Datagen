"""ITC 2007 (UD2) problem-data extraction. Wraps the existing .ctt parser."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.domains.itc.translate import parse_itc_file


@dataclass
class ItcProblem:
    source_instance: str
    n_days: int
    n_periods_per_day: int
    courses:  list[dict]      # {course, teacher, lectures, min_days, students}
    rooms:    list[dict]      # {room, capacity}
    curricula: list[dict]     # {curriculum, n_courses, courses}
    unavailability: list[dict]   # {course, day, period}

    def course_lookup(self) -> dict[str, dict]:
        return {c["course"]: c for c in self.courses}

    def room_lookup(self) -> dict[str, dict]:
        return {r["room"]: r for r in self.rooms}

    def teacher_courses(self) -> dict[str, list[str]]:
        by_teacher: dict[str, list[str]] = {}
        for c in self.courses:
            by_teacher.setdefault(c["teacher"], []).append(c["course"])
        return by_teacher

    def course_curricula(self) -> dict[str, list[str]]:
        """course -> curricula it belongs to"""
        out: dict[str, list[str]] = {}
        for cur in self.curricula:
            for course in cur["courses"]:
                out.setdefault(course, []).append(cur["curriculum"])
        return out

    def blocked_slots(self) -> set[tuple[str, int, int]]:
        return {(u["course"], u["day"], u["period"]) for u in self.unavailability}

    @classmethod
    def from_file(cls, path: Path) -> "ItcProblem":
        parsed = parse_itc_file(path)
        meta = parsed["meta"]
        return cls(
            source_instance=path.name,
            n_days=int(meta.get("Days", 5)),
            n_periods_per_day=int(meta.get("Periods_per_day", 6)),
            courses=parsed["courses"],
            rooms=parsed["rooms"],
            curricula=parsed["curricula"],
            unavailability=parsed["unavailability"],
        )
