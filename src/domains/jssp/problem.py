"""JSPLib problem-data extraction. Source-format-agnostic structured representation
consumed by solver, scorer, and verifier."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class JsspOperation:
    job_id: int          # 0-indexed
    op_index: int        # 0-indexed step within the job
    machine_id: int      # 0-indexed
    duration: int


@dataclass
class JsspProblem:
    source_instance: str
    n_jobs: int
    n_machines: int
    operations: list[JsspOperation]   # flat list, all jobs

    def jobs_dict(self) -> dict[int, list[JsspOperation]]:
        """Operations grouped by job, sorted by op_index."""
        jobs: dict[int, list[JsspOperation]] = {}
        for op in self.operations:
            jobs.setdefault(op.job_id, []).append(op)
        for job_id in jobs:
            jobs[job_id].sort(key=lambda o: o.op_index)
        return jobs

    @classmethod
    def from_file(cls, path: Path) -> "JsspProblem":
        with path.open("r", encoding="utf-8") as h:
            data = json.load(h)
        ops = [
            JsspOperation(
                job_id=int(o["job"]),
                op_index=int(o["operation"]),
                machine_id=int(o["machine"]),
                duration=int(o["duration"]),
            )
            for o in data["data"]
        ]
        return cls(
            source_instance=data.get("instance", path.stem),
            n_jobs=int(data["jobs"]),
            n_machines=int(data["machines"]),
            operations=ops,
        )
