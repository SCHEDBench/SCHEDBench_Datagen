from __future__ import annotations

import json
from pathlib import Path

from ortools.sat.python import cp_model


def configure_solver(time_limit: float, workers: int, log_search_progress: bool = False) -> cp_model.CpSolver:
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = workers
    solver.parameters.log_search_progress = log_search_progress
    return solver


def write_solutions_json(records: list[dict], output_file: str | Path) -> None:
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(records, handle, indent=2, ensure_ascii=False)


def log_solution_batch(label: str, selected: int, written: int, unsolved: int = 0) -> None:
    parts = [f"[solutions] {label}", f"selected={selected}", f"written={written}"]
    if unsolved:
        parts.append(f"unsolved={unsolved}")
    print(" ".join(parts), flush=True)


def log_solution_output(output_file: str | Path, records: list[dict]) -> None:
    print(f"[solutions] output={output_file} records={len(records)}", flush=True)


def bool_and(model: cp_model.CpModel, variables: list[cp_model.IntVar], name: str) -> cp_model.IntVar:
    out = model.NewBoolVar(name)
    for var in variables:
        model.Add(out <= var)
    model.Add(out >= sum(variables) - len(variables) + 1)
    return out
