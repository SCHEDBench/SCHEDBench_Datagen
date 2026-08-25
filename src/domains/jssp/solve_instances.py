from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ortools.sat.python import cp_model

from utils.solutions_common import configure_solver, log_solution_batch, log_solution_output, write_solutions_json
from src.domains.jssp.translate import MAX_OPERATIONS


def load_instance(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def solve_jssp_instance(data: dict, time_limit: float, workers: int) -> int:
    model = cp_model.CpModel()
    jobs = {}
    horizon = 0

    for op in data["data"]:
        jobs.setdefault(op["job"], []).append(op)
        horizon += int(op["duration"])

    for ops in jobs.values():
        ops.sort(key=lambda item: item["operation"])

    starts = {}
    ends = {}
    machine_to_intervals: dict[int, list] = {}

    for job_id, ops in jobs.items():
        for op in ops:
            key = (job_id, op["operation"])
            duration = int(op["duration"])
            start = model.NewIntVar(0, horizon, f"start_{job_id}_{op['operation']}")
            end = model.NewIntVar(0, horizon, f"end_{job_id}_{op['operation']}")
            interval = model.NewIntervalVar(start, duration, end, f"int_{job_id}_{op['operation']}")
            starts[key] = start
            ends[key] = end
            machine_to_intervals.setdefault(int(op["machine"]), []).append(interval)

    for job_id, ops in jobs.items():
        for prev, nxt in zip(ops, ops[1:]):
            model.Add(
                starts[(job_id, nxt["operation"])] >= ends[(job_id, prev["operation"])]
            )

    for intervals in machine_to_intervals.values():
        model.AddNoOverlap(intervals)

    makespan = model.NewIntVar(0, horizon, "makespan")
    model.AddMaxEquality(
        makespan,
        [ends[(job_id, ops[-1]["operation"])] for job_id, ops in jobs.items()],
    )
    model.Minimize(makespan)

    solver = configure_solver(time_limit=time_limit, workers=workers)
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return -1
    return int(solver.Value(makespan))


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve JSPLib source instances and emit solution JSON.")
    parser.add_argument("--input_dir", default="data/jssp/instances")
    parser.add_argument("--output_file", default="outputs/solutions/jssp_solutions.json")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--max_operations",
        type=int,
        default=MAX_OPERATIONS,
        help=f"Skip instances with more than this many operations (default: {MAX_OPERATIONS})",
    )
    parser.add_argument("--time_limit", type=float, default=10.0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    files = sorted(input_dir.glob("*.json"))
    if args.limit is not None:
        files = files[: args.limit]

    records = []
    for path in files:
        data = load_instance(path)
        if len(data.get("data", [])) > args.max_operations:
            continue
        source_instance = data.get("instance", path.stem)
        solution = solve_jssp_instance(data, time_limit=args.time_limit, workers=args.workers)
        records.append({"source_instance": source_instance, "solution": solution})
        print(f"[solve] jssp [{len(records)}/{len(files)}] {source_instance} solution={solution}", flush=True)

    unsolved = sum(1 for record in records if record.get("solution", -1) < 0)
    log_solution_batch("jssp", selected=len(records), written=len(records), unsolved=unsolved)
    write_solutions_json(records, args.output_file)
    log_solution_output(args.output_file, records)


if __name__ == "__main__":
    main()
