from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ortools.sat.python import cp_model

from src.domains.rcpsp.singlemode.translate import (
    natural_key,
    parse_capacities,
    parse_header_value,
    parse_precedence_relations,
    parse_requests,
)
from utils.solutions_common import configure_solver, log_solution_batch, log_solution_output, write_solutions_json


def solve_single_mode(text: str, time_limit: float, workers: int) -> int:
    jobs_total = parse_header_value(text, "jobs (incl. supersource/sink )")
    horizon = parse_header_value(text, "horizon")
    precedence = parse_precedence_relations(text)
    requests = parse_requests(text)
    capacities = parse_capacities(text)

    model = cp_model.CpModel()
    starts = {}
    ends = {}
    intervals = {}

    for job in sorted(requests):
        duration, _resources = requests[job]
        start = model.NewIntVar(0, horizon, f"start_{job}")
        end = model.NewIntVar(0, horizon, f"end_{job}")
        interval = model.NewIntervalVar(start, duration, end, f"int_{job}")
        starts[job] = start
        ends[job] = end
        intervals[job] = interval

    model.Add(starts[1] == 0)

    for job, successors in precedence.items():
        duration = requests[job][0]
        for succ in successors:
            model.Add(starts[succ] >= starts[job] + duration)

    for resource_idx, capacity in enumerate(capacities):
        model.AddCumulative(
            [intervals[job] for job in sorted(requests)],
            [requests[job][1][resource_idx] for job in sorted(requests)],
            capacity,
        )

    makespan = starts[jobs_total]
    model.Minimize(makespan)
    solver = configure_solver(time_limit=time_limit, workers=workers)
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return -1
    return int(solver.Value(makespan))


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve RCPSP singlemode source instances and emit solution JSON.")
    parser.add_argument("--input_root", default="data/psplib/instances/singlemode")
    parser.add_argument("--output_file", default="outputs/solutions/rcpsp_single_solutions.json")
    parser.add_argument("--jsizes", nargs="*", default=["j30", "j60", "j90", "j120"])
    parser.add_argument("--limit_per_jsize", type=int, default=None)
    parser.add_argument("--time_limit", type=float, default=10.0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    records = []
    for jsize in args.jsizes:
        files = sorted((Path(args.input_root) / jsize).glob("*.sm"), key=lambda p: natural_key(p.name))
        if args.limit_per_jsize is not None:
            files = files[: args.limit_per_jsize]
        jsize_records = 0
        jsize_unsolved = 0
        for path in files:
            text = path.read_text(encoding="utf-8", errors="replace")
            solution = solve_single_mode(text, time_limit=args.time_limit, workers=args.workers)
            records.append({"source_instance": path.name, "solution": solution})
            jsize_records += 1
            if solution < 0:
                jsize_unsolved += 1
            print(f"[solve] rcpsp.singlemode.{jsize} [{jsize_records}/{len(files)}] {path.name} solution={solution}", flush=True)
        log_solution_batch(f"rcpsp.singlemode.{jsize}", selected=len(files), written=jsize_records, unsolved=jsize_unsolved)

    write_solutions_json(records, args.output_file)
    log_solution_output(args.output_file, records)


if __name__ == "__main__":
    main()
