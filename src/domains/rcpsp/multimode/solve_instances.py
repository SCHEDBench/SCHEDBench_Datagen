from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ortools.sat.python import cp_model

from src.domains.rcpsp.multimode.translate import (
    natural_key,
    parse_single_instance as parse_mm_instance,
)
from utils.solutions_common import configure_solver, log_solution_batch, log_solution_output, write_solutions_json


def solve_multi_mode(text: str, time_limit: float, workers: int) -> int:
    parsed = parse_mm_instance(text)
    jobs_total = parsed["jobs_total"]
    horizon = parsed["horizon"]
    precedence = parsed["precedence"]
    requests = parsed["requests"]
    capacities = parsed["capacities"]
    resource_labels = parsed["resource_labels"]

    model = cp_model.CpModel()
    starts = {}
    ends = {}
    presence = {}
    mode_resources = {}

    for job in sorted(requests):
        starts[job] = model.NewIntVar(0, horizon, f"start_{job}")
        ends[job] = model.NewIntVar(0, horizon, f"end_{job}")
        local_presence = []
        for mode_info in requests[job]:
            mode = int(mode_info["mode"])
            active = model.NewBoolVar(f"mode_{job}_{mode}")
            _interval = model.NewOptionalIntervalVar(
                starts[job],
                int(mode_info["duration"]),
                ends[job],
                active,
                f"int_{job}_{mode}",
            )
            presence[(job, mode)] = active
            local_presence.append(active)
            mode_resources[(job, mode)] = [int(v) for v in mode_info["resources"]]
        model.AddExactlyOne(local_presence)

    model.Add(starts[1] == 0)

    for job, info in precedence.items():
        for succ in info["successors"]:
            model.Add(starts[succ] >= ends[job])

    for resource_idx, label in enumerate(resource_labels):
        if label.startswith(("R", "D")):
            intervals = []
            demands = []
            for job in sorted(requests):
                for mode_info in requests[job]:
                    mode = int(mode_info["mode"])
                    intervals.append(
                        model.NewOptionalIntervalVar(
                            starts[job],
                            int(mode_info["duration"]),
                            ends[job],
                            presence[(job, mode)],
                            f"cum_{job}_{mode}_{resource_idx}",
                        )
                    )
                    demands.append(mode_resources[(job, mode)][resource_idx])
            model.AddCumulative(intervals, demands, capacities[resource_idx])

    for resource_idx, label in enumerate(resource_labels):
        if label.startswith(("N", "D")):
            model.Add(
                sum(
                    presence[(job, int(mode_info["mode"]))] * mode_resources[(job, int(mode_info["mode"]))][resource_idx]
                    for job in sorted(requests)
                    for mode_info in requests[job]
                )
                <= capacities[resource_idx]
            )

    makespan = starts[jobs_total]
    model.Minimize(makespan)
    solver = configure_solver(time_limit=time_limit, workers=workers)
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return -1
    return int(solver.Value(makespan))


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve RCPSP multimode source instances and emit solution JSON.")
    parser.add_argument("--input_root", default="data/psplib/instances/multimode")
    parser.add_argument("--output_file", default="outputs/solutions/rcpsp_multi_solutions.json")
    parser.add_argument("--jsizes", nargs="*", default=["j10", "j20", "j30"])
    parser.add_argument("--limit_per_jsize", type=int, default=None)
    parser.add_argument("--time_limit", type=float, default=10.0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    records = []
    for jsize in args.jsizes:
        files = sorted((Path(args.input_root) / jsize).glob("*.mm"), key=lambda p: natural_key(p.name))
        if args.limit_per_jsize is not None:
            files = files[: args.limit_per_jsize]
        jsize_records = 0
        jsize_unsolved = 0
        for path in files:
            text = path.read_text(encoding="utf-8", errors="replace")
            solution = solve_multi_mode(text, time_limit=args.time_limit, workers=args.workers)
            records.append({"source_instance": path.name, "solution": solution})
            jsize_records += 1
            if solution < 0:
                jsize_unsolved += 1
            print(f"[solve] rcpsp.multimode.{jsize} [{jsize_records}/{len(files)}] {path.name} solution={solution}", flush=True)
        log_solution_batch(f"rcpsp.multimode.{jsize}", selected=len(files), written=jsize_records, unsolved=jsize_unsolved)

    write_solutions_json(records, args.output_file)
    log_solution_output(args.output_file, records)


if __name__ == "__main__":
    main()
