from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ortools.sat.python import cp_model

from utils.solutions_common import configure_solver, log_solution_batch, log_solution_output, write_solutions_json
from src.domains.nsplib.translate import (
    extract_number,
    parse_case_file,
    parse_nsp_file,
    valid_case_for_group,
)


def run_lengths(bits: list[int]) -> list[int]:
    runs = []
    current = 0
    for bit in bits:
        if bit:
            current += 1
        elif current:
            runs.append(current)
            current = 0
    if current:
        runs.append(current)
    return runs


def resolved_coverage_targets(parsed_nsp: dict, day: int) -> list[int]:
    """
    Interpret the final shift as the explicit off shift when the raw coverage row
    does not sum to the roster size. This is the closest solvable interpretation
    of the current NL package: exact working-shift coverage plus the remaining
    workers assigned to the off shift.
    """
    row = [int(value) for value in parsed_nsp["coverage"][day]]
    n_nurses = int(parsed_nsp["n_nurses"])
    if sum(row) == n_nurses:
        return row

    working = row[:-1]
    off_target = n_nurses - sum(working)
    if off_target < 0:
        return row
    return working + [off_target]


def add_run_penalty_terms(
    model: cp_model.CpModel,
    bits: list[cp_model.IntVar],
    min_len: int,
    max_len: int,
    prefix: str,
) -> list[cp_model.LinearExpr]:
    penalty_terms = []
    n_bits = len(bits)
    for start in range(n_bits):
        for end in range(start, n_bits):
            run_len = end - start + 1
            penalty = max(0, run_len - max_len)
            if min_len > 0:
                penalty += max(0, min_len - run_len)
            if penalty <= 0:
                continue

            literals = [bits[day] for day in range(start, end + 1)]
            if start > 0:
                literals.append(bits[start - 1].Not())
            if end + 1 < n_bits:
                literals.append(bits[end + 1].Not())

            run_var = model.NewBoolVar(f"{prefix}_{start}_{end}")
            for lit in literals:
                model.AddImplication(run_var, lit)
            model.AddBoolOr([run_var] + [lit.Not() for lit in literals])
            penalty_terms.append(penalty * run_var)

    return penalty_terms


def compute_nsplib_score(parsed_nsp: dict, parsed_case: dict, assignment: dict[tuple[int, int], int]) -> int:
    n_nurses = parsed_nsp["n_nurses"]
    n_days = parsed_nsp["n_days"]
    n_shifts = parsed_nsp["n_shifts"]
    off_shift = n_shifts - 1

    total = 0
    for nurse in range(n_nurses):
        pref_row = parsed_nsp["preferences"][nurse]
        shifts = [assignment[(nurse, day)] for day in range(n_days)]
        work = [1 if shift != off_shift else 0 for shift in shifts]

        for day, shift in enumerate(shifts):
            total += pref_row[day * n_shifts + shift]

        total_work = sum(work)
        total += max(0, parsed_case["min_total_assign"] - total_work)
        total += max(0, total_work - parsed_case["max_total_assign"])

        for run in run_lengths(work):
            total += max(0, run - parsed_case["max_consec_work"])
            if parsed_case["min_consec_work"] > 0:
                total += max(0, parsed_case["min_consec_work"] - run)

        for shift_rule in parsed_case["shift_rules"]:
            shift = int(shift_rule["shift"]) - 1
            shift_bits = [1 if assigned_shift == shift else 0 for assigned_shift in shifts]
            shift_total = sum(shift_bits)
            total += max(0, int(shift_rule["min_assignments"]) - shift_total)
            total += max(0, shift_total - int(shift_rule["max_assignments"]))
            for run in run_lengths(shift_bits):
                total += max(0, run - int(shift_rule["max_consec_same"]))
                if int(shift_rule["min_consec_same"]) > 0:
                    total += max(0, int(shift_rule["min_consec_same"]) - run)

    return total


def solve_nsplib_instance(parsed_nsp: dict, parsed_case: dict, time_limit: float, workers: int) -> int | None:
    n_nurses = parsed_nsp["n_nurses"]
    n_days = parsed_nsp["n_days"]
    n_shifts = parsed_nsp["n_shifts"]

    model = cp_model.CpModel()
    x = {}
    work = {}

    for nurse in range(n_nurses):
        for day in range(n_days):
            choices = []
            for shift in range(n_shifts):
                var = model.NewBoolVar(f"x_{nurse}_{day}_{shift}")
                x[(nurse, day, shift)] = var
                choices.append(var)
            model.AddExactlyOne(choices)
            work[(nurse, day)] = model.NewBoolVar(f"work_{nurse}_{day}")
            model.Add(work[(nurse, day)] == sum(x[(nurse, day, shift)] for shift in range(n_shifts - 1)))

    for day in range(n_days):
        targets = resolved_coverage_targets(parsed_nsp, day)
        for shift in range(n_shifts):
            model.Add(
                sum(x[(nurse, day, shift)] for nurse in range(n_nurses))
                == int(targets[shift])
            )

    objective_terms = []
    for nurse in range(n_nurses):
        total_work = sum(work[(nurse, day)] for day in range(n_days))
        under_total = model.NewIntVar(0, n_days, f"under_total_{nurse}")
        over_total = model.NewIntVar(0, n_days, f"over_total_{nurse}")
        model.Add(under_total >= parsed_case["min_total_assign"] - total_work)
        model.Add(over_total >= total_work - parsed_case["max_total_assign"])
        objective_terms.append(under_total)
        objective_terms.append(over_total)
        objective_terms.extend(
            add_run_penalty_terms(
                model,
                [work[(nurse, day)] for day in range(n_days)],
                parsed_case["min_consec_work"],
                parsed_case["max_consec_work"],
                f"work_run_{nurse}",
            )
        )

        for shift_rule in parsed_case["shift_rules"]:
            shift = int(shift_rule["shift"]) - 1
            shift_vars = [x[(nurse, day, shift)] for day in range(n_days)]
            shift_total = sum(shift_vars)
            under_shift = model.NewIntVar(0, n_days, f"under_shift_{nurse}_{shift}")
            over_shift = model.NewIntVar(0, n_days, f"over_shift_{nurse}_{shift}")
            model.Add(under_shift >= int(shift_rule["min_assignments"]) - shift_total)
            model.Add(over_shift >= shift_total - int(shift_rule["max_assignments"]))
            objective_terms.append(under_shift)
            objective_terms.append(over_shift)
            objective_terms.extend(
                add_run_penalty_terms(
                    model,
                    shift_vars,
                    int(shift_rule["min_consec_same"]),
                    int(shift_rule["max_consec_same"]),
                    f"shift_run_{nurse}_{shift}",
                )
            )

        pref_row = parsed_nsp["preferences"][nurse]
        for day in range(n_days):
            for shift in range(n_shifts):
                cost = pref_row[day * n_shifts + shift]
                objective_terms.append(cost * x[(nurse, day, shift)])

    model.Minimize(sum(objective_terms))

    solver = configure_solver(time_limit=time_limit, workers=workers)
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    assignment = {}
    for nurse in range(n_nurses):
        for day in range(n_days):
            assigned_shift = off_shift = n_shifts - 1
            for shift in range(n_shifts):
                if solver.Value(x[(nurse, day, shift)]):
                    assigned_shift = shift
                    break
            assignment[(nurse, day)] = assigned_shift

    return compute_nsplib_score(parsed_nsp, parsed_case, assignment)


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve NSPLib source instances and emit solution JSON.")
    parser.add_argument("--root_dir", default="data/nsplib/instances")
    parser.add_argument("--cases_dir", default="data/nsplib/instances/cases")
    parser.add_argument("--groups", nargs="*", default=["N25"])
    parser.add_argument("--output_file", default="outputs/solutions/nsplib_solutions.json")
    parser.add_argument("--limit_per_group", type=int, default=None)
    parser.add_argument("--time_limit", type=float, default=10.0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    root_dir = Path(args.root_dir)
    cases_dir = Path(args.cases_dir)
    case_files = sorted(cases_dir.glob("*.gen"), key=lambda path: extract_number(path.name))

    records = []
    for group in args.groups:
        nsp_files = sorted((root_dir / group).glob("*.nsp"), key=lambda path: extract_number(path.name))
        if args.limit_per_group is not None:
            nsp_files = nsp_files[: args.limit_per_group]

        valid_cases = [
            (extract_number(path.name), path)
            for path in case_files
            if valid_case_for_group(extract_number(path.name), group)
        ]

        group_records = 0
        group_unsolved = 0
        for nsp_path in nsp_files:
            parsed_nsp = parse_nsp_file(nsp_path)
            for case_num, case_path in valid_cases:
                parsed_case = parse_case_file(case_path)
                source_instance = f"{group.lower()}_{extract_number(nsp_path.name)}_case{case_num}"
                solution = solve_nsplib_instance(
                    parsed_nsp,
                    parsed_case,
                    time_limit=args.time_limit,
                    workers=args.workers,
                )
                records.append({"source_instance": source_instance, "solution": solution})
                group_records += 1
                if solution is None:
                    group_unsolved += 1
                print(f"[solve] nsplib.{group.lower()} [{group_records}] {source_instance} solution={solution}", flush=True)
        log_solution_batch(
            f"nsplib.{group.lower()}",
            selected=len(nsp_files) * len(valid_cases),
            written=group_records,
            unsolved=group_unsolved,
        )

    write_solutions_json(records, args.output_file)
    log_solution_output(args.output_file, records)


if __name__ == "__main__":
    main()
