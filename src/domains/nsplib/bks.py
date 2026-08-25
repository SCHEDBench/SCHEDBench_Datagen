from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.domains.nsplib.translate import (
    extract_number,
    valid_case_for_group,
)
from utils.solutions_common import log_solution_batch, log_solution_output, write_solutions_json


GROUPS = ("N25",)
GROUP_SOL_COLS = {"N25": 1}


def clean_num(value: str) -> int:
    value = str(value).strip().replace(",", "")
    if value == "":
        raise ValueError("Empty numeric field")
    return int(float(value))


def parse_case_tables(csv_path: Path) -> dict[int, dict[str, dict[int, int]]]:
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))

    case_tables: dict[int, dict[str, dict[int, int]]] = {}
    i = 0
    while i < len(rows):
        row = rows[i]
        first = row[0].strip() if row else ""
        match = re.fullmatch(r"Case\s+(\d+):\s*Table\s*1", first)
        if not match:
            i += 1
            continue

        case_num = int(match.group(1))
        case_tables[case_num] = {group: {} for group in GROUPS}
        j = i + 3
        while j < len(rows):
            data_row = rows[j]
            if not data_row:
                break
            first_cell = data_row[0].strip() if data_row else ""
            if not re.fullmatch(r"\d+", first_cell):
                break

            file_no = int(first_cell)
            for group, sol_col in GROUP_SOL_COLS.items():
                if sol_col < len(data_row) and data_row[sol_col].strip():
                    case_tables[case_num][group][file_no] = clean_num(data_row[sol_col])
            j += 1
        i = j

    if not case_tables:
        raise ValueError("No NSPLib case tables found in BKS CSV.")
    return case_tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract NSPLib solutions from canonical BKS files.")
    parser.add_argument("--root_dir", default="data/nsplib/instances")
    parser.add_argument("--cases_dir", default="data/nsplib/instances/cases")
    parser.add_argument("--bks_file", default="data/nsplib/bks/BKS_Solutions_NSPLib_5000_Schedules_Diverse.csv")
    parser.add_argument("--groups", nargs="*", default=["N25"])
    parser.add_argument("--output_file", default="outputs/solutions/nsplib_solutions.json")
    args = parser.parse_args()

    root_dir = Path(args.root_dir)
    cases_dir = Path(args.cases_dir)
    case_files = sorted(cases_dir.glob("*.gen"), key=lambda path: extract_number(path.name))
    case_tables = parse_case_tables(Path(args.bks_file))

    records = []
    missing = []

    for group in args.groups:
        nsp_files = sorted((root_dir / group).glob("*.nsp"), key=lambda path: extract_number(path.name))

        valid_cases = [
            extract_number(path.name)
            for path in case_files
            if valid_case_for_group(extract_number(path.name), group)
        ]

        group_records = 0
        for nsp_path in nsp_files:
            inst_num = extract_number(nsp_path.name)
            for case_num in valid_cases:
                source_instance = f"{group.lower()}_{inst_num}_case{case_num}"
                solution = case_tables.get(case_num, {}).get(group, {}).get(inst_num)
                if solution is None:
                    missing.append(source_instance)
                    continue
                records.append({"source_instance": source_instance, "solution": solution})
                group_records += 1
        log_solution_batch(f"nsplib.{group.lower()}", selected=len(nsp_files) * len(valid_cases), written=group_records)

    if missing:
        preview = ", ".join(missing[:10])
        raise SystemExit(
            f"Missing canonical NSPLib solutions for {len(missing)} instance(s): {preview}"
        )

    write_solutions_json(records, args.output_file)
    log_solution_output(args.output_file, records)


if __name__ == "__main__":
    main()
