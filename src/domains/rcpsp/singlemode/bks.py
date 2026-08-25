from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.solutions_common import log_solution_batch, log_solution_output, write_solutions_json
from src.domains.rcpsp.singlemode.translate import natural_key


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def source_filename(jsize: str, par: int, inst: int) -> str:
    return f"{jsize}{par}_{inst}.sm"


def parse_sm_opt(path: Path, jsize: str) -> dict[str, int]:
    lookup: dict[str, int] = {}
    row_re = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(?:[\d.]+)\s*$")
    for line in read_text(path).splitlines():
        match = row_re.match(line)
        if match:
            par, inst, solution = map(int, match.groups())
            lookup[source_filename(jsize, par, inst)] = solution
    return lookup


def parse_sm_hrs(path: Path, jsize: str) -> dict[str, int]:
    lookup: dict[str, int] = {}
    row_re = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\d+)\b")
    for line in read_text(path).splitlines():
        match = row_re.match(line)
        if match:
            par, inst, solution = map(int, match.groups())
            lookup[source_filename(jsize, par, inst)] = solution
    return lookup


def load_bks_lookup(bks_root: Path, jsize: str) -> dict[str, int]:
    if jsize == "j30":
        return parse_sm_opt(bks_root / "singlemode" / "j30opt.sm", jsize)
    if jsize == "j60":
        return parse_sm_hrs(bks_root / "singlemode" / "j60hrs.sm", jsize)
    if jsize == "j90":
        return parse_sm_hrs(bks_root / "singlemode" / "j90hrs.sm", jsize)
    if jsize == "j120":
        return parse_sm_hrs(bks_root / "singlemode" / "j120hrs.sm", jsize)
    raise ValueError(f"Unsupported singlemode RCPSP jsize: {jsize}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract RCPSP singlemode solutions from canonical BKS files.")
    parser.add_argument("--bks_root", default="data/psplib/bks")
    parser.add_argument("--input_root", default="data/psplib/instances/singlemode")
    parser.add_argument("--output_file", default="outputs/solutions/rcpsp_single_solutions.json")
    parser.add_argument("--jsizes", nargs="*", default=["j30", "j60", "j90", "j120"])
    args = parser.parse_args()

    bks_root = Path(args.bks_root)
    input_root = Path(args.input_root)
    records = []
    for jsize in args.jsizes:
        lookup = load_bks_lookup(bks_root, jsize)
        files = sorted((input_root / jsize).glob("*.sm"), key=lambda p: natural_key(p.name))
        jsize_records = 0
        for path in files:
            solution = lookup.get(path.name)
            if solution is None:
                continue
            records.append({"source_instance": path.name, "solution": solution})
            jsize_records += 1
        log_solution_batch(f"rcpsp.singlemode.{jsize}", selected=len(files), written=jsize_records)

    write_solutions_json(records, args.output_file)
    log_solution_output(args.output_file, records)


if __name__ == "__main__":
    main()
