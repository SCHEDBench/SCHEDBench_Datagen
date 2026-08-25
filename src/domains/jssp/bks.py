from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.solutions_common import log_solution_batch, log_solution_output, write_solutions_json


def load_instance(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_bks_lookup(path: Path) -> dict[str, int]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    lookup: dict[str, int] = {}
    for row in data:
        source_instance = row.get("instance")
        solution = row.get("upper_bound")
        if not source_instance or solution is None:
            continue
        lookup[str(source_instance)] = int(solution)
    return lookup


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract JSPLib solutions from canonical BKS files.")
    parser.add_argument("--input_dir", default="data/jssp/instances")
    parser.add_argument("--bks_file", default="data/jssp/bks/bks.json")
    parser.add_argument("--output_file", default="outputs/solutions/jssp_solutions.json")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    files = sorted(input_dir.glob("*.json"))

    bks_lookup = load_bks_lookup(Path(args.bks_file))
    records = []
    missing = []

    for path in files:
        data = load_instance(path)
        source_instance = data.get("instance", path.stem)
        solution = bks_lookup.get(source_instance)
        if solution is None:
            missing.append(source_instance)
            continue

        records.append({"source_instance": source_instance, "solution": solution})

    if missing:
        preview = ", ".join(missing[:10])
        raise SystemExit(
            f"Missing canonical JSPLib solutions for {len(missing)} instance(s): {preview}"
        )

    log_solution_batch("jssp", selected=len(files), written=len(records))
    write_solutions_json(records, args.output_file)
    log_solution_output(args.output_file, records)


if __name__ == "__main__":
    main()
