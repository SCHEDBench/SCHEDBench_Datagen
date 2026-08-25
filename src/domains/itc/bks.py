from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.solutions_common import log_solution_batch, log_solution_output, write_solutions_json


def normalize_instance_name(name: str) -> str:
    return Path(name).stem.strip()


def load_bks_lookup(path: Path) -> dict[str, int]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    lookup: dict[str, int] = {}
    for row in data:
        instance = row.get("instance")
        value = row.get("best_ub")
        if not instance or value is None:
            continue
        lookup[normalize_instance_name(str(instance))] = int(value)
    return lookup


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract ITC solutions from canonical BKS files.")
    parser.add_argument("--input_dir", default="data/itc/instances")
    parser.add_argument("--bks_file", default="data/itc/bks/bks.json")
    parser.add_argument("--output_file", default="outputs/solutions/itc_solutions.json")
    args = parser.parse_args()

    files = sorted(Path(args.input_dir).glob("comp*.ctt"))

    bks_lookup = load_bks_lookup(Path(args.bks_file))
    records = []
    missing = []

    for path in files:
        source_instance = path.name
        solution = bks_lookup.get(normalize_instance_name(source_instance))
        if solution is None:
            missing.append(source_instance)
            continue
        records.append({"source_instance": source_instance, "solution": solution})

    if missing:
        preview = ", ".join(missing[:10])
        raise SystemExit(
            f"Missing canonical ITC solutions for {len(missing)} instance(s): {preview}"
        )

    log_solution_batch("itc", selected=len(files), written=len(records))
    write_solutions_json(records, args.output_file)
    log_solution_output(args.output_file, records)


if __name__ == "__main__":
    main()
