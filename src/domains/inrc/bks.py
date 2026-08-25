from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.domains.inrc.translate import collect_txt_files
from utils.solutions_common import log_solution_batch, log_solution_output, write_solutions_json


def normalize_instance_name(name: str) -> str:
    return Path(name).stem.strip()


def load_solution_lookup(csv_path: Path) -> dict[str, int]:
    lookup: dict[str, int] = {}
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        required = {"instance", "obj."}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"CSV is missing required columns: {sorted(required)}")
        for row in reader:
            instance = normalize_instance_name(row["instance"])
            value = int(float(row["obj."]))
            prior = lookup.get(instance)
            lookup[instance] = value if prior is None else min(prior, value)
    return lookup


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract INRC solutions from canonical BKS files.")
    parser.add_argument("--root_dir", default="data/inrc-1/instances")
    parser.add_argument("--bks_file", default="data/inrc-1/bks/validator_output.csv")
    parser.add_argument("--horizons", nargs="*", default=["sprint", "medium", "long"])
    parser.add_argument("--output_file", default="outputs/solutions/inrc_solutions.json")
    args = parser.parse_args()

    solution_lookup = load_solution_lookup(Path(args.bks_file))
    records = []
    missing = []
    root_dir = Path(args.root_dir)

    for horizon in args.horizons:
        files = collect_txt_files(str(root_dir / horizon), recursive=True)
        horizon_records = 0
        for path_str in files:
            path = Path(path_str)
            source_instance = path.name
            solution = solution_lookup.get(normalize_instance_name(source_instance))
            if solution is None:
                missing.append(source_instance)
                continue
            records.append({"source_instance": source_instance, "solution": solution})
            horizon_records += 1
        log_solution_batch(f"inrc.{horizon}", selected=len(files), written=horizon_records)

    if missing:
        preview = ", ".join(missing[:10])
        raise SystemExit(
            f"Missing canonical INRC solutions for {len(missing)} instance(s): {preview}"
        )

    write_solutions_json(records, args.output_file)
    log_solution_output(args.output_file, records)


if __name__ == "__main__":
    main()
