"""
Step 3 — Compile translated instances into one benchmark file.

This step:
1. Reads raw translation files from outputs/raw-translations
2. Reads verified solution mappings from outputs/solutions
3. Reads canonical BKS mappings from outputs/bks when available
4. Attaches solution, bks, and difficulty values when available
5. Warns if either or both are missing for any translated instance
6. Writes outputs/compiled/compiled_full.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from utils.pipeline import seeded_rng

BKS_DIR = Path("outputs/bks")
DIFFICULTY_SPLIT_FILE = Path("data/difficulty_split.json")


def infer_difficulty(source_instance: str) -> str | None:
    if not source_instance:
        return None

    s = str(source_instance).lower()

    if s.startswith("sprint"):
        return "easy"
    if s.startswith("medium"):
        return "medium"
    if s.startswith("long"):
        return "hard"

    if s.endswith(".mm"):
        if s.startswith("j10"):
            return "easy"
        if s.startswith("j20"):
            return "medium"
        if s.startswith("j30"):
            return "hard"
        return None

    if s.endswith(".sm"):
        if s.startswith("j30"):
            return "easy"
        if s.startswith("j60"):
            return "medium"
        if s.startswith("j90") or s.startswith("j120"):
            return "hard"
        return None

    return None

def load_difficulty_lookup(path: Path) -> dict[str, str]:
    if not path.exists() or not path.is_file():
        print(f"[step3] WARN: difficulty split file not found: {path}")
        return {}

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Difficulty split file must contain an object: {path}")

    lookup: dict[str, str] = {}
    for difficulty, items in data.items():
        if difficulty not in {"easy", "medium", "hard"}:
            continue
        if not isinstance(items, list):
            raise ValueError(f"Difficulty bucket {difficulty!r} must be a list in {path}")
        for item in items:
            if item in (None, ""):
                continue
            key = str(item)
            if key in lookup and lookup[key] != difficulty:
                raise ValueError(f"Conflicting difficulty value for source_instance={key!r}")
            lookup[key] = difficulty
    return lookup

def load_value_lookup(input_dir: Path, label: str) -> dict[str, object]:
    if not input_dir.exists() or not input_dir.is_dir():
        print(f"[step3] WARN: {label} directory not found: {input_dir}")
        return {}

    lookup: dict[str, object] = {}
    for json_file in sorted(input_dir.glob("*.json")):
        with json_file.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, list):
            continue
        for row in data:
            if not isinstance(row, dict):
                continue
            source = row.get("source_instance")
            if source in (None, ""):
                continue
            key = str(source)
            value = row.get("solution")
            if key in lookup and lookup[key] != value:
                raise ValueError(f"Conflicting {label} value for source_instance={key!r}")
            lookup[key] = value
    return lookup


def build_text(system_prompt: str, situation, constraints) -> str:
    parts: list[str] = []
    if system_prompt:
        parts.append(system_prompt)
    if situation:
        parts.append(str(situation))
    if constraints:
        if isinstance(constraints, list):
            parts.append("\n".join(str(c) for c in constraints))
        else:
            parts.append(str(constraints))
    return "\n\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3: Compile raw translations with matched solutions.")
    parser.add_argument("--input_dir", default="outputs/raw-translations")
    parser.add_argument("--solutions_dir", default="outputs/solutions")
    parser.add_argument("--output_file", default="outputs/compiled/compiled_full.json")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on total compiled instances.")
    parser.add_argument(
        "--sample_random",
        action="store_true",
        help="If set, randomly sample compiled instances before applying --limit.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    raw_files = sorted(input_dir.glob("*.json"))
    if not raw_files:
        raise FileNotFoundError(f"No raw translation JSON files found in: {input_dir}")

    solution_lookup = load_value_lookup(Path(args.solutions_dir), "solutions")
    bks_lookup = load_value_lookup(BKS_DIR, "bks")
    difficulty_lookup = load_difficulty_lookup(DIFFICULTY_SPLIT_FILE)

    print("=== Step 3: Compile ===")
    print(f"Input dir:     {input_dir}")
    print(f"Solutions dir: {args.solutions_dir}")
    print(f"BKS dir:       {BKS_DIR}")
    print(f"Output file:   {args.output_file}")
    print(f"Raw files:     {len(raw_files)}")
    print(f"Solutions:     {len(solution_lookup)}\n")
    print(f"BKS:           {len(bks_lookup)}\n")

    merged = []
    total_seen = 0
    total_added = 0
    total_missing_solution = 0
    total_missing_bks = 0
    total_missing_both = 0
    total_missing_source = 0
    missing_both_sources: list[str] = []
    missing_source_rows: list[str] = []

    for raw_file in raw_files:
        with raw_file.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict) or not isinstance(payload.get("instances"), list):
            print(f"[step3] SKIP {raw_file.name}: unsupported structure")
            continue

        system_prompt = payload.get("system_prompt", "")
        prompt_text = payload.get("prompt_text", "")
        seen = 0
        added = 0
        missing_solution = 0
        missing_bks = 0
        missing_both = 0
        missing_source = 0

        for record in payload["instances"]:
            if not isinstance(record, dict):
                continue

            seen += 1
            total_seen += 1

            source = record.get("source_instance")
            if source in (None, ""):
                missing_source += 1
                total_missing_source += 1
                missing_source_rows.append(f"{raw_file.name}:<missing source_instance>")
                continue

            solution = solution_lookup.get(str(source))
            bks = bks_lookup.get(str(source))
            difficulty = difficulty_lookup.get(str(source))
            if difficulty is None:
                difficulty = infer_difficulty(source)

            if solution is None:
                missing_solution += 1
                total_missing_solution += 1
            if bks is None:
                missing_bks += 1
                total_missing_bks += 1
            if solution is None and bks is None:
                missing_both += 1
                total_missing_both += 1
                missing_both_sources.append(str(source))

            merged.append(
                {
                    "instance": None,
                    "source_instance": source,
                    "problem_text": build_text(system_prompt, record.get("situation", ""), record.get("constraints", [])),
                    "prompt_text": prompt_text,
                    "solution": solution,
                    "bks": bks,
                    "difficulty": difficulty,
                }
            )
            added += 1
            total_added += 1

        print(
            f"{raw_file.name}: "
            f"seen={seen}, added={added}, missing_solution={missing_solution}, missing_bks={missing_bks}, missing_both={missing_both}, missing_source={missing_source}"
        )

    if total_missing_both:
        preview = ", ".join(missing_both_sources[:10])
        print(f"\n[step3] WARN: {total_missing_both} translated instance(s) have neither solution nor bks.", flush=True)
        print(f"[step3] WARN: missing-both preview: {preview}", flush=True)
    if total_missing_source:
        preview = ", ".join(missing_source_rows[:10])
        print(f"[step3] WARN: {total_missing_source} translated instance(s) were skipped due to missing source_instance.", flush=True)
        print(f"[step3] WARN: missing-source preview: {preview}", flush=True)

    if args.sample_random:
        seeded_rng().shuffle(merged)
        print("[step3] Random sampling enabled (deterministic, governed by config seed)")

    if args.limit is not None:
        merged = merged[: args.limit]

    for idx, rec in enumerate(merged, start=1):
        rec["instance"] = idx

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(merged, handle, indent=2, ensure_ascii=False)

    print(f"\nTotal seen:     {total_seen}")
    print(f"Total added:    {total_added}")
    print(f"Missing solution:{total_missing_solution}")
    print(f"Missing bks:    {total_missing_bks}")
    print(f"Missing both:   {total_missing_both}")
    print(f"Missing source: {total_missing_source}")
    print(f"Wrote {len(merged)} instances to: {output_path}")
    print("=== Step 3 complete ===")


if __name__ == "__main__":
    main()
