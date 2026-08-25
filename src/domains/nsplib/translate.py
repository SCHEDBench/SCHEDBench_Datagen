"""
NSPLib (.nsp + .gen) -> higher-diversity themed NL JSON translator.

This version preserves the canonical NSPLib parsing/output compatibility while
separating:
  1. structural diversity from an offline JSON template library
  2. lightweight world/theme lexicalization from a world-theme JSON library
"""

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.pipeline import (
    load_translation_bool_flag, seeded_rng, stable_int, stable_choice,
    paraphrase_choice, theme_int, shuffle_rng,
    THEMING_ENABLED, PARAPHRASING_ENABLED,
)


PLAIN_THEME = {
    "theme":                  "scheduling problem",
    "setting_label":          "scheduling system",
    "problem_label":          "nurse rostering problem",
    "schedule_label":         "schedule",
    "worker_label_singular":  "nurse",
    "worker_label_plural":    "nurses",
    "shift_label_singular":   "shift",
    "shift_label_plural":     "shifts",
    "off_shift_label":        "off shift",
    "coverage_label":         "coverage",
    "preference_cost_label":  "preference cost",
    "case_label":             "case constraint set",
}

DEFAULT_ROOT_DIR = "data/nsplib/instances"
DEFAULT_CASES_DIR = "data/nsplib/instances/cases"
DEFAULT_OUTPUT_DIR = "outputs/raw-translations"
TARGET_GROUPS = ["N25"]
SHUFFLE_CONSTRAINTS = load_translation_bool_flag("shuffle", False)

def extract_number(filename: str) -> int:
    m = re.match(r"(\d+)\.(?:nsp|gen|cc)$", filename.lower())
    if not m:
        raise ValueError(f"Unexpected filename format: {filename}")
    return int(m.group(1))

def is_diverse_group(group_name: str) -> bool:
    return group_name == "N25"

def valid_case_for_group(case_num: int, group_name: str) -> bool:
    if is_diverse_group(group_name):
        return 1 <= case_num <= 8
    return False

def parse_nsp_file(path: Path):
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").rstrip("\n").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Empty .nsp file: {path}")
    header = lines[0].split()
    if len(header) != 3:
        raise ValueError(f"{path}: expected 3 ints in header, got: {lines[0]}")
    n_nurses, n_days, n_shifts = map(int, header)
    expected_nonempty = 1 + n_days + n_nurses
    if len(lines) != expected_nonempty:
        raise ValueError(f"{path}: expected {expected_nonempty} nonempty lines, found {len(lines)}")
    coverage = []
    for i in range(1, 1 + n_days):
        row = list(map(int, lines[i].split()))
        if len(row) != n_shifts:
            raise ValueError(f"{path}: coverage row {i} has {len(row)} values, expected {n_shifts}")
        coverage.append(row)
    preferences = []
    expected_pref_len = n_days * n_shifts
    for i in range(1 + n_days, 1 + n_days + n_nurses):
        row = list(map(int, lines[i].split()))
        if len(row) != expected_pref_len:
            raise ValueError(f"{path}: preference row {i} has {len(row)} values, expected {expected_pref_len}")
        preferences.append(row)
    return {"n_nurses": n_nurses, "n_days": n_days, "n_shifts": n_shifts, "coverage": coverage, "preferences": preferences}

def parse_case_file(path: Path):
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").rstrip("\n").splitlines() if ln.strip()]
    if len(lines) < 3:
        raise ValueError(f"Case file too short: {path}")
    d_s = list(map(int, lines[0].split()))
    if len(d_s) != 2:
        raise ValueError(f"{path}: first line must be 'D S'")
    n_days, n_shifts = d_s
    total_assign = list(map(int, lines[1].split()))
    if len(total_assign) != 2:
        raise ValueError(f"{path}: second line must have 2 ints for total assignments")
    min_total_assign, max_total_assign = total_assign
    consec_work = list(map(int, lines[2].split()))
    if len(consec_work) != 2:
        raise ValueError(f"{path}: third line must have 2 ints for consecutive working shifts")
    min_consec_work, max_consec_work = consec_work
    remaining = lines[3:]
    if len(remaining) != n_shifts:
        raise ValueError(f"{path}: expected {n_shifts} shift rows after header, found {len(remaining)}")
    shift_rules = []
    for idx, ln in enumerate(remaining, start=1):
        vals = list(map(int, ln.split()))
        if len(vals) != 4:
            raise ValueError(f"{path}: shift row {idx} must have 4 ints, got: {ln}")
        min_same, max_same, min_assign, max_assign = vals
        shift_rules.append({"shift": idx, "min_consec_same": min_same, "max_consec_same": max_same, "min_assignments": min_assign, "max_assignments": max_assign})
    return {"n_days": n_days, "n_shifts": n_shifts, "min_total_assign": min_total_assign, "max_total_assign": max_total_assign, "min_consec_work": min_consec_work, "max_consec_work": max_consec_work, "shift_rules": shift_rules}

SYSTEM_PROMPT = (Path(__file__).with_name("assets") / "system_prompt.txt").read_text(encoding="utf-8").rstrip("\n")
PROMPT_TEXT = (Path(__file__).with_name("assets") / "prompt_text.txt").read_text(encoding="utf-8").rstrip("\n")

ASSETS_DIR = Path(__file__).with_name("assets")
STRUCT_LIBRARY_PATH = ASSETS_DIR / "structs.json"
WORLD_LIBRARY_PATH = ASSETS_DIR / "world_themes.json"


def load_struct_library():
    with STRUCT_LIBRARY_PATH.open("r", encoding="utf-8") as handle:
        library = json.load(handle)

    required_paths = [
        ("situation", "intro"),
        ("situation", "counts"),
        ("situation", "case_reference"),
        ("situation", "closing"),
        ("base", "nurse_count"),
        ("base", "day_count"),
        ("base", "shift_count"),
        ("base", "one_shift_per_day"),
        ("shift_definition", "working"),
        ("shift_definition", "off"),
        ("coverage", "requirement"),
        ("preference", "assignment_cost"),
        ("case", "total_assignments"),
        ("case", "consecutive_work"),
        ("case", "shift_assignments"),
        ("case", "shift_consecutive"),
        ("case", "dimensions"),
    ]

    for path in required_paths:
        cursor = library
        for part in path:
            if part not in cursor:
                raise ValueError(f"Missing NSPLib struct library section: {'.'.join(path)}")
            cursor = cursor[part]
        if not isinstance(cursor, list) or not cursor:
            raise ValueError(f"NSPLib struct library section must be a non-empty list: {'.'.join(path)}")

    return library


def load_world_library():
    with WORLD_LIBRARY_PATH.open("r", encoding="utf-8") as handle:
        library = json.load(handle)

    themes = library.get("themes")
    if not isinstance(themes, dict) or not themes:
        raise ValueError("NSPLib world-theme library must define a non-empty 'themes' object.")

    required_fields = {
        "theme",
        "setting_label",
        "problem_label",
        "schedule_label",
        "worker_label_singular",
        "worker_label_plural",
        "shift_label_singular",
        "shift_label_plural",
        "off_shift_label",
        "coverage_label",
        "preference_cost_label",
        "case_label",
    }

    for theme_key, theme_payload in themes.items():
        missing = sorted(required_fields - set(theme_payload.keys()))
        if missing:
            raise ValueError(f"NSPLib world theme '{theme_key}' is missing required fields: {', '.join(missing)}")

    return library


STRUCT_LIBRARY = load_struct_library()
WORLD_LIBRARY = load_world_library()
THEMES = WORLD_LIBRARY["themes"]
THEME_KEYS = tuple(THEMES.keys())


def struct_options(*path):
    cursor = STRUCT_LIBRARY
    for part in path:
        cursor = cursor[part]
    return cursor


def render_template(template, context):
    return template.format(**context)


def count_text(value, singular, plural):
    label = singular if value == 1 else plural
    return f"{value} {label}"


def resolved_coverage_targets(parsed_nsp, day_idx):
    row = [int(value) for value in parsed_nsp["coverage"][day_idx]]
    n_nurses = int(parsed_nsp["n_nurses"])
    if sum(row) == n_nurses:
        return row

    working = row[:-1]
    off_target = n_nurses - sum(working)
    if off_target < 0:
        return row
    return working + [off_target]


def shift_reference(shift_idx_1based, n_shifts, theme):
    if shift_idx_1based == n_shifts:
        # Plain canonical form: "shift N (free/off shift)" when theming is off.
        if not THEMING_ENABLED:
            return f"shift {shift_idx_1based} (free/off shift)"
        return theme["off_shift_label"]
    return f"{theme['shift_label_singular']} {shift_idx_1based}"


def choose_theme(source_key, requested_theme=None):
    if requested_theme is not None:
        theme_key = requested_theme.strip().lower()
        if theme_key not in THEMES:
            available = ", ".join(THEME_KEYS)
            raise ValueError(f"Unknown NSPLib diversity theme '{requested_theme}'. Available: {available}")
        return theme_key
    return THEME_KEYS[theme_int(source_key, "theme") % len(THEME_KEYS)]


def rotate_and_take(pool, count, *key_parts):
    base_pool = list(pool)
    if count > len(base_pool):
        expanded = list(base_pool)
        suffix = 2
        while len(expanded) < count:
            expanded.extend(f"{name} {suffix}" for name in base_pool)
            suffix += 1
        base_pool = expanded
    offset = theme_int(*key_parts) % len(base_pool)
    rotated = list(base_pool[offset:]) + list(base_pool[:offset])
    return rotated[:count]


def build_worker_names(source_key, n_workers, theme):
    # Plain canonical naming: "nurse 1", "nurse 2", ... (lowercase singular,
    # 1-indexed) — the canonical plain (v1) wording.
    if not THEMING_ENABLED:
        return [f"{theme['worker_label_singular']} {idx}" for idx in range(1, n_workers + 1)]
    pool = theme.get("worker_name_pool")
    if isinstance(pool, list) and pool:
        names = rotate_and_take(pool, n_workers, source_key, "worker_name_pool")
    else:
        names = [f"{theme['worker_label_singular'].title()} {idx}" for idx in range(1, n_workers + 1)]
    if len(set(names)) != len(names):
        raise ValueError("Worker identifiers must be unique within an instance.")
    return names


def parse_instance_facts(group_name, nsp_path, case_num, case_path):
    parsed_nsp = parse_nsp_file(nsp_path)
    parsed_case = parse_case_file(case_path)

    if parsed_nsp["n_days"] != parsed_case["n_days"] or parsed_nsp["n_shifts"] != parsed_case["n_shifts"]:
        raise ValueError(f"Dimension mismatch: {nsp_path} vs {case_path}")

    inst_num = extract_number(nsp_path.name)
    source_instance = f"{group_name.lower()}_{inst_num}_case{case_num}"
    source_key = f"{source_instance}::{nsp_path.name}::{case_path.name}"

    return {
        "group_name": group_name,
        "instance_number": inst_num,
        "case_num": case_num,
        "source_key": source_key,
        "source_instance": source_instance,
        "case_file": case_path.name,
        "parsed_nsp": parsed_nsp,
        "parsed_case": parsed_case,
    }


def render_situation(facts, theme, worker_names):
    parsed_nsp = facts["parsed_nsp"]
    context = {
        "theme": theme["theme"],
        "setting_label": theme["setting_label"],
        "problem_label": theme["problem_label"],
        "schedule_label": theme["schedule_label"],
        "group_name": facts["group_name"],
        "instance_number": facts["instance_number"],
        "case_num": facts["case_num"],
        "worker_count": parsed_nsp["n_nurses"],
        "day_count": parsed_nsp["n_days"],
        "shift_count": parsed_nsp["n_shifts"],
        "worker_label_singular": theme["worker_label_singular"],
        "worker_label_plural": theme["worker_label_plural"],
        "shift_label_singular": theme["shift_label_singular"],
        "shift_label_plural": theme["shift_label_plural"],
        "worker_count_text": count_text(parsed_nsp["n_nurses"], theme["worker_label_singular"], theme["worker_label_plural"]),
        "day_count_text": count_text(parsed_nsp["n_days"], "day", "days"),
        "shift_count_text": count_text(parsed_nsp["n_shifts"], theme["shift_label_singular"], theme["shift_label_plural"]),
        "case_label": theme["case_label"],
    }
    intro = render_template(paraphrase_choice((facts["source_key"], "situation", "intro"), struct_options("situation", "intro")), context)
    counts = render_template(paraphrase_choice((facts["source_key"], "situation", "counts"), struct_options("situation", "counts")), context)
    case_reference = render_template(paraphrase_choice((facts["source_key"], "situation", "case_reference"), struct_options("situation", "case_reference")), context)
    closing = render_template(paraphrase_choice((facts["source_key"], "situation", "closing"), struct_options("situation", "closing")), context)

    # Worker name listing is themed-only — plain output omits it.
    worker_list = (
        f"The {theme['worker_label_plural']} are: {', '.join(worker_names)}."
        if THEMING_ENABLED else ""
    )

    return " ".join(p for p in (intro, counts, worker_list, case_reference, closing) if p)


def render_constraints(facts, theme, worker_names):
    parsed_nsp = facts["parsed_nsp"]
    parsed_case = facts["parsed_case"]
    source_key = facts["source_key"]
    n_shifts = parsed_nsp["n_shifts"]

    constraints = []

    # Plain-canonical leading count constraints (canonical plain ordering).
    # Always emitted via structs so themed paraphrasing still has a
    # rendering when those flags are on.
    count_context = {
        "worker_count": parsed_nsp["n_nurses"],
        "day_count": parsed_nsp["n_days"],
        "shift_count": n_shifts,
        "worker_label_singular": theme["worker_label_singular"],
        "worker_label_plural": theme["worker_label_plural"],
        "shift_label_singular": theme["shift_label_singular"],
        "shift_label_plural": theme["shift_label_plural"],
    }
    constraints.append(
        render_template(
            paraphrase_choice((source_key, "base", "nurse_count"), struct_options("base", "nurse_count")),
            count_context,
        )
    )
    constraints.append(
        render_template(
            paraphrase_choice((source_key, "base", "day_count"), struct_options("base", "day_count")),
            count_context,
        )
    )
    constraints.append(
        render_template(
            paraphrase_choice((source_key, "base", "shift_count"), struct_options("base", "shift_count")),
            count_context,
        )
    )

    base_template = paraphrase_choice((source_key, "base", "one_shift_per_day"), struct_options("base", "one_shift_per_day"))
    constraints.append(
        render_template(
            base_template,
            {
                "worker_label_singular": theme["worker_label_singular"],
                "shift_label_singular": theme["shift_label_singular"],
            },
        )
    )

    # Shift-definition sentences are themed-paraphrase-only structure: plain
    # output has no per-shift definitions, so only emit when paraphrasing is on.
    if PARAPHRASING_ENABLED:
        for shift_idx in range(1, n_shifts + 1):
            shift_kind = "off" if shift_idx == n_shifts else "working"
            template = paraphrase_choice((source_key, "shift_definition", shift_idx, shift_kind), struct_options("shift_definition", shift_kind))
            constraints.append(
                render_template(
                    template,
                    {
                        "shift_reference": shift_reference(shift_idx, n_shifts, theme),
                        "shift_id": shift_idx,
                        "off_shift_label": theme["off_shift_label"],
                    },
                )
            )

    for day_idx in range(parsed_nsp["n_days"]):
        targets = resolved_coverage_targets(parsed_nsp, day_idx)
        for shift_idx in range(n_shifts - 1):
            req = targets[shift_idx]
            template = paraphrase_choice(
                (source_key, "coverage", day_idx + 1, shift_idx + 1, req),
                struct_options("coverage", "requirement"),
            )
            constraints.append(
                render_template(
                    template,
                    {
                        "day": day_idx + 1,
                        "required": req,
                        "required_worker_text": count_text(req, theme["worker_label_singular"], theme["worker_label_plural"]),
                        "shift_reference": shift_reference(shift_idx + 1, n_shifts, theme),
                        "coverage_label": theme["coverage_label"],
                        "worker_label_singular": theme["worker_label_singular"],
                    },
                )
            )

    for nurse_idx in range(parsed_nsp["n_nurses"]):
        row = parsed_nsp["preferences"][nurse_idx]
        worker_name = worker_names[nurse_idx]
        for day_idx in range(parsed_nsp["n_days"]):
            for shift_idx in range(n_shifts):
                flat_idx = day_idx * n_shifts + shift_idx
                cost = row[flat_idx]
                template = paraphrase_choice(
                    (source_key, "preference", nurse_idx + 1, day_idx + 1, shift_idx + 1, cost),
                    struct_options("preference", "assignment_cost"),
                )
                constraints.append(
                    render_template(
                        template,
                        {
                            "worker_name": worker_name,
                            "day": day_idx + 1,
                            "shift_reference": shift_reference(shift_idx + 1, n_shifts, theme),
                            "cost": cost,
                            "preference_cost_label": theme["preference_cost_label"],
                        },
                    )
                )

    total_template = paraphrase_choice((source_key, "case", "total_assignments"), struct_options("case", "total_assignments"))
    constraints.append(
        render_template(
            total_template,
            {
                "worker_label_singular": theme["worker_label_singular"],
                "shift_label_plural": theme["shift_label_plural"],
                "min_total_assign": parsed_case["min_total_assign"],
                "max_total_assign": parsed_case["max_total_assign"],
            },
        )
    )

    consecutive_template = paraphrase_choice((source_key, "case", "consecutive_work"), struct_options("case", "consecutive_work"))
    constraints.append(
        render_template(
            consecutive_template,
            {
                "worker_label_singular": theme["worker_label_singular"],
                "min_consec_work": parsed_case["min_consec_work"],
                "max_consec_work": parsed_case["max_consec_work"],
            },
        )
    )

    for rule in parsed_case["shift_rules"]:
        shift_assign_template = paraphrase_choice(
            (source_key, "case", "shift_assignments", rule["shift"]),
            struct_options("case", "shift_assignments"),
        )
        constraints.append(
            render_template(
                shift_assign_template,
                {
                    "worker_label_singular": theme["worker_label_singular"],
                    "shift_label_singular": theme["shift_label_singular"],
                    "shift_reference": shift_reference(rule["shift"], n_shifts, theme),
                    "min_assignments": rule["min_assignments"],
                    "max_assignments": rule["max_assignments"],
                },
            )
        )

        shift_consecutive_template = paraphrase_choice(
            (source_key, "case", "shift_consecutive", rule["shift"]),
            struct_options("case", "shift_consecutive"),
        )
        constraints.append(
            render_template(
                shift_consecutive_template,
                {
                    "worker_label_singular": theme["worker_label_singular"],
                    "shift_label_singular": theme["shift_label_singular"],
                    "shift_reference": shift_reference(rule["shift"], n_shifts, theme),
                    "min_consec_same": rule["min_consec_same"],
                    "max_consec_same": rule["max_consec_same"],
                },
            )
        )

    dimension_template = paraphrase_choice((source_key, "case", "dimensions"), struct_options("case", "dimensions"))
    constraints.append(
        render_template(
            dimension_template,
            {
                "case_num": facts["case_num"],
                "day_count": parsed_case["n_days"],
                "shift_count": parsed_case["n_shifts"],
                "shift_label_plural": theme["shift_label_plural"],
                "case_label": theme["case_label"],
            },
        )
    )

    return constraints


def build_instance_record(group_name, nsp_path, case_num, case_path, requested_theme=None):
    facts = parse_instance_facts(group_name, nsp_path, case_num, case_path)
    if THEMING_ENABLED:
        theme_key = choose_theme(facts["source_key"], requested_theme=requested_theme)
        theme = THEMES[theme_key]
    else:
        theme_key = "plain"
        theme = PLAIN_THEME
    worker_names = build_worker_names(facts["source_key"], facts["parsed_nsp"]["n_nurses"], theme)

    return {
        "instance": facts["instance_number"],
        "case": case_num,
        "case_file": facts["case_file"],
        "source_instance": facts["source_instance"],
        "group": group_name,
        "theme": theme_key,
        "situation": render_situation(facts, theme, worker_names),
        "constraints": render_constraints(facts, theme, worker_names),
    }


def resolve_groups(root_dir, requested_groups):
    if requested_groups:
        return [group.strip() for group in requested_groups if group.strip()]
    existing_groups = []
    for group in TARGET_GROUPS:
        if (root_dir / group).exists():
            existing_groups.append(group)
    return existing_groups


def process_group(group_name, root_dir, cases_dir, output_dir, permute_constraints=False, limit=None, requested_theme=None):
    group_dir = root_dir / group_name
    nsp_files = sorted(group_dir.glob("*.nsp"), key=lambda path: extract_number(path.name))
    case_files = sorted(cases_dir.glob("*.gen"), key=lambda path: extract_number(path.name))

    valid_cases = [
        (extract_number(path.name), path)
        for path in case_files
        if valid_case_for_group(extract_number(path.name), group_name)
    ]

    label = f"nsplib.{group_name.lower()}"
    print(f"[translate] {label} found={len(nsp_files) * len(valid_cases)}", flush=True)
    instances = []
    instance_id = 1
    permute_rng = shuffle_rng() if permute_constraints else None

    for nsp_path in nsp_files:
        for case_num, case_path in valid_cases:
            if limit is not None and len(instances) >= limit:
                break
            inst = build_instance_record(group_name, nsp_path, case_num, case_path, requested_theme=requested_theme)
            constraints = list(inst["constraints"])
            if permute_constraints and permute_rng is not None:
                permute_rng.shuffle(constraints)

            instances.append(
                {
                    "instance": instance_id,
                    "case_file": inst["case_file"],
                    "source_instance": inst["source_instance"],
                    "group": inst["group"],
                    "theme": inst["theme"],
                    "situation": inst["situation"],
                    "constraints": constraints,
                }
            )
            instance_id += 1
        if limit is not None and len(instances) >= limit:
            break

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{group_name.lower()}_instances.json"
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump({"system_prompt": SYSTEM_PROMPT, "prompt_text": PROMPT_TEXT, "instances": instances}, handle, indent=2, ensure_ascii=False)
    print(f"[translate] {label} written={len(instances)} output={out_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Translate NSPLib instances to themed diverse NL JSON.")
    parser.add_argument(
        "--root_dir",
        default=DEFAULT_ROOT_DIR,
        help=f"Root directory containing NSPLib group folders (default: {DEFAULT_ROOT_DIR})",
    )
    parser.add_argument(
        "--cases_dir",
        default=DEFAULT_CASES_DIR,
        help=f"Directory containing .gen case constraint files (default: {DEFAULT_CASES_DIR})",
    )
    parser.add_argument(
        "--output_dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for per-group JSON files (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--groups",
        nargs="*",
        default=None,
        help="Specific NSPLib groups to process (default: all groups present under root_dir)",
    )
    parser.add_argument(
        "--theme",
        default=None,
        help="Force a specific world theme key (default: deterministic choice per instance)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of compiled instances per processed group (default: None)",
    )
    args = parser.parse_args()

    root_dir = Path(args.root_dir)
    cases_dir = Path(args.cases_dir)
    output_dir = Path(args.output_dir)

    groups = resolve_groups(root_dir, args.groups)
    if not groups:
        raise FileNotFoundError(f"No NSPLib group folders found under {root_dir}")

    for group in groups:
        process_group(
            group,
            root_dir,
            cases_dir,
            output_dir,
            permute_constraints=SHUFFLE_CONSTRAINTS,
            limit=args.limit,
            requested_theme=args.theme,
        )


if __name__ == "__main__":
    main()
