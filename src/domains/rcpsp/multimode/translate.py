"""
RCPSP Multi-Mode (.mm files) -> higher-diversity NL JSON translator.

This version preserves canonical multimode RCPSP semantics while
separating:
  1. structural diversity from a curated offline JSON library
  2. world/theme lexical diversity from a world-theme JSON library
"""

import argparse
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import re

from utils.pipeline import (
    load_translation_bool_flag, seeded_rng, stable_int, stable_choice,
    paraphrase_choice, theme_int, shuffle_rng,
    THEMING_ENABLED, PARAPHRASING_ENABLED,
)
from typing import Dict, List, Tuple


# =============================================================================
# CONFIG DEFAULTS
# =============================================================================

DEFAULT_JSIZES = ["j10", "j20", "j30"]
SHUFFLE_CONSTRAINTS = load_translation_bool_flag("shuffle", False)
ATOMIC_PRECEDENCE = True
INCLUDE_MODE_SELECTION_SENTENCES = True
INCLUDE_ZERO_RESOURCE_PHRASES = True


# =============================================================================
# HELPERS
# =============================================================================

def natural_key(text: str):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def normalize_spaces(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def join_int_list(items: List[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def read_mm_files(input_dir: Path) -> List[Tuple[str, str]]:
    """Returns list of (filename, text) for all .mm files in a folder."""
    members = []
    files = sorted(input_dir.glob("*.mm"), key=lambda p: natural_key(p.name))
    for f in files:
        text = f.read_text(encoding="utf-8", errors="replace")
        members.append((f.name, text))
    return members


def parse_header_value(text: str, label: str) -> int:
    pattern = rf"{re.escape(label)}\s*:\s*(\d+)"
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Could not find header value for: {label}")
    return int(match.group(1))


def extract_block(text: str, start_label: str, end_label: str = None) -> str:
    start_idx = text.find(start_label)
    if start_idx == -1:
        raise ValueError(f"Could not find block start: {start_label}")

    start_idx += len(start_label)

    if end_label is None:
        block = text[start_idx:]
    else:
        end_idx = text.find(end_label, start_idx)
        if end_idx == -1:
            raise ValueError(f"Could not find block end: {end_label}")
        block = text[start_idx:end_idx]

    return block.strip()


def parse_project_information(text: str) -> Dict[str, int]:
    block = extract_block(text, "PROJECT INFORMATION:", "************************************************************************")
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]

    data_line = None
    for line in reversed(lines):
        if re.search(r"\d", line):
            data_line = line
            break

    if data_line is None:
        raise ValueError("Could not parse PROJECT INFORMATION block.")

    nums = list(map(int, re.findall(r"-?\d+", data_line)))
    if len(nums) < 6:
        raise ValueError(f"Unexpected PROJECT INFORMATION line: {data_line}")

    return {
        "project_number": nums[0],
        "real_jobs": nums[1],
        "release_date": nums[2],
        "due_date": nums[3],
        "tard_cost": nums[4],
        "mpm_time": nums[5],
    }


def parse_precedence_relations(text: str) -> Dict[int, Dict]:
    block = extract_block(text, "PRECEDENCE RELATIONS:", "************************************************************************")
    lines = [ln.rstrip() for ln in block.splitlines()]

    data = {}
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith("jobnr.") or set(stripped) <= {"-"}:
            continue

        parts = stripped.split()
        if len(parts) < 3:
            continue

        job = int(parts[0])
        modes = int(parts[1])
        num_succ = int(parts[2])
        successors = list(map(int, parts[3:])) if len(parts) > 3 else []

        if len(successors) != num_succ:
            raise ValueError(
                f"Precedence parse mismatch for job {job}: expected {num_succ} successors, got {len(successors)}"
            )

        data[job] = {
            "modes": modes,
            "successors": successors,
        }

    return data


def parse_requests_durations(text: str) -> Tuple[Dict[int, List[Dict]], List[str]]:
    """Parses multimode REQUESTS/DURATIONS block."""
    block = extract_block(text, "REQUESTS/DURATIONS:", "************************************************************************")
    lines = [ln.rstrip("\n") for ln in block.splitlines() if ln.strip()]

    header_idx = None
    for i, line in enumerate(lines):
        if line.strip().lower().startswith("jobnr."):
            header_idx = i
            break

    if header_idx is None:
        raise ValueError("Could not find REQUESTS/DURATIONS header row.")

    header_line = lines[header_idx].strip()
    resource_labels = re.findall(r"[RND]\s+\d+", header_line, flags=re.IGNORECASE)
    num_resources = len(resource_labels)

    data_lines = lines[header_idx + 1 :]

    requests: Dict[int, List[Dict]] = {}
    current_job = None

    for line in data_lines:
        stripped = line.strip()
        if not stripped or set(stripped) <= {"-"}:
            continue

        parts = line.split()

        # New job row: job mode duration <resource vector>
        if len(parts) == 3 + num_resources and re.fullmatch(r"\d+", parts[0]):
            job = int(parts[0])
            mode = int(parts[1])
            duration = int(parts[2])
            resources = list(map(int, parts[3:]))

            current_job = job
            requests.setdefault(job, []).append({
                "mode": mode,
                "duration": duration,
                "resources": resources,
            })

        # Continuation mode row: mode duration <resource vector>
        elif len(parts) == 2 + num_resources and current_job is not None:
            mode = int(parts[0])
            duration = int(parts[1])
            resources = list(map(int, parts[2:]))

            requests[current_job].append({
                "mode": mode,
                "duration": duration,
                "resources": resources,
            })
        else:
            raise ValueError(f"Could not parse REQUESTS/DURATIONS line: {line}")

    return requests, resource_labels


def parse_resource_availabilities(text: str) -> List[int]:
    block = extract_block(text, "RESOURCEAVAILABILITIES:")
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]

    capacities_line = None
    for line in reversed(lines):
        if re.search(r"\d", line):
            capacities_line = line
            break

    if capacities_line is None:
        raise ValueError("Could not parse RESOURCEAVAILABILITIES block.")

    capacities = list(map(int, re.findall(r"-?\d+", capacities_line)))
    return capacities


def format_resource_label(label: str) -> str:
    label = normalize_spaces(label).upper()
    if label.startswith("R "):
        return f"renewable resource {label.split()[1]}"
    if label.startswith("N "):
        return f"nonrenewable resource {label.split()[1]}"
    if label.startswith("D "):
        return f"doubly constrained resource {label.split()[1]}"
    return f"resource {label}"


def format_resource_phrase(amount: int, label: str) -> str:
    name = format_resource_label(label)
    unit = "unit" if amount == 1 else "units"
    return f"{amount} {unit} of {name}"


def build_capacity_sentences(capacities: List[int], resource_labels: List[str]) -> List[str]:
    sents = []
    for label, cap in zip(resource_labels, capacities):
        sents.append(f"{format_resource_label(label).capitalize()} has capacity {cap}.")
    return sents


def build_mode_sentence(job: int, mode: int, duration: int, resources: List[int], resource_labels: List[str]) -> str:
    if not INCLUDE_ZERO_RESOURCE_PHRASES:
        nonzero = [(label, amt) for label, amt in zip(resource_labels, resources) if amt != 0]
        if nonzero:
            req_text = join_int_list([format_resource_phrase(amt, label) for label, amt in nonzero])
        else:
            req_text = "no resources"
    else:
        req_text = join_int_list([
            format_resource_phrase(amt, label) for label, amt in zip(resource_labels, resources)
        ])

    return (
        f"In mode {mode}, activity {job} has duration {duration} "
        f"and requires {req_text} while active."
    )


def build_precedence_sentences(precedence: Dict[int, Dict]) -> List[str]:
    sentences = []

    if ATOMIC_PRECEDENCE:
        for job in sorted(precedence):
            successors = precedence[job]["successors"]
            for succ in successors:
                sentences.append(f"Activity {job} must finish before activity {succ} can start.")
    else:
        for job in sorted(precedence):
            successors = precedence[job]["successors"]
            if not successors:
                continue
            if len(successors) == 1:
                sentences.append(f"Activity {job} must finish before activity {successors[0]} can start.")
            else:
                succ_text = join_int_list([str(x) for x in successors])
                sentences.append(f"Activity {job} must finish before activities {succ_text} can start.")

    return sentences


def build_activity_sentences(
    requests: Dict[int, List[Dict]],
    precedence: Dict[int, Dict],
    total_jobs_including_dummy: int,
    resource_labels: List[str],
) -> List[str]:
    sents = []

    for job in sorted(requests):
        modes = requests[job]

        if INCLUDE_MODE_SELECTION_SENTENCES and len(modes) > 1:
            sents.append(f"Exactly one mode must be selected for activity {job}.")

        for mode_info in modes:
            sents.append(
                build_mode_sentence(
                    job=job,
                    mode=mode_info["mode"],
                    duration=mode_info["duration"],
                    resources=mode_info["resources"],
                    resource_labels=resource_labels,
                )
            )

    return sents


def shuffle_constraints_blocks(
    resource_sents: List[str],
    precedence_sents: List[str],
    activity_sents: List[str],
    rng: random.Random,
    shuffle: bool,
) -> List[str]:
    if not shuffle:
        return resource_sents + precedence_sents + activity_sents

    all_sents = resource_sents + precedence_sents + activity_sents
    rng.shuffle(all_sents)
    return all_sents


def parse_single_instance(text: str) -> Dict:
    jobs_total = parse_header_value(text, "jobs (incl. supersource/sink )")
    horizon = parse_header_value(text, "horizon")
    renewable_resources = parse_header_value(text, "  - renewable")
    nonrenewable_resources = parse_header_value(text, "  - nonrenewable")
    doubly_constrained_resources = parse_header_value(text, "  - doubly constrained")

    project_info = parse_project_information(text)
    precedence = parse_precedence_relations(text)
    requests, request_resource_labels = parse_requests_durations(text)
    capacities = parse_resource_availabilities(text)

    if len(capacities) != len(request_resource_labels):
        raise ValueError(
            f"Capacity/resource-label mismatch: got {len(capacities)} capacities vs {len(request_resource_labels)} labels"
        )

    if len(precedence) != jobs_total:
        raise ValueError(
            f"Precedence job count mismatch: expected {jobs_total}, got {len(precedence)}"
        )

    if len(requests) != jobs_total:
        raise ValueError(
            f"Requests job count mismatch: expected {jobs_total}, got {len(requests)}"
        )

    return {
        "jobs_total": jobs_total,
        "horizon": horizon,
        "renewable_resources": renewable_resources,
        "nonrenewable_resources": nonrenewable_resources,
        "doubly_constrained_resources": doubly_constrained_resources,
        "project_info": project_info,
        "precedence": precedence,
        "requests": requests,
        "capacities": capacities,
        "resource_labels": request_resource_labels,
    }


def build_situation(parsed: Dict) -> str:
    real_jobs = parsed["project_info"]["real_jobs"]
    jobs_total = parsed["jobs_total"]
    renewable_resources = parsed["renewable_resources"]
    nonrenewable_resources = parsed["nonrenewable_resources"]
    doubly_constrained_resources = parsed["doubly_constrained_resources"]

    parts = [
        f"There is one project with {real_jobs} real activities",
        f"{jobs_total} total activities including a dummy start and dummy end activity",
        f"{renewable_resources} renewable resources",
    ]

    if nonrenewable_resources > 0:
        parts.append(f"{nonrenewable_resources} nonrenewable resources")
    if doubly_constrained_resources > 0:
        parts.append(f"{doubly_constrained_resources} doubly constrained resources")

    return ", ".join(parts[:-1]) + f", and {parts[-1]}."


def build_instance_record(instance_id: int, source_name: str, parsed: Dict, rng: random.Random, shuffle: bool) -> Dict:
    resource_sents = build_capacity_sentences(parsed["capacities"], parsed["resource_labels"])
    precedence_sents = build_precedence_sentences(parsed["precedence"])
    activity_sents = build_activity_sentences(
        requests=parsed["requests"],
        precedence=parsed["precedence"],
        total_jobs_including_dummy=parsed["jobs_total"],
        resource_labels=parsed["resource_labels"],
    )

    constraints = shuffle_constraints_blocks(
        resource_sents=resource_sents,
        precedence_sents=precedence_sents,
        activity_sents=activity_sents,
        rng=rng,
        shuffle=shuffle,
    )

    record = {
        "instance": instance_id,
        "source_instance": source_name,
        "situation": build_situation(parsed),
        "constraints": constraints,
    }

    return record


SYSTEM_PROMPT = (Path(__file__).with_name("assets") / "system_prompt.txt").read_text(encoding="utf-8")
PROMPT_TEXT = (Path(__file__).with_name("assets") / "prompt_text.txt").read_text(encoding="utf-8")


ASSETS_DIR = Path(__file__).with_name("assets")
STRUCT_LIBRARY_PATH = ASSETS_DIR / "structs.json"
WORLD_LIBRARY_PATH = ASSETS_DIR / "world_themes.json"


def load_struct_library():
    with STRUCT_LIBRARY_PATH.open("r", encoding="utf-8") as handle:
        library = json.load(handle)

    required = {
        ("situation", "intro"),
        ("situation", "renewable_resources"),
        ("situation", "nonrenewable_resources"),
        ("situation", "closing"),
        ("situation", "mode_demand_convention"),
        ("renewable_capacity",),
        ("nonrenewable_capacity",),
        ("mode_selection",),
        ("mode_definition",),
        ("precedence", "single"),
        ("precedence", "multi"),
    }
    for path in required:
        cursor = library
        for part in path:
            if part not in cursor:
                raise ValueError(f"Missing RCPSP multimode struct library section: {'.'.join(path)}")
            cursor = cursor[part]
        if not isinstance(cursor, list) or not cursor:
            raise ValueError(f"RCPSP multimode struct library section must be a non-empty list: {'.'.join(path)}")
    return library


def load_world_library():
    with WORLD_LIBRARY_PATH.open("r", encoding="utf-8") as handle:
        library = json.load(handle)

    themes = library.get("themes")
    modifiers = library.get("name_modifiers")
    if not isinstance(themes, dict) or not themes:
        raise ValueError("RCPSP multimode world-theme library must define a non-empty 'themes' object.")
    if not isinstance(modifiers, list) or not modifiers:
        raise ValueError("RCPSP multimode world-theme library must define a non-empty 'name_modifiers' list.")
    return library


STRUCT_LIBRARY = load_struct_library()
WORLD_LIBRARY = load_world_library()
THEMES = WORLD_LIBRARY["themes"]
NAME_MODIFIERS = tuple(WORLD_LIBRARY["name_modifiers"])
THEME_KEYS = tuple(THEMES.keys())


def oxford_join(items):
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def render_template(template, context):
    return template.format(**context)


def struct_options(*path):
    cursor = STRUCT_LIBRARY
    for part in path:
        cursor = cursor[part]
    return cursor


def quantity_text(amount, singular, plural):
    if amount == 1:
        return f"1 {singular}"
    return f"{amount} {plural}"


def unit_text(amount):
    return "1 unit" if amount == 1 else f"{amount} units"


def duration_text(duration, time_unit):
    if duration == 1:
        return f"1 {time_unit[:-1]}" if time_unit.endswith("s") else f"1 {time_unit}"
    return f"{duration} {time_unit}"


def generate_names_from_pool(pool, count, *key_parts):
    offset = theme_int(*key_parts) % len(pool)
    ordered_pool = list(pool[offset:]) + list(pool[:offset])
    names = []
    for idx in range(count):
        base = ordered_pool[idx % len(ordered_pool)]
        cycle = idx // len(ordered_pool)
        if cycle == 0:
            names.append(base)
        else:
            modifier_index = cycle - 1
            modifier = NAME_MODIFIERS[modifier_index % len(NAME_MODIFIERS)]
            modifier_round = modifier_index // len(NAME_MODIFIERS)
            if modifier_round == 0:
                names.append(f"{modifier} {base}")
            else:
                suffix = chr(ord("A") + modifier_round - 1)
                names.append(f"{modifier} {base} {suffix}")
    return names


def split_resource_labels(resource_labels):
    renewable = [label for label in resource_labels if label.startswith("R ")]
    nonrenewable = [label for label in resource_labels if label.startswith("N ")]
    doubly = [label for label in resource_labels if label.startswith("D ")]
    return renewable, nonrenewable, doubly


def extract_world_schema(source_name, parsed):
    renewable_labels, nonrenewable_labels, doubly_labels = split_resource_labels(parsed["resource_labels"])
    return {
        "source_name": source_name,
        "n_total_activities": parsed["jobs_total"],
        "n_real_activities": parsed["project_info"]["real_jobs"],
        "n_renewable_resources": len(renewable_labels),
        "n_nonrenewable_resources": len(nonrenewable_labels),
        "n_doubly_resources": len(doubly_labels),
        "resource_labels": list(parsed["resource_labels"]),
    }


def choose_theme(source_name, schema, requested_theme=None):
    if requested_theme is not None:
        theme_key = requested_theme.strip().lower()
        if theme_key not in THEMES:
            available = ", ".join(THEME_KEYS)
            raise ValueError(f"Unknown RCPSP multimode diversity theme '{requested_theme}'. Available: {available}")
        return theme_key
    return THEME_KEYS[theme_int(source_name, schema["n_real_activities"], schema["n_renewable_resources"], schema["n_nonrenewable_resources"], "theme") % len(THEME_KEYS)]


PLAIN_LABELS = {
    "theme":                                "scheduling project",
    "time_unit":                            "time units",
    "project_label":                        "project",
    "activity_label_singular":              "activity",
    "activity_label_plural":                "activities",
    # Resource label = bare noun ("resource"/"resources"). The intro template
    # supplies the "renewable"/"nonrenewable" qualifier as a separate literal,
    # matching the canonical plain wording.
    "renewable_resource_label_singular":    "resource",
    "renewable_resource_label_plural":      "resources",
    "nonrenewable_resource_label_singular": "resource",
    "nonrenewable_resource_label_plural":   "resources",
    "renewable_quantity_singular":          "unit",
    "renewable_quantity_plural":            "units",
}


def generate_plain_payload(schema):
    n_total = schema["n_total_activities"]
    n_renew = schema["n_renewable_resources"]
    n_nonrenew = schema["n_nonrenewable_resources"]
    return {
        "seed_word": "plain",
        **PLAIN_LABELS,
        "activity_names":            [f"Activity {i}" for i in range(1, n_total + 1)],
        "renewable_resource_names":  [f"renewable resource {i}" for i in range(1, n_renew + 1)],
        "nonrenewable_resource_names": [f"nonrenewable resource {i}" for i in range(1, n_nonrenew + 1)],
        "start_name": "start milestone",
        "end_name":   "finish milestone",
    }


def generate_world_payload(source_name, schema, requested_theme=None):
    theme_key = choose_theme(source_name, schema, requested_theme)
    theme = THEMES[theme_key]
    activity_names = [theme["start_name"]]
    activity_names.extend(
        generate_names_from_pool(
            theme["activity_base_names"],
            schema["n_real_activities"],
            source_name,
            theme["theme"],
            "activities",
        )
    )
    activity_names.append(theme["end_name"])
    renewable_names = generate_names_from_pool(
        theme["renewable_resource_base_names"],
        schema["n_renewable_resources"],
        source_name,
        theme["theme"],
        "renewable_resources",
    )
    nonrenewable_names = generate_names_from_pool(
        theme["nonrenewable_resource_base_names"],
        schema["n_nonrenewable_resources"],
        source_name,
        theme["theme"],
        "nonrenewable_resources",
    )
    return {
        "seed_word": theme_key,
        "theme": theme["theme"],
        "time_unit": theme["time_unit"],
        "project_label": theme["project_label"],
        "activity_label_singular": theme["activity_label_singular"],
        "activity_label_plural": theme["activity_label_plural"],
        "renewable_resource_label_singular": theme["renewable_resource_label_singular"],
        "renewable_resource_label_plural": theme["renewable_resource_label_plural"],
        "nonrenewable_resource_label_singular": theme["nonrenewable_resource_label_singular"],
        "nonrenewable_resource_label_plural": theme["nonrenewable_resource_label_plural"],
        "renewable_quantity_singular": theme["renewable_quantity_singular"],
        "renewable_quantity_plural": theme["renewable_quantity_plural"],
        "activity_names": activity_names,
        "renewable_resource_names": renewable_names,
        "nonrenewable_resource_names": nonrenewable_names,
        "start_name": theme["start_name"],
        "end_name": theme["end_name"],
    }


def validate_world_payload(world, schema):
    if len(world.get("activity_names", [])) < schema["n_total_activities"]:
        raise ValueError("World payload does not cover all activities.")
    if len(world.get("renewable_resource_names", [])) < schema["n_renewable_resources"]:
        raise ValueError("World payload does not cover all renewable resources.")
    if len(world.get("nonrenewable_resource_names", [])) < schema["n_nonrenewable_resources"]:
        raise ValueError("World payload does not cover all nonrenewable resources.")
    if len(set(world["activity_names"][:schema["n_total_activities"]])) != schema["n_total_activities"]:
        raise ValueError("Activity names are not unique in the required prefix.")
    if len(set(world["renewable_resource_names"][:schema["n_renewable_resources"]])) != schema["n_renewable_resources"]:
        raise ValueError("Renewable resource names are not unique in the required prefix.")
    if len(set(world["nonrenewable_resource_names"][:schema["n_nonrenewable_resources"]])) != schema["n_nonrenewable_resources"]:
        raise ValueError("Nonrenewable resource names are not unique in the required prefix.")


def materialize_world_schema(world_payload, schema):
    return {
        "theme_key": world_payload["seed_word"],
        "theme": world_payload["theme"],
        "time_unit": world_payload["time_unit"],
        "project_label": world_payload["project_label"],
        "activity_label_singular": world_payload["activity_label_singular"],
        "activity_label_plural": world_payload["activity_label_plural"],
        "renewable_resource_label_singular": world_payload["renewable_resource_label_singular"],
        "renewable_resource_label_plural": world_payload["renewable_resource_label_plural"],
        "nonrenewable_resource_label_singular": world_payload["nonrenewable_resource_label_singular"],
        "nonrenewable_resource_label_plural": world_payload["nonrenewable_resource_label_plural"],
        "renewable_quantity_singular": world_payload["renewable_quantity_singular"],
        "renewable_quantity_plural": world_payload["renewable_quantity_plural"],
        "activities": {
            str(idx): name
            for idx, name in enumerate(world_payload["activity_names"][:schema["n_total_activities"]], start=1)
        },
        "renewable_resources": {
            str(idx): name
            for idx, name in enumerate(world_payload["renewable_resource_names"][:schema["n_renewable_resources"]], start=1)
        },
        "nonrenewable_resources": {
            str(idx): name
            for idx, name in enumerate(world_payload["nonrenewable_resource_names"][:schema["n_nonrenewable_resources"]], start=1)
        },
        "start_name": world_payload["start_name"],
        "end_name": world_payload["end_name"],
        "world_schema": dict(schema),
    }


def activity_name(activity_id, schema):
    return schema["activities"][str(activity_id)]


def world_resource_name(label, schema):
    idx = label.split()[1]
    if label.startswith("R "):
        return schema["renewable_resources"][idx]
    if label.startswith("N "):
        return schema["nonrenewable_resources"][idx]
    raise ValueError(f"Unsupported resource label in multimode diversity translator: {label}")


def parse_single_instance(text):
    jobs_total = parse_header_value(text, "jobs (incl. supersource/sink )")
    horizon = parse_header_value(text, "horizon")
    renewable_resources = parse_header_value(text, "  - renewable")
    nonrenewable_resources = parse_header_value(text, "  - nonrenewable")
    doubly_constrained_resources = parse_header_value(text, "  - doubly constrained")

    project_info = parse_project_information(text)
    precedence = parse_precedence_relations(text)
    requests, request_resource_labels = parse_requests_durations(text)
    capacities = parse_resource_availabilities(text)

    if len(capacities) != len(request_resource_labels):
        raise ValueError(
            f"Capacity/resource-label mismatch: got {len(capacities)} capacities vs {len(request_resource_labels)} labels"
        )

    return {
        "jobs_total": jobs_total,
        "horizon": horizon,
        "renewable_resources": renewable_resources,
        "nonrenewable_resources": nonrenewable_resources,
        "doubly_constrained_resources": doubly_constrained_resources,
        "project_info": project_info,
        "precedence": precedence,
        "requests": requests,
        "capacities": capacities,
        "resource_labels": request_resource_labels,
    }


def build_mapping(source_name, schema, parsed):
    return {
        "instance_id": source_name,
        "theme_key": schema["theme_key"],
        "theme": schema["theme"],
        "project_label": schema["project_label"],
        "time_unit": schema["time_unit"],
        "activities": dict(schema["activities"]),
        "renewable_resources": dict(schema["renewable_resources"]),
        "nonrenewable_resources": dict(schema["nonrenewable_resources"]),
        "start_name": schema["start_name"],
        "end_name": schema["end_name"],
        "mode_counts": {str(job): len(modes) for job, modes in parsed["requests"].items()},
        "world_schema": dict(schema["world_schema"]),
    }


def build_situation(schema):
    world_schema = schema["world_schema"]
    n_renew = world_schema["n_renewable_resources"]
    n_nonrenew = world_schema["n_nonrenewable_resources"]

    # Build the plain-style resource summary clause used by intro[0]. When
    # both nonrenewable counts are 0 this is just the renewable clause with
    # "and" prefix; when nonrenewable exists, it joins them in plain grammar.
    renew_clause = f"{n_renew} renewable {schema['renewable_resource_label_plural']}"
    if n_nonrenew > 0:
        resource_summary = f"{renew_clause}, and {n_nonrenew} nonrenewable {schema['nonrenewable_resource_label_plural']}"
    else:
        resource_summary = f"and {renew_clause}"

    context = {
        "theme": schema["theme"],
        "project_label": schema["project_label"],
        "real_activities": world_schema["n_real_activities"],
        "total_activities": world_schema["n_total_activities"],
        "activity_label_plural": schema["activity_label_plural"],
        "renewable_resource_label_singular": schema["renewable_resource_label_singular"],
        "renewable_resource_label_plural": schema["renewable_resource_label_plural"],
        "nonrenewable_resource_label_singular": schema["nonrenewable_resource_label_singular"],
        "nonrenewable_resource_label_plural": schema["nonrenewable_resource_label_plural"],
        "renewable_resource_names": oxford_join(
            [schema["renewable_resources"][str(idx)] for idx in range(1, n_renew + 1)]
        ),
        "nonrenewable_resource_names": oxford_join(
            [schema["nonrenewable_resources"][str(idx)] for idx in range(1, n_nonrenew + 1)]
        ) if n_nonrenew > 0 else "",
        "resource_summary": resource_summary,
    }

    intro = render_template(
        paraphrase_choice((schema["theme_key"], world_schema["source_name"], "situation", "intro"), struct_options("situation", "intro")),
        context,
    )
    renewable_resources = render_template(
        paraphrase_choice((schema["theme_key"], world_schema["source_name"], "situation", "renewable_resources"), struct_options("situation", "renewable_resources")),
        context,
    )
    nonrenewable_resources = render_template(
        paraphrase_choice((schema["theme_key"], world_schema["source_name"], "situation", "nonrenewable_resources"), struct_options("situation", "nonrenewable_resources")),
        context,
    ) if n_nonrenew > 0 else ""
    closing = render_template(
        paraphrase_choice((schema["theme_key"], world_schema["source_name"], "situation", "closing"), struct_options("situation", "closing")),
        context,
    )
    convention = render_template(
        paraphrase_choice((schema["theme_key"], world_schema["source_name"], "situation", "mode_demand_convention"), struct_options("situation", "mode_demand_convention")),
        context,
    )
    return " ".join(p for p in (intro, renewable_resources, nonrenewable_resources, closing, convention) if p)


def build_capacity_sentences(parsed, schema, source_name):
    sentences = []
    for idx, (label, capacity) in enumerate(zip(parsed["resource_labels"], parsed["capacities"]), start=1):
        resource = world_resource_name(label, schema)
        capacity_text = quantity_text(capacity, schema["renewable_quantity_singular"], schema["renewable_quantity_plural"]) if label.startswith("R ") else unit_text(capacity)
        if label.startswith("R "):
            template = paraphrase_choice((source_name, "renewable_capacity", idx), struct_options("renewable_capacity"))
        elif label.startswith("N "):
            template = paraphrase_choice((source_name, "nonrenewable_capacity", idx), struct_options("nonrenewable_capacity"))
        else:
            raise ValueError("Diverse2 multimode translator does not support doubly constrained resources.")
        sentences.append(render_template(template, {
            "resource": resource,
            "resource_capitalized": resource[0].upper() + resource[1:] if resource else resource,
            "capacity_text": capacity_text,
            "capacity_int": capacity,
        }))
    return sentences


def renewable_clause(resources, resource_labels, schema):
    parts = []
    for label, amount in zip(resource_labels, resources):
        if not label.startswith("R ") or amount == 0:
            continue
        amount_text = quantity_text(amount, schema["renewable_quantity_singular"], schema["renewable_quantity_plural"])
        parts.append(f"{amount_text} from {world_resource_name(label, schema)}")
    if parts:
        return f"requires {oxford_join(parts)} while active"
    return "requires no renewable resources while active"


def nonrenewable_clause(resources, resource_labels, schema):
    parts = []
    for label, amount in zip(resource_labels, resources):
        if not label.startswith("N ") or amount == 0:
            continue
        parts.append(f"{unit_text(amount)} from {world_resource_name(label, schema)}")
    if parts:
        return f"consumes {oxford_join(parts)} for the project as a whole"
    return "consumes no nonrenewable resources under this mode"


def build_mode_sentences(parsed, schema, source_name):
    sentences = []
    for job in sorted(parsed["requests"]):
        activity = activity_name(job, schema)
        # Mid-sentence form: lowercase first char for plain ("Activity J" ->
        # "activity J"); preserve themed proper-noun casing otherwise.
        activity_lower = (activity[0].lower() + activity[1:]) if (activity and not THEMING_ENABLED) else activity
        modes = parsed["requests"][job]

        if len(modes) > 1:
            template = paraphrase_choice((source_name, "mode_selection", job), struct_options("mode_selection"))
            sentences.append(render_template(template, {
                "activity": activity,
                "activity_lower": activity_lower,
            }))

        for mode_info in modes:
            # Plain-canonical demand text: every resource (R + N), including
            # zeros, joined with oxford grammar.
            demand_parts = []
            for label, amt in zip(parsed["resource_labels"], mode_info["resources"]):
                rname = world_resource_name(label, schema)
                unit = "unit" if amt == 1 else "units"
                demand_parts.append(f"{amt} {unit} of {rname}")
            demand_text_plain = oxford_join(demand_parts) if demand_parts else "no resources"

            context = {
                "activity": activity,
                "activity_lower": activity_lower,
                "mode": mode_info["mode"],
                "duration_phrase": duration_text(mode_info["duration"], schema["time_unit"]),
                "duration_int": mode_info["duration"],
                "demand_text_plain": demand_text_plain,
                "renewable_clause": renewable_clause(mode_info["resources"], parsed["resource_labels"], schema),
                "nonrenewable_clause": nonrenewable_clause(mode_info["resources"], parsed["resource_labels"], schema),
            }
            template = paraphrase_choice((source_name, "mode_definition", job, mode_info["mode"]), struct_options("mode_definition"))
            sentences.append(render_template(template, context))
    return sentences


def build_precedence_sentences(parsed, schema, source_name):
    sentences = []
    single_templates = struct_options("precedence", "single")
    multi_templates = struct_options("precedence", "multi")

    def _lower_form(name):
        if THEMING_ENABLED:
            return name
        return (name[0].lower() + name[1:]) if name else name

    for job in sorted(parsed["precedence"]):
        successors = parsed["precedence"][job]["successors"]
        if not successors:
            continue
        predecessor = activity_name(job, schema)
        successor_names = [activity_name(succ, schema) for succ in successors]

        # When paraphrasing is off, emit one sentence per (predecessor, successor)
        # pair using the single-successor template — keeps the canonical
        # atomic-precedence behavior.
        if (not PARAPHRASING_ENABLED) or len(successor_names) == 1:
            for succ_name in successor_names:
                template = paraphrase_choice(
                    (source_name, "precedence", job, succ_name), single_templates,
                )
                context = {
                    "predecessor": predecessor,
                    "successor": succ_name,
                    "successor_lower": _lower_form(succ_name),
                    "successor_list": succ_name,
                }
                sentences.append(render_template(template, context))
        else:
            template = paraphrase_choice((source_name, "precedence", job), multi_templates)
            context = {
                "predecessor": predecessor,
                "successor": successor_names[0],
                "successor_lower": _lower_form(successor_names[0]),
                "successor_list": oxford_join(successor_names),
            }
            sentences.append(render_template(template, context))
    return sentences


def build_constraints(parsed, schema, source_name, shuffle=True):
    # Order: capacity, precedence, mode — the canonical plain (v1) ordering
    # (when shuffle is off).
    sentences = []
    sentences.extend(build_capacity_sentences(parsed, schema, source_name))
    sentences.extend(build_precedence_sentences(parsed, schema, source_name))
    sentences.extend(build_mode_sentences(parsed, schema, source_name))
    if shuffle:
        shuffle_rng(source_name, "permute_constraints").shuffle(sentences)
    return sentences


def process_jsize(input_dir: Path, jsize: str, limit: int = None, requested_theme: str | None = None, shuffle: bool = SHUFFLE_CONSTRAINTS):
    instances = []
    jsize_dir = input_dir / jsize
    if not jsize_dir.exists():
        raise FileNotFoundError(f"Directory not found: {jsize_dir}")

    members = read_mm_files(jsize_dir)
    if limit is not None:
        members = members[:limit]

    print(f"[translate] rcpsp.multimode.{jsize} found={len(members)}", flush=True)
    for idx, (source_name, text) in enumerate(members, start=1):
        try:
            parsed = parse_single_instance(text)
            if parsed["doubly_constrained_resources"] > 0:
                raise ValueError("Diverse2 multimode translation does not support doubly constrained resources.")

            world_schema = extract_world_schema(source_name, parsed)
            if THEMING_ENABLED:
                world_payload = generate_world_payload(source_name, world_schema, requested_theme)
            else:
                world_payload = generate_plain_payload(world_schema)
            validate_world_payload(world_payload, world_schema)
            schema = materialize_world_schema(world_payload, world_schema)

            instances.append({
                "instance": idx,
                "source_instance": source_name,
                "situation": build_situation(schema),
                "constraints": build_constraints(parsed, schema, source_name, shuffle=shuffle),
                "mapping": build_mapping(source_name, schema, parsed),
            })
        except Exception as exc:
            print(f"[translate] rcpsp.multimode.{jsize} error file={source_name}: {exc}", flush=True)
            continue
    return instances


def main():
    parser = argparse.ArgumentParser(description="Translate RCPSP multimode .mm files to higher-diversity NL JSON.")
    parser.add_argument(
        "--input_dir",
        default="data/psplib/instances/multimode",
        help="Directory containing jsize folders with .mm files (default: data/psplib/instances/multimode)",
    )
    parser.add_argument(
        "--jsize",
        choices=DEFAULT_JSIZES,
        required=True,
        help=f"Job set size: {', '.join(DEFAULT_JSIZES)}",
    )
    parser.add_argument(
        "--output_file",
        required=True,
        help="Output JSON path.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of instances to process (default: None, process all)",
    )
    parser.add_argument(
        "--theme",
        default=None,
        help=f"Optional fixed theme key. Available: {', '.join(THEME_KEYS)}",
    )
    args = parser.parse_args()

    instances = process_jsize(
        Path(args.input_dir),
        args.jsize,
        limit=args.limit,
        requested_theme=args.theme,
        shuffle=SHUFFLE_CONSTRAINTS,
    )

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump({"system_prompt": SYSTEM_PROMPT, "prompt_text": PROMPT_TEXT, "instances": instances}, handle, indent=2, ensure_ascii=False)
    print(f"[translate] rcpsp.multimode.{args.jsize} written={len(instances)} output={args.output_file}", flush=True)


if __name__ == "__main__":
    main()
