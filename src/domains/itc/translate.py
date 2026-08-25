"""
ITC 2007 Curriculum-Based Course Timetabling -> semantically diverse NL JSON.

This translator preserves the formal content of the canonical .ctt instances while
rendering them through a deterministic "world" with:
  1. entity substitution
  2. canonical sentence structure

The output format matches the existing stage-1 schema:
  {
    "system_prompt": "...",
    "instances": [
      {
        "instance": 1,
        "source_instance": "comp01.ctt",
        "situation": "...",
        "constraints": [...],
        "diversity_metadata": {...}
      }
    ]
  }
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.io import save_json
from utils.pipeline import (
    load_translation_bool_flag, seeded_rng, stable_int, stable_choice,
    paraphrase_choice, theme_int, shuffle_rng,
    THEMING_ENABLED, PARAPHRASING_ENABLED,
)

SHUFFLE_CONSTRAINTS = load_translation_bool_flag("shuffle", False)


def parse_itc_file(filepath: Path):
    with open(filepath, "r", encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f]

    meta = {}
    courses = []
    rooms = []
    curricula = []
    unavailability = []

    section = None

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        if line.endswith(":"):
            section = line[:-1]
            continue

        if section is None and ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
            continue

        if section == "COURSES":
            parts = line.split()
            if len(parts) == 5:
                course, teacher, lectures, min_days, students = parts
                courses.append({
                    "course": course,
                    "teacher": teacher,
                    "lectures": int(lectures),
                    "min_days": int(min_days),
                    "students": int(students),
                })

        elif section == "ROOMS":
            parts = line.split()
            if len(parts) == 2:
                room, capacity = parts
                rooms.append({
                    "room": room,
                    "capacity": int(capacity),
                })

        elif section == "CURRICULA":
            parts = line.split()
            if len(parts) >= 3:
                curriculum = parts[0]
                n_courses = int(parts[1])
                course_list = parts[2:]

                if len(course_list) != n_courses:
                    raise ValueError(
                        f"Curriculum {curriculum} says {n_courses} courses but found {len(course_list)} in {filepath}"
                    )

                curricula.append({
                    "curriculum": curriculum,
                    "n_courses": n_courses,
                    "courses": course_list,
                })

        elif section == "UNAVAILABILITY_CONSTRAINTS":
            parts = line.split()
            if len(parts) == 3:
                course, day, period = parts
                unavailability.append({
                    "course": course,
                    "day": int(day),
                    "period": int(period),
                })

    return {
        "meta": meta,
        "courses": courses,
        "rooms": rooms,
        "curricula": curricula,
        "unavailability": unavailability,
    }


SYSTEM_PROMPT = (Path(__file__).with_name("assets") / "system_prompt.txt").read_text(encoding="utf-8").rstrip("\n")
PROMPT_TEXT = (Path(__file__).with_name("assets") / "prompt_text.txt").read_text(encoding="utf-8").rstrip("\n")

ASSETS_DIR = Path(__file__).with_name("assets")
STRUCTS_PATH = ASSETS_DIR / "structs.json"
WORLD_THEMES_PATH = ASSETS_DIR / "world_themes.json"


def load_asset_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


STRUCTS = load_asset_json(STRUCTS_PATH)
WORLD_THEMES = load_asset_json(WORLD_THEMES_PATH)
THEMES = WORLD_THEMES["themes"]
SEED_WORDS = tuple(STRUCTS["seed_words"])
DIRECT_VERB_BANKS = {key: tuple(values) for key, values in STRUCTS["direct_verb_banks"].items()}
SITUATION_TEMPLATES = tuple(STRUCTS["situation_templates"])
COURSE_TEMPLATES = tuple(STRUCTS["course_templates"])
ROOM_TEMPLATES = tuple(STRUCTS["room_templates"])
CURRICULUM_SINGLE_TEMPLATES = tuple(STRUCTS["curriculum_single_templates"])
CURRICULUM_PAIR_TEMPLATES = tuple(STRUCTS["curriculum_pair_templates"])
CURRICULUM_MULTI_TEMPLATES = tuple(STRUCTS["curriculum_multi_templates"])
UNAVAILABILITY_TEMPLATES = tuple(STRUCTS["unavailability_templates"])


def rotate_and_take(pool: Sequence[str], count: int, *key_parts: object) -> List[str]:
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


def join_readable(items: Sequence[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def singularize(noun_phrase: str) -> str:
    if noun_phrase.endswith("ies"):
        return noun_phrase[:-3] + "y"
    if noun_phrase.endswith("s"):
        return noun_phrase[:-1]
    return noun_phrase


def count_phrase(count: int, noun_phrase: str) -> str:
    unit = singularize(noun_phrase) if count == 1 else noun_phrase
    return f"{count} {unit}"


def display_name(name: str) -> str:
    if not name:
        return name
    # Plain mode preserves original ID casing.
    if not THEMING_ENABLED:
        return name
    return name[0].upper() + name[1:]


def generate_plain_payload(schema: dict) -> dict:
    """Plain identity payload: entity_map = bare IDs. Combined with structs
    options[0] this yields the canonical plain (v1) output."""
    return {
        "seed_word": "plain",
        "theme": "scheduling",
        "activity_names": list(schema["_course_ids"]),
        "worker_names":   list(schema["_teacher_ids"]),
        "location_names": list(schema["_room_ids"]),
        "crew_names":     list(schema["_curriculum_ids"]),
        "capacity_unit":  "students",
        "session_unit":   "lectures",
        "verb_banks":     {key: list(values) for key, values in DIRECT_VERB_BANKS.items()},
    }


# Plain label set — wording defines the canonical plain (v1) output.
ITC_PLAIN_LABELS = {
    "item_label_singular_cap":     "Course",
    "item_label_singular_lower":   "course",
    "item_label_plural":           "courses",
    "worker_label_singular":       "teacher",
    "session_label_plural":        "lectures",
    "capacity_label_plural":       "students",
    "location_label_singular_cap": "Room",
    "location_label_plural":       "rooms",
    "crew_label_singular_cap":     "Curriculum",
    "crew_label_plural":           "curricula",
    "unavail_phrase_plural":       "unavailability constraints",
}

# Themed label set — used in v3A/v4 so generic noun labels switch to themed
# equivalents. Theme-specific units (capacity_unit, session_unit) override
# defaults from each theme entry in world_themes.json.
ITC_THEMED_DEFAULTS = {
    "item_label_singular_cap":     "Activity",
    "item_label_singular_lower":   "activity",
    "item_label_plural":           "activities",
    "worker_label_singular":       "lead",
    "session_label_plural":        "sessions",
    "capacity_label_plural":       "people",
    "location_label_singular_cap": "Venue",
    "location_label_plural":       "venues",
    "crew_label_singular_cap":     "Crew",
    "crew_label_plural":           "crews",
    "unavail_phrase_plural":       "blocked activity windows",
}


def itc_labels(world: dict) -> dict:
    """Return the label set to use for template rendering. When theming is
    off the plain labels are returned (v1 byte-equality). When theming is on
    themed defaults are returned, with session_unit/capacity_unit overriding."""
    if not THEMING_ENABLED:
        return dict(ITC_PLAIN_LABELS)
    labels = dict(ITC_THEMED_DEFAULTS)
    if world.get("session_unit"):
        labels["session_label_plural"] = world["session_unit"]
    if world.get("capacity_unit"):
        labels["capacity_label_plural"] = world["capacity_unit"]
    return labels


def extract_world_schema(parsed: dict) -> dict:
    teacher_ids = []
    seen_teachers = set()
    for course in parsed["courses"]:
        teacher = course["teacher"]
        if teacher not in seen_teachers:
            seen_teachers.add(teacher)
            teacher_ids.append(teacher)

    return {
        "n_courses": len(parsed["courses"]),
        "n_teachers": len(teacher_ids),
        "n_rooms": len(parsed["rooms"]),
        "n_curricula": len(parsed["curricula"]),
        "max_students": max(course["students"] for course in parsed["courses"]),
        "min_students": min(course["students"] for course in parsed["courses"]),
        "_course_ids": [course["course"] for course in parsed["courses"]],
        "_teacher_ids": teacher_ids,
        "_room_ids": [room["room"] for room in parsed["rooms"]],
        "_curriculum_ids": [curr["curriculum"] for curr in parsed["curricula"]],
    }


def choose_seed_word(source_file: str, schema: dict, requested_seed_word: str | None = None) -> str:
    if requested_seed_word:
        seed_word = requested_seed_word.strip().lower()
        if seed_word not in THEMES:
            raise ValueError(f"Unknown ITC diversity seed word '{seed_word}'. Available: {', '.join(SEED_WORDS)}")
        return seed_word
    idx = theme_int(source_file, schema["n_courses"], schema["n_teachers"], schema["n_rooms"]) % len(SEED_WORDS)
    return SEED_WORDS[idx]


def generate_world_payload(source_file: str, schema: dict, requested_seed_word: str | None = None) -> dict:
    seed_word = choose_seed_word(source_file, schema, requested_seed_word)
    theme = THEMES[seed_word]

    return {
        "seed_word": seed_word,
        "theme": theme["theme"],
        "activity_names": rotate_and_take(theme["activity_names"], schema["n_courses"], source_file, seed_word, "activities"),
        "worker_names": rotate_and_take(theme["worker_names"], schema["n_teachers"], source_file, seed_word, "workers"),
        "location_names": rotate_and_take(theme["location_names"], schema["n_rooms"], source_file, seed_word, "locations"),
        "crew_names": rotate_and_take(theme["crew_names"], schema["n_curricula"], source_file, seed_word, "crews"),
        "capacity_unit": theme["capacity_unit"],
        "session_unit": theme["session_unit"],
        "verb_banks": {key: list(values) for key, values in DIRECT_VERB_BANKS.items()},
    }


def validate_world_payload(world: dict, schema: dict) -> None:
    required = {
        "activity_names": schema["n_courses"],
        "worker_names": schema["n_teachers"],
        "location_names": schema["n_rooms"],
        "crew_names": schema["n_curricula"],
    }
    for field, minimum in required.items():
        values = world.get(field, [])
        if len(values) < minimum:
            raise ValueError(f"World payload field {field} has {len(values)} entries; expected at least {minimum}.")
        if len(set(values[:minimum])) != minimum:
            raise ValueError(f"World payload field {field} contains duplicate names in the required prefix.")

    verb_banks = world.get("verb_banks", {})
    for bank_name, bank in verb_banks.items():
        if len(bank) < 8:
            raise ValueError(f"Verb bank {bank_name} has only {len(bank)} entries; expected at least 8.")


def materialize_world_schema(world_payload: dict, schema: dict, source_file: str) -> dict:
    course_ids = schema["_course_ids"]
    teacher_ids = schema["_teacher_ids"]
    room_ids = schema["_room_ids"]
    curriculum_ids = schema["_curriculum_ids"]

    entity_map = {}
    activities = {}
    workers = {}
    locations = {}
    crews = {}

    for cid, name in zip(course_ids, world_payload["activity_names"]):
        entity_map[cid] = name
        activities[cid] = name

    for tid, name in zip(teacher_ids, world_payload["worker_names"]):
        entity_map[tid] = name
        workers[tid] = name

    for rid, name in zip(room_ids, world_payload["location_names"]):
        entity_map[rid] = name
        locations[rid] = name

    for qid, name in zip(curriculum_ids, world_payload["crew_names"]):
        entity_map[qid] = name
        crews[qid] = name

    public_schema = {key: value for key, value in schema.items() if not key.startswith("_")}

    return {
        "seed": f"{world_payload['seed_word']}:{Path(source_file).stem}",
        "theme_key": world_payload["seed_word"],
        "seed_word": world_payload["seed_word"],
        "theme": world_payload["theme"],
        "activities": activities,
        "workers": workers,
        "locations": locations,
        "crews": crews,
        "entity_map": entity_map,
        "verb_map": world_payload["verb_banks"],
        "capacity_unit": world_payload["capacity_unit"],
        "session_unit": world_payload["session_unit"],
        "world_payload": world_payload,
        "world_schema": public_schema,
    }


def build_world(parsed: dict, source_file: str, requested_seed_word: str | None = None) -> dict:
    schema = extract_world_schema(parsed)
    if THEMING_ENABLED:
        payload = generate_world_payload(source_file, schema, requested_seed_word)
    else:
        payload = generate_plain_payload(schema)
    validate_world_payload(payload, schema)
    return materialize_world_schema(payload, schema, source_file)


def build_situation(parsed: dict, world: dict) -> str:
    meta = parsed["meta"]
    context = {
        "theme":             world["theme"],
        "n_courses":         int(meta["Courses"]),
        "n_rooms":           int(meta["Rooms"]),
        "n_days":            int(meta["Days"]),
        "n_periods_per_day": int(meta["Periods_per_day"]),
        "n_curricula":       int(meta["Curricula"]),
        "n_unavailability":  int(meta["Constraints"]),
        **itc_labels(world),
    }
    template = paraphrase_choice(
        (world["seed"], "situation"), SITUATION_TEMPLATES,
    )
    return template.format(**context)


def render_course(course: dict, world: dict) -> dict:
    activity = display_name(world["entity_map"][course["course"]])
    worker = display_name(world["entity_map"][course["teacher"]])
    cid = f"COURSE_{course['course']}"
    day_phrase = "1 day" if course["min_days"] == 1 else f"{course['min_days']} different days"
    template = paraphrase_choice((world["seed"], course["course"], "course_tmpl"), COURSE_TEMPLATES)
    return {
        "id": cid,
        "type": "course",
        "text": template.format(
            activity=activity,
            worker=worker,
            sessions=count_phrase(course["lectures"], world["session_unit"]),
            day_phrase=day_phrase,
            days=day_phrase,
            lectures_int=course["lectures"],
            students_int=course["students"],
            capacity=count_phrase(course["students"], world["capacity_unit"]),
            **itc_labels(world),
        ),
    }


def render_room(room: dict, world: dict) -> dict:
    rid = f"ROOM_{room['room']}"
    room_name = display_name(world["entity_map"][room["room"]])
    capacity = count_phrase(room["capacity"], world["capacity_unit"])
    template = paraphrase_choice((world["seed"], room["room"], "room_tmpl"), ROOM_TEMPLATES)
    return {
        "id": rid,
        "type": "room",
        "text": template.format(
            room=room_name,
            capacity=capacity,
            capacity_int=room["capacity"],
            **itc_labels(world),
        ),
    }


def render_curriculum(curriculum: dict, world: dict) -> dict:
    qid = f"CURRICULUM_{curriculum['curriculum']}"
    activities = [display_name(world["entity_map"][course_id]) for course_id in curriculum["courses"]]
    crew = display_name(world["entity_map"][curriculum["curriculum"]])
    n = len(activities)
    context = {
        "crew":              crew,
        "n":                 n,
        "course_first":      activities[0] if activities else "",
        "course_second":     activities[1] if len(activities) > 1 else "",
        "course_list_joined": join_readable(activities),
        "activities":        join_readable(activities),  # back-compat for any older paraphrase referencing {activities}
        **itc_labels(world),
    }
    if n == 1:
        template = paraphrase_choice(
            (world["seed"], curriculum["curriculum"], "curriculum_single_tmpl"),
            CURRICULUM_SINGLE_TEMPLATES,
        )
    elif n == 2:
        template = paraphrase_choice(
            (world["seed"], curriculum["curriculum"], "curriculum_pair_tmpl"),
            CURRICULUM_PAIR_TEMPLATES,
        )
    else:
        template = paraphrase_choice(
            (world["seed"], curriculum["curriculum"], "curriculum_tmpl"),
            CURRICULUM_MULTI_TEMPLATES,
        )
    text = template.format(**context)
    return {
        "id": qid,
        "type": "curriculum",
        "text": text,
    }


def render_unavailability(unavailability: dict, world: dict) -> dict:
    uid = f"UNAVAIL_{unavailability['course']}_{unavailability['day']}_{unavailability['period']}"
    activity = display_name(world["entity_map"][unavailability["course"]])
    day, period = unavailability["day"], unavailability["period"]
    template = paraphrase_choice((world["seed"], unavailability["course"], day, period, "unavail_tmpl"), UNAVAILABILITY_TEMPLATES)
    return {
        "id": uid,
        "type": "unavailability",
        "text": template.format(activity=activity, day=day, period=period, **itc_labels(world)),
    }


def build_constraints(parsed: dict, world: dict) -> tuple[List[str], dict]:
    rendered_constraints = []

    for course in parsed["courses"]:
        rendered = render_course(course, world)
        rendered_constraints.append(rendered["text"])

    for room in parsed["rooms"]:
        rendered = render_room(room, world)
        rendered_constraints.append(rendered["text"])

    for curriculum in parsed["curricula"]:
        rendered = render_curriculum(curriculum, world)
        rendered_constraints.append(rendered["text"])

    for unavailability in parsed["unavailability"]:
        rendered = render_unavailability(unavailability, world)
        rendered_constraints.append(rendered["text"])

    metadata = {
        "seed": world["seed"],
        "seed_word": world["seed_word"],
        "theme": world["theme"],
        "world_schema": world["world_schema"],
        "world_payload": world["world_payload"],
        "entity_map": world["entity_map"],
        "verb_map": world["verb_map"],
        "rendering_mode": "entity_substitution_only",
        "implicitness_assignments": {},
        "bundle_groups": [],
        "roundtrip_passed": None,
        "fallback_constraints": [],
    }
    return rendered_constraints, metadata


def validate_world(world: dict, parsed: dict) -> None:
    entity_map = world["entity_map"]

    unique_teachers = []
    seen_teachers = set()
    for course in parsed["courses"]:
        teacher = course["teacher"]
        if teacher not in seen_teachers:
            seen_teachers.add(teacher)
            unique_teachers.append(teacher)

    categories = {
        "courses": [entity_map[course["course"]] for course in parsed["courses"]],
        "teachers": [entity_map[teacher] for teacher in unique_teachers],
        "rooms": [entity_map[room["room"]] for room in parsed["rooms"]],
        "curricula": [entity_map[curr["curriculum"]] for curr in parsed["curricula"]],
    }
    for category, names in categories.items():
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate names found in {category} entity map.")

    for bank_name, bank in world["verb_map"].items():
        if len(bank) < 8:
            raise ValueError(f"Verb bank {bank_name} has only {len(bank)} entries; expected at least 8.")


def build_instance_json(parsed: dict, instance_num: int, source_file: str, permute_constraints: bool = False, requested_seed_word: str | None = None) -> dict:
    world = build_world(parsed, source_file, requested_seed_word)
    validate_world(world, parsed)
    constraints, metadata = build_constraints(parsed, world)
    if permute_constraints:
        shuffle_rng(source_file, "permute_constraints").shuffle(constraints)

    return {
        "instance": instance_num,
        "source_instance": source_file,
        "situation": build_situation(parsed, world),
        "constraints": constraints,
        "diversity_metadata": metadata,
    }


def convert_folder_to_json(input_folder: str, output_json: str, permute_constraints: bool = False, limit: int = None) -> None:
    input_path = Path(input_folder)
    ctt_files = sorted(input_path.glob("comp*.ctt"))

    if not ctt_files:
        raise FileNotFoundError(f"No .ctt files found in {input_path.resolve()}")

    if limit is not None:
        ctt_files = ctt_files[:limit]

    print(f"[translate] itc found={len(ctt_files)}", flush=True)
    instances = []
    for idx, ctt_file in enumerate(ctt_files, start=1):
        parsed = parse_itc_file(ctt_file)
        theme_keys = list(THEMES.keys())
        seed_word = theme_keys[(idx - 1) % len(theme_keys)]  # rotate through all themes
        instances.append(
            build_instance_json(
                parsed,
                idx,
                ctt_file.name,
                permute_constraints=permute_constraints,
                requested_seed_word=seed_word,
            )
        )

    save_json(
        {
            "system_prompt": SYSTEM_PROMPT,
            "prompt_text": PROMPT_TEXT,
            "instances": instances,
        },
        output_json,
    )
    print(f"[translate] itc written={len(instances)} output={output_json}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Translate ITC 2007 .ctt files to diverse NL JSON.")
    parser.add_argument(
        "--input_dir",
        default="data/itc/instances",
        help="Directory containing .ctt instance files (default: data/itc/instances)",
    )
    parser.add_argument(
        "--output_file",
        default="outputs/raw-translations/itc_translated.json",
        help="Output JSON path (default: outputs/raw-translations/itc_translated.json)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of instances to process (default: None, process all)",
    )
    args = parser.parse_args()

    convert_folder_to_json(
        args.input_dir,
        args.output_file,
        permute_constraints=SHUFFLE_CONSTRAINTS,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
