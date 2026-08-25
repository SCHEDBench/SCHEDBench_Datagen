"""
RCPSP Single-Mode (.sm files) -> higher-diversity NL JSON translator.

This version preserves the canonical RCPSP singlemode semantics while
separating:
  1. structural diversity from a curated offline JSON library
  2. world/theme lexical diversity from the world provider
"""

import argparse
import json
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
from typing import List, Tuple

DEFAULT_JSIZES = ["j30", "j60", "j90", "j120"]

def natural_key(text: str):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]

def read_sm_files(input_dir: Path) -> List[Tuple[str, str]]:
    files = sorted(input_dir.glob("*.sm"), key=lambda p: natural_key(p.name))
    members = []
    for f in files:
        text = f.read_text(encoding="utf-8", errors="replace")
        members.append((f.name, text))
    return members

def extract_block(text: str, start_label: str, end_label: str = None) -> str:
    start_idx = text.find(start_label)
    if start_idx == -1:
        raise ValueError(f"Missing block: {start_label}")
    start_idx += len(start_label)
    if end_label:
        end_idx = text.find(end_label, start_idx)
        return text[start_idx:end_idx].strip()
    return text[start_idx:].strip()

def parse_header_value(text: str, label: str) -> int:
    match = re.search(rf"{re.escape(label)}\s*:\s*(\d+)", text)
    if not match:
        raise ValueError(f"Missing header: {label}")
    return int(match.group(1))

def parse_precedence_relations(text: str):
    block = extract_block(text, "PRECEDENCE RELATIONS:", "************************************************************************")
    lines = [l.strip() for l in block.splitlines() if l.strip()]
    data = {}
    for l in lines:
        if l.lower().startswith("jobnr.") or set(l) <= {"-"}:
            continue
        parts = l.split()
        job = int(parts[0])
        successors = list(map(int, parts[3:])) if len(parts) > 3 else []
        data[job] = successors
    return data

def parse_requests(text: str):
    block = extract_block(text, "REQUESTS/DURATIONS:", "************************************************************************")
    lines = [l.strip() for l in block.splitlines() if l.strip()]
    data = {}
    for l in lines:
        if l.lower().startswith("jobnr.") or set(l) <= {"-"}:
            continue
        parts = l.split()
        job = int(parts[0])
        duration = int(parts[2])
        resources = list(map(int, parts[3:]))
        data[job] = (duration, resources)
    return data

def parse_capacities(text: str):
    block = extract_block(text, "RESOURCEAVAILABILITIES:")
    lines = [l.strip() for l in block.splitlines() if l.strip()]
    data_line = next(l for l in lines if not l.startswith("R"))
    return list(map(int, data_line.split()))

SYSTEM_PROMPT = (Path(__file__).with_name("assets") / "system_prompt.txt").read_text(encoding="utf-8")
PROMPT_TEXT = (Path(__file__).with_name("assets") / "prompt_text.txt").read_text(encoding="utf-8")


SHUFFLE_CONSTRAINTS = load_translation_bool_flag("shuffle", False)
ASSETS_DIR = Path(__file__).with_name("assets")
STRUCT_LIBRARY_PATH = ASSETS_DIR / "structs.json"
WORLD_LIBRARY_PATH = ASSETS_DIR / "world_themes.json"


def load_struct_library():
    with STRUCT_LIBRARY_PATH.open("r", encoding="utf-8") as handle:
        library = json.load(handle)

    required = {
        ("situation", "intro"),
        ("situation", "resources"),
        ("situation", "closing"),
        ("situation", "activity_demand_convention"),
        ("activity", "start"),
        ("activity", "finish"),
        ("activity", "regular"),
        ("precedence", "single"),
        ("precedence", "multi"),
        ("resource_capacity",),
    }

    for path in required:
        cursor = library
        for part in path:
            if part not in cursor:
                joined = ".".join(path)
                raise ValueError(f"Missing RCPSP struct library section: {joined}")
            cursor = cursor[part]
        if not isinstance(cursor, list) or not cursor:
            joined = ".".join(path)
            raise ValueError(f"RCPSP struct library section must be a non-empty list: {joined}")

    return library


STRUCT_LIBRARY = load_struct_library()


def load_world_library():
    with WORLD_LIBRARY_PATH.open("r", encoding="utf-8") as handle:
        library = json.load(handle)

    themes = library.get("themes")
    modifiers = library.get("name_modifiers")
    if not isinstance(themes, dict) or not themes:
        raise ValueError("RCPSP world-theme library must define a non-empty 'themes' object.")
    if not isinstance(modifiers, list) or not modifiers:
        raise ValueError("RCPSP world-theme library must define a non-empty 'name_modifiers' list.")

    required_fields = {
        "theme",
        "time_unit",
        "project_label",
        "activity_label_singular",
        "activity_label_plural",
        "resource_label_singular",
        "resource_label_plural",
        "resource_quantity_singular",
        "resource_quantity_plural",
        "start_name",
        "end_name",
        "activity_base_names",
        "resource_base_names",
    }
    for theme_key, theme_payload in themes.items():
        missing = sorted(required_fields - set(theme_payload.keys()))
        if missing:
            raise ValueError(f"RCPSP world theme '{theme_key}' is missing required fields: {', '.join(missing)}")
        if not theme_payload["activity_base_names"] or not theme_payload["resource_base_names"]:
            raise ValueError(f"RCPSP world theme '{theme_key}' must define non-empty activity and resource name pools.")

    return library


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


def activity_name(activity_id, schema):
    return schema["activities"][str(activity_id)]


def resource_name(resource_id, schema):
    return schema["resources"][str(resource_id)]


def duration_text(duration, time_unit):
    if duration == 1:
        return f"1 {time_unit[:-1]}" if time_unit.endswith("s") else f"1 {time_unit}"
    return f"{duration} {time_unit}"


def quantity_text(amount, schema):
    if amount == 1:
        return f"1 {schema['resource_quantity_singular']}"
    return f"{amount} {schema['resource_quantity_plural']}"


def render_template(template, context):
    return template.format(**context)


def struct_options(*path):
    cursor = STRUCT_LIBRARY
    for part in path:
        cursor = cursor[part]
    return cursor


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


def extract_world_schema(source_name, jobs_total, real_jobs, renewable_count, capacities, precedence, requests):
    durations = [duration for duration, _ in requests.values()]
    successor_counts = [len(successors) for successors in precedence.values()]
    return {
        "source_name": source_name,
        "n_total_activities": jobs_total,
        "n_real_activities": real_jobs,
        "n_resources": renewable_count,
        "resource_capacities": list(capacities),
        "min_capacity": min(capacities),
        "max_capacity": max(capacities),
        "min_duration": min(durations),
        "max_duration": max(durations),
        "max_successors": max(successor_counts),
        "n_precedence_arcs": sum(successor_counts),
    }


def choose_theme(source_name, schema, requested_theme=None):
    if requested_theme is not None:
        theme_key = requested_theme.strip().lower()
        if theme_key not in THEMES:
            available = ", ".join(THEME_KEYS)
            raise ValueError(f"Unknown RCPSP diversity theme '{requested_theme}'. Available: {available}")
        return theme_key
    return THEME_KEYS[theme_int(source_name, schema["n_real_activities"], schema["n_resources"], "theme") % len(THEME_KEYS)]


def generate_activity_names(theme, source_name, real_activity_count):
    return generate_names_from_pool(
        theme["activity_base_names"],
        real_activity_count,
        source_name,
        theme["theme"],
        "activities",
    )


def generate_resource_names(source_name, theme, resource_count):
    return generate_names_from_pool(
        theme["resource_base_names"],
        resource_count,
        source_name,
        theme["theme"],
        "resources",
    )


def generate_world_payload(source_name, schema, requested_theme=None):
    theme_key = choose_theme(source_name, schema, requested_theme)
    theme = THEMES[theme_key]

    real_activity_names = generate_activity_names(theme, source_name, schema["n_real_activities"])
    resource_names = generate_resource_names(source_name, theme, schema["n_resources"])
    activity_names = [theme["start_name"], *real_activity_names, theme["end_name"]]

    return {
        "seed_word": theme_key,
        "theme": theme["theme"],
        "time_unit": theme["time_unit"],
        "project_label": theme["project_label"],
        "activity_label_singular": theme["activity_label_singular"],
        "activity_label_plural": theme["activity_label_plural"],
        "resource_label_singular": theme["resource_label_singular"],
        "resource_label_plural": theme["resource_label_plural"],
        "resource_quantity_singular": theme["resource_quantity_singular"],
        "resource_quantity_plural": theme["resource_quantity_plural"],
        "activity_names": activity_names,
        "resource_names": resource_names,
        "start_name": theme["start_name"],
        "end_name": theme["end_name"],
    }


def validate_world_payload(world, schema):
    if len(world.get("activity_names", [])) < schema["n_total_activities"]:
        raise ValueError("World payload does not cover all activities.")
    if len(world.get("resource_names", [])) < schema["n_resources"]:
        raise ValueError("World payload does not cover all renewable resources.")
    if len(set(world["activity_names"][:schema["n_total_activities"]])) != schema["n_total_activities"]:
        raise ValueError("Activity names are not unique in the required prefix.")
    if len(set(world["resource_names"][:schema["n_resources"]])) != schema["n_resources"]:
        raise ValueError("Resource names are not unique in the required prefix.")


def materialize_world_schema(world_payload, schema):
    return {
        "theme_key": world_payload["seed_word"],
        "theme": world_payload["theme"],
        "time_unit": world_payload["time_unit"],
        "project_label": world_payload["project_label"],
        "activity_label_singular": world_payload["activity_label_singular"],
        "activity_label_plural": world_payload["activity_label_plural"],
        "resource_label_singular": world_payload["resource_label_singular"],
        "resource_label_plural": world_payload["resource_label_plural"],
        "resource_quantity_singular": world_payload["resource_quantity_singular"],
        "resource_quantity_plural": world_payload["resource_quantity_plural"],
        "activities": {
            str(idx): name
            for idx, name in enumerate(world_payload["activity_names"][:schema["n_total_activities"]], start=1)
        },
        "resources": {
            str(idx): name
            for idx, name in enumerate(world_payload["resource_names"][:schema["n_resources"]], start=1)
        },
        "start_name": world_payload["start_name"],
        "end_name": world_payload["end_name"],
        "world_schema": dict(schema),
    }


def build_mapping(source_name, schema):
    return {
        "instance_id": source_name,
        "theme_key": schema["theme_key"],
        "theme": schema["theme"],
        "project_label": schema["project_label"],
        "time_unit": schema["time_unit"],
        "activity_label_singular": schema["activity_label_singular"],
        "activity_label_plural": schema["activity_label_plural"],
        "resource_label_singular": schema["resource_label_singular"],
        "resource_label_plural": schema["resource_label_plural"],
        "resource_quantity_singular": schema["resource_quantity_singular"],
        "resource_quantity_plural": schema["resource_quantity_plural"],
        "activities": dict(schema["activities"]),
        "resources": dict(schema["resources"]),
        "start_name": schema["start_name"],
        "end_name": schema["end_name"],
        "world_schema": dict(schema["world_schema"]),
    }


def build_situation(schema):
    world_schema = schema["world_schema"]
    context = {
        "theme": schema["theme"],
        "project_label": schema["project_label"],
        "real_activities": world_schema["n_real_activities"],
        "total_activities": world_schema["n_total_activities"],
        "n_renewable_resources": world_schema["n_resources"],
        "activity_label_plural": schema["activity_label_plural"],
        "resource_label_singular": schema["resource_label_singular"],
        "resource_label_plural": schema["resource_label_plural"],
        "resource_names": oxford_join(
            [schema["resources"][str(idx)] for idx in range(1, world_schema["n_resources"] + 1)]
        ),
    }

    intro = render_template(
        paraphrase_choice(
            (schema["theme_key"], world_schema["source_name"], "situation", "intro"),
            struct_options("situation", "intro"),
        ),
        context,
    )
    resources = render_template(
        paraphrase_choice(
            (schema["theme_key"], world_schema["source_name"], "situation", "resources"),
            struct_options("situation", "resources"),
        ),
        context,
    )
    closing = render_template(
        paraphrase_choice(
            (schema["theme_key"], world_schema["source_name"], "situation", "closing"),
            struct_options("situation", "closing"),
        ),
        context,
    )
    convention = render_template(
        paraphrase_choice(
            (schema["theme_key"], world_schema["source_name"], "situation", "activity_demand_convention"),
            struct_options("situation", "activity_demand_convention"),
        ),
        context,
    )
    # Drop empty fragments (structs[0] entries for resources/closing/convention
    # are empty strings — only intro renders the situation when paraphrasing=off).
    return " ".join(p for p in (intro, resources, closing, convention) if p)


def build_resource_capacity_sentences(capacities, schema, source_name):
    sentences = []
    templates = struct_options("resource_capacity")
    for resource_id, capacity in enumerate(capacities, start=1):
        context = {
            "resource": resource_name(resource_id, schema),
            "capacity_text": quantity_text(capacity, schema),
            "capacity_int": str(capacity),   # raw integer for plain-canonical wording
        }
        template = paraphrase_choice((source_name, "capacity", resource_id), templates)
        sentences.append(render_template(template, context))
    return sentences


def build_activity_definition_sentences(requests, schema, source_name):
    sentences = []
    resource_ids = sorted(int(key) for key in schema["resources"].keys())

    for activity_id in sorted(requests):
        duration, demands = requests[activity_id]
        demand_parts = [
            f"{quantity_text(demands[idx - 1], schema)} from {resource_name(idx, schema)}"
            for idx in resource_ids
            if demands[idx - 1] > 0
        ]
        if demand_parts:
            demand_text = oxford_join(demand_parts)
        else:
            demand_text = f"no renewable {schema['resource_label_plural']}"
        # Plain-canonical wording lists every resource (incl. zero demands).
        # Resource name comes from schema (plain="Resource I", themed=proper-noun),
        # lowercased mid-sentence for the plain casing convention; themed proper
        # nouns preserve case so v3A renders themed names properly.
        def _mid(name):
            if not name:
                return name
            return (name[0].lower() + name[1:]) if not THEMING_ENABLED else name
        demand_text_plain = ", ".join(
            f"{demands[idx - 1]} {schema['resource_quantity_plural']} of {_mid(resource_name(idx, schema))}"
            for idx in resource_ids
        )
        context = {
            "activity": activity_name(activity_id, schema),
            "duration_phrase": duration_text(duration, schema["time_unit"]),
            "duration_int": str(duration),   # raw integer for plain-canonical wording
            "demand_text": demand_text,
            "demand_text_plain": demand_text_plain,
        }

        if activity_id == 1:
            templates = struct_options("activity", "start")
        elif activity_id == len(requests):
            templates = struct_options("activity", "finish")
        else:
            templates = struct_options("activity", "regular")

        template = paraphrase_choice((source_name, "activity", activity_id), templates)
        sentences.append(render_template(template, context))
    return sentences


def build_precedence_sentences(precedence, schema, source_name):
    sentences = []
    single_templates = struct_options("precedence", "single")
    multi_templates = struct_options("precedence", "multi")

    for activity_id in sorted(precedence):
        successors = precedence[activity_id]
        if not successors:
            continue

        predecessor = activity_name(activity_id, schema)
        successor_names = [activity_name(succ, schema) for succ in successors]

        # When paraphrasing is off, emit one sentence per (predecessor, successor)
        # pair using the single-successor template — keeps the canonical plain
        # per-pair shape and avoids dangling {successor_list} when paraphrasing=on
        # picks a multi-successor variant.
        if (not PARAPHRASING_ENABLED) or len(successor_names) == 1:
            for succ_name in successor_names:
                context = {
                    "predecessor": predecessor,
                    "successor": succ_name,
                    "successor_lower": succ_name.lower(),
                    "successor_list": succ_name,
                }
                template = paraphrase_choice(
                    (source_name, "precedence", activity_id, succ_name), single_templates,
                )
                sentences.append(render_template(template, context))
        else:
            context = {
                "predecessor": predecessor,
                "successor": successor_names[0],
                "successor_lower": successor_names[0].lower(),
                "successor_list": oxford_join(successor_names),
            }
            template = paraphrase_choice((source_name, "precedence", activity_id), multi_templates)
            sentences.append(render_template(template, context))
    return sentences


def build_constraints(precedence, requests, capacities, schema, source_name, shuffle=True):
    sentences = []
    sentences.extend(build_resource_capacity_sentences(capacities, schema, source_name))
    sentences.extend(build_activity_definition_sentences(requests, schema, source_name))
    sentences.extend(build_precedence_sentences(precedence, schema, source_name))
    if shuffle:
        shuffle_rng(source_name, "permute_constraints").shuffle(sentences)
    return sentences


# ─── plain payload for the unified codepath ─────────────────────────────────
# Used whenever THEMING_ENABLED is False (v1, v2, v3B). The unified codepath
# renders structs.json templates with these generic labels and plain numbered
# names. When PARAPHRASING_ENABLED is False as well, structs[0] entries carry
# the plain-canonical wording, so the output is the canonical plain (v1) text.

PLAIN_LABELS = {
    "theme":                       "scheduling project",
    "time_unit":                   "time units",
    "project_label":               "project",
    "activity_label_singular":     "activity",
    "activity_label_plural":       "activities",
    "resource_label_singular":     "resource",
    "resource_label_plural":       "resources",
    "resource_quantity_singular":  "unit",
    "resource_quantity_plural":    "units",
    "start_name":                  "start milestone",
    "end_name":                    "finish milestone",
}


def generate_plain_payload(schema):
    n_total = schema["n_total_activities"]
    n_resources = schema["n_resources"]
    activity_names = [f"Activity {i}" for i in range(1, n_total + 1)]
    resource_names = [f"Resource {i}" for i in range(1, n_resources + 1)]
    return {
        "seed_word":     "plain",
        **PLAIN_LABELS,
        "activity_names": activity_names,
        "resource_names": resource_names,
    }


def process_jsize(
    input_dir: Path,
    jsize: str,
    limit: int = None,
    requested_theme: str | None = None,
    shuffle: bool = SHUFFLE_CONSTRAINTS,
):
    instances = []
    jsize_dir = input_dir / jsize
    if not jsize_dir.exists():
        raise FileNotFoundError(f"Directory not found: {jsize_dir}")

    members = read_sm_files(jsize_dir)
    if limit is not None:
        members = members[:limit]

    print(f"[translate] rcpsp.singlemode.{jsize} found={len(members)}", flush=True)
    for idx, (source_name, text) in enumerate(members, start=1):
        try:
            jobs_total = parse_header_value(text, "jobs (incl. supersource/sink )")
            real_jobs = jobs_total - 2
            renewable = parse_header_value(text, "  - renewable")
            precedence = parse_precedence_relations(text)
            requests = parse_requests(text)
            capacities = parse_capacities(text)

            # Unified codepath: all variants go through structs.json templates.
            # PLAIN_LABELS + plain numbered names when theming is off; themed
            # otherwise. paraphrase_choice handles paraphrasing-on vs -off.
            world_schema = extract_world_schema(
                source_name,
                jobs_total,
                real_jobs,
                renewable,
                capacities,
                precedence,
                requests,
            )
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
                "constraints": build_constraints(precedence, requests, capacities, schema, source_name, shuffle=shuffle),
                "mapping": build_mapping(source_name, schema),
            })
        except Exception as exc:
            print(f"[translate] rcpsp.singlemode.{jsize} error file={source_name}: {exc}", flush=True)
            continue

    return instances


def main():
    parser = argparse.ArgumentParser(description="Translate RCPSP singlemode .sm files to higher-diversity NL JSON.")
    parser.add_argument(
        "--input_dir",
        default="data/psplib/instances/singlemode",
        help="Directory containing jsize folders with .sm files (default: data/psplib/instances/singlemode)",
    )
    parser.add_argument(
        "--jsize",
        required=True,
        choices=DEFAULT_JSIZES,
        help=f"Single-mode subset to process: {', '.join(DEFAULT_JSIZES)}",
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
        help="Limit instances for this subset (default: all).",
    )
    parser.add_argument(
        "--theme",
        default=None,
        help=f"Optional fixed theme key. Available: {', '.join(THEME_KEYS)}",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    instances = process_jsize(
        input_dir,
        args.jsize,
        limit=args.limit,
        requested_theme=args.theme,
        shuffle=SHUFFLE_CONSTRAINTS,
    )

    out = {
        "system_prompt": SYSTEM_PROMPT,
        "prompt_text": PROMPT_TEXT,
        "instances": instances,
    }
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2, ensure_ascii=False)
    print(f"[translate] rcpsp.singlemode.{args.jsize} written={len(instances)} output={args.output_file}", flush=True)


if __name__ == "__main__":
    main()
