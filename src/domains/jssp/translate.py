"""Deterministic JSPLib -> natural-language JSON translator.

Reads JSPLib instances and emits a JSON record per instance with the same
formal content, varied along two controlled axes: world-schema theming and
deterministic discourse-template substitution.
"""

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.pipeline import (
    load_translation_bool_flag, seeded_rng, stable_int, stable_choice,
    paraphrase_choice, theme_int, theme_choice, shuffle_rng,
    THEMING_ENABLED, PARAPHRASING_ENABLED,
)


SYSTEM_PROMPT = (Path(__file__).with_name("assets") / "system_prompt.txt").read_text(encoding="utf-8")
PROMPT_TEXT = (Path(__file__).with_name("assets") / "prompt_text.txt").read_text(encoding="utf-8")

DEFAULT_INPUT_DIR = "data/jssp/instances"
DEFAULT_OUTPUT_FILE = "outputs/raw-translations/jssp_translated.json"
MAX_OPERATIONS = 1000  # per-instance op-count cap; instances above this are skipped
ASSETS_DIR = Path(__file__).with_name("assets")
DIVERSITY_ASSETS_PATH = ASSETS_DIR / "diversity.json"
STRUCT_LIBRARY_PATH = ASSETS_DIR / "structs.json"
SHUFFLE_CONSTRAINTS = load_translation_bool_flag("shuffle", False)

# =============================================================================


def load_asset_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


DIVERSITY_ASSETS = load_asset_json(DIVERSITY_ASSETS_PATH)
SHARED_NAME_LEFT = tuple(DIVERSITY_ASSETS["shared_name_left"])
THEMES = DIVERSITY_ASSETS["themes"]
THEME_KEYS = tuple(THEMES.keys())

STRUCT_LIBRARY = load_asset_json(STRUCT_LIBRARY_PATH)


def render_template(template, context):
    return template.format(**context)


def struct_options(*path):
    cursor = STRUCT_LIBRARY
    for part in path:
        cursor = cursor[part]
    return cursor


def oxford_join(parts):
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return ", ".join(parts[:-1]) + f", and {parts[-1]}"


def singularize(unit_name):
    if unit_name.endswith("ies"):
        return unit_name[:-3] + "y"
    if unit_name.endswith("s"):
        return unit_name[:-1]
    return unit_name


def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def group_by_job(data):
    jobs = {}
    for op in data:
        jobs.setdefault(op["job"], []).append(op)
    for job_id in jobs:
        jobs[job_id] = sorted(jobs[job_id], key=lambda item: item["operation"])
    return dict(sorted(jobs.items()))


def compose_name_pool(prefix, base_pool):
    names = [f"{prefix} {base}" for base in base_pool]
    return sorted(names, key=lambda name: theme_int(prefix, name))


def compose_pool(left_pool, right_pool):
    names = [f"{left} {right}" for right in right_pool for left in left_pool]
    return sorted(names, key=lambda name: theme_int(name))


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


def extract_world_schema(raw):
    jobs = {}
    for op in raw["data"]:
        jobs.setdefault(op["job"], []).append(op)

    durations = [op["duration"] for op in raw["data"]]
    ops_per_job = [len(ops) for ops in jobs.values()]
    return {
        "n_jobs": raw["jobs"],
        "n_machines": raw["machines"],
        "n_operations": len(raw["data"]),
        "family": raw.get("family"),
        "year": raw.get("year"),
        "min_duration": min(durations),
        "max_duration": max(durations),
        "min_operations_per_job": min(ops_per_job),
        "max_operations_per_job": max(ops_per_job),
    }


def choose_theme(source_instance, schema, requested_theme=None):
    if requested_theme is not None:
        theme_key = requested_theme.strip().lower()
        if theme_key not in THEMES:
            raise ValueError(f"Unknown JSPLib diversity theme '{theme_key}'. Available: {', '.join(THEME_KEYS)}")
        return theme_key
    return theme_choice(
        (
            source_instance,
            schema["family"],
            schema["n_jobs"],
            schema["n_machines"],
            schema["n_operations"],
            schema["max_duration"],
        ),
        THEME_KEYS,
    )


def generate_world_payload(source_instance, schema, requested_theme=None):
    theme_key = choose_theme(source_instance, schema, requested_theme)
    theme = THEMES[theme_key]
    return {
        "seed_word": theme_key,
        "theme": theme["theme"],
        "time_unit": theme["time_unit"],
        "item_label_singular": theme["item_label_singular"],
        "item_label_plural": theme["item_label_plural"],
        "location_label_singular": theme["location_label_singular"],
        "location_label_plural": theme["location_label_plural"],
        "route_nouns": list(theme["route_nouns"]),
        "job_names": rotate_and_take(
            compose_name_pool(theme["item_name_prefix"], SHARED_NAME_LEFT),
            schema["n_jobs"],
            source_instance,
            theme_key,
            "jobs",
        ),
        "machine_names": rotate_and_take(
            compose_pool(theme["location_descriptors"], theme["location_roots"]),
            schema["n_machines"],
            source_instance,
            theme_key,
            "machines",
        ),
    }


def validate_world_payload(world, schema):
    required = {
        "job_names": schema["n_jobs"],
        "machine_names": schema["n_machines"],
    }
    for field, minimum in required.items():
        values = world.get(field, [])
        if len(values) < minimum:
            raise ValueError(f"World payload field {field} has {len(values)} entries; expected at least {minimum}.")
        if len(set(values[:minimum])) != minimum:
            raise ValueError(f"World payload field {field} contains duplicate names in the required prefix.")
    if len(world.get("route_nouns", [])) < 3:
        raise ValueError("Expected at least three route nouns for discourse variation.")


def materialize_world_schema(world_payload, extracted_schema):
    return {
        "domain": world_payload["theme"],
        "theme_key": world_payload["seed_word"],
        "theme": world_payload["theme"],
        "time_unit": world_payload["time_unit"],
        "item_label_singular": world_payload["item_label_singular"],
        "item_label_plural": world_payload["item_label_plural"],
        "location_label_singular": world_payload["location_label_singular"],
        "location_label_plural": world_payload["location_label_plural"],
        "route_nouns": list(world_payload["route_nouns"]),
        "jobs": {str(idx): name for idx, name in enumerate(world_payload["job_names"][:extracted_schema["n_jobs"]])},
        "machines": {str(idx): name for idx, name in enumerate(world_payload["machine_names"][:extracted_schema["n_machines"]])},
        "world_schema": dict(extracted_schema),
    }


def build_mapping(instance_id, schema):
    return {
        "instance_id": instance_id,
        "domain": schema["domain"],
        "theme_key": schema["theme_key"],
        "theme": schema["theme"],
        "jobs": dict(schema["jobs"]),
        "machines": dict(schema["machines"]),
        "time_unit": schema["time_unit"],
        "item_label_singular": schema["item_label_singular"],
        "item_label_plural": schema["item_label_plural"],
        "location_label_singular": schema["location_label_singular"],
        "location_label_plural": schema["location_label_plural"],
        "route_nouns": list(schema["route_nouns"]),
        "world_schema": dict(schema["world_schema"]),
    }


def duration_text(duration, time_unit):
    unit = singularize(time_unit) if duration == 1 else time_unit
    return f"{duration} {unit}"


def step_number(op):
    return op["operation"] + 1


def step_label(op):
    return f"step {step_number(op)}"


def count_phrase(count, noun):
    return noun if count == 1 else f"{noun}s"


def copula(count):
    return "is" if count == 1 else "are"


def sentence_start(text):
    if not text:
        return text
    return text[0].upper() + text[1:]


def route_noun(schema, key_parts):
    return theme_choice(key_parts, schema["route_nouns"])


def subject_name(job_id, schema):
    return schema["jobs"][str(job_id)]


def machine_name(machine_id, schema):
    return schema["machines"][str(machine_id)]


def machine_ref(machine_id, schema):
    return f"the {machine_name(machine_id, schema)}"


def split_groups(ops, sizes):
    groups = []
    start = 0
    for size in sizes:
        groups.append(ops[start:start + size])
        start += size
    return groups


def chunked_sizes(total, max_chunk=3):
    sizes = []
    remaining = total
    while remaining > 0:
        size = min(max_chunk, remaining)
        if remaining == 4:
            size = 2
        sizes.append(size)
        remaining -= size
    return sizes


def pair_or_triple_sizes(total, prefer_pairs):
    sizes = []
    remaining = total
    while remaining > 0:
        if prefer_pairs:
            if remaining == 3:
                size = 3
            elif remaining >= 2:
                size = 2
            else:
                size = 1
        else:
            if remaining >= 4:
                size = 3
            elif remaining == 3:
                size = 3
            elif remaining == 2:
                size = 2
            else:
                size = 1
        sizes.append(size)
        remaining -= size
    return sizes


def weighted_group_sizes(total, key_parts):
    mode = paraphrase_choice(key_parts, ("pairs", "triples", "mixed", "wide"))
    if mode == "pairs":
        return pair_or_triple_sizes(total, prefer_pairs=True)
    if mode == "triples":
        return pair_or_triple_sizes(total, prefer_pairs=False)
    if mode == "wide":
        return chunked_sizes(total, max_chunk=4)
    sizes = []
    remaining = total
    while remaining > 0:
        if remaining <= 2:
            size = remaining
        else:
            size = paraphrase_choice((key_parts, remaining), (2, 3))
            if remaining == 4:
                size = 2
            if size > remaining:
                size = remaining
        sizes.append(size)
        remaining -= size
    return sizes


def position_label(count, position, key_parts):
    op_word = count_phrase(count, "operation")
    step_word = count_phrase(count, "step")
    if position == "opening":
        options = [
            f"the first {count} {op_word}",
            f"the opening {count} {step_word}",
            f"the opening {count} {op_word}",
        ]
    elif position == "middle":
        options = [
            f"the next {count} {op_word}",
            f"the middle {count} {op_word}",
            f"the later {count} {step_word}",
        ]
    else:
        options = [
            f"the final {count} {op_word}",
            f"the closing {count} {step_word}",
            f"the last {count} {step_word}",
        ]
    return paraphrase_choice(key_parts, options)


def stage_label(position, key_parts):
    if position == "opening":
        options = ["opening stage", "opening portion", "early stage"]
    elif position == "middle":
        options = ["middle stage", "middle portion", "later portion"]
    else:
        options = ["final stage", "closing portion", "final portion"]
    return paraphrase_choice(key_parts, options)


def step_clause(op, schema, variant_key):
    machine = machine_ref(op["machine"], schema)
    duration = duration_text(op["duration"], schema["time_unit"])
    step = step_label(op).capitalize()
    options = [
        f"{step} uses {machine} for {duration}",
        f"{step} is at {machine} for {duration}",
        f"{step} runs on {machine} for {duration}",
    ]
    return paraphrase_choice((op["job"], op["operation"], variant_key, "step_clause"), options)


def compact_step_phrase(op, schema, variant_key):
    machine = machine_ref(op["machine"], schema)
    duration = duration_text(op["duration"], schema["time_unit"])
    step = step_label(op).capitalize()
    options = [
        f"{step} uses {machine} for {duration}",
        f"{step} at {machine} for {duration}",
        f"{step} on {machine} for {duration}",
    ]
    return paraphrase_choice((op["job"], op["operation"], variant_key, "compact_phrase"), options)


def resource_focus_phrase(op, schema, variant_key):
    machine = machine_ref(op["machine"], schema)
    duration = duration_text(op["duration"], schema["time_unit"])
    step = step_label(op).capitalize()
    options = [
        f"{step} uses {machine} for {duration}",
        f"{machine} is used for {step} for {duration}",
    ]
    return paraphrase_choice((op["job"], op["operation"], variant_key, "resource_phrase"), options)


def endpoint_phrase(op, schema, variant_key):
    machine = machine_ref(op["machine"], schema)
    duration = duration_text(op["duration"], schema["time_unit"])
    step = step_label(op).capitalize()
    options = [
        f"{step} uses {machine} for {duration}",
        f"{step} is at {machine} for {duration}",
    ]
    return paraphrase_choice((op["job"], op["operation"], variant_key, "endpoint_phrase"), options)


def list_phrases(ops, schema, variant_key, mode):
    items = []
    for idx, op in enumerate(ops):
        key = f"{variant_key}_{idx}"
        if mode == "step":
            items.append(step_clause(op, schema, key))
        elif mode == "resource":
            items.append(resource_focus_phrase(op, schema, key))
        elif mode == "endpoint":
            items.append(endpoint_phrase(op, schema, key))
        else:
            items.append(compact_step_phrase(op, schema, key))
    return oxford_join(items)


def family_sentence_intro(subject, schema, family, slot, key_parts):
    route = route_noun(schema, (key_parts, "route"))
    options = {
        ("sequential", "open"): [
            f"{subject} begins with",
            f"{subject} starts with",
            f"{subject} opens with",
        ],
        ("sequential", "middle"): [
            f"Then the {route} continues with",
            "After that, the sequence moves to",
            f"From there, {subject} continues with",
            f"Later, {subject} proceeds with",
        ],
        ("sequential", "close"): [
            f"The {route} closes with",
            f"{subject} finishes with",
            f"Toward the end, {subject} moves through",
        ],
        ("bookended", "middle"): [
            "Between those endpoints,",
            "Between those points,",
            "In between,",
        ],
        ("resource", "open"): [
            f"The {route} for {subject} begins with",
            f"For {subject}, the sequence first uses",
            f"{subject} first goes through",
        ],
        ("resource", "middle"): [
            f"The next part of the {route} uses",
            "Later in the sequence, the route goes through",
            f"From there, the {route} passes through",
        ],
        ("resource", "close"): [
            f"The {route} ends with",
            f"The final part of the {route} uses",
            f"The {route} finishes by going through",
        ],
        ("dense", "open"): [
            f"{subject} proceeds through",
            f"{subject}'s {route} includes",
            f"{subject} moves through",
        ],
        ("dense", "close"): [
            f"The remainder of the {route} is",
            f"The rest of the {route} covers",
            f"The {route} then continues with",
        ],
        ("movement", "open"): [
            f"{subject} first moves through",
            f"The sequence for {subject} starts by passing through",
            f"{subject} enters the {route} through",
        ],
        ("movement", "middle"): [
            "From there, the sequence shifts to",
            "The route then moves through",
            "After that, the sequence passes through",
        ],
        ("movement", "close"): [
            f"The {route} finishes with",
            "The last part of the sequence reaches",
            "The route eventually closes at",
        ],
    }
    return paraphrase_choice(key_parts, options[(family, slot)])


# =============================================================================
# DISCOURSE FAMILIES
# =============================================================================


def render_family_stepwise(job_id, ops, schema):
    subject = subject_name(job_id, schema)
    total_steps = len(ops)
    openers = (
        f"{subject} has an ordered sequence.",
        f"{subject} follows an ordered sequence.",
        f"For {subject}, the steps are listed below.",
        f"{subject} requires ordered steps.",
        f"{subject}: ordered steps.",
        f"{subject} has a {total_steps}-step sequence.",
    )
    sentences = [paraphrase_choice((job_id, "stepwise", "opener"), openers)]
    for op in ops:
        sentences.append(f"{step_clause(op, schema, (job_id, 'stepwise', op['operation']))}.")
    return " ".join(sentences)


def render_family_chunked(job_id, ops, schema):
    subject = subject_name(job_id, schema)
    groups = split_groups(ops, chunked_sizes(len(ops), max_chunk=5))
    openers = (
        f"{subject} has an ordered sequence.",
        f"{subject} follows an ordered sequence.",
        f"For {subject}, the steps are listed in chunks.",
        f"{subject} requires ordered steps.",
        f"{subject}: steps in order.",
        f"{subject} has a {len(ops)}-step sequence.",
    )
    sentences = [paraphrase_choice((job_id, "chunked", "opener"), openers)]
    for group in groups:
        if len(group) == 1:
            span = f"Step {step_number(group[0])}"
        else:
            span = f"Steps {step_number(group[0])}-{step_number(group[-1])}"
        summary = "; ".join(
            compact_step_phrase(op, schema, (job_id, "chunked", op["operation"])) for op in group
        )
        sentences.append(f"{span}: {summary}.")
    return " ".join(sentences)


def render_family_ordered(job_id, ops, schema):
    subject = subject_name(job_id, schema)
    steps = "; ".join(compact_step_phrase(op, schema, (job_id, "ordered", op["operation"])) for op in ops)
    order_label = paraphrase_choice(
        (job_id, "ordered", "label"),
        ("Order", "Step order", "Route order"),
    )
    openers = (
        f"{subject} has an ordered sequence.",
        f"{subject} follows an ordered sequence.",
        f"For {subject}, use this order.",
        f"{subject} requires ordered steps.",
        f"{subject}: ordered steps.",
        f"{subject} has a {len(ops)}-step sequence.",
    )
    sentences = [
        paraphrase_choice((job_id, "ordered", "opener"), openers),
        f"{order_label}: {steps}.",
    ]
    return " ".join(sentences)


# Per-instance style is fixed: stepwise/chunked/ordered families mixed
# in a deterministic ratio. Pulled out as a constant since both inputs
# to the prior selector function were ignored.
INSTANCE_STYLE = {
    "name": "plain_mixed",
    "families": ("stepwise", "stepwise", "chunked", "chunked", "ordered"),
}


def select_family(instance_name, job_id, style):
    return paraphrase_choice((instance_name, "family", style["name"], job_id), style["families"])


def render_job_block(instance_name, job_id, ops, schema, style):
    family = select_family(instance_name, job_id, style)
    if family == "stepwise":
        return render_family_stepwise(job_id, ops, schema)
    if family == "chunked":
        return render_family_chunked(job_id, ops, schema)
    return render_family_ordered(job_id, ops, schema)


# =============================================================================
# INSTANCE BUILDING
# =============================================================================


def build_situation(raw, schema):
    source_instance = raw.get("instance")
    item_count = raw["jobs"]
    location_count = raw["machines"]
    item_plural = schema["item_label_plural"]
    item_singular = schema["item_label_singular"]
    location_plural = schema["location_label_plural"]
    location_singular = schema["location_label_singular"]

    intro_template = paraphrase_choice(
        (source_instance, "situation", "intro"),
        struct_options("situation", "intro"),
    )
    intro = render_template(intro_template, {
        "n_jobs": item_count,
        "n_machines": location_count,
        "theme": schema["theme"],
        "item_label_singular": item_singular,
        "item_label_plural": item_plural,
        "location_label_singular": location_singular,
        "location_label_plural": location_plural,
    })

    # Name listings are theming-specific (plain output has no name list).
    item_names = list(schema["jobs"].values())
    location_names = list(schema["machines"].values())
    name_sentences = []
    if THEMING_ENABLED:
        if item_count <= 10:
            name_sentences.append(
                f"In canonical order, the {item_plural} are {oxford_join(item_names)}."
            )
        if location_count <= 10:
            name_sentences.append(
                f"The {location_plural} are {oxford_join(location_names)}."
            )

    closing_template = paraphrase_choice(
        (source_instance, "situation", "closing"),
        struct_options("situation", "closing"),
    )
    closing = render_template(closing_template, {
        "item_label_singular": item_singular,
        "item_label_plural": item_plural,
        "location_label_singular": location_singular,
        "location_label_plural": location_plural,
        "theme": schema["theme"],
    })

    return " ".join([intro, *name_sentences, closing])


def build_per_op_constraints(jobs_dict, source_instance, schema):
    """One sentence per op. Byte-equal to the canonical plain output when
    THEMING and PARAPHRASING are both off."""
    sentences = []
    templates = struct_options("constraint", "per_op")
    for j, ops in jobs_dict.items():
        for op in ops:
            template = paraphrase_choice(
                (source_instance, "per_op", j, op["operation"]), templates,
            )
            job_name = schema["jobs"][str(op["job"])]
            machine_name = schema["machines"][str(op["machine"])]
            # Mid-sentence form: plain lowercases the leading char so "Machine 2"
            # becomes "machine 2"; themed names keep their proper-noun casing.
            if THEMING_ENABLED:
                machine_name_mid = machine_name
            else:
                machine_name_mid = (machine_name[0].lower() + machine_name[1:]) if machine_name else machine_name
            # Duration phrasing: plain always uses "{n} time units" (canonical
            # plain wording, even for n=1); themed uses duration_text() for
            # proper singular/plural agreement with the themed time unit.
            if THEMING_ENABLED:
                duration_text_str = duration_text(op["duration"], schema["time_unit"])
            else:
                duration_text_str = f"{op['duration']} {schema['time_unit']}"

            context = {
                "job_id": op["job"],
                "job_name": job_name,
                "operation_id": op["operation"] + 1,
                "machine_id": op["machine"],
                "machine_name": machine_name,
                "machine_name_mid": machine_name_mid,
                "duration_int": op["duration"],
                "duration_text": duration_text_str,
                "item_label_singular": schema["item_label_singular"],
                "item_label_singular_capital": schema["item_label_singular"].capitalize(),
                "location_label_singular": schema["location_label_singular"],
                "time_unit": schema["time_unit"],
            }
            sentences.append(render_template(template, context))
    return sentences


# =============================================================================
# MAIN PIPELINE
# =============================================================================


# ─── plain payload for unified codepath ─────────────────────────────────────
# Used when THEMING_ENABLED is False. Combined with structs.json options[0] +
# raw integer IDs in per_op constraints, this gives the canonical plain (v1)
# output when PARAPHRASING_ENABLED is also False.

JSSP_PLAIN_LABELS = {
    "theme":                       "scheduling problem",
    "time_unit":                   "time units",
    "item_label_singular":         "job",
    "item_label_plural":           "jobs",
    "location_label_singular":     "machine",
    "location_label_plural":       "machines",
    "route_nouns":                 ["route", "sequence", "order"],
}


def generate_plain_payload(schema):
    n_jobs = schema["n_jobs"]
    n_machines = schema["n_machines"]
    return {
        "seed_word":     "plain",
        **JSSP_PLAIN_LABELS,
        "job_names":     [f"Job {i}" for i in range(n_jobs)],
        "machine_names": [f"Machine {i}" for i in range(n_machines)],
    }


def process_directory(input_dir, limit=None, shuffle=False, requested_theme=None):
    instances = []
    instance_id = 1

    for filename in sorted(os.listdir(input_dir)):
        if not filename.endswith(".json"):
            continue
        if limit is not None and len(instances) >= limit:
            break

        file_path = os.path.join(input_dir, filename)

        try:
            raw = load_json(file_path)
            if len(raw["data"]) > MAX_OPERATIONS:
                continue

            source_instance = raw.get("instance", Path(filename).stem)
            jobs = group_by_job(raw["data"])

            # Unified codepath: every variant flows through extract -> payload ->
            # materialize -> situation/constraints. Shape branch on paraphrasing
            # only: per-op sentences when off (the canonical plain output when
            # theming is also off), per-job blocks when on.
            extracted_schema = extract_world_schema(raw)
            if THEMING_ENABLED:
                world_payload = generate_world_payload(source_instance, extracted_schema, requested_theme)
            else:
                world_payload = generate_plain_payload(extracted_schema)
            validate_world_payload(world_payload, extracted_schema)
            schema = materialize_world_schema(world_payload, extracted_schema)

            if PARAPHRASING_ENABLED:
                constraints = [
                    render_job_block(source_instance, job_id, ops, schema, INSTANCE_STYLE)
                    for job_id, ops in jobs.items()
                ]
            else:
                constraints = build_per_op_constraints(jobs, source_instance, schema)

            if shuffle:
                shuffle_rng(source_instance, "permute_constraints").shuffle(constraints)

            instances.append(
                {
                    "instance": instance_id,
                    "source_instance": source_instance,
                    "situation": build_situation(raw, schema),
                    "constraints": constraints,
                    "mapping": build_mapping(source_instance, schema),
                }
            )
            instance_id += 1

        except Exception as exc:
            print(f"[translate] jssp error file={filename}: {exc}", flush=True)
            continue

    return instances


def main():
    parser = argparse.ArgumentParser(description="Translate JSPLib JSON instances to higher-diversity NL JSON.")
    parser.add_argument(
        "--input_dir",
        default=DEFAULT_INPUT_DIR,
        help=f"Directory containing JSPLib JSON instances (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--output_file",
        default=DEFAULT_OUTPUT_FILE,
        help=f"Output JSON path (default: {DEFAULT_OUTPUT_FILE})",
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

    instances = process_directory(
        args.input_dir,
        limit=args.limit,
        shuffle=SHUFFLE_CONSTRAINTS,
        requested_theme=args.theme,
    )

    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "system_prompt": SYSTEM_PROMPT,
                "prompt_text": PROMPT_TEXT,
                "instances": instances,
            },
            handle,
            indent=2,
        )
    print(f"[translate] jssp written={len(instances)} output={args.output_file}", flush=True)


if __name__ == "__main__":
    main()
