"""
INRC-I (.txt files) -> higher-diversity themed NL JSON translator.

This file preserves the canonical INRC parsing logic while separating:
  1. structural diversity from a curated offline JSON library
  2. lightweight domain/theme lexicalization from a world-theme JSON
"""

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.pipeline import (
    load_translation_bool_flag, seeded_rng, stable_int, stable_choice,
    paraphrase_choice, theme_int, shuffle_rng,
    THEMING_ENABLED, PARAPHRASING_ENABLED,
)


# Theme dict used when THEMING is off, so render code can be branch-free.
PLAIN_THEME = {
    "theme":                       "scheduling problem",
    "setting_label":               "hospital ward",
    "problem_label":               "nurse rostering problem",
    "schedule_label":              "schedule",
    "worker_label_singular":       "nurse",
    "worker_label_plural":         "nurses",
    "lead_worker_title":           "Head Nurse",
    "generic_skill_name":          "Nurse",
    "lead_skill_name":             "HeadNurse",
    "off_day_label":               "a rest day",
    "pattern_label":               "pattern",
    "qualification_label_singular": "skill",
    "qualification_label_plural":  "skills",
    "contract_aliases":            {},
    "worker_name_pool":            None,
    "shift_name_pool":             None,
}


# =============================================================================
# CONFIG DEFAULTS
# =============================================================================

DEFAULT_INPUT_DIR_TEMPLATE = "data/inrc-1/instances/{horizon}"
DEFAULT_OUTPUT_FILE_TEMPLATE = "outputs/raw-translations/inrc_{horizon}_translated.json"
RECURSIVE = True
SHUFFLE_CONSTRAINTS = load_translation_bool_flag("shuffle", False)


# =============================================================================
# CONTRACT FIELD ORDER (canonical INRC-I tuple layout)
# =============================================================================

CONTRACT_FIELDS = [
    "single_assignment_per_day",
    "max_num_assignments",
    "min_num_assignments",
    "max_consecutive_working_days",
    "min_consecutive_working_days",
    "max_consecutive_days_off",
    "min_consecutive_days_off",
    "max_consecutive_working_weekends",
    "min_consecutive_working_weekends",
    "max_working_weekends_in_four_weeks",
    # position 10: weekend_definition string
    "complete_weekends",
    "identical_shift_types_weekend",
    "no_night_shift_before_free_weekend",
    "two_free_days_after_night_shift",
    "alternative_skill_category",
]


# =============================================================================
# HELPERS
# =============================================================================

def stable_int_hash(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % (2**31)


def _clean_lines(raw: str) -> list:
    out = []
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("////"):
            continue
        out.append(s.rstrip(";"))
    return out


def _parse_tuple(tok: str) -> dict:
    inner = tok.strip()
    if not (inner.startswith("(") and inner.endswith(")")):
        raise ValueError(f"Not a tuple token: {tok}")
    parts = inner[1:-1].split("|")
    if len(parts) == 2:
        return {"on": int(parts[0]), "weight": int(parts[1])}
    if len(parts) == 3:
        return {"on": int(parts[0]), "weight": int(parts[1]), "value": int(parts[2])}
    raise ValueError(f"Unexpected tuple format: {tok}")


def _is_active(val: dict) -> bool:
    return val.get("on", 0) > 0 or val.get("weight", 0) > 0 or val.get("value", 0) > 0


def _split_top_level_commas(line: str) -> list:
    return [tok.strip() for tok in re.split(r',\s*(?![^()]*\))', line)]


def _extract_section(lines: list, section_header_regex: str, stop_regexes: list) -> list:
    in_sec = False
    out = []
    for line in lines:
        if re.match(section_header_regex, line):
            in_sec = True
            continue
        if in_sec:
            if any(re.match(pat, line) for pat in stop_regexes):
                break
            out.append(line)
    return out


# =============================================================================
# SECTION PARSERS
# =============================================================================

def parse_period(lines: list):
    for line in lines:
        m = re.match(r'^([A-Za-z0-9_\-]+),\s*(\d{4}-\d{2}-\d{2}),\s*(\d{4}-\d{2}-\d{2})$', line)
        if m:
            return m.group(1), m.group(2), m.group(3)
    return "unknown", "unknown", "unknown"


def parse_skills(lines: list) -> list:
    return _extract_section(lines, r'^SKILLS\s*=\s*\d+\s*$',
                             [r'^SHIFT_TYPES\s*=', r'^CONTRACTS\s*=', r'^PATTERNS\s*=', r'^EMPLOYEES'])


def parse_shift_types(lines: list) -> dict:
    sec = _extract_section(lines, r'^SHIFT_TYPES\s*=\s*\d+\s*$',
                            [r'^CONTRACTS\s*=', r'^PATTERNS\s*=', r'^EMPLOYEES', r'^DAY_OF_WEEK_COVER'])
    shifts = {}
    for line in sec:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        code, name, start, end = parts[0], parts[1], parts[2], parts[3]
        try:
            n_skills = int(parts[4])
        except ValueError:
            n_skills = 0
        skill_names = parts[5:5 + n_skills] if len(parts) >= 5 + n_skills else parts[5:]
        shifts[code] = {"code": code, "name": name, "start": start, "end": end, "n_skills": n_skills, "skills": skill_names}
    return shifts


def parse_contracts(lines: list) -> dict:
    sec = _extract_section(lines, r'^CONTRACTS\s*=\s*\d+\s*$',
                            [r'^PATTERNS\s*=', r'^EMPLOYEES', r'^DAY_OF_WEEK_COVER'])
    contracts = {}
    for line in sec:
        tokens = _split_top_level_commas(line)
        if len(tokens) < 2:
            continue
        cid, cname = tokens[0], tokens[1]
        rest = tokens[2:]
        tuple_vals = []
        weekend_definition = "SaturdaySunday"
        n_patterns = 0
        pattern_ids = []
        idx = 0
        tuple_field_pos = 0
        while idx < len(rest):
            tok = rest[idx]
            if tuple_field_pos == 10 and not tok.startswith("("):
                weekend_definition = tok
                idx += 1
                continue
            if tok.startswith("("):
                tuple_vals.append(_parse_tuple(tok))
                tuple_field_pos += 1
                idx += 1
                continue
            if re.fullmatch(r'\d+', tok):
                n_patterns = int(tok)
                idx += 1
                if idx < len(rest):
                    pat_tok = rest[idx].strip()
                    if pat_tok:
                        pattern_ids = [int(x) for x in pat_tok.split() if x.strip()]
                break
            idx += 1
        parsed_constraints = {}
        for i, fname in enumerate(CONTRACT_FIELDS):
            if i < len(tuple_vals):
                parsed_constraints[fname] = tuple_vals[i]
        contracts[cid] = {
            "id": cid, "name": cname, "weekend_definition": weekend_definition,
            "n_patterns": n_patterns, "pattern_ids": pattern_ids, "constraints": parsed_constraints,
        }
    return contracts


def parse_patterns(lines: list) -> dict:
    sec = _extract_section(lines, r'^PATTERNS\s*=\s*\d+\s*$', [r'^EMPLOYEES', r'^DAY_OF_WEEK_COVER'])
    patterns = {}
    for line in sec:
        m = re.match(r'^(\d+),\s*(\d+),\s*(\d+)\s*(.*)$', line)
        if not m:
            continue
        pid, weight, declared_len, remainder = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4).strip()
        sequence = []
        entries = re.findall(r'\(([^)]+)\)', remainder)
        if entries:
            for e in entries:
                parts = [x.strip() for x in e.split("|")]
                if len(parts) == 2:
                    sequence.append({"shift": parts[0], "day": parts[1]})
        else:
            raw_tokens = [tok for tok in remainder.replace(",", " ").split() if tok]
            if len(raw_tokens) % 2 == 0:
                for i in range(0, len(raw_tokens), 2):
                    sequence.append({"shift": raw_tokens[i], "day": raw_tokens[i + 1]})
        patterns[pid] = {"id": pid, "weight": weight, "declared_length": declared_len, "sequence": sequence}
    return patterns


def parse_employees(lines: list) -> dict:
    sec = _extract_section(lines, r'^EMPLOYEES\s+\d+\s*$',
                            [r'^DAY_OF_WEEK_COVER', r'^DATE_SPECIFIC_COVER', r'^DAY_OFF_REQUESTS',
                             r'^DAY_ON_REQUESTS', r'^SHIFT_OFF_REQUESTS', r'^SHIFT_ON_REQUESTS'])
    employees = {}
    for line in sec:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        eid, label, contract_id = parts[0], parts[1], parts[2]
        try:
            n_skills = int(parts[3])
        except ValueError:
            n_skills = 0
        emp_skills = parts[4:4 + n_skills] if len(parts) >= 4 + n_skills else parts[4:]
        employees[eid] = {"id": eid, "label": label, "contract_id": contract_id, "n_skills": n_skills, "skills": emp_skills}
    return employees


def parse_day_of_week_cover(lines: list) -> list:
    sec = _extract_section(lines, r'^DAY_OF_WEEK_COVER\s*=\s*\d+\s*$',
                            [r'^DATE_SPECIFIC_COVER', r'^DAY_OFF_REQUESTS', r'^DAY_ON_REQUESTS',
                             r'^SHIFT_OFF_REQUESTS', r'^SHIFT_ON_REQUESTS'])
    cover_rows = []
    for line in sec:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            day, shift_code, req = parts
            cover_rows.append({"scope": "day_of_week", "day_of_week": day, "shift_code": shift_code, "required": int(req), "skill": None})
        elif len(parts) == 4:
            day, shift_code, skill, req = parts
            cover_rows.append({"scope": "day_of_week", "day_of_week": day, "shift_code": shift_code, "required": int(req), "skill": skill})
    return cover_rows


def parse_date_specific_cover(lines: list) -> list:
    sec = _extract_section(lines, r'^DATE_SPECIFIC_COVER\s*=\s*\d+\s*$',
                            [r'^DAY_OFF_REQUESTS', r'^DAY_ON_REQUESTS', r'^SHIFT_OFF_REQUESTS', r'^SHIFT_ON_REQUESTS'])
    cover_rows = []
    for line in sec:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            dt, shift_code, req = parts
            cover_rows.append({"scope": "date_specific", "date": dt, "shift_code": shift_code, "required": int(req), "skill": None})
        elif len(parts) == 4:
            dt, shift_code, skill, req = parts
            cover_rows.append({"scope": "date_specific", "date": dt, "shift_code": shift_code, "required": int(req), "skill": skill})
    return cover_rows


def parse_requests(lines: list, section: str) -> list:
    stop_map = {
        "DAY_OFF_REQUESTS":   [r'^DAY_ON_REQUESTS', r'^SHIFT_OFF_REQUESTS', r'^SHIFT_ON_REQUESTS'],
        "DAY_ON_REQUESTS":    [r'^SHIFT_OFF_REQUESTS', r'^SHIFT_ON_REQUESTS'],
        "SHIFT_OFF_REQUESTS": [r'^SHIFT_ON_REQUESTS'],
        "SHIFT_ON_REQUESTS":  [r'^$NEVERMATCH$'],
    }
    sec = _extract_section(lines, rf'^{re.escape(section)}\s*=\s*\d+\s*$', stop_map.get(section, [r'^$NEVERMATCH$']))
    requests = []
    for line in sec:
        parts = [p.strip() for p in line.split(",")]
        if section in ("DAY_OFF_REQUESTS", "DAY_ON_REQUESTS") and len(parts) == 3:
            requests.append({"employee_id": parts[0], "date": parts[1], "weight": int(parts[2])})
        elif section in ("SHIFT_OFF_REQUESTS", "SHIFT_ON_REQUESTS") and len(parts) == 4:
            requests.append({"employee_id": parts[0], "date": parts[1], "shift_code": parts[2], "weight": int(parts[3])})
    return requests


# =============================================================================
# SYSTEM PROMPT
# =============================================================================

def collect_txt_files(input_dir: str, recursive: bool = False) -> list:
    p = Path(input_dir)
    pattern = "**/*.txt" if recursive else "*.txt"
    return sorted(str(f) for f in p.glob(pattern))


SYSTEM_PROMPT = (Path(__file__).with_name("assets") / "system_prompt.txt").read_text(encoding="utf-8")
PROMPT_TEXT = (Path(__file__).with_name("assets") / "prompt_text.txt").read_text(encoding="utf-8")

ASSETS_DIR = Path(__file__).with_name("assets")
STRUCT_LIBRARY_PATH = ASSETS_DIR / "structs.json"
WORLD_LIBRARY_PATH = ASSETS_DIR / "world_themes.json"


def oxford_join(items):
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def load_struct_library():
    with STRUCT_LIBRARY_PATH.open("r", encoding="utf-8") as handle:
        library = json.load(handle)

    required_paths = [
        ("situation", "intro"),
        ("situation", "calendar_anchor"),
        ("situation", "counts"),
        ("situation", "closing"),
        ("skill",),
        ("shift_definition", "single_skill"),
        ("shift_definition", "multi_skill"),
        ("shift_definition", "no_skill"),
        ("contract_intro",),
        ("contract_patterns",),
        ("employee", "with_skills"),
        ("employee", "without_skills"),
        ("cover", "day_of_week"),
        ("cover", "day_of_week_skill"),
        ("cover", "date_specific"),
        ("cover", "date_specific_skill"),
        ("pattern",),
        ("requests", "day_off"),
        ("requests", "day_on"),
        ("requests", "shift_off"),
        ("requests", "shift_on"),
    ]
    for field in CONTRACT_FIELDS:
        required_paths.append(("contract_rules", field))

    for path in required_paths:
        cursor = library
        for part in path:
            if part not in cursor:
                raise ValueError(f"Missing INRC struct library section: {'.'.join(path)}")
            cursor = cursor[part]
        if not isinstance(cursor, list) or not cursor:
            raise ValueError(f"INRC struct library section must be a non-empty list: {'.'.join(path)}")

    return library


def load_world_library():
    with WORLD_LIBRARY_PATH.open("r", encoding="utf-8") as handle:
        library = json.load(handle)

    themes = library.get("themes")
    if not isinstance(themes, dict) or not themes:
        raise ValueError("INRC world-theme library must define a non-empty 'themes' object.")

    required_fields = {
        "theme",
        "setting_label",
        "problem_label",
        "schedule_label",
        "worker_label_singular",
        "worker_label_plural",
        "lead_worker_title",
        "worker_name_pool",
        "qualification_label_plural",
        "generic_skill_name",
        "lead_skill_name",
        "pattern_label",
        "off_day_label",
    }

    for theme_key, theme_payload in themes.items():
        missing = sorted(required_fields - set(theme_payload.keys()))
        if missing:
            raise ValueError(f"INRC world theme '{theme_key}' is missing required fields: {', '.join(missing)}")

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


def build_worker_name_map(employee_ids, theme, source_key):
    # Plain mode: identity mapping (worker_name == employee_id) — employees
    # are referenced by raw ID.
    if not THEMING_ENABLED:
        return {eid: eid for eid in employee_ids}
    pool = theme["worker_name_pool"]
    offset = theme_int(source_key, theme["theme"], "worker_names") % len(pool)
    ordered_pool = list(pool[offset:]) + list(pool[:offset])
    mapping = {}
    for idx, employee_id in enumerate(sorted(employee_ids, key=lambda value: int(value))):
        base = ordered_pool[idx % len(ordered_pool)]
        cycle = idx // len(ordered_pool)
        alias = base if cycle == 0 else f"{base} {chr(ord('A') + cycle - 1)}"
        mapping[employee_id] = alias
    return mapping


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


def build_employee_mapping(worker_names):
    by_id = {employee_id: worker_names[employee_id] for employee_id in sorted(worker_names, key=lambda value: int(value))}
    by_name = {name: employee_id for employee_id, name in by_id.items()}
    return {"employees_by_id": by_id, "employee_ids_by_name": by_name}


def build_date_mapping(start_date, end_date):
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    n_days = (end - start).days + 1
    return {
        "start_date_iso": start_date,
        "n_days": n_days,
    }


def build_shift_mapping(shift_name_by_code):
    by_code = {code: shift_name_by_code[code] for code in sorted(shift_name_by_code)}
    by_name = {name: code for code, name in by_code.items()}
    return {"shifts_by_code": by_code, "shift_codes_by_name": by_name}


def worker_name(employee_id, worker_names):
    return worker_names[employee_id]


def worker_count_text(count, theme):
    label = theme["worker_label_singular"] if count == 1 else theme["worker_label_plural"]
    return f"{count} {label}"


def count_text(count, singular, plural):
    label = singular if count == 1 else plural
    return f"{count} {label}"


def ordinal(n):
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def day_reference(date_text):
    # Plain mode: pass raw ISO date through unchanged.
    if not THEMING_ENABLED:
        return date_text
    return f"the {ordinal(date.fromisoformat(date_text).day)}"


def indefinite_phrase(noun):
    article = "an" if noun[:1].lower() in {"a", "e", "i", "o", "u"} else "a"
    return f"{article} {noun}"


def status_text(val):
    hardness = "hard" if val.get("is_hard", 0) else "soft"
    return f"{hardness}, weight {val.get('weight', 0)}"


def themed_contract_name(contract_name, theme):
    # Plain mode: keep original contract name unchanged.
    if not THEMING_ENABLED:
        return contract_name
    aliases = theme.get("contract_aliases", {})
    if contract_name in aliases:
        return aliases[contract_name]
    normalized = contract_name.strip().lower()
    word_aliases = {
        "fulltime": "fulltime",
        "night": "nightduty",
        "50_percent_no_weekend": "halfweekendfree",
    }
    if normalized in word_aliases:
        return word_aliases[normalized]

    percent_map = {
        "25": "quartertime",
        "33": "thirdtime",
        "50": "halftime",
        "66": "twothirdstime",
        "75": "threequartertime",
    }
    match = re.fullmatch(r"(\d+)(?:_)?(?:percent|time)(?:_(\d+))?", normalized)
    if match:
        pct, variant = match.groups()
        base = percent_map.get(pct, f"{pct}-percent-time")
        if variant:
            variant_labels = {
                "1": "alpha",
                "2": "beta",
                "3": "gamma",
                "4": "delta",
            }
            vlabel = variant_labels.get(variant, f"variant {variant}")
            return f"{base}-{vlabel}"
        return base

    return contract_name.replace("_", " ")


def is_generic_shift_label(name, shift_code):
    normalized = name.strip().lower()
    generic_labels = {
        "day",
        "day shift",
        "early",
        "early shift",
        "late",
        "late shift",
        "night",
        "night shift",
        "morning",
        "morning shift",
        "afternoon",
        "afternoon shift",
        "evening",
        "evening shift",
        "swing",
        "swing shift",
    }
    return normalized in generic_labels or normalized == shift_code.strip().lower()


def build_shift_alias_overrides(shift_types, theme, source_key):
    pool = theme.get("shift_name_pool")
    if not isinstance(pool, list) or not pool:
        return {}

    generic_codes = [
        code
        for code, shift in sorted(shift_types.items())
        if is_generic_shift_label(shift["name"], code)
    ]
    if not generic_codes:
        return {}

    aliases = rotate_and_take(pool, len(generic_codes), source_key, theme["theme"], "shift_name_pool")
    return {code: alias for code, alias in zip(generic_codes, aliases)}


def humanize_weekend_definition(token):
    mapping = {
        "SaturdaySunday": "Saturday-Sunday",
        "FridaySaturdaySunday": "Friday-Saturday-Sunday",
    }
    if token in mapping:
        return mapping[token]
    parts = []
    current = []
    for ch in token:
        if ch.isupper() and current:
            parts.append("".join(current))
            current = [ch]
        else:
            current.append(ch)
    if current:
        parts.append("".join(current))
    return "-".join(parts) if parts else token


def lower_first_char(text):
    if not text:
        return text
    return text[0].lower() + text[1:]


def strip_visible_weight_markers(text):
    text = re.sub(r"\s*\((?:hard|soft), weight \d+\)", "", text)
    text = re.sub(r"\s*\(penalty weight \d+\)", "", text)
    text = re.sub(r" with penalty weight \d+", "", text)
    text = re.sub(r" with weight \d+:", ":", text)
    text = re.sub(r", recorded as pattern ([^,]+) with weight \d+, is:", r", recorded as pattern \1, is:", text)
    text = re.sub(r"\(pattern ([^,]+), weight \d+\)", r"(pattern \1)", text)
    text = text.replace(",.", ".")
    text = text.replace(" ,", ",")
    return text


def append_weight_marker(text, weight):
    marker = f"(weight {weight})"
    if text.endswith("."):
        return f"{text[:-1]} {marker}."
    if text.endswith(":"):
        return f"{text} {marker}"
    return f"{text} {marker}"


def render_soft_contract_rule(field, contract_name, weekend_definition, val, theme):
    worker = theme["worker_label_singular"]
    worker_indefinite = indefinite_phrase(worker)
    value = val.get("value")
    weight = val.get("weight", 0)
    weekend = humanize_weekend_definition(weekend_definition)

    # Plain canonical wording when no paraphrasing is requested.
    # Use indefinite_phrase + first-letter capitalize
    # so themed v3A worker labels with vowel-starts (e.g. "associate") get
    # correct "An associate" article instead of "A associate".
    if not PARAPHRASING_ENABLED:
        worker_indef_cap = worker_indefinite[0].upper() + worker_indefinite[1:]
        plain_templates = {
            "single_assignment_per_day": f"{worker_indef_cap} on the {contract_name} contract may be assigned to at most one shift per day.",
            "max_num_assignments": f"{worker_indef_cap} on the {contract_name} contract must work at most {value} assignments over the planning horizon.",
            "min_num_assignments": f"{worker_indef_cap} on the {contract_name} contract must work at least {value} assignments over the planning horizon.",
            "max_consecutive_working_days": f"{worker_indef_cap} on the {contract_name} contract may not work more than {value} consecutive working days.",
            "min_consecutive_working_days": f"{worker_indef_cap} on the {contract_name} contract must work at least {value} consecutive days before taking time off.",
            "max_consecutive_days_off": f"{worker_indef_cap} on the {contract_name} contract may not have more than {value} consecutive days off.",
            "min_consecutive_days_off": f"{worker_indef_cap} on the {contract_name} contract must have at least {value} consecutive days off between working stretches.",
            "max_consecutive_working_weekends": f"{worker_indef_cap} on the {contract_name} contract may not work more than {value} consecutive working weekends under the weekend definition {weekend}.",
            "min_consecutive_working_weekends": f"{worker_indef_cap} on the {contract_name} contract must work at least {value} consecutive working weekends whenever a working-weekend stretch occurs under the weekend definition {weekend}.",
            "max_working_weekends_in_four_weeks": f"{worker_indef_cap} on the {contract_name} contract may work at most {value} weekends in any four-week period under the weekend definition {weekend}.",
            "complete_weekends": f"{worker_indef_cap} on the {contract_name} contract must either work all days of a weekend or none of them, where weekends are defined as {weekend}.",
            "identical_shift_types_weekend": f"{worker_indef_cap} on the {contract_name} contract must work identical shift types across all worked days of a weekend, with weekends defined as {weekend}.",
            "no_night_shift_before_free_weekend": f"{worker_indef_cap} on the {contract_name} contract must not work a night shift immediately before a free weekend, with weekends defined as {weekend}.",
            "two_free_days_after_night_shift": f"{worker_indef_cap} on the {contract_name} contract must have two free days after night shifts.",
            "alternative_skill_category": f"The AlternativeSkillCategory rule is active for the {contract_name} contract.",
        }
        text = plain_templates.get(field, f"The {field} rule applies to the {contract_name} contract.")
        return f"{text} The associated weight is {weight}."

    if field == "single_assignment_per_day":
        return f"Each {worker} on the {contract_name} contract may be assigned to at most one shift per day."

    zero_value_templates = {
        "min_num_assignments": f"As a soft preference, the {contract_name} contract does not require any minimum number of assignments over the planning horizon.",
        "min_consecutive_working_days": f"As a soft preference, the {contract_name} contract does not impose any minimum length on a working stretch.",
        "min_consecutive_days_off": f"As a soft preference, the {contract_name} contract does not impose any minimum length on an off-duty stretch.",
        "min_consecutive_working_weekends": f"As a soft preference, the {contract_name} contract does not impose any minimum length on a working-weekend stretch under the {weekend} weekend definition.",
    }
    if value == 0 and field in zero_value_templates:
        return zero_value_templates[field]

    templates = {
        "single_assignment_per_day": f"As a soft preference, each {worker} on the {contract_name} contract should be assigned to at most one shift per day.",
        "max_num_assignments": f"The schedule is penalized if {worker_indefinite} on the {contract_name} contract receives more than {count_text(value, 'assignment', 'assignments')} over the planning horizon.",
        "min_num_assignments": f"The schedule is penalized if {worker_indefinite} on the {contract_name} contract receives fewer than {count_text(value, 'assignment', 'assignments')} over the planning horizon.",
        "max_consecutive_working_days": f"The schedule is penalized if a working stretch for {worker_indefinite} on the {contract_name} contract exceeds {count_text(value, 'consecutive working day', 'consecutive working days')}.",
        "min_consecutive_working_days": f"As a soft preference, any working stretch for {worker_indefinite} on the {contract_name} contract should last at least {count_text(value, 'consecutive day', 'consecutive days')} before time off begins.",
        "max_consecutive_days_off": f"The schedule is penalized if an off-duty stretch for {worker_indefinite} on the {contract_name} contract exceeds {count_text(value, 'day', 'days')}.",
        "min_consecutive_days_off": f"As a soft preference, any off-duty stretch for {worker_indefinite} on the {contract_name} contract should last at least {count_text(value, 'consecutive day', 'consecutive days')}.",
        "max_consecutive_working_weekends": f"The schedule is penalized if {worker_indefinite} on the {contract_name} contract works more than {count_text(value, 'consecutive working weekend', 'consecutive working weekends')} under the {weekend} weekend definition.",
        "min_consecutive_working_weekends": f"As a soft preference, any working-weekend stretch for {worker_indefinite} on the {contract_name} contract should span at least {count_text(value, 'consecutive weekend', 'consecutive weekends')} under the {weekend} weekend definition.",
        "max_working_weekends_in_four_weeks": f"The schedule is penalized if {worker_indefinite} on the {contract_name} contract works more than {count_text(value, 'weekend', 'weekends')} in any four-week period under the {weekend} weekend definition.",
        "complete_weekends": f"As a soft preference, each weekend under the {weekend} weekend definition should be either fully worked or fully free for {worker_indefinite} on the {contract_name} contract.",
        "identical_shift_types_weekend": f"As a soft preference, any worked weekend for {worker_indefinite} on the {contract_name} contract should use the same shift type on every worked weekend day under the {weekend} weekend definition.",
        "no_night_shift_before_free_weekend": f"As a soft preference, {worker_indefinite} on the {contract_name} contract should avoid a night shift immediately before a free weekend under the {weekend} weekend definition.",
        "two_free_days_after_night_shift": f"As a soft preference, a night shift for {worker_indefinite} on the {contract_name} contract should be followed by two free days.",
        "alternative_skill_category": f"Using an alternative skill category is treated as a soft penalty under the {contract_name} contract.",
    }
    text = templates.get(field, f"As a soft preference, the {field} rule applies to the {contract_name} contract.")
    return append_weight_marker(text, val.get("weight", 0))


def compress_sorted_ints(values):
    if not values:
        return []
    ranges = []
    start = prev = values[0]
    for value in values[1:]:
        if value == prev + 1:
            prev = value
            continue
        ranges.append((start, prev))
        start = prev = value
    ranges.append((start, prev))
    return ranges


def format_pattern_reference(pattern_ids):
    numeric_ids = sorted(int(pattern_id) for pattern_id in pattern_ids)
    ranges = compress_sorted_ints(numeric_ids)
    span_parts = []
    for start, end in ranges:
        if start == end:
            span_parts.append(str(start))
        elif end == start + 1:
            span_parts.extend([str(start), str(end)])
        else:
            span_parts.append(f"{start} through {end}")

    if len(ranges) == 1 and ranges[0][0] == 0 and ranges[0][1] + 1 == len(numeric_ids):
        count = len(numeric_ids)
        label = "pattern" if count == 1 else "patterns"
        return f"all {count} unwanted patterns ({label} {oxford_join(span_parts)})"

    count = len(numeric_ids)
    label = "pattern" if count == 1 else "patterns"
    return f"{count} unwanted {label}: {oxford_join([f'pattern {part}' for part in span_parts])}"


def choose_theme(source_name, employee_count, shift_count, requested_theme=None):
    if requested_theme is not None:
        theme_key = requested_theme.strip().lower()
        if theme_key not in THEMES:
            available = ", ".join(THEME_KEYS)
            raise ValueError(f"Unknown INRC diversity theme '{requested_theme}'. Available: {available}")
        return theme_key
    return THEME_KEYS[theme_int(source_name, employee_count, shift_count, "theme") % len(THEME_KEYS)]


def alias_skill_name(skill_name, theme):
    # Plain mode: pass through original skill name.
    if not THEMING_ENABLED:
        return skill_name
    normalized = skill_name.replace("_", "").lower()
    if "head" in normalized or "lead" in normalized:
        return theme["lead_skill_name"]
    return theme["generic_skill_name"]


def alias_shift_name(shift_name, shift_skills, theme, shift_code=None, alias_overrides=None):
    # Plain mode: pass through original shift name unchanged.
    if not THEMING_ENABLED:
        return shift_name
    out = shift_name
    if shift_code is not None and alias_overrides and shift_code in alias_overrides:
        out = alias_overrides[shift_code]
    replacements = [
        ("Head Nurse", theme["lead_worker_title"]),
        ("Head nurse", theme["lead_worker_title"]),
        ("HeadNurse", theme["lead_worker_title"]),
        ("shift type", "shift"),
        ("Shift Type", "Shift"),
    ]
    for src, dst in replacements:
        out = out.replace(src, dst)
    if any("head" in skill.replace("_", "").lower() or "lead" in skill.replace("_", "").lower() for skill in shift_skills):
        lowered = out.lower()
        if theme["lead_worker_title"].lower() not in lowered and lowered == "day shift":
            out = f"{theme['lead_worker_title']} Day Shift"
    return out


def shift_reference(shift_name):
    return shift_name if shift_name.lower().endswith("shift") else f"{shift_name} shift"


def expand_skill_tokens(raw_skills):
    expanded = []
    for skill in raw_skills:
        expanded.extend(token for token in skill.split() if token)
    return expanded


def pattern_step_to_nl(step, shift_name_by_code, theme):
    shift_code = step["shift"]
    day_name = step["day"]
    if shift_code == "None":
        # Plain canonical wording omits the article; themed uses "the off day".
        shift_desc = "a rest day" if not THEMING_ENABLED else theme["off_day_label"]
    elif shift_code == "Any":
        shift_desc = "any shift"
    elif not THEMING_ENABLED:
        # Plain: "the {bare_name} shift" — no shift_reference helper.
        shift_desc = f"the {shift_name_by_code.get(shift_code, shift_code)} shift"
    else:
        shift_desc = f"the {shift_reference(shift_name_by_code.get(shift_code, shift_code))}"
    day_desc = "on any day" if day_name == "Any" else f"on {day_name}"
    return f"{shift_desc} {day_desc}"


def pattern_to_nl(pattern, shift_name_by_code, theme):
    return ", followed by ".join(pattern_step_to_nl(step, shift_name_by_code, theme) for step in pattern["sequence"])


def parse_instance_facts(filepath):
    raw = Path(filepath).read_text(encoding="utf-8")
    lines = _clean_lines(raw)
    instance_id, start_date, end_date = parse_period(lines)
    skills = parse_skills(lines)
    shift_types = parse_shift_types(lines)
    contracts = parse_contracts(lines)
    patterns = parse_patterns(lines)
    employees = parse_employees(lines)
    dow_cover = parse_day_of_week_cover(lines)
    date_cover = parse_date_specific_cover(lines)
    day_off_requests = parse_requests(lines, "DAY_OFF_REQUESTS")
    day_on_requests = parse_requests(lines, "DAY_ON_REQUESTS")
    shift_off_requests = parse_requests(lines, "SHIFT_OFF_REQUESTS")
    shift_on_requests = parse_requests(lines, "SHIFT_ON_REQUESTS")

    try:
        d0 = date.fromisoformat(start_date)
        d1 = date.fromisoformat(end_date)
        n_days = (d1 - d0).days + 1
    except Exception:
        n_days = None

    return {
        "instance_id": instance_id,
        "source_instance": os.path.basename(filepath),
        "start_date": start_date,
        "end_date": end_date,
        "n_days": n_days,
        "skills": skills,
        "shift_types": shift_types,
        "contracts": contracts,
        "patterns": patterns,
        "employees": employees,
        "dow_cover": dow_cover,
        "date_cover": date_cover,
        "day_off_requests": day_off_requests,
        "day_on_requests": day_on_requests,
        "shift_off_requests": shift_off_requests,
        "shift_on_requests": shift_on_requests,
    }


def render_situation(facts, theme, source_key):
    context = {
        "theme": theme["theme"],
        "setting_label": theme["setting_label"],
        "problem_label": theme["problem_label"],
        "schedule_label": theme["schedule_label"],
        "n_days": facts["n_days"] if facts["n_days"] is not None else "an unknown number of",
        "start_date": facts["start_date"],
        "end_date": facts["end_date"],
        "start_day_reference": day_reference(facts["start_date"]),
        "end_day_reference": day_reference(facts["end_date"]),
        "start_weekday": date.fromisoformat(facts["start_date"]).strftime("%A"),
        "employee_count": len(facts["employees"]),
        "worker_label_plural": theme["worker_label_plural"],
        "contract_count": len(facts["contracts"]),
        "shift_count": len(facts["shift_types"]),
        "skill_count": len(facts["skills"]),
        "pattern_count": len(facts["patterns"]),
        "employee_count_text": worker_count_text(len(facts["employees"]), theme),
        "contract_count_text": count_text(len(facts["contracts"]), "contract type", "contract types"),
        "shift_count_text": count_text(len(facts["shift_types"]), "shift type", "shift types"),
        "skill_count_text": count_text(len(facts["skills"]), "skill type", "skill types"),
        "pattern_count_text": count_text(len(facts["patterns"]), "unwanted pattern", "unwanted patterns"),
    }
    intro = render_template(paraphrase_choice((source_key, "situation", "intro"), struct_options("situation", "intro")), context)
    calendar_anchor = render_template(paraphrase_choice((source_key, "situation", "calendar_anchor"), struct_options("situation", "calendar_anchor")), context)
    counts = render_template(paraphrase_choice((source_key, "situation", "counts"), struct_options("situation", "counts")), context)
    closing = render_template(paraphrase_choice((source_key, "situation", "closing"), struct_options("situation", "closing")), context)
    return " ".join(p for p in (intro, calendar_anchor, counts, closing) if p)


def render_contract_rule(source_key, field, contract_name, weekend_definition, val, theme):
    return render_soft_contract_rule(field, contract_name, weekend_definition, val, theme)


def render_instance(filepath, shuffle=True, requested_theme=None):
    facts = parse_instance_facts(filepath)
    source_key = facts["source_instance"]
    if THEMING_ENABLED:
        theme_key = choose_theme(source_key, len(facts["employees"]), len(facts["shift_types"]), requested_theme=requested_theme)
        theme = THEMES[theme_key]
    else:
        theme_key = "plain"
        theme = PLAIN_THEME
    worker_names = build_worker_name_map(facts["employees"].keys(), theme, source_key)
    employee_mapping = build_employee_mapping(worker_names)
    date_mapping = build_date_mapping(facts["start_date"], facts["end_date"])
    mapping = {
        **employee_mapping,
        **date_mapping,
    }

    skill_aliases = {skill: alias_skill_name(skill, theme) for skill in facts["skills"]}
    shift_name_by_code = {}
    shift_alias_overrides = build_shift_alias_overrides(facts["shift_types"], theme, source_key)
    for code, shift in facts["shift_types"].items():
        shift_name_by_code[code] = alias_shift_name(
            shift["name"],
            shift["skills"],
            theme,
            shift_code=code,
            alias_overrides=shift_alias_overrides,
        )
    mapping.update(build_shift_mapping(shift_name_by_code))

    situation = render_situation(facts, theme, source_key)
    constraints = []

    def add_constraint(text, **_ignored):
        constraints.append(text)

    for skill in facts["skills"]:
        skill_name = skill_aliases[skill]
        template = paraphrase_choice((source_key, "skill", skill), struct_options("skill"))
        add_constraint(
            render_template(template, {"skill_name": skill_name}),
            kind="skill_definition",
            skill_name=skill_name,
        )

    for code, shift in facts["shift_types"].items():
        raw_skill_tokens = expand_skill_tokens(shift["skills"])
        skill_names = [skill_aliases.get(skill, skill) for skill in raw_skill_tokens]
        if len(skill_names) == 0:
            template_key = "no_skill"
        elif len(skill_names) == 1:
            template_key = "single_skill"
        else:
            template_key = "multi_skill"
        template = paraphrase_choice(
            (source_key, "shift", code, template_key, shift["name"]),
            struct_options("shift_definition", template_key),
        )
        add_constraint(
            render_template(
                template,
                {
                    "shift_name": shift_name_by_code[code],
                    "shift_reference": shift_reference(shift_name_by_code[code]),
                    "shift_code": code,
                    "start_time": shift["start"],
                    "end_time": shift["end"],
                    "skill_names": oxford_join(skill_names),
                    "single_skill_name": skill_names[0] if skill_names else "",
                    "skill_names_comma": ", ".join(skill_names),
                },
            ),
            kind="shift_definition",
            shift_code=code,
        )

    for contract_id, contract in facts["contracts"].items():
        contract_name = themed_contract_name(contract["name"], theme)
        intro_template = paraphrase_choice(
            (source_key, "contract_intro", contract_id, contract["name"]),
            struct_options("contract_intro"),
        )
        add_constraint(
            render_template(
                intro_template,
                {
                    "contract_id": contract_id,
                    "contract_name": contract_name,
                    "contract_source_name": contract["name"],
                    "weekend_definition": humanize_weekend_definition(contract["weekend_definition"]),
                },
            ),
            kind="contract_definition",
            contract_id=contract_id,
            contract_name=contract_name,
        )
        if contract["n_patterns"] > 0:
            pattern_template = paraphrase_choice(
                (source_key, "contract_patterns", contract_id, contract["name"]),
                struct_options("contract_patterns"),
            )
            add_constraint(
                render_template(
                    pattern_template,
                    {
                        "contract_name": contract_name,
                        "contract_source_name": contract["name"],
                        "n_patterns": contract["n_patterns"],
                        "pattern_id_csv": ", ".join(str(pid) for pid in contract["pattern_ids"]),
                        "pattern_reference": format_pattern_reference(contract["pattern_ids"]),
                    },
                ),
                kind="contract_pattern_reference",
                contract_id=contract_id,
                pattern_ids=list(contract["pattern_ids"]),
            )
        for field in CONTRACT_FIELDS:
            val = contract["constraints"].get(field)
            if val is None or not _is_active(val):
                continue
            add_constraint(
                render_contract_rule(
                    source_key,
                    field,
                    contract_name,
                    contract["weekend_definition"],
                    val,
                    theme,
                ),
                kind="contract_rule",
                contract_id=contract_id,
                contract_field=field,
                is_hard=val.get("is_hard", 0),
                weight=val.get("weight", 0),
            )

    for employee_id, employee in facts["employees"].items():
        raw_contract_name = facts["contracts"].get(employee["contract_id"], {}).get("name", employee["contract_id"])
        contract_name = themed_contract_name(raw_contract_name, theme)
        raw_skill_tokens = expand_skill_tokens(employee["skills"])
        skill_names = [skill_aliases.get(skill, alias_skill_name(skill, theme)) for skill in raw_skill_tokens]
        template_key = "with_skills" if skill_names else "without_skills"
        template = paraphrase_choice(
            (source_key, "employee", employee_id, template_key, contract_name),
            struct_options("employee", template_key),
        )
        # Plain canonical display: "Nurse {id}".
        # Themed: the themed worker name from the world payload.
        w_name = worker_name(employee_id, worker_names)
        worker_display = f"Nurse {employee_id}" if not THEMING_ENABLED else w_name
        add_constraint(
            render_template(
                template,
                {
                    "employee_id": employee_id,
                    "worker_name": w_name,
                    "worker_display": worker_display,
                    "contract_name": contract_name,
                    "contract_source_name": raw_contract_name,
                    "skill_names": oxford_join(skill_names),
                    "skill_names_comma": ", ".join(skill_names),
                    "qualification_label_plural": theme["qualification_label_plural"],
                },
            ),
            kind="employee_definition",
            employee_id=employee_id,
        )

    for row in facts["dow_cover"]:
        shift_name = shift_name_by_code.get(row["shift_code"], row["shift_code"])
        skill_name = skill_aliases.get(row["skill"], row["skill"]) if row["skill"] is not None else None
        template_key = "day_of_week_skill" if skill_name is not None else "day_of_week"
        template = paraphrase_choice(
            (source_key, "dow_cover", row["day_of_week"], row["shift_code"], row["required"], skill_name or "none"),
            struct_options("cover", template_key),
        )
        add_constraint(
            render_template(
                template,
                {
                    "day_of_week": row["day_of_week"],
                    "shift_name": shift_name,
                    "shift_reference": shift_reference(shift_name),
                    "worker_count_text": worker_count_text(row["required"], theme),
                    "required": row["required"],
                    "worker_label_singular": theme["worker_label_singular"],
                    "skill_name": skill_name,
                },
            ),
            kind="cover_requirement",
            is_hard=True,
            scope="day_of_week",
            shift_code=row["shift_code"],
        )

    for row in facts["date_cover"]:
        shift_name = shift_name_by_code.get(row["shift_code"], row["shift_code"])
        skill_name = skill_aliases.get(row["skill"], row["skill"]) if row["skill"] is not None else None
        template_key = "date_specific_skill" if skill_name is not None else "date_specific"
        template = paraphrase_choice(
            (source_key, "date_cover", row["date"], row["shift_code"], row["required"], skill_name or "none"),
            struct_options("cover", template_key),
        )
        add_constraint(
            render_template(
                template,
                {
                    "date": day_reference(row["date"]),
                    "shift_name": shift_name,
                    "shift_reference": shift_reference(shift_name),
                    "worker_count_text": worker_count_text(row["required"], theme),
                    "required": row["required"],
                    "worker_label_singular": theme["worker_label_singular"],
                    "skill_name": skill_name,
                },
            ),
            kind="cover_requirement",
            is_hard=True,
            scope="date_specific",
            shift_code=row["shift_code"],
            date=row["date"],
        )

    for pattern_id, pattern in facts["patterns"].items():
        template = paraphrase_choice((source_key, "pattern", pattern_id), struct_options("pattern"))
        add_constraint(
            render_template(
                template,
                {
                    "pattern_label": theme["pattern_label"],
                    "pattern_id": pattern_id,
                    "weight": pattern["weight"],
                    "sequence_nl": pattern_to_nl(pattern, shift_name_by_code, theme),
                },
            ),
            kind="unwanted_pattern",
            is_hard=False,
            weight=pattern["weight"],
            pattern_id=pattern_id,
        )

    request_sections = [
        ("day_off", facts["day_off_requests"]),
        ("day_on", facts["day_on_requests"]),
        ("shift_off", facts["shift_off_requests"]),
        ("shift_on", facts["shift_on_requests"]),
    ]
    for request_kind, requests in request_sections:
        for req in requests:
            template_key = (
                source_key,
                "request",
                request_kind,
                req["employee_id"],
                req["date"],
                req.get("shift_code", "no_shift"),
                req["weight"],
            )
            template = paraphrase_choice(template_key, struct_options("requests", request_kind))
            w_name = worker_name(req["employee_id"], worker_names)
            worker_display = f"Nurse {req['employee_id']}" if not THEMING_ENABLED else w_name
            context = {
                "employee_id": req["employee_id"],
                "worker_name": w_name,
                "worker_display": worker_display,
                "date": day_reference(req["date"]),
                "weight": req["weight"],
            }
            if "shift_code" in req:
                context["shift_name"] = shift_name_by_code.get(req["shift_code"], req["shift_code"])
                context["shift_reference"] = shift_reference(context["shift_name"])
            add_constraint(
                render_template(template, context),
                kind=f"{request_kind}_request",
                is_hard=False,
                weight=req["weight"],
                employee_id=req["employee_id"],
                date=req["date"],
                shift_code=req.get("shift_code"),
            )

    if shuffle:
        shuffle_rng(source_key).shuffle(constraints)

    return {
        "instance_id": facts["instance_id"],
        "source_instance": facts["source_instance"],
        "theme": theme_key,
        "mapping": mapping,
        "situation": situation,
        "constraints": constraints,
    }


def main():
    parser = argparse.ArgumentParser(description="Translate INRC-I .txt instances to diverse NL JSON.")
    parser.add_argument(
        "--horizon",
        choices=["sprint", "medium", "long"],
        required=True,
        help="Planning horizon subset (sprint, medium, or long)",
    )
    parser.add_argument(
        "--input_dir",
        default=None,
        help="Directory containing .txt instance files (default: data/inrc-1/instances/<horizon>)",
    )
    parser.add_argument(
        "--output_file",
        default=None,
        help="Output JSON path (default: outputs/raw-translations/inrc_<horizon>_translated.json)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of instances to process (default: None, process all)",
    )
    parser.add_argument(
        "--theme",
        choices=sorted(THEME_KEYS),
        default=None,
        help="Optional theme override. Defaults to a deterministic per-instance theme choice.",
    )
    args = parser.parse_args()

    input_dir = args.input_dir or f"data/inrc-1/instances/{args.horizon}"
    output_file = args.output_file or f"outputs/raw-translations/inrc_{args.horizon}_translated.json"

    files = collect_txt_files(input_dir, RECURSIVE)
    if args.limit is not None:
        files = files[:args.limit]

    if not files:
        return

    label = f"inrc.{args.horizon}"
    print(f"[translate] {label} found={len(files)}", flush=True)
    instances = []
    for i, fpath in enumerate(files, 1):
        try:
            inst = render_instance(
                fpath,
                shuffle=SHUFFLE_CONSTRAINTS,
                requested_theme=args.theme,
            )
            constraints = list(inst["constraints"])

            instances.append(
                {
                    "instance": i,
                    "instance_id": inst["instance_id"],
                    "source_instance": inst["source_instance"],
                    "situation": inst["situation"],
                    "constraints": constraints,
                    "mapping": inst["mapping"],
                }
            )
        except Exception as exc:
            print(f"[translate] {label} error file={os.path.basename(fpath)}: {exc}", flush=True)

    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "system_prompt": SYSTEM_PROMPT,
                "prompt_text": PROMPT_TEXT,
                "instances": instances,
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )
    print(f"[translate] {label} written={len(instances)} output={output_file}", flush=True)


if __name__ == "__main__":
    main()
