from __future__ import annotations

import argparse
from datetime import date, timedelta
import sys
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ortools.sat.python import cp_model

from utils.solutions_common import (
    bool_and,
    configure_solver,
    log_solution_batch,
    log_solution_output,
    write_solutions_json,
)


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
    "complete_weekends",
    "identical_shift_types_weekend",
    "no_night_shift_before_free_weekend",
    "two_free_days_after_night_shift",
    "alternative_skill_category",
]


WEEKEND_DEFINITIONS = {
    "SaturdaySunday": {"Saturday", "Sunday"},
    "FridaySaturdaySunday": {"Friday", "Saturday", "Sunday"},
}


def collect_txt_files(input_dir: str, recursive: bool = False) -> list[str]:
    path = Path(input_dir)
    pattern = "**/*.txt" if recursive else "*.txt"
    return sorted(str(file_path) for file_path in path.glob(pattern))


def _clean_lines(raw: str) -> list[str]:
    out = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("////"):
            continue
        out.append(stripped.rstrip(";"))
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


def _is_enabled_contract_rule(val: dict) -> bool:
    """
    INRC contract tuples use the leading `on` field as the canonical activation flag.
    Some benchmark files carry nonzero weight/value payloads even when the rule is off.
    """
    return int(val.get("on", 0)) > 0


def _split_top_level_commas(line: str) -> list[str]:
    return [tok.strip() for tok in re.split(r',\s*(?![^()]*\))', line)]


def _extract_section(lines: list[str], section_header_regex: str, stop_regexes: list[str]) -> list[str]:
    in_section = False
    out = []
    for line in lines:
        if re.match(section_header_regex, line):
            in_section = True
            continue
        if in_section:
            if any(re.match(pattern, line) for pattern in stop_regexes):
                break
            out.append(line)
    return out


def parse_period(lines: list[str]) -> tuple[str, str, str]:
    for line in lines:
        match = re.match(r'^([A-Za-z0-9_\-]+),\s*(\d{4}-\d{2}-\d{2}),\s*(\d{4}-\d{2}-\d{2})$', line)
        if match:
            return match.group(1), match.group(2), match.group(3)
    return "unknown", "unknown", "unknown"


def parse_skills(lines: list[str]) -> list[str]:
    return _extract_section(
        lines,
        r'^SKILLS\s*=\s*\d+\s*$',
        [r'^SHIFT_TYPES\s*=', r'^CONTRACTS\s*=', r'^PATTERNS\s*=', r'^EMPLOYEES'],
    )


def normalize_skill_names(raw_skills: list[str], expected_count: int | None = None) -> list[str]:
    names: list[str] = []
    for token in raw_skills:
        cleaned = str(token).strip().rstrip(";")
        if not cleaned:
            continue
        names.extend(piece for piece in cleaned.split() if piece)
    if expected_count is not None and expected_count > 0:
        return names[:expected_count]
    return names


def parse_shift_types(lines: list[str]) -> dict:
    section = _extract_section(
        lines,
        r'^SHIFT_TYPES\s*=\s*\d+\s*$',
        [r'^CONTRACTS\s*=', r'^PATTERNS\s*=', r'^EMPLOYEES', r'^DAY_OF_WEEK_COVER'],
    )
    shifts = {}
    for line in section:
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 5:
            continue
        code, name, start, end = parts[0], parts[1], parts[2], parts[3]
        try:
            n_skills = int(parts[4])
        except ValueError:
            n_skills = 0
        skill_names = normalize_skill_names(parts[5:], n_skills)
        shifts[code] = {
            "code": code,
            "name": name,
            "start": start,
            "end": end,
            "n_skills": n_skills,
            "skills": skill_names,
        }
    return shifts


def parse_contracts(lines: list[str]) -> dict:
    section = _extract_section(lines, r'^CONTRACTS\s*=\s*\d+\s*$', [r'^PATTERNS\s*=', r'^EMPLOYEES', r'^DAY_OF_WEEK_COVER'])
    contracts = {}
    for line in section:
        tokens = _split_top_level_commas(line)
        if len(tokens) < 2:
            continue
        contract_id, contract_name = tokens[0], tokens[1]
        rest = tokens[2:]
        tuple_vals = []
        weekend_definition = "SaturdaySunday"
        n_patterns = 0
        pattern_ids = []
        idx = 0
        tuple_field_pos = 0
        while idx < len(rest):
            token = rest[idx]
            if tuple_field_pos == 10 and not token.startswith("("):
                weekend_definition = token
                idx += 1
                continue
            if token.startswith("("):
                tuple_vals.append(_parse_tuple(token))
                tuple_field_pos += 1
                idx += 1
                continue
            if re.fullmatch(r'\d+', token):
                n_patterns = int(token)
                idx += 1
                if idx < len(rest):
                    pattern_token = rest[idx].strip()
                    if pattern_token:
                        pattern_ids = [int(x) for x in pattern_token.split() if x.strip()]
                break
            idx += 1
        parsed_constraints = {}
        for i, field_name in enumerate(CONTRACT_FIELDS):
            if i < len(tuple_vals):
                parsed_constraints[field_name] = tuple_vals[i]
        contracts[contract_id] = {
            "id": contract_id,
            "name": contract_name,
            "weekend_definition": weekend_definition,
            "n_patterns": n_patterns,
            "pattern_ids": pattern_ids,
            "constraints": parsed_constraints,
        }
    return contracts


def parse_patterns(lines: list[str]) -> dict:
    section = _extract_section(lines, r'^PATTERNS\s*=\s*\d+\s*$', [r'^EMPLOYEES', r'^DAY_OF_WEEK_COVER'])
    patterns = {}
    for line in section:
        match = re.match(r'^(\d+),\s*(\d+),\s*(\d+)\s*(.*)$', line)
        if not match:
            continue
        pattern_id, weight, declared_len, remainder = match.group(1), int(match.group(2)), int(match.group(3)), match.group(4).strip()
        sequence = []
        entries = re.findall(r'\(([^)]+)\)', remainder)
        if entries:
            for entry in entries:
                parts = [x.strip() for x in entry.split("|")]
                if len(parts) == 2:
                    sequence.append({"shift": parts[0], "day": parts[1]})
        else:
            raw_tokens = [tok for tok in remainder.replace(",", " ").split() if tok]
            if len(raw_tokens) % 2 == 0:
                for i in range(0, len(raw_tokens), 2):
                    sequence.append({"shift": raw_tokens[i], "day": raw_tokens[i + 1]})
        patterns[pattern_id] = {
            "id": pattern_id,
            "weight": weight,
            "declared_length": declared_len,
            "sequence": sequence,
        }
    return patterns


def parse_employees(lines: list[str]) -> dict:
    section = _extract_section(
        lines,
        r'^EMPLOYEES\s+\d+\s*$',
        [r'^DAY_OF_WEEK_COVER', r'^DATE_SPECIFIC_COVER', r'^DAY_OFF_REQUESTS', r'^DAY_ON_REQUESTS', r'^SHIFT_OFF_REQUESTS', r'^SHIFT_ON_REQUESTS'],
    )
    employees = {}
    for line in section:
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        employee_id, label, contract_id = parts[0], parts[1], parts[2]
        try:
            n_skills = int(parts[3])
        except ValueError:
            n_skills = 0
        employee_skills = normalize_skill_names(parts[4:], n_skills)
        employees[employee_id] = {
            "id": employee_id,
            "label": label,
            "contract_id": contract_id,
            "n_skills": n_skills,
            "skills": employee_skills,
        }
    return employees


def parse_day_of_week_cover(lines: list[str]) -> list[dict]:
    section = _extract_section(
        lines,
        r'^DAY_OF_WEEK_COVER\s*=\s*\d+\s*$',
        [r'^DATE_SPECIFIC_COVER', r'^DAY_OFF_REQUESTS', r'^DAY_ON_REQUESTS', r'^SHIFT_OFF_REQUESTS', r'^SHIFT_ON_REQUESTS'],
    )
    cover_rows = []
    for line in section:
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 3:
            day, shift_code, required = parts
            cover_rows.append({"scope": "day_of_week", "day_of_week": day, "shift_code": shift_code, "required": int(required), "skill": None})
        elif len(parts) == 4:
            day, shift_code, skill, required = parts
            cover_rows.append({"scope": "day_of_week", "day_of_week": day, "shift_code": shift_code, "required": int(required), "skill": skill})
    return cover_rows


def parse_date_specific_cover(lines: list[str]) -> list[dict]:
    section = _extract_section(
        lines,
        r'^DATE_SPECIFIC_COVER\s*=\s*\d+\s*$',
        [r'^DAY_OFF_REQUESTS', r'^DAY_ON_REQUESTS', r'^SHIFT_OFF_REQUESTS', r'^SHIFT_ON_REQUESTS'],
    )
    cover_rows = []
    for line in section:
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 3:
            dt, shift_code, required = parts
            cover_rows.append({"scope": "date_specific", "date": dt, "shift_code": shift_code, "required": int(required), "skill": None})
        elif len(parts) == 4:
            dt, shift_code, skill, required = parts
            cover_rows.append({"scope": "date_specific", "date": dt, "shift_code": shift_code, "required": int(required), "skill": skill})
    return cover_rows


def parse_requests(lines: list[str], section: str) -> list[dict]:
    stop_map = {
        "DAY_OFF_REQUESTS": [r'^DAY_ON_REQUESTS', r'^SHIFT_OFF_REQUESTS', r'^SHIFT_ON_REQUESTS'],
        "DAY_ON_REQUESTS": [r'^SHIFT_OFF_REQUESTS', r'^SHIFT_ON_REQUESTS'],
        "SHIFT_OFF_REQUESTS": [r'^SHIFT_ON_REQUESTS'],
        "SHIFT_ON_REQUESTS": [r'^$NEVERMATCH$'],
    }
    section_lines = _extract_section(lines, rf'^{re.escape(section)}\s*=\s*\d+\s*$', stop_map.get(section, [r'^$NEVERMATCH$']))
    requests = []
    for line in section_lines:
        parts = [part.strip() for part in line.split(",")]
        if section in ("DAY_OFF_REQUESTS", "DAY_ON_REQUESTS") and len(parts) == 3:
            requests.append({"employee_id": parts[0], "date": parts[1], "weight": int(parts[2])})
        elif section in ("SHIFT_OFF_REQUESTS", "SHIFT_ON_REQUESTS") and len(parts) == 4:
            requests.append({"employee_id": parts[0], "date": parts[1], "shift_code": parts[2], "weight": int(parts[3])})
    return requests


def parse_instance_facts(path: str) -> dict:
    raw = Path(path).read_text(encoding="utf-8")
    lines = _clean_lines(raw)
    instance_id, start_date, end_date = parse_period(lines)
    shift_types = parse_shift_types(lines)
    employees = parse_employees(lines)

    return {
        "instance_id": instance_id,
        "source_file": Path(path).name,
        "start_date": start_date,
        "end_date": end_date,
        "skills": parse_skills(lines),
        "shift_types": shift_types,
        "contracts": parse_contracts(lines),
        "patterns": parse_patterns(lines),
        "employees": employees,
        "dow_cover": parse_day_of_week_cover(lines),
        "date_cover": parse_date_specific_cover(lines),
        "day_off_requests": parse_requests(lines, "DAY_OFF_REQUESTS"),
        "day_on_requests": parse_requests(lines, "DAY_ON_REQUESTS"),
        "shift_off_requests": parse_requests(lines, "SHIFT_OFF_REQUESTS"),
        "shift_on_requests": parse_requests(lines, "SHIFT_ON_REQUESTS"),
    }


def date_range(start_date: str, end_date: str) -> list[date]:
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    days = []
    current = start
    while current <= end:
        days.append(current)
        current += timedelta(days=1)
    return days


def effective_cover_rows(facts: dict, dates: list[date]) -> list[dict]:
    cover = {}
    for dt in dates:
        weekday = dt.strftime("%A")
        for row in facts["dow_cover"]:
            if row["day_of_week"] != weekday:
                continue
            key = (dt.isoformat(), row["shift_code"], row["skill"])
            cover[key] = {
                "date": dt.isoformat(),
                "shift_code": row["shift_code"],
                "skill": row["skill"],
                "required": int(row["required"]),
            }
    for row in facts["date_cover"]:
        key = (row["date"], row["shift_code"], row["skill"])
        cover[key] = {
            "date": row["date"],
            "shift_code": row["shift_code"],
            "skill": row["skill"],
            "required": int(row["required"]),
        }
    return sorted(cover.values(), key=lambda item: (item["date"], item["shift_code"], str(item["skill"])))


def weekend_blocks(dates: list[date], weekend_definition: str) -> list[list[int]]:
    weekend_days = WEEKEND_DEFINITIONS.get(weekend_definition, {"Saturday", "Sunday"})
    blocks = []
    current = []
    for idx, dt in enumerate(dates):
        if dt.strftime("%A") in weekend_days:
            current.append(idx)
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return blocks


def night_shift_codes(shift_types: dict) -> set[str]:
    out = set()
    for code, shift in shift_types.items():
        name = shift["name"].lower()
        if "night" in name or code.upper() == "N":
            out.add(code)
    return out


def _normalize_skill_name(skill: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(skill).lower())


def skill_match_status(employee_skills: set[str], shift_skills: list[str]) -> tuple[bool, bool]:
    """Return (is_compatible, uses_alternative_skill)."""
    if not shift_skills:
        return True, False

    employee_norm = {_normalize_skill_name(skill) for skill in employee_skills}
    uses_alternative = False
    for required_skill in shift_skills:
        required_norm = _normalize_skill_name(required_skill)
        if required_norm in employee_norm:
            continue

        # INRC's alternative-skill setting allows a lower category such as Nurse
        # to temporarily cover a higher category such as HeadNurse.
        if any(required_norm.endswith(skill_norm) and required_norm != skill_norm for skill_norm in employee_norm):
            uses_alternative = True
            continue

        return False, False

    return True, uses_alternative


def run_lengths(bits: list[int]) -> list[int]:
    runs = []
    current = 0
    for bit in bits:
        if bit:
            current += 1
        elif current:
            runs.append(current)
            current = 0
    if current:
        runs.append(current)
    return runs


def add_run_penalty_terms(
    model: cp_model.CpModel,
    bits: list[cp_model.IntVar],
    min_len: int,
    max_len: int,
    prefix: str,
) -> list[cp_model.LinearExpr]:
    penalty_terms = []
    n_bits = len(bits)
    for start in range(n_bits):
        for end in range(start, n_bits):
            run_len = end - start + 1
            penalty = max(0, run_len - max_len)
            if min_len > 0:
                penalty += max(0, min_len - run_len)
            if penalty <= 0:
                continue

            literals = [bits[idx] for idx in range(start, end + 1)]
            if start > 0:
                literals.append(bits[start - 1].Not())
            if end + 1 < n_bits:
                literals.append(bits[end + 1].Not())

            run_var = model.NewBoolVar(f"{prefix}_{start}_{end}")
            for lit in literals:
                model.AddImplication(run_var, lit)
            model.AddBoolOr([run_var] + [lit.Not() for lit in literals])
            penalty_terms.append(penalty * run_var)

    return penalty_terms


def compute_inrc_penalty(
    facts: dict,
    dates: list[date],
    assignment: dict[tuple[str, int], str | None],
) -> int:
    total = 0
    weekday_names = [dt.strftime("%A") for dt in dates]

    employee_to_contract = {employee_id: facts["employees"][employee_id]["contract_id"] for employee_id in facts["employees"]}
    night_codes = night_shift_codes(facts["shift_types"])

    for employee_id, employee in facts["employees"].items():
        contract = facts["contracts"][employee["contract_id"]]
        employee_skills = set(employee["skills"])
        shifts = [assignment[(employee_id, day)] for day in range(len(dates))]
        work = [1 if shift is not None else 0 for shift in shifts]
        off = [1 - value for value in work]

        weekend_def = contract["weekend_definition"]
        blocks = weekend_blocks(dates, weekend_def)
        weekend_work = [1 if any(work[day] for day in block) else 0 for block in blocks]

        for field, payload in contract["constraints"].items():
            if not _is_enabled_contract_rule(payload):
                continue
            weight = int(payload.get("weight", 0))
            value = int(payload.get("value", 0))

            if field == "max_num_assignments":
                total += weight * max(0, sum(work) - value)
            elif field == "min_num_assignments":
                total += weight * max(0, value - sum(work))
            elif field == "max_consecutive_working_days":
                total += weight * sum(max(0, run - value) for run in run_lengths(work))
            elif field == "min_consecutive_working_days":
                if value > 0:
                    total += weight * sum(max(0, value - run) for run in run_lengths(work))
            elif field == "max_consecutive_days_off":
                total += weight * sum(max(0, run - value) for run in run_lengths(off))
            elif field == "min_consecutive_days_off":
                if value > 0:
                    total += weight * sum(max(0, value - run) for run in run_lengths(off))
            elif field == "max_consecutive_working_weekends":
                total += weight * sum(max(0, run - value) for run in run_lengths(weekend_work))
            elif field == "min_consecutive_working_weekends":
                if value > 0:
                    total += weight * sum(max(0, value - run) for run in run_lengths(weekend_work))
            elif field == "max_working_weekends_in_four_weeks":
                for start in range(max(0, len(blocks) - 3)):
                    total += weight * max(0, sum(weekend_work[start : start + 4]) - value)
            elif field == "complete_weekends":
                for block in blocks:
                    worked = [work[day] for day in block]
                    if any(worked) and not all(worked):
                        total += weight
            elif field == "identical_shift_types_weekend":
                for block in blocks:
                    weekend_shift_types = {shifts[day] if shifts[day] is not None else "OFF" for day in block}
                    worked_shifts = {shift for shift in weekend_shift_types if shift != "OFF"}
                    if len(worked_shifts) > 1:
                        total += weight
                    elif worked_shifts and "OFF" in weekend_shift_types:
                        total += weight
            elif field == "no_night_shift_before_free_weekend":
                for block in blocks:
                    prev = block[0] - 1
                    if prev >= 0 and all(off[day] for day in block) and shifts[prev] in night_codes:
                        total += weight
            elif field == "two_free_days_after_night_shift":
                for day_idx, shift in enumerate(shifts):
                    if shift not in night_codes:
                        continue
                    if day_idx + 2 >= len(dates) or work[day_idx + 1] or work[day_idx + 2]:
                        total += weight
            elif field == "alternative_skill_category":
                for shift_code in shifts:
                    if shift_code is None:
                        continue
                    shift = facts["shift_types"][shift_code]
                    compatible, uses_alternative = skill_match_status(employee_skills, shift["skills"])
                    if compatible and uses_alternative:
                        total += weight

        for request in facts["day_off_requests"]:
            if request["employee_id"] == employee_id:
                day_idx = (date.fromisoformat(request["date"]) - dates[0]).days
                if 0 <= day_idx < len(dates) and work[day_idx]:
                    total += int(request["weight"])
        for request in facts["day_on_requests"]:
            if request["employee_id"] == employee_id:
                day_idx = (date.fromisoformat(request["date"]) - dates[0]).days
                if 0 <= day_idx < len(dates) and not work[day_idx]:
                    total += int(request["weight"])
        for request in facts["shift_off_requests"]:
            if request["employee_id"] == employee_id:
                day_idx = (date.fromisoformat(request["date"]) - dates[0]).days
                if 0 <= day_idx < len(dates) and shifts[day_idx] == request["shift_code"]:
                    total += int(request["weight"])
        for request in facts["shift_on_requests"]:
            if request["employee_id"] == employee_id:
                day_idx = (date.fromisoformat(request["date"]) - dates[0]).days
                if 0 <= day_idx < len(dates) and shifts[day_idx] != request["shift_code"]:
                    total += int(request["weight"])

        for pattern_id in contract["pattern_ids"]:
            pattern = facts["patterns"].get(str(pattern_id))
            if pattern is None:
                pattern = facts["patterns"].get(pattern_id)
            if pattern is None:
                continue
            seq = pattern["sequence"]
            for start_idx in range(len(dates) - len(seq) + 1):
                matched = True
                for offset, step in enumerate(seq):
                    day_idx = start_idx + offset
                    shift = shifts[day_idx]
                    if step["day"] != "Any" and weekday_names[day_idx] != step["day"]:
                        matched = False
                        break
                    if step["shift"] == "None":
                        if shift is not None:
                            matched = False
                            break
                    elif step["shift"] == "Any":
                        if shift is None:
                            matched = False
                            break
                    elif shift != step["shift"]:
                        matched = False
                        break
                if matched:
                    total += int(pattern["weight"])

    return total


def solve_inrc_instance(facts: dict, time_limit: float, workers: int) -> int | None:
    dates = date_range(facts["start_date"], facts["end_date"])
    cover_rows = effective_cover_rows(facts, dates)
    shift_codes = list(facts["shift_types"].keys())
    night_codes = night_shift_codes(facts["shift_types"])

    model = cp_model.CpModel()
    x = {}
    work = {}
    off = {}
    date_index = {dt.isoformat(): idx for idx, dt in enumerate(dates)}

    employee_ids = sorted(facts["employees"].keys(), key=lambda value: int(value))
    skill_sets = {employee_id: set(facts["employees"][employee_id]["skills"]) for employee_id in employee_ids}
    alternative_assignments = set()

    for employee_id in employee_ids:
        contract = facts["contracts"][facts["employees"][employee_id]["contract_id"]]
        alt_skill_rule = contract["constraints"].get("alternative_skill_category", {})
        allow_alternative_skill = _is_enabled_contract_rule(alt_skill_rule)
        for day_idx in range(len(dates)):
            compatible = []
            for shift_code, shift in facts["shift_types"].items():
                can_cover, uses_alternative = skill_match_status(skill_sets[employee_id], shift["skills"])
                if not can_cover:
                    continue
                if uses_alternative and not allow_alternative_skill:
                    continue
                var = model.NewBoolVar(f"x_{employee_id}_{day_idx}_{shift_code}")
                x[(employee_id, day_idx, shift_code)] = var
                compatible.append(var)
                if uses_alternative:
                    alternative_assignments.add((employee_id, day_idx, shift_code))
            if compatible:
                model.Add(sum(compatible) <= 1)
                work[(employee_id, day_idx)] = model.NewBoolVar(f"work_{employee_id}_{day_idx}")
                model.Add(work[(employee_id, day_idx)] == sum(compatible))
            else:
                work[(employee_id, day_idx)] = model.NewBoolVar(f"work_{employee_id}_{day_idx}")
                model.Add(work[(employee_id, day_idx)] == 0)
            off[(employee_id, day_idx)] = model.NewBoolVar(f"off_{employee_id}_{day_idx}")
            model.Add(off[(employee_id, day_idx)] + work[(employee_id, day_idx)] == 1)

    for row in cover_rows:
        day_idx = date_index[row["date"]]
        if row["skill"] is None:
            candidates = [
                x[(employee_id, day_idx, row["shift_code"])]
                for employee_id in employee_ids
                if (employee_id, day_idx, row["shift_code"]) in x
            ]
        else:
            candidates = [
                x[(employee_id, day_idx, row["shift_code"])]
                for employee_id in employee_ids
                if (employee_id, day_idx, row["shift_code"]) in x
                and skill_match_status(skill_sets[employee_id], [row["skill"]])[0]
            ]
        model.Add(sum(candidates) >= int(row["required"]))

    objective_terms = []
    weekend_block_cache = {}
    for employee_id in employee_ids:
        contract = facts["contracts"][facts["employees"][employee_id]["contract_id"]]
        blocks = weekend_block_cache.setdefault(
            contract["weekend_definition"],
            weekend_blocks(dates, contract["weekend_definition"]),
        )
        weekday_names = [dt.strftime("%A") for dt in dates]
        work_bits = [work[(employee_id, day_idx)] for day_idx in range(len(dates))]
        off_bits = [off[(employee_id, day_idx)] for day_idx in range(len(dates))]

        weekend_work = []
        for block_idx, block in enumerate(blocks):
            weekend_work_var = model.NewBoolVar(f"weekend_work_{employee_id}_{block_idx}")
            if block:
                model.AddMaxEquality(weekend_work_var, [work[(employee_id, day_idx)] for day_idx in block])
            else:
                model.Add(weekend_work_var == 0)
            weekend_work.append(weekend_work_var)

        for request in facts["day_off_requests"]:
            if request["employee_id"] != employee_id:
                continue
            day_idx = date_index.get(request["date"])
            if day_idx is not None:
                objective_terms.append(int(request["weight"]) * work[(employee_id, day_idx)])
        for request in facts["day_on_requests"]:
            if request["employee_id"] != employee_id:
                continue
            day_idx = date_index.get(request["date"])
            if day_idx is not None:
                objective_terms.append(int(request["weight"]) * off[(employee_id, day_idx)])
        for request in facts["shift_off_requests"]:
            if request["employee_id"] != employee_id:
                continue
            day_idx = date_index.get(request["date"])
            if day_idx is not None and (employee_id, day_idx, request["shift_code"]) in x:
                objective_terms.append(int(request["weight"]) * x[(employee_id, day_idx, request["shift_code"])])
        for request in facts["shift_on_requests"]:
            if request["employee_id"] != employee_id:
                continue
            day_idx = date_index.get(request["date"])
            if day_idx is None:
                continue
            key = (employee_id, day_idx, request["shift_code"])
            if key in x:
                objective_terms.append(int(request["weight"]) * (1 - x[key]))
            else:
                objective_terms.append(int(request["weight"]))

        for pattern_id in contract["pattern_ids"]:
            pattern = facts["patterns"].get(str(pattern_id))
            if pattern is None:
                pattern = facts["patterns"].get(pattern_id)
            if pattern is None:
                continue
            seq = pattern["sequence"]
            for start_idx in range(len(dates) - len(seq) + 1):
                literals = []
                valid_anchor = True
                for offset, step in enumerate(seq):
                    day_idx = start_idx + offset
                    if step["day"] != "Any" and weekday_names[day_idx] != step["day"]:
                        valid_anchor = False
                        break
                    if step["shift"] == "None":
                        literals.append(off[(employee_id, day_idx)])
                    elif step["shift"] == "Any":
                        literals.append(work[(employee_id, day_idx)])
                    else:
                        if (employee_id, day_idx, step["shift"]) not in x:
                            valid_anchor = False
                            break
                        literals.append(x[(employee_id, day_idx, step["shift"])])
                if not valid_anchor:
                    continue
                match = bool_and(model, literals, f"pattern_{employee_id}_{pattern_id}_{start_idx}")
                objective_terms.append(int(pattern["weight"]) * match)

        total_work = sum(work_bits)
        for field, payload in contract["constraints"].items():
            if not _is_enabled_contract_rule(payload):
                continue

            weight = int(payload.get("weight", 0))
            value = int(payload.get("value", 0))
            if weight <= 0:
                continue

            if field == "max_num_assignments":
                excess = model.NewIntVar(0, len(dates), f"max_assign_excess_{employee_id}")
                model.Add(excess >= total_work - value)
                objective_terms.append(weight * excess)
            elif field == "min_num_assignments":
                shortfall = model.NewIntVar(0, len(dates), f"min_assign_shortfall_{employee_id}")
                model.Add(shortfall >= value - total_work)
                objective_terms.append(weight * shortfall)
            elif field == "max_consecutive_working_days":
                objective_terms.extend(
                    weight * term
                    for term in add_run_penalty_terms(
                        model,
                        work_bits,
                        0,
                        value,
                        f"max_work_run_{employee_id}",
                    )
                )
            elif field == "min_consecutive_working_days" and value > 0:
                objective_terms.extend(
                    weight * term
                    for term in add_run_penalty_terms(
                        model,
                        work_bits,
                        value,
                        len(dates),
                        f"min_work_run_{employee_id}",
                    )
                )
            elif field == "max_consecutive_days_off":
                objective_terms.extend(
                    weight * term
                    for term in add_run_penalty_terms(
                        model,
                        off_bits,
                        0,
                        value,
                        f"max_off_run_{employee_id}",
                    )
                )
            elif field == "min_consecutive_days_off" and value > 0:
                objective_terms.extend(
                    weight * term
                    for term in add_run_penalty_terms(
                        model,
                        off_bits,
                        value,
                        len(dates),
                        f"min_off_run_{employee_id}",
                    )
                )
            elif field == "max_consecutive_working_weekends":
                objective_terms.extend(
                    weight * term
                    for term in add_run_penalty_terms(
                        model,
                        weekend_work,
                        0,
                        value,
                        f"max_weekend_run_{employee_id}",
                    )
                )
            elif field == "min_consecutive_working_weekends" and value > 0:
                objective_terms.extend(
                    weight * term
                    for term in add_run_penalty_terms(
                        model,
                        weekend_work,
                        value,
                        len(blocks) if blocks else 0,
                        f"min_weekend_run_{employee_id}",
                    )
                )
            elif field == "max_working_weekends_in_four_weeks":
                for start in range(max(0, len(blocks) - 3)):
                    window_work = sum(weekend_work[start : start + 4])
                    excess = model.NewIntVar(0, 4, f"weekend_4wk_excess_{employee_id}_{start}")
                    model.Add(excess >= window_work - value)
                    objective_terms.append(weight * excess)
            elif field == "complete_weekends":
                for block_idx, block in enumerate(blocks):
                    if not block:
                        continue
                    any_work = weekend_work[block_idx]
                    all_work = bool_and(
                        model,
                        [work[(employee_id, day_idx)] for day_idx in block],
                        f"all_weekend_work_{employee_id}_{block_idx}",
                    )
                    violation = model.NewBoolVar(f"complete_weekend_violation_{employee_id}_{block_idx}")
                    model.Add(violation >= any_work - all_work)
                    model.Add(violation <= any_work)
                    model.Add(violation <= 1 - all_work)
                    objective_terms.append(weight * violation)
            elif field == "identical_shift_types_weekend":
                for block_idx, block in enumerate(blocks):
                    shift_present = []
                    for shift_code in shift_codes:
                        present = model.NewBoolVar(f"weekend_shift_present_{employee_id}_{block_idx}_{shift_code}")
                        vars_for_shift = [
                            x[(employee_id, day_idx, shift_code)]
                            for day_idx in block
                            if (employee_id, day_idx, shift_code) in x
                        ]
                        if vars_for_shift:
                            model.AddMaxEquality(present, vars_for_shift)
                        else:
                            model.Add(present == 0)
                        shift_present.append(present)
                    any_off = model.NewBoolVar(f"weekend_off_present_{employee_id}_{block_idx}")
                    off_bits = [off[(employee_id, day_idx)] for day_idx in block]
                    if off_bits:
                        model.AddMaxEquality(any_off, off_bits)
                    else:
                        model.Add(any_off == 0)
                    shift_count = model.NewIntVar(0, len(shift_codes), f"weekend_shift_count_{employee_id}_{block_idx}")
                    model.Add(shift_count == sum(shift_present))
                    worked_any = weekend_work[block_idx]
                    violation = model.NewBoolVar(f"identical_weekend_violation_{employee_id}_{block_idx}")
                    multiple_shift_types = model.NewBoolVar(f"weekend_multi_shift_type_{employee_id}_{block_idx}")
                    model.Add(shift_count >= 2).OnlyEnforceIf(multiple_shift_types)
                    model.Add(shift_count <= 1).OnlyEnforceIf(multiple_shift_types.Not())
                    partial_weekend = bool_and(
                        model,
                        [worked_any, any_off],
                        f"partial_weekend_{employee_id}_{block_idx}",
                    )
                    model.AddMaxEquality(violation, [multiple_shift_types, partial_weekend])
                    objective_terms.append(weight * violation)
            elif field == "no_night_shift_before_free_weekend":
                for block_idx, block in enumerate(blocks):
                    prev = block[0] - 1
                    if prev < 0:
                        continue
                    free_weekend = bool_and(
                        model,
                        [off[(employee_id, day_idx)] for day_idx in block],
                        f"free_weekend_{employee_id}_{block_idx}",
                    )
                    night_prev = model.NewBoolVar(f"night_prev_{employee_id}_{block_idx}")
                    prev_night_vars = [
                        x[(employee_id, prev, shift_code)]
                        for shift_code in night_codes
                        if (employee_id, prev, shift_code) in x
                    ]
                    if prev_night_vars:
                        model.AddMaxEquality(night_prev, prev_night_vars)
                    else:
                        model.Add(night_prev == 0)
                    violation = bool_and(model, [free_weekend, night_prev], f"night_before_free_weekend_{employee_id}_{block_idx}")
                    objective_terms.append(weight * violation)
            elif field == "two_free_days_after_night_shift":
                for day_idx in range(len(dates)):
                    night_today = model.NewBoolVar(f"night_today_{employee_id}_{day_idx}")
                    night_today_vars = [
                        x[(employee_id, day_idx, shift_code)]
                        for shift_code in night_codes
                        if (employee_id, day_idx, shift_code) in x
                    ]
                    if night_today_vars:
                        model.AddMaxEquality(night_today, night_today_vars)
                    else:
                        model.Add(night_today == 0)
                    if day_idx + 2 >= len(dates):
                        objective_terms.append(weight * night_today)
                        continue
                    later_work = model.NewBoolVar(f"later_work_after_night_{employee_id}_{day_idx}")
                    model.AddMaxEquality(
                        later_work,
                        [work[(employee_id, day_idx + 1)], work[(employee_id, day_idx + 2)]],
                    )
                    violation = bool_and(model, [night_today, later_work], f"night_recovery_violation_{employee_id}_{day_idx}")
                    objective_terms.append(weight * violation)
            elif field == "alternative_skill_category":
                for day_idx in range(len(dates)):
                    for shift_code in shift_codes:
                        key = (employee_id, day_idx, shift_code)
                        if key in alternative_assignments and key in x:
                            objective_terms.append(weight * x[key])

    model.Minimize(sum(objective_terms) if objective_terms else 0)

    solver = configure_solver(time_limit=time_limit, workers=workers)
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    assignment = {}
    for employee_id in employee_ids:
        for day_idx in range(len(dates)):
            assigned = None
            for shift_code in shift_codes:
                if (employee_id, day_idx, shift_code) in x and solver.Value(x[(employee_id, day_idx, shift_code)]):
                    assigned = shift_code
                    break
            assignment[(employee_id, day_idx)] = assigned

    return compute_inrc_penalty(facts, dates, assignment)


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve INRC source instances and emit solution JSON.")
    parser.add_argument("--root_dir", default="data/inrc-1/instances")
    parser.add_argument("--horizons", nargs="*", default=["sprint", "medium", "long"])
    parser.add_argument("--output_file", default="outputs/solutions/inrc_solutions.json")
    parser.add_argument("--limit_per_horizon", type=int, default=None)
    parser.add_argument("--time_limit", type=float, default=20.0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    records = []
    root_dir = Path(args.root_dir)
    for horizon in args.horizons:
        files = collect_txt_files(str(root_dir / horizon), recursive=True)
        if args.limit_per_horizon is not None:
            files = files[: args.limit_per_horizon]
        horizon_records = 0
        horizon_unsolved = 0
        for path in files:
            facts = parse_instance_facts(path)
            solution = solve_inrc_instance(facts, time_limit=args.time_limit, workers=args.workers)
            records.append({"source_instance": Path(path).name, "solution": solution})
            horizon_records += 1
            if solution is None:
                horizon_unsolved += 1
            print(f"[solve] inrc.{horizon} [{horizon_records}/{len(files)}] {Path(path).name} solution={solution}", flush=True)
        log_solution_batch(f"inrc.{horizon}", selected=len(files), written=horizon_records, unsolved=horizon_unsolved)

    write_solutions_json(records, args.output_file)
    log_solution_output(args.output_file, records)


if __name__ == "__main__":
    main()
