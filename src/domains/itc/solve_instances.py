from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ortools.sat.python import cp_model

from utils.solutions_common import configure_solver, log_solution_batch, log_solution_output, write_solutions_json
from src.domains.itc.translate import parse_itc_file


def build_lectures(parsed: dict) -> list[dict]:
    course_to_curricula = defaultdict(set)
    for curriculum in parsed["curricula"]:
        for course in curriculum["courses"]:
            course_to_curricula[course].add(curriculum["curriculum"])

    unavailable = defaultdict(set)
    for row in parsed["unavailability"]:
        unavailable[row["course"]].add((row["day"], row["period"]))

    lectures = []
    lecture_id = 0
    for course in parsed["courses"]:
        for lecture_no in range(int(course["lectures"])):
            lectures.append(
                {
                    "id": lecture_id,
                    "course": course["course"],
                    "teacher": course["teacher"],
                    "students": int(course["students"]),
                    "min_days": int(course["min_days"]),
                    "curricula": set(course_to_curricula[course["course"]]),
                    "unavailable": set(unavailable[course["course"]]),
                    "lecture_no": lecture_no,
                }
            )
            lecture_id += 1
    return lectures


def slot_index_map(n_days: int, periods_per_day: int) -> list[tuple[int, int]]:
    return [(day, period) for day in range(n_days) for period in range(periods_per_day)]


def build_conflict_maps(lectures: list[dict]) -> tuple[dict[str, list[int]], dict[str, list[int]], dict[str, list[int]]]:
    course_to_lectures = defaultdict(list)
    teacher_to_lectures = defaultdict(list)
    curriculum_to_lectures = defaultdict(list)

    for lecture in lectures:
        course_to_lectures[lecture["course"]].append(lecture["id"])
        teacher_to_lectures[lecture["teacher"]].append(lecture["id"])
        for curriculum in lecture["curricula"]:
            curriculum_to_lectures[curriculum].append(lecture["id"])

    return course_to_lectures, teacher_to_lectures, curriculum_to_lectures


def greedy_slot_assignment(parsed: dict, lectures: list[dict]) -> dict[int, tuple[int, int]] | None:
    n_days = int(parsed["meta"]["Days"])
    periods_per_day = int(parsed["meta"]["Periods_per_day"])
    room_count = len(parsed["rooms"])
    total_room_capacity = sum(int(room["capacity"]) for room in parsed["rooms"])
    slots = slot_index_map(n_days, periods_per_day)
    lecture_by_id = {lecture["id"]: lecture for lecture in lectures}
    allowed_slot_indices = {
        lecture["id"]: [
            slot_idx
            for slot_idx, (day, period) in enumerate(slots)
            if (day, period) not in lecture["unavailable"]
        ]
        for lecture in lectures
    }

    def allowed_slot_count(lecture: dict) -> int:
        return len(allowed_slot_indices[lecture["id"]])

    def order_key(lecture: dict) -> tuple[int, int, int, int]:
        return (
            allowed_slot_count(lecture),
            -len(lecture["curricula"]),
            -lecture["students"],
            -lecture["min_days"],
        )

    restart_count = 10
    for attempt in range(restart_count):
        rng = random.Random(1000 + attempt)
        slot_courses = [set() for _ in slots]
        slot_teachers = [set() for _ in slots]
        slot_curricula = [set() for _ in slots]
        slot_load = [0 for _ in slots]
        slot_student_demand = [0 for _ in slots]
        slot_lectures = [set() for _ in slots]
        course_days = defaultdict(set)
        curriculum_day_periods = defaultdict(set)
        assignments: dict[int, tuple[int, int]] = {}
        lecture_to_slot: dict[int, int] = {}

        ordered_ids = [lecture["id"] for lecture in sorted(lectures, key=order_key)]
        grouped = defaultdict(list)
        for lecture_id in ordered_ids:
            grouped[order_key(lecture_by_id[lecture_id])].append(lecture_id)
        ordered_ids = []
        for key in sorted(grouped):
            block = grouped[key]
            rng.shuffle(block)
            ordered_ids.extend(block)

        def assign_to_slot(lecture_id: int, slot_idx: int) -> None:
            lecture = lecture_by_id[lecture_id]
            day, period = slots[slot_idx]
            assignments[lecture_id] = (day, period)
            lecture_to_slot[lecture_id] = slot_idx
            slot_courses[slot_idx].add(lecture["course"])
            slot_teachers[slot_idx].add(lecture["teacher"])
            slot_curricula[slot_idx].update(lecture["curricula"])
            slot_load[slot_idx] += 1
            slot_student_demand[slot_idx] += lecture["students"]
            slot_lectures[slot_idx].add(lecture_id)
            course_days[lecture["course"]].add(day)
            for curriculum in lecture["curricula"]:
                curriculum_day_periods[(curriculum, day)].add(period)

        def unassign_from_slot(lecture_id: int) -> None:
            slot_idx = lecture_to_slot.pop(lecture_id)
            lecture = lecture_by_id[lecture_id]
            day, period = slots[slot_idx]
            slot_lectures[slot_idx].remove(lecture_id)
            slot_load[slot_idx] -= 1
            slot_student_demand[slot_idx] -= lecture["students"]

            slot_courses[slot_idx].discard(lecture["course"])
            slot_teachers[slot_idx].discard(lecture["teacher"])
            slot_curricula[slot_idx].difference_update(lecture["curricula"])
            for other_lecture_id in slot_lectures[slot_idx]:
                other = lecture_by_id[other_lecture_id]
                slot_courses[slot_idx].add(other["course"])
                slot_teachers[slot_idx].add(other["teacher"])
                slot_curricula[slot_idx].update(other["curricula"])

            course_days[lecture["course"]].discard(day)
            if any(
                lecture_by_id[other_id]["course"] == lecture["course"]
                and slots[other_slot_idx][0] == day
                for other_id, other_slot_idx in lecture_to_slot.items()
            ):
                course_days[lecture["course"]].add(day)

            for curriculum in lecture["curricula"]:
                periods = curriculum_day_periods[(curriculum, day)]
                periods.discard(period)
                if not periods:
                    curriculum_day_periods.pop((curriculum, day), None)

            assignments.pop(lecture_id, None)

        def slot_score(lecture: dict, slot_idx: int) -> tuple[int, int, int, int, int, float]:
            day, period = slots[slot_idx]
            prior_demand = slot_student_demand[slot_idx]
            demand_lb_before = max(0, prior_demand - total_room_capacity)
            demand_lb_after = max(0, prior_demand + lecture["students"] - total_room_capacity)
            new_day_reward = 0 if day in course_days[lecture["course"]] else -6
            repeat_day_penalty = 3 if day in course_days[lecture["course"]] else 0
            compactness_delta = 0
            for curriculum in lecture["curricula"]:
                periods = curriculum_day_periods[(curriculum, day)]
                if not periods:
                    compactness_delta += 2
                elif (period - 1 in periods) or (period + 1 in periods):
                    compactness_delta -= 2
                else:
                    compactness_delta += 2
            return (
                demand_lb_after - demand_lb_before,
                compactness_delta,
                repeat_day_penalty + new_day_reward,
                slot_load[slot_idx],
                day,
                rng.random(),
            )

        def blockers_for_slot(lecture: dict, slot_idx: int) -> list[int]:
            blockers = set()
            for other_id in slot_lectures[slot_idx]:
                other = lecture_by_id[other_id]
                if other["course"] == lecture["course"]:
                    blockers.add(other_id)
                if other["teacher"] == lecture["teacher"]:
                    blockers.add(other_id)
                if lecture["curricula"] & other["curricula"]:
                    blockers.add(other_id)
            if slot_load[slot_idx] >= room_count:
                blockers.update(slot_lectures[slot_idx])
            return sorted(blockers, key=lambda other_id: (-len(allowed_slot_indices[other_id]), other_id))

        def try_place(lecture_id: int, depth: int) -> bool:
            lecture = lecture_by_id[lecture_id]
            feasible_slots = []
            blocked_slots = []
            for slot_idx in allowed_slot_indices[lecture_id]:
                if lecture["course"] in slot_courses[slot_idx]:
                    blocked_slots.append((slot_idx, blockers_for_slot(lecture, slot_idx)))
                    continue
                if lecture["teacher"] in slot_teachers[slot_idx]:
                    blocked_slots.append((slot_idx, blockers_for_slot(lecture, slot_idx)))
                    continue
                if any(curriculum in slot_curricula[slot_idx] for curriculum in lecture["curricula"]):
                    blocked_slots.append((slot_idx, blockers_for_slot(lecture, slot_idx)))
                    continue
                if slot_load[slot_idx] >= room_count:
                    blocked_slots.append((slot_idx, blockers_for_slot(lecture, slot_idx)))
                    continue
                feasible_slots.append(slot_idx)

            if feasible_slots:
                best_slot = min(feasible_slots, key=lambda slot_idx: slot_score(lecture, slot_idx))
                assign_to_slot(lecture_id, best_slot)
                return True

            if depth <= 0:
                return False

            blocked_slots.sort(key=lambda item: (len(item[1]), slot_score(lecture, item[0])))
            for slot_idx, blockers in blocked_slots[:6]:
                for blocker_id in blockers[:3]:
                    old_slot_idx = lecture_to_slot.get(blocker_id)
                    if old_slot_idx is None:
                        continue
                    unassign_from_slot(blocker_id)
                    assign_to_slot(lecture_id, slot_idx)
                    if try_place(blocker_id, depth - 1):
                        return True
                    unassign_from_slot(lecture_id)
                    assign_to_slot(blocker_id, old_slot_idx)

            return False

        success = True
        for lecture_id in ordered_ids:
            if lecture_id in assignments:
                continue
            if not try_place(lecture_id, depth=2):
                success = False
                break

        if success:
            return assignments

    return None


def assign_rooms(lectures: list[dict], assignments: dict[int, tuple[int, int]], rooms: list[dict]) -> dict[int, str]:
    by_slot = defaultdict(list)
    for lecture in lectures:
        by_slot[assignments[lecture["id"]]].append(lecture)

    rooms_sorted = sorted(rooms, key=lambda room: int(room["capacity"]))
    room_history = defaultdict(Counter)
    lecture_room = {}

    for slot in sorted(by_slot):
        slot_lectures = sorted(by_slot[slot], key=lambda lecture: lecture["students"], reverse=True)
        available = rooms_sorted[:]
        for lecture in slot_lectures:
            best_room = None
            best_key = None
            for room in available:
                overflow = max(0, lecture["students"] - int(room["capacity"]))
                stability = 0 if room_history[lecture["course"]][room["room"]] > 0 else 1
                reuse_bonus = -room_history[lecture["course"]][room["room"]]
                key = (overflow, stability, reuse_bonus, int(room["capacity"]))
                if best_key is None or key < best_key:
                    best_key = key
                    best_room = room
            lecture_room[lecture["id"]] = best_room["room"]
            room_history[lecture["course"]][best_room["room"]] += 1
            available.remove(best_room)

    return lecture_room


def solve_slot_assignment(
    parsed: dict,
    lectures: list[dict],
    time_limit: float,
    workers: int,
    hint_assignments: dict[int, tuple[int, int]] | None = None,
) -> dict[int, tuple[int, int]] | None:
    n_days = int(parsed["meta"]["Days"])
    periods_per_day = int(parsed["meta"]["Periods_per_day"])
    room_count = len(parsed["rooms"])
    total_room_capacity = sum(int(room["capacity"]) for room in parsed["rooms"])
    slots = slot_index_map(n_days, periods_per_day)
    slot_indices_by_day = defaultdict(list)
    for slot_idx, (day, _period) in enumerate(slots):
        slot_indices_by_day[day].append(slot_idx)

    course_to_lectures, teacher_to_lectures, curriculum_to_lectures = build_conflict_maps(lectures)

    model = cp_model.CpModel()
    x = {}
    allowed_slot_indices: dict[int, list[int]] = {}

    for lecture in lectures:
        lecture_allowed_slots = []
        lecture_vars = []
        for slot_idx, (day, period) in enumerate(slots):
            if (day, period) in lecture["unavailable"]:
                continue
            var = model.NewBoolVar(f"x_{lecture['id']}_{slot_idx}")
            x[(lecture["id"], slot_idx)] = var
            lecture_allowed_slots.append(slot_idx)
            lecture_vars.append(var)
        if not lecture_vars:
            return None
        allowed_slot_indices[lecture["id"]] = lecture_allowed_slots
        model.AddExactlyOne(lecture_vars)

    for slot_idx in range(len(slots)):
        slot_vars = [x[(lecture["id"], slot_idx)] for lecture in lectures if (lecture["id"], slot_idx) in x]
        if slot_vars:
            model.Add(sum(slot_vars) <= room_count)

        for lecture_ids in course_to_lectures.values():
            vars_here = [x[(lecture_id, slot_idx)] for lecture_id in lecture_ids if (lecture_id, slot_idx) in x]
            if len(vars_here) > 1:
                model.Add(sum(vars_here) <= 1)

        for lecture_ids in teacher_to_lectures.values():
            vars_here = [x[(lecture_id, slot_idx)] for lecture_id in lecture_ids if (lecture_id, slot_idx) in x]
            if len(vars_here) > 1:
                model.Add(sum(vars_here) <= 1)

        for lecture_ids in curriculum_to_lectures.values():
            vars_here = [x[(lecture_id, slot_idx)] for lecture_id in lecture_ids if (lecture_id, slot_idx) in x]
            if len(vars_here) > 1:
                model.Add(sum(vars_here) <= 1)

    objective_terms = []

    for slot_idx in range(len(slots)):
        demand = sum(
            lecture["students"] * x[(lecture["id"], slot_idx)]
            for lecture in lectures
            if (lecture["id"], slot_idx) in x
        )
        excess = model.NewIntVar(0, total_room_capacity, f"slot_capacity_lb_{slot_idx}")
        model.Add(excess >= demand - total_room_capacity)
        objective_terms.append(excess)

    course_lookup = {course["course"]: course for course in parsed["courses"]}
    for course_id, lecture_ids in course_to_lectures.items():
        day_used = []
        for day in range(n_days):
            vars_for_day = [
                x[(lecture_id, slot_idx)]
                for lecture_id in lecture_ids
                for slot_idx in slot_indices_by_day[day]
                if (lecture_id, slot_idx) in x
            ]
            used = model.NewBoolVar(f"course_day_used_{course_id}_{day}")
            if vars_for_day:
                model.AddMaxEquality(used, vars_for_day)
            else:
                model.Add(used == 0)
            day_used.append(used)

        min_days_shortfall = model.NewIntVar(0, n_days, f"course_min_days_shortfall_{course_id}")
        model.Add(min_days_shortfall >= int(course_lookup[course_id]["min_days"]) - sum(day_used))
        objective_terms.append(5 * min_days_shortfall)

    slot_indices_by_day_period = {(day, period): slot_idx for slot_idx, (day, period) in enumerate(slots)}
    for curriculum, lecture_ids in curriculum_to_lectures.items():
        for day in range(n_days):
            occupied = []
            for period in range(periods_per_day):
                slot_idx = slot_indices_by_day_period[(day, period)]
                vars_here = [x[(lecture_id, slot_idx)] for lecture_id in lecture_ids if (lecture_id, slot_idx) in x]
                occ = model.NewBoolVar(f"curr_occ_{curriculum}_{day}_{period}")
                if vars_here:
                    model.AddMaxEquality(occ, vars_here)
                else:
                    model.Add(occ == 0)
                occupied.append(occ)

            for period, occ in enumerate(occupied):
                isolated = model.NewBoolVar(f"curr_isolated_{curriculum}_{day}_{period}")
                neighbors = []
                if period > 0:
                    neighbors.append(occupied[period - 1])
                if period + 1 < periods_per_day:
                    neighbors.append(occupied[period + 1])
                if not neighbors:
                    model.Add(isolated == occ)
                else:
                    model.Add(isolated <= occ)
                    for neighbor in neighbors:
                        model.Add(isolated + neighbor <= 1)
                    model.Add(isolated >= occ - sum(neighbors))
                objective_terms.append(2 * isolated)

    if hint_assignments:
        slot_to_index = {slot: idx for idx, slot in enumerate(slots)}
        for lecture in lectures:
            slot = hint_assignments.get(lecture["id"])
            if slot is None:
                continue
            slot_idx = slot_to_index.get(slot)
            if slot_idx is None:
                continue
            var = x.get((lecture["id"], slot_idx))
            if var is not None:
                model.AddHint(var, 1)

    model.Minimize(sum(objective_terms) if objective_terms else 0)

    solver = configure_solver(time_limit=time_limit, workers=workers)
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    assignments = {}
    for lecture in lectures:
        for slot_idx in allowed_slot_indices[lecture["id"]]:
            if solver.Value(x[(lecture["id"], slot_idx)]):
                assignments[lecture["id"]] = slots[slot_idx]
                break
    return assignments


def solve_room_assignment(
    parsed: dict,
    lectures: list[dict],
    assignments: dict[int, tuple[int, int]],
    time_limit: float,
    workers: int,
    hint_rooms: dict[int, str] | None = None,
) -> dict[int, str] | None:
    rooms = parsed["rooms"]
    room_names = [room["room"] for room in rooms]
    room_capacity = {room["room"]: int(room["capacity"]) for room in rooms}
    course_to_lectures, _teacher_to_lectures, _curriculum_to_lectures = build_conflict_maps(lectures)

    model = cp_model.CpModel()
    z = {}
    by_slot = defaultdict(list)
    for lecture in lectures:
        by_slot[assignments[lecture["id"]]].append(lecture)

    for lecture in lectures:
        vars_for_lecture = []
        for room in room_names:
            var = model.NewBoolVar(f"z_{lecture['id']}_{room}")
            z[(lecture["id"], room)] = var
            vars_for_lecture.append(var)
        model.AddExactlyOne(vars_for_lecture)

    for slot_lectures in by_slot.values():
        for room in room_names:
            model.Add(sum(z[(lecture["id"], room)] for lecture in slot_lectures) <= 1)

    objective_terms = []
    for lecture in lectures:
        for room in room_names:
            overflow = max(0, lecture["students"] - room_capacity[room])
            if overflow:
                objective_terms.append(overflow * z[(lecture["id"], room)])

    for course_id, lecture_ids in course_to_lectures.items():
        room_used = []
        for room in room_names:
            used = model.NewBoolVar(f"course_room_used_{course_id}_{room}")
            model.AddMaxEquality(used, [z[(lecture_id, room)] for lecture_id in lecture_ids])
            room_used.append(used)
        extra_rooms = model.NewIntVar(0, len(room_names) - 1, f"course_extra_rooms_{course_id}")
        model.Add(extra_rooms >= sum(room_used) - 1)
        objective_terms.append(extra_rooms)

    if hint_rooms:
        for lecture in lectures:
            room = hint_rooms.get(lecture["id"])
            if room is None:
                continue
            var = z.get((lecture["id"], room))
            if var is not None:
                model.AddHint(var, 1)

    model.Minimize(sum(objective_terms) if objective_terms else 0)

    solver = configure_solver(time_limit=time_limit, workers=workers)
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    lecture_room = {}
    for lecture in lectures:
        for room in room_names:
            if solver.Value(z[(lecture["id"], room)]):
                lecture_room[lecture["id"]] = room
                break
    return lecture_room


def compute_penalty(
    parsed: dict,
    lectures: list[dict],
    assignments: dict[int, tuple[int, int]],
    lecture_rooms: dict[int, str],
) -> int:
    room_lookup = {room["room"]: int(room["capacity"]) for room in parsed["rooms"]}

    room_capacity_penalty = 0
    course_days = defaultdict(set)
    course_rooms = defaultdict(set)
    curriculum_day_periods = defaultdict(set)

    for lecture in lectures:
        day, period = assignments[lecture["id"]]
        room = lecture_rooms[lecture["id"]]
        course_days[lecture["course"]].add(day)
        course_rooms[lecture["course"]].add(room)
        room_capacity_penalty += max(0, lecture["students"] - room_lookup[room])
        for curriculum in lecture["curricula"]:
            curriculum_day_periods[(curriculum, day)].add(period)

    min_day_penalty = 0
    room_stability_penalty = 0
    course_lookup = {course["course"]: course for course in parsed["courses"]}
    for course_id, days in course_days.items():
        min_days = int(course_lookup[course_id]["min_days"])
        min_day_penalty += 5 * max(0, min_days - len(days))
        room_stability_penalty += max(0, len(course_rooms[course_id]) - 1)

    compactness_penalty = 0
    for (curriculum, day), periods in curriculum_day_periods.items():
        for period in periods:
            if (period - 1 not in periods) and (period + 1 not in periods):
                compactness_penalty += 2

    return room_capacity_penalty + min_day_penalty + room_stability_penalty + compactness_penalty


def solve_itc_instance_monolithic(parsed: dict, lectures: list[dict], time_limit: float, workers: int) -> int:
    n_days = int(parsed["meta"]["Days"])
    periods_per_day = int(parsed["meta"]["Periods_per_day"])
    slots = slot_index_map(n_days, periods_per_day)
    rooms = parsed["rooms"]
    room_count = len(rooms)

    model = cp_model.CpModel()
    y = {}
    course_to_lectures, teacher_to_lectures, curriculum_to_lectures = build_conflict_maps(lectures)

    for lecture in lectures:
        allowed = []
        for slot_idx, (day, period) in enumerate(slots):
            if (day, period) in lecture["unavailable"]:
                continue
            for room_idx, _room in enumerate(rooms):
                var = model.NewBoolVar(f"y_{lecture['id']}_{slot_idx}_{room_idx}")
                y[(lecture["id"], slot_idx, room_idx)] = var
                allowed.append(var)
        if not allowed:
            return -1
        model.AddExactlyOne(allowed)

    for slot_idx in range(len(slots)):
        for room_idx in range(room_count):
            slot_room_vars = [
                y[(lecture["id"], slot_idx, room_idx)]
                for lecture in lectures
                if (lecture["id"], slot_idx, room_idx) in y
            ]
            if slot_room_vars:
                model.Add(sum(slot_room_vars) <= 1)

        for lecture_ids in course_to_lectures.values():
            vars_here = [
                y[(lecture_id, slot_idx, room_idx)]
                for lecture_id in lecture_ids
                for room_idx in range(room_count)
                if (lecture_id, slot_idx, room_idx) in y
            ]
            if len(vars_here) > 1:
                model.Add(sum(vars_here) <= 1)

        for lecture_ids in teacher_to_lectures.values():
            vars_here = [
                y[(lecture_id, slot_idx, room_idx)]
                for lecture_id in lecture_ids
                for room_idx in range(room_count)
                if (lecture_id, slot_idx, room_idx) in y
            ]
            if len(vars_here) > 1:
                model.Add(sum(vars_here) <= 1)

        for lecture_ids in curriculum_to_lectures.values():
            vars_here = [
                y[(lecture_id, slot_idx, room_idx)]
                for lecture_id in lecture_ids
                for room_idx in range(room_count)
                if (lecture_id, slot_idx, room_idx) in y
            ]
            if len(vars_here) > 1:
                model.Add(sum(vars_here) <= 1)

    objective_terms = []
    room_capacity = {room_idx: int(room["capacity"]) for room_idx, room in enumerate(rooms)}
    for lecture in lectures:
        for slot_idx in range(len(slots)):
            for room_idx in range(room_count):
                key = (lecture["id"], slot_idx, room_idx)
                if key not in y:
                    continue
                overflow = max(0, lecture["students"] - room_capacity[room_idx])
                if overflow:
                    objective_terms.append(overflow * y[key])

    slot_indices_by_day_period = {(day, period): slot_idx for slot_idx, (day, period) in enumerate(slots)}
    slot_indices_by_day = defaultdict(list)
    for slot_idx, (day, _period) in enumerate(slots):
        slot_indices_by_day[day].append(slot_idx)

    course_lookup = {course["course"]: course for course in parsed["courses"]}
    for course_id, lecture_ids in course_to_lectures.items():
        day_used = []
        for day in range(n_days):
            vars_for_day = [
                y[(lecture_id, slot_idx, room_idx)]
                for lecture_id in lecture_ids
                for slot_idx in slot_indices_by_day[day]
                for room_idx in range(room_count)
                if (lecture_id, slot_idx, room_idx) in y
            ]
            used = model.NewBoolVar(f"course_day_used_{course_id}_{day}")
            if vars_for_day:
                model.AddMaxEquality(used, vars_for_day)
            else:
                model.Add(used == 0)
            day_used.append(used)

        min_days_shortfall = model.NewIntVar(0, n_days, f"course_min_days_shortfall_{course_id}")
        model.Add(min_days_shortfall >= int(course_lookup[course_id]["min_days"]) - sum(day_used))
        objective_terms.append(5 * min_days_shortfall)

        room_used = []
        for room_idx in range(room_count):
            vars_for_room = [
                y[(lecture_id, slot_idx, room_idx)]
                for lecture_id in lecture_ids
                for slot_idx in range(len(slots))
                if (lecture_id, slot_idx, room_idx) in y
            ]
            used = model.NewBoolVar(f"course_room_used_{course_id}_{room_idx}")
            if vars_for_room:
                model.AddMaxEquality(used, vars_for_room)
            else:
                model.Add(used == 0)
            room_used.append(used)

        extra_rooms = model.NewIntVar(0, room_count - 1, f"course_extra_rooms_{course_id}")
        model.Add(extra_rooms >= sum(room_used) - 1)
        objective_terms.append(extra_rooms)

    for curriculum, lecture_ids in curriculum_to_lectures.items():
        for day in range(n_days):
            occupied = []
            for period in range(periods_per_day):
                slot_idx = slot_indices_by_day_period[(day, period)]
                vars_here = [
                    y[(lecture_id, slot_idx, room_idx)]
                    for lecture_id in lecture_ids
                    for room_idx in range(room_count)
                    if (lecture_id, slot_idx, room_idx) in y
                ]
                occ = model.NewBoolVar(f"curr_occ_{curriculum}_{day}_{period}")
                if vars_here:
                    model.AddMaxEquality(occ, vars_here)
                else:
                    model.Add(occ == 0)
                occupied.append(occ)

            for period, occ in enumerate(occupied):
                isolated = model.NewBoolVar(f"curr_isolated_{curriculum}_{day}_{period}")
                neighbors = []
                if period > 0:
                    neighbors.append(occupied[period - 1])
                if period + 1 < periods_per_day:
                    neighbors.append(occupied[period + 1])
                if not neighbors:
                    model.Add(isolated == occ)
                else:
                    model.Add(isolated <= occ)
                    for neighbor in neighbors:
                        model.Add(isolated + neighbor <= 1)
                    model.Add(isolated >= occ - sum(neighbors))
                objective_terms.append(2 * isolated)

    model.Minimize(sum(objective_terms) if objective_terms else 0)

    solver = configure_solver(time_limit=time_limit, workers=workers)
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return -1

    assignments = {}
    lecture_rooms = {}
    for lecture in lectures:
        for slot_idx, slot in enumerate(slots):
            found = False
            for room_idx, room in enumerate(rooms):
                key = (lecture["id"], slot_idx, room_idx)
                if key in y and solver.Value(y[key]):
                    assignments[lecture["id"]] = slot
                    lecture_rooms[lecture["id"]] = room["room"]
                    found = True
                    break
            if found:
                break

    return compute_penalty(parsed, lectures, assignments, lecture_rooms)


def solve_itc_instance(parsed: dict, time_limit: float, workers: int) -> int:
    lectures = build_lectures(parsed)
    n_slots = int(parsed["meta"]["Days"]) * int(parsed["meta"]["Periods_per_day"])
    room_count = len(parsed["rooms"])
    estimated_joint_vars = sum((n_slots - len(lecture["unavailable"])) * room_count for lecture in lectures)

    if estimated_joint_vars <= 40000:
        monolithic_value = solve_itc_instance_monolithic(parsed, lectures, time_limit=time_limit, workers=workers)
        if monolithic_value >= 0:
            return monolithic_value

    greedy_assignments = greedy_slot_assignment(parsed, lectures)

    slot_time_limit = max(1.0, time_limit * 0.7)
    room_time_limit = max(1.0, time_limit * 0.3)

    assignments = solve_slot_assignment(
        parsed,
        lectures,
        time_limit=slot_time_limit,
        workers=workers,
        hint_assignments=greedy_assignments,
    )
    if assignments is None:
        assignments = greedy_assignments
    if assignments is None:
        return -1

    greedy_rooms = assign_rooms(lectures, assignments, parsed["rooms"])
    lecture_rooms = solve_room_assignment(
        parsed,
        lectures,
        assignments,
        time_limit=room_time_limit,
        workers=workers,
        hint_rooms=greedy_rooms,
    )
    if lecture_rooms is None:
        lecture_rooms = greedy_rooms

    return compute_penalty(parsed, lectures, assignments, lecture_rooms)


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve ITC source instances and emit solution JSON.")
    parser.add_argument("--input_dir", default="data/itc/instances")
    parser.add_argument("--output_file", default="outputs/solutions/itc_solutions.json")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--time_limit", type=float, default=20.0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    files = sorted(Path(args.input_dir).glob("comp*.ctt"))
    if args.limit is not None:
        files = files[: args.limit]

    records = []
    for path in files:
        parsed = parse_itc_file(path)
        solution = solve_itc_instance(parsed, time_limit=args.time_limit, workers=args.workers)
        records.append({"source_instance": path.name, "solution": solution})
        print(f"[solve] itc [{len(records)}/{len(files)}] {path.name} solution={solution}", flush=True)

    unsolved = sum(1 for record in records if record.get("solution", -1) < 0)
    log_solution_batch("itc", selected=len(files), written=len(records), unsolved=unsolved)
    write_solutions_json(records, args.output_file)
    log_solution_output(args.output_file, records)


if __name__ == "__main__":
    main()
