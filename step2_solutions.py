"""
Step 2 — Generate solutions for exactly the instances translated in Step 1.

Source of truth:
  outputs/raw-translations/*.json

Output:
  outputs/solutions/*.json
  outputs/bks/*.json

CLI:
  python step2_solutions.py --solve
  python step2_solutions.py --bks
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from src.domains.inrc.translate import collect_txt_files
from src.domains.nsplib.translate import extract_number
from utils.pipeline import INRC_HORIZONS, RCPSP_MULTI_JSIZES, RCPSP_SINGLE_JSIZES


RAW_TRANSLATIONS_DIR = Path("outputs/raw-translations")
SOLUTIONS_DIR = Path("outputs/solutions")
BKS_DIR = Path("outputs/bks")


def run(cmd: list[str], label: str) -> None:
    print(f"[step2] {label}", flush=True)
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print(f"[step2] ERROR {label} exited with code {result.returncode}", flush=True)
        raise SystemExit(result.returncode)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def load_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    data = load_json(path)
    return data if isinstance(data, list) else []


def load_raw_targets(raw_dir: Path) -> dict:
    targets = {
        "itc": set(),
        "jssp": set(),
        "inrc": {h: set() for h in INRC_HORIZONS},
        "rcpsp_single": {j: set() for j in RCPSP_SINGLE_JSIZES},
        "rcpsp_multi": {j: set() for j in RCPSP_MULTI_JSIZES},
        "nsplib_n25": set(),
    }

    for json_file in sorted(raw_dir.glob("*.json")):
        payload = load_json(json_file)
        if not isinstance(payload, dict) or not isinstance(payload.get("instances"), list):
            continue

        source_values = {
            str(record.get("source_instance"))
            for record in payload["instances"]
            if isinstance(record, dict) and record.get("source_instance") not in (None, "")
        }
        name = json_file.name.lower()

        if name == "itc_translated.json":
            targets["itc"].update(source_values)
        elif name == "jssp_translated.json":
            targets["jssp"].update(source_values)
        elif (m := re.fullmatch(r"inrc_(sprint|medium|long)_translated\.json", name)):
            targets["inrc"][m.group(1)].update(source_values)
        elif (m := re.fullmatch(r"rcpsp_single_(j30|j60|j90|j120)_translated\.json", name)):
            targets["rcpsp_single"][m.group(1)].update(source_values)
        elif (m := re.fullmatch(r"rcpsp_multi_(j10|j20|j30)_translated\.json", name)):
            targets["rcpsp_multi"][m.group(1)].update(source_values)
        elif re.fullmatch(r"n25_instances\.json", name):
            targets["nsplib_n25"].update(source_values)

    return targets


def filter_solution_records(output_path: Path, allowed_sources: set[str], label: str) -> None:
    records = load_records(output_path)
    kept = [row for row in records if row.get("source_instance") in allowed_sources]
    seen = {row.get("source_instance") for row in kept}
    missing = sorted(allowed_sources - seen)
    write_json(output_path, kept)
    print(
        f"[step2] {label}: input={len(records)}, allowed={len(allowed_sources)}, kept={len(kept)}, missing={len(missing)}",
        flush=True,
    )
    if missing:
        print(f"[step2] {label}: missing preview: {', '.join(missing[:10])}", flush=True)


def unique_name_index(paths: list[Path], label: str) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in paths:
        name = path.name
        if name in index and index[name] != path:
            raise ValueError(f"Duplicate file name in {label}: {name}")
        index[name] = path
    return index


def stage_named_files(names: set[str], index: dict[str, Path], dest_dir: Path, label: str) -> None:
    missing = sorted(name for name in names if name not in index)
    if missing:
        preview = ", ".join(missing[:10])
        raise FileNotFoundError(f"{label}: {len(missing)} target file(s) not found on disk. Preview: {preview}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    for name in sorted(names):
        shutil.copy2(index[name], dest_dir / name)


def generate_itc(allowed: set[str], use_bks: bool) -> None:
    if not allowed:
        return
    script = "src/domains/itc/bks.py" if use_bks else "src/domains/itc/solve_instances.py"
    label = "ITC solution extraction" if use_bks else "ITC solution generation"
    out = (BKS_DIR if use_bks else SOLUTIONS_DIR) / "itc_solutions.json"

    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / "itc"
        source_files = sorted(Path("data/itc/instances").glob("comp*.ctt"))
        index = unique_name_index(source_files, "ITC source instances")
        stage_named_files(allowed, index, staged, "ITC")
        run([sys.executable, script, "--input_dir", str(staged), "--output_file", str(out)], label)

    filter_solution_records(out, allowed, "itc solution filter")


def generate_jssp(allowed: set[str], use_bks: bool) -> None:
    if not allowed:
        return
    script = "src/domains/jssp/bks.py" if use_bks else "src/domains/jssp/solve_instances.py"
    label = "JSPLib solution extraction" if use_bks else "JSPLib solution generation"
    out = (BKS_DIR if use_bks else SOLUTIONS_DIR) / "jssp_solutions.json"

    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / "jssp"
        source_files = sorted(Path("data/jssp/instances").glob("*.json"))
        index = unique_name_index(source_files, "JSPLib source instances")
        # JSPLib source_instance in outputs is usually stem-like (e.g., ft06) for BKS rows.
        # For staged input selection we match by filename stem when needed.
        names_to_stage = set()
        for source in allowed:
            source = str(source)
            if source in index:
                names_to_stage.add(source)
            else:
                fname = f"{source}.json"
                if fname in index:
                    names_to_stage.add(fname)
        stage_named_files(names_to_stage, index, staged, "JSPLib")
        run([sys.executable, script, "--input_dir", str(staged), "--output_file", str(out)], label)

    filter_solution_records(out, allowed, "jssp solution filter")


def generate_inrc(allowed_by_horizon: dict[str, set[str]], use_bks: bool) -> None:
    if not any(allowed_by_horizon[h] for h in INRC_HORIZONS):
        return
    script = "src/domains/inrc/bks.py" if use_bks else "src/domains/inrc/solve_instances.py"
    action = "solution extraction" if use_bks else "solution generation"
    out = (BKS_DIR if use_bks else SOLUTIONS_DIR) / "inrc_solutions.json"

    with tempfile.TemporaryDirectory() as tmp:
        staged_root = Path(tmp) / "inrc_root"
        active_horizons = []
        for horizon in INRC_HORIZONS:
            allowed = allowed_by_horizon[horizon]
            if not allowed:
                continue
            active_horizons.append(horizon)
            staged_dir = staged_root / horizon
            source_paths = [Path(p) for p in collect_txt_files(f"data/inrc-1/instances/{horizon}", recursive=True)]
            index = unique_name_index(source_paths, f"INRC {horizon} source instances")
            stage_named_files(allowed, index, staged_dir, f"INRC {horizon}")

        run(
            [
                sys.executable,
                script,
                "--root_dir",
                str(staged_root),
                "--horizons",
                *active_horizons,
                "--output_file",
                str(out),
            ],
            f"INRC {action}",
        )

    allowed_union = set().union(*(allowed_by_horizon[h] for h in INRC_HORIZONS))
    filter_solution_records(out, allowed_union, "inrc solution filter")


def generate_rcpsp(mode: str, allowed_by_jsize: dict[str, set[str]], use_bks: bool) -> None:
    if not any(allowed_by_jsize[jsize] for jsize in allowed_by_jsize):
        return

    if mode == "single":
        jsizes = RCPSP_SINGLE_JSIZES
        ext = ".sm"
        input_root = Path("data/psplib/instances/singlemode")
        script = "src/domains/rcpsp/singlemode/bks.py" if use_bks else "src/domains/rcpsp/singlemode/solve_instances.py"
        out = (BKS_DIR if use_bks else SOLUTIONS_DIR) / "rcpsp_single_solutions.json"
        label = "RCPSP singlemode solution extraction" if use_bks else "RCPSP singlemode solution generation"
    else:
        jsizes = RCPSP_MULTI_JSIZES
        ext = ".mm"
        input_root = Path("data/psplib/instances/multimode")
        script = "src/domains/rcpsp/multimode/bks.py" if use_bks else "src/domains/rcpsp/multimode/solve_instances.py"
        out = (BKS_DIR if use_bks else SOLUTIONS_DIR) / "rcpsp_multi_solutions.json"
        label = "RCPSP multimode solution extraction" if use_bks else "RCPSP multimode solution generation"

    with tempfile.TemporaryDirectory() as tmp:
        staged_root = Path(tmp) / "rcpsp_root"
        active_jsizes = []
        for jsize in jsizes:
            allowed = allowed_by_jsize[jsize]
            if not allowed:
                continue
            active_jsizes.append(jsize)
            staged_dir = staged_root / jsize
            source_files = sorted((input_root / jsize).glob(f"*{ext}"))
            index = unique_name_index(source_files, f"RCPSP {mode} {jsize} source instances")
            stage_named_files(allowed, index, staged_dir, f"RCPSP {mode} {jsize}")

        run(
            [
                sys.executable,
                script,
                "--input_root",
                str(staged_root),
                "--jsizes",
                *active_jsizes,
                "--output_file",
                str(out),
            ],
            label,
        )

    allowed_union = set().union(*(allowed_by_jsize[jsize] for jsize in jsizes))
    filter_solution_records(out, allowed_union, f"rcpsp {mode} solution filter")


def generate_nsplib(allowed: set[str], use_bks: bool) -> None:
    if not allowed:
        return
    script = "src/domains/nsplib/bks.py" if use_bks else "src/domains/nsplib/solve_instances.py"
    label = "NSPLib solution extraction" if use_bks else "NSPLib solution generation"
    out = (BKS_DIR if use_bks else SOLUTIONS_DIR) / "nsplib_solutions.json"

    target_pairs = set()
    for source in allowed:
        m = re.fullmatch(r"n25_(\d+)_case(\d+)", str(source).lower())
        if m:
            target_pairs.add((int(m.group(1)), int(m.group(2))))
    if not target_pairs:
        write_json(out, [])
        print("[step2] nsplib solution filter: input=0, allowed=0, kept=0, missing=0", flush=True)
        return

    target_nsp_ids = {inst for inst, _ in target_pairs}
    target_case_ids = {case for _, case in target_pairs}

    with tempfile.TemporaryDirectory() as tmp:
        staged_root = Path(tmp) / "nsplib_root"
        staged_cases = Path(tmp) / "cases"
        staged_group = staged_root / "N25"
        staged_group.mkdir(parents=True, exist_ok=True)
        staged_cases.mkdir(parents=True, exist_ok=True)

        nsp_files = sorted(Path("data/nsplib/instances/N25").glob("*.nsp"), key=lambda p: extract_number(p.name))
        nsp_index = {extract_number(p.name): p for p in nsp_files}
        missing_nsp = sorted(target_nsp_ids - set(nsp_index.keys()))
        if missing_nsp:
            preview = ", ".join(str(v) for v in missing_nsp[:10])
            raise FileNotFoundError(f"NSPLib: missing target nsp file id(s): {preview}")
        for inst_id in sorted(target_nsp_ids):
            src = nsp_index[inst_id]
            shutil.copy2(src, staged_group / src.name)

        case_files = sorted(Path("data/nsplib/instances/cases").glob("*.gen"), key=lambda p: extract_number(p.name))
        case_index = {extract_number(p.name): p for p in case_files}
        missing_case = sorted(target_case_ids - set(case_index.keys()))
        if missing_case:
            preview = ", ".join(str(v) for v in missing_case[:10])
            raise FileNotFoundError(f"NSPLib: missing target case file id(s): {preview}")
        for case_id in sorted(target_case_ids):
            src = case_index[case_id]
            shutil.copy2(src, staged_cases / src.name)

        run(
            [
                sys.executable,
                script,
                "--root_dir",
                str(staged_root),
                "--cases_dir",
                str(staged_cases),
                "--groups",
                "N25",
                "--output_file",
                str(out),
            ],
            label,
        )

    filter_solution_records(out, allowed, "nsplib solution filter")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: Generate solutions for exactly Step-1 translated instances.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--solve", action="store_true", help="Run local solving and write verified solutions to outputs/solutions.")
    mode.add_argument("--bks", action="store_true", help="Use canonical BKS extraction and write outputs to outputs/bks.")
    args = parser.parse_args()

    if not RAW_TRANSLATIONS_DIR.exists() or not RAW_TRANSLATIONS_DIR.is_dir():
        print("[step2] ERROR: outputs/raw-translations is missing. Run step1_translate.py first.", flush=True)
        raise SystemExit(1)
    if not any(RAW_TRANSLATIONS_DIR.glob("*.json")):
        print("[step2] ERROR: outputs/raw-translations is empty. Run step1_translate.py first.", flush=True)
        raise SystemExit(1)

    targets = load_raw_targets(RAW_TRANSLATIONS_DIR)
    total_targets = (
        len(targets["itc"])
        + len(targets["jssp"])
        + len(targets["nsplib_n25"])
        + sum(len(targets["inrc"][h]) for h in INRC_HORIZONS)
        + sum(len(targets["rcpsp_single"][j]) for j in RCPSP_SINGLE_JSIZES)
        + sum(len(targets["rcpsp_multi"][j]) for j in RCPSP_MULTI_JSIZES)
    )
    if total_targets == 0:
        print("[step2] ERROR: no source_instance targets found in outputs/raw-translations. Re-run step1_translate.py.", flush=True)
        raise SystemExit(1)

    use_bks = args.bks
    output_dir = BKS_DIR if use_bks else SOLUTIONS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    print("=== Step 2: Solution Generation ===")
    print("Domains: auto from outputs/raw-translations")
    print(f"Output:  {output_dir}")
    print(f"Mode:    {'bks extraction' if use_bks else 'local solve'}")
    print(f"Targets: total={total_targets}")

    generate_itc(targets["itc"], use_bks)
    generate_jssp(targets["jssp"], use_bks)
    generate_inrc(targets["inrc"], use_bks)
    generate_rcpsp("single", targets["rcpsp_single"], use_bks)
    generate_rcpsp("multi", targets["rcpsp_multi"], use_bks)
    generate_nsplib(targets["nsplib_n25"], use_bks)

    print("\n=== Step 2 complete ===")


if __name__ == "__main__":
    main()
