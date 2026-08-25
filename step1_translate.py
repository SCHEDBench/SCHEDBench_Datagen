"""
Step 1 — Translate raw benchmark instances to natural-language JSON.

Runs domain-specific translators and writes per-domain NL JSON files
to the output directory (default: outputs/raw-translations/).

Usage:
  python step1_translate.py                    # Default sample (from config/translation_config.yaml)
  python step1_translate.py --all              # All domains, all instances (full run)
  python step1_translate.py --domain itc       # All ITC (no limit)
  python step1_translate.py --domain itc 10    # 10 ITC instances
  python step1_translate.py --domain rcpsp 'j30sm=10 j30mm=8 j60sm=20 j10mm=6'
  python step1_translate.py --domain inrc 'sprint=10 medium=20'

Domains:
  itc     — ITC 2007 curriculum-based course timetabling (.ctt files)
  jssp    — Job Shop Scheduling Problem (.json instances)
  rcpsp   — RCPSP singlemode (.sm) and multimode (.mm) instances
  inrc    — INRC-I nurse rostering competition (.txt files)
  nsplib  — NSPLib nurse scheduling library (.nsp / .gen files)
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import yaml
from pathlib import Path

from utils.pipeline import (
    INRC_HORIZONS,
    RCPSP_MULTI_JSIZES,
    RCPSP_SINGLE_JSIZES,
    parse_limit_string,
    parse_rcpsp_limits,
)


# =============================================================================
# CONFIG LOADING
# =============================================================================

def load_runtime_config():
    config_path = Path("config/translation_config.yaml")
    if not config_path.exists():
        return {}
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    return config if isinstance(config, dict) else {}


RUNTIME_CONFIG = load_runtime_config()
DEFAULTS = RUNTIME_CONFIG.get("defaults", {}) if isinstance(RUNTIME_CONFIG.get("defaults"), dict) else {}
USE_BKS_MODE = bool(RUNTIME_CONFIG.get("use_bks_mode", False))
USE_SHUFFLE_CONSTRAINTS = bool(RUNTIME_CONFIG.get("shuffle", False))
MISSING_BKS_FILE = Path(RUNTIME_CONFIG.get("missing_bks_file", "config/missing_bks.json"))


def load_missing_bks_config(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else {}


MISSING_BKS = load_missing_bks_config(MISSING_BKS_FILE)
SKIP_LOG_ROWS = []


def run(cmd: list, label: str):
    print(f"[step1] {label}", flush=True)
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print(f"[step1] ERROR {label} exited with code {result.returncode}")
        sys.exit(result.returncode)


def count_instances(output_path: str) -> int:
    """Count instances in a translated JSON file."""
    try:
        with open(output_path) as f:
            data = json.load(f)
        if isinstance(data, dict) and "instances" in data:
            return len(data["instances"])
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    return 0


def safe_symlink_or_copy(src: Path, dst: Path) -> None:
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def translator_script(*path_parts: str) -> str:
    return str(Path("src/domains").joinpath(*path_parts, "translate.py"))


def select_files_with_exclusions(all_files: list[Path], excluded_names: set[str], limit: int | None):
    kept = []
    excluded = []
    for path in all_files:
        if path.name in excluded_names:
            excluded.append(path)
            continue
        kept.append(path)
    if limit is not None:
        kept = kept[:limit]
    return kept, excluded


def stage_selected_files(selected_files: list[Path], relative_dir: str | None = None) -> tempfile.TemporaryDirectory:
    tmpdir = tempfile.TemporaryDirectory()
    staged = Path(tmpdir.name)
    if relative_dir:
        staged = staged / relative_dir
        staged.mkdir(parents=True, exist_ok=True)
    for src in selected_files:
        safe_symlink_or_copy(src, staged / src.name)
    return tmpdir


def get_missing_bks_names(*path_parts: str) -> set[str]:
    cursor = MISSING_BKS
    for part in path_parts:
        if not isinstance(cursor, dict) or part not in cursor:
            return set()
        cursor = cursor[part]
    if not isinstance(cursor, list):
        return set()
    return {str(value) for value in cursor}


def log_missing_bks_skip(domain_scope: str, found: int, excluded: int, selected: int, requested_limit: int | None):
    row = {
        "domain_scope": domain_scope,
        "found": found,
        "excluded_missing_bks": excluded,
        "selected": selected,
        "requested_limit": requested_limit,
    }
    SKIP_LOG_ROWS.append(row)
    print(
        f"[step1][missing-bks] {domain_scope}: "
        f"found={found}, excluded_missing_bks={excluded}, selected={selected}, requested_limit={requested_limit}",
        flush=True,
    )


def finalize_skip_log(output_dir: str) -> None:
    logs_dir = Path(output_dir).parent / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    path = logs_dir / "step1_missing_bks_skips.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "use_bks_mode": USE_BKS_MODE,
                "missing_bks_file": str(MISSING_BKS_FILE),
                "rows": SKIP_LOG_ROWS,
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )
    print(f"[step1] Missing-BKS skip log written to {path}", flush=True)

def translate_itc(
    output_dir: str,
    limit: int = None,
    permute_constraints: bool = False,
) -> int:
    script = translator_script("itc")
    label = "ITC 2007 translation"
    output_file = f"{output_dir}/itc_translated.json"
    input_dir = Path("data/itc/instances")
    files = sorted(input_dir.glob("comp*.ctt"))
    if USE_BKS_MODE:
        excluded_names = get_missing_bks_names("itc")
        selected, excluded = select_files_with_exclusions(files, excluded_names, limit)
        log_missing_bks_skip("itc", len(files), len(excluded), len(selected), limit)
        with stage_selected_files(selected) as staged_dir:
            cmd = [sys.executable, script, "--input_dir", staged_dir, "--output_file", output_file]
            run(cmd, label)
            return count_instances(output_file)

    cmd = [sys.executable, script, "--output_file", output_file]
    if limit is not None:
        cmd.extend(["--limit", str(limit)])
    run(cmd, label)
    return count_instances(output_file)


def translate_jssp(
    output_dir: str,
    limit: int = None,
    permute_constraints: bool = False,
) -> int:
    script = translator_script("jssp")
    label = "JSPLib translation"
    output_file = f"{output_dir}/jssp_translated.json"
    input_dir = Path("data/jssp/instances")
    files = sorted(input_dir.glob("*.json"))
    if USE_BKS_MODE:
        excluded_names = get_missing_bks_names("jssp")
        selected, excluded = select_files_with_exclusions(files, excluded_names, limit)
        log_missing_bks_skip("jssp", len(files), len(excluded), len(selected), limit)
        with stage_selected_files(selected) as staged_dir:
            cmd = [sys.executable, script, "--input_dir", staged_dir, "--output_file", output_file]
            run(cmd, label)
            return count_instances(output_file)

    cmd = [sys.executable, script, "--output_file", output_file]
    if limit is not None:
        cmd.extend(["--limit", str(limit)])
    run(cmd, label)
    return count_instances(output_file)


def translate_rcpsp(
    output_dir: str,
    limits_single: dict = None,
    limits_multi: dict = None,
    permute_constraints: bool = False,
) -> int:
    if limits_single is None:
        limits_single = {}
    if limits_multi is None:
        limits_multi = {}
    restrict_single = bool(limits_single)
    restrict_multi = bool(limits_multi)
    total = 0

    for jsize in RCPSP_SINGLE_JSIZES:
        if restrict_single and jsize not in limits_single:
            continue
        jsize_limit = limits_single.get(jsize)
        output_file = f"{output_dir}/rcpsp_single_{jsize}_translated.json"
        single_script = translator_script("rcpsp", "singlemode")
        if USE_BKS_MODE:
            input_dir = Path("data/psplib/instances/singlemode") / jsize
            files = sorted(input_dir.glob("*.sm"))
            excluded_names = get_missing_bks_names("rcpsp", "singlemode", jsize)
            selected, excluded = select_files_with_exclusions(files, excluded_names, jsize_limit)
            log_missing_bks_skip(f"rcpsp.singlemode.{jsize}", len(files), len(excluded), len(selected), jsize_limit)
            with stage_selected_files(selected, relative_dir=jsize) as staged_dir:
                cmd = [sys.executable, single_script, "--jsize", jsize, "--input_dir", staged_dir, "--output_file", output_file]
                run(cmd, f"RCPSP singlemode {jsize} translation")
        else:
            cmd = [sys.executable, single_script,
                   "--jsize", jsize,
                   "--output_file", output_file]
            if jsize_limit is not None:
                cmd.extend(["--limit", str(jsize_limit)])
            run(cmd, f"RCPSP singlemode {jsize} translation")
        total += count_instances(output_file)

    for jsize in RCPSP_MULTI_JSIZES:
        if restrict_multi and jsize not in limits_multi:
            continue
        jsize_limit = limits_multi.get(jsize)
        output_file = f"{output_dir}/rcpsp_multi_{jsize}_translated.json"
        multi_script = translator_script("rcpsp", "multimode")
        if USE_BKS_MODE:
            input_dir = Path("data/psplib/instances/multimode") / jsize
            files = sorted(input_dir.glob("*.mm"))
            excluded_names = get_missing_bks_names("rcpsp", "multimode", jsize)
            selected, excluded = select_files_with_exclusions(files, excluded_names, jsize_limit)
            log_missing_bks_skip(f"rcpsp.multimode.{jsize}", len(files), len(excluded), len(selected), jsize_limit)
            with stage_selected_files(selected, relative_dir=jsize) as staged_dir:
                cmd = [sys.executable, multi_script, "--jsize", jsize, "--input_dir", staged_dir, "--output_file", output_file]
                run(cmd, f"RCPSP multimode {jsize} translation")
        else:
            cmd = [sys.executable, multi_script,
                   "--jsize", jsize,
                   "--output_file", output_file]
            if jsize_limit is not None:
                cmd.extend(["--limit", str(jsize_limit)])
            run(cmd, f"RCPSP multimode {jsize} translation")
        total += count_instances(output_file)

    return total


def translate_inrc(
    output_dir: str,
    limits_inrc: dict = None,
    permute_constraints: bool = False,
) -> int:
    if limits_inrc is None:
        limits_inrc = {}
    restrict_horizons = bool(limits_inrc)
    total = 0

    for horizon in INRC_HORIZONS:
        if restrict_horizons and horizon not in limits_inrc:
            continue
        horizon_limit = limits_inrc.get(horizon)
        output_file = f"{output_dir}/inrc_{horizon}_translated.json"
        script = translator_script("inrc")
        if USE_BKS_MODE:
            input_dir = Path(f"data/inrc-1/instances/{horizon}")
            files = sorted(input_dir.rglob("*.txt"))
            excluded_names = get_missing_bks_names("inrc", horizon)
            selected, excluded = select_files_with_exclusions(files, excluded_names, horizon_limit)
            log_missing_bks_skip(f"inrc.{horizon}", len(files), len(excluded), len(selected), horizon_limit)
            with stage_selected_files(selected) as staged_dir:
                cmd = [sys.executable, script, "--horizon", horizon, "--input_dir", staged_dir, "--output_file", output_file]
                run(cmd, f"INRC {horizon} translation")
        else:
            cmd = [sys.executable, script,
                   "--horizon", horizon,
                   "--output_file", output_file]
            if horizon_limit is not None:
                cmd.extend(["--limit", str(horizon_limit)])
            run(cmd, f"INRC {horizon} translation")
        total += count_instances(output_file)

    return total


def translate_nsplib(
    output_dir: str,
    limit: int = None,
    permute_constraints: bool = False,
) -> int:
    script = translator_script("nsplib")
    label = "NSPLib translation"
    output_file = f"{output_dir}/n25_instances.json"

    if USE_BKS_MODE:
        excluded_names = get_missing_bks_names("nsplib", "n25")
        if excluded_names:
            print(
                "[step1][missing-bks] nsplib.n25 exclusions are defined but not pre-filtered in step1 "
                "(NSPLib expands nsp x case pairs at render time).",
                flush=True,
            )
        log_missing_bks_skip("nsplib.n25", found=0, excluded=len(excluded_names), selected=0, requested_limit=limit)

    cmd = [sys.executable, script, "--output_dir", output_dir]
    if limit is not None:
        cmd.extend(["--limit", str(limit)])
    run(cmd, label)
    return count_instances(output_file)


DOMAIN_FUNCTIONS = {
    "itc":    translate_itc,
    "jssp":   translate_jssp,
    "rcpsp":  translate_rcpsp,
    "inrc":   translate_inrc,
    "nsplib": translate_nsplib,
}


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Step 1: Translate benchmark instances to natural-language JSON.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick test run (uses defaults from config/translation_config.yaml)
  python step1_translate.py

  # Full production run (all domains, all instances)
  python step1_translate.py --all

  # Translate specific domain (no limit)
  python step1_translate.py --domain itc

  # Translate specific domain with custom limit
  python step1_translate.py --domain itc 10

  # Multiple domains with individual limits
  python step1_translate.py --domain itc 5 --domain jssp 100

  # RCPSP granular selection (by j-size)
  python step1_translate.py --domain rcpsp 'j30sm=10 j30mm=8 j60sm=20 j10mm=6'

  # INRC granular selection (by planning horizon)
  python step1_translate.py --domain inrc 'sprint=10 medium=20'

  # Check defaults in config/translation_config.yaml
  cat config/translation_config.yaml
        """
    )
    parser.add_argument(
        "--domain",
        action='append',
        nargs='+',
        default=None,
        help="Domain to translate. Simple domains may take an optional integer limit; RCPSP/INRC may take granular key=value specs. Can be used multiple times.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Translate all domains with all instances (full run). Overrides config defaults.",
    )
    parser.add_argument(
        "--output_dir",
        default="outputs/raw-translations",
        help="Directory to write translated JSON files (default: outputs/raw-translations).",
    )
    args = parser.parse_args()
    effective_shuffle_constraints = USE_SHUFFLE_CONSTRAINTS

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Parse --domain arguments and apply defaults/--all logic.
    domain_limits = {}
    rcpsp_spec = {}
    inrc_spec = {}

    if args.all:
        # --all: Run all domains with no limits (full run)
        domains = list(DOMAIN_FUNCTIONS.keys())
        domain_limits = {d: None for d in domains}
    elif args.domain is None or len(args.domain) == 0:
        # No args: Use config defaults for quick testing
        domains = list(DOMAIN_FUNCTIONS.keys())
        domain_limits = {}

        # Load limits from config
        for domain in domains:
            if domain == "itc" and "itc" in DEFAULTS:
                domain_limits["itc"] = DEFAULTS["itc"].get("limit")
            elif domain == "jssp" and "jssp" in DEFAULTS:
                domain_limits["jssp"] = DEFAULTS["jssp"].get("limit")
            elif domain == "rcpsp" and "rcpsp" in DEFAULTS:
                # RCPSP defaults are handled specially below
                domain_limits["rcpsp"] = None
                rcpsp_defaults = DEFAULTS["rcpsp"]
                if "singlemode" in rcpsp_defaults:
                    for jsize in RCPSP_SINGLE_JSIZES:
                        if jsize in rcpsp_defaults["singlemode"]:
                            rcpsp_spec[f"{jsize}sm"] = rcpsp_defaults["singlemode"][jsize]
                if "multimode" in rcpsp_defaults:
                    for jsize in RCPSP_MULTI_JSIZES:
                        if jsize in rcpsp_defaults["multimode"]:
                            rcpsp_spec[f"{jsize}mm"] = rcpsp_defaults["multimode"][jsize]
            elif domain == "inrc" and "inrc" in DEFAULTS:
                domain_limits["inrc"] = None
                for horizon in INRC_HORIZONS:
                    if horizon in DEFAULTS["inrc"]:
                        inrc_spec[horizon] = DEFAULTS["inrc"][horizon]
            elif domain == "nsplib" and "nsplib" in DEFAULTS:
                domain_limits["nsplib"] = DEFAULTS["nsplib"].get("n25")
            else:
                domain_limits[domain] = None
    else:
        domains = []
        for domain_spec in args.domain:
            domain_name = domain_spec[0]
            extra_tokens = domain_spec[1:]

            if domain_name not in DOMAIN_FUNCTIONS:
                print(f"Error: Unknown domain '{domain_name}'")
                return

            if domain_name == "rcpsp":
                if extra_tokens:
                    parsed_spec = parse_limit_string(" ".join(extra_tokens))
                    if not parsed_spec:
                        print("Error: RCPSP domain spec must be a space-separated key=value string, e.g. --domain rcpsp 'j30sm=10 j30mm=8 j60sm=20 j10mm=6'")
                        return
                    try:
                        parse_rcpsp_limits(parsed_spec)
                    except ValueError as exc:
                        print(f"Error: {exc}")
                        return
                    rcpsp_spec.update(parsed_spec)
                domain_limits[domain_name] = None
            elif domain_name == "inrc":
                if extra_tokens:
                    parsed_spec = parse_limit_string(" ".join(extra_tokens))
                    if not parsed_spec:
                        print("Error: INRC domain spec must be a space-separated key=value string, e.g. --domain inrc 'sprint=10 medium=20'")
                        return
                    inrc_spec.update(parsed_spec)
                domain_limits[domain_name] = None
            else:
                if len(extra_tokens) > 1 or (len(extra_tokens) == 1 and not extra_tokens[0].isdigit()):
                    print(f"Error: Domain '{domain_name}' accepts at most one integer limit, e.g. --domain {domain_name} 10")
                    return
                limit = int(extra_tokens[0]) if extra_tokens else None
                domain_limits[domain_name] = limit
            domains.append(domain_name)

    # Remove duplicates while preserving order
    seen = set()
    domains = [d for d in domains if not (d in seen or seen.add(d))]

    # Build RCPSP per-subjob limits from --domain rcpsp '<key=value ...>'.
    limits_single, limits_multi = parse_rcpsp_limits(dict(rcpsp_spec))

    # Build INRC per-horizon limits from --domain inrc '<key=value ...>'.
    limits_inrc = dict(inrc_spec)

    # Print summary
    print("=== Step 1: Translation ===")
    print(f"Domains: {', '.join(domains)}")
    print(f"Output:  {args.output_dir}")
    if args.all:
        print("Mode:    Full run (--all)")
    elif args.domain is None or len(args.domain) == 0:
        print("Mode:    Default sample (from config/translation_config.yaml)")
    for d in domains:
        lim = domain_limits.get(d)
        if d == "rcpsp" and (limits_single or limits_multi):
            print(f"  rcpsp single: {limits_single}")
            print(f"  rcpsp multi:  {limits_multi}")
        elif d == "inrc" and limits_inrc:
            print(f"  inrc: {limits_inrc}")
        elif lim is not None:
            print(f"  {d}: {lim}")
    print(f"Use BKS mode for translation filtering: {USE_BKS_MODE}")
    print(f"Shuffle constraints: {effective_shuffle_constraints}")
    if USE_BKS_MODE:
        print(f"Missing-BKS list: {MISSING_BKS_FILE}")

    # Execute
    total_instances = 0
    for domain in domains:
        if domain == "itc":
            count = translate_itc(
                args.output_dir,
                limit=domain_limits.get("itc"),
                permute_constraints=effective_shuffle_constraints,
            )
            total_instances += count
        elif domain == "jssp":
            count = translate_jssp(
                args.output_dir,
                limit=domain_limits.get("jssp"),
                permute_constraints=effective_shuffle_constraints,
            )
            total_instances += count
        elif domain == "rcpsp":
            count = translate_rcpsp(
                args.output_dir,
                limits_single=limits_single,
                limits_multi=limits_multi,
                permute_constraints=effective_shuffle_constraints,
            )
            total_instances += count
        elif domain == "inrc":
            count = translate_inrc(
                args.output_dir,
                limits_inrc=limits_inrc,
                permute_constraints=effective_shuffle_constraints,
            )
            total_instances += count
        elif domain == "nsplib":
            count = translate_nsplib(
                args.output_dir,
                limit=domain_limits.get("nsplib"),
                permute_constraints=effective_shuffle_constraints,
            )
            total_instances += count

    print(f"\n=== Step 1 complete: {total_instances} total instances translated ===\n")
    if USE_BKS_MODE:
        finalize_skip_log(args.output_dir)


if __name__ == "__main__":
    main()
