from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.solutions_common import log_solution_batch, log_solution_output, write_solutions_json
from src.domains.rcpsp.multimode.translate import natural_key


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def strip_html_tags(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</p\s*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</tr\s*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</td\s*>", "\t", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    return text


def normalize_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def source_filename(jsize: str, par: int, inst: int) -> str:
    return f"{jsize}{par}_{inst}.mm"


def parse_mm_html(path: Path, jsize: str) -> dict[str, int]:
    lookup: dict[str, int] = {}
    row_re = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\d+)\b")
    text = strip_html_tags(read_text(path))
    for raw_line in text.splitlines():
        line = normalize_line(raw_line)
        match = row_re.match(line)
        if match:
            par, inst, solution = map(int, match.groups())
            lookup[source_filename(jsize, par, inst)] = solution
    return lookup


def load_bks_lookup(bks_root: Path, jsize: str) -> dict[str, int]:
    if jsize == "j10":
        return parse_mm_html(bks_root / "multimode" / "j10opt.mm.html", jsize)
    if jsize == "j20":
        return parse_mm_html(bks_root / "multimode" / "j20opt.mm.html", jsize)
    if jsize == "j30":
        return parse_mm_html(bks_root / "multimode" / "j30hrs.mm.html", jsize)
    raise ValueError(f"Unsupported multimode RCPSP jsize: {jsize}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract RCPSP multimode solutions from canonical BKS files.")
    parser.add_argument("--bks_root", default="data/psplib/bks")
    parser.add_argument("--input_root", default="data/psplib/instances/multimode")
    parser.add_argument("--output_file", default="outputs/solutions/rcpsp_multi_solutions.json")
    parser.add_argument("--jsizes", nargs="*", default=["j10", "j20", "j30"])
    args = parser.parse_args()

    bks_root = Path(args.bks_root)
    input_root = Path(args.input_root)
    records = []
    for jsize in args.jsizes:
        lookup = load_bks_lookup(bks_root, jsize)
        files = sorted((input_root / jsize).glob("*.mm"), key=lambda p: natural_key(p.name))
        jsize_records = 0
        for path in files:
            solution = lookup.get(path.name)
            if solution is None:
                continue
            records.append({"source_instance": path.name, "solution": solution})
            jsize_records += 1
        log_solution_batch(f"rcpsp.multimode.{jsize}", selected=len(files), written=jsize_records)

    write_solutions_json(records, args.output_file)
    log_solution_output(args.output_file, records)


if __name__ == "__main__":
    main()
