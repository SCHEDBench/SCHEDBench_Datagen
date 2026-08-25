"""Subsample compiled dataset variants with stable, nested selection.

Standalone — does not touch step1/step3 outputs. Reads one or more compiled
files (e.g. compiled_v1_*.json, compiled_v2_*.json, ...), picks a set of
source_instances by domain, and writes a filtered copy of each input alongside
the original with a user-controlled suffix.

Selection is **deterministic and nested**: each source_instance is ranked by a
stable MD5 hash, and "take first K" produces strictly nested subsets. The same
problems are picked across every variant you pass in, so cross-variant
comparisons stay aligned.

Each domain's count can be specified independently. Examples:
  --size 0.3                          # take 30% of every domain
  --size 0.3 --domain itc=all         # 30% of others, all 21 ITC
  --size 0.3 --domain itc=all rcpsp_sm=10 jssp=0.5
  --size 50                           # take 50 items per domain

Usage:
  python step3b_subsample.py \\
      outputs/compiled/compiled_v1_direct_instances_shuffled.json \\
      outputs/compiled/compiled_v2_direct_shuffled_instances_shuffled.json \\
      outputs/compiled/compiled_v3_templated_instances_shuffled.json \\
      --size 0.3 \\
      --domain itc=all \\
      --out-suffix _sample30
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from utils.scoring import detect_domain  # noqa: E402


# ─── spec parsing ────────────────────────────────────────────────────────────

def parse_size(s: str) -> float | int:
    """Accept '0.3' → float fraction or '50' → int count. 'all' is also OK."""
    if s.lower() == "all":
        return float("inf")
    if "." in s or "e" in s.lower():
        f = float(s)
        if not (0 < f <= 1):
            raise argparse.ArgumentTypeError(f"--size float must be in (0, 1]; got {s}")
        return f
    n = int(s)
    if n < 0:
        raise argparse.ArgumentTypeError(f"--size int must be ≥ 0; got {s}")
    return n


def parse_domain_spec(spec: str) -> tuple[str, float | int]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"--domain requires '<name>=<spec>'; got {spec!r}")
    name, _, val = spec.partition("=")
    return name.strip(), parse_size(val)


# ─── selection ───────────────────────────────────────────────────────────────

def stable_rank(source_instance: str) -> str:
    """MD5 hex digest — deterministic, uniformly distributed sort key."""
    return hashlib.md5(source_instance.encode("utf-8")).hexdigest()


def select_per_domain(
    source_instances: set[str],
    default_spec: float | int,
    overrides: dict[str, float | int],
) -> dict[str, list[str]]:
    """For each domain, compute the selected source_instance list (ranked, sliced).

    Returns dict[domain] -> [source_instance, ...]
    """
    by_domain: dict[str, list[str]] = {}
    for src in source_instances:
        by_domain.setdefault(detect_domain(src), []).append(src)

    # Stable rank within each domain
    for d in by_domain:
        by_domain[d].sort(key=stable_rank)

    selected: dict[str, list[str]] = {}
    for d, sources in by_domain.items():
        spec = overrides.get(d, default_spec)
        available = len(sources)
        if isinstance(spec, float):
            if spec == float("inf"):
                take = available
            else:
                take = int(spec * available + 0.5)   # round
        else:
            take = spec
        if take > available:
            raise SystemExit(
                f"ERROR: domain '{d}' requested {take} items but only {available} are available "
                f"(spec={spec!r}). Either lower the count or use 'all'."
            )
        selected[d] = sources[:take]
    return selected


# ─── main ────────────────────────────────────────────────────────────────────

class _Tee:
    """Duplicate stdout writes to a log file so the summary is persisted."""
    def __init__(self, stream, log):
        self.stream = stream; self.log = log
    def write(self, data):
        self.stream.write(data); self.log.write(data); return len(data)
    def flush(self):
        self.stream.flush(); self.log.flush()
    def isatty(self):
        return getattr(self.stream, "isatty", lambda: False)()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path,
                    help="One or more compiled_*.json files (e.g. all variants).")
    ap.add_argument("--size", type=parse_size, required=True,
                    help="Default size per domain: fraction in (0,1], integer count, or 'all'.")
    ap.add_argument("--domain", type=parse_domain_spec, action="append", default=[],
                    metavar="NAME=SPEC",
                    help="Per-domain override, e.g. 'itc=all' or 'rcpsp_sm=10' or 'jssp=0.5'. "
                         "Repeatable.")
    ap.add_argument("--out-suffix", required=True,
                    help="Suffix appended to each output filename (e.g. '_sample30'). "
                         "Output: <input_stem><suffix>.json next to each input.")
    ap.add_argument("--log-dir", type=Path, default=None,
                    help="Directory to write the summary log "
                         "(default: same directory as the input files). "
                         "Log filename: subsample<out-suffix>.log")
    args = ap.parse_args()

    # Tee stdout to a log file. Default: same dir as the input files (which is
    # also where the filtered output JSONs land), so each subsample run leaves
    # a self-contained record next to its data.
    log_dir = args.log_dir or args.inputs[0].resolve().parent
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"subsample{args.out_suffix}.log"
    _log_f = open(log_path, "w", buffering=1)
    sys.stdout = _Tee(sys.stdout, _log_f)

    # Union of source_instances across all inputs (so the same set is picked
    # regardless of which compiled file is read first).
    all_sources: set[str] = set()
    per_input_records: list[tuple[Path, list[dict]]] = []
    for p in args.inputs:
        if not p.exists():
            raise SystemExit(f"ERROR: input file not found: {p}")
        payload = json.loads(p.read_text())
        per_input_records.append((p, payload))
        all_sources.update(r["source_instance"] for r in payload if "source_instance" in r)

    if not all_sources:
        raise SystemExit("ERROR: no source_instance fields found in any input.")

    overrides = dict(args.domain)
    selected = select_per_domain(all_sources, args.size, overrides)
    keep_set = {s for sources in selected.values() for s in sources}

    # Build difficulty lookup from the first input that has it
    difficulty_of: dict[str, str] = {}
    for _, records in per_input_records:
        for r in records:
            src = r.get("source_instance")
            diff = r.get("difficulty")
            if src and diff and src not in difficulty_of:
                difficulty_of[src] = diff

    # ─── summary table ──────────────────────────────────────────────────────
    print("=" * 84)
    print("SUBSAMPLE SUMMARY")
    print("=" * 84)
    print(f"  default --size:      {args.size!r}")
    print(f"  domain overrides:    {overrides if overrides else '(none)'}")
    print(f"  out-suffix:          {args.out_suffix!r}")
    print(f"  input files:         {len(args.inputs)}")
    print()

    # Per-domain table with difficulty breakdown (easy → medium → hard)
    diff_order = {"easy": 0, "medium": 1, "hard": 2}
    diffs_seen = sorted({difficulty_of.get(s, "?") for s in all_sources},
                        key=lambda d: (diff_order.get(d, 99), d))
    print(f"  {'domain':10s} {'spec':>8s} {'selected':>10s} {'available':>10s} {'pct':>5s}",
          end="")
    for d in diffs_seen:
        print(f" {d+' sel/avail':>15s}", end="")
    print()
    print("  " + "-" * (44 + 16 * len(diffs_seen)))
    total_sel = total_avail = 0
    for dom in sorted(selected):
        avail_srcs = [s for s in all_sources if detect_domain(s) == dom]
        sel_srcs = selected[dom]
        spec = overrides.get(dom, args.size)
        pct = (100.0 * len(sel_srcs) / len(avail_srcs)) if avail_srcs else 0
        row = (f"  {dom:10s} {str(spec):>8s} "
               f"{len(sel_srcs):>10d} {len(avail_srcs):>10d} "
               f"{pct:>4.0f}%")
        for diff in diffs_seen:
            n_sel = sum(1 for s in sel_srcs if difficulty_of.get(s, "?") == diff)
            n_avail = sum(1 for s in avail_srcs if difficulty_of.get(s, "?") == diff)
            row += f" {f'{n_sel}/{n_avail}':>15s}"
        print(row)
        total_sel += len(sel_srcs); total_avail += len(avail_srcs)
    print("  " + "-" * (44 + 16 * len(diffs_seen)))
    overall_pct = (100.0 * total_sel / total_avail) if total_avail else 0
    print(f"  {'TOTAL':10s} {'':>8s} {total_sel:>10d} {total_avail:>10d} {overall_pct:>4.0f}%")
    print()

    # ─── write filtered files ───────────────────────────────────────────────
    print("OUTPUT FILES")
    print("-" * 84)
    for input_path, records in per_input_records:
        filtered = [r for r in records if r.get("source_instance") in keep_set]
        out_path = input_path.with_name(input_path.stem + args.out_suffix + input_path.suffix)
        out_path.write_text(json.dumps(filtered, indent=2))
        print(f"  {input_path.name}")
        print(f"    → {out_path}  ({len(filtered)} records)")
    print()
    print(f"log written: {log_path}")


if __name__ == "__main__":
    main()
