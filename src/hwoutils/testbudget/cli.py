"""Command line entry: ``testbudget trend <library-or-path>``."""

import argparse
import json
import sys
from pathlib import Path

from hwoutils.testbudget.config import BudgetConfig
from hwoutils.testbudget.trend import format_trend, growth_flags, read_records


def main(argv: list[str] | None = None) -> int:
    """Report trends, update execution baselines or print a memory reservation.

    Args:
        argv: Command line arguments. Defaults to ``sys.argv[1:]``.

    Returns:
        Exit status: 0 for no growth flags, 1 when any metric is flagged, 2 when no
        trend file exists.
    """
    parser = argparse.ArgumentParser(prog="testbudget", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    trend = sub.add_parser("trend", help="print recent runs and flag growth")
    trend.add_argument("target", help="library name or path to a .jsonl file")
    trend.add_argument("--last", type=int, default=20, help="rows to print")
    execution = sub.add_parser(
        "exec-baseline",
        help="set exec_s in a baseline to the median of several --budget-json runs",
    )
    execution.add_argument("baseline", help="baseline file to update in place")
    execution.add_argument("runs", nargs="+", help="--budget-json files, at least 5")
    memory = sub.add_parser(
        "memory-mib", help="add the largest sequential program temporary to host MiB"
    )
    memory.add_argument("baseline", type=Path)
    memory.add_argument("backend")
    memory.add_argument("--overhead-mib", type=int, required=True)
    args = parser.parse_args(argv)

    if args.command == "memory-mib":
        if args.overhead_mib < 0:
            parser.error("--overhead-mib must be nonnegative")
        budgets = json.loads(args.baseline.read_text())
        if not budgets.get(args.backend):
            parser.error(f"no budgets for {args.backend}")
        largest = max(entry["temp_bytes"] for entry in budgets[args.backend].values())
        print(args.overhead_mib + (largest + 1024**2 - 1) // 1024**2)
        return 0

    if args.command == "exec-baseline":
        from hwoutils.testbudget import baseline

        runs = [json.loads(Path(p).read_text()) for p in args.runs]
        updated = baseline.set_execution_baseline(
            baseline.read_baseline(args.baseline), runs
        )
        baseline.write_baseline(Path(args.baseline), updated)
        print(f"exec_s = {updated['exec_s']} (median of {len(runs)} runs)")
        return 0

    path = Path(args.target).expanduser()
    if path.suffix != ".jsonl":
        path = BudgetConfig(library=args.target).resolved_trend_file()
    if not path.is_file():
        print(f"no trend file at {path}", file=sys.stderr)
        return 2
    records = read_records(path)
    print(format_trend(records, last=args.last))
    return 1 if growth_flags(records) else 0


if __name__ == "__main__":
    raise SystemExit(main())
