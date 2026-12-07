"""irace target runner for BPM ALNS / DRL-ALNS parameter tuning.

irace calls this script as::

    python BPM_Irace_Target.py --algorithm alns [fixed options] \
        <config-id> <instance-id> <seed> <instance> [--param value ...]

and reads the best makespan from the last line of standard output. Errors go
to standard error with a non-zero exit code, which makes irace stop and show
the message instead of silently recording a wrong cost.
"""

from __future__ import annotations

import sys
import traceback

from tuning.irace_target import parse_target_args, run_target


def main(argv: list[str] | None = None) -> int:
    """Run one irace evaluation and print its cost."""
    request = parse_target_args(sys.argv[1:] if argv is None else argv)
    try:
        _, line = run_target(request)
    except Exception:  # noqa: BLE001 - report every failure to irace
        traceback.print_exc(file=sys.stderr)
        return 1
    print(line, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
