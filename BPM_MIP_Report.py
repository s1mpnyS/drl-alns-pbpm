"""Summarize the small-instance MIP benchmark for Table 9 and the supplementary material.

Inputs (one CSV per N-M group):
  --mip-dir        results of BPM_Gurobi_MIP_FullSlots.py (B = N, --strengthen)
  --legacy-mip-dir earlier results of the floor(N/M)-slot implementation
  --heuristic-dir  greedy / ALNS / DRL-ALNS results (test_<group>.csv)
  --dh-dir         decomposition-heuristic results (dh_<group>.csv)

The MIP objective is the reference value of every instance. It is the proven
optimum when Gurobi reports ``optimal`` and the best-known value otherwise.
A heuristic is counted in "No. of optimal solutions" when it matches the
reference value; the summary states how many references are only best-known.

Outputs in --output-dir:
  instance_results.csv     one row per instance with every method
  table9_rows.tex          body rows of the manuscript's small-instance table
  supplementary_mip.tex    MIP summary table for the supplementary material
  unproven_instances.csv   instances whose optimality was not proven
  summary.json             all group statistics
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from dataclasses import asdict, dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GROUPS = ((15, 2), (15, 3), (20, 2), (20, 3))
METHODS = ("MIP", "DH", "ALNS", "DRL-ALNS")
CODE = re.compile(r"(r\dR\ds\d-\d+)-job attributes")


@dataclass(frozen=True)
class InstanceRow:
    """All results for one benchmark instance."""

    group: str
    instance: str
    mip_status: str
    mip_objective: float
    mip_bound: float | None
    mip_gap: float | None
    mip_runtime_s: float
    mip_nodes: int | None
    reference: str
    legacy_status: str
    legacy_objective: float | None
    dh: float
    alns: float
    drl_alns: float


def instance_code(name: str) -> str:
    """Return the run code, e.g. ``r1R1s2-8``; file names differ only in timestamps."""
    match = CODE.search(name)
    if match is None:
        raise ValueError(f"Cannot read the instance code from {name!r}")
    return match.group(1)


def fmt(value: float, digits: int = 2) -> str:
    """Round half up, as in the manuscript tables (48.925 -> 48.93)."""
    quantum = Decimal(1).scaleb(-digits)
    return str(Decimal(repr(float(value))).quantize(quantum, rounding=ROUND_HALF_UP))


def _read(path: Path, key_field: str) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if not row.get(key_field):
                continue  # trailing summary rows of the legacy CSVs
            code = instance_code(row[key_field])
            if code in rows:
                raise ValueError(f"{path} lists {code} twice")
            rows[code] = row
    return rows


def _optional(value: str | None) -> float | None:
    return float(value) if value not in (None, "") else None


def load_group(args: argparse.Namespace, n_lots: int, n_machines: int) -> list[InstanceRow]:
    """Join the four result files of one group by instance code."""
    tag = f"{n_lots}lot_{n_machines}machine"
    mip = _read(args.mip_dir / f"gurobi_{tag}.csv", "source_file")
    legacy = _read(args.legacy_mip_dir / f"gurobi_{tag}.csv", "instance")
    heuristics = _read(args.heuristic_dir / f"test_{tag}.csv", "source_file")
    dh = _read(args.dh_dir / f"dh_{tag}.csv", "source_file")
    expected = set(heuristics)
    if set(dh) != expected:
        raise ValueError(f"{tag}: DH and ALNS results cover different instances")
    if set(mip) != expected and not args.allow_incomplete:
        missing = sorted(expected - set(mip))
        raise ValueError(f"{tag}: MIP results are missing {len(missing)} instances, e.g. {missing[:3]}")

    rows = []
    for code in sorted(set(mip) & expected, key=lambda c: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", c)]):
        m = mip[code]
        if m["objective"] in ("", None):
            raise ValueError(f"{tag} {code}: the MIP found no feasible solution")
        old = legacy.get(code, {})
        rows.append(
            InstanceRow(
                group=f"{n_lots}:{n_machines}",
                instance=code,
                mip_status=m["status"],
                mip_objective=float(m["objective"]),
                mip_bound=_optional(m["best_bound"]),
                mip_gap=_optional(m["mip_gap"]),
                mip_runtime_s=float(m["runtime_s"]),
                mip_nodes=int(float(m["node_count"])) if m["node_count"] else None,
                reference="optimal" if m["status"] == "optimal" else "best_known",
                legacy_status=old.get("status", ""),
                legacy_objective=_optional(old.get("objective")),
                dh=float(dh[code]["dh_cmax"]),
                alns=float(heuristics[code]["alns_rw_cmax"]),
                drl_alns=float(heuristics[code]["alns_drl_cmax"]),
            )
        )
    return rows


def method_values(row: InstanceRow) -> dict[str, float]:
    return {"MIP": row.mip_objective, "DH": row.dh, "ALNS": row.alns, "DRL-ALNS": row.drl_alns}


def summarize(rows: list[InstanceRow]) -> dict[str, object]:
    """Statistics of one group: Table 9 columns and MIP solver statistics."""
    count = len(rows)
    runtimes = [row.mip_runtime_s for row in rows]
    proven = sum(row.reference == "optimal" for row in rows)
    methods = {}
    for method in METHODS:
        values = [method_values(row)[method] for row in rows]
        rpd = [(value - row.mip_objective) / row.mip_objective * 100 for value, row in zip(values, rows)]
        matches = sum(abs(value - row.mip_objective) < 1e-6 for value, row in zip(values, rows))
        best_known_matches = sum(
            abs(value - row.mip_objective) < 1e-6 and row.reference == "best_known"
            for value, row in zip(values, rows)
        )
        methods[method] = {
            "mean_cmax": statistics.fmean(values),
            "mean_rpd": statistics.fmean(rpd),
            # The MIP is credited only with proven optima; heuristics with matches.
            "optimal": proven if method == "MIP" else matches,
            "matches_best_known_only": 0 if method == "MIP" else best_known_matches,
        }
    legacy = [row for row in rows if row.legacy_objective is not None]
    return {
        "instances": count,
        "proven_optimal": proven,
        "time_limit_reached": sum(row.mip_status == "limit_reached" for row in rows),
        "mean_runtime_s": statistics.fmean(runtimes),
        "median_runtime_s": statistics.median(runtimes),
        "max_runtime_s": max(runtimes),
        "legacy_proven_optimal": sum(row.legacy_status == "optimal" for row in legacy),
        "legacy_same_objective": sum(abs(row.legacy_objective - row.mip_objective) < 1e-6 for row in legacy),
        "legacy_compared": len(legacy),
        "methods": methods,
    }


def table9_rows(summaries: dict[tuple[int, int], dict[str, object]]) -> str:
    """Rows in the layout of the manuscript table (N, M, method, mean Cmax, RPD, optimal)."""
    blocks = []
    for (n_lots, n_machines), summary in summaries.items():
        lines = []
        for index, method in enumerate(METHODS):
            stats = summary["methods"][method]
            first = (
                f"\\multirow{{4}}{{*}}{{{n_lots}}} & \\multirow{{4}}{{*}}{{{n_machines}}}"
                if index == 0
                else "&"
            )
            lines.append(
                f"{first} & {method} & {fmt(stats['mean_cmax'])} & {fmt(stats['mean_rpd'])} & "
                f"{stats['optimal']}/{summary['instances']} \\\\"
            )
        blocks.append("\n".join(lines))
    return "\n\\addlinespace\n".join(blocks) + "\n"


def supplementary_table(summaries: dict[tuple[int, int], dict[str, object]]) -> str:
    """MIP statistics per group for the supplementary material."""
    lines = [
        "\\begin{tabular}{ccrrrrrr}",
        "\\toprule",
        "\\(N\\) & \\(M\\) & Proven optimal & Time limit reached & Mean time (s) & Median time (s) & Max time (s) & Same \\(C_{\\max}\\) as \\(\\lfloor N/M\\rfloor\\) slots \\\\",
        "\\midrule",
    ]
    for (n_lots, n_machines), s in summaries.items():
        lines.append(
            f"{n_lots} & {n_machines} & {s['proven_optimal']}/{s['instances']} & {s['time_limit_reached']} & "
            f"{fmt(s['mean_runtime_s'], 1)} & {fmt(s['median_runtime_s'], 1)} & {fmt(s['max_runtime_s'], 0)} & "
            f"{s['legacy_same_objective']}/{s['legacy_compared']} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mip-dir", type=Path, default=ROOT / "test_results/mip_final")
    parser.add_argument("--legacy-mip-dir", type=Path, default=ROOT / "test_results/mip_results")
    parser.add_argument("--heuristic-dir", type=Path, default=ROOT / "test_results/rewardv2_results")
    parser.add_argument("--dh-dir", type=Path, default=ROOT / "test_results/dh_results")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reproduced/mip_report")
    parser.add_argument("--allow-incomplete", action="store_true", help="Summarize only the instances solved so far")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, object]:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[InstanceRow] = []
    summaries: dict[tuple[int, int], dict[str, object]] = {}
    for group in GROUPS:
        rows = load_group(args, *group)
        all_rows += rows
        summaries[group] = summarize(rows)

    with (args.output_dir / "instance_results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(all_rows[0])))
        writer.writeheader()
        writer.writerows(asdict(row) for row in all_rows)
    unproven = [row for row in all_rows if row.reference != "optimal"]
    with (args.output_dir / "unproven_instances.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(all_rows[0])))
        writer.writeheader()
        writer.writerows(asdict(row) for row in unproven)
    (args.output_dir / "table9_rows.tex").write_text(table9_rows(summaries), encoding="utf-8")
    (args.output_dir / "supplementary_mip.tex").write_text(supplementary_table(summaries), encoding="utf-8")
    report = {
        "groups": {f"{n}:{m}": summary for (n, m), summary in summaries.items()},
        "total_instances": len(all_rows),
        "total_proven_optimal": sum(s["proven_optimal"] for s in summaries.values()),
        "unproven": [asdict(row) for row in unproven],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    for (n, m), s in summaries.items():
        methods = ", ".join(f"{k} {s['methods'][k]['optimal']}" for k in METHODS[1:])
        print(
            f"N={n} M={m}: proven {s['proven_optimal']}/{s['instances']}, mean time {s['mean_runtime_s']:.1f}s, "
            f"same Cmax as floor(N/M) {s['legacy_same_objective']}/{s['legacy_compared']}; matches: {methods}"
        )
    for row in unproven:
        print(f"unproven {row.group} {row.instance}: incumbent {row.mip_objective}, bound {row.mip_bound}, gap {row.mip_gap}")
    print(f"Wrote {args.output_dir.resolve()}")
    return report


if __name__ == "__main__":
    main()
