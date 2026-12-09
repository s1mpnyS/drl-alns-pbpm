"""Tests for the small-instance MIP report."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import BPM_MIP_Report as report

STAMP = "job attributes 122020 (2021_08_09 13_56_23 UTC)"


def _write(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def _fixture(root: Path, unproven: bool = True) -> list[str]:
    for n_lots, n_machines in report.GROUPS:
        tag = f"{n_lots}lot_{n_machines}machine"
        names = [f"r1R1s1-1-{STAMP}", f"r1R1s1-2-{STAMP}"]
        # Instance 1: optimal 40. Instance 2: incumbent 50 (bound 48 when unproven).
        status2 = "limit_reached" if unproven and (n_lots, n_machines) == (20, 3) else "optimal"
        bound2 = 48 if status2 != "optimal" else 50
        _write(
            root / "mip" / f"gurobi_{tag}.csv",
            ["instance", "status", "objective", "best_bound", "mip_gap", "node_count", "runtime_s", "source_file"],
            [
                ["x", "optimal", 40, 40, 0, 1, 1.0, names[0] + ".xlsx"],
                ["x", status2, 50, bound2, 0.04 if status2 != "optimal" else 0, 9, 3600.0 if status2 != "optimal" else 3.0, names[1] + ".xlsx"],
            ],
        )
        _write(
            root / "legacy" / f"gurobi_{tag}.csv",
            ["instance", "status", "objective"],
            # The legacy files contain a trailing row without an instance name.
            [[f"{n_lots} lot/{names[0]}", "optimal", 40], [f"{n_lots} lot/{names[1][:-1]}", "limit_reached", 50], ["", "", ""]],
        )
        _write(
            root / "heur" / f"test_{tag}.csv",
            ["source_file", "alns_rw_cmax", "alns_drl_cmax"],
            [[names[0], 41, 40], [names[1], 50, 50]],
        )
        _write(root / "dh" / f"dh_{tag}.csv", ["source_file", "dh_cmax"], [[names[0], 44], [names[1], 55]])
    return [
        "--mip-dir", str(root / "mip"), "--legacy-mip-dir", str(root / "legacy"),
        "--heuristic-dir", str(root / "heur"), "--dh-dir", str(root / "dh"), "--output-dir", str(root / "out"),
    ]


class MIPReportTests(unittest.TestCase):
    def test_should_round_half_up(self) -> None:
        self.assertEqual(report.fmt(48.925), "48.93")
        self.assertEqual(report.fmt(0.5945057520418088), "0.59")

    def test_should_read_code_despite_truncated_names(self) -> None:
        self.assertEqual(report.instance_code("20 lot_2 machine/r1R2s2-8-job attributes 122020 (2021_08_09 13_56_23 UTC"), "r1R2s2-8")

    def test_should_count_proven_optima_and_best_known_matches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = report.main(_fixture(Path(tmp)))
            group = result["groups"]["20:3"]
            self.assertEqual(group["proven_optimal"], 1)
            self.assertEqual(group["methods"]["MIP"]["optimal"], 1)
            self.assertEqual(group["methods"]["ALNS"]["optimal"], 1)  # matches only the best-known value
            self.assertEqual(group["methods"]["ALNS"]["matches_best_known_only"], 1)
            self.assertEqual(group["methods"]["DRL-ALNS"]["optimal"], 2)
            self.assertAlmostEqual(group["methods"]["DH"]["mean_rpd"], (10 + 10) / 2)
            self.assertEqual(group["legacy_same_objective"], 2)
            self.assertEqual(result["total_proven_optimal"], 7)
            rows = (Path(tmp) / "out" / "table9_rows.tex").read_text(encoding="utf-8")
            self.assertIn("& & ALNS & 45.50 & 1.25 & 1/2 \\\\", rows)
            self.assertEqual(len(json.loads((Path(tmp) / "out" / "summary.json").read_text())["unproven"]), 1)

    def test_should_refuse_incomplete_mip_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            argv = _fixture(Path(tmp), unproven=False)
            path = Path(tmp) / "mip" / "gurobi_15lot_2machine.csv"
            lines = path.read_text(encoding="utf-8-sig").splitlines()
            path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8-sig")
            with self.assertRaises(ValueError):
                report.main(argv)
            report.main(argv + ["--allow-incomplete"])


if __name__ == "__main__":
    unittest.main()
