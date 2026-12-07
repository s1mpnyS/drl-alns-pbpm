"""Tests for tuning/validation instance generation and post-tuning validation."""

from __future__ import annotations

import csv
import math
import tempfile
import unittest
from pathlib import Path

from BPM_Generate_Test_Data import _instance_seed as held_out_test_seed
from data.loader import load_instance_from_excel
from tuning.instances import (
    ALL_CONFIGURATIONS,
    generate_split,
    instance_seed,
    read_manifest_seeds,
    write_irace_instance_list,
)
from alns.acceptance import SACalibration
from tuning.irace_target import AlnsConfig
from tuning.validation import (
    DESIGN_FILE,
    RUNS_FILE,
    DesignMismatchError,
    ValidationDesign,
    ValidationRun,
    config_from_row,
    holm_adjust,
    parameters_hash,
    read_elites,
    read_runs,
    run_validation,
    summarize_runs,
)


class SeedTests(unittest.TestCase):
    """Tuning, validation and test seeds must never overlap."""

    def test_splits_never_reuse_test_seeds(self) -> None:
        test_seeds = {
            held_out_test_seed(2_026_081_100, n, m, e, run)
            for n in (100, 200, 300)
            for m, e in ALL_CONFIGURATIONS
            for run in range(1, 100)
        }
        for split in ("tuning", "validation"):
            seeds = {
                instance_seed(split, n, m, e, run)
                for n in (100, 200, 300)
                for m, e in ALL_CONFIGURATIONS
                for run in range(1, 100)
            }
            with self.subTest(split=split):
                self.assertFalse(seeds & test_seeds)
        tuning = {instance_seed("tuning", 100, m, e, 1) for m, e in ALL_CONFIGURATIONS}
        validation = {instance_seed("validation", 100, m, e, 1) for m, e in ALL_CONFIGURATIONS}
        self.assertFalse(tuning & validation)

    def test_rejects_unknown_split_and_run(self) -> None:
        with self.assertRaises(ValueError):
            instance_seed("test", 100, 10, 5, 1)
        with self.assertRaises(ValueError):
            instance_seed("tuning", 100, 10, 5, 100)


class GenerationTests(unittest.TestCase):
    """Generated files must load, be reproducible and suit irace."""

    def test_generates_loadable_reproducible_instances(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = generate_split(root / "a", "tuning", configurations=[(10, 5), (30, 20)], instances_per_config=1)
            second = generate_split(root / "b", "tuning", configurations=[(10, 5), (30, 20)], instances_per_config=1)
            # Compare data, not file hashes: .xlsx files embed a write timestamp.
            as_rows = lambda items: [
                [(lot.recipe, lot.size, lot.processing_time, lot.release_time, lot.remaining_lifetime)
                 for lot in load_instance_from_excel(item.path).lots]
                for item in items
            ]
            self.assertEqual(as_rows(first), as_rows(second))
            for item in first:
                instance = load_instance_from_excel(item.path)
                self.assertEqual(instance.n_lots, 100)
                self.assertEqual(instance.n_machines, item.n_machines)
                self.assertNotIn(" ", item.path.relative_to(root).as_posix())
            with (root / "a" / "manifest.csv").open(encoding="utf-8-sig") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 2)
            self.assertEqual(read_manifest_seeds(root / "a" / "manifest.csv"), {item.seed for item in first})

    def test_refuses_forbidden_seed_and_existing_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seed = instance_seed("tuning", 100, 10, 5, 1)
            with self.assertRaises(ValueError):
                generate_split(root / "x", "tuning", configurations=[(10, 5)], instances_per_config=1,
                               forbidden_seeds={seed})
            generate_split(root / "y", "tuning", configurations=[(10, 5)], instances_per_config=1)
            with self.assertRaises(FileExistsError):
                generate_split(root / "y", "tuning", configurations=[(10, 5)], instances_per_config=1)

    def test_irace_list_uses_repository_relative_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            generated = generate_split(root / "dataset" / "tuning", "tuning", configurations=[(10, 5)],
                                       instances_per_config=2)
            list_path = write_irace_instance_list(generated, root / "list.txt", repo_root=root)
            lines = list_path.read_text(encoding="utf-8").split()
            self.assertEqual(lines[0], "dataset/tuning/100lot_10machine_5recipe/n100_m10_e5-1.xlsx")
            absolute = write_irace_instance_list(generated, root / "abs.txt", repo_root=root, absolute=True)
            self.assertTrue(Path(absolute.read_text(encoding="utf-8").split()[0]).is_absolute())


class ValidationTests(unittest.TestCase):
    """Elite parsing, design-bound resumable runs and the paired comparison."""

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.root = Path(self._directory.name)
        generated = generate_split(self.root / "val", "validation", configurations=[(10, 5), (10, 20)],
                                   instances_per_config=1)
        self.paths = [item.path for item in generated]
        self.configs = {"base": AlnsConfig(), "elite_5": AlnsConfig(reaction=0.6)}

    def tearDown(self) -> None:
        self._directory.cleanup()

    def _run(self, output: Path, configs=None, seeds=(1,), iterations=2, workers=1, paths=None):
        return run_validation(paths or self.paths, configs or self.configs, "alns", list(seeds), output,
                              baseline_label="base", iterations=iterations, progress=lambda _: None,
                              workers=workers)

    def test_config_from_irace_row_keeps_defaults_for_missing_values(self) -> None:
        config = config_from_row({".ID.": "12", "reaction": "0.5", "delta_ratio": "NA"}, "alns")
        self.assertEqual(config, AlnsConfig(reaction=0.5))

    def test_read_elites_orders_and_labels(self) -> None:
        path = self.root / "elites.csv"
        path.write_text(
            ".ID.,destroy_fraction,reaction,initial_acceptance,final_acceptance,delta_ratio\n"
            "31,0.3,0.4,0.7,0.02,0.04\n8,0.5,0.1,0.9,0.1,0.01\n",
            encoding="utf-8",
        )
        elites = read_elites(path, "alns", top=1)
        self.assertEqual(list(elites), ["elite_31"])
        self.assertEqual(elites["elite_31"], AlnsConfig(0.3, 0.4, SACalibration(0.7, 0.02, 0.04)))

    def test_resume_skips_only_runs_of_the_same_design(self) -> None:
        output = self.root / "out"
        design, first = self._run(output)
        self.assertEqual(len(first), 4)
        self.assertTrue((output / DESIGN_FILE).is_file())
        messages: list[str] = []
        _, second = run_validation(self.paths, self.configs, "alns", [1], output, baseline_label="base",
                                   iterations=2, progress=messages.append)
        self.assertEqual(messages, [])
        self.assertEqual(len(read_runs(output / RUNS_FILE)), 4)
        self.assertTrue(all(run.config_hash == design.config_hash(run.label) for run in second))

    def test_resume_refuses_new_parameters_under_an_old_label(self) -> None:
        output = self.root / "out"
        self._run(output)
        before = (output / RUNS_FILE).read_bytes()
        changed = {"base": AlnsConfig(), "elite_5": AlnsConfig(reaction=0.3)}
        with self.assertRaisesRegex(DesignMismatchError, "configuration elite_5"):
            self._run(output, configs=changed)
        self.assertEqual((output / RUNS_FILE).read_bytes(), before)

    def test_resume_refuses_other_budget_seeds_or_instances(self) -> None:
        output = self.root / "out"
        self._run(output)
        for kwargs, field in (
            ({"iterations": 3}, "iterations"),
            ({"seeds": (1, 2)}, "seeds"),
            ({"paths": self.paths[:1]}, "instances"),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(DesignMismatchError, field):
                self._run(output, **kwargs)

    def test_resume_refuses_modified_instance_file(self) -> None:
        output = self.root / "out"
        self._run(output)
        with self.paths[0].open("ab") as file:
            file.write(b"\0")  # still a readable workbook, different SHA-256
        with self.assertRaisesRegex(DesignMismatchError, "instances"):
            self._run(output)

    def test_rejects_run_log_without_design_or_with_foreign_rows(self) -> None:
        orphan = self.root / "orphan"
        orphan.mkdir()
        (orphan / RUNS_FILE).write_text("label,instance,seed\n", encoding="utf-8")
        with self.assertRaisesRegex(DesignMismatchError, "provenance"):
            self._run(orphan)

        output = self.root / "out"
        self._run(output)
        text = (output / RUNS_FILE).read_text(encoding="utf-8-sig")
        first_hash = read_runs(output / RUNS_FILE)[0].config_hash
        (output / RUNS_FILE).write_text(text.replace(first_hash, "0" * 16, 1), encoding="utf-8")
        with self.assertRaisesRegex(DesignMismatchError, "different parameter values"):
            self._run(output)

    def test_summary_rejects_mismatched_seed_sets(self) -> None:
        design = ValidationDesign(
            algorithm="alns", iterations=10, baseline_label="base",
            configurations={"base": AlnsConfig().as_dict(), "elite": AlnsConfig(reaction=0.6).as_dict()},
            instances=(("i0", "x"),), seeds=(1, 2),
        )
        base_hash, elite_hash = design.config_hash("base"), design.config_hash("elite")
        runs = [
            ValidationRun("base", base_hash, "i0", 1, 100.0, 120.0, 1.0, 10),
            ValidationRun("elite", elite_hash, "i0", 2, 90.0, 120.0, 1.0, 10),
        ]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            summarize_runs(runs, design)
        duplicate = runs + [ValidationRun("base", base_hash, "i0", 1, 100.0, 120.0, 1.0, 10)]
        with self.assertRaisesRegex(DesignMismatchError, "Duplicate"):
            summarize_runs(duplicate, design)

    def test_summary_counts_and_wilcoxon_on_complete_design(self) -> None:
        names = tuple((f"i{index}", "x") for index in range(8))
        configs = {
            "base": AlnsConfig().as_dict(),
            "elite": AlnsConfig(reaction=0.6).as_dict(),
            "same": AlnsConfig(reaction=0.7).as_dict(),
        }
        design = ValidationDesign("alns", 10, "base", configs, names, (1,))
        runs = []
        for index in range(8):
            runs.append(ValidationRun("base", design.config_hash("base"), f"i{index}", 1, 100.0 + index, 120.0, 1.0, 10))
            runs.append(ValidationRun("elite", design.config_hash("elite"), f"i{index}", 1, 99.0 + index, 120.0, 1.0, 10))
            runs.append(ValidationRun("same", design.config_hash("same"), f"i{index}", 1, 100.0 + index, 120.0, 1.0, 10))
        rows = {row["label"]: row for row in summarize_runs(runs, design)}
        self.assertEqual(rows["elite"]["wins_vs_baseline"], 8)
        self.assertEqual(rows["elite"]["mean_difference_vs_baseline"], -1.0)
        self.assertLess(rows["elite"]["wilcoxon_p_value"], 0.05)
        self.assertEqual(rows["same"]["ties_vs_baseline"], 8)
        self.assertEqual(rows["same"]["wilcoxon_p_value"], 1.0)
        self.assertEqual(rows["elite"]["mean_rpd_vs_best_pct"], 0.0)
        self.assertAlmostEqual(rows["elite"]["wilcoxon_p_holm"], min(1.0, 2 * rows["elite"]["wilcoxon_p_value"]))
        self.assertEqual(rows["same"]["wilcoxon_p_holm"], 1.0)
        self.assertTrue(math.isnan(rows["base"]["wilcoxon_p_holm"]))

    def test_holm_adjustment(self) -> None:
        self.assertEqual(holm_adjust([]), [])
        self.assertEqual(holm_adjust([0.03]), [0.03])
        adjusted = holm_adjust([0.01, 0.04, 0.03])
        self.assertAlmostEqual(adjusted[0], 0.03)
        self.assertAlmostEqual(adjusted[2], 0.06)
        self.assertAlmostEqual(adjusted[1], 0.06)  # monotone: max(0.06, 1 * 0.04)
        self.assertEqual(holm_adjust([0.6, 0.7]), [1.0, 1.0])

    def test_parameters_hash_depends_on_values_only(self) -> None:
        self.assertEqual(parameters_hash("alns", {"a": 1.0, "b": 2.0}), parameters_hash("alns", {"b": 2.0, "a": 1.0}))
        self.assertNotEqual(parameters_hash("alns", {"a": 1.0}), parameters_hash("alns", {"a": 1.5}))
        self.assertNotEqual(parameters_hash("alns", {"a": 1.0}), parameters_hash("drl", {"a": 1.0}))

    def test_parallel_validation_matches_sequential(self) -> None:
        _, sequential = self._run(self.root / "seq", seeds=(1, 2))
        _, parallel = self._run(self.root / "par", seeds=(1, 2), workers=2)
        key = lambda run: (run.label, run.instance, run.seed)
        self.assertEqual({key(run): run.best_cmax for run in sequential},
                         {key(run): run.best_cmax for run in parallel})


if __name__ == "__main__":
    unittest.main()
