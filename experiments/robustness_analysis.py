"""Analysis utilities for repeated-seed (E1) and equal-time (E2) experiments.

The functions in this module operate on data frames and do not depend on the
solver or experiment runner.  This keeps the statistical definitions testable
and makes it possible to regenerate tables and figures without rerunning ALNS.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from scipy.stats import rankdata, ttest_rel, wilcoxon


ACTIONS = tuple(range(9))
ACTION_NAMES = (
    "D_rand+R_greedy",
    "D_rand+R_regret",
    "D_rand+R_rand",
    "D_worst+R_greedy",
    "D_worst+R_regret",
    "D_worst+R_rand",
    "D_shaw+R_greedy",
    "D_shaw+R_regret",
    "D_shaw+R_rand",
)
RUN_KEYS = ["experiment", "size", "instance_id", "method", "algorithm_seed"]
PAIR_KEYS = ["experiment", "size", "instance_id", "algorithm_seed"]
OPTIONAL_DESCRIPTORS = ["configuration", "difficulty_group"]


def _canonicalize(data: pd.DataFrame) -> pd.DataFrame:
    """Return a copy using the canonical E1/E2 column names."""
    aliases = {
        "runtime_s": "search_runtime_s",
        "elapsed_s": "elapsed_search_s",
        "difficulty": "difficulty_group",
        "n_lots": "size",
        "source_file": "instance_id",
    }
    result = data.copy()
    for old, new in aliases.items():
        if new not in result and old in result:
            result = result.rename(columns={old: new})
    if "experiment" not in result:
        result["experiment"] = "E1"
    if "within_budget" in result:
        within = result["within_budget"]
        if within.dtype == object:
            within = within.astype(str).str.strip().str.casefold().map(
                {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}
            )
        result = result[within.fillna(False).astype(bool)]
    return result


def _require(data: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    missing = sorted(set(columns).difference(data.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {', '.join(missing)}")


def _numeric(data: pd.DataFrame, columns: Iterable[str], label: str) -> pd.DataFrame:
    result = data.copy()
    for column in columns:
        source = result[column].map(
            lambda value: np.nan
            if isinstance(value, str) and not value.strip()
            else value
        )
        values = pd.to_numeric(source, errors="coerce")
        invalid = source.notna() & values.isna()
        if invalid.any():
            raise ValueError(f"{label}.{column} contains non-numeric values")
        result[column] = values
    return result


def summarize_runs(run_results: pd.DataFrame) -> pd.DataFrame:
    """Summarize Cmax and search runtime for each size/instance/method.

    Standard deviation is the sample SD (``ddof=1``), and is therefore NaN for
    a group containing only one completed seed.
    """
    data = _canonicalize(run_results)
    required = ["size", "instance_id", "method", "best_cmax", "search_runtime_s"]
    _require(data, required, "run_results")
    data = _numeric(data, ["size", "best_cmax", "search_runtime_s"], "run_results")
    groups = ["experiment", "size", "instance_id", "method"]

    def describe(group: pd.DataFrame) -> pd.Series:
        cmax = group["best_cmax"].dropna()
        runtime = group["search_runtime_s"].dropna()
        return pd.Series(
            {
                "runs": len(group),
                "n_requested": int(group["n_requested"].iloc[0])
                if "n_requested" in group
                else int(group["algorithm_seed"].nunique())
                if "algorithm_seed" in group
                else len(group),
                "n_success": len(group),
                "n_failed_or_missing": max(
                    (
                        int(group["n_requested"].iloc[0])
                        if "n_requested" in group
                        else int(group["algorithm_seed"].nunique())
                        if "algorithm_seed" in group
                        else len(group)
                    )
                    - len(group),
                    0,
                ),
                "cmax_count": cmax.size,
                "cmax_min": cmax.min(),
                "cmax_mean": cmax.mean(),
                "cmax_sd": cmax.std(ddof=1),
                "cmax_median": cmax.median(),
                "runtime_count": runtime.size,
                "runtime_min_s": runtime.min(),
                "runtime_mean_s": runtime.mean(),
                "runtime_sd_s": runtime.std(ddof=1),
                "runtime_median_s": runtime.median(),
            }
        )

    return data.groupby(groups, dropna=False, sort=True).apply(
        describe, include_groups=False
    ).reset_index()


def _rank_biserial(difference: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation; negative favors DRL."""
    nonzero = difference[~np.isclose(difference, 0.0)]
    if nonzero.size == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    denominator = float(ranks.sum())
    return float((ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / denominator)


def _paired_row(paired: pd.DataFrame, scope: str, labels: Mapping[str, object]) -> dict[str, object]:
    drl = paired["DRL-ALNS"].to_numpy(dtype=float)
    rw = paired["ALNS-RW"].to_numpy(dtype=float)
    difference = drl - rw  # Lower Cmax is better, so a negative difference favors DRL.
    n = difference.size
    wins = int(np.sum(difference < -1e-9))
    ties = int(np.sum(np.isclose(difference, 0.0, atol=1e-9, rtol=0.0)))
    losses = int(np.sum(difference > 1e-9))
    if n >= 2 and np.allclose(difference, 0.0):
        t_stat, t_p = 0.0, 1.0
    elif n >= 2 and np.allclose(difference, difference[0]):
        t_stat, t_p = float(np.copysign(np.inf, np.mean(difference))), 0.0
    elif n >= 2:
        t_result = ttest_rel(drl, rw)
        t_stat, t_p = float(t_result.statistic), float(t_result.pvalue)
    else:
        t_stat, t_p = np.nan, np.nan
    if n >= 2 and not np.allclose(difference, 0.0):
        w_result = wilcoxon(drl, rw, alternative="two-sided", zero_method="pratt")
        w_stat, w_p = float(w_result.statistic), float(w_result.pvalue)
    elif n >= 2:
        w_stat, w_p = 0.0, 1.0
    else:
        w_stat, w_p = np.nan, np.nan
    sd = float(np.std(difference, ddof=1)) if n >= 2 else np.nan
    cohen_dz = float(np.mean(difference) / sd) if sd and not np.isclose(sd, 0.0) else np.nan
    improvement = 100.0 * (rw - drl) / np.where(np.abs(rw) > 1e-12, rw, np.nan)
    rng = np.random.default_rng(2_026_081_8)
    if n >= 2:
        boot = np.mean(difference[rng.integers(0, n, size=(10_000, n))], axis=1)
        ci_low, ci_high = np.quantile(boot, [0.025, 0.975])
    else:
        ci_low, ci_high = np.nan, np.nan
    return {
        **labels,
        "scope": scope,
        "inference_unit": {
            "instance": "algorithm_seed within one fixed instance",
            "size_pooled": "descriptive only; pooled seeds are not independent instances",
            "size_instance_means": "independent fixed instance means across algorithm seeds",
        }.get(scope, scope),
        "pairs": n,
        "instances": int(paired.index.get_level_values("instance_id").nunique()),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "mean_drl_cmax": float(np.mean(drl)),
        "mean_rw_cmax": float(np.mean(rw)),
        "mean_difference_drl_minus_rw": float(np.mean(difference)),
        "mean_difference_ci95_low": float(ci_low),
        "mean_difference_ci95_high": float(ci_high),
        "mean_improvement_pct": float(np.nanmean(improvement)),
        "cohen_dz": cohen_dz,
        "rank_biserial": _rank_biserial(difference),
        "paired_t_statistic": t_stat,
        "paired_t_p_value": t_p,
        "wilcoxon_statistic": w_stat,
        "wilcoxon_p_value": w_p,
    }


def paired_method_statistics(run_results: pd.DataFrame) -> pd.DataFrame:
    """Compare DRL-ALNS with ALNS-RW using exact instance/seed matches.

    Two explicit scopes are returned: seed repetitions within each instance,
    and a descriptive size-level pool of exact ``instance_seed`` matches.  The
    latter is labelled to prevent treating nested seeds as independent problem
    instances.
    """
    data = _canonicalize(run_results)
    required = [*PAIR_KEYS, "method", "best_cmax"]
    _require(data, required, "run_results")
    data = _numeric(data, ["size", "algorithm_seed", "best_cmax"], "run_results")
    data = data[data["method"].isin(["DRL-ALNS", "ALNS-RW"])].dropna(subset=["best_cmax"])
    duplicates = data.duplicated([*PAIR_KEYS, "method"], keep=False)
    if duplicates.any():
        raise ValueError("run_results has duplicate method rows for an exact instance/seed pair")
    wide = data.pivot(index=PAIR_KEYS, columns="method", values="best_cmax")
    if not {"DRL-ALNS", "ALNS-RW"}.issubset(wide.columns):
        return pd.DataFrame()
    wide = wide.dropna(subset=["DRL-ALNS", "ALNS-RW"])
    rows: list[dict[str, object]] = []
    for keys, group in wide.groupby(level=["experiment", "size", "instance_id"], sort=True):
        experiment, size, instance = keys
        rows.append(_paired_row(group, "instance", {
            "experiment": experiment, "size": size, "instance_id": instance,
        }))
    for keys, group in wide.groupby(level=["experiment", "size"], sort=True):
        experiment, size = keys
        rows.append(_paired_row(group, "size_pooled", {
            "experiment": experiment, "size": size, "instance_id": "ALL",
        }))
        instance_means = group.groupby(level=["experiment", "size", "instance_id"]).mean()
        rows.append(_paired_row(instance_means, "size_instance_means", {
            "experiment": experiment, "size": size, "instance_id": "ALL",
        }))
    result = pd.DataFrame(rows)
    result["primary_independent_unit"] = result["scope"].eq("size_instance_means")
    result["wilcoxon_holm_p_value"] = np.nan
    primary = result[result["primary_independent_unit"] & result["wilcoxon_p_value"].notna()]
    if not primary.empty:
        order = primary["wilcoxon_p_value"].sort_values().index
        adjusted = []
        running = 0.0
        count = len(order)
        for rank, index in enumerate(order):
            candidate = min(float(result.at[index, "wilcoxon_p_value"]) * (count - rank), 1.0)
            running = max(running, candidate)
            adjusted.append((index, running))
        for index, value in adjusted:
            result.at[index, "wilcoxon_holm_p_value"] = value
    pooled = result["scope"].eq("size_pooled")
    result.loc[pooled, ["paired_t_p_value", "wilcoxon_p_value"]] = np.nan
    return result


def assign_phase(progress: float) -> str:
    """Assign early [0,.3), middle [.3,.7), or late [.7,1] search phase."""
    if not np.isfinite(progress) or progress < 0.0 or progress > 1.0:
        raise ValueError("progress must be finite and between 0 and 1")
    if progress < 0.3:
        return "early"
    if progress < 0.7:
        return "middle"
    return "late"


def _trace_with_progress(trace_results: pd.DataFrame) -> pd.DataFrame:
    data = _canonicalize(trace_results)
    required = [*RUN_KEYS, "iteration"]
    _require(data, required, "trace_results")
    data = _numeric(data, ["size", "algorithm_seed", "iteration"], "trace_results")
    if "progress" in data:
        data = _numeric(data, ["progress"], "trace_results")
    elif "total_iterations" in data:
        data = _numeric(data, ["total_iterations"], "trace_results")
        denominator = data["total_iterations"].where(data["total_iterations"] > 0)
        data["progress"] = data["iteration"] / denominator
    else:
        maximum = data.groupby(RUN_KEYS, dropna=False)["iteration"].transform("max")
        minimum = data.groupby(RUN_KEYS, dropna=False)["iteration"].transform("min")
        span = maximum - minimum
        data["progress"] = np.where(span > 0, (data["iteration"] - minimum) / span, 1.0)
    if (~data["progress"].between(0.0, 1.0)).any() or data["progress"].isna().any():
        raise ValueError("trace progress must be finite and between 0 and 1")
    data["phase"] = data["progress"].map(assign_phase)
    return data


def aggregate_action_frequencies(
    trace_results: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return per-run frequencies and run-weighted action summaries.

    Frequencies are calculated within each run and phase first.  Consequently,
    a long run cannot dominate the mean merely by containing more trace rows.
    """
    data = _trace_with_progress(trace_results)
    _require(data, ["action"], "trace_results")
    data = _numeric(data, ["action"], "trace_results").dropna(subset=["action"])
    if (~data["action"].isin(ACTIONS)).any():
        raise ValueError("trace_results.action must be an integer from 0 through 8")
    data["action"] = data["action"].astype(int)
    descriptors = [column for column in OPTIONAL_DESCRIPTORS if column in data]
    run_groups = [*RUN_KEYS, *descriptors, "phase"]
    totals = data.groupby(run_groups, dropna=False).size().rename("phase_iterations")
    counts = data.groupby([*run_groups, "action"], dropna=False).size().rename("action_count")
    # Expand all nine actions so an unselected action contributes a true zero.
    rows = []
    for run_phase, total in totals.items():
        identity = run_phase if isinstance(run_phase, tuple) else (run_phase,)
        for action in ACTIONS:
            count = int(counts.get((*identity, action), 0))
            rows.append({
                **dict(zip(run_groups, identity)), "action": action,
                "operator_name": ACTION_NAMES[action],
                "action_count": count, "phase_iterations": int(total),
                "frequency": count / int(total),
            })
    per_run = pd.DataFrame(rows)
    metric = per_run.groupby(
        ["experiment", "size", "method", "phase", "action", "operator_name"],
        dropna=False,
    )["frequency"]
    by_size = metric.agg(runs="count", mean_frequency="mean", sd_frequency="std", median_frequency="median").reset_index()
    descriptor_groups = [column for column in OPTIONAL_DESCRIPTORS if column in per_run]
    if descriptor_groups:
        config_metric = per_run.groupby(
            [
                "experiment", "size", *descriptor_groups, "method", "phase",
                "action", "operator_name",
            ],
            dropna=False,
        )["frequency"]
        by_configuration = config_metric.agg(
            runs="count", mean_frequency="mean", sd_frequency="std", median_frequency="median"
        ).reset_index()
    else:
        by_configuration = pd.DataFrame()
    return per_run, by_size, by_configuration


def action_phase_contrasts(
    per_run_frequencies: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare late versus early action usage within runs and instance blocks."""
    if per_run_frequencies.empty:
        return pd.DataFrame(), pd.DataFrame()
    descriptors = [column for column in OPTIONAL_DESCRIPTORS if column in per_run_frequencies]
    index = [*RUN_KEYS, *descriptors, "action", "operator_name"]
    pivot = per_run_frequencies.pivot_table(
        index=index, columns="phase", values="frequency", aggfunc="first"
    ).reset_index()
    if not {"early", "late"}.issubset(pivot.columns):
        return pd.DataFrame(), pd.DataFrame()
    pivot = pivot.dropna(subset=["early", "late"])
    pivot["late_minus_early_frequency"] = pivot["late"] - pivot["early"]
    instance_groups = [
        "experiment", "size", "instance_id", "method", "action", "operator_name"
    ]
    instance_means = pivot.groupby(instance_groups, dropna=False)[
        "late_minus_early_frequency"
    ].mean().reset_index()
    rows: list[dict[str, object]] = []
    for keys, group in instance_means.groupby(
        ["experiment", "size", "method", "action", "operator_name"], sort=True
    ):
        values = group["late_minus_early_frequency"].to_numpy(dtype=float)
        if len(values) >= 2 and not np.allclose(values, 0.0):
            test = wilcoxon(values, alternative="two-sided", zero_method="pratt")
            statistic, p_value = float(test.statistic), float(test.pvalue)
        elif len(values) >= 2:
            statistic, p_value = 0.0, 1.0
        else:
            statistic, p_value = np.nan, np.nan
        rows.append({
            **dict(zip(
                ["experiment", "size", "method", "action", "operator_name"], keys
            )),
            "inference_unit": "fixed instance mean across algorithm seeds",
            "instances": len(values),
            "mean_late_minus_early_frequency": float(np.mean(values)),
            "sd_late_minus_early_frequency": float(np.std(values, ddof=1))
            if len(values) >= 2
            else np.nan,
            "median_late_minus_early_frequency": float(np.median(values)),
            "wilcoxon_statistic": statistic,
            "wilcoxon_p_value": p_value,
        })
    summary = pd.DataFrame(rows)
    summary["wilcoxon_holm_p_value"] = np.nan
    for _, group in summary.groupby(["experiment", "size", "method"], sort=False):
        valid = group[group["wilcoxon_p_value"].notna()].sort_values("wilcoxon_p_value")
        running = 0.0
        count = len(valid)
        for rank, row_index in enumerate(valid.index):
            adjusted = min(float(summary.at[row_index, "wilcoxon_p_value"]) * (count - rank), 1.0)
            running = max(running, adjusted)
            summary.at[row_index, "wilcoxon_holm_p_value"] = running
    return pivot, summary


def _normalized_trace(trace_results: pd.DataFrame) -> pd.DataFrame:
    data = _canonicalize(trace_results)
    required = [*RUN_KEYS, "iteration", "best_cmax"]
    _require(data, required, "trace_results")
    numeric = ["size", "algorithm_seed", "iteration", "best_cmax"]
    numeric += [
        column
        for column in [
            "current_cmax",
            "candidate_cmax",
            "initial_cmax",
            "elapsed_search_s",
            "budget_s",
        ]
        if column in data
    ]
    data = _numeric(data, numeric, "trace_results").sort_values([*RUN_KEYS, "iteration"])
    if "initial_cmax" in data:
        initial = data.groupby(RUN_KEYS, dropna=False)["initial_cmax"].transform("first")
    elif "current_cmax" in data:
        initial = data.groupby(RUN_KEYS, dropna=False)["current_cmax"].transform("first")
    else:
        initial = data.groupby(RUN_KEYS, dropna=False)["best_cmax"].transform("first")
    if initial.isna().any() or (initial <= 0).any():
        raise ValueError("each trace run needs a positive initial Cmax")
    data["initial_cmax_used"] = initial
    for column in ["current_cmax", "candidate_cmax", "best_cmax"]:
        if column in data:
            data[f"normalized_{column}"] = data[column] / initial
            data[f"improvement_{column}_pct"] = 100.0 * (initial - data[column]) / initial
    return data


def convergence_by_iteration(trace_results: pd.DataFrame) -> pd.DataFrame:
    """Summarize normalized current, candidate, and best Cmax by iteration."""
    data = _normalized_trace(trace_results)
    groups = ["experiment", "size", "method", "iteration"]
    result = data[groups].drop_duplicates().sort_values(groups)
    for objective in ("current_cmax", "candidate_cmax", "best_cmax"):
        column = f"normalized_{objective}"
        if column not in data:
            continue
        summary = data.groupby(groups, dropna=False)[column].agg(
            **{
                f"{objective}_runs": "count",
                f"mean_normalized_{objective}": "mean",
                f"sd_normalized_{objective}": "std",
                f"median_normalized_{objective}": "median",
            }
        ).reset_index()
        result = result.merge(summary, on=groups, how="left")
    improvement = data.groupby(groups, dropna=False)["improvement_best_cmax_pct"].mean()
    return result.merge(improvement.rename("mean_improvement_pct").reset_index(), on=groups, how="left")


def convergence_by_time(trace_results: pd.DataFrame, grid_points: int = 101) -> pd.DataFrame:
    """LOCF-align runs to a common elapsed-search-time grid per experiment/size."""
    if grid_points < 2:
        raise ValueError("grid_points must be at least 2")
    data = _normalized_trace(trace_results)
    _require(data, ["elapsed_search_s"], "trace_results")
    if (data["elapsed_search_s"] < 0).any():
        raise ValueError("elapsed_search_s cannot be negative")
    aligned_rows: list[dict[str, object]] = []
    for (experiment, size), size_data in data.groupby(["experiment", "size"], dropna=False):
        final_times = size_data.groupby(RUN_KEYS, dropna=False)["elapsed_search_s"].max()
        budgets = size_data["budget_s"].dropna().unique() if "budget_s" in size_data else []
        if str(experiment).casefold() == "e2" and len(budgets):
            if len(budgets) != 1:
                raise ValueError("E2 requires one common budget per lot size")
            common_end = float(budgets[0])
        else:
            common_end = float(final_times.min())
        grid = np.linspace(0.0, common_end, grid_points)
        for run_key, run in size_data.groupby(RUN_KEYS, dropna=False):
            run = run.sort_values(["elapsed_search_s", "iteration"]).drop_duplicates("elapsed_search_s", keep="last")
            times = run["elapsed_search_s"].to_numpy(dtype=float)
            indexes = np.searchsorted(times, grid, side="right") - 1
            identity = dict(zip(RUN_KEYS, run_key if isinstance(run_key, tuple) else (run_key,)))
            aligned_objectives: dict[str, np.ndarray] = {}
            for objective in ("current_cmax", "candidate_cmax", "best_cmax"):
                column = f"normalized_{objective}"
                if column not in run:
                    continue
                values = run[column].ffill().fillna(1.0).to_numpy(dtype=float)
                aligned_objectives[column] = np.where(
                    indexes >= 0, values[np.maximum(indexes, 0)], 1.0
                )
            for grid_index, elapsed in enumerate(grid):
                aligned_rows.append({
                    **identity,
                    "elapsed_search_s": elapsed,
                    **{column: values[grid_index] for column, values in aligned_objectives.items()},
                })
    aligned_data = pd.DataFrame(aligned_rows)
    groups = ["experiment", "size", "method", "elapsed_search_s"]
    result = aligned_data[groups].drop_duplicates().sort_values(groups)
    for objective in ("current_cmax", "candidate_cmax", "best_cmax"):
        column = f"normalized_{objective}"
        if column not in aligned_data:
            continue
        summary = aligned_data.groupby(groups, dropna=False)[column].agg(
            **{
                f"{objective}_runs": "count",
                f"mean_normalized_{objective}": "mean",
                f"sd_normalized_{objective}": "std",
                f"median_normalized_{objective}": "median",
            }
        ).reset_index()
        result = result.merge(summary, on=groups, how="left")
    return result


def _plot_convergence(data: pd.DataFrame, x: str, output: Path) -> None:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 5))
    for (size, method), group in data.groupby(["size", "method"], sort=True):
        group = group.sort_values(x)
        x_values = group[x].to_numpy(dtype=float)
        mean = group["mean_normalized_best_cmax"].to_numpy(dtype=float)
        display_method = "ALNS" if method == "ALNS-RW" else method
        axis.plot(x_values, mean, label=f"{display_method}, N={size}")
        if "sd_normalized_best_cmax" in group:
            sd = group["sd_normalized_best_cmax"].fillna(0.0).to_numpy(dtype=float)
            axis.fill_between(x_values, mean - sd, mean + sd, alpha=0.10)
    axis.set(xlabel=x.replace("_", " ").title(), ylabel="Mean normalized best Cmax")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output, dpi=200)
    plt.close(figure)


def _plot_actions(data: pd.DataFrame, output: Path) -> None:
    import matplotlib.pyplot as plt

    phases = [phase for phase in ("early", "middle", "late") if phase in set(data["phase"])]
    figure, axes = plt.subplots(1, len(phases), figsize=(5 * len(phases), 4), squeeze=False)
    for axis, phase in zip(axes[0], phases):
        subset = data[data["phase"] == phase]
        for (size, method), group in subset.groupby(["size", "method"], sort=True):
            axis.plot(
                group["action"], group["mean_frequency"], marker="o",
                label=f"{method}, N={size}",
            )
        axis.set(title=phase.title(), xlabel="Action", ylabel="Mean per-run frequency", xticks=ACTIONS)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output, dpi=200)
    plt.close(figure)


def write_analysis_artifacts(
    run_results: pd.DataFrame,
    trace_results: pd.DataFrame,
    output_dir: str | Path,
    *,
    time_grid_points: int = 101,
) -> dict[str, Path]:
    """Write E1/E2 tables and plots, returning all generated artifact paths."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    per_run_actions, action_size, action_config = aggregate_action_frequencies(trace_results)
    action_contrast_per_run, action_contrast_summary = action_phase_contrasts(
        per_run_actions
    )
    if "difficulty_group" in per_run_actions:
        action_difficulty = per_run_actions.groupby(
            [
                "experiment", "size", "difficulty_group", "method", "phase",
                "action", "operator_name",
            ],
            dropna=False,
        )["frequency"].agg(
            runs="count",
            mean_frequency="mean",
            sd_frequency="std",
            median_frequency="median",
        ).reset_index()
    else:
        action_difficulty = pd.DataFrame()
    tables = {
        "run_summary": summarize_runs(run_results),
        "paired_statistics": paired_method_statistics(run_results),
        "action_frequency_per_run": per_run_actions,
        "action_frequency_by_size": action_size,
        "action_frequency_by_configuration": action_config,
        "action_frequency_by_difficulty": action_difficulty,
        "action_phase_contrast_per_run": action_contrast_per_run,
        "action_phase_contrast_by_size": action_contrast_summary,
        "convergence_iteration": convergence_by_iteration(trace_results),
        "convergence_time": convergence_by_time(trace_results, time_grid_points),
    }
    artifacts: dict[str, Path] = {}
    for name, table in tables.items():
        path = output / f"{name}.csv"
        table.to_csv(path, index=False, encoding="utf-8-sig")
        artifacts[name] = path
    iteration_plot = output / "convergence_by_iteration.png"
    time_plot = output / "convergence_by_time.png"
    action_plot = output / "action_frequency_by_phase.png"
    _plot_convergence(tables["convergence_iteration"], "iteration", iteration_plot)
    _plot_convergence(tables["convergence_time"], "elapsed_search_s", time_plot)
    _plot_actions(action_size, action_plot)
    artifacts.update({"convergence_iteration_plot": iteration_plot, "convergence_time_plot": time_plot, "action_frequency_plot": action_plot})
    return artifacts
