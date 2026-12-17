# DRL-ALNS for parallel batch processing machine scheduling

Reproducibility package for *Deep Reinforcement Learning-Guided Adaptive Large Neighborhood Search for Parallel Batch Processing Machine Scheduling with Incompatible Families*. The experiments minimize makespan on identical parallel batch processing machines with incompatible families, recipe-dependent capacities, and hard start-time windows. This release contains the output CSVs for the manuscript's benchmark, robustness, convergence, equal-wall-clock, and ablation experiments, together with the irace supplement.

## Setup

Use Python 3.12 or 3.13 and run the commands from the repository root. Activate a virtual environment before installing the dependencies.

~~~sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p 'test_*.py'
~~~

The dependencies above pin the environment used to check this public package. Use the matching CUDA build of PyTorch and comparable hardware for wall-clock runs. CPU evaluation is useful for checking the workflow. Gurobi runs also require the Gurobi Python package and a license that supports the model size.

## Data and results

| Artifact | Location |
| --- | --- |
| 320 small benchmark instances | [dataset](dataset) |
| 120 large benchmark instances, with seeds and checksums | [dataset/generated_scalability](dataset/generated_scalability) |
| 24 irace tuning and 12 held-out validation instances | [dataset/tuning](dataset/tuning), [dataset/validation](dataset/validation) |
| PPO checkpoints and training settings | [results](results) |
| Per-instance results for the released Section 5.2 groups, including DH and the Gurobi reference | [test_results](test_results) |
| Gurobi MIP reference for the 320 small instances, all proven optimal | [test_results/mip_final](test_results/mip_final) |
| E1 repeated-seed results for 300 runs | [run_results.csv](test_results/robustness_e1/run_results.csv) |
| E1 per-iteration makespans for the convergence analysis | [iteration_results.csv](test_results/robustness_e1/iteration_results.csv) |
| E2 run results for three wall-clock budgets, 60 runs per budget | [Limited](test_results/e2_short_10inst/run_results.csv), [Moderate](test_results/e2_long_10inst/run_results.csv), [Extended](test_results/e2_extended_2xshort_10inst/run_results.csv) |
| Per-instance results for the two 100-lot ablations | [No-SA](test_results/ablation_results/no_sa_100lot_fixed.csv), [Quality-only](test_results/ablation_results/quality_only_100lot_fixed.csv) |
| irace configurations, evaluated objectives and held-out results | [tuning/irace/results-alns-reaction](tuning/irace/results-alns-reaction) |
| Parameter calibration C1 (shared search parameters) and C2 (PPO hyperparameters): per-search results, C2 training and validation logs, checkpoints and the 12 assessment instances | [calibration_results](calibration_results) |
| PPO checkpoints, training settings and logs of the two ablation policies | [results/ablation_no_sa](results/ablation_no_sa), [results/ablation_quality_only](results/ablation_quality_only) |

The benchmark and decomposition heuristic follow [Nguyen and Sheen (2023)](https://doi.org/10.23055/ijietap.2023.30.2.8769). The small workbooks preserve the scheduling data and benchmark filenames. Identifying workbook author and editor metadata has been removed where present.

Three workbooks in `dataset/20 lot_2 machine` (r1R1s2-8, r1R2s2-4, r1R2s2-7) contained zero processing times, zero or out-of-range lot sizes, or remaining lifetimes that did not follow the instance code. They were corrected to the settings of Table 7, and MIP, DH, ALNS-RW and DRL-ALNS were rerun on them with the original settings; the results in this release use the corrected files. The original workbooks, the changes and the checksums are in [dataset/original_errored](dataset/original_errored).

The 300-lot CSV transcribes the authors' corrected comparison table, including its designated DRL-ALNS runtime column. At the reported precision, those times are 600 seconds lower per instance than the earlier archived runtime field. Use fresh output directories for reruns. [300-lot benchmark CSV](test_results/scalability_results/test_300lot_fixed.csv)

## Rebuild the analysis from the saved CSVs

The analysis summarizes 320 small instances and 120 scalability instances (40 each at 100, 200, and 300 lots) from the result CSVs below.

~~~sh
python BPM_Result_Analyzer.py --test-inputs test_results/rewardv2_results test_results/scalability_results --dh-inputs test_results/dh_results --mip-inputs test_results/mip_final --no-sa-inputs test_results/ablation_results/no_sa_100lot_fixed.csv --quality-only-inputs test_results/ablation_results/quality_only_100lot_fixed.csv --output-dir reproduced/statistical_analysis
~~~

For E1 and E2, use the functions `summarize_runs` and `paired_method_statistics` in [experiments/robustness_analysis.py](experiments/robustness_analysis.py) with the corresponding `run_results.csv` loaded as a pandas DataFrame. Use `convergence_by_iteration` with E1's `iteration_results.csv` to regenerate the normalized convergence series. That CSV records the original makespans at initialization and after each search iteration for each E1 run.

For the small benchmark, the Gurobi reference values are in [test_results/mip_final](test_results/mip_final). The MIP uses formulation (1)-(16) with B = N batch positions per machine and the valid inequalities and symmetry-breaking constraints (S1)-(S7) given in the supplementary material. The runs used Gurobi 13.0.2 with ten threads and a 3,600 s limit per instance on an Intel Core i5-14600KF with 32 GB RAM, and all 320 instances were solved to proven optimality. [test_results/mip_results](test_results/mip_results) keeps the earlier runs with floor(N/M) positions per machine; their makespans equal the proven optima on all 320 instances. The legacy CSV field `optimal_hits` counts objective matches to the reference at a tolerance of 1e-6.

The summary for Table 9 and the supplementary MIP table is rebuilt from the saved CSVs with:

~~~sh
python BPM_MIP_Report.py --mip-dir test_results/mip_final --output-dir reproduced/mip_report
~~~

## Rerun the searches

This short check evaluates the included 15-lot policy on one released benchmark instance. Set `--instances 80 --iterations 200` to evaluate the full group at the paper budget.

~~~sh
python BPM_Tester.py --dataset-dir "dataset/15 lot_2 machine" --instances 1 --iterations 3 --seed 1 --policy-path results/train_lot15_9action_rewardv2/bpm_ppo.pt --device cpu --output-path reproduced/smoke.csv
~~~

For each of the four small groups, use the checkpoint matching the lot count, 80 instances, seed 1, and 200 iterations. The 20-lot checkpoint is in `results/train_lot20_9action_rewardv2/bpm_ppo.pt`. For a large-size evaluation, pass the four corresponding instance directories to `--dataset-dir` and use the frozen 100-lot checkpoint. For example:

~~~sh
python BPM_Tester.py --dataset-dir "dataset/generated_scalability/100 lot_10 machine_5 recipe" "dataset/generated_scalability/100 lot_10 machine_20 recipe" "dataset/generated_scalability/100 lot_50 machine_5 recipe" "dataset/generated_scalability/100 lot_50 machine_20 recipe" --instances 40 --iterations 200 --seed 1 --policy-path results/train_lot100_9action_rewardv2_full/checkpoint-best.pt --device cpu --output-path reproduced/test_100lot_fixed.csv
~~~

Change the four directory prefixes and output name to 200 or 300 for cross-size evaluations.

To rerun the DH reference, use the benchmark directory and its machine count:

~~~sh
python BPM_DH.py "dataset/15 lot_2 machine" --machines 2 --output-path reproduced/dh_15lot_2machine.csv
~~~

To rerun the MIP reference with B = N and constraints (S1)-(S7), choose one or more groups. The script writes one CSV per group and resumes an interrupted run from the same output directory.

~~~sh
python -m pip install gurobipy==13.0.2
python BPM_Gurobi_MIP_FullSlots.py --groups 15:2 15:3 20:2 20:3 --strengthen --time-limit 3600 --threads 10 --output-dir reproduced/mip_final
~~~

`BPM_Gurobi_MIP.py` solves the original implementation with floor(N/M) positions per machine, which produced [test_results/mip_results](test_results/mip_results).

## Rerun E1 and E2

The commands use the published representative-instance manifests and the frozen 100-lot policy. E1 uses seeds 1–10 with 200 iterations. E2 uses seed 1, a 200-iteration policy and annealing horizon, and the recorded wall-clock budgets in seconds.

~~~sh
python BPM_Robustness_Experiment.py e1 --seeds 1..10 --iterations 200 --device cuda --output-dir reproduced/robustness_e1
python BPM_Robustness_Experiment.py e2 --seeds 1 --iterations 200 --time-limit-s 100:70 200:400 300:1400 --device cuda --output-dir reproduced/e2_limited
python BPM_Robustness_Experiment.py e2 --seeds 1 --iterations 200 --time-limit-s 100:85 200:600 300:1900 --device cuda --output-dir reproduced/e2_moderate
python BPM_Robustness_Experiment.py e2 --seeds 1 --iterations 200 --time-limit-s 100:140 200:800 300:2800 --device cuda --output-dir reproduced/e2_extended
~~~

Equal-time reruns on other hardware can complete different numbers of iterations and obtain different makespans.

## Retrain Policy-100

The checkpoint folders contain the recorded settings for each policy. This command reproduces the training setup for the frozen 100-lot policy and writes a new checkpoint.

~~~sh
python BPM_Trainer.py --profile lot100 --total-timesteps 128000 --num-steps 128 --max-iterations 200 --ent-coef 0.03 --learning-rate 0.0003 --seed 1 --validation-instances 12 --validation-interval 100 --validation-iterations 200 --validation-seed 1000004 --validation-baseline-seed 1 --device cuda --save-path reproduced/policy-100/checkpoint-best.pt
~~~

## Retrain the ablation policies

The No-SA and Quality-only policies use the training budget, seed and PPO settings of Policy-100 (see the `run_config.json` in each folder).

~~~sh
python BPM_Trainer_NoSA.py --profile lot100 --total-timesteps 128000 --num-steps 128 --max-iterations 200 --ent-coef 0.03 --learning-rate 0.0003 --seed 1 --validation-instances 12 --validation-interval 100 --validation-iterations 200 --validation-seed 1000004 --validation-baseline-seed 1 --device cuda --save-path reproduced/ablation_no_sa/checkpoint-best.pt
python BPM_Trainer_QualityOnly.py --profile lot100 --total-timesteps 128000 --num-steps 128 --max-iterations 200 --ent-coef 0.03 --learning-rate 0.0003 --seed 1 --validation-instances 12 --validation-interval 100 --validation-iterations 200 --validation-seed 1000004 --validation-baseline-seed 1 --device cuda --save-path reproduced/ablation_quality_only/checkpoint-best.pt
~~~

## Reproduce the parameter calibration (C1 and C2)

The design and results are reported in Sections S5-S8 of the supplementary material. `run_calibration.py` writes to `calibration_results/`; rename or move the released folder first, because existing rows are skipped when a stage is resumed.

- C1a: ALNS, 9 configurations (destroy fraction 0.2/0.4/0.6 x three SA settings), 24 tuning instances, 3 seeds (648 searches).
- C1b: the current setting and the two best C1a configurations, 12 validation instances, 5 seeds (180 searches).
- C1c: frozen Policy-100 with 5 shared-parameter settings, 12 validation instances, 3 seeds (180 searches).
- C2: 5 PPO configurations (learning rate, entropy coefficient) x 3 training seeds, 128,000 steps each, then an assessment on 12 new 100-job instances with 3 search seeds (540 DRL searches and 36 ALNS searches).

~~~sh
python run_calibration.py C1a
python run_calibration.py C1b
python run_calibration.py C1c --device cpu
python run_calibration.py C2 --device cuda            # or --only P1_s2 for a single run
python assess_c2.py --device cpu
~~~

All searches use 200 iterations. Run one process per stage and CSV.

## Reproduce the reaction-factor calibration

The main calibration uses [irace](https://doi.org/10.1016/j.orp.2016.09.002) 4.5.1 with 300 evaluations at 200 iterations each. It searches \(\eta\) over [0.05, 0.90], starting from the original candidate 0.20, while the destroy fraction and SA settings are shared between both algorithms. The top candidate 0.1177 was evaluated against 0.20 on 12 independent instances with five matched seeds. The original setting had the lower mean makespan and was retained.

Run the held-out validation from the archived elite CSV with:

~~~sh
python BPM_Irace_Validate.py --algorithm alns --elites-csv tuning/irace/results-alns-reaction/elites.csv --top 1 --seeds 1 2 3 4 5 --iterations 200 --workers 1 --output-dir reproduced/irace_validation
~~~

To run the race itself, install R and the irace package, then use a fresh checkout and a Bash shell. Set `BPM_PYTHON` to the Python executable in the experiment environment.

~~~sh
CHECK=1 bash tuning/irace/run_irace.sh alns-reaction
bash tuning/irace/run_irace.sh alns-reaction 8
Rscript tuning/irace/report.R tuning/irace/results-alns-reaction/irace.Rdata reproduced/irace
~~~

The published racing results are CSV exports. The race commands create local console and solver artifacts for the new run.
