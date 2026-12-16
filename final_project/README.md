# Predicting band gaps and metallicity on four Matbench tasks

Can crystal structure improve predictions beyond chemical composition alone? We compare models on four tasks using the official Matbench five-fold splits. The experimental tasks use chemical formulas. The Materials Project (MP) tasks include crystal structures and labels from PBE calculations.

This collection combines `1126` (`a6f001c2`) and `trent` (`5437bad2`). Follow a task link for its methods, code, results, runtimes, ablations and run records. The [full results table](results/leaderboard.csv) lists all scored configurations.

| Task | Samples | HGB baseline | Selected follow-up result |
|---|---:|---:|---|
| [Experimental band gap](experiments/matbench_expt_gap/README.md) | 4,604 | 0.4362 eV | TabPFN direct regression, 0.3521 eV (one seed) |
| [Experimental metallicity](experiments/matbench_expt_is_metal/README.md) | 4,921 | 0.9726 | TabPFN, 0.97837 ± 0.00033 |
| [MP band gap](experiments/matbench_mp_gap/README.md) | 106,113 | 0.4854 eV | TabPFN S146, 0.1983 ± 0.0015 eV |
| [MP metallicity](experiments/matbench_mp_is_metal/README.md) | 106,113 | 0.9534 | TabPFN S146, 0.9763 ± 0.0003 |

For band gaps, lower mean absolute error (MAE) is better. For metallicity, higher ROC AUC on predicted probabilities is better. The histogram gradient boosting (HGB) baseline used seed 5910. The ± values are sample standard deviations across three seeds. S146 combines 132 composition features with 14 structural descriptors.

Inputs and compute budgets varied across experiments. Treat these comparisons as descriptive. Follow-up experiments designed after reviewing test results are exploratory.

## Code, data and run records

- [Reproduction guide](docs/reproduction.md) · [Datasets](data/README.md) · [Models and features](src/models/README.md) · [Environments](environments/README.md) · [Notebooks](notebooks/README.md)
- [Experiment index](results/experiments.csv) · [Ablations](results/ablation.csv) · [Hardware and runtimes](results/runtime.csv) · [Run files and SHA-256 checksums](results/run_files.csv)
- [Neural network scores by fold](results/trent_folds.csv) · [MP TabPFN scores and costs by fold](results/issue19_folds.csv) · [Statistics and limitations](docs/results.md)
- [Project summary from trent](reports/11-project-summary.md) · [Regularization](reports/12-regularization.md) · [nanoTabPFN](reports/13-nano-tabpfn.md) · [MP TabPFN](reports/11-mp-tabpfn.md)
- [Historical transfer experiments](experiments/cross_task/README.md) preserve MP pretraining and transfer results from `1126`. The main table excludes these results because `trent` withdrew them in `f4fccf80`.

## Quick start

Run the following commands from `final_project/` with uv and Python 3.12. Verification reads archived predictions and requires no training.

~~~bash
uv sync --frozen
uv run --frozen python scripts/run_experiment.py --list
uv run --frozen python scripts/verify_results.py
~~~

Keep the original directory structure so the frozen configurations, verification scripts and notebooks can locate their inputs.

The experimental band gap study also compares two ways to rank candidates for wide-band-gap materials.

## Task directories

Each task has `analyses/` for notebooks, figures and CSV files, `reports/` for methods and findings, and `runs/` for metrics, predictions and execution records. The experimental metallicity directory also contains `src/rf_magpie/` and its own environment lockfile.

| Task | Directory | Contents |
|---|---|---|
| Experimental band gap | [matbench_expt_gap](matbench_expt_gap/README.md) | Element and periodic group distributions, exploratory analysis and leaderboard methods |
| Experimental metallicity | [matbench_expt_is_metal](matbench_expt_is_metal/README.md) | Random forest reproduction, physical feature and clustering ablations, five optimization stages |
| PBE band gap | [matbench_mp_gap](matbench_mp_gap/README.md) | Crystal composition and the distribution of zero and positive band gaps |
| PBE metallicity | [matbench_mp_is_metal](matbench_mp_is_metal/README.md) | Crystal composition by metal and nonmetal class |

The [migration manifest](task-folder-migration.json) records original paths and checksums and identifies files updated during the move. Git ignores local worktrees under `.worktrees/`.

[Directory layout, verification and limitations](reports/08-task-folder-layout.md)

[Five-stage random forest optimization plan](matbench_expt_is_metal/reports/rf_optimization_plan.md) · [Results](matbench_expt_is_metal/reports/rf_optimization_summary.md)

[Classifier comparison with fixed Magpie features](matbench_expt_is_metal/reports/classifier_comparison_colab.md) · [Colab notebook](matbench_expt_is_metal/analyses/classifier_comparison_colab.ipynb)

## Round 3 neural network experiments

The [CGCNN and composition Transformer plan](reports/08-neural-plan.md) covers model selection for each task, comparisons, training budgets and device checks for Colab, macOS and Windows.

[Colab pilot on real crystals](colab_mp_gap_pilot.ipynb) · [Pilot results, Drive backups and recovery after disconnection](reports/09-neural-pilot.md)

The [instructions for resuming on another machine](reports/09-neural-pilot.md#2026-12-07%E8%B7%A8%E9%9B%BB%E8%85%A6%E7%BA%8C%E8%B7%91) include a fold 0 checkpoint and commands to prepare and train the remaining folds.

## Round 2 results

[Round 2 report (PDF)](output/pdf/Matbench-%E7%AC%AC%E4%BA%8C%E8%BC%AA%E5%AF%A6%E9%A9%97%E5%A0%B1%E5%91%8A.pdf) · [Experiment protocol and responsibilities](reports/07-round2-protocol.md)

- [Wide-band-gap screening](reports/round2-screening.md). With a fixed budget of 464 candidates, probability ranking found 33 more qualifying materials across the official folds and 13 more across folds with disjoint element sets. Model selection used inner validation.
- [Local structure ablation](reports/round2-mp.md). Adding eight nearest-neighbor features reduced MP band gap MAE in all five test folds.
- [Zhuo reproduction](reports/round2-zhuo.md). We reran the published settings and evaluated the full prediction pipeline on the official Matbench splits. The report links to the data and reproduction commands.

## Reports and evidence

[Four-task report (PDF)](output/pdf/Matbench-%E5%9B%9B%E4%BB%BB%E5%8B%99%E5%AF%A6%E9%A9%97%E5%A0%B1%E5%91%8A.pdf) covers methods, results and decisions for the next round.

| Stage | Evidence |
|---|---|
| [Research questions and literature](topic_analysis.md) | Reference scores and recalculated results for existing models |
| [1. Experiment protocol](reports/01-protocol.md) | Objectives, inputs, selection budget, parameters, scoring and responsibilities |
| [2. Data and feature checks](reports/02-data.md) | Fold sizes, formula overlap, environment, feature generation and [detailed checks](reports/preparation.json) |
| [3. Training and verification](reports/03-training.md) | Training times, hits per fold, independent verification and the [event log](runs/official-v1/events.jsonl) |
| [4. Protocol for all four tasks](reports/04-four-task-protocol.md) | Inputs, labels, models and scoring rules |
| [5. Data for all four tasks](reports/05-four-task-data.md) | Source data, structure matching and label consistency |
| [6. Results for all four tasks](reports/06-four-task-results.md) | Five-fold means and diagnostics by true band gap |

## Reproduce the experimental band gap baseline

The original baseline ran on Apple Silicon with Python 3.11.15. To reproduce that environment, run the commands below from the repository root in a fresh checkout. This setup uses the same `.venv` path as the Python 3.12 quick start. The official download is about 37 KB and the feature file is about 1 MB.

```bash
python3.11 -m venv final_project/.venv
final_project/.venv/bin/python -m pip install -r final_project/requirements-training.txt
mkdir -p final_project/work/data
curl -fL https://ml.materialsproject.org/projects/matbench_expt_gap.json.gz -o final_project/work/data/matbench_expt_gap.json.gz
```

Generate the features and train on all five folds. Each script requires a new output directory under `final_project/work/`. Choose different output names for subsequent runs.

```bash
final_project/.venv/bin/python final_project/prepare_features.py \
  final_project/work/data/matbench_expt_gap.json.gz \
  --output-dir final_project/work/magpie-replay
final_project/.venv/bin/python final_project/train_screening.py \
  --data final_project/work/data/matbench_expt_gap.json.gz \
  --features final_project/work/magpie-replay/features.npz \
  --output final_project/work/run-replay
```

Each fold’s `predictions.csv` contains material IDs, formulas, measured band gaps, test predictions and ranks for both models. Select rows where `rank_A` or `rank_B` is at most the fold’s `slots` value to recover the corresponding shortlist. The `events.jsonl` timestamps use UTC. Reports use Taipei time. The preparation report and training log record the data and code fingerprints.

OpenAI Codex assisted with the literature review, data checks, implementation, verification and report preparation. The stage reports describe how the work was divided.

## Reproduce experimental metallicity and both MP tasks

Run these commands from the repository root using the same Python environment as the baseline above. The two MP downloads total about 261 MiB. The commands write results to a separate local directory.

```bash
py=final_project/.venv/bin/python
data=final_project/work/data
replay=final_project/work/four-replay
mkdir -p "$data" "$replay/inputs"
for task in matbench_expt_is_metal matbench_mp_gap matbench_mp_is_metal; do
  curl -fL "https://ml.materialsproject.org/projects/$task.json.gz" -o "$data/$task.json.gz" || exit 1
done
"$py" final_project/prepare_expt_metal.py "$data/matbench_expt_is_metal.json.gz" \
  --output "$replay/inputs/matbench_expt_is_metal.npz" --manifest "$replay/expt-metal.json"
"$py" final_project/prepare_mp.py --data-dir "$data" --output-dir "$replay/inputs" --report "$replay/mp.json"
for task in matbench_expt_is_metal matbench_mp_gap matbench_mp_is_metal; do
  "$py" final_project/train_property.py --task "$task" --input "$replay/inputs/$task.npz" \
    --output "$replay/runs/$task" || exit 1
done
```

Each task produces five compressed prediction files with official material IDs, true labels and predictions. For classification, the prediction is the probability that the material is a metal. Once you have all four raw datasets, run this independent check against the archived predictions.

```bash
final_project/.venv/bin/python final_project/verify_four_tasks.py --data final_project/work/data --runs final_project/runs
```
