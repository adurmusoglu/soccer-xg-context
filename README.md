# Soccer xG and Shot Context

Ali Durmusoglu and Fikret Isik

This project estimates the probability that a soccer shot becomes a goal using information available at shot contact. It compares logistic regression and random forest on **28,764 non-penalty shots** from the 2015/16 Premier League, La Liga, and Serie A. Each model is fit with distance and angle alone and with additional shot, pass, and defender information. [Analysis report source](reports/XG_Context_Report.tex)

## Main results

Adding context reduced held-out log loss by **0.0226** for logistic regression and **0.0227** for random forest. Both 95% paired match-bootstrap intervals exclude zero. With context included, the forest's advantage was only **0.0019**, with an interval of **−0.0006 to 0.0042**.

| Workflow | Validation log loss | Test log loss | Test Brier score |
|---|---:|---:|---:|
| Logistic · location | 0.2806 | 0.2872 | 0.0825 |
| Logistic · location + context | 0.2583 | 0.2646 | 0.0756 |
| Forest · location | 0.2794 | 0.2854 | 0.0823 |
| Forest · location + context | 0.2580 | 0.2627 | 0.0749 |
| Goal-rate reference | 0.3175 | 0.3259 | 0.0902 |
| StatsBomb xG | — | 0.2559 | 0.0729 |

The test covers seven weeks of one season. The confidence intervals describe match-level sampling variation for fixed models. The league residuals are exploratory. [Test scores](results/test_metrics.csv) · [Bootstrap intervals](results/04_bootstrap_differences.csv) · [Test calibration](figures/04_test_calibration.png) · [ROC curves](figures/04_test_roc.png)

## Reproduce the analysis

Use **Python 3.11** and run from the repository root. Allow about **3.4 GB** for the raw event JSON, plus space for the environment and outputs. The first run needs internet access for the packages and StatsBomb data.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check

python scripts/download_data.py
python scripts/build_dataset.py

for xg_notebook in notebooks/0[1-5]_*.ipynb; do
  python -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=600 "$xg_notebook"
done
```

On Windows PowerShell, create and activate the environment with `py -3.11 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`. Run the same install and data commands, then open notebooks 01–05 in order, select the `.venv` kernel, and run each notebook from a fresh kernel. The scripts and notebooks use local paths relative to the repository.

The downloader verifies each JSON file against the pinned Git blob hash and reuses valid files on reruns. It writes `data/raw/statsbomb/` and a source manifest with the commit, acquisition date, competitions, seasons, and match IDs. For an optional coverage check, run `python scripts/load_data.py` after download.

| Step | Main outputs |
|---|---|
| Build dataset | Local `data/processed/development.csv`, `test.csv`, `splits.csv`, and `eligibility_log.csv` |
| [01 · Data and exploration](notebooks/01_data_and_exploration.ipynb) | `results/01_context_goal_rates.csv` and three `figures/01_*.png` figures |
| [02 · Evaluation design](notebooks/02_evaluation_design.ipynb) | `results/folds.csv` and `results/evaluation_config.json` |
| [03 · Model implementation](notebooks/03_model_implementation.ipynb) | `results/validation_metrics.csv`, `results/selected_workflows.json`, local `results/frozen_workflows.joblib`, and `figures/03_validation_calibration.png` |
| [04 · Results and interpretation](notebooks/04_results_and_interpretation.ipynb) | `results/test_metrics.csv`, `results/04_bootstrap_differences.csv`, four `figures/04_*.png` figures including test ROC, and local `data/processed/test_predictions.csv` |
| [05 · Verification and AI use](notebooks/05_verification.ipynb) | Independent checks of the scores, predictions, split, shot geometry, and intervals, plus the AI-use statement |

Notebook 04 verifies the fitted bundle and development-data fingerprints before scoring. If the bundle is missing or its fingerprint differs, regenerate it by running notebook 03. The [pinned requirements](requirements.txt) cover the scripts and notebook execution.

The commands above passed in a clean copy on macOS with Python 3.11.14. The run reused the raw JSON after verifying all 1,144 source files against their pinned hashes. It rebuilt the processed tables, executed all five notebooks, and reproduced the saved predictions, scores, and confidence intervals to numerical precision.

## Data and evaluation

We use all **380 matches per league** from the 2015/16 Premier League, La Liga, and Serie A. That provides three complete domestic schedules in the same season. Ligue 1 has 377 of 380 fixtures in that release. The available World Cup and Euro editions cover shorter international tournaments in different years.

The project first acquired StatsBomb Open Data on **December 3, 2026**, at commit `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`. The 1,140 event files contain **3,962,866 events** and **29,074 recorded shots**. We excluded 309 penalties and one shot outside the coordinate grid, leaving **28,764 eligible shots**. Goal outcomes are coded as `goal = 1` when a shot scores and `0` otherwise. [Pinned source](https://github.com/hudl/open-data/tree/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb) · [Event specification](https://github.com/hudl/open-data/blob/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/doc/Open%20Data%20Events%20v4.0.0.pdf)

| Partition | Dates | Matches | Shots |
|---|---|---:|---:|
| Development | Aug. 8, 2015–Mar. 20, 2016 | 903 | 22,737 |
| Reserved test | Apr. 1–May 17, 2016 | 237 | 6,027 |

Validation uses expanding training windows and later matches in January, February, and March 2016. Each match stays together. Imputation, encoding, and scaling are fitted inside each training fold. Settings are selected by pooled validation log loss, with exact ties resolved by the saved grid order. The selected logistic models both use `C=0.1`. Both forests use 200 trees and seed 42. The location forest uses depth 6 and minimum leaf size 25, and the contextual forest uses depth 12 and minimum leaf size 10. The 2,000 paired test bootstrap resamples use seed 42. [Evaluation plan](results/evaluation_config.json) · [Selected workflows](results/selected_workflows.json)

### Predictor groups

| Group | Predictors |
|---|---|
| Location | Distance to the goal center `(120, 40)` and angle between the posts, measured at the shot start on StatsBomb's 120 × 80 pitch |
| Shot context | Body part, technique, shot type, first-time shot, one-on-one, and open-goal flags |
| Earlier pass | Assist type and pass height |
| Defensive positioning | Defenders in the shooting cone, keeper in the cone, and keeper distance to goal center. The cone is the triangle formed by the shot and both posts. Missing keeper values are handled within the fold. |

The model uses `goal` as its target and reserves StatsBomb xG for benchmarking. `Lob` is pooled into `Normal` because the definition uses ball flight after contact. Provider play pattern and pressure tags are exploration fields because they can depend on later events.

## Data use and attribution

**Data source: StatsBomb.** The agreement permits research use, restricts redistribution of the data, and prohibits commercial exploitation of the data and derived analysis. Keep the raw JSON and row-level exports local. Use the acquisition script to rebuild the dataset locally. Include StatsBomb credit and its logo when sharing the analysis. [Public Data User Agreement](https://github.com/hudl/open-data/blob/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/LICENSE.pdf) · [StatsBomb Media Pack](https://statsbomb.com/media-pack/)
