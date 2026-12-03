# TECHNICAL_SPEC.md — Repository, assignment and grading contract

**Course:** STAT 335 final project, Fall 2026.  
**Role:** Stable technical and assignment requirements for the coding agent.  
**Companion files:** `COURSE_CONTEXT.md` (lecture reference), `PROJECT_ROADMAP.md` (living research plan and status).

## 1. Purpose and precedence

Build a reproducible, supervised soccer shot probability study, not a production service or web application. Follow the instructor's assignment and rubric first, then course practices, then group-agreed project choices. This specification includes recommended engineering conventions; distinguish those from explicit instructor requirements. The repository must be understandable to a grader and every group member. Keep code simple, readable, and inspectable. No unnecessary frameworks, dashboards, distributed jobs, or complex package hierarchy.

Read all three files before work. Work one milestone at a time and keep the roadmap current. Do not fabricate results, missing data, dataset coverage, model settings, citations, teammate contributions or verification. No final test access for development or model selection.

## 2. Assignment requirements (from supplied Canvas instructions)

### Deadlines and deliverables

- Group report PDF and reproducible analysis ZIP: **Thursday, December 3, 2026 at 11:59 p.m. Central**, 70 group points, one PDF and one ZIP per group. The getting-started guide says Wednesday, December 2; the graded assignment says December 3. Use the graded assignment for report/ZIP unless instructor clarifies. Verify the individual statement deadline separately; do not assume it was extended.
- Each person's contribution and learning statement. The supplied guide lists it with the earlier December 2 deadline; confirm current separate assignment.
- Group slide PDF: Tuesday, December 8, 2026 at 10:30 a.m. Central. Laptop showcase 10:30 a.m.–12:30 p.m. in BLOC 113; full-session attendance indicated by the supplied guide.
- Keep Homework 1 group, now Final Project Groups. No extra proposal/checkpoint/planning note submission required.
- Complete project: 100 points and 30% of course grade. Only the report/analysis 70-point rubric was provided; do not invent the remaining grading requirements.
- Canvas report assignment: https://canvas.tamu.edu/courses/470016/assignments/3278695 (provided by user; no live Canvas verification performed).

### Report obligations

Identify title, group, members; state regression/classification question, observation, target, predictors actually available when predicted, data collection/source, variable definitions/units, exploration, missingness, restrictions and limitations. Compare a simpler fitted baseline against a more complex model using at least two justified model classes. Use an appropriate time/group/repeated-observation split, protect final test from exploration/tuning/model selection/preprocessing fits, and fit learned preprocessing within each training fold. Use validation or CV within training/development. Justify metrics and any classification threshold; define the event. Fix workflow before final testing; report validation and test distinctly, compare consistently. Interpret results, errors, uncertainty, sensitivity and limitations with readable labeled plots/tables; do not rely on color alone; prediction/association is not causation. Cite sources. Document a meaningful independent check, outcome and any correction. Give an accurate AI-use statement. Unsupervised or simulation projects require discussion/agreement with instructor before starting; this is supervised prediction.

### Analysis ZIP obligations

Executed Python notebooks, supporting scripts, permitted data or usable acquisition instructions, README with execution order, dependencies, environment, random seeds, model settings, data version/download date. Use relative paths. Restart and run everything from a clean copy; confirm outputs match the report. Never share private information, credentials or restricted data. Have teammates able to explain choices; clean rerun by teammate recommended. No separate decision log is required by instructor, but maintain roadmap for collaboration and disclosure.

## 3. Rubric (70 points)

The following restates the supplied rubric with its full-credit evidence and point tiers. Organize submitted evidence so the grader can locate each criterion directly.

| Criterion | Full-credit evidence | Full / some gaps / major gaps / none |
|---|---|---|
| Question, data and exploration | Substantive question, observation, target, relevant predictors, suitability, source and collection context; focused EDA and consequential missingness, dependence or limitations | 10 / 8 / 4 / 0 |
| Model choices and implementation | Correct simpler fitted baseline and more complex model; at least two justified classes; rationale and important settings | 15 / 12 / 6 / 0 |
| Evaluation design | Appropriate split and validation units; preprocessing and tuning inside training folds; protect test and freeze workflow; justified metrics/threshold; fair comparison | 15 / 12 / 6 / 0 |
| Results and interpretation | Accurate results, answer question, meaningful error pattern, uncertainty, sensitivity and limitations; no unsupported causal claims | 10 / 8 / 4 / 0 |
| Reproducibility | Executed code, permitted inputs or acquisition instructions, environment, seeds/settings, clear steps and successful clean rerun without undocumented repairs | 10 / 8 / 4 / 0 |
| Checking work and AI transparency | Meaningful independently verified consequential calculation/result/claim; actual outcome, correction if needed and accurate AI statement | 5 / 4 / 2 / 0 |
| Written communication and sources | Coherent focused report, readable explained figures/tables, clear labels, outputs agree, data/borrowed material/external claims credited | 5 / 4 / 2 / 0 |
| **Total** | | **70** |

Major risks: leakage (especially test-driven feature/tuning decisions or unavailable predictors), using a dummy reference instead of a fitted baseline, unfair comparison, undocumented data acquisition, no meaningful error/uncertainty/sensitivity discussion, absent independent check or AI statement, unexecuted notebook outputs and report mismatch. A complex model does not need to win. Do not use every lecture method merely to demonstrate breadth.

## 4. Repository layout (agreed organizational direction)

```text
soccer-xg/
├── README.md
├── requirements.txt
├── .gitignore
├── context/
│   ├── COURSE_CONTEXT.md
│   ├── PROJECT_ROADMAP.md
│   └── TECHNICAL_SPEC.md
├── notebooks/
│   ├── 01_data_and_exploration.ipynb
│   ├── 02_evaluation_design.ipynb
│   ├── 03_model_implementation.ipynb
│   ├── 04_results_and_interpretation.ipynb
│   └── 05_verification.ipynb
├── scripts/
├── data/
│   ├── raw/
│   └── processed/
├── results/
├── figures/
└── report/
```

The instructor recommended separating notebooks by rubric criteria; the exact five filenames and numeric order are our choice. Evaluation design intentionally precedes fitting even though the rubric lists model choice first. Reproducibility and written communication apply across all notebooks and the report, not separate mandatory notebooks. All agent-context Markdown belongs under `context/`; root `README.md` is for human reproduction instructions. The repository can start with empty directories and valid notebook skeletons; add actual files only when necessary. Git does not track empty directories, so optional `.gitkeep` placeholders may be used.

`data/raw/`: immutable permitted source files or acquisition staging. `data/processed/`: deterministic cleaned shot data and partition artifacts. `scripts/`: reusable data loading, cleaning, feature construction and small shared helpers. `results/`: fold manifests, configurations, validation metrics, frozen model artifacts, test predictions and tables. `figures/`: report-ready plots. `report/`: final PDF/slide materials and optional source files. Keep intermediate artifacts simple; do not add extra nested directories unless actual size/organization requires them.

## 5. Notebook contracts and execution sequence

Write notebook explanations in terms of the project. Present general statistical ideas, such as the bias–variance tradeoff, directly and explain how they apply to xG. Keep lesson numbers, notes sections and routine course mappings in [COURSE_CONTEXT.md](COURSE_CONTEXT.md). When the implementation specifically follows a method or worked example from the notes, cite that source briefly, for example, “As we did in [specific notes], …” Continue crediting external sources where used.

Save every figure drawn by a notebook to `figures/` using a descriptive filename prefixed with the notebook number. Display it inline where the notebook discusses it.

Each notebook starts with title, rubric criterion/points, objective, inputs, expected outputs and brief methodology. End with actual findings, limitations and generated files. Explain why code exists and interpret relevant outputs adjacent to them. Use short, descriptive sections; do not dump huge raw tables. Do not store essential state only in a previous notebook's kernel. Fresh kernels run in numeric order, consuming explicit saved artifacts and shared helper code.

| Notebook | Inputs | Responsibilities | Expected outputs |
|---|---|---|---|
| 01 — Data and exploration (10 pts) | Raw data or documented acquisition; source metadata | Define task, document source/rights/collection/units, eligibility, target and availability, audit schema/joins, deterministic features, reserve final test by match/date **before EDA**, explore development only | Clean shot records, stable split manifest, development/test partition files or a safe equivalent, EDA tables/figures |
| 02 — Evaluation design (15 pts) | Development records and split manifest; no held-out outcomes needed | Verify disjoint chronological match groups; define shared forward folds, feature sets, fold-local preprocessing, event and metrics, threshold/calibration policy, tuning grid and selection rule | Fold assignments, feature/config specification, reproducible evaluation plan |
| 03 — Model implementation (15 pts) | Development only; fixed evaluation plan | Explain two model classes, fit/tune pipelines on same folds, record validation scores and complexity, finalize choices and refit fixed workflows on permitted development | Validation results, selected settings, frozen fitted pipelines or reproducible refit instructions |
| 04 — Results and interpretation (10 pts) | Frozen workflows/settings and untouched final test; saved validation results | Evaluate both models consistently, probability metrics/calibration, preplanned ablation and errors, uncertainty/sensitivity, practical interpretation and limitations | Test predictions and comparison tables, figures and narrative; no tuning |
| 05 — Verification (5 pts) | Saved predictions, actual records, source features and frozen configs | Independent calculation/verification, compare with original outputs, split/feature timing checks, actual outcome/correction, AI-use statement | Documented checks and disclosure; evidence of clean run as available |

The instructor's reproducibility (10 pts) and written communication (5 pts) criteria are satisfied by executed notebooks, clean run, README, actual results and report. Every notebook should show clearly which criterion it addresses.

## 6. Scripts vs notebooks

Scripts implement reusable mechanics; notebooks present statistical reasoning and experiments. Keep the major fitting, validation, metrics and interpretation visible in notebooks (rather than hiding them in opaque scripts). Extract repetitive or testable mechanics when needed. Possible filenames, not required until useful:

- `scripts/load_data.py`: reproducible acquisition or parsing of raw provider event records; documented source/version and stable IDs; no credentials in repo.
- `scripts/preprocess.py`: mechanical eligibility, schema checks, flattening, joining and deterministic cleaning, with row counts and missingness audit.
- `scripts/features.py`: pure shot geometry, immediate context, and optional time-safe prior-event features. Avoid functions that silently learn on all data or mutate unrelated state.
- `scripts/utils.py`: only if genuinely shared functions accumulate (e.g. project path helpers); avoid premature abstraction.

Functions should have clear parameters/return values, small docstrings and assertions for critical assumptions. Data cleaning must not silently delete rows or impute missing outcomes. Fit learned transformations in the modeling pipeline, not as a globally run preprocessing script. Scripts must not depend on notebook globals. Imports should use an explicitly documented root convention, not hardcoded user paths. Prefer plain Python functions over classes unless a scikit-learn-compatible transformer is necessary.

## 7. Data and artifact contracts (proposed names, finalize after discovery)

Use simple CSV/Parquet/JSON where practical; choose Parquet only if dependency and permissions justify it. These are example file contracts rather than an obligation to produce every file:

| Artifact | Suggested path | Required contents / rule |
|---|---|---|
| Source manifest | `data/raw/source_manifest.json` or README | Source/version/download date, competitions/seasons, acquisition and rights |
| Development shots | `data/processed/development.csv` | Stable shot and match ID, dates/order, target and allowed feature inputs |
| Test shots | `data/processed/test.csv` | Reserved once, same schema; not loaded for development exploration/model selection |
| Split manifest | `data/processed/splits.csv` | Match ID, date, partition and reproducible rule; no target needed |
| Feature dictionary | Roadmap or small tracked table | Feature/source field, units, availability, missingness, allowed use; no invented provider names |
| Fold manifest | `results/folds.csv` | Development match ID and fold role for each forward validation split |
| Evaluation plan | `results/evaluation_config.json` | Event, feature sets, metrics, pipeline settings/grid, folds/seed, selection rule |
| Validation table | `results/validation_metrics.csv` | Model, feature set, fold/aggregate, metric names and actual values |
| Frozen models/settings | `results/` | Selected pipeline settings, feature order, version/seed and optional joblib files; no test-derived choices |
| Test predictions | `results/test_predictions.csv` | One row per shot/model with stable ID, actual goal label and probability; align exactly across candidates |
| Test metrics | `results/test_metrics.csv` | Actual final metrics and population/counts, separate from validation |
| Report figures | `figures/` | Named, labeled, reproducible plots; not illustrative results presented as actual |

Do not assume data exists at these paths yet. Save only artifacts actually needed for handoffs. Record exact filenames and generation order in README/roadmap. Use natural keys to align predictions and observations; verify uniqueness and joins, finite probabilities in [0,1], correct label mapping and identical evaluation cohorts. Do not serialize credentials/private data; do not load untrusted pickle/joblib files. If data rights prohibit redistributing transformed rows, provide acquisition/generation instructions instead; check rights for predictions or other derived data as needed.

## 8. Statistical safeguards and acceptance checks

- Declare the target and prediction timestamp. Current-shot outcome, provider current-shot xG and post-contact information are forbidden predictors. Previous events must be genuinely earlier and available. If prior xG is model-generated, ensure fold-safe out-of-sample/forward prediction, or defer.
- Mechanical schema and eligibility checks may occur before holdout, but reserve final test before modeling-guiding EDA. Do not look at final-test labels/distributions or performance to select scope/features. Notebook 01 saves split; Notebook 02 does not replace it based on results.
- Chronological match-disjoint train/validation/test partitions and forward folds; verify no match overlaps and training dates precede validation dates; resolve date ties consistently. Do not naively call row-level TimeSeriesSplit if it can cut a match. Match membership is the minimum clustering unit; acknowledge remaining team/time dependence.
- Fit learned imputation, scaling, categorical vocabulary, feature selection, calibration, resampling, and models inside permitted training folds using Pipeline/ColumnTransformer or equivalent. Preserve natural event prevalence for probability estimation. Handle unseen categories explicitly. Keep deterministic per-shot transforms separate from learned transforms.
- Same eligible rows, fold IDs and primary metric for comparisons. Document scoring convention and probability column. For log loss, record clipping convention if independently calculating; for binary Brier use one-column mean squared probability error unless explicitly noted. Do not call AUC a calibration metric. Threshold not required for pure probability estimation; justify any used cutoff within development.
- Freeze feature list, preprocessing, hyperparameters, decision rules, optional calibration and model selection before final test. Test is used for final evaluation and descriptive interpretation, not tuning. Predeclare sensitivity analyses; if unexpected bug requires a correction, document effects and avoid pretending repeated test-driven changes are independent evaluation.
- Independently verify at least one consequential result (e.g., geometry from raw coordinates and separately computed Brier/log loss on saved predictions). Compare exact matching rows and conventions; include values and discrepancy/correction. Split overlap assertions support, but alone may not constitute a meaningful independent numerical check. Teammates should understand the verification.

## 9. Environment and execution

Use Python with NumPy, pandas, Matplotlib, scikit-learn, SciPy, Jupyter; statsmodels/joblib only if needed (joblib for model artifacts if chosen). Add provider libraries or Parquet engine only once justified. Record actual Python and package versions from the successful environment; do not invent pinned versions or claim an environment was tested when it was not. A virtual environment and standard pip are sufficient.

Illustrative setup (adapt to actual requirements and platform):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Choose and document a consistent project-root resolver, because Jupyter kernels commonly start in `notebooks/`. Example for notebooks launched from the root or notebook directory (not executed):

```python
from pathlib import Path
import sys
ROOT = Path.cwd()
if ROOT.name == 'notebooks':
    ROOT = ROOT.parent
assert (ROOT / 'context' / 'TECHNICAL_SPEC.md').is_file()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'
```

Use project-relative inputs and outputs, never absolute hardcoded user paths. Create output directories as needed. The above is one simple approach, not an additional dependency. README must state launch location and exact order. Once code exists, run each notebook in a fresh kernel in order (manually Restart and Run All or via `jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_and_exploration.ipynb`, then each of 02–05). Verify actual clean-run commands and no hidden state; retain outputs in submitted notebooks. Set seeds for estimators, sampling, folds where stochastic, permutation and bootstrap. Record dates for deterministic temporal splitting. Use compact reasonable grids; avoid unnecessary heavy computation.

Suggested `.gitignore` initial policy:

```gitignore
.venv/
__pycache__/
*.pyc
.ipynb_checkpoints/
.DS_Store
.env
data/raw/*
!data/raw/.gitkeep
data/processed/*
!data/processed/.gitkeep
*.joblib
*.pkl
```

Git ignore is not a submission policy: ZIP still needs permitted inputs or usable acquisition instructions. Keep code, documentation and small permitted results/configs trackable. Do not commit secrets or restricted data. Do not ignore final report/figures automatically if group needs them tracked.

## 10. README, report and final deliverables

### README minimum contents

Project title and actual group members; research question/event/prediction moment; data source, documentation, version/date, attribution/permissions, acquisition paths; environment/Python/versioned dependencies; exact execution order, root path convention, seeds/settings/folds and expected generated files; where to find figures and outputs; actual clean-run confirmation and limitations. Distinguish installation requirements from optional tools. If data cannot be shipped, instructions must be sufficient to recreate permitted inputs. Do not claim every teammate ran the code unless true.

### Report PDF outline

1. Title, group, members, research question and motivation.
2. Data/observation, target, eligibility, predictor availability, data source/collection, units, restrictions, dependence and development-only exploration/missingness.
3. Evaluation design: split/folds, pipeline boundaries, metrics and threshold, fixed comparison and selection rule.
4. Model choices: logistic and random forest rationale/settings or agreed alternatives; contextual feature-group experiment.
5. Results: separate validation and final test tables; calibration/importance/error patterns; answer primary and secondary questions; uncertainty/sensitivity and limitations. Use actual numbers and figures with axes/units, counts and non-color-only distinctions.
6. Independent check with actual inputs/result and corrections, if any.
7. Discussion and sources, AI-use transparency. Explain predictive associations and practical implications without causal overstatement.

Cite source provider and documentation, borrowed code/figures, relevant external claims and course material as appropriate. No unnecessary bibliography of classroom datasets. A statement of AI use should describe actual assistance (brainstorming/context generation has already occurred), code/text if applicable, actual human review and independent verification. No invented claim of full manual checking. Individual contribution statements must be each member's truthful work and learning.

### Submission audit (check only with evidence)

- [ ] Group/member names, question, observation, target/event, timing and population stated.
- [ ] Source, collection, units, license/use, missingness and dependence documented.
- [ ] Test reserved before exploration; no match overlap or temporal leakage; folds and preprocessing verified.
- [ ] Two justified fitted model classes and settings; same splits and metrics; justified threshold policy.
- [ ] Workflow frozen before test; validation and final test scores separate and accurate.
- [ ] Results answer question; meaningful error pattern, uncertainty, sensitivity and limitations discussed.
- [ ] Figures/tables readable, labeled and based on real outputs; no causal overclaims.
- [ ] Consequential independent verification with actual result and correction if needed; honest AI disclosure.
- [ ] Executed rubric-aligned notebooks, scripts, permitted data/access instructions, relative paths, environment, seeds, settings and versions included.
- [ ] Clean run from a fresh copy confirmed; report PDF matches actual outputs; ZIP reviewed for missing files/secrets/restricted content.
- [ ] Group submission uploaded as one PDF and ZIP; individual statements and slide/showcase obligations confirmed separately.

## 11. Source basis and limits of this specification

Assignment text and grading tiers above are based on the user-supplied Canvas instructions and earlier getting-started guide. The five-notebook arrangement follows the user's report of the instructor's recommendation. Folder names, suggested scripts/artifacts, commands and xG-specific checks are our design decisions, not additional instructor mandates. The dataset, exact feature schema, package versions, model settings, dates, outputs and group membership have not been finalized. The context files are planning/reference documents, not executed analysis or evidence of completed project work.
