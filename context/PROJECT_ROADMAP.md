# PROJECT_ROADMAP.md — Soccer expected goals (xG) research project

**Status:** Notebooks 01–05, README, pinned dependencies and the clean rerun are complete. Group review of the AI statement, the report PDF and the analysis ZIP are pending.

**Role:** Living project state, to be maintained by the coding agent and group.  
**Companion files:** `COURSE_CONTEXT.md` (stable lecture reference); `TECHNICAL_SPEC.md` (assignment, rubric, structure and technical contracts).

## 0. Instructions for the agent maintaining this file

Read all three context files at the beginning of each working session. Work iteratively on one small, testable milestone at a time. Do not jump from planning into full implementation or finalize research decisions without the group's agreement. Keep the implementation simple; the purpose is statistical learning, not an application.

After every substantive change, update this file in the same change set:

- Mark milestones complete only when their evidence exists. Record exact paths, actual row counts, split dates, settings and metrics once verified; until then use `TBD`/pending, never made-up numbers.
- Record what was decided, why, what alternatives were rejected, which notebooks/scripts were changed, what tests/checks were actually run, and the next actionable task. Include blockers and any effects on the evaluation boundary.
- Preserve previous decisions in the dated decision log when revising them; do not silently rewrite history. Move rejected ideas to deferred/rejected, not delete them as though they never existed.
- Separate **confirmed** decisions from **provisional** recommendations and **optional** ideas. Ask the group before expanding scope or changing the task. Treat changes to eligibility, features, metrics, or models after final testing as threats to honest evaluation; document any necessary corrections and do not present tuned-on-test results as untouched.
- Never mark an independent check or clean rerun complete unless it was actually performed. Do not imply a teammate verified work unless they did. Record AI assistance as it occurs so the final disclosure is accurate.

## 1. Project motivation and questions

### Confirmed direction

We are developing a shot-level expected goals (xG) model using historical soccer event data. The main purpose is to study which spatial and contextual information helps predict whether an individual shot becomes a goal, not simply reproduce an existing professional model. The project must be a supervised classification/probability estimation study, with a simple fitted baseline and a more flexible model.

**Working primary question:** How accurately can we predict the probability of a soccer shot resulting in a goal using information about the shot available at the time it is taken?

**Working secondary question:** How much do contextual variables improve xG predictions beyond shot location alone?

Other related questions, conditional on data availability and time:

- Which shot characteristics are most informative for prediction? Are the conclusions consistent across logistic regression, feature-group ablation and held-out permutation importance?
- Does a nonlinear model improve probability forecasts over logistic regression when supplied identical information?
- Which types of shots are over- or underestimated, and are predicted probabilities calibrated?
- Does recent attacking activity (operationalized as observed preceding events rather than an undefined psychological construct) improve shot conversion estimates beyond spatial and immediate contextual features?

A useful practical motivation is to help coaches understand what characterizes higher-quality chances. Do not claim that an intervention to create a particular kind of chance will causally increase scoring based on feature importance or observational associations. We model **conversion conditional on a shot having occurred**, not how often tactics create shots or the probability of scoring within a possession. Recent attack activity could predict shot creation better than conversion; test rather than assume its predictive value.

### Provisional task contract (finalize after inspecting source documentation)

| Item | Current plan / state |
|---|---|
| Observation | One eligible recorded shot |
| Unique key | `(match_id, id)` using the provider's event UUID |
| Grouping | Match ID; shots within a match are dependent; team/competition/season may also matter |
| Target | `goal = 1` when eligible shot recorded as a goal; `0` for eligible non-goals |
| Prediction moment | Immediately before or at shot contact, before ball trajectory/outcome is known; define precisely after field audit |
| Prediction population | Future matches in selected competition(s) under the provider's recording conventions; TBD |
| Eligibility | Non-penalty, non-shootout shots with a mapped outcome and on-pitch location: 28,764 of 29,074. Blocked shots and direct free kicks kept. Own goals are not Shot events. See `data/processed/eligibility_log.csv` |
| Data source | StatsBomb Open Data, complete 2015/16 Premier League, La Liga and Serie A seasons |
| Test split | Matches on/after 2016-04-01: 237 matches, 6,027 shots. Development: 903 matches, 22,737 shots. Match IDs in `data/processed/splits.csv` |
| Validation | Forward-in-time match-grouped folds within development; exact plan TBD |
| Simple fitted model | Logistic regression; proposed |
| More flexible model | Random forest classifier; proposed |
| Primary metric | Log loss; proposed, because xG is a probability forecast |
| Secondary metrics | Binary Brier score, calibration, ROC-AUC; optional average precision; proposed |
| Threshold | No operational binary cutoff anticipated; explain why. Any demonstration threshold fixed/selected within development only |
| Independent check | Reconstruct shot geometry and/or probability scoring metric independently; actual check and outcome pending |
| Benchmark | Provider xG only as a separate external comparison if available and appropriate, never as current-shot predictor |

## 2. Data discovery — completed December 3, 2026

Find and compare accessible, documented shot-level sources. Do not assume a repository has the required fields based on its name or a third-party description. Start with StatsBomb Open Data as a candidate, and consider alternatives if necessary. Confirm source version or commit/date, access method, license/usage restrictions, documentation and attribution; use only permitted data. Do not scrape prohibited sources or bundle restricted data. Make a small reproducible acquisition/inspection prototype before choosing a large dataset.

For each candidate document:

| Candidate | Source/version | Competitions/seasons | Matches/shots | Spatial fields | Context fields | Event history | Existing xG | Missingness/coverage | Rights/access | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| StatsBomb Open Data | `hudl/open-data` commit `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb` | Premier League, La Liga and Serie A, 2015/16 | 1,140 matches, 29,074 shots, 3,962,866 events | 120 × 80 start coordinates, goal center `(120, 40)`, posts `(120, 36)` and `(120, 44)` | Body part, technique, type, pressure, key passes, shot freeze frames | Full original files in provider index order | Present in event JSON, excluded as a current-shot predictor | 28,803 shot freeze frames and 20,796 verified key passes. Video coverage flags and one off-grid shot documented. | Noncommercial research with attribution and logo for shared analysis. Keep source rows local. | Selected. See [README](../README.md) for comparison, counts, timing and terms. |

Inspect the actual schema and field meanings. Determine which competitions have consistent event and contextual data, whether match date/ID and event order are reliable, and whether enough goals and matches exist to support chronological evaluation. Check whether optional freeze-frame data have unequal availability across leagues/seasons and whether they represent positions at shot contact. Avoid combining sources with incompatible coordinate definitions or recording criteria without a defensible harmonization plan.

**Exit criteria:** chosen and documented source(s); mechanically verified load; observed schema; preliminary row/match coverage; explicit coordinate convention; eligible outcome categories; available-at-shot feature audit; data rights; feasible time/group split. Keep modeling-guiding exploration on development after reserving the test. No model fitting until this milestone is met.

## 3. Feature design — proposed, not a commitment

Use a small feature dictionary, including source field(s), type, unit, timing, missingness semantics and transformation. Include only features that exist in chosen data and are genuinely available at the declared moment. Preserve raw fields needed to audit feature calculations and keep IDs for linking, not necessarily as predictors.

### S: Spatial (core)

- Raw x/y shot coordinates, converted/oriented according to the source's documented pitch convention.
- Distance from shot to goal center and angle subtended by the posts. Use correct goal width in the same coordinate system; a normalized provider pitch is not automatically 105 x 68 meters. If converting to a standardized metric pitch, describe the assumed dimensions and units, not actual stadium dimensions.
- Optionally lateral distance from center and penalty-area flag, if useful; avoid redundant geometry without reasoning.

For goal center `(L, W/2)`, distance is `hypot(L-x, W/2-y)` in a consistent geometry. The angle is between vectors from the shot to the two goalposts (dot product and norm or `atan2(abs(cross), dot)`); handle zero-length vectors and invalid locations. Test a centered shot, off-center shot, and known example. Preserve source coordinate units and direction. Do not include ball end location, target placement after contact or shot outcome as predictors.

### C: Immediate context (core if available)

Candidate groups: body part, technique, open play/set piece/rebound, assist type (cross, through ball, etc.), defensive pressure, goalkeeper/defender positions, one-on-one/open goal, match minute and score before shot. Treat source flags as false only if documented; otherwise distinguish unknown/missing. Some descriptors are observed retrospectively and may encode post-contact knowledge; audit individually, not by name alone. Link prior assist events using stable keys and check the join. Avoid high-cardinality player/team IDs unless explicitly justified by the prediction population. Do not include the current provider xG or any outcome-derived attribute.

### T: Temporal context / recent attacking activity (optional extension)

The group expressed interest in preceding 15–30 minutes of play to account for momentum. Start with simpler, auditable features using same-match, strictly earlier events:

- Own and opponent shot counts in prior 15 and 30 match minutes (possibly 5 minutes in sensitivity analysis).
- Time since previous shot; recent goals or score differential before current shot if permitted by the prediction-time definition.
- Recent attacking events or possession proxies only if definitions and timestamp coverage are reliable.
- Cumulative xG of **preceding** shots for each team over a fixed window, only if its provenance and availability are defensible.

For a shot at time `t`, use prior events in `[t-window, t)` with event sequence resolving ties only if documented. Reset within match; use consistent elapsed match-time convention across periods/stoppage time; never roll across unrelated games. Early-match windows are shorter: record exposure or use a stated rule. Distinguish no prior shots (count/sum zero) from missing event history (unknown). Independently verify multiple windows against the original event list, including first shot, same timestamp, halftime and match boundaries.

Prior xG safeguard: provider values for earlier shots may be allowed only if computed from information available at those shots and appropriate for the intended setting; disclose dependency on an external model and prefer a no-provider-xG primary analysis. Using current-shot provider xG is not allowed as a predictor. If constructing prior xG from our own first-stage model, generate development features with genuinely out-of-fold/forward predictions that respect match/time boundaries and refit on permitted training data for validation/test; a naive full-development fit predicting its own training shots is not acceptable. Any stacked workflow must be fold-safe across stages. If this is too complex, use previous shot counts or locations instead, or defer temporal xG entirely.

### Feature sets for fair comparisons

| Feature set | Definition | Role |
|---|---|---|
| S | Spatial only | Core reference |
| S+C | Spatial + immediate context | Core comparison |
| S+C+T | Spatial + immediate + temporal context | Optional, subject to coverage and time |

Compare feature sets on identical eligible rows, split IDs and fold assignments. If a contextual field is missing for many observations, use a documented common-cohort/imputation approach or a separate coverage-restricted experiment with a matched baseline. Do not confuse a changed sample with incremental feature value.

## 4. Proposed modeling experiment

| ID | Model class | Feature set | Status |
|---|---|---|---|
| A | Logistic regression | S | Proposed core |
| B | Logistic regression | S+C | Proposed core |
| C | Random forest | S | Proposed core |
| D | Random forest | S+C | Proposed core |
| E | Logistic regression | S+C+T | Deferred optional |
| F | Random forest | S+C+T | Deferred optional |

The primary comparisons are A vs B and C vs D (incremental context), and A vs C and B vs D (model complexity under identical information). Use a common event definition, observations, split and metric. A development prevalence-only predictor is an optional sanity reference, not the required fitted baseline. Additional models (LDA/QDA, Naive Bayes, KNN, nonlinear logistic) are optional and should not displace the core analysis.

Logistic regression: explain log-odds, Bernoulli likelihood and conditional coefficients; decide penalty/encoding/scale and validation grid. Random forest: explain CART, bootstrap aggregation, random features, averaging, depth and leaf size. Use fold-fitted preprocessing pipelines. Do not apply automatic class balancing solely because goals are rare: probability quality under natural prevalence is the aim. Final grids, seeds, selection/tie rule and calibration policy must be fixed in development and recorded before final test.

## 5. Evaluation and interpretation plan

Reserve the final chronological match-level holdout before outcome-guided EDA. Use forward match-level validation splits in development; confirm all shots from each match stay together and no future matches train a model evaluated on earlier matches. Record dates, match IDs, shot counts and class support by split/fold. Fit learned transforms, tuning and any calibration only within permitted development data. Use the same validation folds for all candidates. Refitting after selection means fitting the fixed pipeline to development, not test. Earlier events in a held-out match may be used as historical predictors when actually known before the shot, not to retrain the model.

Primary metric proposed: average log loss. Supplement with one-column binary Brier score, calibration plot with bin counts, ROC-AUC and optionally average precision. Define event and whether a threshold is relevant. Compare validation and test tables separately. Report improvement in log loss as `loss_spatial - loss_context` (positive is improvement) and optionally relative improvement with denominator stated. No accuracy competition; if context or forest does not help, that is a legitimate finding.

Interpretation priorities:

1. Training EDA: counts, goal prevalence, missingness, shot maps, conversion by distance/angle/body part/pressure with denominators; identify dependence and coverage limitations.
2. Model comparison: clear table of four core workflows (and optional extensions only if completed); explain complexity, generalization, calibration and uncertainty.
3. Feature contribution: group ablation is the primary comparison for contextual information. Conditional logistic coefficients and held-out permutation importance complement it. Correlated features can substitute for each other; impurity importance is not causal or held-out evidence. Use development for decisions; test interpretation only after locking.
4. Error patterns: predeclare meaningful groups (e.g., headers, distance bands, shot type), compare observed and mean predicted goals, per-group loss and counts; avoid overinterpreting small groups.
5. Uncertainty/sensitivity: paired match-level bootstrap of held-out loss differences if appropriate (conditional on fitted models; acknowledge dependence across matches), fold variability, and a small prespecified sensitivity check (e.g. feature window or penalty policy). Do not treat shots as fully independent for uncertainty or tune on test.
6. Optional practical example: a selected held-out match using actual predicted shot probabilities; sum xG for each team and compare recorded goals; explain expected goals is an expectation, not a guarantee. Shot maps comparing supported contextual scenarios may be useful. Do not extrapolate to impossible/unobserved feature combinations or imply causal tactical prescriptions.

## 6. Work sequence and progress tracker

The execution order corresponds to `TECHNICAL_SPEC.md`. Milestones are work-state markers, not extra instructor submissions.

| Milestone | State | Main evidence/output |
|---|---|---|
| 0. Choose general project direction | Complete | Conversation decision: shot-level xG with context question |
| 1. Establish repository/context skeleton | Complete | Repository, notebook skeletons and three context files present |
| 2. Discover and inspect datasets | Complete | README comparison and coverage audit, `scripts/download_data.py`, `scripts/load_data.py`, and local `data/raw/statsbomb/source_manifest.json` |
| 3. Freeze task/eligible population and feature timing | Complete | Eligibility rules and feature dictionary in README |
| 4. Prepare shot dataset and reserve test | Complete | `scripts/build_dataset.py` → `data/processed/{development,test,splits,eligibility_log}.csv`; disjoint-partition assertions pass |
| 5. Conduct development-only EDA | Pending | Notebook 01, tables and plots |
| 6. Finalize evaluation plan | Complete | Executed notebook 02, `results/folds.csv`, and `results/evaluation_config.json` define the predictor lists, folds, preprocessing, tuning and scoring. |
| 7. Fit and validate core logistic/forest workflows | Complete | Executed notebook 03, `results/validation_metrics.csv`, `results/selected_workflows.json` and the local `results/frozen_workflows.joblib` bundle. |
| 8. Decide whether temporal extension is feasible | Pending, before test | Document accept/defer; fold-safe implementation if approved |
| 9. Freeze and evaluate final workflows | Complete | Executed notebook 04, `results/test_metrics.csv`, `results/04_bootstrap_differences.csv` |
| 10. Interpret errors, calibration, importance, uncertainty | Complete | Notebook 04 match-bootstrap comparisons, calibration, same-model context error plot and descriptive league analysis. |
| 11. Independent verification and AI disclosure | Complete (AI statement needs group review) | Executed notebook 05 verifies test scores, raw shot geometry, split and predictor alignment, frozen probabilities and four bootstrap intervals. Includes the human calculator check and draft AI statement. |
| 12. Clean rerun and report/ZIP | In progress | Finalized README and pinned dependencies. A clean run reproduced the analysis artifacts. The report and ZIP are pending. |
| 13. Individual statement and slides/showcase | Pending | Individual truthful statement; group slides; verify deadlines |

Suggested minimal viable scope: one well-documented competition or consistent multi-competition cohort, two core model classes, two feature sets, rigorous match/time evaluation, meaningful probability metrics and clear interpretation. Do not wait for perfect contextual or freeze-frame coverage if a narrower question still meets rubric. Optional temporal features or extra models may be deferred explicitly.

## 7. State fields to fill as work progresses

```text
Chosen data source/version/download date: StatsBomb Open Data, 4b73468fc5b0f1950f9f66fada70ad3a4f9327cb, 2026-12-03
Source documentation and rights: README.md links to the official event specification and agreement
Group/members: Group 18 — Ali Durmusoglu and Fikret Isik
Competitions/seasons and inclusion criteria: All 380 fixtures each in 2015/16 Premier League, La Liga and Serie A
Coordinate convention: StatsBomb 120 × 80, goal center (120, 40), posts (120, 36) and (120, 44)
Raw rows/matches/shots: 3,962,866 events / 1,140 matches / 29,074 shots
Eligible rows/matches/goals: 28,764 shots / 1,140 matches; development goals 2,112 (test outcomes not summarized)
Feature dictionary location: README.md and notebook 02 section 3. Spatial has 2 predictors; spatial plus context has 13. Play pattern and provider pressure are exploration-only due to contact timing.
Development/test dates and match counts: development 2015-08-08 to 2016-03-20, 903 matches; test 2016-04-01 to 2016-05-17, 237 matches
Validation fold definitions: Expanding training windows and January, February, March 2016 validation months. Training matches 528, 668, 798. Validation matches 140, 130, 105; shots 3,543, 3,284, 2,572; goals 364, 294, 249. See results/folds.csv.
Primary metric and threshold policy: Pooled shot-weighted validation log loss. Report per-fold scores, binary Brier score and fixed-bin calibration. Evaluate probabilities directly.
Model settings/seed/selection rule: Logistic regression C 0.1, 1, 10 with lbfgs. Random forest 200 trees, seed 42, depth 6, 12 or unlimited, minimum leaf size 25, 10 or 5 (72 candidate fits). Each model and feature set minimizes full-precision pooled validation log loss. Exact ties use the simpler-first grid order.
Frozen workflow identifier or commit: results/selected_workflows.json records the four workflow IDs, selected settings, versions and SHA-256 of results/frozen_workflows.joblib.
Actual validation results: 9,399 validation shots. Selected pooled log losses are 0.280589 (logistic spatial), 0.258254 (logistic with context), 0.279436 (forest spatial), and 0.257953 (forest with context). See results/validation_metrics.csv for fold scores and Brier scores.
Actual test results: 6,027 shots, 604 goals. Test log loss: logistic location 0.2872, logistic + context 0.2646, forest location 0.2854, forest + context 0.2627, goal-rate reference 0.3259, StatsBomb xG 0.2559. Context gain about 0.0226 (95% match-bootstrap interval about 0.017 to 0.028); forest vs logistic 0.0019 (interval includes 0). Supplemental test AUC: 0.799 for logistic + context, 0.804 for forest + context, 0.816 for StatsBomb xG.
Main findings and limitations: Context improves both workflows. The class comparison is uncertain and StatsBomb xG has lower test log loss. The contextual forest underpredicts in its highest bin (64 shots). The test covers one season and match intervals are conditional on the frozen workflows. League residuals are exploratory.
Independent check result: Notebook 05 reproduced log loss and Brier for all six predictors, shot geometry for eight raw events, all saved predictions and four paired bootstrap intervals. Verified the development/test assignments and compared actual fitted predictor lists with the plan.
Clean run command/environment/result: The README commands ran in a clean copy with a new Python 3.11.14 environment installed from requirements.txt. Acquisition verified all 1,144 cached JSON files, the dataset rebuilt with byte-identical CSVs, and nbconvert executed notebooks 01–05 in order. Test predictions, metrics and intervals reproduced to numerical precision.
Current blocker: None
Next action: Review the AI-use statement with the group and align the report and analysis ZIP with the audited results.
```

## 8. Decision log (append; do not overwrite history)

| Sequence/date | Decision | Reason | State |
|---|---|---|---|
| Planning | Shortlisted xG, American football margin, league standings, home advantage and market value | Compared project fit and statistical depth | xG chosen for further development |
| Planning | Main study: shot conversion probabilities; contextual incremental value as secondary question | Substantive question beyond recreating xG; strong course alignment | Confirmed direction |
| Planning | Explore recent 15–30 minute attacking activity as possible extra feature group | Investigate whether previous events provide information beyond immediate shot characteristics | Optional, not finalized |
| Planning | Keep research notebooks separated by rubric; agent Markdown under `context/` | Instructor recommendation and group preference | Confirmed organization |
| Planning | Logistic regression vs random forest; spatial vs spatial+context | Natural interpretable/flexible comparison | Proposed until source inspected |
| Context creation | No dataset, fit, metrics, feature availability or execution claimed | Work is still at planning stage | Pending evidence |
| 2026-12-03 | Acquired complete 2015/16 Premier League, La Liga and Serie A seasons from pinned StatsBomb Open Data | 1,140 fixtures, aligned season dates, consistent documented fields and high shot freeze-frame coverage. Incomplete league releases and smaller complete cup editions are documented in the README. | Acquisition cohort confirmed for this milestone. Eligibility, split dates and feature selection remain pending. |
| 2026-12-03 | Excluded penalties and shootouts; test = matches on/after 2016-04-01; features: distance, angle + context (body part, technique, shot/play type, pressure/first-time/one-on-one/open-goal flags, assist type/height, freeze-frame defenders in cone and keeper position) | Penalties are a separate fixed-location process; date split matches the forward prediction use; all features exist at shot contact | Confirmed for modeling. `sb_xg` kept only as external benchmark |
| 2026-12-03 | Recode technique `Lob` (193 development shots) to `Normal` | A lob is defined by ball flight after contact, so it is not available at the prediction moment | Applied in `scripts/build_dataset.py` before any model fitting |
| 2026-12-03 | Started notebook 02 with development and holdout boundary checks | Verify unique match assignments, shot membership, and date order before defining validation folds | Section 1 passed. The reserved matches first appear on 2016-04-01 and are represented only by split metadata. |
| 2026-12-03 | Implemented three expanding-window validation folds | Validate on January, February and March 2016 using only earlier development matches in each fold | `results/folds.csv` contains 2,369 match assignments. No reserved test match appears in a fold. |
| 2026-12-03 | Excluded `play_pattern` and `under_pressure` from the shot-contact predictor list | StatsBomb's counterattack tag uses possession-chain metrics and the pressure flag uses event duration overlap. Either can depend on post-contact information. | Section 3 uses 2 spatial or 13 spatial-plus-context predictors. The saved data retain both fields for exploration. |
| 2026-12-03 | Defined scoring and model selection in notebook 02 section 4 | Pooled log loss gives each validation shot equal weight. Per-fold results show month-to-month variation, and Brier score and fixed-bin calibration describe probability quality. | The fold training goal-rate reference scores 0.3175 log loss and 0.0872 Brier on 9,399 validation shots. |
| 2026-12-03 | Defined fold-local preprocessing and compact model grids in notebook 02 section 5 | Preserve shots with missing keeper data, use consistent feature sets and compare a small range of model complexity on the same folds. | Three logistic settings and four forest settings per feature set. Model fitting is planned for notebook 03. |
| 2026-12-03 | Saved the evaluation plan in notebook 02 section 6 | Let notebook 03 reconstruct the experiment from the JSON configuration and fold CSV in a fresh session. | The saved plan describes 42 candidate fits across three folds and two feature sets. |
| 2026-12-03 | Extended the random forest grid to depth 6, 12 or unlimited and leaf size 25, 10 or 5, then reran notebooks 02 and 03 | The best spatial-plus-context forest (depth 12, leaf 10) was at the edge of the original grid. Done before any test evaluation. | Selection unchanged: depth 12 / leaf 10 is now interior and the deeper settings scored worse. All four selected workflows and validation scores are unchanged. |
| 2026-12-03 | Scored the four frozen workflows once on the reserved test matches in notebook 04 | Bundle and development SHA-256 matched notebook 03's manifest before scoring. No settings or features changed after test scoring. Metrics follow notebook 02: log loss (primary), Brier score, calibration. | Test results recorded; StatsBomb xG used only as an external benchmark. |
| 2026-12-03 | Added an exploratory question to notebook 04: which league finishes best (goals minus expected goals per 100 shots, match bootstrap) | Group wanted an extra discussion point; uses the frozen models only and changes no earlier result | No league clearly better: all three slightly above expected, every 95% interval includes 0; StatsBomb xG agrees. Labeled exploratory and post-hoc. |

## 9. AI-use and verification log (maintain with actual work)

| Date/session | AI assistance | Human review / independent check | Outcome / correction |
|---|---|---|---|
| Planning | ChatGPT helped brainstorm questions, synthesize the 15 course notebooks, design a provisional xG roadmap and draft context files | Group review of context and decisions pending | No analysis executed or verified |
| 2026-12-03 | Codex compared official releases and terms, wrote and executed acquisition and loader scripts, and documented the schema audit | Codex independently counted events and shots directly from source JSON and cross-checked three sample matches. Human review and final model verification are pending. | All 1,144 JSON files passed hashes; rerun downloaded zero. Target mapping uses provider IDs after a sample revealed a label capitalization difference. |
| 2026-12-03 | Claude Code wrote `scripts/build_dataset.py` (eligibility, features, split) and added four shot columns to `load_data.py` | Built-in geometry assertions; distance/body part/outcome for 3 random development shots re-read from raw JSON matched; confirmed all 271 frameless shots are penalties | No corrections needed; human review pending |
| 2026-12-03 | Codex authored and executed notebook 02 section 1 | Fresh Jupyter kernels from the repository root and `notebooks/` verified 903 development matches, 237 reserved matches, 22,737 development shots and 2,112 goals | Both runs passed and the notebook retains the output. Human review is pending. |
| 2026-12-03 | Codex authored and executed notebook 02 section 2 | Fresh kernels from the repository root and `notebooks/` produced identical fold CSVs. A separate check recomputed the train and validation match IDs from match-date month strings and counted validation shots and goals from the development CSV. | All three folds matched and the notebook retains the counts. |
| 2026-12-03 | Codex reviewed field timing and added explicit predictor checks in notebook 02 section 3 | Fresh kernels from the repository root and `notebooks/` verified both predictor shapes and exclusions, reproduced the fold CSV and passed with any attempt to open `test.csv` blocked. | Both runs passed. Fitted pipeline checks are pending notebook 03. |
| 2026-12-03 | Codex implemented validation scoring, the goal-rate reference and the calibration table in notebook 02 section 4 | Fresh kernels from both launch directories passed with test reads blocked. A separate calculation from per-fold goal and miss counts matched the library's fold and pooled reference scores. | Both runs preserved identical fold assignments. Fitted-model scoring remains for notebook 03. |
| 2026-12-03 | Codex added the preprocessing and tuning plan to notebook 02 section 5 | Fresh kernels from both launch directories passed with test reads blocked. Separate preprocessing checks across all folds and feature sets confirmed training-only medians, finite validation inputs, a keeper missingness indicator and handling of unseen categories. | Fold assignments remained identical and the notebook retains the predictor and tuning summaries. |
| 2026-12-03 | Codex added the configuration export and completed notebook 02 section 6 | Fresh runs from both launch directories passed with test reads blocked and produced byte-identical artifacts. A fresh Python process read the saved files and verified the 42 candidate fits and 9,399 validation shots. | Notebook 02 is complete. Model fitting and performance verification are pending. |
| 2026-12-03 | Codex audited notebook 02 before notebook 03 | Reproduced every saved output with held-out file access blocked. Rebuilt the folds from match dates and recalculated pooled log loss (0.3175354548) and Brier score (0.0872231072) from goal and miss counts. Spot-checked 226 shots and 179 earlier passes against raw events. | Four temporary first-fold pipeline fits read the saved configuration, used training-only preprocessing and returned valid probabilities for 3,543 January shots each. No model selection was performed. |
| 2026-12-03 | Codex linked notebook 02's evaluation decisions to the STAT 335 lessons and added an executable score check | The January goal and miss counts independently reproduced the reference log loss (0.3320) and Brier score (0.0923). The imbalance example verified 90.7% accuracy for predicting a miss on every development shot. | Both fresh-kernel runs passed with held-out file access blocked and reproduced the existing fold and configuration files. |
| 2026-12-03 | Codex implemented notebook 03 section 1 | Fresh kernels launched from the root and `notebooks/` reproduced the 2- and 13-predictor inputs on 22,737 development shots and verified 9,399 unique validation shots. | Both runs passed with held-out access blocked. The evaluation configuration and fold CSV were unchanged. |
| 2026-12-03 | Codex applied the group's notebook writing rule and recorded it in the technical spec | Reviewed all existing notebooks and removed routine lesson references from notebooks 02 and 03. The course-to-project mapping remains available in `COURSE_CONTEXT.md`. | Changes were limited to notebook prose and project context. |
| 2026-12-03 | Codex implemented the logistic regression and random forest pipelines in notebook 03 section 2 | Fresh runs from the root and `notebooks/` passed with held-out file access blocked. Four first-fold fits reproduced the training medians and returned valid probabilities for all 3,543 January validation shots. A separate check confirmed the keeper missingness indicator, unseen category handling, and logistic-only scaling. | Grid scoring and model selection are pending. |
| 2026-12-03 | Codex implemented and ran the validation grid in notebook 03 section 3 | Verified identical validation shot IDs, folds and labels across 14 candidates and the goal-rate reference. An independent per-shot calculation reproduced log loss and Brier scores for all 60 metric rows. | Full-precision scores are in `results/validation_metrics.csv`. Fresh runs from both launch directories blocked test reads and reproduced scores to floating-point precision (maximum difference `5.55e-17` on the checked rerun). |
| 2026-12-03 | Codex selected and refitted the four workflows in notebook 03 section 4 | Checked the predeclared selection rule separately against the score CSV, reconstructed one logistic probability, and reloaded all four saved pipelines in a fresh process. Verified the bundle and development hashes and checked full-development imputation medians. | The bundle was fitted on 22,737 development shots with test access blocked. Context improved validation log loss in all three months for both model classes. |
| 2026-12-03 | Codex recorded the notebook figure export rule and added the notebook 03 calibration export | Checked that notebook 01 already saves all three plots. Ran the notebook 03 plotting cell with fresh development inputs and visually inspected the exported PNG. | `figures/03_validation_calibration.png` is available for the report. |
| 2026-12-03 | Codex audited notebook 03 section 4 before final evaluation | A fresh run in a temporary workspace reproduced the selected settings, validation scores, and calibration PNG. Independent checks matched the logistic probability, bin counts and rates, and predictions from both copies of the four workflows on 259 development shots. Test reads were blocked. | Updated the calibration table to show percentages starting at 0%. The first-bin label had shown a negative edge due to pandas interval formatting. |
| 2026-12-03 | Claude Code extended the forest grid in notebook 02 and reran notebooks 02 and 03 | Both notebooks executed with no errors; compared all 18 forest scores and the selected settings with the previous run | Same four selected workflows and pooled log losses as before. |
| 2026-12-03 | Claude Code wrote and executed notebook 04 (test scoring, match bootstrap, calibration, error groups, league sensitivity; simplified on request to rubric-required parts) | Hash checks on the bundle and development data; asserted test matches are disjoint from development; probabilities finite in (0, 1); figures inspected visually | Fixed distance-band ordering in the error table before finalizing. Human review pending. |
| 2026-12-03 | Claude Code wrote and executed notebook 05 (independent checks, corrections table, draft AI statement) | All checks passed on executed outputs | AI statement marked for group review before submission. |
| 2026-12-03 | Codex audited and corrected notebooks 04 and 05 | The local model bundle failed the manifest fingerprint check. Reran notebook 03 on development data with test access blocked, then reran 04 and 05 in fresh kernels. The selected settings matched. The largest difference in published test metrics was `5.33e-13`, and all four bootstrap intervals reproduced. | Added fit and prediction alignment checks, made the error plot a same-model comparison, and clarified model uncertainty and the exploratory league interpretation. |
| 2026-12-03 | Codex finalized the README and pinned the direct dependencies | Installed the requirements in a clean Python 3.11.14 environment, verified all cached source files, rebuilt the processed CSVs and executed notebooks 01–05 with nbconvert. | Regenerated the same fold assignments, model settings, predictions, metrics and bootstrap intervals, and verified all seven figure outputs. |
| 2026-12-03 | Codex added ROC/AUC in notebook 04 and prepared `reports/STAT335_xG_Report_revised.tex` with the group's requested discussion and human checks | Recomputed AUC by ranking every goal against the missed shots, including half credit for ties. The executed notebook reproduced the existing predictions, probability scores, and intervals. The separate LaTeX copy compiled and was visually checked. | The ROC figure is in `figures/04_test_roc.png`. AUC is a supplemental test diagnostic. |

Record subsequent agent code generation, debugging, report drafts, source verification and human edits here or in a referenced short log. Actual group-member contributions belong in the individual statements; do not invent them. This log is a working aid, not a substitute for the final AI disclosure or independent verification.
