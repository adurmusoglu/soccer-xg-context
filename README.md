# Soccer expected goals (xG)

The project asks how well we can estimate the probability that a shot becomes a goal using information available at shot contact, and how much immediate context improves on shot location alone.

## Reproduce the data milestone

Run from the repository root. This milestone was verified with Python 3.11.14 and pandas 3.1.2. The shot dataset build was also run with Python 3.13, pandas 3.1.2 and NumPy 2.5.5. The downloader uses the Python standard library and the loader uses pandas.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_data.py
python scripts/load_data.py
python scripts/build_dataset.py
cd notebooks && jupyter nbconvert --to notebook --execute --inplace 01_data_and_exploration.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_evaluation_design.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_model_implementation.ipynb
jupyter nbconvert --to notebook --execute --inplace 04_results_and_interpretation.ipynb
jupyter nbconvert --to notebook --execute --inplace 05_verification.ipynb
```

Notebook 02 writes `results/folds.csv` and `results/evaluation_config.json`. Notebook 03 uses both with `data/processed/development.csv` and writes `results/validation_metrics.csv`, `results/selected_workflows.json`, and the local model bundle `results/frozen_workflows.joblib`. It also exports `figures/03_validation_calibration.png`. Rerun notebook 03 to regenerate the local bundle for final evaluation.

Notebook 04 checks the model and development-data fingerprints in `results/selected_workflows.json`, then scores the reserved `test.csv` with the frozen workflows. It writes `results/test_metrics.csv`, `results/04_bootstrap_differences.csv`, `figures/04_test_calibration.png`, `figures/04_error_groups.png` and `figures/04_league_finishing.png` (exploratory league residuals). Row-level predictions go to the gitignored `data/processed/test_predictions.csv`. The match bootstrap uses seed 42.

Notebook 05 checks shot-level prediction alignment, reproduces the probabilities from the frozen bundle, independently recomputes both scores and the four confidence intervals, and verifies shot geometry and the split. It also records corrections and AI use.

Allow about 3.4 GB of disk space for the original JSON. The downloader fetches the official catalog, three match lists, and the complete event file for each of the 1,140 selected matches. It checks each file against the Git blob hash at the pinned commit. It reuses valid files and atomically replaces invalid copies after verifying the replacement. A rerun fetches the GitHub verification tree and downloads only missing or invalid JSON. Use `--workers 4` to reduce concurrent requests or `--raw-dir PATH` on both scripts to use another local directory.

```text
data/raw/statsbomb/
├── competitions.json
├── matches/{competition_id}/{season_id}.json
├── events/{match_id}.json
└── source_manifest.json
```

The local manifest records the source repository, commit, first successful acquisition date, competition and season IDs and names, and every selected match ID. It was generated on December 3, 2026, from commit `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`.

From Python or a notebook with the repository root on `sys.path`:

```python
from scripts.load_data import iter_match_events, load_matches, load_shots

matches = load_matches()
match_id, events = next(iter_match_events(matches))
shots = load_shots(matches[matches["match_id"].eq(match_id)])
```

`matches` has one row per game, with full match metadata. `iter_match_events()` yields one pandas DataFrame at a time so the full cohort can be processed without holding millions of events in memory. Every event retains the original ID and sequence index and carries its match ID, date, kickoff, competition ID, and season ID. It joins back to `matches` on `match_id`. Use `load_shots()` for the whole shot table or pass a subset of matches to limit the read. The loader preserves penalty shots and uses nullable labels for unrecognized or missing outcomes. Eligibility and partitioning belong to the next milestone.

## Why these matches

The 2015/16 Premier League, La Liga, and Serie A each supply all 380 fixtures. The match lists contain 20 teams and exactly one fixture for every ordered home–away pair in each league. The pooled window spans August 8, 2015 through May 17, 2016 and covers three domestic leagues at the same historical point. Match metadata reports event data version `1.1.0` and shot and XY fidelity `2` for 1,139 matches. Serie A match `3878540` has empty version metadata and is included in the schema audit.

| Catalog alternative | Matches available | Selection implication |
|---|---:|---|
| Ligue 1 and Bundesliga, 2015/16 | 377 and 34 | Both fall short of full coverage. Keeping the three complete leagues gives a larger consistent cohort than selecting partial team schedules. |
| Newer men's domestic examples | La Liga 2020/21 has 35. Ligue 1 2021/22 and 2022/23 have 26 and 32. Bundesliga 2023/24 has 34. | These samples have separate 360 files, but their partial coverage would change the teams and dates represented. |
| FIFA World Cup 2022 and UEFA Euro 2020 and 2024 | 64, 51, and 51 | Complete editions with 360 coverage and wider year coverage. They offer 166 matches in short international tournaments with a different competition format. |
| Indian Super League 2021/22 | 115 | A complete men's season, including five playoff matches, with a smaller shot and match pool and a different league population. |
| Liga F 2023/24 and FA Women's Super League 2023/24 | 240 and 132 | Complete 16-team and 12-team schedules in the catalog. They could support a separate study of women's domestic leagues. |

The chosen league seasons support the study of historical men's top-flight domestic play. Findings will have limited coverage of other eras, leagues and competition formats. The paired season dates permit chronological, whole-match evaluation across all three leagues within the season. A feasible metadata-only layout has 528 matches through December 2015 for initial training, 375 from January through March 2016 for forward validation, and 237 from April through May as a candidate final holdout. Final dates and match IDs will be reserved before modeling-guided exploration.

The shot freeze frames are part of the event JSON. The additional lineup and 360 files are unnecessary for the current shot-contact and earlier-event questions. Candidate counts came from the official match lists and 360 availability was checked in the pinned repository tree. [Competition catalog](https://github.com/hudl/open-data/blob/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/data/competitions.json) · [Match lists](https://github.com/hudl/open-data/tree/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/data/matches) · [Repository structure](https://github.com/hudl/open-data/blob/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/README.md)

## Acquisition and coverage checks

| Mechanical count | Premier League | La Liga | Serie A | Total |
|---|---:|---:|---:|---:|
| Matches | 380 | 380 | 380 | 1,140 |
| Events | 1,313,773 | 1,295,354 | 1,353,739 | 3,962,866 |
| Shots with a recognized outcome and start coordinates | 9,908 | 9,168 | 9,998 | 29,074 |
| Shots with a nonempty freeze frame | 9,835 | 9,087 | 9,881 | 28,803 |
| Shots with an opposing goalkeeper in the freeze frame | 9,822 | 9,076 | 9,879 | 28,777 |
| Shots with a linked earlier pass | 7,175 | 6,485 | 7,136 | 20,796 |

All 29,074 shots have body part, technique and shot type. One shot in match `3754162` starts at `(120.2, 1.0)`, outside the documented coordinate grid. The loader retains it for the eligibility audit. StatsBomb flagged 7,152 shots as under pressure and 44 as off camera. The original event streams contain both regulation halves for every match. They include 18 late video start flags and two early video end flags, evidence that the recorded event history can have gaps.

All 20,796 key-pass IDs resolve to an earlier pass by the shooting team in the same match and period, with a reciprocal `pass.assisted_shot_id`. All linked passes have height and end coordinates. Pass type is explicitly recorded for 4,111, technique for 2,779, and the source marks 4,140 crosses, 962 through balls and 529 cutbacks. When a key-pass ID is absent, the loader leaves the assist fields missing. Use the event sequence to investigate other preceding passes.

All 1,144 original JSON files passed pinned Git blob validation. The second run downloaded zero JSON files. A temporary-copy check also recovered an intentionally corrupted event file. The full `load_shots()` call returned 29,074 rows with unique match/event keys. An independent read of the original JSON matched the full event and shot counts and, on three sample matches, the loader's IDs, order, coordinates, labels and assist links.

## Field availability and timing

| Need | Raw source | Interpretation |
|---|---|---|
| Goal or no goal | `shot.outcome.id`, `shot.outcome.name` | Goal ID 97 maps to 1. Documented non-goal IDs map to 0. Own-goal events are separate event types and the full streams retain them. Shots also retain their type and period so in-play penalties and shootouts can be handled explicitly during eligibility. |
| Shot start, distance and angle | `location` | The attacking goal center is `(120, 40)` and the posts are `(120, 36)` and `(120, 44)` on StatsBomb's 120 × 80 grid. Distance uses the vector to the center. Shooting angle uses the angle between the vectors to the posts. These are provider coordinates on a standardized pitch. |
| Body part, technique, and shot type | `shot.body_part`, `shot.technique`, `shot.type` | Shot descriptors include body part and contact techniques, and distinguish open play from direct restarts and penalties. Audit any class that depends on observing ball flight, such as a lob, before admitting it under the shot-contact boundary. |
| Pressure | `under_pressure` and earlier `Pressure` events | `under_pressure` is a sparse true flag. An omitted value means the shot was unflagged under the provider definition. The loader preserves omission for review. The flag and the separate events measure provider-coded pressure. |
| Defensive positions | `shot.freeze_frame` | Relevant players at shot contact, including location, teammate flag and playing position. An absent opponent or keeper can reflect visibility or annotation. Use the explicit open-goal field if an open-goal predictor is approved. |
| Assist and preceding pass | `shot.key_pass_id` → event `id`, using the same `match_id` | The loader exposes earlier linked passes via `assist.*`, including start and end coordinates, pass type, height, technique, cross and cutback flags. Through balls can be coded in `pass.technique.name`. Ordinary passes can omit `pass.type`. A shot without a provider link can still have earlier passes in the full stream. Goal-assist and shot-assist flags reveal the outcome. |
| Prior events | `index`, `period`, `timestamp`, `minute`, `second` | Use the within-match `index` for sequence and keep `period` with the period clock. Minute resets at period boundaries, and stoppage time can overlap the next period's nominal clock. Verify clock semantics before constructing rolling windows. |

Current-shot outcome is the label. Provider xG, shot end location, final match scores, and post-contact events are excluded from predictors. The full event stream retains those fields for provenance and later authorized analyses. Key definitions, the pitch diagram and freeze frames are documented in the event specification. [StatsBomb Open Data Events v4.0.0](https://github.com/hudl/open-data/blob/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/doc/Open%20Data%20Events%20v4.0.0.pdf) · [StatsBomb Open Data Matches v3.0.0](https://github.com/hudl/open-data/blob/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/doc/Open%20Data%20Matches%20v3.0.0.pdf)

## Build the shot dataset

`python scripts/build_dataset.py` (about 2 minutes) applies the eligibility rules, builds pre-contact features, and reserves the chronological test set. It writes to `data/processed/` (gitignored):

| File | Contents |
|---|---|
| `development.csv` | 22,737 eligible shots from 903 matches, 2015-08-08 to 2016-03-20 (2,112 goals) |
| `test.csv` | 6,027 eligible shots from 237 matches, 2016-04-01 to 2016-05-17. Reserved for the final evaluation only |
| `splits.csv` | One row per match: date, competition, partition |
| `eligibility_log.csv` | Rows removed by each rule |

**Eligibility** (29,074 recorded shots → 28,764): shootouts removed (0), in-play penalties removed (309), unknown outcomes removed (0), missing or off-pitch locations removed (1). All 271 shots without a freeze frame are penalties, so every eligible shot has one.

**Split:** whole matches are assigned by date. Matches on or after April 1, 2016 form the test set, so no match contributes shots to both partitions.

| Group | Feature | Definition |
|---|---|---|
| Spatial | `distance` | Distance from shot location to goal center `(120, 40)`, StatsBomb units (≈ yards) |
| Spatial | `angle` | Angle in degrees between the vectors from the shot to the posts `(120, 36)` and `(120, 44)` |
| Context | `body_part` | foot, head, other |
| Context | `technique`, `shot_type` | Provider categories (shot type excludes penalties). `Lob` is recoded to `Normal` because it describes ball flight after contact |
| Context | `first_time`, `one_on_one`, `open_goal` | 0/1. StatsBomb records these only when true, so absence is coded 0 |
| Context | `assist_type` | Linked key pass: cutback, cross, through_ball, other_pass, or none |
| Context | `pass_height` | Key pass height: ground, low, high, or none |
| Context | `defenders_in_cone` | Outfield opponents inside the triangle formed by the shot and both posts at contact |
| Context | `gk_in_cone`, `gk_distance` | Whether the opposing keeper is in that triangle, and the keeper's distance to goal center. Missing when the frame has no keeper (24 development shots) |
| Exploration only | `play_pattern`, `under_pressure` | The counterattack tag uses possession-chain metrics, and the pressure flag uses event overlap. Both can depend on information after contact. See notebook 02 section 3. |

`sb_xg` (StatsBomb's own xG) and `outcome` are kept for external comparison and auditing only, never as predictors. ID columns (`match_id`, `shot_id`, `team_id`, `player_id`, time and `x`/`y`) support grouping and checks. The script asserts hand-checkable geometry cases before running and checks unique shot keys, complete spatial features and disjoint partitions.

## Data use and attribution

StatsBomb provides the data for research and analysis, prohibits commercial exploitation of the data and derived analysis, and restricts modification and redistribution of the source data to third parties. The agreement asks users to register through the resource centre. Keep original JSON and row-level exports local, and provide acquisition instructions in the analysis ZIP. Published or shared analysis should credit **StatsBomb** as the data source and include the StatsBomb logo. [Public Data User Agreement](https://github.com/hudl/open-data/blob/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/LICENSE.pdf) · [Repository terms](https://github.com/hudl/open-data/blob/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/README.md) · [StatsBomb resource centre](https://statsbomb.com/resource-centre/) · [StatsBomb Media Pack](https://statsbomb.com/media-pack/)
