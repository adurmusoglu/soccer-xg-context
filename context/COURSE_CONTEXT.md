# COURSE_CONTEXT.md — STAT 335 lecture and notebook reference

**Audience:** Coding agents and group members. **Role:** stable reference for the course material; use `PROJECT_ROADMAP.md` for current decisions and `TECHNICAL_SPEC.md` for assignment obligations and repository contracts.

This reference was rebuilt from the 15 supplied student notebooks and the previously synthesized course context. All notebook source files were reopened; their Markdown headings, learning objectives, selected code patterns and takeaways were inspected. No lecture notebooks were executed; no classroom outputs are asserted as independently verified. Source summaries and xG applications are distinct: the latter are recommendations, not requirements added by the instructor. Do not redistribute course-only notebooks or embedded media.

## Agent operating rules

- Read all three context files before implementing anything. Start with the prediction question and information boundary, not an algorithm.
- Implement relevant material correctly rather than every algorithm. Core xG concepts: data handling, leakage protection, group/time validation, Bernoulli logistic regression, random forest, calibration, proper probability scores, feature-group comparisons and independent checks. Regression, LDA/QDA, Naive Bayes, KNN and advanced diagnostics remain optional or background.
- Use simple Python/NumPy/pandas/scikit-learn patterns taught in class. Document why, not just how. Keep plots and results truthful. Never fabricate outputs, settings, findings, sources, checks or team contributions.
- For every modeling claim, identify the observations, target, prediction timing, fit partition, validation metric and evidence. Preserve final test separation.

## Lesson-by-lesson guide


## Lesson 1.1 — NumPy: from arrays to broadcasting

**Source:** `M1L1_arrays_broadcasting_student(2).ipynb`.

### Course concepts and practices

- Use numerical arrays for model inputs and vectorized operations; `np.array`, `np.arange`, `np.linspace`, `np.zeros`, `np.ones` as needed. Read `shape`, `ndim`, `dtype` before calculating.
- Convention: `X.shape == (n, p)` for n observations and p predictors, `y.shape == (n,)`. A 1D `(p,)` array does not have a stored row/column orientation. Use `reshape(-1, 1)` or `[:, None]` only when the meaning is a column. A single new observation typically has shape `(1, p)`.
- Basic indexing/slicing uses zero-based indices and excludes the stopping position; boolean masks select cases. Basic slicing can return a view; use `.copy()` when independent data are needed.
- Reductions remove the named axis: `X.mean(axis=0)` gives column summaries; `X.mean(axis=1)` gives per-observation summaries; `keepdims=True` retains a length-one dimension. Check dimensions and one value independently.
- `*` is elementwise multiplication; `@` is matrix multiplication (e.g. `X @ beta`). Broadcasting compares dimensions from the right; equal lengths or 1 are compatible. Shape compatibility does not prove the calculation is scientifically correct. In particular, `(n, 1) - (n,)` can accidentally create an `(n, n)` matrix of errors.
- Column standardization subtracts training means and divides by training standard deviations. Use pipeline scaling for actual modeling. Large broadcast operations can create large temporary arrays; vectorization isn't automatically memory efficient. Timing/cache discussion is background, not a final project requirement.
- `np.random.default_rng(seed)` supports repeatable simulation/checks; set estimator and splitter `random_state` when appropriate. Record seeds rather than repeatedly changing them until results look good.

### Application to this project (recommended, not lecture requirement)

**Implementation in xG:** Represent shot coordinates as aligned numeric arrays; explicitly check `(n, 2)` for positions and `(n,)` for distances/probabilities. Compute distance, angle and metric contributions with vectorized operations. Check finite values, dimensions, one known geometric example, and the sign of any subtraction. If using `np.clip` before `arccos`, document why and handle a shot at a goalpost separately. Check `X @ beta + intercept` against a fitted logistic prediction when useful. Use `copy()` when editing independent subsets. Never create an accidental pairwise `(n,n)` array. The performance experiment compares a Python outer loop with broadcasting for squared distances; memory movement and large temporaries matter, but benchmarking is optional. The lesson's recurring practice is predict, run, explain, check.


## Lesson 1.2 — pandas: from labeled tables to grouped summaries

**Source:** `M1L2_pandas_tables_student(2).ipynb`.

### Course concepts and practices

```python
from pathlib import Path
import numpy as np
import pandas as pd

raw = pd.read_csv(Path('data') / 'matches.csv')  # illustrative path only
print(raw.shape)
print(raw.head())
print(raw.dtypes)
raw.info()
print(raw.isna().sum())
print(raw.duplicated().sum())
```

- Clarify what one row and each column mean. Inspect `head`, `shape`, `columns`, `dtypes`, `info`, `describe`, unique values/counts, ranges, keys and duplicate identifiers. Confirm target units, coding, categories, and plausible values. Restrict whole-dataset inspections before reserving test to mechanical/schema and split checks; modeling-guiding exploration must use development data only.
- `df['x']` is a Series; `df[['x']]` is a DataFrame; `.loc` selects labels and boolean conditions, `.iloc` selects positions. Prefer readable names and explicit `.loc`/`.assign` rather than chained assignment.
- Convert types explicitly; use `pd.to_datetime` for dates, numeric conversions with audited failures; keep missing values distinct from zeros. Pandas nullable dtypes can represent missing integers/booleans. Do not silently treat missing score as a loss or zero.
- Create derived columns with stated definitions, units and available timestamps. `rename`, `drop`, `concat` for compatible tables; verify columns/types before concatenating seasons. Record source, rows before/after, filters and reason for exclusions.
- `isna().sum()`, `.mean()` on missing indicators, `value_counts(dropna=False)`, and missingness by time/group show what is missing. Report count and denominator. Dropping rows may bias the retained sample. If replacing missing values, preserve missingness information where useful and document the method. Never impute target labels merely to manufacture training outcomes.
- Group summaries: `groupby(...).agg(...)` with counts, means, medians, spread, and explicit denominators. Count rows vs. count nonmissing values intentionally. Report class support and sample sizes.
- Labels align automatically in pandas arithmetic; reset/reindex only deliberately. Keep `X`, `y`, IDs, timestamps and predictions aligned. `.to_numpy()` discards labels, so verify order first.
- Join on actual keys, not row order. Verify one-to-one/many-to-one relationship using `merge(..., validate='many_to_one', indicator=True)` or correct alternative. Check duplicates, unmatched rows and row counts; many-to-many joins can multiply observations. Avoid joins that add future statistics to earlier records.

### Application to this project (recommended, not lecture requirement)

**Implementation in xG:** Flatten source events into a shot table with stable shot and match keys. Use `head`, `shape`, `columns`, `dtypes`, `info`, `isna`, `value_counts`, `groupby` and `merge(validate=..., indicator=True)` explicitly. Inspect row-count changes when adding match metadata or linking an assist event. Use nullable fields where unknown is not the same as false. Distinguish a source-defined omitted flag (only false if documentation says so) from an unavailable field. Audit type conversion failures and preserve the raw values or flags when useful. Compute group conversion rates as goals divided by eligible shots; show denominators. When attaching results to the shot table, use IDs rather than positional alignment. Never use outcome-guided full-table EDA before reserving test.


## Lesson 2.1 — Statistical learning: tasks, data, models, and loss

**Source:** `M2L1_problem_model_loss_student(3).ipynb`.

### Course concepts and practices

Write: **Can we predict [outcome] for [observational unit] using information available at [prediction time], for [intended new population/time period]?**

- Regression: quantitative target, e.g. signed scoring margin (points).
- Classification: categorical target, e.g. home win vs. not home win. Define explicitly which event is coded 1, how draws/ties are handled, and when classification is needed. Multiclass tasks require explicit class labels and mapping.
- Prediction estimates outcomes for new observations. Inference asks about relationships/parameters in a population under assumptions. Prediction/association does not by itself show causation.
- Observed sample consists of pairs `(x_i, y_i)`, one feature vector and outcome per observation. Think about the joint distribution of predictors and responses, how observations were sampled, and whether future observations resemble the study sample. Repeated teams, matches, people, or time periods can violate simple independence assumptions.
- The model family `F` determines what relationships can be represented; the fitting algorithm selects `f_hat` from that family. A model can be misspecified; a flexible model may still fail on future data.
- Loss quantifies prediction errors; empirical risk is the average loss across observations. Fitting loss and evaluation metric can differ, but explain why. A model optimized for squared loss estimates a conditional mean under the population ideal; absolute loss targets a conditional median.
- Squared loss emphasizes large errors; absolute loss grows linearly and is less sensitive to large residuals. A change in loss can change the fitted model even for the same family.
- Likelihood is the probability/density of observed outcomes under a specified model, viewed as a function of parameters. With independent observations the likelihood factors into a product; log-likelihood becomes a sum. Maximizing likelihood equals minimizing negative log-likelihood. Independent normal errors with common variance give the same coefficient fit as least squares.
- Identifiability: different parameter values should correspond to distinguishable distributions/relationships. Consistency is a large-sample property under conditions including identifiability and suitable specification; it does not guarantee good performance in one finite dataset.

### Application to this project (recommended, not lecture requirement)

**Implementation in xG:** Define y=1 for a recorded goal on the eligible shot and 0 for a recorded non-goal, with explicit handling of penalties, own goals, shootouts and unknown outcomes. The fitted function estimates P(goal | features at shot contact); it is not a team win model. Distinguish observation (shot), grouping unit (match), target, feature vector, model class and fitted estimator. Bernoulli likelihood motivates logistic regression and log loss. Include a worked small loss calculation and a clear target-population statement. The classroom examples compare model families, squared/absolute loss and normal likelihood; use their logic, not their datasets or optimization routines.


## Lesson 2.2 — Training error, new-data error, and honest evaluation

**Source:** `M2L2_splits_pipelines_leakage_student(3).ipynb`.

### Course concepts and practices

### Data portions

- Training estimates parameters and all learned preprocessing. Validation compares settings/features/workflows. Development = training plus validation. Final test evaluates the fixed workflow once, without influencing development.
- Split observations (rows), not feature columns. Each partition has matching features and targets. Split before exploratory/modeling decisions and before learning transformations.
- Random row split is appropriate only when rows and intended new cases are suitably exchangeable. For independent binary/multiclass rows, stratification can preserve class proportions. For repeated entities, use group-disjoint splitting if predicting new entities. For future forecasting, use chronological holdout and forward-only validation. For events nested in matches, do not place the same match in multiple partitions. Combine constraints as needed; do not use random K-fold if it violates intended information boundaries.
- In sports, a team can appear in both earlier training and later testing if the goal is later games involving existing teams. For new-team generalization, use a different grouping design. One game must never become two independent train/test records. Be explicit about dependence among games involving the same teams and adjacent weeks.
- Report exact dates/groups, rows, event counts and fold sizes. Keep indices/split assignments reproducible. Check no overlapping game IDs, chronological ordering, and no unavailable features.

### Leakage checklist

1. No target, future outcome, final-game statistic, post-event ranking, season-end aggregate, or proxy derived from the outcome in predictors for earlier predictions.
2. No global imputation, scaling, encoding, feature selection, dimensionality reduction, oversampling, or target encoding fit on validation/test rows. All learned preprocessing refit on each training fold.
3. No train/test duplicate observations or repeated-record leakage across group boundaries. No future rows in training for past validation.
4. No selection of predictors, thresholds, hyperparameters, calibration mapping, metric or model after seeing final-test results. If used this way, it is validation, regardless of file name.
5. Fixed transformations such as converting pounds to kilograms, parsing timestamps, and calculations based solely on information genuinely available at prediction time are allowed; they are not learned from held-out rows. Still audit their timing and scientific meaning.
6. Historical rolling features must exclude the current game: sort by actual time, group by team, shift before rolling, and do not use future observations. Avoid simultaneous-game ordering artifacts. When predicting a whole period at its beginning, even earlier outcomes within that period are unavailable; if predicting each successive game, completed earlier games in the test period may be used as known history but never for fitting/tuning. State the protocol and implement it consistently.

### Application to this project (recommended, not lecture requirement)

**Implementation in xG:** Split at match level by kickoff chronology; preserve exact split IDs. Reserve test before outcome-guided exploration. Fit preprocessing and estimator on development training folds, predict validation, and refit frozen specifications on development only. Use a pipeline, not pre-scaled or globally imputed features. Do not include provider xG, shot end location, save status, outcome, post-shot information or final match totals. Earlier match events may be used only if known before the current shot and consistent with the declared prediction time. Compare training and held-out losses descriptively; a small gap is not proof of good predictions. Classroom example uses a ridge workflow and held-out data to demonstrate the boundary; adapt to classifiers.


## Lesson 2.3 — Model complexity, bias–variance, and cross-validation

**Source:** `M2L3_cross_validation_bias_variance_student(3).ipynb`.

### Course concepts and practices

Each candidate workflow should include all learned steps and estimator together. Use `Pipeline` or `make_pipeline`; use `ColumnTransformer` for mixed features. `SimpleImputer`, `StandardScaler`, `OneHotEncoder(handle_unknown='ignore')` are examples; fit only on permitted rows. Reference coding (`drop='first'` where appropriate) gives identifiable OLS coefficients with an intercept; tree models do not require dropping an indicator. Keep actual encoding choices documented.

Illustrative numeric-only skeleton (adapt paths, splits, features and metrics; **not executed**):

```python
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import cross_validate, GridSearchCV

baseline_reg = make_pipeline(SimpleImputer(strategy='median'), LinearRegression())
forest_reg = make_pipeline(SimpleImputer(strategy='median'),
    RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))
baseline_clf = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
    LogisticRegression(max_iter=2000, random_state=42))
forest_clf = make_pipeline(SimpleImputer(strategy='median'),
    RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))
# cv_splits must be defined using only development observations and appropriate
# chronological / group / exchangeable-row rules. Use identical splits per candidate.
# grid = GridSearchCV(forest_reg, {'randomforestregressor__max_depth': [3, 6, None],
#     'randomforestregressor__min_samples_leaf': [5, 15]},
#     cv=cv_splits, scoring='neg_mean_absolute_error', refit=True)
# grid.fit(X_dev, y_dev)
```

- K-fold CV rotates validation folds and refits the entire workflow in each rotation. `KFold`, `StratifiedKFold`, `GroupKFold`, time-ordered splitters or explicitly constructed folds as appropriate. For sports use complete dates/weeks/seasons as boundaries when simultaneous observations or uneven schedule make row-based `TimeSeriesSplit` insufficient. Do not stratify by shuffling future data into training.
- Reuse identical folds and metrics for all models. Report fold-level scores and mean/spread. Negative scikit-learn loss scorers are sign-reversed for maximization; convert to positive error before reporting. Compare per-fold paired differences when possible. Fold spread is descriptive, not automatically a standard error or confidence interval (folds overlap in training).
- Predeclare reasonable candidate settings and a selection rule (e.g. minimize mean validation MAE, or simplest model within a predeclared practical tolerance). Lesson 2.3 demonstrates choosing the smallest polynomial degree within 0.05 RMSE of the best; the numerical tolerance is a classroom example, not a project requirement.
- Optionally plot training versus validation error by complexity, never final-test error by complexity. A fixed simple baseline need not undergo needless tuning; justify its settings. Compare selected workflows and then refit each on permitted full development data; keep validation predictions separate from final test results.
- `GridSearchCV(refit=True)` already refits the selected pipeline on the development set. If writing own loops use clones/new estimators, not reused fitted preprocessing. Lock features, metric, target, split, settings, threshold, calibration and error analyses before final test. Save predictions for both models on the same final test rows.

### Bias–variance and generalization

- Training error reflects cases used to fit; new-data error addresses intended unseen cases. Generalization gap = held-out error minus training error for a loss (state convention). Small gap can mean both errors are poor, not necessarily a good model.
- Overfitting: a fitted model follows details specific to the training sample. Underfitting: family lacks needed flexibility or is too heavily constrained. Larger nested families cannot increase minimum training loss for an exact optimization of the same loss, but can increase future error.
- With squared error at a fixed x under the usual independent noise setup: expected prediction error = irreducible noise variance + squared bias + prediction variance. Bias concerns mean fitted prediction across repeated hypothetical training samples versus true regression function; variance concerns variation across those fits. Neither is just one residual or the difference between one training and test score.
- Increasing flexibility often reduces bias and increases variance; regularization, averaging, and validation help. This is not a universal monotonic law. Consistency is distinct from finite-sample prediction performance.

### Application to this project (recommended, not lecture requirement)

**Implementation in xG:** Reuse identical forward, match-disjoint folds for all model/feature combinations. Compare mean fold log loss (state averaging convention), fold-to-fold variation and train/validation gap. Predeclare small complexity grids and a tie/simplicity rule before evaluation. Choose logistic C and forest depth/leaf size in development; never build a final-test complexity curve. Show one validation curve or compact tuning table; interpret overfit/underfit without treating one gap as a literal bias–variance decomposition. The notebook illustrates nested polynomial families, repeated hypothetical training draws and a predeclared simplicity rule. Translate the workflow, not the exact regression example.


## Lesson 3.1 — Correlation and simple linear regression: from association to prediction

**Source:** `M3L1_correlation_simple_regression_student(2).ipynb`.

### Course concepts and practices

- Simple model: `Y = beta0 + beta1 X + epsilon`, with conditional mean `E(Y|X=x)=beta0+beta1*x` if `E(epsilon|X)=0`. Fit by least squares; residual `e_i = y_i - y_hat_i` (positive = underprediction).
- Pearson correlation `r = cov(X,Y)/(s_X*s_Y)` measures direction and strength of linear association. Not defined for a constant variable. Inspect scatterplot for curvature and outliers. Least-squares slope `b1 = sum((x-xbar)*(y-ybar))/sum((x-xbar)^2) = r*s_y/s_x`; intercept `b0 = ybar - b1*xbar`. Simple OLS with intercept gives training `R² = r²` and passes through `(xbar,ybar)`.
- `RSS = sum(e_i²)`, `MSE = RSS/n`, `RMSE = sqrt(MSE)`. These use the same residuals and yield the same optimum on fixed training data. Do not confuse prediction MSE with residual variance estimate RSS/(n-p-1) used in classical OLS inference.
- Interpret slope in target units per predictor unit. Intercept is predicted mean at zero, meaningful only when zero is plausible. Predictions outside the training predictor range are extrapolation, not automatically reliable.
- `statsmodels.formula.api.ols('target ~ x', data=train).fit()` for coefficients, summaries, diagnostics and intervals; scikit-learn `LinearRegression().fit(X_train,y_train)` for pipeline-based prediction. Reconstruct one prediction with intercept and coefficients; confirm library outputs match using identical inputs/encoding.
- Confidence interval for mean response describes uncertainty in estimated mean; prediction interval for an individual future outcome includes residual variability and is generally wider. Coefficient confidence intervals describe parameter uncertainty under assumptions. None is the same as CV error spread. Only use classical inference/intervals if justified by model and dependence assumptions; sports data are often dependent and heteroskedastic.

### Application to this project (recommended, not lecture requirement)

**Implementation in xG:** Use distance/angle scatterplots, grouped observed goal rates with counts, and correlations among continuous features on development only. Point-biserial correlation is Pearson correlation with binary coding; it summarizes association, not probability calibration or causal influence. OLS, RSS and R² are lecture concepts rather than required xG models; prefer a Bernoulli/logistic baseline instead of a linear probability model. Classical OLS intervals are not appropriate substitutes for uncertainty in binary probability prediction. If a worked regression illustration is unnecessary, omit it from submitted modeling code.


## Lesson 3.2 — Multiple regression: coefficients, interactions, and diagnostics

**Source:** `M3L2_multiple_regression_diagnostics_student(2).ipynb`.

### Course concepts and practices

- Multiple OLS: `Y = beta0 + beta1*x1 + ... + betap*xp + epsilon`. A coefficient represents an estimated conditional mean difference per unit increase in that predictor **holding other modeled predictors fixed**, not a causal effect. Marginal single-predictor associations may differ from partial associations because predictors overlap.
- Encode categorical variables using indicator columns. With intercept and all category indicators, columns are linearly dependent (dummy variable trap); reference coding omits one level. Interpret each indicator relative to reference at other predictors' fixed values. Fit encoding inside folds; handle unseen categories explicitly. An identifier with numeric codes is not automatically a quantitative measurement.
- Interactions allow conditional slopes: `y_hat=b0+b1*x+b2*g+b3*x*g`. For g=0, intercept b0 and slope b1; for g=1, intercept b0+b2 and slope b1+b3. Centering x changes reference point and main-effect interpretation, not the fitted relationship when the full interaction model is retained. Use interaction terms only with substantive rationale and validation; maintain main effects when interpreting interactions.
- Examples: home advantage may differ by team strength; halftime deficit may interact with pregame strength. Do not blindly include every possible interaction.
- Coefficient tests and predictive performance answer distinct questions. Classical t-tests rely on a specified model and appropriate error assumptions; a small p-value is not proof of causality or better future predictions. Avoid screening many features by p-values using the full dataset.
- Diagnostics (fit on development, preferably inspect out-of-fold residuals for prediction, and training fit residuals for OLS model diagnostics):
  - Residuals vs fitted: systematic curvature suggests misspecified mean function; funnel/spread change suggests nonconstant variance; overall mean residual zero with intercept is not enough.
  - Residuals vs each relevant predictor and vs date/group: look for remaining pattern, drift, dependence, team-specific error.
  - Q–Q plot: inspect normality of residual distribution, particularly relevant for classical intervals/tests; normal predictor distributions are not required for OLS.
  - Scale-location plot can examine nonconstant residual spread. Leverage concerns unusual predictor combinations; large residual concerns poor fit; influence (e.g. Cook's distance) concerns substantial change in fit when a case is removed. These are different concepts. Unusual games can be valid; investigate, don't automatically remove.
  - Collinearity: similar predictors can destabilize individual coefficient estimates without destroying combined prediction. VIF = `1/(1-R_j²)` using regression of predictor j on others; high VIF is a warning, not an automatic deletion rule. Check correlation and consider justified simplification or regularization within development.
- Use statsmodels `get_influence()`, `sm.qqplot`, and `variance_inflation_factor` as appropriate. Document limitations of classical inference under repeated teams/games, temporal dependence, nonconstant variance, and model misspecification. Do not overclaim significance.

### Application to this project (recommended, not lecture requirement)

**Implementation in xG:** Use the conditional interpretation of coefficients and categorical reference levels in logistic regression. A distance × body-part interaction means the distance slope can differ by body part on the log-odds scale. Reference coding/centering changes interpretation, not the fitted form when equivalent and unpenalized. Distinguish conditional odds ratios from probability-point changes. Check overlap among raw x/y, distance, angle and penalty-area indicator; do not present a correlated variable's coefficient as a causal ranking. Use observed-minus-predicted subgroup averages/calibration for binary errors rather than applying normal-residual OLS assumptions to goals. The notebook's district/advertising/automobile-style diagnostics and conditional comparisons inform this logic; do not recreate those examples in project.


## Lesson 3.3 — Ridge and lasso: shrinking coefficients to improve prediction

**Source:** `M3L3_regularization_nonlinearity_student(2).ipynb`.

### Course concepts and practices

- Ridge (L2): minimize squared residual loss plus a penalty proportional to `sum(beta_j²)`; shrinks coefficients toward zero, stabilizes correlated predictors. Lasso (L1): squared loss plus penalty proportional to `sum(abs(beta_j))`; can set coefficients exactly to zero. Penalty normalizations differ by implementation; document actual library `alpha` convention/settings. Intercept generally unpenalized.
- With alpha near zero, approach OLS where identifiable; larger alpha means stronger shrinkage, greater training bias, possibly lower variance. Lasso selection can be unstable among correlated predictors; zero coefficient is not proof of no relationship. Ridge remains useful when predictors exceed observations or OLS is poorly conditioned.
- Scale quantitative features within each training fold before penalization because units affect the penalty. `make_pipeline(StandardScaler(), Ridge(...))` or `Lasso(max_iter=...)`; tune alpha within development, preferably a small logarithmic grid. Compare coefficients on same scale and CV scores using same folds.
- Polynomial/basis features can represent curves while remaining linear in coefficients. Use `PolynomialFeatures(degree=..., include_bias=False)` with an estimator that fits intercept; scale as appropriate, optionally regularize. Tune degree and alpha with CV rather than test. High degree can be unstable and extrapolate poorly; don't add interactions indiscriminately.
- Ridge/lasso or polynomial regression are valuable optional sensitivity comparisons; a linear baseline plus a tree-based/nonparametric model is a clearer two-class comparison for the rubric.

### Application to this project (recommended, not lecture requirement)

**Implementation in xG:** Use L2-regularized logistic regression as an interpretable baseline if selected; scikit-learn C is inverse regularization strength, not ridge alpha. Scale numerical variables inside each fold and encode categorical variables within the workflow. Report the penalty, solver, C, iterations and convergence. Optional polynomial terms or splines can model curvature in distance/angle while remaining linear in coefficients; tune only inside development. Separate added functional flexibility from coefficient shrinkage. The lecture also presents constrained and penalized formulations and emphasizes that L1-selected variables may change when features overlap. Avoid adding both L1 and spline variants unless they answer an agreed question.


## Lesson 4.1 — Logistic regression: from a binary outcome to a probability

**Source:** `M4L1_logistic_naive_bayes_student(3).ipynb`.

### Course concepts and practices

- For binary `Y∈{0,1}`, `E(Y|X=x) = P(Y=1|X=x) = p(x)` and conditional variance is `p(1-p)`. Linear probability regression can predict outside [0,1], so logistic models log-odds rather than the observed binary response directly.
- Odds = `p/(1-p)`; logit = `log(p/(1-p))`; inverse-logit/sigmoid = `1/(1+exp(-eta))`, where `eta=b0+X@b`. Use stable `scipy.special.expit` and `logit` if reconstructing predictions. `eta=0` means p=0.5. Probabilities lie in [0,1] (strictly interior mathematically for finite score).
- Coefficient b_j: unit increase in x_j changes log-odds by b_j and multiplies odds by `exp(b_j)` holding others fixed. Odds ratio is not a constant probability change, nor a risk ratio. If standardized, one unit corresponds to one training SD; report raw-unit interpretation if appropriate. Categorical reference and interactions work as in regression, on log-odds scale.
- Bernoulli likelihood `prod(p_i^y_i*(1-p_i)^(1-y_i))`; negative log-likelihood is sum of `-[y log(p)+(1-y)log(1-p)]`. Mean is binary log loss. Confident wrong predictions receive strong penalties. Numerical optimization fits coefficients; sklearn logistic regression normally applies a penalty, so do not call it unpenalized maximum likelihood unless configured accordingly. Document `C` (inverse regularization strength), solver, penalty and convergence. Use `statsmodels` if unpenalized coefficient inference is appropriate; perfect separation/collinearity can cause instability.
- Probability prediction is distinct from class decision. `predict_proba` gives estimated probabilities; inspect `classes_` to identify the positive-event column rather than assuming an arbitrary label order. A threshold rule `p>=t` makes hard decisions. A linear logit gives a linear decision boundary for fixed threshold; nonlinear basis or other models can give curved boundaries.
- Multiclass softmax: class score `eta_k`; `p_k=exp(eta_k)/sum_j exp(eta_j)`; probabilities sum to 1; predict argmax by default. Multiclass log loss averages `-log(p_true_class)`. Use stable log-sum-exp or library probabilities. Do not mistake separately fitted one-vs-rest probabilities for a multinomial softmax unless explicitly implemented that way.
- Check probability reconstruction for a selected observation from fitted coefficients/intercept (after matching preprocessing) and compare to `predict_proba`; calculate its log loss independently. Classroom examples use Default, diagnostic data, and handwritten digits; they are examples, not mandatory datasets.

### Application to this project (recommended, not lecture requirement)

**Implementation in xG:** Primary model class: logistic regression. Define `goal=1`, verify `classes_`, extract the event probability via the class index, and reconstruct at least one probability from transformed inputs and fitted coefficients. Show logit, odds and probability relationships, interpret coefficients with their scaling/reference category, and distinguish a curved probability surface from a linear decision boundary on supplied features. Explain why Bernoulli log loss fits the target and why probabilities are the output, not labels. The lesson includes binary and multiclass logistic regression, digit score reconstruction and a noise experiment; multiclass is not needed for xG. Naive Bayes appears in the filename, but the substantive Gaussian Naive Bayes extension is M4L3.


## Lesson 4.2 — Evaluating classifiers: confusion matrices and imbalanced data

**Source:** `M4L2_thresholds_imbalance_student(2).ipynb`.

### Course concepts and practices

State the event and label order. For binary `confusion_matrix(y_true,y_pred,labels=[0,1])`, rows actual, columns predicted, matrix `[[TN,FP],[FN,TP]]`.

| Metric | Formula | Question answered |
|---|---|---|
| Accuracy | (TP+TN)/n | Fraction of all cases correctly labeled |
| Error rate | (FP+FN)/n | Fraction incorrect |
| Recall / sensitivity / TPR | TP/(TP+FN) | Among actual events, how many detected? |
| Specificity / TNR | TN/(TN+FP) | Among actual nonevents, how many correctly rejected? |
| FPR | FP/(FP+TN) | Among actual nonevents, how many false alarms? |
| Precision / PPV | TP/(TP+FP) | Among predicted events, how many real? |
| F1 | 2*precision*recall/(precision+recall) = 2TP/(2TP+FP+FN) | Harmonic mean of precision and recall |
| Balanced accuracy (optional) | (TPR+TNR)/2 | Equal weight to the two class recalls |

- Report event prevalence, actual counts and denominators, and what to do with undefined metrics (e.g. no predicted positives). Accuracy can be high if almost all cases are nonevents; compare to majority-class context. Precision depends on prevalence as well as sensitivity and specificity. F1 ignores true negatives and does not measure probability calibration.
- Class weighting increases relative penalty of minority examples. sklearn `class_weight='balanced'` uses `n/(K*n_k)` for class k in the fitted training data. Weighting can improve recall while lowering precision/specificity; it can distort probability calibration and is not inherently better. Compare on unweighted representative validation/test data unless a weighted evaluation target is explicitly justified. Tune weights in development, not test. Do not perform resampling before splitting.
- For multiclass report confusion matrix counts and row-normalized proportions, class-level precision/recall/F1/support; macro averages give each class equal weight, weighted averages weight by support, micro pools counts (single-label multiclass micro-F1 equals accuracy). Show minority class errors rather than relying solely on weighted summaries.
- Threshold 0.5 is natural for calibrated probabilities with equal binary error costs, but not always optimal. Lower threshold tends to increase sensitivity and FPR; higher does the opposite. Choose threshold based on task and development validation predictions only. If costs are C_FP and C_FN, calibrated posterior probabilities imply threshold `C_FP/(C_FP+C_FN)` under simple constant-cost assumptions. Or predefine a target recall/precision/capacity and optimize within development. Capacity-constrained selection can rank scores rather than use a universal cutoff. Report threshold and rationale, keep it fixed at test. If evaluating only probabilities, explain why no hard cutoff is needed; if showing hard labels, define the rule in advance.

### Application to this project (recommended, not lecture requirement)

**Implementation in xG:** Report development event prevalence and the prevalence-only reference. A 0.5 cutoff may label nearly all shots non-goals; it is not the objective. If no class action is needed, explicitly state no operational threshold was selected. If illustrating decisions, predeclare the cutoff or choose using development only and report TP, FP, TN, FN with positive goal definition. Compare sensitivity, specificity and precision with their distinct denominators. The lesson computes AUC via positive-negative pair comparisons with half credit for ties, illustrates changed cutoffs, class weighting and optional cost/capacity decisions. Weighting can distort natural probabilities; keep unweighted primary xG unless justified and separately evaluated. Report ROC-AUC and optional PR/average precision as ranking metrics, not substitutes for proper scores.


## Lesson 4.3 — LDA and QDA: modeling the predictors within each class

**Source:** `M4L3_lda_qda_student(2).ipynb`.

### Course concepts and practices

These are optional model families; useful if scientifically justified, not necessary when comparing logistic regression and random forest.

- Bayes' rule: `P(Y=k|X=x) = pi_k * f_k(x) / sum_j(pi_j*f_j(x))`, where `pi_k` is class prior and `f_k` is class-conditional feature density. Predict class of highest posterior under equal costs. Estimated priors are commonly training class frequencies; different justified priors move decisions.
- LDA assumes Gaussian class-conditional predictors with class-specific mean vector and shared covariance matrix. Discriminant score `x^T Sigma^-1 mu_k - 0.5 mu_k^T Sigma^-1 mu_k + log(pi_k)` (shared terms cancel); boundaries linear. Estimate class means, pooled covariance and priors from training. More than two classes handled directly.
- QDA assumes separate covariance matrix per class; score includes `-0.5 log|Sigma_k| - 0.5 (x-mu_k)^T Sigma_k^-1 (x-mu_k) + log(pi_k)`, giving quadratic boundaries. More parameters and flexibility; needs enough samples within each class, may be unstable/singular with many correlated/constant predictors. Inspect covariance/rank and warnings, consider regularization chosen in development. QDA need not beat LDA.
- Gaussian Naive Bayes assumes conditional independence of predictors within each class, with a univariate Gaussian per predictor and class. Product of conditional densities times prior (sum logs for stability). This diagonal covariance model may be efficient but correlated predictors can violate assumptions and lead to overconfident probabilities. LDA/QDA use joint class densities; logistic regression models posterior log-odds directly without assuming Gaussian predictors.
- Compare assumptions, data support and performance. Use `LinearDiscriminantAnalysis`, `QuadraticDiscriminantAnalysis`, `GaussianNB` in appropriate pipelines. A hand-computed posterior or discriminant score is an independent check. Do not treat a small p-value or Gaussian assumption as proof of predictive advantage.

### Application to this project (recommended, not lecture requirement)

**Implementation in xG:** Optional comparison only if it answers a substantive question and the numeric feature representation is suitable. LDA assumes class-conditional normal distributions with common covariance; QDA estimates separate covariances, so requires more data and may be singular. Gaussian NB assumes conditional independence of numeric predictors within class, implausible for shot distance and angle derived from the same coordinates. One-hot categories are not Gaussian by construction. Compare on shared folds if used; explain assumptions, covariance diagnostics and prior effects rather than adding the models solely for breadth. The lesson manually reconstructs LDA and NB probabilities and checks package output; this is an excellent example of independent verification. Logistic separation can cause instability in unpenalized fits.


## Lesson 4.4 — Calibration and model evaluation

**Source:** `M4L4_probability_evaluation_student(1).ipynb`.

### Course concepts and practices

For questions about win probability, comeback probability, or expected goals, probability quality is often more meaningful than accuracy alone.

- Calibration: among cases assigned similar probabilities, average predicted probability should resemble observed event fraction. Calibration/reliability plot: x = mean prediction within a bin, y = empirical event rate in that bin; reference diagonal. Show bin counts/support, choose bins reasonably, distinguish sparse-bin noise from clear miscalibration. `calibration_curve` supports uniform/quantile bins. A probability of 0.3 can be correct even when one particular event occurs or does not occur.
- Binary Brier score (one-column convention) = `mean((p-y)^2)`, range [0,1]. Multiclass/all-class convention = `mean(sum_k((p_ik - 1[y_i=k])^2))`, range [0,2]. For binary, the all-class score is exactly twice the one-column score; state convention and use consistently. Lesson 4.4 uses all-class formula for comparisons and explains sklearn's binary `brier_score_loss` convention. Lower is better. Brier measures squared error against observed class indicators, not solely calibration.
- Log loss = `-mean(log(p_i,true_class))`; binary equivalent in section 6.1. Lower better; strongly penalizes near-zero probability assigned to the observed class. Use library numerical safeguards and document any manual clipping. Both Brier and log loss are strictly proper scoring rules: expected loss is uniquely minimized by reporting true probabilities (under their conditions). Realized scores vary with outcomes.
- ROC curve plots TPR against FPR across thresholds; points correspond to different cutoff rules. AUC summarizes ranking; equivalently probability a randomly chosen positive receives higher score than a randomly chosen negative, with half-credit for ties. AUC 0.5 is chance ranking; AUC 1 is perfect ranking, not perfect probability calibration. ROC/AUC can be unchanged by strictly monotonic score transformation while Brier/log loss change.
- Multiclass ROC/AUC: one-vs-rest (or clearly specified alternative), per-class curves and stated averaging method; multiclass probability columns must match labels. Do not apply binary AUC blindly. For imbalanced classes precision-recall curves can supplement ROC (project extension, not a required notebook exercise).
- Calibration, ranking and hard classification answer different questions and may prefer different models. Choose primary metric according to research question, then explain trade-offs. For a comeback probability project, log loss or Brier as primary, AUC and class metrics as secondary, calibration plot, fixed threshold if using hard decisions.
- Optional post-hoc calibration: use `CalibratedClassifierCV` with appropriate within-development folds; the outcomes used to learn calibration mapping must not fit the corresponding base estimator. Never calibrate on test. For time/group data ensure calibration split actually respects the intended boundary (if sklearn default splitter is inappropriate, construct a valid calibration design). Compare calibrated and raw only in development before locking workflow.

### Application to this project (recommended, not lecture requirement)

**Implementation in xG:** Essential. Use log loss as proposed primary metric, Brier as complementary probability score, reliability diagrams with bin counts, and ROC-AUC as a ranking measure. Report exactly which binary Brier convention is used: mean `(p-y)^2` (one column) versus sum over both classes (twice that quantity). Preserve natural prevalence. In calibration bins, x=mean predicted p and y=observed goal proportion, not bin midpoint; note sparse bins and binning choice. Strictly proper rules reward truthful probabilities in expectation; log loss is more sensitive to confident wrong predictions than Brier. Monotone score transformations can preserve AUC while destroying calibration. If calibrating a forest, fit calibration on development-only predictions using appropriate grouped/time splits and compare validation before freezing; never fit to test probabilities/outcomes. Optional multiclass examples not needed. Independent check: calculate probability losses by hand/NumPy and match sklearn conventions.


## Lesson 5.1 — Decision trees: classification and regression

**Source:** `M5L1_decision_trees_student.ipynb`.

### Course concepts and practices

- Parametric model families such as linear/logistic regression specify a finite set of coefficients; trees and KNN allow more flexible data-dependent structures. Nonparametric does not mean no settings or assumptions.
- CART greedily recursively splits predictor space into regions, usually axis-aligned rules such as `x_j <= s`. Greedy local improvements are not guaranteed globally optimal. Each observation traverses one path from root to leaf.
- Classification leaf predicts class proportions, argmax plurality for hard label; Gini impurity `G=1-sum_k(p_k²)` (binary `2p(1-p)`), zero for pure node. Candidate gain = parent impurity minus child impurities weighted by child sample proportions. Weighted data use weighted counts. Pick split with greatest reduction; no target as predictor. Entropy alternative can be considered if justified.
- Regression leaf predicts mean response for squared-error criterion. Split minimizes weighted within-child MSE (equivalently reduces RSS). Piecewise constant predictions; poor extrapolation beyond observed ranges. For a manual check calculate parent and child impurity/RSS for one split and verify weighted reduction.
- Strengths: interpretable rules, nonlinearities and interactions, no scaling requirement for ordinary numeric thresholds. Limitations: instability/high variance, overfitting, greedy choices, bias toward predictors with many possible split points. Pure/small leaves can give overconfident probabilities.
- `DecisionTreeClassifier` / `DecisionTreeRegressor`, `plot_tree`, `export_text`. Tune `max_depth`, `min_samples_split`, `min_samples_leaf`, possibly `max_leaf_nodes` or cost-complexity pruning `ccp_alpha` within development. Pruning path/alphas must not be learned from test; classroom pruning appendix uses CV. Deeper trees generally lower training loss but can worsen validation.
- Impurity-based `feature_importances_` sums weighted reductions attributable to each feature (normalized); not causal and not equivalent to statistical significance. Continuous/high-cardinality variables can receive inflated importance.

### Application to this project (recommended, not lecture requirement)

**Implementation in xG:** Explain CART to motivate forest. For binary classes Gini=1-p^2-(1-p)^2; a split is chosen to reduce sample-weighted child impurity. Leaf goal frequency is a probability estimate. An unrestricted tree can overfit and yield extreme probabilities. Demonstrate one candidate split calculation or an illustrative shallow tree only if useful; do not require a third fitted model. Use depth, minimum samples split/leaf, and optional cost-complexity pruning with development folds. Regression trees use within-leaf squared-error reduction and mean response, not relevant to primary classification. Impurity importance reflects reductions during training; it is not held-out predictive value.


## Lesson 5.2 — Bagging, random forests, and feature importance

**Source:** `M5L2_random_forests_importance_student.ipynb`.

### Course concepts and practices

- Bootstrap sample draws n training rows with replacement, preserving paired `(X,y)`; some rows appear repeatedly and some not at all. Bagging fits many trees to such samples and aggregates their predictions. Regression averages tree predictions; sklearn classification forests average class-probability estimates then choose the largest probability (not necessarily identical to majority vote of hard tree labels).
- Random forest additionally restricts each split to a random subset of predictors (`max_features`). This can decorrelate tree predictions and lower variance by averaging; it doesn't guarantee independence. For B equal-variance predictions with common pairwise correlation rho, average variance is `sigma²*(rho+(1-rho)/B)` under that simplifying assumption. More trees stabilize Monte Carlo variability, but correlated errors and bias remain.
- Key settings: `n_estimators`, `max_features`, `max_depth`, `min_samples_leaf`, `min_samples_split`, `bootstrap`, `random_state`, `n_jobs`. Record actual values (including defaults that affect behavior). Keep grid small: e.g., fixed 200 trees, depth 3/6/None, leaf size 5/15, max_features 0.5/1.0 for regression if feasible. These are proposed settings, not instructor mandates. Tree classifiers/regressors do not generally need scaling, but missing/categorical handling must still be appropriate and fold-contained.
- OOB predictions (optional, project extension) use trees for which a training observation was not sampled; not a substitute for chronological or group-disjoint test/validation in dependent sports data. Prefer consistent held-out CV.
- Compare RF to fitted linear/logistic baseline under same data, split, and metric. Complexity can improve nonlinear prediction but can hurt extrapolation, calibration, interpretability, or performance on small samples. More complex need not win.
- Importance methods (distinct concepts):
  1. Impurity importance: training split gains. Bias toward high-cardinality/continuous features, and importance shared among correlated predictors.
  2. Held-out permutation importance: fix fitted model, shuffle one predictor, compute decline in a chosen score, repeat. Use development validation data if deciding which features to keep; final test importance only after choices locked and for descriptive interpretation. Use coherent permutation scheme when observations are dependent (random shuffling may break realistic time/group structure). `permutation_importance(..., scoring=..., n_repeats=..., random_state=...)`. Correlated substitutes may make individual features appear unimportant. Variation over shuffles is not a confidence interval for future generalization. Importance describes reliance of this model on predictors, not causal effects.
  3. Target-permutation reference experiment: shuffle training outcomes to break feature–target association, refit, recompute importance distribution, compare original statistic. Different from held-out single-feature permutation. A valid p-value requires appropriate exchangeability/permutation structure, especially with repeated teams/time. Do not casually claim variable-level significance from this global null experiment or equate importance with OLS coefficient tests. Optional; not needed for a strong report.
- Forest fitting can be parallelized; more workers do not guarantee faster performance. Notebook examples show nonlinear regression, diabetes and hourly particulate matter; latter uses a random-row split and explicitly notes this does not evaluate future forecasting.

### Application to this project (recommended, not lecture requirement)

**Implementation in xG:** Main complex model: `RandomForestClassifier` if approved. Explain bootstrap aggregation and random candidate features at splits; averaged tree probabilities can reduce variance but correlated trees reduce that benefit. Record n_estimators, max_features, max_depth, min_samples_leaf, seed, class weighting and parallelism; tune small grid inside development. Distinguish impurity-based importance, held-out feature permutation importance and target-permutation null reference experiment (different questions). Prefer validation permutation importance using the full pipeline and original feature columns, optionally jointly shuffle a conceptual feature group. Correlated variables can share/substitute information; spatial/context feature-set ablation more directly answers incremental value. A target permutation p-value requires a valid exchangeability scheme; do not randomly permute dependent shots and claim formal significance. Never use test importance to select features.


## Lesson 5.3 — K-nearest neighbors: classification and regression

**Source:** `M5L3_knn_boosting_comparison_student.ipynb`.

### Course concepts and practices

The actual uploaded notebook is titled *K-nearest neighbors: classification and regression*. Despite `boosting_comparison` in its filename, it does not contain a substantive boosting lesson; do not claim boosting is taught here or required.

- For new input x0, find k nearest training predictor vectors using a justified distance. Classification probability = class fraction among neighbors, hard class = plurality vote (not necessarily >50% for multiclass); regression = mean selected responses. Select neighbors using X only; y enters the vote/mean. Ties follow the implementation's ordering rules.
- Distances: Euclidean `sqrt(sum((x_j-z_j)^2))`; Manhattan/cityblock `sum(abs(x_j-z_j))`; cosine distance `1-dot(x,z)/(||x||*||z||)` for nonzero vectors; Haversine for geographic coordinates in radians (angular distance, convert to distance using radius). Choose distance based on meaning of predictor differences, not test score. Euclidean is a starting point for scaled quantitative predictors.
- Scaling is essential when units differ: large numeric ranges dominate distance. Fit `StandardScaler` inside each fold; include imputation and encoding if relevant. `KNeighborsClassifier` / `KNeighborsRegressor`, `n_neighbors`, `metric`, `weights` (`uniform` or `distance`). Ensure k <= smallest training fold size. High-dimensional/sparse or irrelevant features make distances less informative; avoid dumping team IDs/one-hot columns into KNN without thought.
- Small k is flexible, sensitive to noise, high variance; k=1 can reproduce distinct training cases and give deceptively low training error. Larger k smooths, reducing variance but increasing bias. Select k using development CV. More observations can improve local neighborhoods, but separately generated sample-size examples are not evidence of guaranteed monotonic improvement.
- Inverse-distance weights `w_i=1/d_i`; weighted prediction/probability divides weighted numerator by `sum(w_i)`, not by k. If zero-distance neighbors exist sklearn uses only those exact matches, equally weighted. Uniform vs distance weighting agree at k=1; compare weighting at same k, split, preprocessing to isolate its effect.
- KNN stores training observations, can be slow at prediction, cannot extrapolate response beyond training values with nonnegative weights. Under suitable conditions k can grow with n for consistency; fixed 1-NN not guaranteed optimal. Regression forests and KNN both form local weighted averages in different ways. Manual neighbor-distance/mean/vote check is appropriate.

### Application to this project (recommended, not lecture requirement)

**Implementation in xG:** Optional KNN classifier, not a core requirement. Predict from proportions of goal labels among k nearby training shots; weighted variants give closer points greater influence. Scale numeric features inside folds and justify distance; Euclidean spatial geometry is natural for physical coordinates, but mixed encoded context changes the meaning of proximity. Small k can have high variance and extreme probabilities; large k can oversmooth. Tune k and distance weights using development only; evaluate probability scores, not just accuracy. Lesson covers Euclidean, cityblock/Manhattan, cosine and Haversine distances, classification and regression, sample size, and bias–variance. Haversine is for geographic coordinates, not a soccer pitch. No substantive boosting lesson is present despite the filename; boosting is not a course-derived project requirement.


## Cross-cutting exploration and interpretation

### Focused development-only EDA

- Document data collection context, provenance, units, sample eligibility, period, source URL/DOI, license and whether raw data may be redistributed. Describe observational dependence and possible selection bias.
- Produce a small dataset summary (rows, dates, groups, features, missingness, target distribution, event prevalence where applicable).
- Use histograms/boxplots for distributions; scatterplots for quantitative associations; group summaries/plots for categories; correlation table if useful. Explain each figure, avoid plot dumping. Label axes and units, use legible fonts and marker/linestyle/labels beyond color alone.
- Investigate extreme values, implausible records, missing predictors, class imbalance, repeated IDs, shifts over time, sparse categories, correlated features and possible nonlinear patterns. Do not discard unusual but valid cases merely to improve error.
- Correlation summarizes linear association, not causation or all relationships. Inspect scatterplots before relying on Pearson r; a nonlinear relation can have near-zero r. Correlation is invariant under positive affine unit changes (negative scaling flips sign); slopes retain units.
- Keep EDA on development data. Final test diagnostics are permitted after choices are frozen, for interpretation only; do not use them to redesign and re-report an optimistic test score.

### 5.4 Regression evaluation metrics (Modules 2–3, 5)

| Metric | Calculation (n evaluation cases) | Interpretation |
|---|---|---|
| MAE | mean(abs(y - y_hat)) | Typical absolute error, in response units; easy to communicate |
| MSE | mean((y - y_hat)^2) | Penalizes large errors; squared units |
| RMSE | sqrt(MSE) | Same units as target; more weight on large misses |
| R² | 1 - sum((y - y_hat)^2)/sum((y - mean(y))^2) | Relative to constant evaluation-set mean reference; may be negative on unseen data |
| Mean signed residual | mean(y - y_hat) | Directional under/overprediction, not overall accuracy |

- For football margin use MAE in points as a possible primary metric; RMSE complements it when blowouts matter. Choose based on the intended question, not favorable results. Use the same evaluation observations for all models. An R² near zero or negative does not mean the computation is necessarily incorrect; the mean reference can outperform the fitted model. R² is problematic for constant targets.
- Report actual vs predicted scatter with identity line, residual histogram or residual-vs-predicted, errors by meaningful predeclared subgroup, and MAE/RMSE per model. Include signed error and sample size by subgroup; avoid declaring subgroup trends from tiny counts. Analyze whether extreme margins are systematically underpredicted.
- Independent verification example: recompute MAE/RMSE from saved paired predictions using NumPy or arithmetic by hand. For a manual subset compare against the library metric on the exact same subset, and ideally verify the full metric independently too.

### Results, uncertainty, sensitivity, and independent checks

### Minimum results package

- One table with baseline and complex model, exact chosen settings, mean CV/validation primary metric and fold variation, final test primary/secondary metrics. Separate training, validation and test columns/labels. Include units, sample size and metric direction. Do not report the best fold as overall performance. CV used for selection is development evidence, not fully independent estimate of chosen model.
- One or more focused error plots and subgroup tables answering the research question. For regression residuals and prediction scatter; for classification calibration and ROC/confusion matrix as appropriate. Use matching held-out observations. Discuss actual magnitude and practical importance, not just rank.
- Explain why a model may perform better or worse in terms of bias–variance, flexibility, assumptions, feature relevance, noise, class imbalance, and sample size. No causal conclusions without supporting study design.
- Uncertainty: show fold-level variation and sample sizes; discuss sampling variability and dependence. If time permits, predefine a paired bootstrap of test metric difference using meaningful independent clusters/blocks (e.g. matches for shot data; season/week blocks where justified). Do not bootstrap individual correlated rows and call intervals valid. If only a few clusters exist, state limitations and use descriptive sensitivity rather than claiming precise confidence intervals. This bootstrap evaluation extension applies the resampling principle from 5.2; not explicitly required by the course or automatically justified.
- Sensitivity: use development comparisons with fixed splits/metrics to assess effects of rolling window length, regularization, forest depth, feature subset, early-season exclusions, class weighting, or threshold. Isolate one change when interpreting its effect; compare alternatives before freezing. A test sensitivity analysis should be predefined and descriptive, not a route to choosing new best model. State what changed and what stayed fixed.

### Independent check (mandatory)

Make the check consequential, genuinely independent of the original implementation, and document the actual result. Examples:

- Manually calculate a metric using a few saved actual/predicted pairs; compare to library on the same pairs; independently calculate whole test metric via NumPy. Verify units/sign and rows.
- Reconstruct linear/logistic prediction from fitted parameters and processed feature vector, confirm against library prediction.
- Independently verify a rolling feature using raw dated records from one or more games (first/last rows, season boundary, game ID excluded); this directly tests leakage and is especially valuable for sports.
- Independently count confusion matrix outcomes and recompute recall or precision; verify label ordering; independently compute log loss/Brier and verify convention.
- Check train/test/fold IDs, dates, joins, and absence of overlaps. These checks complement rather than replace a meaningful independent calculation.

Illustrative code (requires actual saved predictions; not executed):

```python
import numpy as np
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
actual = np.asarray(y_test).reshape(-1)
pred = np.asarray(pred_test).reshape(-1)
assert actual.shape == pred.shape and actual.size > 0
assert np.isfinite(actual).all() and np.isfinite(pred).all()
manual_mae = np.abs(actual - pred).sum() / actual.size
manual_rmse = np.sqrt(((actual - pred)**2).sum() / actual.size)
assert np.isclose(manual_mae, mean_absolute_error(actual, pred))
assert np.isclose(manual_rmse, root_mean_squared_error(actual, pred))
print(manual_mae, manual_rmse)
```

For probability checks, use event probability in correct label column: `np.mean((p-y)**2)` for one-column binary Brier; check against `brier_score_loss` and distinguish all-class convention. For multiclass log loss, verify true-class probability indexing and rows sum to one. Report sample IDs/values, manual and library result, any discrepancy and correction. Do not fabricate a passing check or claim a teammate ran it if they did not. The group should conduct and understand an independent check, not merely cite assistant assurances.


## Course-to-project implementation matrix

| Course lesson | Notebook evidence in this project | Priority |
|---|---|---|
| M1L1 | Vectorized geometry, shape checks, manual numerical check | Core |
| M1L2 | Schema, missingness, IDs, checked joins, group summaries | Core |
| M2L1 | Task contract, probability target, chosen loss | Core |
| M2L2 | Match/time partition, fold-fitted pipeline, test freeze | Core |
| M2L3 | Identical development folds, tuning rule, complexity comparison | Core |
| M3L1 | Training-only associations and meaningful units; regression background | Relevant |
| M3L2 | Conditional coefficient interpretation, reference levels, interactions/collinearity | Relevant |
| M3L3 | Scaling and logistic shrinkage; optional nonlinear basis | Relevant |
| M4L1 | Logistic fit, predict_proba, odds, Bernoulli likelihood | Core |
| M4L2 | Event prevalence, optional thresholds, ranking metrics | Core concepts; threshold optional |
| M4L3 | Alternative generative classifiers and their assumptions | Optional |
| M4L4 | Proper scores, calibration, ROC-AUC, manual score check | Core |
| M5L1 | CART explanation and tree complexity | Core concept |
| M5L2 | Random forest, ablation, permutation importance | Core |
| M5L3 | KNN and distance/scaling trade-offs | Optional |

## Source navigation

The following is a compact map of the instructional sections in the actual uploaded notebooks (heading text only, not copied exercises or media). Use it to locate the relevant original lecture when a detail needs checking. Code examples in this reference are illustrative, not project code.


### 1.1 — `M1L1_arrays_broadcasting_student(2).ipynb`

NumPy: from arrays to broadcasting; Where we are going; 1. Why NumPy?; Our first array calculation; 2. Create an array and read what NumPy knows; A short tour of numerical summaries; Check 1: arrays and shapes; 3. Two-dimensional arrays: observations and variables; Select values with a condition; A brief but important note about views and copies; 4. Summaries along rows or columns; Elementwise multiplication and matrix multiplication; Check 2: two-dimensional arrays and axes; 5. Broadcasting: use a smaller array across a larger one; Standardize each quiz; One value per student needs an explicit column shape; Broadcasting and `@` can express the same weighted total; 6. Performance deep dive: what the compact expression hides; Broadcasting versus a Python outer loop; 7. Integrated practice; 8. Review; Optional reference — useful commands to revisit later; One-page takeaway; Sources.


### 1.2 — `M1L2_pandas_tables_student(2).ipynb`

pandas: from labeled tables to grouped summaries; Where we are going; 1. Why pandas?; A first DataFrame; 2. Inspect before analyzing; 3. Select columns and rows; Filter rows with a condition; 4. Create and update variables; Try it: select, filter, and calculate; 5. Read a CSV file and check the result; Rename or remove columns; Add compatible rows with `concat`; Missing means “not observed,” not zero; If you replace a missing value, preserve what happened; 6. Summarize within groups; 7. Modern extension: labels align automatically; 8. Modern extension: join related tables safely; Integrated practice; A compact pandas workflow; Command reference; Sources and updates.


### 2.1 — `M2L1_problem_model_loss_student(3).ipynb`

Statistical learning: tasks, data, models, and loss; What is statistical learning?; What you should be able to do; 1. Start with a task; Prediction and inference are different goals; 2. From a task to training data; The joint distribution and the data we observe; A small table; What has to be true of the training data?; Optional example: an image is also a feature vector; 3. Models and learning; A model family is the set of rules we allow; The model family controls the patterns that can be learned; 4. Loss functions tell us what “best” means; A loss calculation by hand; Fitting selects the lowest-loss member of the family; Least squares can search the whole linear family; Squared and absolute loss respond differently to unusual values; The same model family can produce different fitted lines; 5. Likelihood gives another route to a fitting criterion; A brief look ahead: identifiability and consistency; Why use the log-likelihood?; Normal errors connect maximum likelihood and least squares; 6. Put the pieces together; Try it: specify a learning problem; Check your understanding; Keep these ideas; References.


### 2.2 — `M2L2_splits_pipelines_leakage_student(3).ipynb`

Training error, new-data error, and honest evaluation; Start with the question; From fitting a model to evaluating it; 1. Training error and new-data error; Predict before fitting; Set up Python; First, apply the fitted models to one new sample; Keep the fitted models fixed and generate new outcomes; What overfitting means; 2. Splitting one dataset by purpose; 3. Why validation and test data have different jobs; 4. Leakage: information crosses the intended boundary; Commands used in the workflow example; A common mistake; Try it: trace the information path; Check your understanding; Keep these ideas; References.


### 2.3 — `M2L3_cross_validation_bias_variance_student(3).ipynb`

Model complexity, bias–variance, and cross-validation; Start with the question; From one held-out split to repeated validation; 1. What cross-validation repeats; Set up Python; 2. Model complexity and nested families; 3. Bias and variance require repeated possible training samples; A bullseye analogy; Deriving the squared-error decomposition; Optional connection: model complexity and the three error terms; 4. Use cross-validation to compare complexity inside development data; Commands used below; A common mistake: build a test-error curve; Try it: apply a predeclared simplicity rule; Check your understanding; Keep these ideas; References.


### 3.1 — `M3L1_correlation_simple_regression_student(2).ipynb`

Correlation and simple linear regression: from association to prediction; Where we are going; By the end, you should be able to; Start with the scatterplot; Set up Python; Calculate one correlation; Changing units does not change the strength; Association is not causation; Try it; Check your understanding; From correlation to a fitted line; Start with the model and the loss; The same residuals reported three ways; Where the least-squares formulas come from; If time: find the same line with an optimizer; Worked case study: district demographics; The scikit-learn fit, predict, and score pattern; What residual plots can tell us; If time: linear in coefficients does not require a straight raw-data plot; Keep these ideas; Connection to assessed work; References and reproducibility.


### 3.2 — `M3L2_multiple_regression_diagnostics_student(2).ipynb`

Multiple regression: coefficients, interactions, and diagnostics; Where we are going; By the end, you should be able to; Set up Python; Extend the same model family to several predictors; One predictor at a time versus several predictors together; Predict for one new market; Categorical predictors: from labels to a regression equation; One-hot encoding creates indicator columns; Why a full set of indicators plus an intercept is not identifiable; Reference coding removes the duplicate column; Add a quantitative predictor to the categorical comparison; Encode all categorical predictors inside the fitting workflow; Interactions allow different slopes; Automobile example: when a category needs an interaction; Compare the automobile models on the same held-out cars; A categorical predictor with more than two levels; Turn the interaction coefficients into three fitted equations; If time: coefficient tests and prediction answer different questions; Use each diagnostic to ask a specific question; Apply the diagnostics to the Advertising model; Collinearity makes individual coefficients harder to separate; Try it; Check your understanding; Keep these ideas; Connection to assessed work; References and reproducibility.


### 3.3 — `M3L3_regularization_nonlinearity_student(2).ipynb`

Ridge and lasso: shrinking coefficients to improve prediction; Where we are going; By the end, you should be able to; Set up Python; Why add a penalty?; Compare the fitted coefficients; If time: more predictors than observations; Optional extension: add curves with basis functions; Try it; Check your understanding; Keep these ideas; Connection to assessed work; References and reproducibility.


### 4.1 — `M4L1_logistic_naive_bayes_student(3).ipynb`

Logistic regression: from a binary outcome to a probability; What changes when the response is yes or no?; Start with the ordinary regression equation; The mean of a binary response is a probability; Set up Python; See where a fitted line leaves the probability range; Put the probability on the linear predictor's scale; Probability, odds, and log-odds; Derive the logistic probability; Look at the two scales; Interpret a logistic coefficient; Categorical predictors use the same indicator coding as regression; Try it: an odds multiplier smaller than one; How do we estimate the coefficients?; Define the probability for observation $i$; The probability of the outcome that occurred; Multiply the observed-outcome probabilities to form the likelihood; Compare two candidate fits by hand; Take the logarithm: a product becomes a sum; Negate one contribution to obtain an individual loss; Average the individual losses; Check the two candidates in Python; What does log loss penalize?; Numerical fitting and the role of a penalty; Classification within the statistical-learning framework; Default example: what does an extra \$100 of balance mean?; Reserve accounts for a final comparison; Fit the Bernoulli model; Predict at balances of \$1,000 and \$2,000; Put the fitted probabilities beside the training outcomes; From probabilities to class decisions; A nonlinear probability can have a straight decision boundary; Change the model family: straight and curved boundaries; Several predictors: a diagnostic-data example; Inspect the inputs and the two probability columns; Compare training fit with test performance; What are the coefficient units after scaling?; Practice: reconstruct a probability and change a decision; Check your understanding; Recognize handwritten 0s and 1s; Reconstruct one image's score; Compare two images using the same coefficients; Multiclass logistic regression: more than two classes; Optional experiment: what happens when the pixel measurements are noisy?; References and checks.


### 4.2 — `M4L2_thresholds_imbalance_student(2).ipynb`

Evaluating classifiers: confusion matrices and imbalanced data; Evaluating binary classifiers; Set up Python; Return to the Default example; Fit the model, then keep its predictions separate from the outcomes; Turn the probabilities into predicted classes; The confusion matrix; Summarizing the confusion matrix; Overall accuracy; How much can a high accuracy hide?; Sensitivity: accuracy among the actual positives; Specificity: accuracy among the actual negatives; Apply the same calculations to our fitted model; Try it: decide which denominator answers the question; The imbalanced-data problem; Why can the smaller class receive too little attention?; Give observations in the smaller class more weight; What does `class_weight="balanced"` do?; Precision and F1; Precision asks a different question from sensitivity; Separate the two ideas with four observations; F1 combines precision and recall; Why does the event frequency matter for precision?; Example 1: diagnostic-data classification; Example 2: recognizing handwritten 0s and 1s; More than two classes: the full digit problem; Counts and within-class proportions; Precision, recall, F1, and support for each class; Read the averages without losing the individual classes; Try it: explain the results for digit 8; Look at the images behind the errors; ROC curves: look across the cutoffs; Build a small ROC curve from the counts; What does AUC mean?; What changes with a better model?; Calculate the second AUC two ways; Watch both ROC calculations; The Default ROC curve; Optional extension: choose a cutoff using stated costs; A probability-based benchmark; Evaluate the fixed rule on the reserved accounts; What if there is room to review only 30 accounts?; Check your understanding; References.


### 4.3 — `M4L3_lda_qda_student(2).ipynb`

LDA and QDA: modeling the predictors within each class; Why consider another method?; Set up Python; Bayes' theorem for classification; Work through one observation; Linear discriminant analysis with one predictor; Estimate the model from training observations; Predict a new observation; Why is the LDA boundary linear?; Priors move the boundary; Try it: the same observation, a different prior; More than two classes; Example 1: one diagnostic measurement; Fit LDA using mean radius; Several predictors: means and covariance matrices; The multivariate normal density; Derive the multivariate LDA score; Check the multivariate calculation against the fitted model; Example 2: recognize handwritten digits with LDA; Fit and evaluate the multiclass model; Quadratic discriminant analysis; Compare LDA and QDA on diagnostic data; Compare LDA and QDA on the digit problem; Compare with logistic regression; Explore complete separation; Read the two plots together; Return to the diagnostic comparison; Compare the three methods on the same digit images; What we have learned about the models; Optional appendix: covariance diagnostics for QDA; Try unregularized QDA on the diagnostic data; Inspect the within-class pixel variation; Read the stabilized fit's diagnostics; Optional extension: Gaussian Naive Bayes; Reconstruct a Naive Bayes probability; Check the assumptions, not just the names; Compare all four methods on the same digit images; Look at the model families side by side; References and checks.


### 4.4 — `M4L4_probability_evaluation_student(1).ipynb`

Calibration and model evaluation; Calibration; How the calibration curve works; Fit the three models to the diabetes data; Slice the fitted probabilities and calculate the two averages; Watch how the calibration curve is built; What does calibration tell us?; Evaluating models; Proper scoring rules; A race: tied for first or the only winner?; A numerical example: a rule that ignores differences within each class prediction; 1. Brier score; The binary convention; 2. Log score; Building up the expected log loss; Why does the true probability give the unique minimum?; Why are there different scores?; Diabetes example; ROC and AUC; Same AUC of 1, very different calibration; Cancer example; Compare the two examples; Multiclass example: image classification; Read one row of class probabilities; ROC and AUC for more than two classes; What to look for when comparing models; Optional reference: why are Brier and log score strictly proper?; Expected Brier loss; Expected log loss; Optional extension: can calibration be improved?; References and reproducibility.


### 5.1 — `M5L1_decision_trees_student.ipynb`

Decision trees: classification and regression; Module roadmap; Parametric methods; Non-parametric methods; 1. Decision Trees; 2. Classification Trees; Why is this called a decision tree?; Advantages and Disadvantages; Choosing splits; CART and Gini impurity; Compare candidate splits; Watch the greedy search build the tree; Move the split and calculate Gini; CART in sklearn; Mitigating overfitting; Variable Importance; 2.  Regression Trees; Choosing regression splits; CART and MSE reduction; Diabetes; Particulate Matter; A way to reduce instability; Summary: classification versus regression; Optional supporting material: pruning and cross-validation; References.


### 5.2 — `M5L2_random_forests_importance_student.ipynb`

Bagging, random forests, and feature importance; Module roadmap; Random forests; Classification forests; How to build the forest; Bootstrap aggregation; Ensembles; Bootstrapping; Bagging classification trees; Why combining predictions can help; Random subsets of predictors; Why sample predictors?; The random forest algorithm; Watch a bootstrap sample become a forest; Explore the bootstrap samples and predictions; Historical naming note; Random forests in sklearn; Controlling forest complexity; Variable importance; Impurity-based importance in scikit-learn; 2. Regression forests; From independent datasets to one observed dataset; Bootstrap reminder; Random feature subsets; Why restrict candidate features?; Regression forest algorithm; Nonlinear regression with two predictors; Diabetes; Beijing particulate matter; Variable importance, permutation testing, and p-values; Held-out permutation importance; Summary; References.


### 5.3 — `M5L3_knn_boosting_comparison_student.ipynb`

K-nearest neighbors: classification and regression; Module roadmap; Parametric methods; Nonparametric methods; Nearest-neighbor classification; KNN algorithm; Watch distance become a prediction; Move the query and recompute the neighbors; Distances; Euclidean distance; Cityblock distance; Cosine similarity and distance; Haversine distance; Choosing a distance; Why scale matters; Choosing the number of neighbors; Advantages and limitations; Example 1: Digit classification; Why can 1-NN work well here?; Example 2: Breast cancer; Example 3: Faces; Example 4: Sample size; Distance-weighted classification; 2. Nearest neighbors regression; Distance recap; Number of neighbors; Bias and variance experiment; Diabetes; Particulate matter; Distance-weighted regression; References.

