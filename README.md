# Predicting Insurance Costs

Regression on 1,338 medical insurance records. The notebook is built around a residual plot: plain linear regression scores a respectable R-squared and is quietly misspecified, and the diagnostics say exactly what is missing.

Dataquest guided project, Data Scientist in Python path.

## The residual plot found what the score hid

Plain linear regression scored R-squared 0.7836, the kind of number that ends a notebook. Its residuals were not noise:

| Group | n | Mean residual, before | Mean residual, after |
|---|---|---|---|
| Non-smoker, BMI < 30 | 95 | +$1,506 | -$112 |
| Non-smoker, BMI >= 30 | 119 | -$1,897 | -$408 |
| Smoker, BMI < 30 | 24 | **-$7,957** | +$877 |
| Smoker, BMI >= 30 | 30 | **+$7,162** | -$1,092 |

The model over-predicted lean smokers by nearly $8,000 and under-predicted obese smokers by over $7,000, consistently and in opposite directions. That is a model forced to apply one BMI slope to two groups that do not share one.

Two interaction terms (`smoker x bmi`, `smoker x obese`) fixed it:

| | RMSE | MAE | R-squared |
|---|---|---|---|
| Linear, no interaction | $5,796 | $4,181 | 0.7836 |
| **Linear + interactions** | **$4,330** | **$2,378** | **0.8792** |

MAE fell 43%, far more than R-squared suggests, because the errors that vanished were the large systematic ones.

## What the coefficients say

| Effect | Non-smoker | Smoker |
|---|---|---|
| Per extra BMI point | **-$3.37** | **+$461.51** |
| One-off, crossing BMI 30 | +$327 | **+$15,778** |

For a non-smoker, BMI is worth essentially nothing. For a smoker it is worth about $462 per point plus a $15,778 step at the obesity threshold. So the smoking premium is not one number:

| At BMI | Smoking premium |
|---|---|
| 22 | $11,635 |
| 28 | $14,424 |
| 32 | $31,735 |
| 38 | $34,525 |

It nearly triples across the threshold. The single-coefficient model reported one flat $23,651 for every smoker, which is wrong for almost everybody: far too high for lean smokers, far too low for obese ones. Averaging two populations is how a model stays accurate on aggregate while being wrong about each individual.

Raw group means confirm the structure independently of any model:

| Group | n | Mean charges |
|---|---|---|
| Non-smoker | 1,064 | $8,434 |
| Smoker, BMI < 30 | 129 | $21,363 |
| Smoker, BMI >= 30 | 145 | $41,558 |

## Two targeted interactions beat every automated alternative

| Model | RMSE | MAE | Test R-squared |
|---|---|---|---|
| **Linear + 2 interactions** | **$4,330** | **$2,378** | **0.8792** |
| Gradient boosting (not told) | $4,354 | $2,469 | 0.8779 |
| Random forest (not told) | $4,364 | $2,471 | 0.8773 |
| Decision tree, depth 4 (not told) | $4,593 | $2,698 | 0.8641 |
| Ridge on all degree-2 interactions | $4,632 | $2,893 | 0.8618 |

The tree ensembles reach almost the same place without being told anything, which is the honest check that the gain came from the interaction rather than from anything clever. And the shotgun approach lost: every pairwise interaction scored worse than the two the residual plot identified, because the rest were noise.

Across 20 folds rather than one split:

| Model | CV R-squared | std | min | max |
|---|---|---|---|---|
| Linear, no interaction | 0.7432 | 0.0482 | 0.6324 | 0.8269 |
| **Linear + interactions** | **0.8626** | 0.0369 | 0.7939 | 0.9307 |
| Random forest | 0.8519 | 0.0383 | 0.7761 | 0.9256 |
| Gradient boosting | 0.8496 | 0.0379 | 0.7787 | 0.9221 |

The spread between models (0.1194) is about three times the fold noise (0.0403), so this ranking is real. The 0.011 gap between the linear model and the ensembles is not.

## The log transform looked like an improvement and was not

`charges` has skew 1.52; `log(charges)` has skew -0.09, so a log transform is the obvious reflex.

| Evaluation | R-squared |
|---|---|
| Computed in log space | 0.8219 |
| Back-transformed to dollars, naive | **0.6050** |
| Back-transformed, Duan smearing correction | **0.4100** |
| Dollar-space model, for comparison | **0.8792** |

The log-space 0.8219 is the trap: it measures error in log units while every other number measures dollars, so it is not comparable to anything. On the scale anyone cares about, the log model scores 0.605 against 0.8792.

The smearing correction made it **worse**. Duan smearing assumes homoskedastic, identically distributed log residuals; here the target is a mixture of three populations, so one global factor of 1.13 overcorrects, pushing the mean prediction to $15,233 against an actual $12,968. A textbook correction applied to data that violates its assumption is worse than no correction.

The underlying reason: taking logs does not produce a bell curve here, it produces two bumps. Logs fix skew, and the problem was never skew, it was that this target is several populations stacked together.

## A bug worth recording

The first version created a `smoker_bin` column and also passed `smoker` through `get_dummies`, producing two identical features. Nothing errored. The least-squares solver split the coefficient exactly in half, reporting $703.85 twice where the true main effect was $1,407.70. Predictions, RMSE and R-squared were all unaffected, so no score would have caught it. Only the interpretation was wrong, which in a notebook about reading coefficients is the entire output. The duplicate-column and matrix-rank check in section 6 exists because of that.

## Method

1. Profile and quality check (1 exact duplicate row, no missing values).
2. Examine the target distribution on both raw and log scales, noting it is multi-modal rather than merely skewed.
3. EDA, including the age-vs-charges and BMI-vs-charges scatters split by smoking status, which reveal the three bands.
4. Fit linear regression as the baseline and read its coefficients.
5. **Diagnose the residuals** against fitted values and against BMI, split by smoking status, and quantify the bias per group.
6. Respecify with the two interactions the residuals called for, then re-check the same diagnostic table.
7. Compare against a depth-4 tree, random forest, gradient boosting and Ridge on all degree-2 interactions, then across 20 repeated folds.
8. Test the log transform, back-transforming honestly and reporting the smearing correction.

## Limitations

- The BMI 30 threshold was taken from the clinical definition, not fitted. The exact break location was not optimised.
- 268 test rows, and the key smoker subgroups hold only 24 and 30 records. The residual means that carry the argument rest on a few dozen rows each.
- One exact duplicate row was left in and noted; with no ID column a double entry cannot be distinguished from two identical people.
- Observational data, so every coefficient is an association. Smoking status is self-reported and correlates with things not in the dataset, so the premium figures describe this pricing data, not the causal cost of smoking.
- Region explains almost nothing (importance 0.001 to 0.003), so its coefficients should not be interpreted.
- No prediction intervals. The visible heteroskedasticity means a single global error figure understates uncertainty for high-cost customers.
- A widely circulated teaching dataset of uncertain provenance, not a real insurer's book.

## Stack

Python, pandas, NumPy, scikit-learn (LinearRegression, Ridge, PolynomialFeatures, DecisionTreeRegressor, RandomForestRegressor, GradientBoostingRegressor, RepeatedKFold), matplotlib, seaborn.

## Files

- `notebook.ipynb`: the full analysis with executed outputs and figures.