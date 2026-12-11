# The Model They Want to Act On

**ECON 5200 · Causal Machine Learning & Applied Analytics · Problem Set 5**

## Objective

A subscription business wants to use its churn model to decide who gets a retention discount, by targeting the customers most likely to cancel. I built a churn model, evaluated it as if it would be deployed, and showed on a simulated world with a known answer why predicting churn is not the same as finding the customers a discount would keep.

## Methodology

- **Simulated world:** I simulated 10,000 customers in four segments, each with its own base churn and true response to the discount. The responsive segment is not the riskiest. Half of the customers were given the discount at random.

  | Segment | Share | Base churn | True response |
  |---|---|---|---|
  | Lost causes | 25% | 0.60 | 0 |
  | Persuadables | 30% | 0.30 | +0.15 |
  | Sure things | 35% | 0.05 | 0 |
  | Sleeping dogs | 10% | 0.15 | −0.05 |

- **Pipeline:** a scikit-learn Pipeline (imputation, scaling, one-hot encoding, estimator) with every step fitted inside the CV folds. I measured the leak from preprocessing before the split, both for plain scaling and imputation and for outcome-based feature selection.
- **Model selection:** penalised logistic regression and a random forest, each tuned by cross-validation and compared on average precision with paired bootstrap intervals.
- **Deployment metrics:** AP, ROC AUC, Brier score and log loss with intervals, a calibration check (ECE, Platt and isotonic), top-decile lift, and expected revenue retained at several targeting depths.
- **Threats to identification:** the growth team's claimed value compared with the true value on the simulated truth, uplift estimated from the randomised discount, and a costed experiment design.
- **Uplift (AI-assisted):** T-learner and S-learner estimators with a Qini curve against risk targeting, scored against the recorded true uplift.

## Key Findings

**The model predicts churn well.** Its test AP is 0.528 [0.481, 0.574] against a no-skill rate of 0.257, its ROC AUC is 0.778, and its top-decile lift is 2.28. It is well calibrated on average (0.262 predicted vs 0.257 actual).

**Plain preprocessing barely leaks, and a step that uses the outcome leaks a lot.** With imputation and scaling done before the split, the optimism is about zero. With outcome-based feature selection, CV overstates AP by 0.133.

**Targeting by risk wastes the budget.** At 30% depth, the growth team's assumptions claim a net of +$22,708. On the simulated truth the risk rule nets −$18,174, with $23,750 spent on customers the discount cannot help. Targeting by true uplift nets +$33,864.

**Uplift models found some real structure, but it is noisy.** The T-learner's top decile has a true uplift of 0.070, against 0.002 for risk targeting and a ceiling of 0.150.

**The recommendation:** stop allocating discounts by churn risk, and run a risk-stratified randomised test of 4,788 customers (2,394 discounted, $119,700 in discounts) to learn who the discount actually changes.

## Repository Contents

| File | Description |
|---|---|
| `Econ_5200_PS5.ipynb` | Full problem set notebook with rendered output |
| `src/churn_pipeline.py` | `build_pipeline`, `evaluate` and `targeting_value`, with leak-checking assertions |
| `ai-appendix.md` | Phase 4 AI transcript: prompts, raw replies and the changes I made |

## Data

All data are simulated with a fixed seed (`seed = 42`). The planted parameters and every headline number are printed in the notebook's final Truth and headline numbers cell.
