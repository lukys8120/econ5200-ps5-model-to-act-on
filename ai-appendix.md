# AI Appendix — ECON 5200 PS5: The Model They Want to Act On

## Tools and dates
- Model: Claude Opus 5.5 (claude.ai chat), 11 December 2026
- Used for: Task 4.1 (uplift estimators and Qini curve) and Task 4.2 (engagement memo)
- Not used in Phases 1–3 (prohibited by the brief)

## Task 4.1: Uplift, properly

### Version 1 prompt (the given prompt, as sent)

```
[Prep] Act as a data scientist who has deployed uplift models for
retention targeting and has seen them fail.

[Request] I have a churn model and simulated data where the true
response to a discount is heterogeneous and uncorrelated with churn
risk, and the discount was given at random to half the customers.
Implement a two-model uplift estimator (a T-learner) -- separate
models for treated and control, differenced -- and a single-model
S-learner alternative -- one model with the discount as a feature,
scored with it switched on and off -- then produce a Qini curve
comparing both against targeting by predicted churn risk.

[Iterate] scikit-learn and numpy. Reuse my feature matrix and my
recorded true uplift so I can score the estimators against truth.

[Mechanism Check] Explain what data an uplift model REQUIRES that a
churn model does not, and why fitting one on purely observational
data does not solve the identification problem I described.

[Evaluate] On my data, how much better is uplift targeting than risk
targeting, and do the two estimators recover the true
heterogeneity or just noise?
```

### Version 1 reply (raw)

I can't run code in this chat and no data was attached, so the script below takes your arrays as inputs. The numbers come from your run.

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

# ---- your arrays ----
# X: (n,p) | t: (n,) 1=discount | churn: (n,) 1=churned
# tau_true: (n,) P(churn|no disc) - P(churn|disc)  (positive = discount helps; flip sign if yours is reversed)
# risk: (n,) your churn model's P(churn)
y = 1 - churn  # retained, so uplift = extra retention
tr, te = train_test_split(np.arange(len(y)), test_size=0.5, stratify=2*t + y, random_state=0)

def gbm():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                          min_samples_leaf=100, random_state=0)

def t_learner(X, t, y, Xn):
    m1 = gbm().fit(X[t == 1], y[t == 1])
    m0 = gbm().fit(X[t == 0], y[t == 0])
    return m1.predict_proba(Xn)[:, 1] - m0.predict_proba(Xn)[:, 1]

def s_learner(X, t, y, Xn):
    m = gbm().fit(np.column_stack([X, t]), y)
    p = lambda v: m.predict_proba(np.column_stack([Xn, np.full(len(Xn), v)]))[:, 1]
    return p(1) - p(0)

def qini(score, t, y):
    o = np.argsort(-score, kind="stable"); t, y = t[o], y[o]
    nt, nc = np.cumsum(t), np.cumsum(1 - t)
    ratio = np.divide(nt, nc, out=np.zeros(len(nt)), where=nc > 0)
    return np.r_[0, np.cumsum(y * t) - np.cumsum(y * (1 - t)) * ratio]

def qini_coef(q):  # mean gap above the random line, in customers
    return (q - np.linspace(0, q[-1], len(q))).mean()

Xtr, ttr, ytr, Xte = X[tr], t[tr], y[tr], X[te]
tt, yt, tau = t[te], y[te], tau_true[te]
rng = np.random.default_rng(1)
scores = {
    "T-learner": t_learner(Xtr, ttr, ytr, Xte),
    "S-learner": s_learner(Xtr, ttr, ytr, Xte),
    "Churn risk": risk[te],
    "Placebo T (shuffled t)": t_learner(Xtr, rng.permutation(ttr), ytr, Xte),
    "Oracle (true uplift)": tau,
}

frac = np.linspace(0, 1, len(te) + 1)
k = len(te) // 5
oracle20 = np.sort(tau)[::-1][:k].sum()
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
print(f"{'':24s}{'Qini':>8s}{'corr(tau)':>10s}{'sd ratio':>9s}{'gain@20%':>10s}{'%oracle':>8s}")
for name, s in scores.items():
    q = qini(s, tt, yt)
    g = np.r_[0, np.cumsum(tau[np.argsort(-s, kind="stable")])]
    ax[0].plot(frac, q, label=name); ax[1].plot(frac, g, label=name)
    print(f"{name:24s}{qini_coef(q):8.1f}{np.corrcoef(s, tau)[0,1]:+10.2f}"
          f"{s.std()/tau.std():9.2f}{g[k]:10.1f}{g[k]/oracle20:8.0%}")

for a, title in zip(ax, ["Qini (observed outcomes)", "True incremental retentions (tau_true)"]):
    a.plot([0, 1], [0, a.lines[0].get_ydata()[-1]], "k--", label="Random")
    a.set(xlabel="Fraction targeted", title=title); a.legend()
ax[0].set_ylabel("Incremental retained customers")
plt.tight_layout(); plt.show()
```

(Ignore "sd ratio" for the churn risk row, since it's on a different scale.)

**What uplift needs that churn doesn't**
- A churn model needs only features and an outcome. It learns P(churn | X).
- Uplift is a difference between two potential outcomes, Y(1) − Y(0). Each customer only ever shows you one of them.
- So you also need:
  - a treatment indicator;
  - both treated and untreated customers at every region of X (overlap);
  - treatment assignment that is independent of the outcomes given X.
- Randomization guarantees all three, which is why your 50/50 split works.

**Why observational data doesn't fix it**
- Historically, discounts go to customers that reps or rules flagged as at-risk, often using signals that aren't in X. Treated and untreated customers then differ in baseline churn.
- In that case, treated-minus-control equals true uplift plus selection bias. More data or a more flexible model just estimates that bias more precisely.
- In your setup, uplift is uncorrelated with risk. Risk-based assignment confounds treatment with exactly the variable you need to separate from response:
  - high-risk customers were all treated;
  - low-risk customers were all untreated;
  - so there's no overlap, and uplift at a given X isn't identified.
- Propensity weighting or doubly robust methods only help if every confounder is observed, which you can't test.

**Evaluate: what to look for in the printout**
- **Churn risk:** expect corr ≈ 0 and a Qini curve on the random line, by construction. Any gap from random here is noise.
- **Uplift vs risk:** the gain@20% and %oracle columns give your answer directly. The size depends on how much uplift varies relative to outcome noise and sample size.
- **T-learner:** usually recovers real heterogeneity, but expect sd ratio > 1. Errors from the two models add, which inflates spread and creates spurious heterogeneity.
- **S-learner:** expect sd ratio well below 1. Trees rarely split on t, so estimates shrink toward a constant. Ranking can still be decent, but the magnitudes will be wrong for ROI and break-even decisions.
- **Noise test:** an estimator is mostly noise if its corr with true uplift is near the placebo row's and its Qini curve isn't clearly above random.
  - Rerun across several seeds and splits. A single 50/50 Qini curve swings a lot when uplift is only a few percentage points.
  - In production you won't have tau_true, so the placebo check and bootstrapped Qini are your only defense. That's where I've seen uplift models fail quietly.

### What changed for Version 2, and why

- V1 invented its own variables (X, t, tau_true, risk) and its own 50/50 split, so V2 gave it my real names: df, FEATURES, truth["true_uplift"], idx_tr/idx_te, make_pre(), proba["Logistic"]
- V1 defined the outcome as retention (y = 1 - churn); V2 fixed the sign to uplift = control churn - treated churn, matching my truth column
- V1 skipped my preprocessing; V2 required make_pre() inside every model's Pipeline (usage_hours has NaNs and plan_type is categorical)
- V2 asked for scoring against truth on the test rows: correlation and top-decile true uplift vs risk

### Version 2 prompt (as sent)

```
[Prep] Act as a data scientist who has deployed uplift models for
retention targeting and has seen them fail.

[Request] I have a churn model and simulated data where the true
response to a discount is heterogeneous and uncorrelated with churn
risk, and the discount was given at random to half the customers.
Implement a two-model uplift estimator (a T-learner) -- separate
models for treated and control, differenced -- and a single-model
S-learner alternative -- one model with the discount as a feature,
scored with it switched on and off -- then produce a Qini curve
comparing both against targeting by predicted churn risk.

[Iterate] scikit-learn and numpy. Reuse my feature matrix and my
recorded true uplift so I can score the estimators against truth.

My setup (fill the [Iterate] details with these):

Data: pandas DataFrame `df`, N = 10,000 rows, seed 42 (`rng = np.random.default_rng(42)`).
- Features: FEATURES = NUM + CAT
  NUM = ["tenure_months", "support_tickets", "usage_hours", "monthly_spend", "days_since_login"]
  CAT = ["plan_type"]  (basic / standard / premium); usage_hours has ~8% NaN
- Treatment: df["discount"], 0/1, randomised, exactly 5,000 treated
- Outcome: df["churn"], 0/1 (1 = cancelled, so a GOOD discount LOWERS churn)

Truth: DataFrame `truth`, same index as df:
- truth["true_uplift"] = p_churn_0 - p_churn_1 (positive = discount reduces churn)
- truth["segment"] (never use as a feature), truth["p_churn_0"], truth["p_churn_1"]
- Four segments: lost_cause (base 0.60, uplift 0), persuadable (0.30, +0.15),
  sure_thing (0.05, 0), sleeping_dog (0.15, -0.05)

Existing objects to reuse:
- idx_tr, idx_te: my 80/20 train/test split (stratified on churn); score everything on idx_te
- make_pre(): my ColumnTransformer (median impute + scale on NUM, one-hot on CAT);
  put it inside every model's Pipeline
- best["Logistic"]: my fitted churn-risk model (no discount column);
  proba["Logistic"] = its test-set churn probabilities = the risk-targeting baseline

Requirements:
- Define uplift as reduction in churn probability (control churn - treated churn), not the reverse
- T-learner: separate Pipelines on treated and control training rows
- S-learner: one Pipeline with discount as an extra feature, predicted with discount set to 1 and to 0
- Qini curve on the test rows for T-learner, S-learner, risk targeting and random,
  using the observed randomised discount and churn
- Score each estimator against truth["true_uplift"] on the test rows: correlation, and mean
  true uplift in its top decile vs risk targeting's top decile
- Use scikit-learn and numpy only, and keep the code in one cell

[Mechanism Check] Explain what data an uplift model REQUIRES that a
churn model does not, and why fitting one on purely observational
data does not solve the identification problem I described.

[Evaluate] On my data, how much better is uplift targeting than risk
targeting, and do the two estimators recover the true
heterogeneity or just noise?
```

### Version 2 reply (raw)

I can't execute code in this chat, so the Evaluate section gives expected values derived from your simulation design. Your run gives the actual numbers. The only import outside scikit-learn and numpy is matplotlib, used just for the plot.

```python
import numpy as np
import matplotlib.pyplot as plt  # plot only
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

# idx_tr/idx_te treated as df index labels (identical to positions with a RangeIndex)
Xtr, Xte = df.loc[idx_tr, FEATURES], df.loc[idx_te, FEATURES]
ttr, tte = df.loc[idx_tr, "discount"].to_numpy(), df.loc[idx_te, "discount"].to_numpy()
ctr, cte = df.loc[idx_tr, "churn"].to_numpy(), df.loc[idx_te, "churn"].to_numpy()
tau = truth.loc[idx_te, "true_uplift"].to_numpy()
seg = truth.loc[idx_te, "segment"].to_numpy()   # evaluation only, never a feature
risk = np.asarray(proba["Logistic"])

learners = {
    "GBM": lambda: GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                              subsample=0.8, random_state=42),
    "LR":  lambda: LogisticRegression(max_iter=1000),
}

def t_learner(base, X, t, c, Xn):
    m0 = make_pipeline(make_pre(), base()).fit(X[t == 0], c[t == 0])
    m1 = make_pipeline(make_pre(), base()).fit(X[t == 1], c[t == 1])
    return m0.predict_proba(Xn)[:, 1] - m1.predict_proba(Xn)[:, 1]   # control churn - treated churn

def s_learner(base, X, t, c, Xn):
    # make_pre() drops columns it doesn't know, so discount must be passed through explicitly
    pre = ColumnTransformer([("x", make_pre(), FEATURES), ("t", "passthrough", ["discount"])])
    m = make_pipeline(pre, base()).fit(X.assign(discount=t), c)
    return (m.predict_proba(Xn.assign(discount=0))[:, 1]
            - m.predict_proba(Xn.assign(discount=1))[:, 1])

def qini(score):  # cumulative churns prevented when targeting top-k by score
    o = np.argsort(-score, kind="stable"); t, c = tte[o], cte[o]
    nt, nc = np.cumsum(t), np.cumsum(1 - t)
    ratio = np.divide(nt, nc, out=np.zeros(len(t)), where=nc > 0)
    return np.r_[0, np.cumsum(c * (1 - t)) * ratio - np.cumsum(c * t)]

rng = np.random.default_rng(42)
scores = {}
for name, base in learners.items():
    scores[f"T-{name}"] = t_learner(base, Xtr, ttr, ctr, Xte)
    scores[f"S-{name}"] = s_learner(base, Xtr, ttr, ctr, Xte)
scores["Placebo T-GBM"] = t_learner(learners["GBM"], Xtr, rng.permutation(ttr), ctr, Xte)
scores["Risk (Logistic)"] = risk
scores["Oracle"] = tau

n = len(tau); k = n // 10
top = lambda s: np.argsort(-s, kind="stable")[:k]
risk_top = tau[top(risk)].mean()
frac = np.linspace(0, 1, n + 1)
fig, ax = plt.subplots(figsize=(8, 5))
print(f"{'':16s}{'corr':>7s}{'top10 tau':>10s}{'vs risk':>9s}{'QiniAUC':>9s}{'%persuad':>9s}{'%sl.dog':>8s}")
for name, s in scores.items():
    q, i = qini(s), top(s)
    auc = (q - np.linspace(0, q[-1], n + 1)).mean()
    print(f"{name:16s}{np.corrcoef(s, tau)[0, 1]:+7.2f}{tau[i].mean():10.3f}"
          f"{tau[i].mean() - risk_top:+9.3f}{auc:9.1f}"
          f"{(seg[i] == 'persuadable').mean():9.0%}{(seg[i] == 'sleeping_dog').mean():8.0%}")
    ax.plot(frac, q, label=name, ls=":" if name in ("Placebo T-GBM", "Oracle") else "-")
print(f"{'Random':16s}{'':7s}{tau.mean():10.3f}{tau.mean() - risk_top:+9.3f}"
      f"{'':9s}{(seg == 'persuadable').mean():9.0%}{(seg == 'sleeping_dog').mean():8.0%}")
ax.plot([0, 1], [0, q[-1]], "k--", label="Random")
ax.set(xlabel="Fraction of test customers targeted", ylabel="Churns prevented (Qini)",
       title="Qini curve, test set"); ax.legend(); plt.show()
```

The logistic-regression versions are there on purpose: S-LR is the most common way I've seen S-learners fail in production.

**What uplift needs that churn doesn't**
- A churn model needs features and one outcome per customer.
- Uplift is p_churn_0 − p_churn_1, and each customer reveals only one of those two outcomes. So you also need:
  - a treatment indicator;
  - treated and untreated customers in every region of feature space (overlap);
  - assignment that is independent of potential outcomes given X.
- Your randomized 5,000/5,000 split provides all three.

**Why observational data doesn't fix it**
- Retention teams discount whoever looks at risk. In your world that means lost causes (0.60) get discounts and sure things (0.05) don't.
- A naive treated-vs-control comparison then shows discounted customers churning far more. The discount looks harmful even though it saves 15pp among persuadables.
- Treatment is confounded with baseline risk, the very thing your design makes independent of uplift. Where everyone above a risk cutoff got the discount, there's no control group at all, so uplift isn't identified there.
- More data or flexible models just estimate the bias more precisely. Propensity or doubly robust methods only work if every confounder is observed, which you can't test.

**Evaluate: expected results from your design**
- **Ceiling:** if persuadables are at least 10% of test rows, the oracle top decile averages 0.15.
- **Risk targeting:** its top decile is mostly lost causes, so mean true uplift should be about 0, possibly below the random row. Its corr with uplift should be near 0.
- **Uplift vs risk:** a good estimator should beat risk by up to about +0.15 per targeted customer in the top decile. That's roughly 30 churns prevented per 200 targeted, versus about 0 for risk.
- **T-GBM:** should recover the real structure. Expect a top-decile persuadable share well above the random row's, near-zero sleeping dogs, and corr clearly above placebo.
- **S-GBM:** the discount is 1 of 9 inputs, and shallow trees rarely split on it. Expect compressed, weaker uplift estimates. It may still rank decently.
- **S-LR:** a single additive discount coefficient makes predicted uplift largest wherever churn probability is near 0.5. That puts lost causes first, so expect it to behave like risk targeting. This is the textbook failure.
- **T-LR:** works only if persuadables are linearly separable in your features.
- **Noise check:** placebo should show corr ≈ 0 and a Qini curve on the random line. Any estimator whose persuadable share and corr look like placebo's is fitting noise.
- **Trust the truth columns over observed Qini.** The top test decile has about 100 customers per arm, so the observed uplift has a standard error of about 0.06 against a 0.15 effect. The observed curve will wobble.
