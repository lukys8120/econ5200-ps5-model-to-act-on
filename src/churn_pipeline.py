"""Churn model pipeline (ECON 5200 PS5)."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["tenure_months", "support_tickets", "usage_hours", "monthly_spend", "days_since_login"]
CAT = ["plan_type"]
FEATURES = NUM + CAT


def simulate(n=10_000, seed=42):
    """Rebuild the 1.1 world (same draws, same order). Returns (df, truth)."""
    rng = np.random.default_rng(seed)
    segments = {"lost_cause": (0.25, 0.60, 0.00), "persuadable": (0.30, 0.30, 0.15),
                "sure_thing": (0.35, 0.05, 0.00), "sleeping_dog": (0.10, 0.15, -0.05)}
    names = list(segments)
    share, base, resp = (np.array(x) for x in zip(*segments.values()))
    seg = rng.choice(len(names), size=n, p=share)
    plan_p = np.array([[.60, .30, .10], [.35, .45, .20], [.15, .45, .40], [.10, .30, .60]])[seg]
    plan_idx = (rng.random(n)[:, None] > plan_p.cumsum(axis=1)).sum(axis=1)
    df = pd.DataFrame({
        "tenure_months":    np.round(rng.exponential(np.array([6, 18, 40, 30])[seg])).astype(int) + 1,
        "support_tickets":  rng.poisson(np.array([3.0, 1.5, 0.4, 0.8])[seg]),
        "usage_hours":      np.clip(rng.normal(np.array([8, 15, 25, 20])[seg], 6), 0, None).round(1),
        "monthly_spend":    np.clip(rng.normal(np.array([45, 60, 70, 85])[seg], 15), 10, None).round(2),
        "days_since_login": np.round(rng.exponential(np.array([20, 10, 3, 5])[seg])).astype(int),
        "plan_type":        np.array(["basic", "standard", "premium"])[plan_idx],
    })
    df.loc[rng.random(n) < 0.08, "usage_hours"] = np.nan
    df["discount"] = rng.permutation(np.repeat([0, 1], n // 2))
    p0 = base[seg]
    p1 = np.clip(p0 - resp[seg], 0, 1)
    df["churn"] = rng.binomial(1, np.where(df["discount"] == 1, p1, p0))
    truth = pd.DataFrame({"segment": np.array(names)[seg], "true_uplift": resp[seg],
                          "p_churn_0": p0, "p_churn_1": p1})
    return df, truth


def build_pipeline(num_cols=NUM, cat_cols=CAT, C=100.0, max_iter=1000):
    """Return the pipeline, with every preprocessing step fitted inside the CV folds."""
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), list(num_cols)),
        ("cat", OneHotEncoder(handle_unknown="ignore"), list(cat_cols)),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=C, max_iter=max_iter))])


def calibration_error(y, p, n_bins=10):
    """Expected calibration error over quantile bins (bin-size-weighted mean |actual - predicted|)."""
    bins = pd.qcut(p, n_bins, labels=False, duplicates="drop")
    g = pd.DataFrame({"y": np.asarray(y), "p": p, "bin": bins}).groupby("bin")
    return float((g.size() / len(p) * (g["y"].mean() - g["p"].mean()).abs()).sum())


def evaluate(model, X, y):
    """Return the metric set, calibration included."""
    y = np.asarray(y)
    p = model.predict_proba(X)[:, 1]
    calib = (pd.DataFrame({"y": y, "p": p, "bin": pd.qcut(p, 10, labels=False, duplicates="drop")})
             .groupby("bin").agg(mean_pred=("p", "mean"), actual=("y", "mean")))
    return {
        "AP": average_precision_score(y, p),
        "ROC AUC": roc_auc_score(y, p),
        "Brier": brier_score_loss(y, p),
        "Log loss": log_loss(y, p),
        "ECE": calibration_error(y, p),
        "Mean predicted": float(p.mean()),   # calibration-in-the-large ...
        "Actual rate": float(y.mean()),      # ... against the actual churn rate
        "calibration_table": calib,          # decile mean prediction vs actual churn
    }


def targeting_value(model, X, y, cost, depth, save_rate, value_months=12, spend_col="monthly_spend"):
    """Return the expected retained revenue from targeting the top `depth` share,
    when the discount keeps a `save_rate` share of the targeted customers who would churn.

    Customers are ranked by predicted churn probability. Churners among the targeted are
    the actual outcomes `y`; a kept customer is worth `value_months` × their monthly spend.
    """
    y = np.asarray(y)
    p = model.predict_proba(X)[:, 1]
    k = int(round(depth * len(y)))
    top = np.argsort(-p)[:k]
    value = value_months * X[spend_col].to_numpy()
    revenue = save_rate * float((y[top] * value[top]).sum())
    spend = cost * k
    return {"depth": depth, "targeted": k, "churners": int(y[top].sum()),
            "revenue_retained": revenue, "cost": spend, "net": revenue - spend}


def _fitted_stats(model):
    """Imputer medians and scaler means learned by a fitted pipeline."""
    num = model.named_steps["pre"].named_transformers_["num"]
    return num.named_steps["impute"].statistics_, num.named_steps["scale"].mean_


def _expected_stats(X, num_cols=NUM):
    """What the imputer and scaler should learn from exactly these rows."""
    med = X[num_cols].median()
    return med.to_numpy(), X[num_cols].fillna(med).mean().to_numpy()


def leaks(model, X_fit):
    """True if the fitted preprocessing was NOT learned from exactly the rows in X_fit."""
    (m_fit, mu_fit), (m_exp, mu_exp) = _fitted_stats(model), _expected_stats(X_fit)
    return not (np.allclose(m_fit, m_exp) and np.allclose(mu_fit, mu_exp))


if __name__ == "__main__":
    df, truth = simulate()
    X, y = df[FEATURES], df["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    pipe = build_pipeline()

    # Leak check 1: inside every CV fold, preprocessing is learned from that fold's training rows only
    for k, (tr, va) in enumerate(cv.split(X_tr, y_tr)):
        fold_model = clone(pipe).fit(X_tr.iloc[tr], y_tr.iloc[tr])
        assert not leaks(fold_model, X_tr.iloc[tr]), f"Preprocessing leaked across the split in fold {k}"

    # Leak check 2: the final model's preprocessing is learned from the training rows only
    model = clone(pipe).fit(X_tr, y_tr)
    assert not leaks(model, X_tr), "Preprocessing leaked across the train/test split"

    # Negative control: the check must catch a model whose preprocessing saw the test rows
    leaky = clone(pipe).fit(X, y)
    assert leaks(leaky, X_tr), "Leak check has no power: it missed a model fitted on all rows"
    print("Leak checks passed: preprocessing is fitted inside the folds and on training rows only.\n")

    cv_ap = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="average_precision").mean()
    res = evaluate(model, X_te, y_te)
    print(f"CV AP {cv_ap:.4f}")
    print(pd.Series({k: v for k, v in res.items() if k != "calibration_table"}).round(4).to_string())
    print("\nCalibration by decile:\n", res["calibration_table"].round(4).to_string())

    rows = [targeting_value(model, X_te, y_te, cost=50, depth=d, save_rate=0.30)
            for d in [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 1.00]]
    print("\nTargeting value (growth-team assumptions: $50 discount, 30% save rate):")
    print(pd.DataFrame(rows).set_index("depth").round(0).to_string())
