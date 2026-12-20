"""Leakage-safe utilities for CHARLS five-year binary CMM prediction.

The endpoint here is the protocol-compliant binary five-year outcome. These
functions deliberately do not label ordinary ROC AUC as time-dependent AUC.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.exceptions import ConvergenceWarning

ROOT = Path(__file__).resolve().parents[1]
OUTCOME = "cmm_event_5y"
CATEGORICAL = ["sex", "region_code", "smoking_code"]
ROUND_RULES = {
    "sex": (1, 2), "region_code": (0, 3), "smoking_code": (0, 2),
    "married_partnered": (0, 1), "urban_nbs": (0, 1),
    "alcohol_status": (0, 2), "cancer": (0, 1), "liver_disease": (0, 1),
    "fallen": (0, 1), "adl_impairments": (0, 6),
    "iadl_impairments": (0, 5), "cognition_total": (0, 31),
    "cesd10": (0, 30),
}
CORE = [
    "age", "sex", "education_years", "married_partnered", "urban_nbs",
    "region_code", "smoking_code", "alcohol_status", "bmi", "waist_cm",
    "cancer", "liver_disease", "bl_glu",
]
BLOCKS = {
    "hba1c": ["hba1c"],
    "lipids": ["hdl_mg_dl", "ldl_mg_dl"],
    "renal_uric_acid": ["egfr_ckd_epi_2021", "log_bun", "uric_acid_mg_dl"],
    "inflammation_hematology": ["log_crp", "log_wbc", "log_platelets", "hemoglobin_g_dl"],
    "bp_pulse": ["sbp", "dbp", "pulse"],
    "physical_psychological_function": [
        "grip_strength", "cognition_total", "adl_impairments",
        "iadl_impairments", "cesd10", "sleep_hours", "fallen",
    ],
}
ENRICHED = CORE + [v for block in BLOCKS.values() for v in block]


def prepare_data(path=None):
    if path is None:
        path = ROOT / "output" / "derived" / "charls_strict_landmark_clinical.csv"
    d = pd.read_csv(path, low_memory=False, dtype={"ID": str, "communityID": str})
    d = d.loc[d[OUTCOME].notna()].copy().reset_index(drop=True)
    d["region_code"] = d["region"].map({"West": 0, "East": 1, "Central": 2, "Northeast": 3})
    d["smoking_code"] = d["smoking_status"].map({"never": 0, "former": 1, "current": 2})
    d["trajectory_code"] = d["tyg_trajectory"].map({"stable_low": 0, "decreasing": 1, "increasing": 2, "stable_high": 3})
    d["log_tg_2011"] = np.log(d["newtg"])
    d["log_tg_2015"] = np.log(d["bl_tg"])
    d["log_fpg_2011"] = np.log(d["newglu"])
    d["log_fpg_2015"] = np.log(d["bl_glu"])
    d["log_tg_mean"] = (d["log_tg_2011"] + d["log_tg_2015"]) / 2
    d["log_fpg_mean"] = (d["log_fpg_2011"] + d["log_fpg_2015"]) / 2
    d[OUTCOME] = d[OUTCOME].astype(int)
    assert d["ID"].is_unique
    assert d[OUTCOME].isin([0, 1]).all()
    assert d["tyg_mean"].notna().all() and d["bl_glu"].notna().all()
    return d


def model_specs(pilot=False):
    specs = {
        "core_fpg": CORE,
        "enriched_fpg": ENRICHED,
        "enriched_fpg_tyg_mean": ENRICHED + ["tyg_mean"],
    }
    if pilot:
        return specs
    specs.update({
        "enriched_fpg_tyg_2011": ENRICHED + ["tyg_2011"],
        "enriched_fpg_tyg_2015": ENRICHED + ["tyg_2015"],
        "enriched_fpg_tyg_change_adjusted": ENRICHED + ["tyg_2011", "tyg_change"],
        "enriched_fpg_trajectory": ENRICHED + ["trajectory_code"],
        "enriched_fpg_logtg_mean": ENRICHED + ["log_tg_mean"],
        "enriched_fpg_mean_components": ENRICHED + ["log_fpg_mean", "log_tg_mean"],
        "enriched_fpg_two_logtg": ENRICHED + ["log_tg_2011", "log_tg_2015"],
        "enriched_fpg_four_components": ENRICHED + ["log_fpg_2011", "log_fpg_2015", "log_tg_2011", "log_tg_2015"],
        "posthoc_no_renal_tyg_mean": [v for v in ENRICHED if v not in BLOCKS["renal_uric_acid"]] + ["tyg_mean"],
    })
    for block, variables in BLOCKS.items():
        specs[f"ablate_{block}"] = [v for v in ENRICHED + ["tyg_mean"] if v not in variables]
    return specs


def comparisons():
    pairs = {
        "enriched_minus_core": ("enriched_fpg", "core_fpg"),
        "mean_residual": ("enriched_fpg_tyg_mean", "enriched_fpg"),
        "remote_residual": ("enriched_fpg_tyg_2011", "enriched_fpg"),
        "current_residual": ("enriched_fpg_tyg_2015", "enriched_fpg"),
        "change_residual": ("enriched_fpg_tyg_change_adjusted", "enriched_fpg"),
        "trajectory_residual": ("enriched_fpg_trajectory", "enriched_fpg"),
        "current_minus_remote": ("enriched_fpg_tyg_2015", "enriched_fpg_tyg_2011"),
        "logtg_mean_residual": ("enriched_fpg_logtg_mean", "enriched_fpg"),
        "mean_components_residual": ("enriched_fpg_mean_components", "enriched_fpg"),
        "two_logtg_residual": ("enriched_fpg_two_logtg", "enriched_fpg"),
        "four_components_residual": ("enriched_fpg_four_components", "enriched_fpg"),
        "posthoc_minus_frozen": ("posthoc_no_renal_tyg_mean", "enriched_fpg_tyg_mean"),
    }
    for block in BLOCKS:
        pairs[f"full_minus_ablate_{block}"] = ("enriched_fpg_tyg_mean", f"ablate_{block}")
    return pairs


def clean_imputed(frame):
    result = frame.copy()
    for col, (low, high) in ROUND_RULES.items():
        if col in result:
            result[col] = np.clip(np.rint(result[col]), low, high)
    return result


def make_estimator(features, categorical, c=1.0, unpenalized=False):
    cats = [v for v in features if v in categorical]
    nums = [v for v in features if v not in categorical]
    transformers = []
    if nums:
        transformers.append(("numeric", StandardScaler(), nums))
    if cats:
        transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), cats))
    penalty = None if unpenalized else "l2"
    model = LogisticRegression(penalty=penalty, C=c, solver="lbfgs", max_iter=1500, tol=1e-7)
    return Pipeline([("features", ColumnTransformer(transformers, remainder="drop")), ("model", model)])


def fit_fold(train, test, specs, n_imputations, seed, c=1.0):
    union = list(dict.fromkeys(v for features in specs.values() for v in features))
    x_train = train[union].copy()
    x_test = test[union].copy()
    y_train = train[OUTCOME].to_numpy(dtype=int)
    predictions = {name: np.zeros(len(test), dtype=float) for name in specs}
    convergence = {name: 0 for name in specs}
    audits = []
    for imputation in range(n_imputations):
        imputer = IterativeImputer(
            random_state=seed + imputation, max_iter=5, sample_posterior=True,
            initial_strategy="median", skip_complete=True, tol=1e-3,
        )
        train_imp = clean_imputed(pd.DataFrame(imputer.fit_transform(x_train), columns=union, index=train.index))
        test_imp = clean_imputed(pd.DataFrame(imputer.transform(x_test), columns=union, index=test.index))
        assert np.isfinite(train_imp.to_numpy()).all() and np.isfinite(test_imp.to_numpy()).all()
        audits.append({
            "seed": seed, "imputation": imputation + 1,
            "train_missing_before": int(x_train.isna().sum().sum()),
            "test_missing_before": int(x_test.isna().sum().sum()),
            "train_missing_after": int(train_imp.isna().sum().sum()),
            "test_missing_after": int(test_imp.isna().sum().sum()),
        })
        for name, features in specs.items():
            estimator = make_estimator(features, CATEGORICAL + ["trajectory_code"], c=c)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                estimator.fit(train_imp[features], y_train)
            convergence[name] += int(any(issubclass(w.category, ConvergenceWarning) for w in caught))
            predictions[name] += estimator.predict_proba(test_imp[features])[:, 1] / n_imputations
    return predictions, audits, convergence


def calibration(y, p):
    y = np.asarray(y, dtype=float)
    lp = logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))
    x = np.column_stack([np.ones(len(lp)), lp])
    def objective(beta):
        eta = x @ beta
        return np.sum(np.logaddexp(0, eta) - y * eta), x.T @ (expit(eta) - y)
    fit = minimize(objective, np.array([0.0, 1.0]), jac=True, method="BFGS")
    def offset_objective(alpha):
        eta = alpha + lp
        return np.sum(np.logaddexp(0, eta) - y * eta)
    offset = minimize_scalar(offset_objective, bounds=(-10, 10), method="bounded")
    return {
        "calibration_intercept": float(fit.x[0]), "calibration_slope": float(fit.x[1]),
        "calibration_intercept_offset": float(offset.x),
        "oe": float(y.sum() / np.sum(p)),
    }


def weighted_auc(y, p, weights=None):
    if weights is None:
        return roc_auc_score(y, p)
    return roc_auc_score(y, p, sample_weight=weights)


def basic_metrics(y, p, weights=None):
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    if weights is None:
        weights = np.ones(len(y), dtype=float)
    weights = np.asarray(weights, dtype=float)
    result = {
        "auc": float(weighted_auc(y, p, weights)),
        "brier": float(np.average((y - p) ** 2, weights=weights)),
    }
    # Calibration parameters use replicated community weights in bootstrap only
    # for paired increments; standard OOF calibration uses unweighted observations.
    if np.all(weights == 1):
        result.update(calibration(y, p))
    return result


def reclassification(y, reference, updated, weights=None):
    y = np.asarray(y, dtype=int)
    ref = np.asarray(reference, dtype=float)
    new = np.asarray(updated, dtype=float)
    if weights is None:
        weights = np.ones(len(y), dtype=float)
    weights = np.asarray(weights, dtype=float)
    event = y == 1
    up = new > ref
    down = new < ref
    def proportion(mask, subset):
        denom = weights[subset].sum()
        return weights[subset & mask].sum() / denom if denom > 0 else np.nan
    nri_event = proportion(up, event) - proportion(down, event)
    nri_nonevent = proportion(down, ~event) - proportion(up, ~event)
    idi = ((np.average(new[event], weights=weights[event]) - np.average(new[~event], weights=weights[~event])) -
           (np.average(ref[event], weights=weights[event]) - np.average(ref[~event], weights=weights[~event])))
    return {"continuous_nri": float(nri_event + nri_nonevent), "idi": float(idi)}


def delta_metrics(y, reference, updated, weights=None):
    ref = basic_metrics(y, reference, weights)
    new = basic_metrics(y, updated, weights)
    return {
        "delta_auc": new["auc"] - ref["auc"],
        "delta_brier": new["brier"] - ref["brier"],
        **reclassification(y, reference, updated, weights),
    }


def decision_curves(y, predictions, thresholds=None):
    if thresholds is None:
        thresholds = np.arange(0.01, 0.301, 0.005)
    y = np.asarray(y, dtype=int)
    prevalence = y.mean()
    rows = []
    for threshold in thresholds:
        odds = threshold / (1 - threshold)
        rows.append({"threshold": threshold, "model": "treat_all", "net_benefit": prevalence - (1 - prevalence) * odds})
        rows.append({"threshold": threshold, "model": "treat_none", "net_benefit": 0.0})
        for name, p in predictions.items():
            treated = np.asarray(p) >= threshold
            tp = np.sum(treated & (y == 1))
            fp = np.sum(treated & (y == 0))
            rows.append({"threshold": threshold, "model": name, "net_benefit": tp / len(y) - fp / len(y) * odds})
    return rows


def crossfit_recalibration(y, p, groups, n_splits=5, seed=20261219):
    from sklearn.model_selection import GroupKFold
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    groups = np.asarray(groups)
    out = np.full(len(y), np.nan)
    splitter = GroupKFold(n_splits=n_splits)
    for train_idx, test_idx in splitter.split(p, y, groups):
        lp = logit(np.clip(p[train_idx], 1e-6, 1 - 1e-6)).reshape(-1, 1)
        model = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
        model.fit(lp, y[train_idx])
        test_lp = logit(np.clip(p[test_idx], 1e-6, 1 - 1e-6)).reshape(-1, 1)
        out[test_idx] = model.predict_proba(test_lp)[:, 1]
    assert np.isfinite(out).all()
    return out


def cluster_bootstrap(y, predictions, communities, pairs, n_boot=1000, seed=20261219):
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=int)
    communities = np.asarray(communities).astype(str)
    unique = np.unique(communities)
    community_index = {c: np.flatnonzero(communities == c) for c in unique}
    weights_by_community = np.zeros((len(unique), len(y)), dtype=np.int16)
    for i, c in enumerate(unique):
        weights_by_community[i, community_index[c]] = 1
    pair_items = [(name, new, ref) for name, (new, ref) in pairs.items() if new in predictions and ref in predictions]
    replicate_rows = []
    for b in range(n_boot):
        sampled = rng.integers(0, len(unique), len(unique))
        weights = weights_by_community[sampled].sum(axis=0).astype(float)
        if len(np.unique(y[weights > 0])) < 2:
            continue
        row = {"bootstrap": b + 1}
        for name, new, ref in pair_items:
            metrics = delta_metrics(y, predictions[ref], predictions[new], weights)
            for metric, value in metrics.items():
                row[f"{name}__{metric}"] = value
        replicate_rows.append(row)
    replicates = pd.DataFrame(replicate_rows)
    point_rows = []
    for name, new, ref in pair_items:
        point = delta_metrics(y, predictions[ref], predictions[new])
        for metric, value in point.items():
            col = f"{name}__{metric}"
            values = replicates[col].dropna()
            point_rows.append({
                "comparison": name, "metric": metric, "estimate": value,
                "ci_low": values.quantile(0.025), "ci_high": values.quantile(0.975),
                "bootstrap_valid_n": len(values),
                "bootstrap_percent_favorable": 100 * (values > 0).mean() if metric != "delta_brier" else 100 * (values < 0).mean(),
                "method": "community cluster percentile bootstrap; 95% CI, not repeated-CV range",
            })
    return replicates, pd.DataFrame(point_rows)
