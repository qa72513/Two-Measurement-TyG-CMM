"""Multiply imputed CHARLS association models for mixed and 2011 cohorts.

Models are adjusted binary-outcome logistic regressions at stated wave horizons;
they are not represented as Cox, Fine-Gray, or time-dependent analyses.
"""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm, chi2
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
import charls_prediction_utils as pu

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
TABLES, LOGS = OUT / "tables", OUT / "logs"
TABLES.mkdir(exist_ok=True)
LOGS.mkdir(exist_ok=True)
N_IMPUTATIONS = 20
DEMO = ["age", "sex", "education_years", "married_partnered", "urban_nbs", "region_code"]
M3_EXTRA = ["bmi", "waist_cm", "smoking_code", "alcohol_status"]
CAT_LEVELS = {"sex": [1, 2], "region_code": [0, 1, 2, 3], "smoking_code": [0, 1, 2], "trajectory_code": [0, 1, 2, 3]}


def prepare(path, outcome, baseline=False):
    d = pd.read_csv(path, low_memory=False, dtype={"ID": str, "communityID": str})
    # Baseline analyses have separate 2015, 2018 and 2020 observed-outcome
    # risk sets. Do not condition earlier horizons on a valid 2020 outcome.
    if not baseline:
        d = d.loc[d[outcome].notna()].copy().reset_index(drop=True)
        d["y"] = d[outcome].astype(int)
    d["region_code"] = d["region"].map({"West": 0, "East": 1, "Central": 2, "Northeast": 3})
    d["smoking_code"] = d["smoking_status"].map({"never": 0, "former": 1, "current": 2})
    d["log_tg_2011"] = np.log(d["newtg"])
    d["log_fpg_2011"] = np.log(d["newglu"])
    if not baseline:
        d["trajectory_code"] = d["tyg_trajectory"].map({"stable_low": 0, "decreasing": 1, "increasing": 2, "stable_high": 3})
    d["z_tyg_2011"] = zscore(d["tyg_2011"])
    d["z_logtg_2011"] = zscore(d["log_tg_2011"])
    d["z_logfpg_2011"] = zscore(d["log_fpg_2011"])
    d["z_logcrp"] = zscore(d["log_crp"])
    if not baseline:
        for col in ["tyg_2015", "tyg_mean", "tyg_change", "bl_glu"]:
            d["z_" + col] = zscore(d[col])
        knots = d["tyg_mean"].quantile([0.1, 0.5, 0.9]).to_numpy()
        d["tyg_mean_rcs"] = rcs(d["tyg_mean"], knots)
    else:
        knots = d["tyg_2011"].quantile([0.1, 0.5, 0.9]).to_numpy()
        d["tyg_2011_rcs"] = rcs(d["tyg_2011"], knots)
    return d, knots


def zscore(s):
    return (s - s.mean()) / s.std(ddof=1)


def rcs(values, knots):
    x = np.asarray(values, dtype=float)
    k1, k2, k3 = knots
    lam = (k3 - k1) / (k3 - k2)
    basis = np.maximum(x - k1, 0) ** 3 - lam * np.maximum(x - k2, 0) ** 3 + (lam - 1) * np.maximum(x - k3, 0) ** 3
    return basis / (k3 - k1) ** 2


def scaling_for(d, variables):
    scaling = {}
    for col in variables:
        if col not in CAT_LEVELS:
            sd = d[col].std(ddof=1)
            scaling[col] = (float(d[col].mean()), float(sd if sd > 0 else 1.0))
    return scaling


def design(d, variables, scaling):
    pieces = [pd.Series(1.0, index=d.index, name="Intercept")]
    for col in variables:
        if col in CAT_LEVELS:
            levels = CAT_LEVELS[col]
            for level in levels[1:]:
                pieces.append(pd.Series((d[col] == level).astype(float), index=d.index, name=f"{col}_{level}"))
        else:
            mean, sd = scaling[col]
            pieces.append(pd.Series((d[col] - mean) / sd, index=d.index, name=col))
    return pd.concat(pieces, axis=1)


def fit_logistic(d, variables, scaling, weight_column=None):
    x_df = design(d, variables, scaling)
    x = x_df.to_numpy(dtype=float)
    y = d["y"].to_numpy(dtype=float)
    weights = np.ones(len(d)) if weight_column is None else d[weight_column].fillna(0).to_numpy(dtype=float)
    keep = (weights > 0) & np.isfinite(y) & np.isfinite(x).all(axis=1)
    x, y, weights = x[keep], y[keep], weights[keep]
    groups = d.loc[keep, "communityID"].astype(str).to_numpy()
    weights = weights / weights.mean()
    p0 = np.clip(np.average(y, weights=weights), 1e-5, 1 - 1e-5)
    initial = np.zeros(x.shape[1]); initial[0] = np.log(p0 / (1 - p0))
    def objective(beta):
        eta = x @ beta
        loss = np.sum(weights * (np.logaddexp(0, eta) - y * eta)) / len(y)
        grad = x.T @ (weights * (expit(eta) - y)) / len(y)
        return loss, grad
    result = minimize(objective, initial, jac=True, method="BFGS", options={"gtol": 1e-7, "maxiter": 800})
    if not result.success:
        result = minimize(objective, result.x, jac=True, method="L-BFGS-B", options={"maxiter": 1500, "gtol": 1e-7, "ftol": 1e-13})
    beta = result.x
    prob = expit(x @ beta)
    information = x.T @ (x * (weights * prob * (1 - prob))[:, None])
    inv_information = np.linalg.pinv(information)
    scores = x * (weights * (y - prob))[:, None]
    unique, inverse = np.unique(groups, return_inverse=True)
    cluster_scores = np.zeros((len(unique), x.shape[1]))
    np.add.at(cluster_scores, inverse, scores)
    meat = cluster_scores.T @ cluster_scores
    g, n, p = len(unique), len(y), x.shape[1]
    correction = (g / (g - 1)) * ((n - 1) / max(n - p, 1)) if g > 1 and n > p else 1.0
    covariance = inv_information @ (meat * correction) @ inv_information
    return {"terms": list(x_df.columns), "beta": beta, "covariance": covariance, "converged": bool(result.success), "n": len(y), "events": int(y.sum())}


def pool_fits(fits, label, population, model, exposure_label, imputations):
    q = np.array([f["beta"] for f in fits])
    u = np.array([f["covariance"] for f in fits])
    qbar = q.mean(axis=0)
    within = u.mean(axis=0)
    between = np.cov(q, rowvar=False, ddof=1) if len(fits) > 1 else np.zeros_like(within)
    total = within + (1 + 1 / len(fits)) * between
    se = np.sqrt(np.maximum(np.diag(total), 0))
    terms = fits[0]["terms"]
    table = pd.DataFrame({"population": population, "model": model, "exposure": exposure_label, "term": terms, "beta": qbar, "se": se})
    table["or"] = np.exp(table["beta"])
    table["ci_low"] = np.exp(table["beta"] - norm.ppf(0.975) * table["se"])
    table["ci_high"] = np.exp(table["beta"] + norm.ppf(0.975) * table["se"])
    table["p_value"] = 2 * norm.sf(np.abs(table["beta"] / table["se"]))
    table["n"] = fits[0]["n"]
    table["events"] = fits[0]["events"]
    table["imputations"] = imputations
    table["all_converged"] = all(f["converged"] for f in fits)
    table["covariance"] = "Community-cluster robust; Rubin pooling of beta and covariance"
    return table, total, terms


def make_imputations(d, covariates, auxiliary, m=N_IMPUTATIONS):
    union = list(dict.fromkeys(covariates))
    columns = union + auxiliary
    x = d[columns].copy()
    imputed = []
    audits = []
    for i in range(m):
        imputer = IterativeImputer(random_state=20261219 + i * 37, max_iter=5, sample_posterior=True, initial_strategy="median", skip_complete=True, tol=1e-3)
        arr = imputer.fit_transform(x)
        imp = pd.DataFrame(arr[:, :len(union)], columns=union, index=d.index)
        imp = pu.clean_imputed(imp)
        for col in auxiliary:
            imp[col] = d[col].to_numpy()
        imputed.append(imp)
        audits.append({"imputation": i + 1, "missing_before": int(x[union].isna().sum().sum()), "missing_after": int(imp[union].isna().sum().sum())})
    return imputed, audits


def run_population(d, population, specifications, covariates, auxiliary, label_prefix):
    imputations, audits = make_imputations(d, covariates, auxiliary)
    pd.DataFrame(audits).to_csv(LOGS / f"{label_prefix}_imputation_audit.csv", index=False, encoding="utf-8-sig")
    tables, validation, rcs_rows = [], [], []
    for spec in specifications:
        fits = []
        for i, imp in enumerate(imputations):
            work = d.copy()
            work[imp.columns] = imp
            if "log_crp" in imp.columns:
                work["z_logcrp"] = zscore(work["log_crp"])
            if spec.get("exclude_cancer"):
                work = work.loc[d["cancer"] != 1].copy()
            if spec.get("exclude_early") is not None:
                work = work.loc[d[spec["exclude_early"]] != 1].copy()
            if spec.get("winsorize"):
                col = spec["winsorize"]
                low, high = d[col].quantile([0.01, 0.99])
                work[spec["variables"][0]] = zscore(d[col].clip(low, high))
            fits.append(fit_logistic(work, spec["variables"], spec["scaling"], spec.get("weight")))
        table, covariance, terms = pool_fits(fits, label_prefix, population, spec["model"], spec["label"], len(fits))
        tables.append(table)
        if spec.get("rcs_term"):
            j = terms.index(spec["rcs_term"])
            beta = table.iloc[j]["beta"]
            var = covariance[j, j]
            wald = beta ** 2 / var
            rcs_rows.append({"population": population, "model": spec["model"], "exposure": spec["label"], "nonlinear_term": spec["rcs_term"], "wald_chi2_1df": wald, "p_nonlinear": chi2.sf(wald, 1)})
        validation.append({"label": spec["label"], "model": spec["model"], "n": fits[0]["n"], "events": fits[0]["events"], "all_converged": all(f["converged"] for f in fits)})
        print(label_prefix, spec["model"], spec["label"], "n=", fits[0]["n"], "events=", fits[0]["events"], "converged=", validation[-1]["all_converged"], flush=True)
    return pd.concat(tables, ignore_index=True), pd.DataFrame(rcs_rows), validation


def main():
    all_tables, all_rcs, validation = [], [], {}
    mixed, mixed_knots = prepare(OUT / "derived" / "charls_mixed_landmark_clinical.csv", "cmm_event_5y")
    m2 = DEMO + ["disease_count_2015"]
    m3 = m2 + M3_EXTRA
    mixed_covars = list(dict.fromkeys(m3 + ["log_crp"]))
    mixed_scaling = scaling_for(mixed, mixed_covars)
    mixed_specs = []
    for model, covars in [("M2_demographic_region_state", m2), ("M3_plus_lifestyle_anthropometry", m3)]:
        for col, label in [("z_tyg_2011", "TyG_2011_per_SD"), ("z_tyg_2015", "TyG_2015_per_SD"), ("z_tyg_mean", "TyG_mean_per_SD"), ("z_bl_glu", "FPG_2015_per_SD"), ("z_logcrp", "log_CRP_per_SD")]:
            mixed_specs.append({"label": label, "model": model, "variables": [col] + covars, "scaling": {**mixed_scaling, **scaling_for(mixed, [col])}})
        mixed_specs.append({"label": "TyG_change_per_SD_adjusted_for_2011", "model": model, "variables": ["z_tyg_change", "z_tyg_2011"] + covars, "scaling": {**mixed_scaling, **scaling_for(mixed, ["z_tyg_change", "z_tyg_2011"])}})
        mixed_specs.append({"label": "TyG_joint_trajectory", "model": model, "variables": ["trajectory_code"] + covars, "scaling": mixed_scaling})
        mixed_specs.append({"label": "TyG_mean_RCS_3knots", "model": model, "variables": ["z_tyg_mean", "tyg_mean_rcs"] + covars, "scaling": {**mixed_scaling, **scaling_for(mixed, ["z_tyg_mean", "tyg_mean_rcs"])}, "rcs_term": "tyg_mean_rcs"})
    # Prespecified robustness variants of the M3 TyG-mean association.
    mixed_specs += [
        {"label": "TyG_mean_exclude_cancer", "model": "sensitivity", "variables": ["z_tyg_mean"] + m3, "scaling": {**mixed_scaling, **scaling_for(mixed, ["z_tyg_mean"])}, "exclude_cancer": True},
        {"label": "TyG_mean_exclude_first_interval_events", "model": "sensitivity", "variables": ["z_tyg_mean"] + m3, "scaling": {**mixed_scaling, **scaling_for(mixed, ["z_tyg_mean"])}, "exclude_early": "cmm_2018"},
        {"label": "TyG_mean_winsorized_1_99", "model": "sensitivity", "variables": ["z_tyg_mean"] + m3, "scaling": {**mixed_scaling, **scaling_for(mixed, ["z_tyg_mean"])}, "winsorize": "tyg_mean"},
        {"label": "TyG_mean_blood_weighted", "model": "sensitivity", "variables": ["z_tyg_mean"] + m3, "scaling": {**mixed_scaling, **scaling_for(mixed, ["z_tyg_mean"])}, "weight": "blood_weight"},
    ]
    tables, rcs_tables, val = run_population(mixed, "mixed_landmark_2015_2020", mixed_specs, mixed_covars, ["cmm_event_5y", "death_5y"], "charls_mixed")
    all_tables.append(tables); all_rcs.append(rcs_tables); validation["mixed"] = val
    rates = mixed.groupby("tyg_trajectory")["y"].agg(n="size", events="sum", event_percent=lambda x: 100 * x.mean()).reset_index()
    rates.to_csv(TABLES / "charls_mixed_trajectory_event_rates.csv", index=False, encoding="utf-8-sig")

    baseline, baseline_knots = prepare(OUT / "derived" / "charls_2011_zero_disease_clinical.csv", "cmm_event_2020", baseline=True)
    base_covars = DEMO + M3_EXTRA
    base_scaling = scaling_for(baseline, base_covars)
    base_specs = []
    for horizon in ["cmm_event_2015", "cmm_event_2018", "cmm_event_2020"]:
        # Keep the original observed outcome for each horizon; auxiliary outcomes
        # aid covariate imputation but are never replaced by imputed outcomes.
        for model, covars in [("M2_demographic_region", DEMO), ("M3_plus_lifestyle_anthropometry", base_covars)]:
            for col, label in [("z_tyg_2011", "TyG_2011_per_SD"), ("z_logtg_2011", "log_TG_2011_per_SD"), ("z_logfpg_2011", "log_FPG_2011_per_SD"), ("z_logcrp", "log_CRP_2011_per_SD")]:
                base_specs.append({"label": f"{horizon}_{label}", "model": model, "variables": [col] + covars, "scaling": {**base_scaling, **scaling_for(baseline, [col])}, "horizon": horizon})
            base_specs.append({"label": f"{horizon}_TyG_RCS_3knots", "model": model, "variables": ["z_tyg_2011", "tyg_2011_rcs"] + covars, "scaling": {**base_scaling, **scaling_for(baseline, ["z_tyg_2011", "tyg_2011_rcs"])}, "rcs_term": "tyg_2011_rcs", "horizon": horizon})
    # Horizon-specific fitting uses only participants with observed horizon outcome.
    horizon_tables, horizon_rcs, horizon_val = [], [], []
    for horizon in ["cmm_event_2015", "cmm_event_2018", "cmm_event_2020"]:
        sub = baseline.loc[baseline[horizon].notna()].copy().reset_index(drop=True)
        sub["y"] = sub[horizon].astype(int)
        specs = [s for s in base_specs if s["horizon"] == horizon]
        tables, rcs_tables, val = run_population(sub, f"baseline_zero_2011_to_{horizon[-4:]}", specs, base_covars + ["log_crp"], ["cmm_event_2015", "cmm_event_2018", "cmm_event_2020", "death_by_2020"], f"charls_baseline_{horizon[-4:]}")
        horizon_tables.append(tables); horizon_rcs.append(rcs_tables); horizon_val += val
    all_tables += horizon_tables; all_rcs += horizon_rcs; validation["baseline"] = horizon_val
    coefficients = pd.concat(all_tables, ignore_index=True)
    coefficients.to_csv(TABLES / "charls_association_pooled_coefficients.csv", index=False, encoding="utf-8-sig")
    exposure_terms = ["z_tyg_2011", "z_tyg_2015", "z_tyg_mean", "z_tyg_change", "z_bl_glu", "z_logfpg_2011", "z_logtg_2011", "z_logcrp", "trajectory_code_1", "trajectory_code_2", "trajectory_code_3"]
    summary = coefficients.loc[coefficients["term"].isin(exposure_terms)].copy()
    summary.to_csv(TABLES / "charls_association_summary.csv", index=False, encoding="utf-8-sig")
    pd.concat(all_rcs, ignore_index=True).to_csv(TABLES / "charls_rcs_nonlinearity.csv", index=False, encoding="utf-8-sig")
    checks = {"imputations_per_model": N_IMPUTATIONS, "mixed_rcs_knots": mixed_knots.tolist(), "baseline_rcs_knots": baseline_knots.tolist(), "models": validation, "all_converged": all(v["all_converged"] for values in validation.values() for v in values), "estimand": "Adjusted odds ratios at observed wave horizons; not hazard ratios or subdistribution hazard ratios"}
    with open(LOGS / "charls_association_validation.json", "w", encoding="utf-8") as f:
        json.dump(checks, f, ensure_ascii=False, indent=2)
    print("\nKey associations:")
    print(summary.loc[((summary["population"] == "mixed_landmark_2015_2020") | summary["population"].str.endswith("2020")) & (summary["model"].str.startswith("M3"))][["population", "model", "exposure", "term", "n", "events", "or", "ci_low", "ci_high", "p_value"]].to_string(index=False))
    print(json.dumps({"all_converged": checks["all_converged"]}, indent=2))


if __name__ == "__main__":
    main()
