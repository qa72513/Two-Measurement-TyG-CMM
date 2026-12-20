"""Survey-weighted NHANES TyG-CMM association analysis.

Primary outcome uses self-reported diabetes, hypertension, coronary heart
disease, and stroke. Stratified PSU Taylor linearization is used for SEs.
"""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2, t as student_t

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
DERIVED = OUT / "derived"
TABLES = OUT / "tables"
LOGS = OUT / "logs"
TABLES.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DERIVED / "nhanes_five_cycle_tyg_cmm.csv", low_memory=False)
df["sex_cat"] = df["sex"].map({1: "Male", 2: "Female"})
df["race_cat"] = df["race_ethnicity"].map({1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White", 4: "Non-Hispanic Black", 5: "Other/Multiracial"})
df["education_cat"] = df["education"].where(df["education"].between(1, 5)).map({1: "<9th grade", 2: "9th-11th grade", 3: "High school/GED", 4: "Some college/AA", 5: "College graduate+"})
df["marital_cat"] = df["marital_status"].where(df["marital_status"].between(1, 6)).map({1: "Married", 2: "Widowed", 3: "Divorced", 4: "Separated", 5: "Never married", 6: "Living with partner"})
df["alcohol_cat"] = df["current_alcohol"].map({0.0: "No", 1.0: "Yes"})
w = df["fasting_weight_10yr"].to_numpy()
logcrp = df["log_crp"].to_numpy()
valid = np.isfinite(logcrp)
logcrp_mean = np.average(logcrp[valid], weights=w[valid])
logcrp_sd = np.sqrt(np.average((logcrp[valid] - logcrp_mean) ** 2, weights=w[valid]))
df["log_crp_z"] = (df["log_crp"] - logcrp_mean) / logcrp_sd

BASE = ["age", "sex_cat"]
M2 = BASE + ["race_cat", "education_cat", "marital_cat", "poverty_income_ratio", "bmi", "smoking_status", "alcohol_cat", "cycle"]
M3 = M2 + ["sbp", "dbp", "hba1c", "hdl_mg_dl", "ldl_mg_dl", "egfr_ckd_epi_2021"]
CATEGORICAL = {"sex_cat", "race_cat", "education_cat", "marital_cat", "smoking_status", "alcohol_cat", "cycle", "tyg_quartile"}


def design_matrix(data, predictors):
    pieces = []
    for predictor in predictors:
        if predictor in CATEGORICAL:
            values = data[predictor].astype("category")
            dummies = pd.get_dummies(values, prefix=predictor, drop_first=True, dtype=float)
            pieces.append(dummies)
        else:
            pieces.append(data[[predictor]].astype(float))
    x = pd.concat(pieces, axis=1)
    x.insert(0, "Intercept", 1.0)
    return x


def survey_covariance(x, residuals, probabilities, weights, strata, psu):
    """Linearized covariance for a stratified, with-replacement PSU design."""
    weights = weights / weights.mean()
    information = x.T @ (x * (weights * probabilities * (1 - probabilities))[:, None])
    scores = x * (weights * residuals)[:, None]
    work = pd.DataFrame({"stratum": strata, "psu": psu})
    work["cluster"] = work["stratum"].astype(str) + "_" + work["psu"].astype(str)
    unique_clusters, inverse = np.unique(work["cluster"], return_inverse=True)
    cluster_scores = np.zeros((len(unique_clusters), x.shape[1]))
    np.add.at(cluster_scores, inverse, scores)
    cluster_strata = work.groupby("cluster", sort=False)["stratum"].first()
    meat = np.zeros_like(information)
    for stratum in pd.unique(strata):
        idx = np.flatnonzero(cluster_strata.to_numpy() == stratum)
        if len(idx) <= 1:
            continue
        u = cluster_scores[idx]
        centered = u - u.mean(axis=0)
        meat += len(idx) / (len(idx) - 1) * centered.T @ centered
    inv_information = np.linalg.pinv(information)
    covariance = inv_information @ meat @ inv_information
    design_df = int(len(unique_clusters) - pd.Series(strata).nunique())
    return covariance, design_df, len(unique_clusters)


def fit_logistic(data, exposure, covariates, label):
    predictors = [exposure] + covariates
    needed = predictors + ["cmm", "fasting_weight_10yr", "survey_stratum", "survey_psu"]
    d = data[needed].dropna().copy()
    design = design_matrix(d, predictors)
    x = design.to_numpy(dtype=float)
    y = d["cmm"].to_numpy(dtype=float)
    weights = d["fasting_weight_10yr"].to_numpy(dtype=float)
    weights = weights / weights.mean()
    initial = np.zeros(x.shape[1])
    initial[0] = np.log(np.average(y, weights=weights) / (1 - np.average(y, weights=weights)))

    def objective(beta):
        eta = x @ beta
        loss = np.sum(weights * (np.logaddexp(0, eta) - y * eta)) / len(y)
        gradient = x.T @ (weights * (expit(eta) - y)) / len(y)
        return loss, gradient

    result = minimize(objective, initial, jac=True, method="BFGS", options={"gtol": 1e-8, "maxiter": 1000})
    if not result.success:
        result = minimize(objective, result.x, jac=True, method="L-BFGS-B", options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 2000})
    beta = result.x
    p = expit(x @ beta)
    covariance, design_df, clusters = survey_covariance(x, y - p, p, weights, d["survey_stratum"].to_numpy(), d["survey_psu"].to_numpy())
    se = np.sqrt(np.maximum(np.diag(covariance), 0))
    coefficient_table = pd.DataFrame({"term": design.columns, "beta": beta, "se": se})
    coefficient_table["or"] = np.exp(coefficient_table["beta"])
    coefficient_table["ci_low"] = np.exp(coefficient_table["beta"] - student_t.ppf(0.975, design_df) * coefficient_table["se"])
    coefficient_table["ci_high"] = np.exp(coefficient_table["beta"] + student_t.ppf(0.975, design_df) * coefficient_table["se"])
    coefficient_table["p_value"] = 2 * student_t.sf(np.abs(coefficient_table["beta"] / coefficient_table["se"]), design_df)
    coefficient_table.insert(0, "model", label)
    coefficient_table["n"] = len(d)
    coefficient_table["events"] = int(y.sum())
    coefficient_table["design_df"] = design_df
    coefficient_table["psu_count"] = clusters
    coefficient_table["converged"] = bool(result.success)
    coefficient_table["weighted_loglik"] = float(-result.fun * len(d))
    return {"label": label, "data": d, "design": design, "beta": beta, "covariance": covariance, "result": result, "table": coefficient_table, "design_df": design_df, "weights": weights}


models = []
for label, covariates in [("M1_age_sex", BASE), ("M2_social_lifestyle_primary", M2), ("M3_clinical_extended", M3)]:
    models.append(fit_logistic(df, "tyg_z", covariates, label))
quartile_model = fit_logistic(df, "tyg_quartile", M2, "M2_TyG_weighted_quartiles")
models.append(quartile_model)
for exposure in ("fpg_z", "log_crp_z"):
    models.append(fit_logistic(df, exposure, BASE, f"M1_{exposure}"))

coefficients = pd.concat([m["table"] for m in models], ignore_index=True)
coefficients.to_csv(TABLES / "nhanes_survey_logistic_coefficients.csv", index=False, encoding="utf-8-sig")
summary_terms = ["tyg_z", "fpg_z", "log_crp_z", "tyg_quartile_Q2", "tyg_quartile_Q3", "tyg_quartile_Q4"]
summary = coefficients.loc[coefficients["term"].isin(summary_terms)].copy()
summary.to_csv(TABLES / "nhanes_primary_associations.csv", index=False, encoding="utf-8-sig")

# Three-knot restricted cubic spline at weighted 10th/50th/90th percentiles.
def weighted_quantile(values, weights, probabilities):
    values, weights = np.asarray(values), np.asarray(weights)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values, weights = values[valid], weights[valid]
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = (np.cumsum(weights) - 0.5 * weights) / weights.sum()
    return np.interp(probabilities, cumulative, values)

knots = weighted_quantile(df["tyg"], df["fasting_weight_10yr"], [0.10, 0.50, 0.90])

def spline_basis(values):
    values = np.asarray(values, dtype=float)
    k1, k2, k3 = knots
    lam = (k3 - k1) / (k3 - k2)
    basis = np.power(np.maximum(values - k1, 0), 3) - lam * np.power(np.maximum(values - k2, 0), 3) + (lam - 1) * np.power(np.maximum(values - k3, 0), 3)
    return basis / (k3 - k1) ** 2

df["tyg_linear_rcs"] = df["tyg"]
df["tyg_nonlinear_rcs"] = spline_basis(df["tyg"])
# Replace the single exposure by both linear and one nonlinear RCS term.
rcs_needed = ["tyg_linear_rcs", "tyg_nonlinear_rcs"] + M2 + ["cmm", "fasting_weight_10yr", "survey_stratum", "survey_psu"]
rcs_data = df[rcs_needed].dropna().copy()
# Fit through the generic function by supplying a precomputed nonlinear column
# and then combine its two exposure coefficients in the saved coefficient table.
rcs_model = fit_logistic(df, "tyg_nonlinear_rcs", ["tyg_linear_rcs"] + M2, "M2_TyG_RCS_3knots")
rcs_model["table"].to_csv(TABLES / "nhanes_tyg_rcs_coefficients.csv", index=False, encoding="utf-8-sig")
nonlinear_index = list(rcs_model["design"].columns).index("tyg_nonlinear_rcs")
beta_nonlinear = rcs_model["beta"][nonlinear_index]
var_nonlinear = rcs_model["covariance"][nonlinear_index, nonlinear_index]
wald = beta_nonlinear ** 2 / var_nonlinear
p_nonlinear = chi2.sf(wald, 1)

# Population-averaged weighted dose-response predictions over the observed range.
grid = np.linspace(df["tyg"].quantile(0.01), df["tyg"].quantile(0.99), 150)
reference = rcs_data.copy()
reference["tyg_linear_rcs"] = grid[0]
reference["tyg_nonlinear_rcs"] = spline_basis(grid[0])
rows = []
for value in grid:
    reference["tyg_linear_rcs"] = value
    reference["tyg_nonlinear_rcs"] = spline_basis(value)
    design = design_matrix(reference, ["tyg_nonlinear_rcs", "tyg_linear_rcs"] + M2)
    design = design.reindex(columns=rcs_model["design"].columns, fill_value=0.0)
    probabilities = expit(design.to_numpy() @ rcs_model["beta"])
    rows.append({"tyg": value, "weighted_predicted_cmm_probability": np.average(probabilities, weights=reference["fasting_weight_10yr"])})
pd.DataFrame(rows).to_csv(TABLES / "nhanes_tyg_rcs_curve.csv", index=False, encoding="utf-8-sig")

# Complete-case counts and weighted CMM prevalence by exposure quartile.
prevalence = []
for cycle, group in df.groupby("cycle"):
    prevalence.append({"group": cycle, "n": len(group), "cmm_n": int(group["cmm"].sum()), "weighted_cmm_percent": 100 * np.average(group["cmm"], weights=group["fasting_weight_10yr"])})
for quartile, group in df.groupby("tyg_quartile", observed=True):
    prevalence.append({"group": f"TyG {quartile}", "n": len(group), "cmm_n": int(group["cmm"].sum()), "weighted_cmm_percent": 100 * np.average(group["cmm"], weights=group["fasting_weight_10yr"])})
pd.DataFrame(prevalence).to_csv(TABLES / "nhanes_weighted_cmm_prevalence.csv", index=False, encoding="utf-8-sig")

validation = {
    "primary_definition": "Self-reported DIQ010/BPQ020/MCQ160C/MCQ160F; >=2 of 4 diseases",
    "primary_model": "M2_social_lifestyle_primary",
    "primary_n": int(models[1]["data"].shape[0]),
    "primary_events": int(models[1]["data"]["cmm"].sum()),
    "primary_or_per_weighted_sd_tyg": float(models[1]["table"].loc[models[1]["table"]["term"] == "tyg_z", "or"].iloc[0]),
    "q4_vs_q1_or": float(quartile_model["table"].loc[quartile_model["table"]["term"] == "tyg_quartile_Q4", "or"].iloc[0]),
    "rcs_knots": knots.tolist(),
    "rcs_nonlinear_wald_chi2_1df": float(wald),
    "rcs_nonlinear_p": float(p_nonlinear),
    "all_models_converged": bool(all(m["result"].success for m in models) and rcs_model["result"].success),
    "note": "These are protocol-based de novo results; V5 target values are not used in fitting or model selection.",
}
with open(LOGS / "nhanes_survey_analysis_validation.json", "w", encoding="utf-8") as f:
    json.dump(validation, f, ensure_ascii=False, indent=2)
print(summary[["model", "term", "n", "events", "or", "ci_low", "ci_high", "p_value", "design_df"]].to_string(index=False))
print("\nRCS validation:")
print(json.dumps(validation, ensure_ascii=False, indent=2))
