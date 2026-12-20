"""NHANES ordinal disease-count model and prespecified sensitivity analyses."""
from pathlib import Path
import importlib.util
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("survey_analysis", ROOT / "code" / "06_nhanes_survey_analysis.py")
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)
df = sa.df.copy()
OUT = ROOT / "output"
TABLES = OUT / "tables"
LOGS = OUT / "logs"

# Sensitivity analyses: same exposure and covariates, changing only the stated feature.
sensitivity_fits = []
for label, weight_column in [("MEC_weight", "WTMEC2YR"), ("interview_weight", "WTINT2YR")]:
    temp = df.copy()
    temp["fasting_weight_10yr"] = temp[weight_column] / 5
    sensitivity_fits.append(sa.fit_logistic(temp, "tyg_z", sa.M2, label))
unweighted = df.copy()
unweighted["fasting_weight_10yr"] = 1.0
sensitivity_fits.append(sa.fit_logistic(unweighted, "tyg_z", sa.M2, "unweighted_design_SE"))
no_cancer = df.loc[df["cancer"] != 1].copy()
sensitivity_fits.append(sa.fit_logistic(no_cancer, "tyg_z", sa.M2, "exclude_self_reported_cancer"))

# Laboratory/medication-enhanced disease definitions; broad heart disease is
# explicitly separated from the strict MCQ160C primary definition.
def composite_yes_update(original, yes_condition):
    return original.mask(yes_condition.fillna(False), 1.0)

enhanced = df.copy()
enhanced["cmm"] = np.nan
enhanced["diabetes_enhanced"] = composite_yes_update(
    enhanced["diabetes"],
    (enhanced["DIQ050"] == 1) | (enhanced["DIQ070"] == 1) | (enhanced["fpg_mg_dl"] >= 126) | (enhanced["hba1c"] >= 6.5),
)
enhanced["hypertension_enhanced"] = composite_yes_update(
    enhanced["hypertension"], (enhanced["BPQ040A"] == 1) | (enhanced["sbp"] >= 140) | (enhanced["dbp"] >= 90),
)
heart_columns = ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E"]
heart_yes = (enhanced[heart_columns] == 1).any(axis=1)
heart_no = (enhanced[heart_columns] == 2).all(axis=1)
enhanced["heart_any_b_to_e"] = np.select([heart_yes, heart_no], [1.0, 0.0], default=np.nan)
def cmm_from_diseases(frame, diseases):
    known = frame[diseases].sum(axis=1, min_count=0)
    missing = frame[diseases].isna().sum(axis=1)
    cmm = pd.Series(np.where(known >= 2, 1.0, np.where(known + missing < 2, 0.0, np.nan)), index=frame.index)
    return known, missing, cmm

known, missing, enhanced_cmm = cmm_from_diseases(enhanced, ["diabetes_enhanced", "hypertension_enhanced", "heart_any_b_to_e", "stroke"])
enhanced["cmm"] = enhanced_cmm
sensitivity_fits.append(sa.fit_logistic(enhanced, "tyg_z", sa.M2, "enhanced_labs_medications_broad_heart"))

cycle_fits = []
for cycle in sa.CYCLES if hasattr(sa, "CYCLES") else sorted(df["cycle"].unique()):
    cycle_fits.append(sa.fit_logistic(df.loc[df["cycle"] == cycle].copy(), "tyg_z", sa.M2, f"cycle_{cycle}"))

sensitivity_coefficients = pd.concat([m["table"] for m in sensitivity_fits + cycle_fits], ignore_index=True)
sensitivity_coefficients.to_csv(TABLES / "nhanes_sensitivity_logistic_coefficients.csv", index=False, encoding="utf-8-sig")
sensitivity_summary = sensitivity_coefficients.loc[sensitivity_coefficients["term"] == "tyg_z"].copy()
sensitivity_summary.to_csv(TABLES / "nhanes_sensitivity_summary.csv", index=False, encoding="utf-8-sig")
enhanced_counts = pd.DataFrame([{
    "cmm_evaluable_n": enhanced["cmm"].notna().sum(),
    "cmm_n": int((enhanced["cmm"] == 1).sum()),
    "diabetes_n": int((enhanced["diabetes_enhanced"] == 1).sum()),
    "hypertension_n": int((enhanced["hypertension_enhanced"] == 1).sum()),
    "broad_heart_disease_n": int((enhanced["heart_any_b_to_e"] == 1).sum()),
    "stroke_n": int((enhanced["stroke"] == 1).sum()),
}])
enhanced_counts.to_csv(LOGS / "nhanes_enhanced_definition_counts.csv", index=False, encoding="utf-8-sig")

# Survey-weighted proportional-odds model for the complete 0-4 disease count.
predictors = ["tyg_z"] + sa.M2
needed = predictors + ["disease_count_ordinal", "fasting_weight_10yr", "survey_stratum", "survey_psu"]
d = df[needed].dropna().copy()
x_df = sa.design_matrix(d, predictors).drop(columns="Intercept")
x = x_df.to_numpy(dtype=float)
y = d["disease_count_ordinal"].astype(int).to_numpy()
weights = d["fasting_weight_10yr"].to_numpy(dtype=float)
weights = weights / weights.mean()
n, p = x.shape
n_thresholds = 4
weights_by_category = np.array([weights[y == k].sum() for k in range(5)])
prob_by_category = weights_by_category / weights_by_category.sum()
initial_thresholds = np.log(np.cumsum(prob_by_category)[:4] / (1 - np.cumsum(prob_by_category)[:4]))
initial = np.zeros(p + n_thresholds)
initial[0] = np.log(1.8)
initial[p] = initial_thresholds[0]
initial[p + 1:] = np.log(np.diff(initial_thresholds))


def unpack(params):
    beta = params[:p]
    thresholds = np.concatenate([[params[p]], params[p] + np.cumsum(np.exp(params[p + 1:]))])
    return beta, thresholds


def per_observation_loglik(params):
    beta, thresholds = unpack(params)
    eta = x @ beta
    cumulative = expit(thresholds[:, None] - eta[None, :])
    probabilities = np.empty((n, 5))
    probabilities[:, 0] = cumulative[0]
    for k in range(1, 4):
        probabilities[:, k] = cumulative[k] - cumulative[k - 1]
    probabilities[:, 4] = 1 - cumulative[3]
    selected = np.maximum(probabilities[np.arange(n), y], 1e-12)
    return weights * np.log(selected)


def objective(params):
    return -per_observation_loglik(params).sum() / n

result = minimize(objective, initial, method="L-BFGS-B", options={"maxiter": 1500, "ftol": 1e-12, "gtol": 1e-6})
if not result.success:
    result = minimize(objective, result.x, method="BFGS", options={"maxiter": 1000, "gtol": 1e-5})


def observation_scores(params):
    scores = np.empty((n, len(params)))
    for j in range(len(params)):
        step = 1e-4 * (abs(params[j]) + 1)
        plus, minus = params.copy(), params.copy()
        plus[j] += step
        minus[j] -= step
        scores[:, j] = -(per_observation_loglik(plus) - per_observation_loglik(minus)) / (2 * step)
    return scores


def total_gradient(params):
    grad = np.empty(len(params))
    for j in range(len(params)):
        step = 1e-4 * (abs(params[j]) + 1)
        plus, minus = params.copy(), params.copy()
        plus[j] += step
        minus[j] -= step
        grad[j] = (objective(plus) - objective(minus)) / (2 * step)
    return grad

# Numerical Hessian of the weighted negative log likelihood.
hessian = np.empty((len(result.x), len(result.x)))
for j in range(len(result.x)):
    step = 2e-4 * (abs(result.x[j]) + 1)
    plus, minus = result.x.copy(), result.x.copy()
    plus[j] += step
    minus[j] -= step
    hessian[:, j] = (total_gradient(plus) - total_gradient(minus)) / (2 * step) * n
hessian = (hessian + hessian.T) / 2
scores = observation_scores(result.x)
strata = d["survey_stratum"].to_numpy()
psu = d["survey_psu"].to_numpy()
clusters = np.array([f"{a}_{b}" for a, b in zip(strata, psu)])
unique_clusters, inverse = np.unique(clusters, return_inverse=True)
cluster_scores = np.zeros((len(unique_clusters), scores.shape[1]))
np.add.at(cluster_scores, inverse, scores)
cluster_strata = pd.DataFrame({"cluster": unique_clusters}).assign(stratum=[strata[np.flatnonzero(inverse == i)[0]] for i in range(len(unique_clusters))])["stratum"].to_numpy()
meat = np.zeros_like(hessian)
for stratum in np.unique(strata):
    idx = np.flatnonzero(cluster_strata == stratum)
    if len(idx) > 1:
        u = cluster_scores[idx]
        centered = u - u.mean(axis=0)
        meat += len(idx) / (len(idx) - 1) * centered.T @ centered
inv_hessian = np.linalg.pinv(hessian)
covariance = inv_hessian @ meat @ inv_hessian
design_df = len(unique_clusters) - len(np.unique(strata))
se = np.sqrt(np.maximum(np.diag(covariance), 0))
beta, thresholds = unpack(result.x)
ordinal_table = pd.DataFrame({"term": list(x_df.columns), "beta": beta, "se": se[:p]})
ordinal_table["or"] = np.exp(ordinal_table["beta"])
ordinal_table["ci_low"] = np.exp(ordinal_table["beta"] - student_t.ppf(0.975, design_df) * ordinal_table["se"])
ordinal_table["ci_high"] = np.exp(ordinal_table["beta"] + student_t.ppf(0.975, design_df) * ordinal_table["se"])
ordinal_table["p_value"] = 2 * student_t.sf(np.abs(ordinal_table["beta"] / ordinal_table["se"]), design_df)
ordinal_table["n"] = n
ordinal_table["design_df"] = design_df
ordinal_table["converged"] = result.success
ordinal_table.to_csv(TABLES / "nhanes_ordinal_disease_count.csv", index=False, encoding="utf-8-sig")

validation = {
    "ordinal_n": n,
    "ordinal_converged": bool(result.success),
    "ordinal_message": str(result.message),
    "ordinal_tyg_or": float(ordinal_table.loc[ordinal_table["term"] == "tyg_z", "or"].iloc[0]),
    "ordinal_thresholds": thresholds.tolist(),
    "all_sensitivity_models_converged": bool(all(m["result"].success for m in sensitivity_fits + cycle_fits)),
    "enhanced_cmm_n": int((enhanced["cmm"] == 1).sum()),
}
with open(LOGS / "nhanes_ordinal_sensitivity_validation.json", "w", encoding="utf-8") as f:
    json.dump(validation, f, ensure_ascii=False, indent=2)
print("\nSensitivity analyses:")
print(sensitivity_summary[["model", "term", "n", "events", "or", "ci_low", "ci_high", "p_value"]].to_string(index=False))
print("\nEnhanced definition counts:")
print(enhanced_counts.to_string(index=False))
print("\nOrdinal model TyG:")
print(ordinal_table.loc[ordinal_table["term"] == "tyg_z"].to_string(index=False))
print("\nValidation:")
print(json.dumps(validation, ensure_ascii=False, indent=2))
