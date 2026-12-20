"""Twenty-imputation sensitivity analysis for the primary NHANES model."""
from pathlib import Path
import importlib.util
import json
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
TABLES, LOGS = OUT / "tables", OUT / "logs"
spec = importlib.util.spec_from_file_location("survey_analysis", ROOT / "code" / "06_nhanes_survey_analysis.py")
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)
N_IMPUTATIONS = 20


def rounded(frame, col, low, high):
    frame[col] = np.clip(np.rint(frame[col]), low, high)


def main():
    d = sa.df.copy()
    d["smoking_code"] = d["smoking_status"].map({"never": 0, "former": 1, "current": 2})
    d["cycle_code"] = d["cycle"].map({c: i for i, c in enumerate(sorted(d["cycle"].unique()))})
    d["education"] = d["education"].where(d["education"].between(1, 5))
    d["marital_status"] = d["marital_status"].where(d["marital_status"].between(1, 6))
    covars = ["age", "sex", "race_ethnicity", "education", "marital_status", "poverty_income_ratio", "bmi", "smoking_code", "current_alcohol", "cycle_code"]
    columns = covars + ["cmm", "fasting_weight_10yr", "survey_stratum", "survey_psu"]
    missing_before = int(d[covars].isna().sum().sum())
    fits, audits = [], []
    for i in range(N_IMPUTATIONS):
        imputer = IterativeImputer(random_state=20261219 + i * 53, max_iter=5, sample_posterior=True, initial_strategy="median", skip_complete=True, tol=1e-3)
        arr = imputer.fit_transform(d[columns])
        imp = pd.DataFrame(arr, columns=columns, index=d.index)
        for col, low, high in [("sex", 1, 2), ("race_ethnicity", 1, 5), ("education", 1, 5), ("marital_status", 1, 6), ("smoking_code", 0, 2), ("current_alcohol", 0, 1), ("cycle_code", 0, 4)]:
            rounded(imp, col, low, high)
        imp["bmi"] = imp["bmi"].clip(10, 80)
        imp["poverty_income_ratio"] = imp["poverty_income_ratio"].clip(0, 5)
        work = d.copy()
        work[covars] = imp[covars]
        work["sex_cat"] = work["sex"].map({1: "Male", 2: "Female"})
        work["race_cat"] = work["race_ethnicity"].map({1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White", 4: "Non-Hispanic Black", 5: "Other/Multiracial"})
        work["education_cat"] = work["education"].map({1: "<9th grade", 2: "9th-11th grade", 3: "High school/GED", 4: "Some college/AA", 5: "College graduate+"})
        work["marital_cat"] = work["marital_status"].map({1: "Married", 2: "Widowed", 3: "Divorced", 4: "Separated", 5: "Never married", 6: "Living with partner"})
        work["alcohol_cat"] = work["current_alcohol"].map({0.0: "No", 1.0: "Yes"})
        work["smoking_status"] = work["smoking_code"].map({0: "never", 1: "former", 2: "current"})
        fit = sa.fit_logistic(work, "tyg_z", sa.M2, f"MICE_{i + 1}")
        fits.append(fit)
        audits.append({"imputation": i + 1, "covariate_missing_after": int(imp[covars].isna().sum().sum()), "model_n": len(fit["data"]), "events": int(fit["data"]["cmm"].sum()), "converged": bool(fit["result"].success)})
        print(f"Imputation {i + 1}/{N_IMPUTATIONS}: n={len(fit['data'])}, converged={fit['result'].success}", flush=True)
    q = np.array([f["beta"] for f in fits])
    u = np.array([f["covariance"] for f in fits])
    qbar = q.mean(axis=0)
    within = u.mean(axis=0)
    between = np.cov(q, rowvar=False, ddof=1)
    total = within + (1 + 1 / N_IMPUTATIONS) * between
    se = np.sqrt(np.maximum(np.diag(total), 0))
    design_df = int(round(np.mean([f["design_df"] for f in fits])))
    terms = list(fits[0]["design"].columns)
    table = pd.DataFrame({"model": "M2_MICE_20", "term": terms, "beta": qbar, "se": se})
    table["or"] = np.exp(table["beta"])
    table["ci_low"] = np.exp(table["beta"] - student_t.ppf(0.975, design_df) * table["se"])
    table["ci_high"] = np.exp(table["beta"] + student_t.ppf(0.975, design_df) * table["se"])
    table["p_value"] = 2 * student_t.sf(np.abs(table["beta"] / table["se"]), design_df)
    table["n"] = len(d)
    table["events"] = int(d["cmm"].sum())
    table["design_df"] = design_df
    table["imputations"] = N_IMPUTATIONS
    table["all_converged"] = all(f["result"].success for f in fits)
    table["variance_method"] = "Survey Taylor within-imputation covariance plus Rubin between-imputation variance"
    table.to_csv(TABLES / "nhanes_mice20_logistic_coefficients.csv", index=False, encoding="utf-8-sig")
    table.loc[table["term"] == "tyg_z"].to_csv(TABLES / "nhanes_mice20_primary_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(audits).to_csv(LOGS / "nhanes_mice20_audit.csv", index=False, encoding="utf-8-sig")
    validation = {
        "imputations": N_IMPUTATIONS, "n": len(d), "events": int(d["cmm"].sum()),
        "missing_covariate_cells_before": missing_before,
        "all_covariates_imputed": all(x["covariate_missing_after"] == 0 for x in audits),
        "all_models_converged": all(x["converged"] for x in audits),
        "tyg_or": float(table.loc[table["term"] == "tyg_z", "or"].iloc[0]),
        "complete_case_or_for_comparison": float(sa.models[1]["table"].loc[sa.models[1]["table"]["term"] == "tyg_z", "or"].iloc[0]),
        "note": "Cross-sectional association sensitivity analysis; not longitudinal validation",
    }
    with open(LOGS / "nhanes_mice20_validation.json", "w", encoding="utf-8") as f:
        json.dump(validation, f, ensure_ascii=False, indent=2)
    print(table.loc[table["term"] == "tyg_z"].to_string(index=False))
    print(json.dumps(validation, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
