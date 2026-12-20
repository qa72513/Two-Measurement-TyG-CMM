"""Freeze CHARLS 2011 cross-sectional models and transport them to NHANES."""
from pathlib import Path
import importlib.util
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
import charls_prediction_utils as pu

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
TABLES, LOGS = OUT / "tables", OUT / "logs"
spec = importlib.util.spec_from_file_location("assoc", ROOT / "code" / "11_charls_associations.py")
assoc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assoc)
BASE = ["age", "sex", "education_years", "married_partnered", "bmi", "smoking_code"]
CLINICAL = ["sbp", "dbp", "hba1c", "hdl_mg_dl", "ldl_mg_dl", "egfr_ckd_epi_2021", "log_bun", "uric_acid_mg_dl", "log_wbc", "log_platelets", "hemoglobin_g_dl"]
MODELS = {
    "base": BASE,
    "base_fpg": BASE + ["fpg"],
    "base_tyg": BASE + ["tyg"],
    "clinical_fpg": BASE + CLINICAL + ["fpg"],
    "clinical_tyg": BASE + CLINICAL + ["tyg"],
    "clinical_fpg_tyg": BASE + CLINICAL + ["fpg", "tyg"],
}
PAIRS = {
    "base_tyg_minus_fpg": ("base_tyg", "base_fpg"),
    "clinical_tyg_minus_fpg": ("clinical_tyg", "clinical_fpg"),
    "clinical_fpg_tyg_minus_fpg": ("clinical_fpg_tyg", "clinical_fpg"),
}


def prepare():
    charls = pd.read_csv(OUT / "derived" / "charls_2011_all_clinical.csv", low_memory=False, dtype={"ID": str, "communityID": str})
    charls = charls.loc[charls["cmm_2011"].notna()].copy().reset_index(drop=True)
    charls["y"] = charls["cmm_2011"].astype(int)
    charls["smoking_code"] = charls["smoking_status"].map({"never": 0, "former": 1, "current": 2})
    charls["fpg"] = charls["newglu"]
    charls["tyg"] = charls["tyg_2011"]
    nhanes = pd.read_csv(OUT / "derived" / "nhanes_five_cycle_tyg_cmm.csv", low_memory=False)
    nhanes["y"] = nhanes["cmm"].astype(int)
    nhanes["education_years"] = nhanes["education"].map({1: 6, 2: 10, 3: 12, 4: 14, 5: 16})
    nhanes["married_partnered"] = nhanes["marital_status"].isin([1, 6]).astype(float).where(nhanes["marital_status"].between(1, 6))
    nhanes["smoking_code"] = nhanes["smoking_status"].map({"never": 0, "former": 1, "current": 2})
    nhanes["fpg"] = nhanes["fpg_mg_dl"]
    common = list(dict.fromkeys(BASE + CLINICAL + ["fpg", "tyg"]))
    charls = charls.dropna(subset=common + ["y"]).copy().reset_index(drop=True)
    nhanes = nhanes.dropna(subset=common + ["y", "fasting_weight_10yr", "survey_stratum", "survey_psu"]).copy().reset_index(drop=True)
    return charls, nhanes


def main():
    charls, nhanes = prepare()
    coefficients, performance, external_predictions = [], [], {}
    for name, variables in MODELS.items():
        scaling = assoc.scaling_for(charls, variables)
        fit = assoc.fit_logistic(charls, variables, scaling)
        x_nhanes = assoc.design(nhanes, variables, scaling).to_numpy(dtype=float)
        p_nhanes = expit(x_nhanes @ fit["beta"])
        external_predictions[name] = p_nhanes
        table = pd.DataFrame({"model": name, "term": fit["terms"], "beta": fit["beta"], "se": np.sqrt(np.diag(fit["covariance"]))})
        table["or"] = np.exp(table["beta"])
        table["train_n"] = len(charls)
        table["train_events"] = int(charls["y"].sum())
        table["converged"] = fit["converged"]
        coefficients.append(table)
        p_train = expit(assoc.design(charls, variables, scaling).to_numpy(dtype=float) @ fit["beta"])
        performance.append({"dataset": "CHARLS_apparent", "model": name, "n": len(charls), "events": int(charls["y"].sum()), **pu.basic_metrics(charls["y"], p_train)})
        w = nhanes["fasting_weight_10yr"].to_numpy()
        performance.append({"dataset": "NHANES_frozen_weighted", "model": name, "n": len(nhanes), "events": int(nhanes["y"].sum()), "auc": pu.weighted_auc(nhanes["y"], p_nhanes, w), "brier": np.average((nhanes["y"] - p_nhanes) ** 2, weights=w), **pu.calibration(nhanes["y"], p_nhanes)})
        recal = pu.crossfit_recalibration(nhanes["y"], p_nhanes, nhanes["cycle"] + "_" + nhanes["survey_stratum"].astype(str) + "_" + nhanes["survey_psu"].astype(str))
        performance.append({"dataset": "NHANES_crossfit_recalibrated_weighted", "model": name, "n": len(nhanes), "events": int(nhanes["y"].sum()), "auc": pu.weighted_auc(nhanes["y"], p_nhanes, w), "brier": np.average((nhanes["y"] - recal) ** 2, weights=w), **pu.calibration(nhanes["y"], recal)})
        print(name, "CHARLS", len(charls), int(charls["y"].sum()), "NHANES AUC", performance[-2]["auc"], flush=True)
    # Internal ten-fold discrimination using fold-specific scaling and fitting.
    y = charls["y"].to_numpy(dtype=int)
    splitter = StratifiedKFold(n_splits=10, shuffle=True, random_state=20261219)
    oof = {name: np.full(len(charls), np.nan) for name in MODELS}
    for fold, (train_idx, test_idx) in enumerate(splitter.split(charls, y), 1):
        train, test = charls.iloc[train_idx], charls.iloc[test_idx]
        for name, variables in MODELS.items():
            scaling = assoc.scaling_for(train, variables)
            fit = assoc.fit_logistic(train, variables, scaling)
            oof[name][test_idx] = expit(assoc.design(test, variables, scaling).to_numpy(dtype=float) @ fit["beta"])
    for name, p in oof.items():
        assert np.isfinite(p).all()
        performance.append({"dataset": "CHARLS_10fold_OOF", "model": name, "n": len(charls), "events": int(y.sum()), **pu.basic_metrics(y, p)})
    pd.concat(coefficients, ignore_index=True).to_csv(TABLES / "charls_to_nhanes_frozen_coefficients.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(performance).to_csv(TABLES / "charls_to_nhanes_transport_performance.csv", index=False, encoding="utf-8-sig")

    # Stratified PSU bootstrap for paired, survey-weighted transport increments.
    rng = np.random.default_rng(20261219)
    stratum = (nhanes["cycle"] + "_" + nhanes["survey_stratum"].astype(str)).to_numpy()
    psu = nhanes["survey_psu"].astype(str).to_numpy()
    cluster = np.array([f"{a}_{b}" for a, b in zip(stratum, psu)])
    unique_clusters = np.unique(cluster)
    cluster_strata = {c: stratum[np.flatnonzero(cluster == c)[0]] for c in unique_clusters}
    clusters_by_stratum = {s: np.array([c for c in unique_clusters if cluster_strata[c] == s]) for s in np.unique(stratum)}
    base_weights = nhanes["fasting_weight_10yr"].to_numpy(dtype=float)
    yn = nhanes["y"].to_numpy(dtype=int)
    rows = []
    for b in range(1000):
        sampled = []
        for s, clusters in clusters_by_stratum.items():
            sampled.extend(rng.choice(clusters, size=len(clusters), replace=True).tolist())
        counts = pd.Series(sampled).value_counts()
        multiplicity = pd.Series(cluster).map(counts).fillna(0).to_numpy(dtype=float)
        weights = base_weights * multiplicity
        row = {"bootstrap": b + 1}
        for label, (new, ref) in PAIRS.items():
            metrics = pu.delta_metrics(yn, external_predictions[ref], external_predictions[new], weights)
            for metric, value in metrics.items():
                row[f"{label}__{metric}"] = value
        rows.append(row)
    replicates = pd.DataFrame(rows)
    replicates.to_csv(TABLES / "charls_to_nhanes_psu_bootstrap_replicates.csv", index=False, encoding="utf-8-sig")
    summaries = []
    for label, (new, ref) in PAIRS.items():
        point = pu.delta_metrics(yn, external_predictions[ref], external_predictions[new], base_weights)
        for metric, value in point.items():
            values = replicates[f"{label}__{metric}"]
            summaries.append({"comparison": label, "metric": metric, "estimate": value, "ci_low": values.quantile(0.025), "ci_high": values.quantile(0.975), "method": "Stratified PSU percentile bootstrap with survey weights"})
    pd.DataFrame(summaries).to_csv(TABLES / "charls_to_nhanes_transport_increments.csv", index=False, encoding="utf-8-sig")
    validation = {
        "train_n": len(charls), "train_events": int(charls["y"].sum()),
        "external_n": len(nhanes), "external_events": int(nhanes["y"].sum()),
        "train_cohort": "CHARLS 2011 fasting TyG-valid participants; current CMM",
        "external_cohort": "NHANES five cycles; current CMM",
        "complete_case_shared_features": list(dict.fromkeys(BASE + CLINICAL + ["fpg", "tyg"])),
        "nhanes_refit": False,
        "recalibration": "Five-fold PSU-cluster cross-fitted logistic recalibration, reported separately",
        "bootstrap_replicates": len(replicates),
        "interpretation": "Cross-sectional transport only; not longitudinal external validation",
    }
    with open(LOGS / "charls_to_nhanes_transport_validation.json", "w", encoding="utf-8") as f:
        json.dump(validation, f, ensure_ascii=False, indent=2)
    print(pd.DataFrame(performance).loc[lambda x: x["dataset"].str.contains("NHANES|OOF"), ["dataset", "model", "auc", "brier", "calibration_slope", "oe"]].to_string(index=False))
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
