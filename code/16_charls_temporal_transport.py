"""Temporal transport from CHARLS 2011 models to the 2015 strict landmark."""
from pathlib import Path
import importlib.util
import json
import numpy as np
import pandas as pd
from scipy.special import expit
import charls_prediction_utils as pu

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
TABLES, LOGS = OUT / "tables", OUT / "logs"
spec = importlib.util.spec_from_file_location("assoc", ROOT / "code" / "11_charls_associations.py")
assoc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assoc)
BASE = assoc.DEMO + assoc.M3_EXTRA


def main():
    train = pd.read_csv(OUT / "derived" / "charls_2011_zero_disease_clinical.csv", low_memory=False, dtype={"ID": str, "communityID": str})
    train = train.loc[train["cmm_event_2015"].notna()].copy().reset_index(drop=True)
    train["y"] = train["cmm_event_2015"].astype(int)
    train["region_code"] = train["region"].map({"West": 0, "East": 1, "Central": 2, "Northeast": 3})
    train["smoking_code"] = train["smoking_status"].map({"never": 0, "former": 1, "current": 2})
    test = pd.read_csv(OUT / "derived" / "charls_strict_landmark_clinical.csv", low_memory=False, dtype={"ID": str, "communityID": str})
    test = test.loc[test["cmm_event_5y"].notna()].copy().reset_index(drop=True)
    test["y"] = test["cmm_event_5y"].astype(int)
    test["region_code"] = test["region"].map({"West": 0, "East": 1, "Central": 2, "Northeast": 3})
    test["smoking_code"] = test["smoking_status"].map({"never": 0, "former": 1, "current": 2})
    train = train.dropna(subset=BASE + ["newglu", "tyg_2011", "y"]).copy().reset_index(drop=True)
    test = test.dropna(subset=BASE + ["newglu", "bl_glu", "tyg_2011", "tyg_2015", "tyg_mean", "y"]).copy().reset_index(drop=True)
    predictions, rows, coefficients = {}, [], []
    model_defs = {
        "base": (BASE, {"base": None}),
        "fpg": (BASE + ["newglu"], {"remote_fpg": "newglu", "current_fpg": "bl_glu"}),
        "tyg": (BASE + ["tyg_2011"], {"remote_tyg": "tyg_2011", "current_tyg": "tyg_2015", "mean_tyg": "tyg_mean"}),
    }
    for train_name, (variables, applications) in model_defs.items():
        scaling = assoc.scaling_for(train, variables)
        fit = assoc.fit_logistic(train, variables, scaling)
        coefficients.append(pd.DataFrame({"training_model": train_name, "term": fit["terms"], "beta": fit["beta"], "se": np.sqrt(np.diag(fit["covariance"]))}))
        train_p = expit(assoc.design(train, variables, scaling).to_numpy(dtype=float) @ fit["beta"])
        rows.append({"model": f"{train_name}_training_apparent", "application": "CHARLS_2011_to_2015", "n": len(train), "events": int(train["y"].sum()), **pu.basic_metrics(train["y"], train_p)})
        for label, updated in applications.items():
            applied = test.copy()
            if train_name == "fpg":
                applied["newglu"] = applied[updated]
            elif train_name == "tyg":
                applied["tyg_2011"] = applied[updated]
            p = expit(assoc.design(applied, variables, scaling).to_numpy(dtype=float) @ fit["beta"])
            predictions[label] = p
            recal = pu.crossfit_recalibration(test["y"], p, test["communityID"])
            rows.append({"model": label, "application": "CHARLS_2015_to_2020_frozen", "n": len(test), "events": int(test["y"].sum()), **pu.basic_metrics(test["y"], p)})
            rows.append({"model": label, "application": "CHARLS_2015_to_2020_community_recalibrated", "n": len(test), "events": int(test["y"].sum()), **pu.basic_metrics(test["y"], recal), "auc": pu.weighted_auc(test["y"], p)})
    pd.concat(coefficients, ignore_index=True).to_csv(TABLES / "charls_temporal_transport_coefficients.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(TABLES / "charls_temporal_transport_performance.csv", index=False, encoding="utf-8-sig")
    pairs = {
        "current_minus_remote_tyg": ("current_tyg", "remote_tyg"),
        "mean_minus_remote_tyg": ("mean_tyg", "remote_tyg"),
        "mean_minus_current_tyg": ("mean_tyg", "current_tyg"),
        "current_minus_remote_fpg": ("current_fpg", "remote_fpg"),
    }
    replicates, summary = pu.cluster_bootstrap(test["y"], predictions, test["communityID"], pairs, 1000)
    replicates.to_csv(TABLES / "charls_temporal_transport_bootstrap_replicates.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(TABLES / "charls_temporal_transport_increments.csv", index=False, encoding="utf-8-sig")
    validation = {
        "train_n": len(train), "train_events": int(train["y"].sum()),
        "landmark_n": len(test), "landmark_events": int(test["y"].sum()),
        "training_window": "CHARLS 2011 zero-disease to observed 2015 CMM",
        "application_window": "CHARLS 2015 strict zero-disease landmark to 2020 CMM",
        "complete_case": True, "bootstrap_replicates": len(replicates),
        "interpretation": "Temporal transport and exposure updating within CHARLS; not an independent external cohort",
    }
    with open(LOGS / "charls_temporal_transport_validation.json", "w", encoding="utf-8") as f:
        json.dump(validation, f, ensure_ascii=False, indent=2)
    print(pd.DataFrame(rows).loc[lambda x: x["application"].str.contains("2020"), ["model", "application", "auc", "brier", "calibration_intercept", "calibration_slope", "oe"]].to_string(index=False))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
