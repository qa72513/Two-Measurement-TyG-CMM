"""Additional CHARLS laboratory/medication and robustness analyses."""
from pathlib import Path
import importlib.util
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
TABLES, LOGS = OUT / "tables", OUT / "logs"
DATA = ROOT / "生信20261219" / "CHARLS"
spec = importlib.util.spec_from_file_location("cr", ROOT / "code" / "17_charls_competing_risks.py")
cr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cr)
assoc = cr.assoc
multi = cr.multi
N_IMPUTATIONS = 20


def medication_fields(d):
    result = d[["ID"]].copy()
    specs = {
        2011: ("CHARLS 第一波（2011）/health_status_and_functioning.dta", ["da011s1", "da011s2", "da014s1", "da014s2", "da014s3"]),
        2015: ("CHARLS 第三波（2015）/Health_Status_and_Functioning.dta", ["da011s1", "da011s2", "da011s3", "da014s1", "da014s2", "da014s3", "da014s4"]),
    }
    for year, (path, columns) in specs.items():
        frame = pd.read_stata(DATA / path, columns=["ID"] + columns, convert_categoricals=False)
        frame["ID"] = multi.std_id(frame["ID"])
        assert frame["ID"].is_unique
        htn_cols = columns[:2] if year == 2011 else columns[:3]
        diabetes_cols = columns[2:] if year == 2011 else columns[3:]
        frame[f"htn_med_{year}"] = (frame[htn_cols] == 1).any(axis=1)
        frame[f"dm_med_{year}"] = (frame[diabetes_cols] == 1).any(axis=1)
        result = result.merge(frame[["ID", f"htn_med_{year}", f"dm_med_{year}"]], on="ID", how="left", validate="one_to_one")
    return result


def enhanced_masks(d, population):
    meds = medication_fields(d)
    for col in meds.columns:
        if col != "ID":
            d[col] = meds[col].to_numpy()
    dm11 = (d["newglu"] >= 126) | (d["hba1c"] >= 6.5) | d["dm_med_2011"].fillna(False)
    htn11 = (d["sbp"] >= 140) | (d["dbp"] >= 90) | d["htn_med_2011"].fillna(False)
    conditions = {"diabetes_2011": dm11, "hypertension_2011": htn11}
    exclude = dm11 | htn11
    if population == "strict_enhanced":
        dm15 = (d["bl_glu"] >= 126) | (d["hba1c"] >= 6.5) | d["dm_med_2015"].fillna(False)
        htn15 = (d["sbp"] >= 140) | (d["dbp"] >= 90) | d["htn_med_2015"].fillna(False)
        conditions.update({"diabetes_2015": dm15, "hypertension_2015": htn15})
        exclude |= dm15 | htn15
    return d, exclude, conditions


def fit_variant(d, label, population, mode, imputations, scaling, covariates):
    fits = []
    for imp in imputations:
        work = d.copy()
        work[imp.columns] = imp
        fits.append(cr.fit_cox(work, ["z_exposure"] + covariates, scaling, mode))
    table, _, _ = assoc.pool_fits(fits, label, population, "M3", mode, len(fits))
    table["estimand"] = "SHR" if mode == "finegray" else "cause-specific HR"
    table = table.rename(columns={"or": "hazard_ratio", "ci_low": "hr_ci_low", "ci_high": "hr_ci_high"})
    return table, all(f["converged"] for f in fits)


def main():
    results, counts, convergence = [], [], []
    for population in ["baseline", "strict"]:
        base, exposure = cr.prepare_population("baseline" if population == "baseline" else "strict")
        variants = []
        if population == "baseline":
            variants += [
                ("exclude_cancer", base.loc[base["cancer"] != 1].copy(), False),
                ("exclude_first_interval_events", base.loc[base["cmm_2013"] != 1].copy(), False),
                ("winsorize_tyg_1_99", base.copy(), True),
            ]
        enhanced, exclude, conditions = enhanced_masks(base.copy(), "strict_enhanced" if population == "strict" else "baseline_enhanced")
        counts.append({"population": population, "original_n": len(base), "enhanced_n": int((~exclude).sum()), "excluded_n": int(exclude.sum()), **{f"excluded_{key}": int(value.sum()) for key, value in conditions.items()}})
        variants.append(("laboratory_medication_enhanced_exclusion", enhanced.loc[~exclude].copy(), False))
        for label, d, winsor in variants:
            if winsor:
                low, high = d[exposure].quantile([0.01, 0.99])
                d["z_exposure"] = assoc.zscore(d[exposure].clip(low, high))
            else:
                d["z_exposure"] = assoc.zscore(d[exposure])
            covariates = assoc.DEMO + assoc.M3_EXTRA + (["disease_count_2015"] if population == "mixed" else [])
            scaling = assoc.scaling_for(d, covariates + ["z_exposure"])
            imputations, audits = assoc.make_imputations(d, covariates, ["cause", "time"], N_IMPUTATIONS)
            pd.DataFrame(audits).to_csv(LOGS / f"charls_{population}_{label}_imputation_audit.csv", index=False, encoding="utf-8-sig")
            for mode in ["cause_cmm", "finegray"]:
                table, converged = fit_variant(d, f"charls_{population}_{label}", population, mode, imputations, scaling, covariates)
                results.append(table)
                convergence.append({"population": population, "variant": label, "mode": mode, "n": len(d), "cmm": int((d["cause"] == 1).sum()), "death": int((d["cause"] == 2).sum()), "all_converged": converged})
                print(population, label, mode, len(d), converged, flush=True)
    coefficients = pd.concat(results, ignore_index=True)
    coefficients.to_csv(TABLES / "charls_additional_sensitivity_coefficients.csv", index=False, encoding="utf-8-sig")
    coefficients.loc[coefficients["term"] == "z_exposure"].to_csv(TABLES / "charls_additional_sensitivity_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(counts).to_csv(LOGS / "charls_enhanced_definition_flow.csv", index=False, encoding="utf-8-sig")
    validation = {"imputations": N_IMPUTATIONS, "all_converged": all(x["all_converged"] for x in convergence), "models": convergence, "enhanced_rule": "Among self-reported disease-free cohorts, additionally exclude FPG>=126, HbA1c>=6.5, mean SBP>=140, mean DBP>=90, or relevant medication; outcomes remain the prespecified incident CMM", "early_event_rule": "Exclude first observed interval events, not exact 12-month events"}
    with open(LOGS / "charls_additional_sensitivity_validation.json", "w", encoding="utf-8") as f:
        json.dump(validation, f, ensure_ascii=False, indent=2)
    print(coefficients.loc[coefficients["term"] == "z_exposure", ["population", "model", "exposure", "estimand", "n", "events", "hazard_ratio", "hr_ci_low", "hr_ci_high", "p_value"]].to_string(index=False))


if __name__ == "__main__":
    main()
