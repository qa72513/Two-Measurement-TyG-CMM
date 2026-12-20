"""Create publication-ready cohort characteristic and missingness tables."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
TABLES = OUT / "tables"
TABLES.mkdir(exist_ok=True)


def numeric(s):
    return pd.to_numeric(s, errors="coerce")


def continuous(d, col, weight=None):
    x = numeric(d[col])
    ok = x.notna()
    x = x.loc[ok].astype(float)
    if weight is None:
        return float(x.mean()), float(x.std(ddof=1)), int(x.size)
    w = numeric(d.loc[ok, weight]).astype(float)
    mean = np.average(x, weights=w)
    variance = np.average((x - mean) ** 2, weights=w)
    return float(mean), float(np.sqrt(variance)), int(x.size)


def categorical(d, col, level, weight=None):
    x = d[col]
    ok = x.notna()
    selected = x.loc[ok] == level
    if weight is None:
        return int(selected.sum()), float(100 * selected.mean()), int(ok.sum())
    w = numeric(d.loc[ok, weight]).astype(float)
    percent = 100 * w.loc[selected].sum() / w.sum()
    return int(selected.sum()), float(percent), int(ok.sum())


def fmt_cont(d, col, weight=None, digits=1):
    mean, sd, n = continuous(d, col, weight)
    return f"{mean:.{digits}f} ± {sd:.{digits}f}", n


def fmt_cat(d, col, level, weight=None, digits=1):
    count, percent, n = categorical(d, col, level, weight)
    suffix = "" if weight is None else " weighted"
    return f"{count} ({percent:.{digits}f}%{suffix})", n


def build():
    sources = {}
    strict = pd.read_csv(OUT / "derived" / "charls_strict_landmark_clinical.csv", low_memory=False)
    mixed = pd.read_csv(OUT / "derived" / "charls_mixed_landmark_clinical.csv", low_memory=False)
    baseline = pd.read_csv(OUT / "derived" / "charls_2011_zero_disease_clinical.csv", low_memory=False)
    nhanes = pd.read_csv(OUT / "derived" / "nhanes_five_cycle_tyg_cmm.csv", low_memory=False)
    strict = strict.loc[strict["cmm_event_5y"].notna()].copy()
    mixed = mixed.loc[mixed["cmm_event_5y"].notna()].copy()
    baseline = baseline.loc[baseline["cmm_event_2020"].notna()].copy()
    sources["CHARLS strict landmark"] = (strict, None, "cmm_event_5y")
    sources["CHARLS mixed landmark"] = (mixed, None, "cmm_event_5y")
    sources["CHARLS 2011 zero disease"] = (baseline, None, "cmm_event_2020")
    sources["NHANES five cycles"] = (nhanes, "fasting_weight_10yr", "cmm")
    rows, missing = [], []
    variable_map = {
        "Age, years": "age", "BMI, kg/m²": "bmi", "Waist circumference, cm": "waist_cm",
        "HbA1c, %": "hba1c", "HDL-C, mg/dL": "hdl_mg_dl", "LDL-C, mg/dL": "ldl_mg_dl",
        "eGFR, mL/min/1.73m²": "egfr_ckd_epi_2021", "CRP, mg/L": "crp_mg_l",
        "Systolic BP, mmHg": "sbp", "Diastolic BP, mmHg": "dbp",
    }
    for cohort, (d, weight, outcome) in sources.items():
        rows.append({"variable": "Participants, n", "cohort": cohort, "value": f"{len(d):,}", "nonmissing_n": len(d)})
        if weight:
            count, percent, n = categorical(d, outcome, 1, weight)
            value = f"{count:,} ({percent:.1f}% weighted)"
        else:
            count = int((d[outcome] == 1).sum())
            value = f"{count:,} ({100 * count / len(d):.1f}%)"
        rows.append({"variable": "CMM, n (%)", "cohort": cohort, "value": value, "nonmissing_n": int(d[outcome].notna().sum())})
        rows.append({"variable": "Female, n (%)", "cohort": cohort, "value": fmt_cat(d, "sex", 2, weight)[0],
                     "nonmissing_n": fmt_cat(d, "sex", 2, weight)[1]})
        rows.append({"variable": "Current smoker, n (%)", "cohort": cohort,
                     "value": fmt_cat(d, "smoking_status", "current", weight)[0],
                     "nonmissing_n": fmt_cat(d, "smoking_status", "current", weight)[1]})
        for label, col in variable_map.items():
            if col in d:
                value, n = fmt_cont(d, col, weight)
                rows.append({"variable": label, "cohort": cohort, "value": value, "nonmissing_n": n})
        if cohort.startswith("NHANES"):
            exposures = {"Fasting glucose, mg/dL": "fpg_mg_dl", "Triglycerides, mg/dL": "tg_mg_dl", "TyG": "tyg"}
        elif "2011 zero" in cohort:
            exposures = {"Fasting glucose, mg/dL": "newglu", "Triglycerides, mg/dL": "newtg", "TyG 2011": "tyg_2011"}
        else:
            exposures = {"Current fasting glucose, mg/dL": "bl_glu", "Current triglycerides, mg/dL": "bl_tg",
                         "TyG 2011": "tyg_2011", "TyG 2015": "tyg_2015", "Two-measurement mean TyG": "tyg_mean"}
        for label, col in exposures.items():
            value, n = fmt_cont(d, col, weight, 2 if "TyG" in label else 1)
            rows.append({"variable": label, "cohort": cohort, "value": value, "nonmissing_n": n})
        for col in sorted(set(list(variable_map.values()) + list(exposures) + ["sex", "smoking_status"])):
            if col in d:
                missing.append({"cohort": cohort, "variable": col, "n": len(d), "missing_n": int(d[col].isna().sum()),
                                "missing_percent": 100 * d[col].isna().mean()})
    characteristics = pd.DataFrame(rows)
    characteristics.to_csv(TABLES / "Table1_cohort_characteristics_long.csv", index=False, encoding="utf-8-sig")
    wide = characteristics.pivot(index="variable", columns="cohort", values="value").reset_index()
    wide.to_csv(TABLES / "Table1_cohort_characteristics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(missing).to_csv(TABLES / "Table1_missingness.csv", index=False, encoding="utf-8-sig")
    validation = {"cohorts": {name: {"n": len(d), "events": int((d[outcome] == 1).sum()),
                                      "weighted_descriptives": weight is not None}
                               for name, (d, weight, outcome) in sources.items()},
                  "continuous": "Mean ± SD; NHANES uses fasting 10-year weights, CHARLS unweighted",
                  "categorical": "Unweighted n and percent for CHARLS; unweighted n and weighted percent for NHANES",
                  "note": "Tables describe valid-outcome analysis sets, not the larger competing-risk risk sets"}
    with open(OUT / "logs" / "Table1_validation.json", "w", encoding="utf-8") as f:
        json.dump(validation, f, ensure_ascii=False, indent=2)
    print(wide.to_string(index=False))
    print(json.dumps(validation, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    build()
