"""Construct cleaned CHARLS analysis populations and clinical covariates."""
from pathlib import Path
import importlib.util
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "生信20261219" / "CHARLS"
OUT = ROOT / "output"
DERIVED = OUT / "derived"
LOGS = OUT / "logs"
DERIVED.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("cohort_builder", ROOT / "code" / "01_build_charls_tyg_cohort.py")
cb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cb)


def read_stata(relative, columns):
    return pd.read_stata(DATA / relative, columns=columns, convert_categoricals=False)


def standardize(frame):
    frame = frame.copy()
    frame["ID"] = cb.standardize_id(frame["ID"])
    assert frame["ID"].is_unique
    return frame


def base_two_tyg():
    b11 = standardize(read_stata("CHARLS 第一波（2011）/Blood_20140429.dta", ["ID", "qc1_va003", "newglu", "newtg"]))
    b15 = standardize(read_stata("CHARLS 第三波（2015）/Blood.dta", ["ID", "householdID", "communityID", "bl_fasting", "bl_glu", "bl_tg"]))
    b11 = b11.query("qc1_va003 == 1 and newglu > 0 and newtg > 0")
    b15 = b15.query("bl_fasting == 1 and bl_glu > 0 and bl_tg > 0")
    base = b11.merge(b15, on="ID", validate="one_to_one")
    dem = standardize(read_stata("CHARLS 第一波（2011）/demographic_background.dta", ["ID", "ba004", "ba002_1", "rgender", "bd001"]))
    base = base.merge(dem, on="ID", how="left", validate="one_to_one")
    base["age_2011"] = cb.numeric(base["ba004"]).fillna(2011 - cb.numeric(base["ba002_1"]))
    base = base.loc[base["age_2011"] >= 45].copy()
    base["tyg_2011"] = np.log(base["newglu"] * base["newtg"] / 2)
    base["tyg_2015"] = np.log(base["bl_glu"] * base["bl_tg"] / 2)
    base["tyg_mean"] = (base["tyg_2011"] + base["tyg_2015"]) / 2
    base["tyg_change"] = base["tyg_2015"] - base["tyg_2011"]
    for year in (2011, 2013, 2015, 2018, 2020):
        base = base.merge(cb.disease_wave(year), on="ID", how="left", validate="one_to_one")
    death = standardize(read_stata("CHARLS 第五波（2020）/Sample_Infor.dta", ["ID", "died"]))
    base = base.merge(death, on="ID", how="left", validate="one_to_one")
    base["cmm_event_5y"] = np.where((base["cmm_2018"] == 1) | (base["cmm_2020"] == 1), 1.0, np.where(base["cmm_2020"] == 0, 0.0, np.nan))
    base["death_5y"] = np.where(cb.numeric(base["died"]) == 1, 1.0, np.where(cb.numeric(base["died"]).notna(), 0.0, np.nan))
    return base


def base_2011():
    b11 = standardize(read_stata("CHARLS 第一波（2011）/Blood_20140429.dta", ["ID", "qc1_va003", "newglu", "newtg"]))
    base = b11.query("qc1_va003 == 1 and newglu > 0 and newtg > 0").copy()
    dem = standardize(read_stata("CHARLS 第一波（2011）/demographic_background.dta", ["ID", "householdID", "communityID", "ba004", "ba002_1", "rgender", "bd001"]))
    base = base.merge(dem, on="ID", how="left", validate="one_to_one")
    base["age_2011"] = cb.numeric(base["ba004"]).fillna(2011 - cb.numeric(base["ba002_1"]))
    base = base.loc[base["age_2011"] >= 45].copy()
    base["tyg_2011"] = np.log(base["newglu"] * base["newtg"] / 2)
    for year in (2011, 2013, 2015, 2018, 2020):
        base = base.merge(cb.disease_wave(year), on="ID", how="left", validate="one_to_one")
    death = standardize(read_stata("CHARLS 第五波（2020）/Sample_Infor.dta", ["ID", "died"]))
    base = base.merge(death, on="ID", how="left", validate="one_to_one")
    for target in (2015, 2018, 2020):
        years = [y for y in (2013, 2015, 2018, 2020) if y <= target]
        any_event = np.logical_or.reduce([(base[f"cmm_{y}"] == 1).to_numpy() for y in years])
        base[f"cmm_event_{target}"] = np.where(any_event, 1.0, np.where(base[f"cmm_{target}"] == 0, 0.0, np.nan))
    base["death_by_2020"] = np.where(cb.numeric(base["died"]) == 1, 1.0, np.where(cb.numeric(base["died"]).notna(), 0.0, np.nan))
    return base


def other_disease(raw, year, idx):
    current = cb.numeric(raw[f"da007_{idx}_"])
    if year == 2011:
        return pd.Series(np.select([current == 1, current == 2], [1.0, 0.0], default=np.nan), index=raw.index)
    history = cb.numeric(raw[f"zda007_{idx}_"])
    verify = cb.numeric(raw[f"da007_w2_1_{idx}_"])
    new = cb.numeric(raw[f"da007_w2_2_{idx}_"])
    yes = (current == 1) | (new == 1) | ((history == 1) & ((verify == 1) | verify.isna())) | (history.isna() & (verify == 2))
    no = (current == 2) | (new == 2) | (history == 2) | ((history == 1) & (verify == 2))
    return pd.Series(np.select([yes, no], [1.0, 0.0], default=np.nan), index=raw.index)


def valid_range(series, low, high, inclusive=True):
    numeric = cb.numeric(series)
    if inclusive:
        valid = numeric.between(low, high)
    else:
        valid = (numeric > low) & (numeric < high)
    return numeric.where(valid)


def cognition_scores(raw):
    result = pd.DataFrame(index=raw.index)
    proxy = cb.numeric(raw["proxy"]) if "proxy" in raw else pd.Series(0, index=raw.index)
    administered = raw[["dc002", "dc003", "dc019", "dc025"]].notna().any(axis=1) & (proxy != 1)
    for col in ("dc001s1", "dc001s2", "dc001s3"):
        result[col + "_score"] = (cb.numeric(raw[col]) == 1).astype(float).where(administered)
    result["dc002_score"] = cb.numeric(raw["dc002"]).map({1: 1.0, 2: 0.0}).where(administered)
    result["dc003_score"] = cb.numeric(raw["dc003"]).map({1: 1.0, 2: 0.0}).where(administered)
    expected = [93, 86, 79, 72, 65]
    for col, answer in zip(("dc019", "dc020", "dc021", "dc022", "dc023"), expected):
        result[col + "_score"] = (cb.numeric(raw[col]) == answer).astype(float).where(administered)
    result["drawing_score"] = cb.numeric(raw["dc025"]).map({1: 1.0, 2: 0.0}).where(administered)
    target_cols = [f"dc006_wordlist_{i}_" for i in range(1, 11)]
    # Word-list target fields contain Chinese words; response fields record the
    # recalled word's position (1–10). Score each position at most once.
    if all(col in raw.columns for col in target_cols):
        targets_present = raw[target_cols].fillna("").astype(str).apply(lambda col: col.str.strip().ne("")).all(axis=1) & administered
    else:
        # CHARLS 2011 stores only the word-list version, not the target words.
        targets_present = raw["dc006_version"].notna() & administered
    immediate = pd.concat([(cb.numeric(raw[f"dc006s{i}"]) == i).astype(float) for i in range(1, 11)], axis=1).sum(axis=1)
    delayed = pd.concat([(cb.numeric(raw[f"dc027s{i}"]) == i).astype(float) for i in range(1, 11)], axis=1).sum(axis=1)
    result["immediate_recall"] = immediate.where(targets_present)
    result["delayed_recall"] = delayed.where(targets_present)
    tics_cols = [c + "_score" for c in ("dc001s1", "dc001s2", "dc001s3", "dc002", "dc003", "dc019", "dc020", "dc021", "dc022", "dc023")]
    result["cognition_total"] = result[tics_cols + ["drawing_score", "immediate_recall", "delayed_recall"]].sum(axis=1, min_count=len(tics_cols) + 3)
    return result["cognition_total"]


def add_covariates(base, year):
    if year == 2015:
        health_path = "CHARLS 第三波（2015）/Health_Status_and_Functioning.dta"
        dem_path = "CHARLS 第三波（2015）/Demographic_Background.dta"
        bio_path = "CHARLS 第三波（2015）/Biomarker.dta"
        blood_path = "CHARLS 第三波（2015）/Blood.dta"
    else:
        health_path = "CHARLS 第一波（2011）/health_status_and_functioning.dta"
        dem_path = "CHARLS 第一波（2011）/demographic_background.dta"
        bio_path = "CHARLS 第一波（2011）/biomarkers.dta"
        blood_path = "CHARLS 第一波（2011）/Blood_20140429.dta"
    health_cols = ["ID", "da023", "da049", "da059", "zda059", "da061", "da067", "db010", "db011", "db012", "db013", "db014", "db015", "db016", "db017", "db018", "db019", "db020", "dc001s1", "dc001s2", "dc001s3", "dc002", "dc003", "dc019", "dc020", "dc021", "dc022", "dc023", "dc025", "dc009", "dc010", "dc011", "dc012", "dc013", "dc014", "dc015", "dc016", "dc017", "dc018", "proxy"]
    health_cols += [f"dc006_wordlist_{i}_" for i in range(1, 11)] + ["dc006_version"] + [f"dc006s{i}" for i in range(1, 13)] + [f"dc027s{i}" for i in range(1, 13)]
    for idx in (4, 6):
        health_cols.append(f"da007_{idx}_")
        if year == 2015:
            health_cols += [f"zda007_{idx}_", f"da007_w2_1_{idx}_", f"da007_w2_2_{idx}_"]
    labels = pd.io.stata.StataReader(DATA / health_path).variable_labels()
    health_cols = list(dict.fromkeys(c for c in health_cols if c in labels))
    health = standardize(read_stata(health_path, health_cols))
    dem = standardize(read_stata(dem_path, ["ID", "be001"]))
    bio_cols = ["ID"] + [f"qa{v}" for v in ("003", "004", "005", "007", "008", "009", "011", "012", "013")] + [f"qc00{i}" for i in (3, 4, 5, 6)] + ["qi002", "ql002", "qm002"]
    bio = standardize(read_stata(bio_path, bio_cols))
    blood_vars = ["ID", "bloodweight", "newhba1c", "newhdl", "newldl", "newcrea", "newbun", "newua", "newcrp", "qc1_vb002", "qc1_vb009", "qc1_vb004"] if year == 2011 else ["ID", "Blood_weight", "bl_hbalc", "bl_hdl", "bl_ldl", "bl_crea", "bl_bun", "bl_ua", "bl_crp", "bl_wbc", "bl_plt", "bl_hgb"]
    blood = standardize(read_stata(blood_path, blood_vars))
    psu = pd.read_stata(DATA / "CHARLS 第一波（2011）/psu.dta", convert_categoricals=False)
    psu["communityID"] = psu["communityID"].astype("string").str.strip()
    psu = psu[["communityID", "province", "urban_nbs"]]
    assert psu["communityID"].is_unique

    raw = health.merge(dem, on="ID", how="left", validate="one_to_one").merge(bio, on="ID", how="left", validate="one_to_one").merge(blood, on="ID", how="left", validate="one_to_one")
    raw = base[["ID", "communityID"]].merge(raw, on="ID", how="left", validate="one_to_one").merge(psu, on="communityID", how="left", validate="many_to_one")
    out = base.copy()
    # Retain the exact source fields used in cleaning with an explicit prefix.
    for col in raw.columns:
        if col not in {"ID", "communityID"}:
            out[f"raw_{year}_{col}"] = raw[col].to_numpy()
    out["age"] = out["age_2011"] + (4 if year == 2015 else 0)
    out["sex"] = cb.numeric(out["rgender"])
    out["education_years"] = cb.numeric(out["bd001"]).map({1: 0, 2: 3, 3: 3, 4: 6, 5: 9, 6: 12, 7: 12, 8: 15, 9: 16, 10: 19, 11: 23})
    out["married_partnered"] = cb.numeric(raw["be001"]).isin([1, 2, 7]).astype(float).where(raw["be001"].notna())
    out["urban_nbs"] = cb.numeric(raw["urban_nbs"]).where(cb.numeric(raw["urban_nbs"]).isin([0, 1]))
    eastern = ("北京", "天津", "河北", "上海", "江苏", "浙江", "福建", "山东", "广东", "海南")
    central = ("山西", "安徽", "江西", "河南", "湖北", "湖南")
    northeast = ("辽宁", "吉林", "黑龙江")
    province = raw["province"].astype("string")
    out["province"] = province
    out["region"] = np.select([province.str.contains("|".join(eastern), regex=True).fillna(False), province.str.contains("|".join(central), regex=True).fillna(False), province.str.contains("|".join(northeast), regex=True).fillna(False), province.notna()], ["East", "Central", "Northeast", "West"], default=None)
    out.loc[province.isna(), "region"] = np.nan

    ever_smoke = (cb.numeric(raw["da059"]) == 1) | (cb.numeric(raw.get("zda059")) == 1)
    never_smoke = (cb.numeric(raw["da059"]) == 2) | (cb.numeric(raw.get("zda059")) == 2) | (cb.numeric(raw["da061"]) == 3)
    current_smoke = cb.numeric(raw["da061"]) == 1
    former_smoke = (cb.numeric(raw["da061"]) == 2) & ~current_smoke
    out["smoking_status"] = np.select([current_smoke, former_smoke, never_smoke & ~ever_smoke, ever_smoke], ["current", "former", "never", "former"], default=None)
    unknown_smoke = ~(current_smoke | former_smoke | never_smoke | ever_smoke)
    out.loc[unknown_smoke, "smoking_status"] = np.nan
    out["alcohol_status"] = cb.numeric(raw["da067"]).map({3: 0, 2: 1, 1: 2})

    height = valid_range(raw["qi002"], 120, 220)
    weight = valid_range(raw["ql002"], 25, 250)
    out["height_cm"] = height
    out["weight_kg"] = weight
    out["bmi"] = (weight / (height / 100) ** 2).where(lambda x: x.between(10, 80))
    out["waist_cm"] = valid_range(raw["qm002"], 40, 200)
    for name, cols, low, high in [
        ("sbp", ["qa003", "qa007", "qa011"], 60, 260),
        ("dbp", ["qa004", "qa008", "qa012"], 30, 160),
        ("pulse", ["qa005", "qa009", "qa013"], 30, 220),
    ]:
        cleaned = pd.concat([valid_range(raw[c], low, high) for c in cols], axis=1)
        out[name] = cleaned.mean(axis=1, skipna=True)
    grip = pd.concat([valid_range(raw[f"qc00{i}"], 0, 100, inclusive=False) for i in (3, 4, 5, 6)], axis=1)
    out["grip_strength"] = grip.max(axis=1, skipna=True)

    mapping = {
        "hba1c": "newhba1c" if year == 2011 else "bl_hbalc",
        "hdl_mg_dl": "newhdl" if year == 2011 else "bl_hdl",
        "ldl_mg_dl": "newldl" if year == 2011 else "bl_ldl",
        "creatinine_mg_dl": "newcrea" if year == 2011 else "bl_crea",
        "bun_mg_dl": "newbun" if year == 2011 else "bl_bun",
        "uric_acid_mg_dl": "newua" if year == 2011 else "bl_ua",
        "crp_mg_l": "newcrp" if year == 2011 else "bl_crp",
        "wbc": "qc1_vb002" if year == 2011 else "bl_wbc",
        "platelets": "qc1_vb009" if year == 2011 else "bl_plt",
        "hemoglobin_g_dl": "qc1_vb004" if year == 2011 else "bl_hgb",
        "blood_weight": "bloodweight" if year == 2011 else "Blood_weight",
    }
    ranges = {"hba1c": (3, 20), "hdl_mg_dl": (5, 150), "ldl_mg_dl": (5, 300), "creatinine_mg_dl": (0.1, 20), "bun_mg_dl": (1, 150), "uric_acid_mg_dl": (0.5, 20), "crp_mg_l": (0.01, 500), "wbc": (0.1, 100), "platelets": (1, 2000), "hemoglobin_g_dl": (2, 25), "blood_weight": (0, np.inf)}
    for name, col in mapping.items():
        low, high = ranges[name]
        out[name] = valid_range(raw[col], low, high, inclusive=(name != "blood_weight")) if np.isfinite(high) else cb.numeric(raw[col]).where(cb.numeric(raw[col]) > 0)
    female = out["sex"] == 2
    k = np.where(female, 0.7, 0.9)
    alpha = np.where(female, -0.241, -0.302)
    ratio = out["creatinine_mg_dl"] / k
    out["egfr_ckd_epi_2021"] = (142 * np.minimum(ratio, 1) ** alpha * np.maximum(ratio, 1) ** -1.2 * 0.9938 ** out["age"] * np.where(female, 1.012, 1.0)).where(out["creatinine_mg_dl"].notna())
    out["log_bun"] = np.log(out["bun_mg_dl"])
    out["log_crp"] = np.log(out["crp_mg_l"])
    out["log_wbc"] = np.log(out["wbc"])
    out["log_platelets"] = np.log(out["platelets"])
    out["cancer"] = other_disease(raw, year, 4)
    out["liver_disease"] = other_disease(raw, year, 6)
    out["fallen"] = cb.numeric(raw["da023"]).map({1: 1.0, 2: 0.0})
    out["sleep_hours"] = valid_range(raw["da049"], 0, 24)

    adl_cols = ["db010", "db011", "db012", "db013", "db014", "db015"]
    iadl_cols = ["db016", "db017", "db018", "db019", "db020"]
    for name, cols in [("adl_impairments", adl_cols), ("iadl_impairments", iadl_cols)]:
        items = raw[cols].apply(cb.numeric)
        items = items.where(items.ge(1) & items.le(4))
        out[name] = (items >= 2).sum(axis=1).where(items.notna().all(axis=1))
    cesd_cols = ["dc009", "dc010", "dc011", "dc012", "dc013", "dc014", "dc015", "dc016", "dc017", "dc018"]
    cesd = raw[cesd_cols].apply(cb.numeric)
    cesd = cesd.where(cesd.ge(1) & cesd.le(4))
    for col in ("dc013", "dc016"):
        cesd[col] = 5 - cesd[col]
    cesd = cesd - 1
    out["cesd10"] = cesd.sum(axis=1, min_count=10)
    out["cognition_total"] = cognition_scores(raw)
    return out


def add_trajectory(frame):
    cut11, cut15 = frame["tyg_2011"].median(), frame["tyg_2015"].median()
    high11, high15 = frame["tyg_2011"] > cut11, frame["tyg_2015"] > cut15
    frame["tyg_trajectory"] = np.select([~high11 & ~high15, ~high11 & high15, high11 & ~high15, high11 & high15], ["stable_low", "increasing", "decreasing", "stable_high"], default="unknown")
    return frame, cut11, cut15


flow = []
all_double = add_covariates(base_two_tyg(), 2015)
strict_mask = (all_double[[f"{d}_2011" for d in cb.DISEASES]] == 0).all(axis=1) & (all_double[[f"{d}_2015" for d in cb.DISEASES]] == 0).all(axis=1)
mixed_mask = (all_double["cmm_2011"] == 0) & (all_double["cmm_2015"] == 0)
strict, cut11, cut15 = add_trajectory(all_double.loc[strict_mask].copy())
mixed, _, _ = add_trajectory(all_double.loc[mixed_mask].copy())
strict.to_csv(DERIVED / "charls_strict_landmark_clinical.csv", index=False, encoding="utf-8-sig")
mixed.to_csv(DERIVED / "charls_mixed_landmark_clinical.csv", index=False, encoding="utf-8-sig")
flow += [{"population": "two_TyG_age_eligible", "n": len(all_double)}, {"population": "strict_landmark", "n": len(strict), "events": int((strict["cmm_event_5y"] == 1).sum()), "valid_binary_outcome": int(strict["cmm_event_5y"].notna().sum())}, {"population": "mixed_landmark", "n": len(mixed), "events": int((mixed["cmm_event_5y"] == 1).sum()), "valid_binary_outcome": int(mixed["cmm_event_5y"].notna().sum())}]

all_baseline = add_covariates(base_2011(), 2011)
all_baseline.to_csv(DERIVED / "charls_2011_all_clinical.csv", index=False, encoding="utf-8-sig")
baseline_cmmfree = all_baseline.loc[all_baseline["cmm_2011"] == 0].copy()
baseline_zero = all_baseline.loc[(all_baseline[[f"{d}_2011" for d in cb.DISEASES]] == 0).all(axis=1)].copy()
baseline_cmmfree.to_csv(DERIVED / "charls_2011_cmmfree_clinical.csv", index=False, encoding="utf-8-sig")
baseline_zero.to_csv(DERIVED / "charls_2011_zero_disease_clinical.csv", index=False, encoding="utf-8-sig")
flow += [{"population": "baseline_2011_age_fasting_valid", "n": len(all_baseline)}, {"population": "baseline_2011_cmmfree", "n": len(baseline_cmmfree)}, {"population": "baseline_2011_zero_disease", "n": len(baseline_zero)}]

# Independent cross-check against the original strict-cohort builder.
original = pd.read_csv(DERIVED / "charls_two_tyg_disease_free_landmark.csv", dtype={"ID": str})
validation = {
    "strict_id_set_matches_original": set(strict["ID"]) == set(original["ID"]),
    "strict_n": len(strict),
    "mixed_n": len(mixed),
    "baseline_cmmfree_n": len(baseline_cmmfree),
    "baseline_zero_n": len(baseline_zero),
    "strict_tyg_median_2011": float(cut11),
    "strict_tyg_median_2015": float(cut15),
    "strict_unique_ids": bool(strict["ID"].is_unique),
    "mixed_unique_ids": bool(mixed["ID"].is_unique),
    "baseline_unique_ids": bool(all_baseline["ID"].is_unique),
}
with open(LOGS / "charls_clinical_population_validation.json", "w", encoding="utf-8") as f:
    json.dump(validation, f, ensure_ascii=False, indent=2)
pd.DataFrame(flow).to_csv(LOGS / "charls_clinical_population_flow.csv", index=False, encoding="utf-8-sig")

clinical_vars = ["age", "sex", "education_years", "married_partnered", "urban_nbs", "region", "smoking_status", "alcohol_status", "bmi", "waist_cm", "cancer", "liver_disease", "hba1c", "hdl_mg_dl", "ldl_mg_dl", "egfr_ckd_epi_2021", "log_bun", "uric_acid_mg_dl", "log_crp", "log_wbc", "log_platelets", "hemoglobin_g_dl", "sbp", "dbp", "pulse", "grip_strength", "cognition_total", "adl_impairments", "iadl_impairments", "cesd10", "sleep_hours", "fallen", "blood_weight"]
missing_rows = []
for name, frame in [("strict", strict), ("mixed", mixed), ("baseline_cmmfree", baseline_cmmfree), ("baseline_zero", baseline_zero)]:
    for col in clinical_vars:
        missing_rows.append({"population": name, "variable": col, "n": len(frame), "missing_n": int(frame[col].isna().sum()), "missing_percent": float(frame[col].isna().mean() * 100), "nonmissing_n": int(frame[col].notna().sum())})
pd.DataFrame(missing_rows).to_csv(LOGS / "charls_clinical_missing_report.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(flow).to_string(index=False))
print("\nStrict missingness (%):")
print((strict[clinical_vars].isna().mean() * 100).round(2).to_string())
print("\nValidation:")
print(json.dumps(validation, ensure_ascii=False, indent=2))
