"""Diagnose CHARLS cohort discrepancies without tuning to target results."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
module_path = ROOT / "code" / "01_build_charls_tyg_cohort.py"
spec = importlib.util.spec_from_file_location("cohort_builder", module_path)
cb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cb)
DATA = ROOT / "生信20261219" / "CHARLS"

blood11 = pd.read_stata(
    DATA / "CHARLS 第一波（2011）/Blood_20140429.dta",
    columns=["ID", "qc1_va003", "newglu", "newtg"], convert_categoricals=False,
)
blood15 = pd.read_stata(
    DATA / "CHARLS 第三波（2015）/Blood.dta",
    columns=["ID", "bl_fasting", "bl_glu", "bl_tg"], convert_categoricals=False,
)
for df in (blood11, blood15):
    df["ID"] = cb.standardize_id(df["ID"])
base = blood11.query("qc1_va003 == 1 and newglu > 0 and newtg > 0").merge(
    blood15.query("bl_fasting == 1 and bl_glu > 0 and bl_tg > 0"), on="ID", validate="one_to_one"
)
dem = pd.read_stata(
    DATA / "CHARLS 第一波（2011）/demographic_background.dta",
    columns=["ID", "ba004", "ba002_1"], convert_categoricals=False,
)
dem["ID"] = cb.standardize_id(dem["ID"])
base = base.merge(dem, on="ID", how="left", validate="one_to_one")
base["age"] = cb.numeric(base["ba004"]).fillna(2011 - cb.numeric(base["ba002_1"]))
base = base.loc[base["age"] >= 45].copy()

raw = {}
for year in (2011, 2015):
    cols = ["ID"] + [f"da007_{i}_" for i in cb.DISEASES.values()]
    if year == 2015:
        for i in cb.DISEASES.values():
            cols += [f"zda007_{i}_", f"da007_w2_1_{i}_", f"da007_w2_2_{i}_"]
    df = pd.read_stata(DATA / cb.WAVES[year], columns=cols, convert_categoricals=False)
    df["ID"] = cb.standardize_id(df["ID"])
    raw[year] = base[["ID"]].merge(df, on="ID", how="left", validate="one_to_one")

existing = base[["ID"]].copy()
for year in (2011, 2015):
    existing = existing.merge(cb.disease_wave(year), on="ID", how="left", validate="one_to_one")


def classify(year, method):
    out = pd.DataFrame({"ID": raw[year]["ID"]})
    for disease, idx in cb.DISEASES.items():
        cur = cb.numeric(raw[year][f"da007_{idx}_"])
        if year == 2011:
            yes = cur == 1
            no = cur == 2
        else:
            hist = cb.numeric(raw[year][f"zda007_{idx}_"])
            verify = cb.numeric(raw[year][f"da007_w2_1_{idx}_"])
            new = cb.numeric(raw[year][f"da007_w2_2_{idx}_"])
            if method == "history_always":
                yes = (cur == 1) | (new == 1) | (hist == 1) | (verify == 1)
            elif method == "history_verified_only":
                yes = (cur == 1) | (new == 1) | ((hist == 1) & (verify == 1))
            elif method == "history_unless_denied":
                yes = (cur == 1) | (new == 1) | ((hist == 1) & (verify != 2)) | (hist.isna() & (verify == 2))
            else:
                raise ValueError(method)
            no = (cur == 2) | (new == 2) | (hist == 2)
        out[disease] = np.select([yes, no], [1.0, 0.0], default=np.nan)
    return out


def zero_count(df11, df15, missing_as_no=False):
    d11 = df11[list(cb.DISEASES)]
    d15 = df15[list(cb.DISEASES)]
    if missing_as_no:
        d11 = d11.fillna(0)
        d15 = d15.fillna(0)
    return int(((d11 == 0).all(axis=1) & (d15 == 0).all(axis=1)).sum())


def cmm_free_count(df11, df15, missing_as_no=False):
    d11 = df11[list(cb.DISEASES)]
    d15 = df15[list(cb.DISEASES)]
    if missing_as_no:
        d11 = d11.fillna(0)
        d15 = d15.fillna(0)
    n11 = d11.sum(axis=1, min_count=1)
    n15 = d15.sum(axis=1, min_count=1)
    return int(((n11 < 2) & (n15 < 2)).sum())


rows = []
for method in ("history_always", "history_verified_only", "history_unless_denied"):
    d11 = classify(2011, method)
    d15 = classify(2015, method)
    for missing_as_no in (False, True):
        rows.append({
            "method": method,
            "missing_as_no": missing_as_no,
            "strict_zero": zero_count(d11, d15, missing_as_no),
            "cmm_free": cmm_free_count(d11, d15, missing_as_no),
        })
print("Age-eligible with two valid fasting TyG:", len(base))
print("\nAlternative coding diagnostics (not candidate rules chosen by target n):")
print(pd.DataFrame(rows).to_string(index=False))

strict11 = (existing[[f"{d}_2011" for d in cb.DISEASES]] == 0).all(axis=1)
strict15 = (existing[[f"{d}_2015" for d in cb.DISEASES]] == 0).all(axis=1)
cmmfree11 = existing["cmm_2011"] == 0
cmmfree15 = existing["cmm_2015"] == 0
print("\nExisting implementation:")
for name, mask in {
    "strict zero both": strict11 & strict15,
    "CMM-free both": cmmfree11 & cmmfree15,
    "strict 2011, CMM-free 2015": strict11 & cmmfree15,
    "CMM-free 2011, strict 2015": cmmfree11 & strict15,
    "strict zero 2011 only": strict11,
    "CMM-free 2011 only": cmmfree11,
    "strict zero 2015 only": strict15,
    "CMM-free 2015 only": cmmfree15,
}.items():
    print(f"{name}: {int(mask.sum())}")

strict = existing.loc[strict11 & strict15].copy()
print("\nExisting strict cohort disease-specific 2015 missing counts:")
print(strict[[f"{d}_2015" for d in cb.DISEASES]].isna().sum().to_string())

print("\nRaw 2015 field frequencies in age-eligible double-TyG sample:")
for idx in cb.DISEASES.values():
    for col in (f"da007_{idx}_", f"zda007_{idx}_", f"da007_w2_1_{idx}_", f"da007_w2_2_{idx}_"):
        counts = raw[2015][col].value_counts(dropna=False).sort_index()
        print(col, counts.to_dict())

out = ROOT / "output" / "logs" / "charls_cohort_discrepancy_diagnostics.csv"
pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
print(f"\nSaved diagnostics: {out}")

# Compare downstream counts for transparent missing-data scenarios. These are
# diagnostics only; treating unknown disease as absent is not the main rule.
outcomes = existing[["ID"]].copy()
for year in (2018, 2020):
    outcomes = outcomes.merge(cb.disease_wave(year), on="ID", how="left", validate="one_to_one")
sample20 = pd.read_stata(
    DATA / "CHARLS 第五波（2020）/Sample_Infor.dta", columns=["ID", "died"], convert_categoricals=False
)
sample20["ID"] = cb.standardize_id(sample20["ID"])
outcomes = outcomes.merge(sample20, on="ID", how="left", validate="one_to_one")

scenario_rows = []
for method in ("history_verified_only", "history_unless_denied"):
    d11 = classify(2011, method)
    d15 = classify(2015, method)
    for missing_as_no in (False, True):
        a = d11[list(cb.DISEASES)].copy()
        b = d15[list(cb.DISEASES)].copy()
        if missing_as_no:
            a = a.fillna(0)
            b = b.fillna(0)
        mask = (a == 0).all(axis=1) & (b == 0).all(axis=1)
        ids = d11.loc[mask, "ID"]
        z = outcomes.loc[outcomes["ID"].isin(ids)].copy()
        event = np.where(
            (z["cmm_2018"] == 1) | (z["cmm_2020"] == 1), 1.0,
            np.where(z["cmm_2020"] == 0, 0.0, np.nan),
        )
        scenario_rows.append({
            "method": method,
            "missing_as_no": missing_as_no,
            "landmark_n": len(z),
            "valid_binary_outcome_n": int(pd.notna(event).sum()),
            "incident_cmm_n": int(np.nansum(event == 1)),
            "deaths_by_2020_n": int((cb.numeric(z["died"]) == 1).sum()),
        })
scenario_df = pd.DataFrame(scenario_rows)
print("\nDownstream outcome diagnostics:")
print(scenario_df.to_string(index=False))
scenario_df.to_csv(
    ROOT / "output" / "logs" / "charls_cohort_missing_rule_scenarios.csv",
    index=False, encoding="utf-8-sig",
)
