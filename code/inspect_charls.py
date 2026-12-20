from pathlib import Path
import csv
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "生信20261219" / "CHARLS"
OUT = ROOT / "output" / "logs"
OUT.mkdir(parents=True, exist_ok=True)

FILES = [
    "CHARLS 第一波（2011）/Blood_20140429.dta",
    "CHARLS 第一波（2011）/biomarkers.dta",
    "CHARLS 第一波（2011）/demographic_background.dta",
    "CHARLS 第一波（2011）/health_status_and_functioning.dta",
    "CHARLS 第一波（2011）/health_care_and_insurance.dta",
    "CHARLS 第一波（2011）/weight.dta",
    "CHARLS 第二波（2013）/Biomarker.dta",
    "CHARLS 第二波（2013）/Health_Status_and_Functioning.dta",
    "CHARLS 第三波（2015）/Blood.dta",
    "CHARLS 第三波（2015）/Biomarker.dta",
    "CHARLS 第三波（2015）/Demographic_Background.dta",
    "CHARLS 第三波（2015）/Health_Status_and_Functioning.dta",
    "CHARLS 第三波（2015）/Weights.dta",
    "CHARLS 第四波（2018）/Health_Status_and_Functioning.dta",
    "CHARLS 第四波（2018）/Weights.dta",
    "CHARLS 第五波（2020）/Health_Status_and_Functioning.dta",
    "CHARLS 第五波（2020）/Weights.dta",
    "CHARLS 第五波（2020）/Sample_Infor.dta",
]

KEYWORDS = [
    "id", "glucose", "trigly", "hba1c", "cholesterol", "hdl", "ldl",
    "crp", "creatin", "bun", "uric", "wbc", "platelet", "hemoglobin",
    "diabet", "hypertension", "blood pressure", "systolic", "diastolic",
    "coronary", "heart disease", "stroke", "weight", "waist", "bmi",
    "fast", "smok", "drink", "alcohol", "cancer", "liver", "age",
    "gender", "sex", "education", "marri", "urban", "rural", "province",
    "community", "death", "died", "grip", "depress", "sleep", "cognition",
    "adl", "iadl", "fall", "pulse", "medication", "medicine",
]

rows = []
for rel in FILES:
    path = DATA / rel
    if not path.exists():
        print(f"MISSING\t{rel}")
        continue
    print(f"READING\t{rel}\t{path.stat().st_size / 1024**2:.1f} MB")
    reader = pd.read_stata(path, iterator=True, convert_categoricals=False)
    labels = reader.variable_labels()
    variables = list(labels)
    nobs, nvar = reader._nobs, len(variables)
    matched = []
    for name in variables:
        label = labels.get(name, "") or ""
        haystack = f"{name} {label}".lower()
        is_match = any(k in haystack for k in KEYWORDS)
        rows.append({
            "file": rel,
            "n_rows": nobs,
            "n_columns": nvar,
            "variable": name,
            "label": label,
            "keyword_match": int(is_match),
        })
        if is_match:
            matched.append((name, label))
    print(f"  rows={nobs:,}; columns={nvar:,}; keyword_matches={len(matched):,}")
    for name, label in matched:
        print(f"    {name}\t{label}")

inventory = OUT / "charls_variable_inventory.csv"
with inventory.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(f"SAVED\t{inventory}")
