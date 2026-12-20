from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "生信20261219" / "CHARLS"

specs = {
    "2011 blood": ("CHARLS 第一波（2011）/Blood_20140429.dta", ["ID", "qc1_va003", "newglu", "newtg"]),
    "2015 blood": ("CHARLS 第三波（2015）/Blood.dta", ["ID", "bl_fasting", "bl_glu", "bl_tg"]),
    "2011 disease": ("CHARLS 第一波（2011）/health_status_and_functioning.dta", ["ID", "da007_1_", "da007_3_", "da007_7_", "da007_8_"]),
    "2013 disease": ("CHARLS 第二波（2013）/Health_Status_and_Functioning.dta", ["ID", "da007_1_", "da007_3_", "da007_7_", "da007_8_"]),
    "2015 disease": ("CHARLS 第三波（2015）/Health_Status_and_Functioning.dta", ["ID", "da007_1_", "da007_3_", "da007_7_", "da007_8_"]),
    "2018 disease": ("CHARLS 第四波（2018）/Health_Status_and_Functioning.dta", ["ID", "da007_1_", "da007_3_", "da007_7_", "da007_8_"]),
    "2020 prior disease": ("CHARLS 第五波（2020）/Health_Status_and_Functioning.dta", ["ID", "zdisease_1_", "zdisease_3_", "zdisease_7_", "zdisease_8_"]),
    "2020 new disease": ("CHARLS 第五波（2020）/Health_Status_and_Functioning.dta", ["ID", "da003_1_", "da003_3_", "da003_7_", "da003_8_"]),
    "2020 disease comparison": ("CHARLS 第五波（2020）/Health_Status_and_Functioning.dta", ["ID", "da002_1_", "da002_3_", "da002_7_", "da002_8_"]),
}

for title, (rel, columns) in specs.items():
    df = pd.read_stata(DATA / rel, columns=columns, convert_categoricals=True)
    print(f"\n## {title}: rows={len(df):,}; unique_ID={df['ID'].nunique():,}")
    for col in columns[1:]:
        print(f"\n{col}")
        if "blood" in title and col not in {"qc1_va003", "bl_fasting"}:
            numeric = pd.to_numeric(df[col], errors="coerce")
            print(numeric.describe().to_string())
            print(f"missing={numeric.isna().sum():,}; nonpositive={(numeric <= 0).sum():,}")
        else:
            print(df[col].value_counts(dropna=False).to_string())
    if "blood" in title:
        for col in columns[2:]:
            print(f"{col}: nonmissing={df[col].notna().sum():,}; positive={(pd.to_numeric(df[col], errors='coerce') > 0).sum():,}")
