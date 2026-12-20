"""Diagnose NHANES disease-definition discrepancies against the V5 outline."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "output" / "derived" / "nhanes_five_cycle_tyg_cmm.csv", low_memory=False)


def yes_no(s, no_values=(2,)):
    s = pd.to_numeric(s, errors="coerce")
    return pd.Series(np.select([s == 1, s.isin(no_values)], [1.0, 0.0], default=np.nan), index=s.index)


def cmm_status(frame, diseases):
    known = frame[diseases].sum(axis=1, min_count=0)
    missing = frame[diseases].isna().sum(axis=1)
    return pd.Series(np.where(known >= 2, 1.0, np.where(known + missing < 2, 0.0, np.nan)), index=frame.index)


heart = {
    "CHD_only_MCQ160C": df["coronary_heart_disease"],
    "CHD_or_angina": ((df["MCQ160C"] == 1) | (df["MCQ160D"] == 1)).astype(float),
    "CHD_or_MI": ((df["MCQ160C"] == 1) | (df["MCQ160E"] == 1)).astype(float),
    "CHD_angina_or_MI": ((df[["MCQ160C", "MCQ160D", "MCQ160E"]] == 1).any(axis=1)).astype(float),
    "Any_heart_B_to_E": ((df[["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E"]] == 1).any(axis=1)).astype(float),
}
# An explicit No in every component is required for a component-composite No.
for name, cols in {
    "CHD_or_angina": ["MCQ160C", "MCQ160D"],
    "CHD_or_MI": ["MCQ160C", "MCQ160E"],
    "CHD_angina_or_MI": ["MCQ160C", "MCQ160D", "MCQ160E"],
    "Any_heart_B_to_E": ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E"],
}.items():
    yes = (df[cols] == 1).any(axis=1)
    no = (df[cols] == 2).all(axis=1)
    heart[name] = pd.Series(np.select([yes, no], [1.0, 0.0], default=np.nan), index=df.index)

hypertension_measured = df["hypertension"].copy()
measured_yes = (df["sbp"] >= 140) | (df["dbp"] >= 90)
hypertension_measured = hypertension_measured.mask(measured_yes, 1.0)
diabetes_laboratory = df["diabetes"].copy()
diabetes_laboratory = diabetes_laboratory.mask((df["fpg_mg_dl"] >= 126) | (df["hba1c"] >= 6.5), 1.0)

rows = []
for heart_name, heart_value in heart.items():
    for htn_name, htn in {"self_report": df["hypertension"], "plus_measured_BP": hypertension_measured}.items():
        for dm_name, dm in {"self_report": df["diabetes"], "plus_laboratory": diabetes_laboratory}.items():
            z = pd.DataFrame({
                "diabetes": dm,
                "hypertension": htn,
                "heart": heart_value,
                "stroke": df["stroke"],
            })
            cmm = cmm_status(z, list(z.columns))
            rows.append({
                "heart_definition": heart_name,
                "hypertension_definition": htn_name,
                "diabetes_definition": dm_name,
                "cmm_evaluable_n": int(cmm.notna().sum()),
                "cmm_n": int((cmm == 1).sum()),
                "cmm_percent": float((cmm == 1).mean() * 100),
            })
result = pd.DataFrame(rows)
result.to_csv(ROOT / "output" / "logs" / "nhanes_definition_diagnostics.csv", index=False, encoding="utf-8-sig")
print("Primary disease counts:")
print(df[["diabetes", "hypertension", "coronary_heart_disease", "stroke"]].sum().to_string())
print("\nDefinition scenarios:")
print(result.to_string(index=False))
print("\nComplete four primary disease fields:", int(df[["diabetes", "hypertension", "coronary_heart_disease", "stroke"]].notna().all(axis=1).sum()))
