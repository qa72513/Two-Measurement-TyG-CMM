"""Audit CHARLS covariate codes before constructing analysis populations."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "生信20261219" / "CHARLS"
files = {
    "2015_health": "CHARLS 第三波（2015）/Health_Status_and_Functioning.dta",
    "2015_demographic": "CHARLS 第三波（2015）/Demographic_Background.dta",
    "2015_biomarker": "CHARLS 第三波（2015）/Biomarker.dta",
    "2011_health": "CHARLS 第一波（2011）/health_status_and_functioning.dta",
    "2011_demographic": "CHARLS 第一波（2011）/demographic_background.dta",
    "2011_psu": "CHARLS 第一波（2011）/psu.dta",
    "2011_community": "CHARLS 第一波（2011）/community.dta",
}
variables = {
    "2015_health": ["ID", "communityID", "da023", "da049", "da050", "da059", "da061", "da061_w3", "da067", "da069", "db010", "db011", "db012", "db013", "db014", "db015", "db016", "db017", "db018", "db019", "db020", "db035", "dc001s1", "dc001s2", "dc001s3", "dc002", "dc003", "dc019", "dc020", "dc021", "dc022", "dc023", "dc025", "dc009", "dc010", "dc011", "dc012", "dc013", "dc014", "dc015", "dc016", "dc017", "dc018"],
    "2015_demographic": ["ID", "communityID", "ba000_w2_3", "ba002_1", "bb001_w3_2", "bc002_w3_1", "be001"],
    "2015_biomarker": ["ID", "communityID", "qa003", "qa004", "qa005", "qa007", "qa008", "qa009", "qa011", "qa012", "qa013", "qc003", "qc004", "qc005", "qc006", "qi002", "ql002", "qm002"],
    "2011_health": ["ID", "communityID", "da023", "da049", "da050", "da059", "da061", "da067", "da069", "db010", "db011", "db012", "db013", "db014", "db015", "db016", "db017", "db018", "db019", "db020", "db035", "dc001s1", "dc001s2", "dc001s3", "dc002", "dc003", "dc019", "dc020", "dc021", "dc022", "dc023", "dc025", "dc009", "dc010", "dc011", "dc012", "dc013", "dc014", "dc015", "dc016", "dc017", "dc018"],
    "2011_demographic": ["ID", "communityID", "ba004", "ba002_1", "rgender", "bd001", "be001", "bb002", "bc001"],
    "2011_psu": None,
    "2011_community": None,
}
out = ROOT / "output" / "logs" / "charls_covariate_code_audit.txt"
with out.open("w", encoding="utf-8") as handle:
    for name, relative in files.items():
        reader = pd.io.stata.StataReader(DATA / relative)
        labels = reader.variable_labels()
        handle.write(f"\n## {name}: {relative}\n")
        if variables[name] is None:
            handle.write("Variable labels:\n")
            for col, label in labels.items():
                handle.write(f"{col}: {label}\n")
            columns = list(labels)
        else:
            available = [c for c in variables[name] if c in labels]
            missing = [c for c in variables[name] if c not in labels]
            handle.write(f"Missing requested columns: {missing}\n")
            columns = available
        df = pd.read_stata(DATA / relative, columns=columns, convert_categoricals=False)
        for col in columns:
            if col in {"ID", "communityID", "householdID"}:
                continue
            counts = df[col].value_counts(dropna=False).sort_index()
            handle.write(f"\n{col} | {labels.get(col, '')}\n")
            if len(counts) <= 40:
                handle.write(counts.to_string() + "\n")
            else:
                numeric = pd.to_numeric(df[col], errors="coerce")
                handle.write(numeric.describe().to_string() + "\n")
                handle.write(f"missing={df[col].isna().sum()}; unique={df[col].nunique(dropna=True)}\n")
        if "communityID" in df:
            community = df["communityID"].astype("string").str.strip()
            handle.write("\nCommunity ID examples and leading-two-code frequencies:\n")
            handle.write(str(community.dropna().head(5).tolist()) + "\n")
            handle.write(community.str[:2].value_counts(dropna=False).sort_index().to_string() + "\n")
print(out)
