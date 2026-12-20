from pathlib import Path
import shutil
import json
import re
import hashlib

root = Path(__file__).resolve().parents[2]
release = root / "github_release" / "Two-Measurement-TyG-CMM"
if release.exists():
    shutil.rmtree(release)
release.mkdir(parents=True)

# Python analysis code: copy source only, never local interpreters or package dependencies.
for path in (root / "code").glob("*.py"):
    target = release / "code" / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)

# R analysis and presentation code.
for relative in ["code/v3/01_draw_figures_v3.R", "code/v5/01_beautify_fig1.R"]:
    source = root / relative
    target = release / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)

# Auditable editorial corrections and verification scripts, with portable project-root paths.
for source in (root / "code/v5").glob("*.py"):
    text = source.read_text(encoding="utf-8")
    text = text.replace('root = Path(r"D:\\KimiData\\kimi\\tasks\\2026-12-19\\09-02-48-2fc01205\\1219")',
                        'root = Path(__file__).resolve().parents[2]')
    target = release / "code/v5" / source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")

# Public aggregate outputs only.
for path in (root / "output/tables").glob("*.csv"):
    target = release / "output/tables" / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)
for path in (root / "output/logs").glob("*.json"):
    target = release / "output/logs" / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)
for folder in ["output_v3/figures", "output_v5/figures"]:
    for path in (root / folder).glob("*.png"):
        target = release / folder / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)

# Review evidence without any row-level data or prediction caches.
for name in ["reference_verification.json", "full_consistency_audit.json", "reviewer1_changes.json", "reviewer2_changes.json", "reviewer3_changes.json"]:
    source = root / "delivery_v5" / name
    if source.exists():
        target = release / "audit" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

(release / ".gitignore").write_text("""# Raw or derived participant-level data are intentionally excluded
output/derived/
data/
raw_data/
*.npz
*.npy
*.parquet
*.rds
*.RData
*.sav
*.dta
*.sas7bdat
*.xpt
*.sqlite
*.db

# Local tools, dependencies and office files
tools/
node_modules/
__pycache__/
*.pyc
.venv/
.Rhistory
.RData
.DS_Store
~$*
""", encoding="utf-8")
(release / "requirements.txt").write_text("""numpy
pandas
scipy
scikit-learn
matplotlib
statsmodels
patsy
openpyxl
pyarrow
lxml
Pillow
""", encoding="utf-8")
(release / "README.md").write_text("""# Two-Measurement TyG and Cardiometabolic Multimorbidity

Public analysis code and aggregate results for the manuscript **“Two-Measurement Triglyceride–Glucose Index and Enriched Clinical Prediction of Cardiometabolic Multimorbidity: Evidence From CHARLS and NHANES.”**

## Repository contents

- `code/`: Python cohort construction, harmonization, association, multistate, competing-risk, prediction, transport and validation analyses.
- `code/v3/01_draw_figures_v3.R`: base-R drawing of the 12 manuscript figures from finalized aggregate tables.
- `code/v5/01_beautify_fig1.R`: revised technical-route figure.
- `code/v5/`: reference verification, three-pass manuscript correction and consistency-audit scripts.
- `output/tables/`: aggregate analysis tables used by the manuscript and R figures.
- `output/logs/`: analysis validation summaries.
- `output_v3/figures/` and `output_v5/figures/`: publication figures.
- `audit/`: reference verification, reviewer-change logs and full-consistency checks.

## Data protection

CHARLS and NHANES participant-level records are **not included**. Derived participant-level files, row-level predictions, prediction caches, local software and third-party dependencies are excluded. The repository contains analysis source code and non-identifying aggregate outputs only. Original CHARLS and NHANES data must be obtained through their official access procedures.

## Reproducibility

The Python analysis scripts use the repository root as the project root. Install the packages listed in `requirements.txt` in an isolated environment. Run the analysis stages in numerical order after placing authorized source data in the expected local input structure. R scripts accept the project root as a command-line argument and use base R.

The primary strict-cohort comparison uses frozen ridge logistic regression with `C=1`, 20 repeats of 10-fold individual cross-validation and 20 repeats of five-fold community-group cross-validation. Training-fold imputation, paired model contrasts and community bootstrap intervals are used to reduce leakage and support like-for-like comparison.

## Reporting note

The manuscript distinguishes cross-sectional prevalence from longitudinal incidence, discrete-wave odds ratios from survival hazard ratios, repeat variability from bootstrap confidence intervals, and cross-sectional transport from independent longitudinal external validation. Post hoc candidate estimates do not include candidate-selection uncertainty.
""", encoding="utf-8")

# Secret and participant-data guard: inspect only text source/configuration files.
secret_patterns = {
    "github_token": re.compile(r"\b(?:ghp|github_pat|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{20,}"),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "generic_api_assignment": re.compile(r"(?i)(?:api_key|access_token|secret_key)\s*=\s*['\"][^'\"]{12,}"),
}
hits = []
for path in release.rglob("*"):
    if not path.is_file() or path.suffix.lower() not in {".py", ".R", ".json", ".md", ".txt", ".gitignore"}:
        continue
    text = path.read_text(encoding="utf-8", errors="ignore")
    for name, pattern in secret_patterns.items():
        if pattern.search(text):
            hits.append({"file": str(path.relative_to(release)), "type": name})
files = [p for p in release.rglob("*") if p.is_file()]
manifest = [{"path": str(p.relative_to(release)).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]
(release / "release_manifest.json").write_text(json.dumps({"file_count": len(files), "total_bytes": sum(p.stat().st_size for p in files), "secret_scan_hits": hits, "files": manifest}, indent=2), encoding="utf-8")
print(json.dumps({"release": str(release), "file_count": len(files), "total_bytes": sum(p.stat().st_size for p in files), "secret_scan_hits": hits}, ensure_ascii=False, indent=2))
if hits:
    raise SystemExit("Sensitive-pattern scan failed")
