# Two-Measurement TyG and Cardiometabolic Multimorbidity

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
