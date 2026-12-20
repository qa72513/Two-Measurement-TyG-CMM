"""Build an English manuscript exclusively from completed formal result files.

No numerical result is copied from OUTLINE V5. The script refuses to build the
final manuscript until every required prediction and sensitivity run is complete.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
TABLES, LOGS, DOCS = OUT / "tables", OUT / "logs", ROOT / "docs"
DELIVERY = ROOT / "delivery"
DELIVERY.mkdir(exist_ok=True)


def read_json(name):
    with open(LOGS / name, encoding="utf-8") as f:
        return json.load(f)


def require_complete():
    prediction_files = [
        "charls_baseline2015_simple_prediction_validation.json",
        "charls_baseline2015_enriched_prediction_validation.json",
        "charls_baseline2020_enriched_prediction_validation.json",
        "charls_primary_prediction_validation.json", "charls_community_prediction_validation.json",
    ]
    ipcw_files = [
        "charls_baseline2015_simple_ipcw_validation.json",
        "charls_baseline2015_enriched_ipcw_validation.json",
        "charls_baseline2020_enriched_ipcw_validation.json",
        "charls_primary_ipcw_validation.json", "charls_community_ipcw_validation.json",
    ]
    required = prediction_files + ipcw_files + [
        "charls_ridge_sensitivity_validation.json", "final_prediction_outputs_validation.json",
    ]
    missing = [name for name in required if not (LOGS / name).exists()]
    if missing:
        raise RuntimeError("Final manuscript is not ready: " + ", ".join(missing))
    for name in prediction_files:
        value = read_json(name)
        assert value["repeats"] == 20 and value["folds"] in (5, 10) and value.get("imputations", value.get("imputations_per_fold")) == 10, name
        assert value["all_oof_finite"] and value.get("all_missingness_resolved", True), name
        assert value.get("total_nonconverged_fits", value.get("nonconverged_fits")) == 0, name
    for name in ipcw_files:
        value = read_json(name)
        assert value["source_repeats"] == 20 and value["bootstrap"] == 1000, name
    ridge = read_json("charls_ridge_sensitivity_validation.json")
    assert ridge["cv_repeats"] == 5 and ridge["cv_folds"] == 5 and ridge["imputations_per_fold"] == 5
    assert ridge["edf_imputations"] == 10 and ridge["all_oof_finite"] and ridge["all_missingness_resolved"]
    assert ridge["cv_nonconverged"] == 0 and ridge["edf_nonconverged"] == 0
    final = read_json("final_prediction_outputs_validation.json")
    assert all(final[key] for key in ["enriched2015_complete", "enriched2020_complete", "primary_complete", "community_complete", "ridge_complete"])
    assert final["dca_bootstrap"] == 1000


def row(path, **filters):
    d = pd.read_csv(TABLES / path)
    for key, value in filters.items():
        d = d.loc[d[key] == value]
    if len(d) != 1:
        raise ValueError(f"Expected one row in {path} for {filters}; found {len(d)}")
    return d.iloc[0]


def num(x, digits=3):
    return f"{float(x):.{digits}f}"


def ci(r, estimate="or", low="ci_low", high="ci_high", digits=3):
    return f"{num(r[estimate], digits)} ({num(r[low], digits)}–{num(r[high], digits)})"


def ptext(p):
    return "<0.001" if float(p) < 0.001 else f"={float(p):.3f}"


def perf(tag, model, metric="auc", column="repeat_mean"):
    r = row(f"charls_{tag}_performance_summary.csv", model=model, metric=metric)
    return float(r[column])


def boot(tag, comparison, metric="delta_auc", file=None):
    path = file or f"charls_{tag}_community_bootstrap_summary.csv"
    return row(path, comparison=comparison, metric=metric)


def boot_text(r, digits=4):
    return f"{num(r['estimate'], digits)} (95% CI {num(r['ci_low'], digits)} to {num(r['ci_high'], digits)})"


def uncertainty_text(r, positive=True):
    crosses = float(r["ci_low"]) <= 0 <= float(r["ci_high"])
    if crosses:
        return "the interval included zero"
    return "the interval excluded zero in a favorable direction" if (float(r["estimate"]) > 0) == positive else "the interval excluded zero in an unfavorable direction"


def make_sensitivity_table():
    n = pd.read_csv(TABLES / "nhanes_sensitivity_summary.csv")
    n.insert(0, "dataset", "NHANES")
    c = pd.read_csv(TABLES / "charls_additional_sensitivity_summary.csv")
    c.insert(0, "dataset", "CHARLS")
    u = pd.read_csv(TABLES / "charls_upper_time_sensitivity_summary.csv")
    u.insert(0, "dataset", "CHARLS upper-time")
    pd.concat([n, c, u], ignore_index=True).to_csv(TABLES / "Table7_association_sensitivity.csv", index=False, encoding="utf-8-sig")


def build():
    require_complete()
    make_sensitivity_table()
    nh = read_json("nhanes_cohort_validation.json")
    nh_survey = read_json("nhanes_survey_analysis_validation.json")
    strict = read_json("charls_primary_prediction_validation.json")
    community = read_json("charls_community_prediction_validation.json")
    mixed = read_json("charls_mixed_simple_prediction_validation.json")
    base15 = read_json("charls_baseline2015_simple_prediction_validation.json")
    base20 = read_json("charls_baseline2020_simple_prediction_validation.json")
    enrich15 = read_json("charls_baseline2015_enriched_prediction_validation.json")
    enrich20 = read_json("charls_baseline2020_enriched_prediction_validation.json")
    ridge = read_json("charls_ridge_sensitivity_validation.json")

    nh_mice = row("nhanes_mice20_primary_summary.csv")
    nh_q4 = row("nhanes_primary_associations.csv", model="M2_TyG_weighted_quartiles", term="tyg_quartile_Q4")
    nh_ord = row("nhanes_ordinal_disease_count.csv", term="tyg_z")
    nh_m2 = row("nhanes_primary_associations.csv", model="M2_social_lifestyle_primary", term="tyg_z")
    charls_mean = row("charls_association_summary.csv", population="mixed_landmark_2015_2020",
                      model="M3_plus_lifestyle_anthropometry", exposure="TyG_mean_per_SD")
    charls_current = row("charls_association_summary.csv", population="mixed_landmark_2015_2020",
                         model="M3_plus_lifestyle_anthropometry", exposure="TyG_2015_per_SD")
    charls_remote = row("charls_association_summary.csv", population="mixed_landmark_2015_2020",
                        model="M3_plus_lifestyle_anthropometry", exposure="TyG_2011_per_SD")
    charls_change = row("charls_association_summary.csv", population="mixed_landmark_2015_2020",
                        model="M3_plus_lifestyle_anthropometry", exposure="TyG_change_per_SD_adjusted_for_2011", term="z_tyg_change")
    charls_rcs = row("charls_rcs_nonlinearity.csv", population="mixed_landmark_2015_2020",
                     model="M3_plus_lifestyle_anthropometry", exposure="TyG_mean_RCS_3knots")
    traj_dec = row("charls_association_summary.csv", population="mixed_landmark_2015_2020",
                   model="M3_plus_lifestyle_anthropometry", exposure="TyG_joint_trajectory", term="trajectory_code_1")
    traj_inc = row("charls_association_summary.csv", population="mixed_landmark_2015_2020",
                   model="M3_plus_lifestyle_anthropometry", exposure="TyG_joint_trajectory", term="trajectory_code_2")
    traj_high = row("charls_association_summary.csv", population="mixed_landmark_2015_2020",
                    model="M3_plus_lifestyle_anthropometry", exposure="TyG_joint_trajectory", term="trajectory_code_3")
    strict_cox = row("charls_competing_risk_summary.csv", population="strict", model="M3", exposure="cause_cmm_tyg_mean")
    strict_fg = row("charls_competing_risk_summary.csv", population="strict", model="M3", exposure="finegray_tyg_mean")
    strict_death = row("charls_competing_risk_summary.csv", population="strict", model="M3", exposure="cause_death_tyg_mean")
    transitions = pd.read_csv(TABLES / "charls_multistate_tyg_summary.csv")
    transitions = transitions.loc[transitions["model"] == "M3_plus_lifestyle_anthropometry"].set_index("exposure")
    occupancy = pd.read_csv(TABLES / "charls_predicted_state_occupancy_summary.csv")
    occ20 = occupancy.loc[(occupancy["year"] == 2020) & (occupancy["state"] == "CMM")].set_index("tyg_quartile")

    overall = boot("primary", "enriched_minus_core")
    mean_resid = boot("primary", "mean_residual")
    traj_resid = boot("primary", "trajectory_residual")
    current_remote = boot("primary", "current_minus_remote")
    traj_nri = boot("primary", "trajectory_residual", "continuous_nri")
    posthoc = boot("primary", "posthoc_minus_frozen")
    logtg = boot("primary", "logtg_mean_residual")
    mean_components = boot("primary", "mean_components_residual")
    two_logtg = boot("primary", "two_logtg_residual")
    four_components = boot("primary", "four_components_residual")
    primary_auc = {m: perf("primary", m) for m in ["core_fpg", "enriched_fpg", "enriched_fpg_tyg_mean", "enriched_fpg_tyg_2011", "enriched_fpg_tyg_2015", "enriched_fpg_trajectory"]}
    primary_ipcw = {m: row("charls_primary_ipcw_bootstrap_summary.csv", horizon_years=5.0, comparison=m,
                           metric="ipcw_auc", kind="model_performance")
                    for m in ["core_fpg", "enriched_fpg", "enriched_fpg_tyg_mean"]}
    primary_ipcw_mean = primary_ipcw["enriched_fpg_tyg_mean"]
    primary_ipcw_residual = row("charls_primary_ipcw_bootstrap_summary.csv", horizon_years=5.0,
                                comparison="mean_residual", metric="delta_ipcw_auc", kind="paired_increment")
    community_ipcw_mean = row("charls_community_ipcw_bootstrap_summary.csv", horizon_years=5.0,
                              comparison="enriched_fpg_tyg_mean", metric="ipcw_auc", kind="model_performance")
    community_auc = {m: perf("community", m) for m in primary_auc}
    recal = pd.read_csv(TABLES / "charls_primary_recalibration.csv")
    recal_mean = recal.loc[recal["model"] == "enriched_fpg_tyg_mean"].set_index("stage")
    dca = pd.read_csv(TABLES / "Table9_strict_primary_dca_bootstrap.csv")
    dca_mean = dca.loc[dca["comparison"] == "mean_residual"]
    positive_dca = dca_mean.loc[dca_mean["ci_low"] > 0, "threshold"]
    negative_dca = dca_mean.loc[dca_mean["ci_high"] < 0, "threshold"]
    ridge_auc = pd.read_csv(TABLES / "charls_ridge_sensitivity_performance.csv")
    ridge_auc = ridge_auc.loc[ridge_auc["metric"] == "auc"]
    ridge_edf = pd.read_csv(TABLES / "charls_ridge_sensitivity_effective_df_summary.csv")
    ridge_main = ridge_edf.loc[(ridge_edf["C"] == 1) & (ridge_edf["model"] == "enriched_fpg_tyg_mean")].iloc[0]

    temporal = pd.read_csv(TABLES / "charls_temporal_transport_performance.csv")
    temporal_tyg = temporal.loc[(temporal["application"] == "CHARLS_2015_to_2020_frozen") & temporal["model"].isin(["remote_tyg", "current_tyg", "mean_tyg"])].set_index("model")
    temporal_delta = row("charls_temporal_transport_increments.csv", comparison="current_minus_remote_tyg", metric="delta_auc")
    external = pd.read_csv(TABLES / "charls_to_nhanes_transport_performance.csv")
    external = external.loc[external["dataset"] == "NHANES_frozen_weighted"].set_index("model")
    external_clinical_delta = row("charls_to_nhanes_transport_increments.csv", comparison="clinical_tyg_minus_fpg", metric="delta_auc")
    external_base_delta = row("charls_to_nhanes_transport_increments.csv", comparison="base_tyg_minus_fpg", metric="delta_auc")

    abstract_results = (
        f"NHANES included {nh['analysis_n']:,} participants ({nh['cmm_n']:,} with CMM). Across 20 imputations, the survey-weighted OR per SD TyG was {ci(nh_mice)}. "
        f"In CHARLS mixed landmark analyses ({mixed['n']:,} participants; {mixed['events']} events), fully adjusted ORs per SD were {ci(charls_remote)} for 2011 TyG, {ci(charls_current)} for 2015 TyG, and {ci(charls_mean)} for their mean. "
        f"In the strict disease-free prediction cohort ({strict['n']:,} participants; {strict['events']} events), mean repeated-CV AUCs were {num(primary_auc['core_fpg'],4)} for core clinical variables plus FPG, {num(primary_auc['enriched_fpg'],4)} for the enriched clinical model, and {num(primary_auc['enriched_fpg_tyg_mean'],4)} after adding two-measurement mean TyG. "
        f"The community-bootstrap ΔAUC was {boot_text(overall)} for enrichment versus core and {boot_text(mean_resid)} for the mean-TyG residual; {uncertainty_text(mean_resid)}. "
        f"The corresponding 5-year IPCW cumulative/dynamic AUC for the mean-TyG model was {boot_text(primary_ipcw_mean, 4)}. "
        f"NHANES transport was cross-sectional: AUCs were {num(external.loc['clinical_fpg','auc'],4)} for clinical+FPG and {num(external.loc['clinical_tyg','auc'],4)} for clinical+TyG."
    )

    manuscript = f"""# Two-Measurement Triglyceride–Glucose Index and Enriched Clinical Prediction of Cardiometabolic Multimorbidity: Evidence From CHARLS and NHANES

**Running title:** Two-measurement TyG and cardiometabolic multimorbidity  
**Article type:** Original Research  
**Authors and affiliations:** Not provided in the source materials available for this analysis.

## Abstract

### Background
The triglyceride–glucose (TyG) index is a low-cost surrogate of insulin resistance, but the value of using two TyG measurements jointly for cardiometabolic multimorbidity (CMM), beyond fasting plasma glucose (FPG) and a mature clinical model, remains uncertain. We evaluated cross-sectional dose–response, longitudinal state transitions, and incremental prediction without treating association as evidence of predictive utility.

### Methods
We analysed five NHANES cycles (2005–2010 and 2015–2018) and CHARLS waves from 2011 to 2020. CMM was operationalised as at least two of diabetes, hypertension, coronary heart disease/heart problems, and stroke. NHANES analyses used fasting-subsample survey weights, strata, and primary sampling units. CHARLS used the 2011 and 2015 fasting TyG measurements only. Associations were evaluated using survey logistic/ordinal models, multiply imputed landmark models, discrete-wave multistate models, cause-specific Cox models, and Fine–Gray models. The strict primary prediction cohort was free of all four diseases at both TyG measurements. Frozen ridge logistic models were evaluated using 20 repeats of 10-fold cross-validation, 10 training-fold imputations per fold, community-group validation, and 1,000 community bootstrap replicates. Ordinary wave-specific AUCs were distinguished from IPCW cumulative/dynamic metrics. NHANES was used only for cross-sectional transport.

### Results
{abstract_results}

### Conclusions
TyG was consistently associated with CMM prevalence, incidence, and transitions toward multimorbidity. In the strict two-measurement cohort, however, overall clinical enrichment and the small residual TyG signal were distinct quantities. The mean-TyG residual was {('uncertain at the community-bootstrap level' if float(mean_resid['ci_low']) <= 0 <= float(mean_resid['ci_high']) else 'supported by the community-bootstrap interval')}, and no recent-value advantage was assumed. Independent longitudinal validation in a third cohort remains necessary.

**Keywords:** triglyceride–glucose index; cardiometabolic multimorbidity; repeated measurements; multistate model; prediction; CHARLS; NHANES

## 1. Introduction

Cardiometabolic multimorbidity is clinically important because cardiometabolic diseases accumulate over time and interact with functional decline and mortality. The Emerging Risk Factors Collaboration showed substantial mortality gradients across combinations of diabetes, stroke, and myocardial infarction [1]. Prediction before the first multimorbid state therefore addresses a different question from modelling prognosis after established disease.

TyG is calculated from fasting triglycerides and FPG and provides an accessible surrogate of insulin resistance without insulin assays [2]. Prior work has already linked TyG-related indices and trajectories to CMM and mortality [3,4]. Accordingly, this study does not claim to be the first to identify a TyG–CMM association. Its focus is the less settled distinction between epidemiological association and incremental prediction.

Three problems motivate the analysis. First, a remote and a recent TyG value may convey different information, but their relative value must be tested rather than assumed. Second, a binary CMM endpoint combines transitions from zero disease, single disease, and death; multistate analyses can expose these components. Third, adding TyG to age and sex is not equivalent to adding it to FPG, C-reactive protein (CRP), and an enriched clinical model. Discrimination, calibration, reclassification, and net benefit must be evaluated with leakage-resistant validation.

We therefore combined cross-sectional NHANES analyses with longitudinal CHARLS analyses. The primary question was whether the mean of two TyG measurements adds predictive information to an enriched clinical model in participants free of all four component diseases at both measurements. Secondary questions concerned disease-state transitions, alternative two-measurement summaries, TyG components, temporal updating, and cross-sectional transport to NHANES.

## 2. Methods

### 2.1 Data sources and reporting
CHARLS is a nationally representative longitudinal study of Chinese adults aged 45 years and older [5]. We used the 2011, 2013, 2015, 2018, and 2020 waves. NHANES cycles were 2005–2006, 2007–2008, 2009–2010, 2015–2016, and 2017–2018; eligible participants were aged at least 20 years, non-pregnant, fasting for at least 8 hours, and had positive fasting glucose and triglyceride measurements. Fasting-subsample weights were combined across cycles using the smallest relevant subsample weight, with strata and PSU retained [6]. Reporting was guided by STROBE, RECORD, and TRIPOD+AI [7–9].

The analysis protocol was fixed before formal model execution. OUTLINE V5 numerical targets were not used to tune inclusion rules or populate results. The baseline, mixed landmark, and strict disease-free landmark cohorts are nested and are not described as independent cohorts.

### 2.2 Exposure
TyG was calculated as ln[fasting triglycerides (mg/dL) × FPG (mg/dL)/2]. Only the 2011 and 2015 CHARLS blood collections contributed TyG. The primary two-measurement representation was their arithmetic mean. Secondary representations were the 2011 value, 2015 value, 2015−2011 change adjusted for the 2011 value, and four joint trajectory groups defined using wave-specific medians: stable low, decreasing, increasing, and stable high. Log-triglyceride, FPG, and their two-measurement summaries were examined separately to distinguish composite-index information from its components.

### 2.3 Outcomes and follow-up
CMM was defined as at least two of diabetes, hypertension, coronary heart disease/heart problems, and stroke. CHARLS disease status combined prior diagnoses and incident reports, including history-revision fields. The broader CHARLS heart-problem item is not identical to the NHANES coronary-heart-disease item; this measurement difference was retained as an explicit transport limitation.

The primary endpoint was first CMM after the 2015 landmark through 2020. Non-events in binary prediction required a valid 2020 assessment. For multistate and survival analyses, states were zero disease, one disease, CMM, and death. Event times were approximated by the midpoint between the last known CMM-free wave and the first wave with CMM or death; the upper interval boundary was examined in sensitivity analyses. These are interval approximations, not exact event dates.

### 2.4 Covariates
The core clinical model included age, sex, education, marital status, urban/rural residence, region, smoking, alcohol use, body mass index, waist circumference, cancer, liver disease, and FPG. The enriched model added HbA1c, HDL-C, LDL-C, CKD-EPI 2021 estimated GFR [10], log blood urea nitrogen, uric acid, log CRP, log white blood cell count, log platelet count, haemoglobin, systolic and diastolic blood pressure, pulse, grip strength, cognition, ADL, IADL, depressive symptoms, sleep, and falls. Implausible physiological values were set to missing before imputation rather than used as additional exclusions.

### 2.5 Association and multistate analyses
NHANES cross-sectional associations were estimated using survey-weighted logistic regression for CMM and ordinal regression for disease count, with continuous TyG, quartiles, and three-knot restricted cubic splines. Twenty multiple imputations were used for the primary NHANES pooled analysis.

CHARLS landmark associations used 20 imputations and community-cluster robust variance with Rubin pooling. Discrete-wave transition models estimated transition-specific odds ratios for 0→1, 0→CMM, 0→death, 1→CMM, 1→death, and CMM→death. These are odds ratios within observed wave-specific risk sets, not continuous-time hazard ratios. Cause-specific Cox and Fine–Gray models used midpoint interval-approximated times [11]. Model-predicted state occupancy was obtained from consistent multinomial transition models using g-computation; 100 community bootstrap replicates summarised frozen-model standardised occupancy variability.

### 2.6 Prediction and internal validation
The frozen primary estimator was ridge logistic regression (C=1). The primary comparison was core clinical variables+FPG versus enriched clinical variables+FPG and the same enriched model plus two-measurement mean TyG. Individual-level validation used 20 repeats of stratified 10-fold cross-validation. Community transport used 20 repeats of shuffled stratified five-fold community-group cross-validation. Every fold used the same splits across candidate models and 10 imputations fitted within the training fold only; test observations were transformed but never used to fit imputation or regression parameters.

We report ordinary ROC AUC, Brier score, calibration intercept and slope, observed/expected ratio, continuous NRI, IDI, and decision-curve net benefit [12,13]. Repeated-CV percentile ranges are not confidence intervals. Paired 95% intervals were obtained from 1,000 community cluster bootstrap replicates of the 20-repeat mean out-of-fold predictions. Five-fold community cross-fitted logistic recalibration was reported separately; it changes probability scale but not AUC.

IPCW cumulative/dynamic AUC and Brier were additionally calculated using left-continuous Kaplan–Meier censoring weights re-estimated within each bootstrap replicate [12]. The binary evaluable sets excluded early deaths and losses. Consequently, where no earlier censoring remained, IPCW estimates could coincide with mean-OOF binary estimates and were not interpreted as an additional independent validation. Clinical-block ablation and a post hoc no-renal candidate were exploratory; the latter did not replace the frozen model. A reduced 5×5-fold sensitivity analysis examined six ridge penalties and effective degrees of freedom without changing the primary analysis.

### 2.7 Temporal and cross-sectional transport
Temporal transport fitted 2011 models and applied them to the later 2015 landmark with remote, current, and mean exposure substitutions. Cross-sectional transport froze CHARLS 2011 models and applied them without refitting to NHANES participants with shared features. Survey-weighted performance and stratified-PSU bootstrap increments were estimated. Neither analysis constitutes independent longitudinal external validation.

### 2.8 Ethics and software
Both sources are public de-identified studies with original institutional ethical approval and participant consent; no new participant contact or intervention occurred. Analyses used Python with NumPy, pandas, SciPy, scikit-learn, and Matplotlib. Random seeds, package versions, convergence logs, missingness audits, and row-level out-of-fold predictions were archived.

## 3. Results

### 3.1 Participants
The NHANES analytic sample comprised {nh['analysis_n']:,} participants, including {nh['cmm_n']:,} with CMM. The CHARLS mixed binary-outcome set included {mixed['n']:,} participants and {mixed['events']} incident CMM cases. The strict binary prediction set included {strict['n']:,} participants and {strict['events']} cases across {strict['communities']} communities; its competing-risk risk set contained {int(strict_cox['n']):,} participants, {int(strict_cox['events'])} CMM events, and {int(strict_death['events'])} deaths. The 2011 supporting sets included {base15['n']:,} participants/{base15['events']} events through 2015 and {base20['n']:,}/{base20['events']} through 2020. These realised counts replace the non-reproduced V5 targets.

### 3.2 NHANES cross-sectional dose–response
In the complete-case social/lifestyle-adjusted model ({int(nh_m2['n']):,} participants; {int(nh_m2['events'])} CMM cases), the OR per SD TyG was {ci(nh_m2)}. The Q4-versus-Q1 OR was {ci(nh_q4)}. The ordinal OR per SD TyG for higher disease count was {ci(nh_ord)}. The restricted cubic spline showed evidence of nonlinearity (P{ptext(nh_survey['rcs_nonlinear_p'])}). Across 20 imputations using all {nh['analysis_n']:,} participants, the pooled continuous-TyG OR was {ci(nh_mice)}. Cycle/definition/weighting sensitivity analyses are presented in Table 7 and Figure 1. These cross-sectional associations do not establish incident risk, causality, or predictive increment.

### 3.3 CHARLS landmark associations and trajectories
In the mixed landmark, fully adjusted ORs per SD were {ci(charls_remote)} for 2011 TyG, {ci(charls_current)} for 2015 TyG, {ci(charls_mean)} for two-measurement mean TyG, and {ci(charls_change)} for adjusted change. Relative to stable low, decreasing, increasing, and stable-high trajectory ORs were {ci(traj_dec)}, {ci(traj_inc)}, and {ci(traj_high)}, respectively. The fully adjusted mean-TyG spline did not show evidence of nonlinearity (P{ptext(charls_rcs['p_nonlinear'])}). Thus the recent-value association was stronger in this mixed population, but this finding was not automatically transferred to the strict disease-free prediction cohort.

### 3.4 Multistate progression and competing risks
Fully adjusted discrete-wave ORs per SD TyG were {ci(transitions.loc['0_to_1'])} for 0→1, {ci(transitions.loc['0_to_CMM'])} for 0→CMM, {ci(transitions.loc['0_to_Death'])} for 0→death, {ci(transitions.loc['1_to_CMM'])} for 1→CMM, {ci(transitions.loc['1_to_Death'])} for 1→death, and {ci(transitions.loc['CMM_to_Death'])} for CMM→death. Model-standardised 2020 CMM occupancy increased from {num(occ20.loc['Q1','estimate_percent'],2)}% in Q1 to {num(occ20.loc['Q4','estimate_percent'],2)}% in Q4.

In the strict competing-risk analysis, the M3 cause-specific CMM HR was {ci(strict_cox,'hazard_ratio','hr_ci_low','hr_ci_high')} and the Fine–Gray SHR was {ci(strict_fg,'hazard_ratio','hr_ci_low','hr_ci_high')}. The cause-specific death HR was {ci(strict_death,'hazard_ratio','hr_ci_low','hr_ci_high')}. These results support an association with disease accumulation rather than a universal association with mortality.

### 3.5 Supporting prediction before the strict landmark
For the 2011→2015 supporting binary analysis, mean AUCs were {num(perf('baseline2015_simple','base'),4)} for base, {num(perf('baseline2015_simple','base_fpg'),4)} for FPG, {num(perf('baseline2015_simple','base_tyg'),4)} for TyG, and {num(perf('baseline2015_simple','base_fpg_tyg'),4)} for FPG+TyG. Corresponding 2011→2020 AUCs were {num(perf('baseline2020_simple','base'),4)}, {num(perf('baseline2020_simple','base_fpg'),4)}, {num(perf('baseline2020_simple','base_tyg'),4)}, and {num(perf('baseline2020_simple','base_fpg_tyg'),4)}. In the mixed landmark, base, 2011 TyG, 2015 TyG, and mean-TyG AUCs were {num(perf('mixed_simple','base'),4)}, {num(perf('mixed_simple','base_remote_tyg'),4)}, {num(perf('mixed_simple','base_current_tyg'),4)}, and {num(perf('mixed_simple','base_mean_tyg'),4)}.

The enriched supporting models included {enrich15['n']:,} participants/{enrich15['events']} events through 2015 and {enrich20['n']:,}/{enrich20['events']} through 2020. For the 2020 horizon, core+FPG, core+TyG, enriched+FPG, and enriched+FPG+TyG AUCs were {num(perf('baseline2020_enriched','core_fpg'),4)}, {num(perf('baseline2020_enriched','core_tyg'),4)}, {num(perf('baseline2020_enriched','enriched_fpg'),4)}, and {num(perf('baseline2020_enriched','enriched_fpg_tyg'),4)}, respectively. These analyses support the primary question but are not labelled as the study's primary validation.

### 3.6 Strict two-measurement prediction
Mean individual-CV AUCs were {num(primary_auc['core_fpg'],4)} for core+FPG and {num(primary_auc['enriched_fpg'],4)} for enriched+FPG. Adding remote TyG, current TyG, mean TyG, and trajectory yielded {num(primary_auc['enriched_fpg_tyg_2011'],4)}, {num(primary_auc['enriched_fpg_tyg_2015'],4)}, {num(primary_auc['enriched_fpg_tyg_mean'],4)}, and {num(primary_auc['enriched_fpg_trajectory'],4)}. The community-bootstrap overall enrichment increment was {boot_text(overall)}. The mean-TyG residual ΔAUC was {boot_text(mean_resid)}, and the trajectory residual was {boot_text(traj_resid)}. Current-minus-remote ΔAUC was {boot_text(current_remote)}. Continuous NRI for trajectory was {boot_text(traj_nri)}, while its other metrics must be interpreted separately rather than inferred from NRI.

At 5 years, IPCW cumulative/dynamic AUCs were {boot_text(primary_ipcw['core_fpg'],4)} for core+FPG, {boot_text(primary_ipcw['enriched_fpg'],4)} for enriched+FPG, and {boot_text(primary_ipcw_mean,4)} for the mean-TyG model. The mean-TyG residual ΔIPCW AUC was {boot_text(primary_ipcw_residual)}. No competing deaths or censoring occurred before the evaluation horizon in this binary evaluable set; these estimates therefore can coincide with mean-OOF binary estimates and do not constitute an additional independent validation. Ordinary ROC AUC and IPCW cumulative/dynamic AUC remain separately labelled estimands.

For the mean-TyG decision-curve comparison, {len(positive_dca)} of {len(dca_mean)} evaluated thresholds had a lower 95% interval bound above zero and {len(negative_dca)} had an upper bound below zero. This threshold-specific summary does not convert the analysis into prospective evidence of clinical utility.

### 3.7 Community validation, recalibration, and model complexity
Community-group mean AUCs were {num(community_auc['core_fpg'],4)} for core+FPG, {num(community_auc['enriched_fpg'],4)} for enriched+FPG, and {num(community_auc['enriched_fpg_tyg_mean'],4)} for the frozen mean-TyG model; the corresponding 5-year IPCW cumulative/dynamic AUC for mean TyG was {boot_text(community_ipcw_mean,4)}. Before recalibration, the mean-TyG model had calibration slope {num(recal_mean.loc['before','calibration_slope'],3)} and O/E {num(recal_mean.loc['before','oe'],3)}; after community cross-fitted recalibration these were {num(recal_mean.loc['community_crossfit_recalibrated','calibration_slope'],3)} and {num(recal_mean.loc['community_crossfit_recalibrated','oe'],3)}. AUC remained unchanged by construction.

The ridge sensitivity used {ridge['cv_repeats']} repeats of {ridge['cv_folds']}-fold CV, {ridge['imputations_per_fold']} imputations per fold, and C values {ridge['C_values']}. At the frozen C=1, the enriched mean-TyG model had median effective degrees of freedom {num(ridge_main['effective_df_median'],2)} among {int(ridge_main['fitted_parameters'])} fitted parameters including the intercept. This reduced-repeat analysis informs complexity but does not replace the frozen primary validation.

### 3.8 Component decomposition, ablation, and post hoc candidate
Relative to enriched+FPG, ΔAUC was {boot_text(logtg)} for mean log-triglyceride, {boot_text(mean_components)} for averaged FPG/triglyceride components, {boot_text(two_logtg)} for two separate log-triglyceride values, and {boot_text(four_components)} for four independently estimated components. The frozen TyG summary therefore represents a low-dimensional compression of related metabolic information; separated components did not automatically yield stronger prediction.

The post hoc no-renal candidate differed from the frozen model by {boot_text(posthoc)} in ΔAUC. This candidate was identified after inspecting block contributions, and its interval does not account for selection. It is exploratory and cannot be used to rescue or redefine the confirmatory TyG residual analysis.

### 3.9 Temporal updating and NHANES transport
Within CHARLS temporal transport, frozen AUCs were {num(temporal_tyg.loc['remote_tyg','auc'],4)} for 2011 TyG, {num(temporal_tyg.loc['current_tyg','auc'],4)} for 2015 TyG, and {num(temporal_tyg.loc['mean_tyg','auc'],4)} for mean TyG. Current-minus-remote ΔAUC was {boot_text(temporal_delta)}. Recalibration improved probability scale but did not change ranking.

In NHANES cross-sectional transport, base+FPG and base+TyG AUCs were {num(external.loc['base_fpg','auc'],4)} and {num(external.loc['base_tyg','auc'],4)}; clinical+FPG and clinical+TyG AUCs were {num(external.loc['clinical_fpg','auc'],4)} and {num(external.loc['clinical_tyg','auc'],4)}. Base TyG-minus-FPG ΔAUC was {boot_text(external_base_delta)}, whereas clinical TyG-minus-FPG ΔAUC was {boot_text(external_clinical_delta)}. Different endpoint definitions, population structures, and the cross-sectional design preclude treating this as longitudinal external validation.

## 4. Discussion

This study reproduced a strong cross-sectional TyG–CMM gradient and extended the evidence to incident CMM, disease-state transitions, and strictly evaluated two-measurement prediction. The central finding is not a large independent TyG increment. Rather, clinical enrichment and TyG's residual contribution must be separated. Overall model gains can coexist with a small and uncertain biomarker increment.

The NHANES results are consistent with prior literature linking TyG-related indices to CMM [3]. The large unadjusted or partially adjusted associations attenuated with clinical covariates, illustrating shared metabolic information. Because FPG contributes both to TyG and to diabetes ascertainment, cross-sectional effect sizes should not be interpreted as independent causal effects.

In the mixed CHARLS landmark, the current TyG association exceeded the remote value, and increasing or stable-high trajectories identified higher CMM incidence. This supports repeated measurement for dynamic risk description. Yet the strict disease-free prediction results did not justify a universal “latest value is best” rule. Population disease status and the maturity of the clinical model determine whether recent exposure adds discrimination.

The multistate results clarify why aggregate associations arise. TyG was positively associated with transitions toward single disease and CMM, while associations with death were weaker and transition-specific. Predicted state occupancy showed a substantial CMM gradient without implying that every transition has the same magnitude. Discrete-wave odds ratios and continuous-time hazard ratios were deliberately reported under their own estimands.

The supporting 2011 analyses show that prediction performance and incremental value vary by horizon and clinical model. In less mature models, TyG can improve discrimination relative to base covariates. Once FPG and enriched clinical information are present, the remaining signal may shrink. Statistical association, even when precise, does not guarantee useful incremental prediction.

The strict primary analysis directly addresses this distinction. The overall enriched-versus-core increment was substantial, whereas the mean-TyG residual was small and {uncertainty_text(mean_resid)}. A positive point estimate is therefore described as directional evidence only when its community interval includes zero. Repeating cross-validation characterises algorithmic variability but does not substitute for cluster-level confidence intervals or external validation.

Trajectory NRI and AUC answer different questions. The trajectory continuous NRI was {boot_text(traj_nri)}, but reclassification improvement may coexist with little or no AUC, Brier, or IDI gain. NRI is sensitive to risk movements and should not be used as a stand-alone claim of clinical usefulness. Decision-curve intervals similarly remained threshold-specific and internal.

The component analysis suggests that TyG is best viewed as a compact metabolic summary. Separate log-triglyceride and FPG representations did not necessarily outperform the composite. This does not make TyG biologically interchangeable with triglycerides alone; it means that, in this finite sample and clinical model, flexible component expansion did not establish superior discrimination.

Recalibration addressed probability scale without altering discrimination. This distinction matters for implementation: a model may rank individuals similarly before and after updating while producing more usable absolute risks. Community cross-fitting reduced optimism in the recalibration estimate, but prospective recalibration in an independent population remains necessary.

The ablation and post hoc analyses identify hypotheses rather than a new confirmed model. Removing a clinically important block can reduce discrimination without negating its biological relevance. Conversely, a data-driven simplified candidate can appear superior within the same data used to discover it. Its performance requires independent, selection-aware validation.

Temporal updating within CHARLS and cross-sectional transport to NHANES serve different purposes. The former tests whether replacing remote exposure with current exposure changes performance over time; the latter tests whether frozen coefficients transfer across population and measurement contexts. Neither substitutes for a third longitudinal cohort with comparable CMM definitions and repeated TyG measurements.

### 4.1 Strengths and limitations
Strengths include harmonised participant-level data, explicit separation of nested cohorts, training-fold-only imputation, paired repeated validation, community-group analysis, competing-risk and multistate estimands, and preservation of row-level OOF predictions for reproducibility.

Limitations include observational and partly self-reported disease ascertainment, interval-approximated event times, only two TyG measurements, incomplete medication information, and a limited number of strict-cohort events relative to enriched-model complexity. The binary evaluable set excludes early deaths and losses, which may introduce selection and causes IPCW metrics to reduce to binary estimates when no earlier censoring remains. NHANES heart-disease and CHARLS heart-problem definitions differ. Finally, NHANES transport is cross-sectional and no independent longitudinal external validation was available.

## 5. Conclusions

TyG was associated with CMM prevalence, incidence, and transitions toward multimorbidity in two complementary population datasets. In the strict disease-free two-measurement cohort, enriched routine clinical information accounted for the principal overall prediction gain. The additional mean-TyG signal was small and {uncertainty_text(mean_resid)}. TyG should therefore be interpreted as a convenient metabolic summary whose incremental value depends on the existing clinical model, not as an automatically superior replacement for FPG or repeated clinical assessment. Independent longitudinal validation and prospective evaluation of calibration and net benefit are still required.

## Declarations

**Ethics approval and consent to participate:** Original CHARLS and NHANES ethical approvals and informed-consent procedures apply to these public de-identified data. No new ethical protocol number is invented for this secondary analysis.  
**Data availability:** NHANES data are available from the US National Center for Health Statistics. CHARLS data are available subject to the study's application procedures.  
**Code availability:** Analysis code and validation outputs are archived in the study project. No public repository link or persistent identifier was supplied with the current materials.  
**Funding:** Not provided in the source materials.  
**Competing interests:** Not provided in the source materials; all authors must declare their interests before submission.  
**Author contributions:** Not provided in the source materials.

## References

1. Emerging Risk Factors Collaboration. Association of cardiometabolic multimorbidity with mortality. JAMA. 2015;314(1):52–60. doi:10.1001/jama.2015.7008.
2. Guerrero-Romero F, Villalobos-Molina R, Jiménez-Flores JR, et al. Fasting triglycerides and glucose index as a diagnostic test for insulin resistance in young adults. Arch Med Res. 2016;47(5):382–387. doi:10.1016/j.arcmed.2016.08.012.
3. Lin Y, Tao J, Wang H, et al. The association of C-reactive protein-triglyceride-glucose index with cardiometabolic multimorbidity in middle-aged and older adults: evidence from two cohort studies. Cardiovasc Diabetol. 2026;25(1):90. doi:10.1186/s12933-026-03109-z.
4. Lee JH, Jeon S, Lee HS, Lee JW. Trajectories of triglyceride-glucose index changes and their association with all-cause and cardiovascular mortality: a competing risk analysis. Cardiovasc Diabetol. 2024;23(1):364. doi:10.1186/s12933-024-02457-y.
5. Zhao Y, Hu Y, Smith JP, Strauss J, Yang G. Cohort profile: the China Health and Retirement Longitudinal Study (CHARLS). Int J Epidemiol. 2014;43(1):61–68. doi:10.1093/ije/dys203.
6. National Center for Health Statistics. NHANES Tutorials: Weighting. https://wwwn.cdc.gov/nchs/nhanes/tutorials/weighting.aspx.
7. von Elm E, Altman DG, Egger M, et al. The Strengthening the Reporting of Observational Studies in Epidemiology (STROBE) statement. Lancet. 2007;370(9596):1453–1457. doi:10.1016/S0140-6736(07)61602-X.
8. Benchimol EI, Smeeth L, Guttmann A, et al. The REporting of studies Conducted using Observational Routinely-collected health Data (RECORD) statement. PLoS Med. 2015;12(10):e1001885. doi:10.1371/journal.pmed.1001885.
9. Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ. 2024;385:e078378. doi:10.1136/bmj-2023-078378.
10. Inker LA, Eneanya ND, Coresh J, et al. New creatinine- and cystatin C-based equations to estimate GFR without race. N Engl J Med. 2021;385(19):1737–1749. doi:10.1056/NEJMoa2102953.
11. Fine JP, Gray RJ. A proportional hazards model for the subdistribution of a competing risk. J Am Stat Assoc. 1999;94(446):496–509. doi:10.1080/01621459.1999.10474144.
12. Heagerty PJ, Zheng Y. Survival model predictive accuracy and ROC curves. Biometrics. 2005;61(1):92–105. doi:10.1111/j.0006-341X.2005.030814.x.
13. Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. Med Decis Making. 2006;26(6):565–574. doi:10.1177/0272989X06295361.
14. Putter H, Fiocco M, Geskus RB. Tutorial in biostatistics: competing risks and multi-state models. Stat Med. 2007;26(11):2389–2430. doi:10.1002/sim.2712.
15. Austin PC, Fine JP. Practical recommendations for reporting Fine–Gray model analyses for competing risk data. Stat Med. 2017;36(27):4391–4400. doi:10.1002/sim.7501.
16. Vickers AJ, van Calster B, Steyerberg EW. A simple, step-by-step guide to interpreting decision curve analysis. Diagn Progn Res. 2019;3:18. doi:10.1186/s41512-019-0064-7.
17. Rubin DB. Multiple Imputation for Nonresponse in Surveys. New York: Wiley; 1987.

## Table legends

- **Table 1.** Characteristics and missingness in the realised NHANES and CHARLS analytic cohorts.
- **Table 2.** NHANES and CHARLS primary TyG–CMM associations.
- **Table 3.** CHARLS discrete-wave transitions and model-predicted state occupancy.
- **Table 4.** Cause-specific Cox, Fine–Gray, event-time, and other competing-risk sensitivity analyses.
- **Table 5.** Supporting binary prediction, paired increments, and separately reported IPCW metrics.
- **Table 6.** Supporting 2011 enriched prediction and paired increments.
- **Table 7.** NHANES and CHARLS association sensitivity analyses.
- **Table 8.** Strict primary individual and community-group prediction performance and increments.
- **Table 9.** Strict primary recalibration, ablation, and decision-curve bootstrap uncertainty.
- **Table 10.** TyG component decompositions and the post hoc no-renal candidate.

## Figure legends

1. NHANES TyG dose–response and weighted CMM prevalence.
2. CHARLS joint TyG trajectories, observed incidence, and adjusted associations.
3. Transition-specific discrete-wave TyG associations.
4. Model-predicted state occupancy by TyG quartile.
5. Cause-specific competing-risk associations.
6. Supporting prediction AUC across completed binary-outcome cohorts.
7. Supporting paired IPCW increments with community intervals and evaluable-set caveat.
8. Supporting out-of-fold calibration.
9. Supporting decision curves.
10. CHARLS temporal transport, exposure updating, and recalibration.
11. CHARLS-to-NHANES cross-sectional transport and model updating.
12. Supporting 2011 enriched-model AUC.
13. Supporting 2011 enriched-model decision curves.
14. Strict primary individual and community-group AUC.
15. Strict primary paired bootstrap increments for AUC, Brier, NRI, and IDI.
16. Strict primary calibration before and after community cross-fitted recalibration.
17. Strict primary decision curves.
18. Strict primary decision-curve increment uncertainty.
19. Strict primary clinical-block ablation.
20. TyG component decomposition and the exploratory post hoc candidate.
21. Strict primary IPCW cumulative/dynamic performance and its binary-evaluable-set limitation.

**Supplementary Figure S1.** Ridge-penalty sensitivity and effective degrees of freedom.
"""
    path = DELIVERY / "Two_Measurement_TyG_CMM_Manuscript.md"
    path.write_text(manuscript, encoding="utf-8")
    metadata = {"manuscript": str(path), "primary_n": strict["n"], "primary_events": strict["events"],
                "nhanes_n": nh["analysis_n"], "nhanes_cmm": nh["cmm_n"],
                "mean_residual_delta_auc": float(mean_resid["estimate"]),
                "mean_residual_ci": [float(mean_resid["ci_low"]), float(mean_resid["ci_high"])],
                "source_rule": "All reported numerical results read from completed formal outputs; no V5 target values copied"}
    with open(LOGS / "manuscript_build_validation.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    build()
