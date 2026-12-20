"""Prepare concise, publication-ready table content for the final DOCX.

The manuscript text comes from 29_build_manuscript.py. Every table cell in the
JSON is derived from formal CSV outputs; no result is keyed in manually.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
DELIVERY = ROOT / "delivery"


def read(name):
    return pd.read_csv(TABLES / name)


def fmt(value, digits=4):
    if pd.isna(value):
        return "—"
    return f"{float(value):.{digits}f}"


def pfmt(value):
    if pd.isna(value):
        return "—"
    return "<0.001" if float(value) < 0.001 else f"{float(value):.3f}"


def effect(row):
    if "effect_95ci" in row and pd.notna(row["effect_95ci"]):
        return str(row["effect_95ci"])
    if "hazard_ratio" in row and pd.notna(row["hazard_ratio"]):
        return f"{fmt(row['hazard_ratio'], 3)} ({fmt(row['hr_ci_low'], 3)}–{fmt(row['hr_ci_high'], 3)})"
    return f"{fmt(row['or'], 3)} ({fmt(row['ci_low'], 3)}–{fmt(row['ci_high'], 3)})"


def perf_rows(frame, models, labels):
    rows = []
    for model in models:
        auc = frame.loc[(frame["model"] == model) & (frame["metric"] == "auc")].iloc[0]
        brier = frame.loc[(frame["model"] == model) & (frame["metric"] == "brier")].iloc[0]
        rows.append([labels.get(model, model), fmt(auc["repeat_mean"]),
                     f"{fmt(auc['repeat_q02_5'])}–{fmt(auc['repeat_q97_5'])}", fmt(brier["repeat_mean"])])
    return rows


def increment_rows(frame, comparisons, labels=None):
    labels = labels or {}
    rows = []
    for comparison in comparisons:
        for metric in ["delta_auc", "delta_brier", "continuous_nri", "idi"]:
            match = frame.loc[(frame["comparison"] == comparison) & (frame["metric"] == metric)]
            if match.empty:
                continue
            r = match.iloc[0]
            rows.append([labels.get(comparison, comparison), metric,
                         fmt(r["estimate"]), f"{fmt(r['ci_low'])} to {fmt(r['ci_high'])}",
                         str(int(r["bootstrap_valid_n"])) if "bootstrap_valid_n" in r and pd.notna(r["bootstrap_valid_n"]) else "1,000"])
    return rows


def table(title, headers, rows, note, widths=None):
    return {"title": title, "headers": headers, "rows": rows, "note": note,
            "widths": widths or [round(9000 / len(headers))] * len(headers)}


def table1():
    d = read("Table1_cohort_characteristics_long.csv")
    cohorts = ["CHARLS strict landmark", "CHARLS mixed landmark", "CHARLS 2011 zero disease", "NHANES five cycles"]
    variables = ["Participants, n", "CMM, n (%)", "Female, n (%)", "Age, years", "BMI, kg/m²",
                 "Fasting glucose, mg/dL", "TyG 2011", "TyG 2015", "Two-measurement mean TyG", "TyG"]
    rows = []
    for variable in variables:
        values = []
        for cohort in cohorts:
            candidates = [variable]
            if variable == "Fasting glucose, mg/dL":
                candidates.append("Current fasting glucose, mg/dL")
            match = d.loc[(d["cohort"] == cohort) & (d["variable"].isin(candidates))]
            values.append(str(match.iloc[0]["value"]) if not match.empty else "—")
        rows.append([variable] + values)
    return table("Table 1. Characteristics of the realised analytic cohorts",
                 ["Characteristic", "CHARLS strict", "CHARLS mixed", "CHARLS 2011", "NHANES"], rows,
                 "Continuous variables are mean ± SD. NHANES percentages are survey weighted; CHARLS percentages are unweighted. Valid-outcome analysis sets are shown.",
                 [2600, 1600, 1600, 1600, 1600])


def table2():
    d = read("Table2_primary_associations.csv")
    rows = []
    for _, r in d.iterrows():
        rows.append([r["dataset"], r["population"], r["exposure"], r["term"],
                     f"{int(r['n']):,}/{int(r['events']):,}", effect(r), pfmt(r["p_value"])])
    return table("Table 2. Primary TyG–CMM association analyses",
                 ["Dataset", "Population", "Exposure", "Term", "N/events", "OR (95% CI)", "P"], rows,
                 "NHANES estimates are survey-weighted cross-sectional ORs. CHARLS estimates are 20-imputation wave-specific ORs, not hazard ratios.",
                 [850, 1650, 1600, 1300, 900, 1800, 900])


def table3():
    d = read("Table3_multistate_transitions.csv")
    d = d.loc[d["model"] == "M3_plus_lifestyle_anthropometry"]
    rows = [[r["exposure"], "Discrete-wave OR", f"{int(r['n']):,}/{int(r['events']):,}", effect(r), pfmt(r["p_value"])]
            for _, r in d.iterrows()]
    occ = read("Table3_predicted_state_occupancy.csv")
    occ = occ.loc[(occ["year"] == 2020) & (occ["state"].isin(["CMM", "Death"]))]
    for _, r in occ.iterrows():
        rows.append([f"{r['tyg_quartile']} → {r['state']}", "2020 occupancy", f"{int(r['n']):,}",
                     f"{fmt(r['estimate_percent'], 2)}% ({fmt(r['ci_low_percent'], 2)}–{fmt(r['ci_high_percent'], 2)})", "—"])
    return table("Table 3. CHARLS multistate transitions and model-predicted state occupancy",
                 ["Transition/contrast", "Estimand", "N/events", "Estimate (95% CI)", "P"], rows,
                 "Transition models used 20 imputations. Occupancy intervals used 100 community bootstraps of frozen transition models; these are not exact event-time estimates.",
                 [1900, 1500, 1200, 3200, 1200])


def table4():
    d = read("Table4_competing_risks_and_sensitivity.csv")
    d = d.loc[(d["model"] == "M3") & (d["time_rule"] == "Midpoint")]
    rows = [[r["population"], r["exposure"], r["estimand"], f"{int(r['n']):,}/{int(r['events']):,}",
             effect(r), pfmt(r["p_value"])] for _, r in d.iterrows()]
    return table("Table 4. Cause-specific Cox and Fine–Gray competing-risk analyses",
                 ["Population", "Exposure", "Estimand", "N/events", "HR/SHR (95% CI)", "P"], rows,
                 "All models used 20 imputations and midpoint interval-approximated event times. Upper-bound and other sensitivity results are in Table 7.",
                 [1000, 1900, 1300, 1100, 2600, 1100])


def table5():
    cohort_models = {
        "baseline2015": (["base", "base_fpg", "base_tyg", "base_fpg_tyg", "base_tyg_rcs"],
                         {"base": "Base", "base_fpg": "+FPG", "base_tyg": "+TyG", "base_fpg_tyg": "+FPG+TyG", "base_tyg_rcs": "+nonlinear TyG"}),
        "mixed": (["base", "base_fpg", "base_remote_tyg", "base_current_tyg", "base_mean_tyg", "base_trajectory", "base_fpg_mean_tyg"],
                  {"base": "Base", "base_fpg": "+FPG", "base_remote_tyg": "+2011 TyG", "base_current_tyg": "+2015 TyG", "base_mean_tyg": "+mean TyG", "base_trajectory": "+trajectory", "base_fpg_mean_tyg": "+FPG+mean TyG"}),
        "baseline2020": (["base", "base_fpg", "base_tyg", "base_fpg_tyg", "base_tyg_rcs"],
                         {"base": "Base", "base_fpg": "+FPG", "base_tyg": "+TyG", "base_fpg_tyg": "+FPG+TyG", "base_tyg_rcs": "+nonlinear TyG"}),
    }
    performance, increments = [], []
    for cohort, (models, labels) in cohort_models.items():
        d = read(f"charls_{cohort}_simple_performance_summary.csv")
        for row in perf_rows(d, models, labels):
            performance.append([cohort] + row)
        inc = read(f"charls_{cohort}_simple_bootstrap_summary.csv")
        selected = ["current_minus_remote", "mean_minus_fpg"] if cohort == "mixed" else ["tyg_minus_fpg", "fpg_tyg_minus_fpg", "nonlinear_minus_linear"]
        increments.extend([[cohort] + row for row in increment_rows(inc, selected)])
    a = table("Table 5A. Supporting binary prediction performance",
              ["Cohort", "Model", "AUC", "Repeat 2.5–97.5%", "Brier"], performance,
              "Twenty repeats of 10-fold CV with 10 training-fold imputations. AUC ranges are repeat distributions, not confidence intervals.",
              [1500, 2800, 1300, 2200, 1200])
    b = table("Table 5B. Supporting paired prediction increments",
              ["Cohort", "Comparison", "Metric", "Estimate", "95% CI", "Bootstrap N"], increments,
              "Paired community bootstrap of 20-repeat mean OOF predictions. IPCW results are supplied separately in the full result tables because the binary evaluable sets contain no early deaths.",
              [1200, 2200, 1300, 1300, 2200, 800])
    return [a, b]


def table6():
    performance, increments = [], []
    labels = {"core_fpg": "Core+FPG", "core_tyg": "Core+TyG", "core_tyg_rcs": "Core+nonlinear TyG",
              "enriched_fpg": "Enriched+FPG", "enriched_fpg_tyg": "Enriched+FPG+TyG", "enriched_fpg_tyg_rcs": "Enriched+FPG+nonlinear TyG"}
    models = list(labels)
    for horizon in ["2015", "2020"]:
        d = read(f"charls_baseline{horizon}_enriched_performance_summary.csv")
        performance.extend([[f"2011→{horizon}"] + row for row in perf_rows(d, models, labels)])
        inc = read(f"charls_baseline{horizon}_enriched_bootstrap_summary.csv")
        selected = ["enriched_minus_core", "enriched_tyg_residual", "enriched_rcs_residual", "enriched_rcs_minus_linear"]
        increments.extend([[f"2011→{horizon}"] + row for row in increment_rows(inc, selected)])
    return [table("Table 6A. Supporting 2011 enriched-model prediction",
                  ["Horizon", "Model", "AUC", "Repeat 2.5–97.5%", "Brier"], performance,
                  "Supporting primary-prevention analyses; 20 × 10-fold CV and 10 training-fold imputations. Repeat ranges are not confidence intervals.",
                  [1200, 3000, 1200, 2400, 1200]),
            table("Table 6B. Supporting enriched-model paired increments",
                  ["Horizon", "Comparison", "Metric", "Estimate", "95% CI", "Bootstrap N"], increments,
                  "Paired community bootstrap of frozen 20-repeat mean OOF predictions; 1,000 replicates.",
                  [1100, 2400, 1200, 1200, 2300, 800])]


def table7():
    frames = []
    for name, dataset in [("nhanes_sensitivity_summary.csv", "NHANES"),
                          ("charls_additional_sensitivity_summary.csv", "CHARLS"),
                          ("charls_upper_time_sensitivity_summary.csv", "CHARLS upper time")]:
        d = read(name)
        d.insert(0, "dataset", dataset)
        frames.append(d)
    d = pd.concat(frames, ignore_index=True, sort=False)
    rows = []
    for _, r in d.iterrows():
        rows.append([r["dataset"], str(r.get("model", "—")), str(r.get("exposure", r.get("term", "—"))) if pd.notna(r.get("exposure", r.get("term", "—"))) else "—",
                     str(r.get("term", "—")), f"{int(r['n']):,}/{int(r['events']):,}" if pd.notna(r.get("events")) else f"{int(r['n']):,}",
                     effect(r), pfmt(r["p_value"])])
    return table("Table 7. Association and event-time sensitivity analyses",
                 ["Dataset", "Model", "Exposure", "Term", "N/events", "Effect (95% CI)", "P"], rows,
                 "These analyses address association robustness and do not replace repeated prediction validation. Estimands follow the source rows (OR, cause-specific HR, or SHR).",
                 [1050, 1550, 1500, 1150, 850, 2050, 850])


def table8():
    selected = ["core_fpg", "enriched_fpg", "enriched_fpg_tyg_2011", "enriched_fpg_tyg_2015",
                "enriched_fpg_tyg_mean", "enriched_fpg_trajectory", "posthoc_no_renal_tyg_mean"]
    labels = {"core_fpg": "Core+FPG", "enriched_fpg": "Enriched+FPG", "enriched_fpg_tyg_2011": "+2011 TyG",
              "enriched_fpg_tyg_2015": "+2015 TyG", "enriched_fpg_tyg_mean": "+mean TyG",
              "enriched_fpg_trajectory": "+trajectory", "posthoc_no_renal_tyg_mean": "Post hoc no-renal+mean TyG"}
    performance, increments, ipcw_rows = [], [], []
    ipcw_models = ["core_fpg", "enriched_fpg", "enriched_fpg_tyg_mean", "enriched_fpg_trajectory"]
    ipcw_comparisons = ["mean_residual", "trajectory_residual", "current_minus_remote"]
    for tag in ["primary", "community"]:
        d = read(f"charls_{tag}_performance_summary.csv")
        performance.extend([[tag] + row for row in perf_rows(d, selected, labels)])
        inc = read(f"charls_{tag}_community_bootstrap_summary.csv")
        selected_inc = ["enriched_minus_core", "mean_residual", "trajectory_residual", "current_minus_remote", "posthoc_minus_frozen"]
        increments.extend([[tag] + row for row in increment_rows(inc, selected_inc)])
        ipcw = read(f"charls_{tag}_ipcw_bootstrap_summary.csv")
        validation = json.loads((OUT / "logs" / f"charls_{tag}_ipcw_validation.json").read_text(encoding="utf-8"))
        counts = [x for x in validation["horizon_counts"] if float(x["horizon_years"]) == 5.0]
        assert len(counts) == 1
        counts = counts[0]
        n_events = f"{validation['n']:,}/{counts['cmm_events_before_horizon']:,}"
        for model in ipcw_models:
            for metric in ["ipcw_auc", "ipcw_brier"]:
                match = ipcw.loc[(ipcw["comparison"] == model) & (ipcw["metric"] == metric) &
                                 (ipcw["horizon_years"] == 5.0) & (ipcw["kind"] == "model_performance")]
                assert len(match) == 1, (tag, model, metric)
                r = match.iloc[0]
                ipcw_rows.append([tag, labels[model], "5 years", metric,
                                  fmt(r["estimate"]), f"{fmt(r['ci_low'])} to {fmt(r['ci_high'])}", n_events])
        for comparison in ipcw_comparisons:
            match = ipcw.loc[(ipcw["comparison"] == comparison) & (ipcw["metric"] == "delta_ipcw_auc") &
                             (ipcw["horizon_years"] == 5.0) & (ipcw["kind"] == "paired_increment")]
            assert len(match) == 1, (tag, comparison)
            r = match.iloc[0]
            ipcw_rows.append([tag, comparison, "5 years", "ΔIPCW AUC",
                              fmt(r["estimate"]), f"{fmt(r['ci_low'])} to {fmt(r['ci_high'])}", n_events])
    return [table("Table 8A. Strict two-measurement primary prediction performance",
                  ["Validation", "Model", "AUC", "Repeat 2.5–97.5%", "Brier"], performance,
                  "Individual validation: 20 × 10-fold; community validation: 20 × 5-fold. Both used 10 training-fold imputations. Repeat ranges are not confidence intervals.",
                  [1200, 3000, 1200, 2400, 1200]),
            table("Table 8B. Strict primary paired community-bootstrap increments",
                  ["Validation", "Comparison", "Metric", "Estimate", "95% CI", "Bootstrap N"], increments,
                  "Favourable directions are ΔAUC/NRI/IDI >0 and ΔBrier <0. Post hoc intervals do not include candidate-selection uncertainty.",
                  [1100, 2300, 1300, 1200, 2300, 800]),
            table("Table 8C. Strict primary IPCW cumulative/dynamic performance at 5 years",
                  ["Validation", "Model/comparison", "Horizon", "Metric", "Estimate", "95% CI", "N/events"], ipcw_rows,
                  "Community bootstrap with 1,000 replicates and within-replicate Kaplan–Meier censoring weights. The binary evaluable sets exclude early deaths and losses; no competing deaths or censoring occurred before these horizons, so estimates can coincide with mean-OOF binary estimates and are not independent validation. Positive ΔIPCW AUC favours the added information.",
                  [950, 1900, 850, 1050, 1000, 2100, 1150])]


def table9():
    recal = read("charls_primary_recalibration.csv")
    rows = []
    for _, r in recal.iterrows():
        rows.append([r["model"], r["stage"], fmt(r["auc"]), fmt(r["brier"], 6),
                     fmt(r["calibration_intercept"], 3), fmt(r["calibration_slope"], 3), fmt(r["oe"], 3)])
    a = table("Table 9A. Strict primary community cross-fitted recalibration",
              ["Model", "Stage", "AUC", "Brier", "Intercept", "Slope", "O/E"], rows,
              "Recalibration changes probability scale, not ranking or AUC. Intercept here is the logistic calibration intercept reported by the analysis pipeline.",
              [2200, 1900, 900, 1100, 1000, 1000, 900])
    ab = read("Table9_strict_primary_ablation.csv")
    rows = [[r["block"], fmt(r["repeat_mean"]), fmt(r["estimate"]), f"{fmt(r['ci_low'])} to {fmt(r['ci_high'])}"]
            for _, r in ab.iterrows()]
    b = table("Table 9B. Clinical-block ablation",
              ["Removed block", "Repeated-CV mean ΔAUC", "Mean-OOF ΔAUC", "95% community CI"], rows,
              "Positive values favour the full frozen model over the block-ablated model. No block ablation redefines the primary model.",
              [2600, 2200, 2000, 2200])
    dca = read("Table9_strict_primary_dca_bootstrap.csv")
    thresholds = [0.02, 0.05, 0.10, 0.15, 0.20]
    dca = dca.loc[(dca["comparison"] == "mean_residual") & dca["threshold"].round(3).isin(thresholds)]
    rows = [[fmt(r["threshold"], 3), fmt(r["delta_net_benefit"], 6), f"{fmt(r['ci_low'], 6)} to {fmt(r['ci_high'], 6)}"]
            for _, r in dca.iterrows()]
    c = table("Table 9C. Mean-TyG decision-curve increment at selected thresholds",
              ["Risk threshold", "Δ net benefit", "95% community CI"], rows,
              "Binary five-year CMM endpoint and frozen 20-repeat mean OOF probabilities; internal threshold-specific results do not establish prospective clinical utility.",
              [2200, 3000, 3800])
    return [a, b, c]


def table10():
    models = ["enriched_fpg", "enriched_fpg_logtg_mean", "enriched_fpg_mean_components",
              "enriched_fpg_tyg_mean", "enriched_fpg_two_logtg", "enriched_fpg_four_components", "posthoc_no_renal_tyg_mean"]
    labels = {"enriched_fpg": "Enriched+FPG", "enriched_fpg_logtg_mean": "+mean log-TG",
              "enriched_fpg_mean_components": "+averaged components", "enriched_fpg_tyg_mean": "+mean TyG",
              "enriched_fpg_two_logtg": "+two log-TG values", "enriched_fpg_four_components": "+four components",
              "posthoc_no_renal_tyg_mean": "Post hoc no-renal+mean TyG"}
    performance = []
    for tag in ["primary", "community"]:
        d = read(f"charls_{tag}_performance_summary.csv")
        performance.extend([[tag] + row for row in perf_rows(d, models, labels)])
    inc = read("charls_primary_community_bootstrap_summary.csv")
    increments = increment_rows(inc, ["logtg_mean_residual", "mean_components_residual", "two_logtg_residual", "four_components_residual", "posthoc_minus_frozen"])
    return [table("Table 10A. TyG component decomposition and post hoc candidate",
                  ["Validation", "Model", "AUC", "Repeat 2.5–97.5%", "Brier"], performance,
                  "Component decompositions used the same folds and imputations as the frozen primary analysis. The no-renal candidate is post hoc and exploratory.",
                  [1200, 3000, 1200, 2400, 1200]),
            table("Table 10B. Component and post hoc paired increments",
                  ["Comparison", "Metric", "Estimate", "95% CI", "Bootstrap N"], increments,
                  "Community bootstrap intervals for the post hoc candidate do not correct for data-driven model selection.",
                  [2600, 1400, 1400, 2700, 900])]


def main():
    manuscript = DELIVERY / "Two_Measurement_TyG_CMM_Manuscript.md"
    if not manuscript.exists():
        raise RuntimeError("Build the completed manuscript before preparing DOCX content")
    text = manuscript.read_text(encoding="utf-8")
    body = text.split("## Table legends", 1)[0].rstrip()
    tables = [table1(), table2(), table3(), table4()] + table5() + table6() + [table7()] + table8() + table9() + table10()
    figure_files = [
        "Figure1_NHANES_dose_response.png", "Figure2_CHARLS_trajectories.png", "Figure3_multistate_transitions.png",
        "Figure4_predicted_state_occupancy.png", "Figure5_competing_risks.png", "Figure6_supporting_prediction_auc.png",
        "Figure7_supporting_ipcw_increments.png", "Figure8_supporting_calibration.png", "Figure9_supporting_decision_curves.png",
        "Figure10_temporal_transport.png", "Figure11_CHARLS_to_NHANES_transport.png",
        "Figure12_2011_enriched_supporting_auc.png", "Figure13_2011_enriched_supporting_dca.png",
        "Figure14_strict_primary_auc.png", "Figure15_strict_primary_bootstrap_increments.png",
        "Figure16_strict_primary_recalibration.png", "Figure17_strict_primary_decision_curves.png",
        "Figure18_strict_primary_dca_uncertainty.png", "Figure19_strict_primary_ablation.png",
        "Figure20_components_and_posthoc_candidate.png", "Figure21_strict_primary_time_dependent_ipcw.png",
        "FigureS1_ridge_penalty_sensitivity.png",
    ]
    missing = [name for name in figure_files if not (FIGURES / name).exists()]
    if missing:
        raise RuntimeError("Missing final figures: " + ", ".join(missing))
    legends = {
        1: "NHANES TyG dose–response and weighted CMM prevalence.",
        2: "CHARLS joint TyG trajectories, observed incidence, and adjusted associations.",
        3: "Transition-specific discrete-wave TyG associations.",
        4: "Model-predicted state occupancy by TyG quartile.",
        5: "Cause-specific competing-risk associations.",
        6: "Supporting prediction AUC across binary-outcome cohorts; repeat ranges are not confidence intervals.",
        7: "Supporting paired IPCW increments with community intervals and the binary-evaluable-set caveat.",
        8: "Supporting out-of-fold calibration.",
        9: "Supporting decision curves; no causal treatment effect is implied.",
        10: "CHARLS temporal transport, exposure updating, and recalibration; not independent external validation.",
        11: "CHARLS-to-NHANES cross-sectional transport and model updating; not longitudinal external validation.",
        12: "Supporting 2011 enriched-model AUC; repeat ranges are not confidence intervals.",
        13: "Supporting 2011 enriched-model decision curves.",
        14: "Strict primary individual and community-group AUC; the post hoc candidate does not replace the frozen model.",
        15: "Strict primary paired bootstrap increments for AUC, Brier, NRI, and IDI.",
        16: "Strict primary calibration before and after community cross-fitted recalibration.",
        17: "Strict primary decision curves based on mean OOF probabilities.",
        18: "Strict primary decision-curve increment uncertainty using 1,000 community bootstraps.",
        19: "Strict primary clinical-block ablation; positive values favour the full model.",
        20: "TyG component decomposition and the exploratory post hoc candidate.",
        21: "Strict primary IPCW cumulative/dynamic performance; estimates can coincide with binary estimates in the evaluable set.",
        "S1": "Reduced-repeat ridge-penalty sensitivity and full-data descriptive effective degrees of freedom.",
    }
    figures = []
    for i, name in enumerate(figure_files, 1):
        label = "S1" if name.startswith("FigureS") else i
        figures.append({"label": label, "file": str((FIGURES / name).resolve()), "caption": legends[label]})
    payload = {"body_markdown": body, "tables": tables, "figures": figures,
               "short_title": "Two-measurement TyG and cardiometabolic multimorbidity"}
    path = DELIVERY / "docx_content.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    validation = {"body_characters": len(body), "tables": len(tables), "figures": len(figures),
                  "source": "Completed manuscript and formal result CSV/PNG files only"}
    (OUT / "logs" / "docx_content_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
