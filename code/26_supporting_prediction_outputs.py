"""Create verified supporting-cohort and transport tables/figures.

This script is safe to rerun when another supporting cohort finishes. Ordinary
wave-specific performance and IPCW time-dependent performance are saved apart.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
TABLES, FIGURES, LOGS = OUT / "tables", OUT / "figures", OUT / "logs"
DERIVED = OUT / "derived"
FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False})
COLORS = ["#296A85", "#65A887", "#D5A343", "#A94E4E", "#7868A6", "#777777"]
COHORTS = {
    "baseline2015": ("2011 zero disease → 2015", "Four-year wave-specific binary CMM"),
    "mixed": ("2015 mixed landmark → 2020", "Five-year wave-specific binary CMM"),
    "baseline2020": ("2011 zero disease → 2020", "Nine-year wave-specific binary CMM"),
}
MODEL_LABELS = {
    "base": "Base", "base_fpg": "+ FPG", "base_tyg": "+ TyG",
    "base_logtg": "+ log-TG", "base_crp": "+ CRP", "base_fpg_tyg": "+ FPG + TyG",
    "base_tyg_rcs": "+ nonlinear TyG", "base_remote_tyg": "+ 2011 TyG",
    "base_current_tyg": "+ 2015 TyG", "base_mean_tyg": "+ mean TyG",
    "base_change_adjusted": "+ adjusted change", "base_trajectory": "+ trajectory",
    "base_fpg_mean_tyg": "+ FPG + mean TyG",
}


def available_cohorts():
    return [c for c in COHORTS if (LOGS / f"charls_{c}_simple_prediction_validation.json").exists()]


def save(fig, name, note):
    fig.text(0.01, 0.004, note, fontsize=6.6, color="#4B5563")
    fig.savefig(FIGURES / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def mean_predictions(cohort):
    archive = np.load(DERIVED / f"charls_{cohort}_simple_oof.npz")
    assert int(archive["completed_repeats"]) == 20
    pred = archive["predictions"].astype(float)
    assert np.isfinite(pred).all()
    names = archive["model_names"].astype(str).tolist()
    return archive["outcome"].astype(int), {name: pred[:, :, j].mean(axis=0) for j, name in enumerate(names)}


def performance_table(cohorts):
    frames = []
    for cohort in cohorts:
        with open(LOGS / f"charls_{cohort}_simple_prediction_validation.json", encoding="utf-8") as f:
            v = json.load(f)
        d = pd.read_csv(TABLES / f"charls_{cohort}_simple_performance_summary.csv")
        d.insert(0, "cohort", cohort)
        d.insert(1, "population", COHORTS[cohort][0])
        d["outcome"] = COHORTS[cohort][1]
        d["n"], d["events"], d["communities"] = v["n"], v["events"], v["communities"]
        d["repeats_x_folds"] = f"{v['repeats']} × {v['folds']}"
        d["imputations_per_fold"] = v["imputations"]
        d["performance_type"] = "Ordinary binary ROC/Brier/calibration; not time-dependent"
        frames.append(d)
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(TABLES / "Table5_supporting_binary_prediction.csv", index=False, encoding="utf-8-sig")
    increments = []
    for cohort in cohorts:
        d = pd.read_csv(TABLES / f"charls_{cohort}_simple_bootstrap_summary.csv")
        d.insert(0, "cohort", cohort)
        d["performance_type"] = "Paired increments from mean OOF predictions; ordinary binary endpoint"
        increments.append(d)
    pd.concat(increments, ignore_index=True).to_csv(TABLES / "Table5_supporting_binary_increments.csv", index=False, encoding="utf-8-sig")
    ipcw_frames = []
    for cohort in cohorts:
        path = TABLES / f"charls_{cohort}_simple_ipcw_bootstrap_summary.csv"
        if path.exists():
            d = pd.read_csv(path)
            d.insert(0, "cohort", cohort)
            d["interpretation_limit"] = "Binary evaluable set; no competing death or loss before each evaluation horizon, so IPCW may reduce to the binary analysis"
            ipcw_frames.append(d)
    if ipcw_frames:
        pd.concat(ipcw_frames, ignore_index=True).to_csv(TABLES / "Table5_supporting_time_dependent_ipcw.csv", index=False, encoding="utf-8-sig")


def figure_auc(cohorts):
    fig, axes = plt.subplots(1, len(cohorts), figsize=(4.5 * len(cohorts), 4.3), squeeze=False)
    for ax, cohort in zip(axes[0], cohorts):
        d = pd.read_csv(TABLES / f"charls_{cohort}_simple_performance_summary.csv")
        d = d.loc[d["metric"] == "auc"].copy()
        d["label"] = d["model"].map(MODEL_LABELS)
        y = np.arange(len(d))[::-1]
        ax.errorbar(d["repeat_mean"], y,
                    xerr=[d["repeat_mean"] - d["repeat_q02_5"], d["repeat_q97_5"] - d["repeat_mean"]],
                    fmt="o", color=COLORS[0], capsize=3)
        ax.set_yticks(y, d["label"])
        ax.set(xlabel="Ordinary ROC AUC", title=COHORTS[cohort][0], xlim=(0.5, max(0.8, d["repeat_q97_5"].max() + 0.02)))
        ax.grid(axis="x", alpha=0.2)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    save(fig, "Figure6_supporting_prediction_auc.png",
         "Points: means over 20 × 10-fold repeated CV; bars: 2.5th–97.5th percentiles of repeat-specific AUCs, not 95% CIs. Each fold used 10 training-fold imputations.")


def figure_ipcw_increments(cohorts):
    selected = {
        "baseline2015": ["tyg_minus_base", "tyg_minus_fpg", "fpg_tyg_minus_fpg", "nonlinear_minus_linear"],
        "mixed": ["current_minus_base", "current_minus_remote", "current_minus_fpg", "mean_minus_fpg"],
        "baseline2020": ["tyg_minus_base", "tyg_minus_fpg", "fpg_tyg_minus_fpg", "nonlinear_minus_linear"],
    }
    usable = [c for c in cohorts if (TABLES / f"charls_{c}_simple_ipcw_bootstrap_summary.csv").exists()]
    if not usable:
        return
    fig, axes = plt.subplots(1, len(usable), figsize=(4.8 * len(usable), 4.2), squeeze=False)
    for ax, cohort in zip(axes[0], usable):
        d = pd.read_csv(TABLES / f"charls_{cohort}_simple_ipcw_bootstrap_summary.csv")
        horizon = max(d["horizon_years"])
        d = d.loc[(d["horizon_years"] == horizon) & (d["comparison"].isin(selected[cohort])) &
                  (d["metric"] == "delta_ipcw_auc")].copy()
        d["comparison"] = pd.Categorical(d["comparison"], selected[cohort], ordered=True)
        d = d.sort_values("comparison")
        y = np.arange(len(d))[::-1]
        ax.errorbar(d["estimate"], y, xerr=[d["estimate"] - d["ci_low"], d["ci_high"] - d["estimate"]],
                    fmt="o", color=COLORS[0], capsize=4)
        ax.axvline(0, color="gray", ls="--")
        ax.set_yticks(y, [s.replace("_", " ") for s in d["comparison"].astype(str)])
        ax.set(xlabel="Paired Δ IPCW AUC (95% CI)", title=COHORTS[cohort][0])
        ax.grid(axis="x", alpha=0.2)
    fig.tight_layout(rect=[0, 0.09, 1, 1])
    save(fig, "Figure7_supporting_ipcw_increments.png",
         "Community cluster bootstrap (1,000 replicates) of 20-repeat mean OOF predictions. Midpoint wave-interval times. The binary evaluable sets contain no competing deaths or losses before each evaluation horizon; with no earlier censoring these IPCW estimates can equal mean-OOF binary estimates.")


def calibration_bins(y, p, groups=10):
    frame = pd.DataFrame({"y": y, "p": p})
    frame["bin"] = pd.qcut(frame["p"].rank(method="first"), groups, labels=False)
    return frame.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index()


def figure_calibration(cohorts):
    fig, axes = plt.subplots(1, len(cohorts), figsize=(4.3 * len(cohorts), 4.1), squeeze=False)
    for ax, cohort in zip(axes[0], cohorts):
        y, predictions = mean_predictions(cohort)
        names = ["base", "base_fpg", "base_current_tyg" if cohort == "mixed" else "base_tyg"]
        for i, name in enumerate(names):
            curve = calibration_bins(y, predictions[name])
            ax.plot(curve["predicted"], curve["observed"], marker="o", ms=3, lw=1.4,
                    color=COLORS[i], label=MODEL_LABELS[name])
        upper = max(0.35, max(float(np.max(p)) for p in predictions.values()))
        upper = min(upper, 0.8)
        ax.plot([0, upper], [0, upper], color="gray", ls="--", lw=1)
        ax.set(xlim=(0, upper), ylim=(0, upper), xlabel="Mean predicted risk",
               ylabel="Observed event proportion", title=COHORTS[cohort][0])
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    save(fig, "Figure8_supporting_calibration.png",
         "Deciles of 20-repeat mean out-of-fold predicted risk; points show unweighted mean prediction and observed binary CMM frequency. Recalibration is reported separately in source tables.")


def figure_dca(cohorts):
    fig, axes = plt.subplots(1, len(cohorts), figsize=(4.5 * len(cohorts), 4.0), squeeze=False)
    for ax, cohort in zip(axes[0], cohorts):
        d = pd.read_csv(TABLES / f"charls_{cohort}_simple_dca.csv")
        names = ["treat_all", "treat_none", "base", "base_fpg", "base_current_tyg" if cohort == "mixed" else "base_tyg"]
        names = [n for n in names if n in set(d["model"])]
        for i, name in enumerate(names):
            current = d.loc[d["model"] == name]
            style = "--" if name.startswith("treat") else "-"
            ax.plot(current["threshold"], current["net_benefit"], style, lw=1.3,
                    color="gray" if name.startswith("treat") else COLORS[i % len(COLORS)],
                    label=name.replace("_", " "))
        ax.axhline(0, color="black", lw=0.6)
        ax.set(xlabel="Risk threshold", ylabel="Net benefit", title=COHORTS[cohort][0])
        ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    save(fig, "Figure9_supporting_decision_curves.png",
         "Decision curves use 20-repeat mean OOF probabilities and the wave-specific binary CMM endpoint. Net benefit = TP/n − FP/n × threshold/(1−threshold); no causal treatment effect is implied.")


def figure_temporal_transport():
    d = pd.read_csv(TABLES / "charls_temporal_transport_performance.csv")
    inc = pd.read_csv(TABLES / "charls_temporal_transport_increments.csv")
    models = ["base", "remote_tyg", "current_tyg", "mean_tyg"]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9))
    frozen = d.loc[(d["application"] == "CHARLS_2015_to_2020_frozen") & d["model"].isin(models)].set_index("model").loc[models]
    axes[0].bar(range(4), frozen["auc"], color=COLORS[0])
    axes[0].set_xticks(range(4), ["Base", "2011 TyG", "2015 TyG", "Mean TyG"], rotation=20, ha="right")
    axes[0].set(ylabel="Ordinary ROC AUC", title="A  Frozen temporal transport", ylim=(0.55, 0.72))
    width = 0.36
    for i, application in enumerate(["CHARLS_2015_to_2020_frozen", "CHARLS_2015_to_2020_community_recalibrated"]):
        current = d.loc[(d["application"] == application) & d["model"].isin(models)].set_index("model").loc[models]
        axes[1].bar(np.arange(4) + (i - 0.5) * width, current["calibration_slope"], width,
                    color=COLORS[i], label="Frozen" if i == 0 else "Cross-fit recalibrated")
    axes[1].axhline(1, color="gray", ls="--")
    axes[1].set_xticks(range(4), ["Base", "2011 TyG", "2015 TyG", "Mean TyG"], rotation=20, ha="right")
    axes[1].set(ylabel="Calibration slope", title="B  Probability-scale updating")
    axes[1].legend(frameon=False, fontsize=7)
    selected = ["current_minus_remote_tyg", "mean_minus_remote_tyg", "current_minus_remote_fpg"]
    current = inc.loc[(inc["comparison"].isin(selected)) & (inc["metric"] == "delta_auc")].set_index("comparison").loc[selected]
    y = np.arange(len(current))[::-1]
    axes[2].errorbar(current["estimate"], y, xerr=[current["estimate"] - current["ci_low"], current["ci_high"] - current["estimate"]],
                     fmt="o", color=COLORS[0], capsize=4)
    axes[2].axvline(0, color="gray", ls="--")
    axes[2].set_yticks(y, ["2015 − 2011 TyG", "Mean − 2011 TyG", "2015 − 2011 FPG"])
    axes[2].set(xlabel="ΔAUC (95% CI)", title="C  Exposure updating")
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    save(fig, "Figure10_temporal_transport.png",
         "Complete-case temporal transport within CHARLS (training n=4,857; application n=2,330). Community bootstrap: 1,000 replicates. This is neither an independent cohort nor longitudinal external validation.")


def figure_nhanes_transport():
    d = pd.read_csv(TABLES / "charls_to_nhanes_transport_performance.csv")
    inc = pd.read_csv(TABLES / "charls_to_nhanes_transport_increments.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    models = ["base_fpg", "base_tyg", "clinical_fpg", "clinical_tyg"]
    for i, dataset in enumerate(["CHARLS_10fold_OOF", "NHANES_frozen_weighted"]):
        current = d.loc[(d["dataset"] == dataset) & d["model"].isin(models)].set_index("model").loc[models]
        axes[0].bar(np.arange(4) + (i - 0.5) * 0.36, current["auc"], 0.36, color=COLORS[i],
                    label="CHARLS 10-fold OOF" if i == 0 else "NHANES frozen weighted")
    axes[0].set_xticks(range(4), ["Base+FPG", "Base+TyG", "Clinical+FPG", "Clinical+TyG"], rotation=18, ha="right")
    axes[0].set(ylabel="Ordinary ROC AUC", title="A  Cross-sectional transport")
    axes[0].legend(frameon=False, fontsize=7)
    selected = ["base_tyg_minus_fpg", "clinical_tyg_minus_fpg", "clinical_fpg_tyg_minus_fpg"]
    current = inc.loc[(inc["comparison"].isin(selected)) & (inc["metric"] == "delta_auc")].set_index("comparison").loc[selected]
    y = np.arange(3)[::-1]
    axes[1].errorbar(current["estimate"], y, xerr=[current["estimate"] - current["ci_low"], current["ci_high"] - current["estimate"]],
                     fmt="o", color=COLORS[0], capsize=4)
    axes[1].axvline(0, color="gray", ls="--")
    axes[1].set_yticks(y, ["Base TyG−FPG", "Clinical TyG−FPG", "Clinical FPG+TyG−FPG"])
    axes[1].set(xlabel="Survey-weighted ΔAUC (95% CI)", title="B  Paired increments")
    models_cal = ["base_fpg", "base_tyg", "clinical_fpg", "clinical_tyg"]
    for i, dataset in enumerate(["NHANES_frozen_weighted", "NHANES_crossfit_recalibrated_weighted"]):
        current = d.loc[(d["dataset"] == dataset) & d["model"].isin(models_cal)].set_index("model").loc[models_cal]
        axes[2].bar(np.arange(4) + (i - 0.5) * 0.36, current["calibration_slope"], 0.36, color=COLORS[i],
                    label="Frozen" if i == 0 else "PSU cross-fit recalibrated")
    axes[2].axhline(1, color="gray", ls="--")
    axes[2].set_xticks(range(4), ["Base+FPG", "Base+TyG", "Clinical+FPG", "Clinical+TyG"], rotation=18, ha="right")
    axes[2].set(ylabel="Calibration slope", title="C  Model updating")
    axes[2].legend(frameon=False, fontsize=7)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    save(fig, "Figure11_CHARLS_to_NHANES_transport.png",
         "CHARLS training n=8,256; NHANES shared-feature complete cases n=10,325. Stratified PSU bootstrap with survey weights: 1,000 replicates. Cross-sectional transport only, not longitudinal external validation.")


def main():
    cohorts = available_cohorts()
    if not cohorts:
        raise RuntimeError("No completed supporting prediction cohorts")
    performance_table(cohorts)
    figure_auc(cohorts)
    figure_ipcw_increments(cohorts)
    figure_calibration(cohorts)
    figure_dca(cohorts)
    figure_temporal_transport()
    figure_nhanes_transport()
    expected = ["Figure6_supporting_prediction_auc.png", "Figure7_supporting_ipcw_increments.png",
                "Figure8_supporting_calibration.png", "Figure9_supporting_decision_curves.png",
                "Figure10_temporal_transport.png", "Figure11_CHARLS_to_NHANES_transport.png"]
    existing = [name for name in expected if (FIGURES / name).exists()]
    validation = {"completed_supporting_cohorts": cohorts, "figures": existing,
                  "tables": ["Table5_supporting_binary_prediction.csv", "Table5_supporting_binary_increments.csv",
                             "Table5_supporting_time_dependent_ipcw.csv"],
                  "source": "Verified 20-repeat outputs only; no pilot or V5 target values",
                  "ipcw_caution": "Binary evaluable sets contain no competing deaths or losses before each evaluation horizon; IPCW may coincide with ordinary mean-OOF estimates"}
    with open(LOGS / "supporting_prediction_outputs_validation.json", "w", encoding="utf-8") as f:
        json.dump(validation, f, ensure_ascii=False, indent=2)
    print(json.dumps(validation, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
