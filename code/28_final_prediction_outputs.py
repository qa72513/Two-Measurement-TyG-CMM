"""Final enriched-support and strict-primary prediction tables and figures.

Run again as long tasks finish. Only completed formal validation JSON files are
accepted; pilot files are never used. DCA bootstrap uses frozen mean OOF scores.
"""
from pathlib import Path
import importlib.util
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import charls_prediction_utils as pu

ROOT = pu.ROOT
OUT = ROOT / "output"
TABLES, FIGURES, LOGS, DERIVED = OUT / "tables", OUT / "figures", OUT / "logs", OUT / "derived"
spec = importlib.util.spec_from_file_location("support_outputs", ROOT / "code" / "26_supporting_prediction_outputs.py")
support = importlib.util.module_from_spec(spec)
spec.loader.exec_module(support)
save = support.save
calibration_bins = support.calibration_bins
COLORS = support.COLORS
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False})
PRIMARY_LABELS = {
    "core_fpg": "Core + FPG", "enriched_fpg": "Enriched + FPG",
    "enriched_fpg_tyg_mean": "Enriched + FPG + mean TyG",
    "enriched_fpg_tyg_2011": "Enriched + FPG + 2011 TyG",
    "enriched_fpg_tyg_2015": "Enriched + FPG + 2015 TyG",
    "enriched_fpg_tyg_change_adjusted": "Enriched + FPG + adjusted change",
    "enriched_fpg_trajectory": "Enriched + FPG + trajectory",
    "enriched_fpg_logtg_mean": "Enriched + FPG + mean log-TG",
    "enriched_fpg_mean_components": "Enriched + FPG + mean components",
    "enriched_fpg_two_logtg": "Enriched + FPG + two log-TG",
    "enriched_fpg_four_components": "Enriched + four components",
    "posthoc_no_renal_tyg_mean": "Post hoc no-renal + mean TyG",
}
COMPARISON_LABELS = {
    "enriched_minus_core": "Enriched − core",
    "mean_residual": "Mean TyG residual",
    "remote_residual": "2011 TyG residual",
    "current_residual": "2015 TyG residual",
    "change_residual": "Adjusted change residual",
    "trajectory_residual": "Trajectory residual",
    "current_minus_remote": "2015 − 2011 TyG",
    "logtg_mean_residual": "Mean log-TG residual",
    "mean_components_residual": "Mean components residual",
    "two_logtg_residual": "Two log-TG residual",
    "four_components_residual": "Four components residual",
    "posthoc_minus_frozen": "Post hoc − frozen",
}


def complete(validation_name):
    path = LOGS / validation_name
    if not path.exists():
        return False
    with open(path, encoding="utf-8") as f:
        value = json.load(f)
    return value.get("repeats") == 20 and value.get("all_oof_finite", True)


def load_archive(name):
    archive = np.load(DERIVED / name)
    assert int(archive["completed_repeats"]) == 20
    predictions = archive["predictions"].astype(float)
    assert np.isfinite(predictions).all()
    names = archive["model_names"].astype(str).tolist()
    return (archive["outcome"].astype(int), archive["communities"].astype(str), names,
            {model: predictions[:, :, j].mean(axis=0) for j, model in enumerate(names)})


def enriched_support():
    horizons = [h for h in ["2015", "2020"] if complete(f"charls_baseline{h}_enriched_prediction_validation.json")]
    if not horizons:
        return []
    performance, increments = [], []
    for horizon in horizons:
        tag = f"baseline{horizon}_enriched"
        with open(LOGS / f"charls_{tag}_prediction_validation.json", encoding="utf-8") as f:
            v = json.load(f)
        d = pd.read_csv(TABLES / f"charls_{tag}_performance_summary.csv")
        d.insert(0, "horizon", horizon)
        d["n"], d["events"], d["communities"] = v["n"], v["events"], v["communities"]
        d["validation"] = "20 × 10-fold individual CV; 10 training-fold imputations per fold"
        performance.append(d)
        inc = pd.read_csv(TABLES / f"charls_{tag}_bootstrap_summary.csv")
        inc.insert(0, "horizon", horizon)
        increments.append(inc)
    pd.concat(performance, ignore_index=True).to_csv(TABLES / "Table6_2011_enriched_supporting_performance.csv", index=False, encoding="utf-8-sig")
    pd.concat(increments, ignore_index=True).to_csv(TABLES / "Table6_2011_enriched_supporting_increments.csv", index=False, encoding="utf-8-sig")
    selected = ["core_clinical", "core_fpg", "core_tyg", "core_tyg_rcs", "enriched_fpg", "enriched_fpg_tyg", "enriched_fpg_tyg_rcs"]
    labels = {"core_clinical": "Core clinical", "core_fpg": "Core + FPG", "core_tyg": "Core + TyG",
              "core_tyg_rcs": "Core + nonlinear TyG", "enriched_fpg": "Enriched + FPG",
              "enriched_fpg_tyg": "Enriched + FPG + TyG", "enriched_fpg_tyg_rcs": "Enriched + FPG + nonlinear TyG"}
    fig, axes = plt.subplots(1, len(horizons), figsize=(5.3 * len(horizons), 4.4), squeeze=False)
    for ax, horizon in zip(axes[0], horizons):
        d = pd.read_csv(TABLES / f"charls_baseline{horizon}_enriched_performance_summary.csv")
        d = d.loc[(d["metric"] == "auc") & d["model"].isin(selected)].copy()
        d["model"] = pd.Categorical(d["model"], selected, ordered=True)
        d = d.sort_values("model")
        y = np.arange(len(d))[::-1]
        ax.errorbar(d["repeat_mean"], y, xerr=[d["repeat_mean"] - d["repeat_q02_5"], d["repeat_q97_5"] - d["repeat_mean"]],
                    fmt="o", color=COLORS[0], capsize=3)
        ax.set_yticks(y, [labels[m] for m in d["model"].astype(str)])
        ax.set(xlabel="Ordinary ROC AUC", title=f"2011 zero disease → {horizon}")
        ax.grid(axis="x", alpha=0.2)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    save(fig, "Figure12_2011_enriched_supporting_auc.png",
         "Supporting 2011 primary-prevention analyses. Points: 20-repeat means; bars: repeat-specific 2.5th–97.5th percentiles, not 95% CIs. Ten imputations were fitted within each training fold.")

    fig, axes = plt.subplots(1, len(horizons), figsize=(4.8 * len(horizons), 4.0), squeeze=False)
    dca_models = ["core_fpg", "core_tyg", "enriched_fpg", "enriched_fpg_tyg"]
    for ax, horizon in zip(axes[0], horizons):
        d = pd.read_csv(TABLES / f"charls_baseline{horizon}_enriched_dca.csv")
        for i, model in enumerate(["treat_all", "treat_none"] + dca_models):
            current = d.loc[d["model"] == model]
            ax.plot(current["threshold"], current["net_benefit"], "--" if model.startswith("treat") else "-",
                    lw=1.2, color="gray" if model.startswith("treat") else COLORS[i % len(COLORS)],
                    label=model.replace("_", " "))
        ax.axhline(0, color="black", lw=0.6)
        ax.set(xlabel="Risk threshold", ylabel="Net benefit", title=f"2011 zero disease → {horizon}")
        ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    save(fig, "Figure13_2011_enriched_supporting_dca.png",
         "Decision curves use 20-repeat mean OOF probabilities and the binary wave-specific endpoint. Supporting analyses, not substitutes for the strict two-measurement primary model.")
    return ["Figure12_2011_enriched_supporting_auc.png", "Figure13_2011_enriched_supporting_dca.png"]


def net_benefit_sorted(y, predictions, thresholds, weights, orders):
    y = np.asarray(y, dtype=int)
    weights = np.asarray(weights, dtype=float)
    total = weights.sum()
    odds = thresholds / (1 - thresholds)
    output = {"treat_all": np.average(y, weights=weights) - np.average(1 - y, weights=weights) * odds,
              "treat_none": np.zeros(len(thresholds))}
    for name, p in predictions.items():
        order = orders[name]
        sorted_p = p[order]
        k = np.searchsorted(-sorted_p, -thresholds, side="right")
        wy = weights[order] * y[order]
        wn = weights[order] * (1 - y[order])
        cy, cn = np.cumsum(wy), np.cumsum(wn)
        tp = np.where(k > 0, cy[np.maximum(k - 1, 0)], 0.0)
        fp = np.where(k > 0, cn[np.maximum(k - 1, 0)], 0.0)
        output[name] = tp / total - fp / total * odds
    return output


def dca_bootstrap(y, predictions, communities, thresholds, pairs, n_boot=1000):
    y = np.asarray(y, dtype=int)
    predictions = {k: np.asarray(v, dtype=float) for k, v in predictions.items()}
    orders = {k: np.argsort(-v, kind="stable") for k, v in predictions.items()}
    # Internal equivalence check against the established unweighted implementation.
    reference = pd.DataFrame(pu.decision_curves(y, predictions, thresholds))
    calculated = net_benefit_sorted(y, predictions, thresholds, np.ones(len(y)), orders)
    for model, values in calculated.items():
        expected = reference.loc[reference["model"] == model, "net_benefit"].to_numpy()
        assert np.max(np.abs(expected - values)) < 1e-12, model
    communities = np.asarray(communities).astype(str)
    unique = np.unique(communities)
    indices = {c: np.flatnonzero(communities == c) for c in unique}
    rng = np.random.default_rng(20261219)
    pair_names = list(pairs)
    replicates = np.full((n_boot, len(thresholds), len(pair_names)), np.nan)
    for b in range(n_boot):
        sampled = rng.integers(0, len(unique), len(unique))
        weights = np.zeros(len(y), dtype=float)
        for j in sampled:
            weights[indices[unique[j]]] += 1
        values = net_benefit_sorted(y, predictions, thresholds, weights, orders)
        for j, name in enumerate(pair_names):
            new, ref = pairs[name]
            replicates[b, :, j] = values[new] - values[ref]
        if (b + 1) % 200 == 0:
            print(f"DCA bootstrap {b + 1}/{n_boot}", flush=True)
    point_values = net_benefit_sorted(y, predictions, thresholds, np.ones(len(y)), orders)
    point_rows, summary_rows = [], []
    for model, values in point_values.items():
        point_rows.extend({"threshold": t, "model": model, "net_benefit": v} for t, v in zip(thresholds, values))
    for j, name in enumerate(pair_names):
        new, ref = pairs[name]
        estimate = point_values[new] - point_values[ref]
        for i, threshold in enumerate(thresholds):
            vals = replicates[:, i, j]
            summary_rows.append({"threshold": threshold, "comparison": name, "updated": new, "reference": ref,
                                 "delta_net_benefit": estimate[i], "ci_low": np.quantile(vals, 0.025),
                                 "ci_high": np.quantile(vals, 0.975), "bootstrap_valid_n": np.isfinite(vals).sum(),
                                 "method": "Community cluster percentile bootstrap of frozen 20-repeat mean OOF predictions"})
    return pd.DataFrame(point_rows), pd.DataFrame(summary_rows), replicates, pair_names


def primary_outputs():
    tags = [tag for tag in ["primary", "community"] if complete(f"charls_{tag}_prediction_validation.json")]
    if not tags:
        return []
    performance, increments = [], []
    for tag in tags:
        d = pd.read_csv(TABLES / f"charls_{tag}_performance_summary.csv")
        d.insert(0, "validation", tag)
        performance.append(d)
        inc = pd.read_csv(TABLES / f"charls_{tag}_community_bootstrap_summary.csv")
        inc.insert(0, "validation", tag)
        increments.append(inc)
    pd.concat(performance, ignore_index=True).to_csv(TABLES / "Table8_strict_primary_binary_performance.csv", index=False, encoding="utf-8-sig")
    pd.concat(increments, ignore_index=True).to_csv(TABLES / "Table8_strict_primary_binary_increments.csv", index=False, encoding="utf-8-sig")
    recalibration = []
    for tag in tags:
        path = TABLES / f"charls_{tag}_recalibration.csv"
        if path.exists():
            recal = pd.read_csv(path)
            recal.insert(0, "validation", tag)
            recalibration.append(recal)
    if recalibration:
        pd.concat(recalibration, ignore_index=True).to_csv(TABLES / "Table9_strict_primary_recalibration.csv", index=False, encoding="utf-8-sig")
    component_names = ["enriched_fpg", "enriched_fpg_logtg_mean", "enriched_fpg_mean_components",
                       "enriched_fpg_tyg_mean", "enriched_fpg_two_logtg", "enriched_fpg_four_components",
                       "posthoc_no_renal_tyg_mean"]
    component_table = pd.concat(performance, ignore_index=True)
    component_table = component_table.loc[component_table["model"].isin(component_names)]
    component_table.to_csv(TABLES / "Table10_components_and_posthoc_performance.csv", index=False, encoding="utf-8-sig")
    ipcw = []
    for tag in tags:
        path = TABLES / f"charls_{tag}_ipcw_bootstrap_summary.csv"
        if path.exists():
            d = pd.read_csv(path)
            d.insert(0, "validation", tag)
            ipcw.append(d)
    if ipcw:
        pd.concat(ipcw, ignore_index=True).to_csv(TABLES / "Table8_strict_primary_time_dependent_ipcw.csv", index=False, encoding="utf-8-sig")

    selected = ["core_fpg", "enriched_fpg", "enriched_fpg_tyg_2011", "enriched_fpg_tyg_2015",
                "enriched_fpg_tyg_mean", "enriched_fpg_trajectory", "posthoc_no_renal_tyg_mean"]
    fig, axes = plt.subplots(1, len(tags), figsize=(5.5 * len(tags), 4.5), squeeze=False)
    for ax, tag in zip(axes[0], tags):
        d = pd.read_csv(TABLES / f"charls_{tag}_performance_summary.csv")
        d = d.loc[(d["metric"] == "auc") & d["model"].isin(selected)].copy()
        d["model"] = pd.Categorical(d["model"], selected, ordered=True)
        d = d.sort_values("model")
        y = np.arange(len(d))[::-1]
        ax.errorbar(d["repeat_mean"], y, xerr=[d["repeat_mean"] - d["repeat_q02_5"], d["repeat_q97_5"] - d["repeat_mean"]],
                    fmt="o", color=COLORS[0], capsize=3)
        ax.set_yticks(y, [PRIMARY_LABELS[m] for m in d["model"].astype(str)])
        ax.set(xlabel="Ordinary ROC AUC", title="Individual 20 × 10-fold" if tag == "primary" else "Community-group 20 × 5-fold")
        ax.grid(axis="x", alpha=0.2)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    save(fig, "Figure14_strict_primary_auc.png",
         "Strict disease-free two-measurement landmark. Bars show repeat-specific 2.5th–97.5th percentiles, not 95% CIs. The post hoc no-renal candidate does not replace the frozen model.")

    inc = pd.read_csv(TABLES / "charls_primary_community_bootstrap_summary.csv")
    selected_comparisons = ["enriched_minus_core", "mean_residual", "trajectory_residual", "current_minus_remote", "posthoc_minus_frozen"]
    metrics = ["delta_auc", "delta_brier", "continuous_nri", "idi"]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5))
    for ax, metric in zip(axes.ravel(), metrics):
        d = inc.loc[(inc["comparison"].isin(selected_comparisons)) & (inc["metric"] == metric)].copy()
        d["comparison"] = pd.Categorical(d["comparison"], selected_comparisons, ordered=True)
        d = d.sort_values("comparison")
        y = np.arange(len(d))[::-1]
        ax.errorbar(d["estimate"], y, xerr=[d["estimate"] - d["ci_low"], d["ci_high"] - d["estimate"]],
                    fmt="o", color=COLORS[0], capsize=3)
        ax.axvline(0, color="gray", ls="--")
        ax.set_yticks(y, [COMPARISON_LABELS[m] for m in d["comparison"].astype(str)])
        ax.set(xlabel=f"{metric} (95% CI)", title=metric.replace("_", " ").upper())
        ax.grid(axis="x", alpha=0.2)
    fig.tight_layout(rect=[0, 0.055, 1, 1])
    save(fig, "Figure15_strict_primary_bootstrap_increments.png",
         "Primary random-CV mean OOF scores; 1,000 community cluster bootstrap replicates. Favorable directions: ΔAUC/NRI/IDI >0 and ΔBrier <0. Post hoc intervals do not account for candidate selection.")

    y, communities, names, predictions = load_archive("charls_primary_oof_predictions.npz")
    cal_models = ["core_fpg", "enriched_fpg", "enriched_fpg_tyg_mean"]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
    for ax, model in zip(axes, cal_models):
        for i, (stage, p) in enumerate([("Before", predictions[model]),
                                        ("Community cross-fit recalibrated", pu.crossfit_recalibration(y, predictions[model], communities))]):
            curve = calibration_bins(y, p)
            ax.plot(curve["predicted"], curve["observed"], marker="o", ms=3, color=COLORS[i], label=stage)
        upper = min(0.6, max(0.25, float(np.quantile(predictions[model], 0.995)) * 1.15))
        ax.plot([0, upper], [0, upper], color="gray", ls="--", lw=1)
        ax.set(xlim=(0, upper), ylim=(0, upper), xlabel="Mean predicted risk", ylabel="Observed event proportion",
               title=PRIMARY_LABELS[model])
        ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    save(fig, "Figure16_strict_primary_recalibration.png",
         "Decile calibration before and after five-fold community cross-fitted logistic recalibration of 20-repeat mean OOF predictions. Recalibration changes probability scale, not ranking or AUC.")

    dca_models = {name: predictions[name] for name in ["core_fpg", "enriched_fpg", "enriched_fpg_tyg_mean", "enriched_fpg_trajectory"]}
    thresholds = np.arange(0.01, 0.301, 0.005)
    pairs = {"enriched_minus_core": ("enriched_fpg", "core_fpg"),
             "mean_residual": ("enriched_fpg_tyg_mean", "enriched_fpg"),
             "trajectory_residual": ("enriched_fpg_trajectory", "enriched_fpg")}
    point, delta_summary, replicates, pair_names = dca_bootstrap(y, dca_models, communities, thresholds, pairs, 1000)
    point.to_csv(TABLES / "charls_primary_dca_mean_oof_verified.csv", index=False, encoding="utf-8-sig")
    delta_summary.to_csv(TABLES / "Table9_strict_primary_dca_bootstrap.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(DERIVED / "charls_primary_dca_bootstrap.npz", thresholds=thresholds,
                        comparisons=np.array(pair_names), delta_net_benefit=replicates)
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    for i, model in enumerate(["treat_all", "treat_none"] + list(dca_models)):
        d = point.loc[point["model"] == model]
        ax.plot(d["threshold"], d["net_benefit"], "--" if model.startswith("treat") else "-", lw=1.3,
                color="gray" if model.startswith("treat") else COLORS[i % len(COLORS)],
                label=model.replace("_", " "))
    ax.axhline(0, color="black", lw=0.6)
    ax.set(xlabel="Risk threshold", ylabel="Net benefit", title="Strict primary decision curves")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    save(fig, "Figure17_strict_primary_decision_curves.png",
         "Mean OOF probabilities; binary five-year CMM endpoint. Net benefit = TP/n − FP/n × threshold/(1−threshold). Curves do not establish clinical utility without prospective evaluation.")

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0), sharex=True)
    for ax, comparison in zip(axes, pair_names):
        d = delta_summary.loc[delta_summary["comparison"] == comparison]
        ax.plot(d["threshold"], d["delta_net_benefit"], color=COLORS[0], lw=1.5)
        ax.fill_between(d["threshold"], d["ci_low"], d["ci_high"], color=COLORS[0], alpha=0.18)
        ax.axhline(0, color="gray", ls="--")
        ax.set(xlabel="Risk threshold", ylabel="Δ net benefit", title=COMPARISON_LABELS[comparison])
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    save(fig, "Figure18_strict_primary_dca_uncertainty.png",
         "Paired difference in net benefit with 95% community cluster percentile intervals (1,000 replicates). Frozen mean OOF scores; intervals do not include model-refitting or post hoc selection uncertainty.")

    full = pd.read_csv(TABLES / "charls_primary_deltas_summary.csv")
    boot = pd.read_csv(TABLES / "charls_primary_community_bootstrap_summary.csv")
    blocks = ["hba1c", "lipids", "renal_uric_acid", "inflammation_hematology", "bp_pulse", "physical_psychological_function"]
    comparisons = [f"full_minus_ablate_{b}" for b in blocks]
    point = full.loc[(full["comparison"].isin(comparisons)) & (full["metric"] == "delta_auc")].set_index("comparison").loc[comparisons]
    interval = boot.loc[(boot["comparison"].isin(comparisons)) & (boot["metric"] == "delta_auc")].set_index("comparison").loc[comparisons]
    ablation_table = point.reset_index().merge(interval.reset_index(), on="comparison", suffixes=("_repeated_cv", "_community_bootstrap"))
    ablation_table["block"] = blocks
    ablation_table["direction"] = "Positive values favor the full frozen model over the block-ablated model"
    ablation_table.to_csv(TABLES / "Table9_strict_primary_ablation.csv", index=False, encoding="utf-8-sig")
    labels = ["HbA1c", "Lipids", "Renal/uric acid", "Inflammation/hematology", "BP/pulse", "Physical/psychological"]
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    y_pos = np.arange(6)[::-1]
    ax.barh(y_pos, point["repeat_mean"], color=COLORS[0], alpha=0.75, label="Repeated-CV mean")
    ax.errorbar(interval["estimate"], y_pos, xerr=[interval["estimate"] - interval["ci_low"], interval["ci_high"] - interval["estimate"]],
                fmt="o", color=COLORS[3], capsize=4, label="Mean OOF + bootstrap 95% CI")
    ax.axvline(0, color="gray", ls="--")
    ax.set_yticks(y_pos, labels)
    ax.set(xlabel="Full model − block-ablated model: ΔAUC", title="Clinical-block ablation")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    save(fig, "Figure19_strict_primary_ablation.png",
         "Positive values favor the full model. A block's lack of incremental discrimination is not evidence against biological or causal relevance. The frozen enriched model remains primary.")

    component_models = ["enriched_fpg", "enriched_fpg_logtg_mean", "enriched_fpg_mean_components",
                        "enriched_fpg_tyg_mean", "enriched_fpg_two_logtg", "enriched_fpg_four_components",
                        "posthoc_no_renal_tyg_mean"]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    for ax, tag in zip(axes, tags):
        d = pd.read_csv(TABLES / f"charls_{tag}_performance_summary.csv")
        d = d.loc[(d["metric"] == "auc") & d["model"].isin(component_models)].copy()
        d["model"] = pd.Categorical(d["model"], component_models, ordered=True)
        d = d.sort_values("model")
        y_pos = np.arange(len(d))[::-1]
        ax.errorbar(d["repeat_mean"], y_pos, xerr=[d["repeat_mean"] - d["repeat_q02_5"], d["repeat_q97_5"] - d["repeat_mean"]],
                    fmt="o", color=COLORS[0], capsize=3)
        ax.set_yticks(y_pos, [PRIMARY_LABELS[m] for m in d["model"].astype(str)])
        ax.set(xlabel="Ordinary ROC AUC", title="Individual CV" if tag == "primary" else "Community-group CV")
        ax.grid(axis="x", alpha=0.2)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    save(fig, "Figure20_components_and_posthoc_candidate.png",
         "Component decompositions and post hoc no-renal candidate. Bars are repeated-CV distributions, not 95% CIs. Candidate selection was data-driven; its apparent gain is exploratory and does not establish a TyG residual effect.")

    figures = ["Figure14_strict_primary_auc.png", "Figure15_strict_primary_bootstrap_increments.png",
               "Figure16_strict_primary_recalibration.png", "Figure17_strict_primary_decision_curves.png",
               "Figure18_strict_primary_dca_uncertainty.png", "Figure19_strict_primary_ablation.png",
               "Figure20_components_and_posthoc_candidate.png"]
    if ipcw:
        ipcw_all = pd.concat(ipcw, ignore_index=True)
        horizon = ipcw_all["horizon_years"].max()
        selected_ipcw = ["core_fpg", "enriched_fpg", "enriched_fpg_tyg_mean", "enriched_fpg_trajectory"]
        fig, axes = plt.subplots(1, len(ipcw), figsize=(5.2 * len(ipcw), 4.1), squeeze=False)
        for ax, (tag, d) in zip(axes[0], ipcw_all.groupby("validation", sort=False)):
            d = d.loc[(d["horizon_years"] == horizon) & (d["comparison"].isin(selected_ipcw)) &
                      (d["metric"] == "ipcw_auc") & (d["kind"] == "model_performance")].copy()
            d["comparison"] = pd.Categorical(d["comparison"], selected_ipcw, ordered=True)
            d = d.sort_values("comparison")
            y_pos = np.arange(len(d))[::-1]
            ax.errorbar(d["estimate"], y_pos, xerr=[d["estimate"] - d["ci_low"], d["ci_high"] - d["estimate"]],
                        fmt="o", color=COLORS[0], capsize=3)
            ax.set_yticks(y_pos, [PRIMARY_LABELS[m] for m in d["comparison"].astype(str)])
            ax.set(xlabel=f"IPCW cumulative/dynamic AUC at {horizon:g} years", title=tag)
            ax.grid(axis="x", alpha=0.2)
        fig.tight_layout(rect=[0, 0.10, 1, 1])
        save(fig, "Figure21_strict_primary_time_dependent_ipcw.png",
             "Midpoint wave-interval approximation; 1,000 community bootstrap replicates. Competing deaths and losses before the evaluation horizon are absent from the binary evaluable set. With no earlier censoring, IPCW values can equal mean-OOF binary estimates and are not independent additional validation.")
        figures.append("Figure21_strict_primary_time_dependent_ipcw.png")
    return figures


def ridge_outputs():
    path = LOGS / "charls_ridge_sensitivity_validation.json"
    if not path.exists():
        return
    perf = pd.read_csv(TABLES / "charls_ridge_sensitivity_performance.csv")
    edf = pd.read_csv(TABLES / "charls_ridge_sensitivity_effective_df_summary.csv")
    perf.to_csv(TABLES / "TableS_ridge_penalty_sensitivity.csv", index=False, encoding="utf-8-sig")
    edf.to_csv(TABLES / "TableS_ridge_effective_degrees_of_freedom.csv", index=False, encoding="utf-8-sig")
    auc = perf.loc[perf["metric"] == "auc"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for i, model in enumerate(auc["model"].unique()):
        d = auc.loc[auc["model"] == model].sort_values("C")
        axes[0].plot(d["C"], d["repeat_mean"], marker="o", color=COLORS[i], label=PRIMARY_LABELS[model])
        axes[0].fill_between(d["C"], d["repeat_q02_5"], d["repeat_q97_5"], color=COLORS[i], alpha=0.12)
    axes[0].set_xscale("log")
    axes[0].set(xlabel="Inverse ridge penalty C (log scale)", ylabel="Ordinary ROC AUC", title="A  Reduced-repeat CV sensitivity")
    axes[0].legend(frameon=False, fontsize=6.5)
    for i, model in enumerate(edf["model"].unique()):
        d = edf.loc[edf["model"] == model].sort_values("C")
        axes[1].plot(d["C"], d["effective_df_median"], marker="o", color=COLORS[i], label=PRIMARY_LABELS[model])
        axes[1].plot(d["C"], d["fitted_parameters"], color=COLORS[i], ls="--", lw=0.8)
    axes[1].set_xscale("log")
    axes[1].set(xlabel="Inverse ridge penalty C (log scale)", ylabel="Effective degrees of freedom", title="B  Effective model complexity")
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    save(fig, "FigureS1_ridge_penalty_sensitivity.png",
         "Sensitivity: 5 × 5-fold CV with 5 imputations per fold, not the frozen 20 × 10-fold primary analysis. Effective df uses 10 full-data imputations; dashed lines show fitted parameter counts.")


def main():
    figures = []
    figures.extend(enriched_support())
    figures.extend(primary_outputs())
    ridge_outputs()
    if (FIGURES / "FigureS1_ridge_penalty_sensitivity.png").exists():
        figures.append("FigureS1_ridge_penalty_sensitivity.png")
    validation = {"figures": figures, "enriched2015_complete": complete("charls_baseline2015_enriched_prediction_validation.json"),
                  "enriched2020_complete": complete("charls_baseline2020_enriched_prediction_validation.json"),
                  "primary_complete": complete("charls_primary_prediction_validation.json"),
                  "community_complete": complete("charls_community_prediction_validation.json"),
                  "ridge_complete": (LOGS / "charls_ridge_sensitivity_validation.json").exists(),
                  "source": "Completed formal outputs only; no pilot or V5 target values",
                  "dca_bootstrap": 1000 if (DERIVED / "charls_primary_dca_bootstrap.npz").exists() else 0}
    with open(LOGS / "final_prediction_outputs_validation.json", "w", encoding="utf-8") as f:
        json.dump(validation, f, ensure_ascii=False, indent=2)
    print(json.dumps(validation, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
