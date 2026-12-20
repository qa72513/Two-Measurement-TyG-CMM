"""IPCW time-dependent AUC and Brier for completed CHARLS OOF predictions.

CMM is the event of interest. Competing deaths and losses before the evaluation
time receive zero weight; participants known event-free at the administrative
horizon are controls. Censoring survival is re-estimated in each community
bootstrap replicate. Event times remain wave-interval midpoint approximations.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import charls_prediction_utils as pu

ROOT = pu.ROOT
OUT = ROOT / "output"


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "code" / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cr = load_module("cr", "17_charls_competing_risks.py")

CONFIGS = {
    "primary": ("strict", "charls_primary_oof_predictions.npz", "charls_primary_prediction_validation.json", [4.0, 5.0], "primary"),
    "community": ("strict", "charls_community_oof_predictions.npz", "charls_community_prediction_validation.json", [4.0, 5.0], "community"),
    "mixed": ("mixed", "charls_mixed_simple_oof.npz", "charls_mixed_simple_prediction_validation.json", [4.0, 5.0], "mixed_simple"),
    "baseline2015": ("baseline", "charls_baseline2015_enriched_oof.npz", "charls_baseline2015_enriched_prediction_validation.json", [3.0, 4.0], "baseline2015_enriched"),
    "baseline2015_simple": ("baseline", "charls_baseline2015_simple_oof.npz", "charls_baseline2015_simple_prediction_validation.json", [3.0, 4.0], "baseline2015_simple"),
    "baseline2020": ("baseline", "charls_baseline2020_enriched_oof.npz", "charls_baseline2020_enriched_prediction_validation.json", [8.0, 9.0], "baseline2020_enriched"),
    "baseline2020_simple": ("baseline", "charls_baseline2020_simple_oof.npz", "charls_baseline2020_simple_prediction_validation.json", [8.0, 9.0], "baseline2020_simple"),
}


def km_g_left(time, cause, evaluations, multiplicity=None):
    time = np.asarray(time, dtype=float)
    cause = np.asarray(cause, dtype=int)
    evaluations = np.asarray(evaluations, dtype=float)
    mult = np.ones(len(time), dtype=float) if multiplicity is None else np.asarray(multiplicity, dtype=float)
    censor_times = list(np.unique(time[cause == 0]))
    survival = 1.0
    mapped = {}
    for value in np.unique(evaluations):
        while censor_times and censor_times[0] < value:
            c = censor_times.pop(0)
            at_risk = mult[time >= c].sum()
            loss = mult[(time == c) & (cause == 0)].sum()
            if at_risk > 0 and loss > 0:
                survival *= 1 - loss / at_risk
        mapped[value] = max(survival, 1e-8)
    return np.asarray([mapped[value] for value in evaluations])


def ipcw_components(time, cause, horizon, multiplicity=None):
    time = np.asarray(time, dtype=float)
    cause = np.asarray(cause, dtype=int)
    mult = np.ones(len(time), dtype=float) if multiplicity is None else np.asarray(multiplicity, dtype=float)
    g_case = km_g_left(time, cause, time)
    g_horizon = km_g_left(time, cause, [horizon])[0]
    case = (cause == 1) & (time <= horizon)
    competing = (cause == 2) & (time <= horizon)
    control = (time >= horizon) & ~case & ~competing
    weights = np.zeros(len(time), dtype=float)
    weights[case] = 1 / g_case[case]
    weights[control] = 1 / g_horizon
    weights *= mult
    y = case.astype(int)
    return y, weights, mult, case, control


def metrics(time, cause, predictions, horizon, multiplicity=None):
    y, weights, mult, case, control = ipcw_components(time, cause, horizon, multiplicity)
    keep = weights > 0
    if len(np.unique(y[keep])) < 2:
        return {"ipcw_auc": np.nan, "ipcw_brier": np.nan}
    p = np.clip(np.asarray(predictions, dtype=float), 1e-6, 1 - 1e-6)
    auc = roc_auc_score(y[keep], p[keep], sample_weight=weights[keep])
    residual = np.where(case, (1 - p) ** 2, p ** 2)
    brier = np.sum(weights * residual) / np.sum(mult)
    return {"ipcw_auc": float(auc), "ipcw_brier": float(brier)}


def comparisons_for(config, names):
    if config in {"primary", "community"}:
        pairs = pu.comparisons()
    elif config in {"mixed", "baseline2015_simple", "baseline2020_simple"}:
        module = load_module("support", "14_charls_supporting_prediction.py")
        population = {"mixed": "mixed", "baseline2015_simple": "baseline2015", "baseline2020_simple": "baseline2020"}[config]
        pairs = module.prepare(population)[2]
    else:
        module = load_module("enriched", "19_charls_baseline_enriched_prediction.py")
        pairs = module.prepare(config.replace("baseline", ""))[2]
    return {label: pair for label, pair in pairs.items() if pair[0] in names and pair[1] in names}


def summarize_repeats(rows, keys):
    long = pd.DataFrame(rows).melt(id_vars=keys, var_name="metric", value_name="value")
    result = long.groupby(keys + ["metric"])["value"].agg(
        repeat_mean="mean", repeat_sd="std", repeat_min="min",
        repeat_q02_5=lambda x: x.quantile(0.025), repeat_q97_5=lambda x: x.quantile(0.975),
        repeat_max="max", repeats="count").reset_index()
    result["interval_note"] = "Repeated-CV distribution, not a 95% confidence interval"
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=list(CONFIGS), required=True)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    started = time.time()
    population, npz_name, validation_name, horizons, tag = CONFIGS[args.config]
    with open(OUT / "logs" / validation_name, encoding="utf-8") as f:
        source_validation = json.load(f)
    expected_repeats = source_validation["repeats"]
    archive = np.load(OUT / "derived" / npz_name)
    completed = int(archive["completed_repeats"])
    if completed != expected_repeats:
        raise RuntimeError(f"Only {completed}/{expected_repeats} repeats are complete; survival metrics require the final OOF archive")
    predictions = archive["predictions"].astype(float)
    names = archive["model_names"].astype(str).tolist()
    ids = archive["ids"].astype(str)
    outcome = archive["outcome"].astype(int)
    communities = archive["communities"].astype(str)
    d, _ = cr.prepare_population(population)
    survival = d[["ID", "time", "cause"]].copy()
    aligned = pd.DataFrame({"ID": ids}).merge(survival, on="ID", how="left", validate="one_to_one")
    if aligned[["time", "cause"]].isna().any().any():
        raise RuntimeError("OOF IDs could not be aligned completely to competing-risk times")
    time_values = aligned["time"].to_numpy(dtype=float)
    cause = aligned["cause"].to_numpy(dtype=int)
    if not np.isfinite(predictions).all():
        raise RuntimeError("Non-finite OOF predictions")
    pairs = comparisons_for(args.config, names)
    rows, mean_rows = [], []
    horizon_counts = []
    mean_predictions = {}
    for horizon in horizons:
        _, _, _, case, control = ipcw_components(time_values, cause, horizon)
        horizon_counts.append({
            "horizon_years": horizon,
            "cmm_events_before_horizon": int(case.sum()),
            "competing_deaths_before_horizon": int(((cause == 2) & (time_values <= horizon)).sum()),
            "censored_before_horizon": int(((cause == 0) & (time_values < horizon)).sum()),
            "controls_at_horizon": int(control.sum()),
        })
        for j, name in enumerate(names):
            for repeat in range(expected_repeats):
                rows.append({"horizon_years": horizon, "repeat": repeat + 1, "model": name,
                             **metrics(time_values, cause, predictions[repeat, :, j], horizon)})
            mean_predictions[name] = predictions[:, :, j].mean(axis=0)
            mean_rows.append({"horizon_years": horizon, "model": name,
                              **metrics(time_values, cause, mean_predictions[name], horizon)})
    performance = summarize_repeats(rows, ["horizon_years", "model"])
    tables = OUT / "tables"
    pd.DataFrame(rows).to_csv(tables / f"charls_{tag}_ipcw_by_repeat.csv", index=False, encoding="utf-8-sig")
    performance.to_csv(tables / f"charls_{tag}_ipcw_performance_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(mean_rows).to_csv(tables / f"charls_{tag}_ipcw_mean_oof_performance.csv", index=False, encoding="utf-8-sig")
    unique_communities = np.unique(communities)
    community_index = {c: np.flatnonzero(communities == c) for c in unique_communities}
    rng = np.random.default_rng(20261219)
    replicate_rows, summary_rows = [], []
    for b in range(args.bootstrap):
        sampled = rng.integers(0, len(unique_communities), len(unique_communities))
        mult = np.zeros(len(ids), dtype=float)
        for j in sampled:
            mult[community_index[unique_communities[j]]] += 1
        if mult.sum() == 0:
            continue
        replicate = {"bootstrap": b + 1}
        for horizon in horizons:
            values = {name: metrics(time_values, cause, mean_predictions[name], horizon, mult) for name in names}
            for name, result in values.items():
                for metric, value in result.items():
                    replicate[f"{horizon}__{name}__{metric}"] = value
            for label, (new, ref) in pairs.items():
                for metric in ["ipcw_auc", "ipcw_brier"]:
                    replicate[f"{horizon}__{label}__delta_{metric}"] = values[new][metric] - values[ref][metric]
        replicate_rows.append(replicate)
        if (b + 1) % 100 == 0:
            print(f"Bootstrap {b + 1}/{args.bootstrap}", flush=True)
    replicates = pd.DataFrame(replicate_rows)
    replicates.to_csv(tables / f"charls_{tag}_ipcw_bootstrap_replicates.csv", index=False, encoding="utf-8-sig")
    for horizon in horizons:
        for name in names:
            point = metrics(time_values, cause, mean_predictions[name], horizon)
            for metric, value in point.items():
                col = f"{horizon}__{name}__{metric}"
                vals = replicates[col].dropna()
                summary_rows.append({"horizon_years": horizon, "comparison": name, "metric": metric,
                                     "estimate": value, "ci_low": vals.quantile(0.025), "ci_high": vals.quantile(0.975),
                                     "bootstrap_valid_n": len(vals), "kind": "model_performance"})
        values = {name: metrics(time_values, cause, mean_predictions[name], horizon) for name in names}
        for label, (new, ref) in pairs.items():
            for metric in ["ipcw_auc", "ipcw_brier"]:
                col = f"{horizon}__{label}__delta_{metric}"
                vals = replicates[col].dropna()
                summary_rows.append({"horizon_years": horizon, "comparison": label, "metric": f"delta_{metric}",
                                     "estimate": values[new][metric] - values[ref][metric],
                                     "ci_low": vals.quantile(0.025), "ci_high": vals.quantile(0.975),
                                     "bootstrap_valid_n": len(vals), "kind": "paired_increment"})
    summary = pd.DataFrame(summary_rows)
    summary["method"] = "Community cluster percentile bootstrap; censoring KM re-estimated within each replicate"
    summary.to_csv(tables / f"charls_{tag}_ipcw_bootstrap_summary.csv", index=False, encoding="utf-8-sig")
    validation = {
        "source": npz_name, "source_repeats": completed, "n": len(ids), "events_binary": int(outcome.sum()),
        "cmm_events_survival": int((cause == 1).sum()), "competing_deaths": int((cause == 2).sum()),
        "horizons_years": horizons, "horizon_counts": horizon_counts, "bootstrap": args.bootstrap, "communities": len(unique_communities),
        "estimand": "Cumulative/dynamic IPCW AUC and Brier for CMM using midpoint interval-approximated times",
        "control_rule": "Known CMM-free at horizon included; competing death or censoring before horizon receives zero weight; horizon-time non-events included",
        "censoring": "Left-continuous Kaplan-Meier censoring distribution; re-estimated in each bootstrap replicate",
        "distinction": "These are time-dependent metrics, unlike the ordinary binary ROC AUC and Brier reported separately",
        "runtime_seconds": time.time() - started,
    }
    with open(OUT / "logs" / f"charls_{tag}_ipcw_validation.json", "w", encoding="utf-8") as f:
        json.dump(validation, f, ensure_ascii=False, indent=2)
    print(summary.loc[summary["comparison"].isin(["enriched_fpg", "enriched_fpg_tyg_mean", "enriched_fpg_tyg", "enriched_fpg_tyg_rcs", "mean_residual", "enriched_tyg_residual", "enriched_rcs_residual"])].to_string(index=False), flush=True)
    print(json.dumps(validation, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
