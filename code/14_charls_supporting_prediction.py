"""Repeated-CV prediction in CHARLS baseline-zero and mixed landmark cohorts."""
import argparse
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import charls_prediction_utils as pu
import importlib.util

ROOT = pu.ROOT
spec = importlib.util.spec_from_file_location("assoc", ROOT / "code" / "11_charls_associations.py")
assoc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assoc)


def prepare(population):
    if population == "mixed":
        d = pd.read_csv(ROOT / "output" / "derived" / "charls_mixed_landmark_clinical.csv", low_memory=False, dtype={"ID": str, "communityID": str})
        outcome = "cmm_event_5y"
    else:
        d = pd.read_csv(ROOT / "output" / "derived" / "charls_2011_zero_disease_clinical.csv", low_memory=False, dtype={"ID": str, "communityID": str})
        outcome = "cmm_event_" + population.replace("baseline", "")
    d = d.loc[d[outcome].notna()].copy().reset_index(drop=True)
    d[pu.OUTCOME] = d[outcome].astype(int)
    d["region_code"] = d["region"].map({"West": 0, "East": 1, "Central": 2, "Northeast": 3})
    d["smoking_code"] = d["smoking_status"].map({"never": 0, "former": 1, "current": 2})
    if population == "mixed":
        base = assoc.DEMO + ["disease_count_2015"]
        d["trajectory_code"] = d["tyg_trajectory"].map({"stable_low": 0, "decreasing": 1, "increasing": 2, "stable_high": 3})
        specs = {
            "base": base,
            "base_remote_tyg": base + ["tyg_2011"],
            "base_current_tyg": base + ["tyg_2015"],
            "base_mean_tyg": base + ["tyg_mean"],
            "base_change_adjusted": base + ["tyg_2011", "tyg_change"],
            "base_trajectory": base + ["trajectory_code"],
            "base_fpg": base + ["bl_glu"],
            "base_crp": base + ["log_crp"],
            "base_fpg_mean_tyg": base + ["bl_glu", "tyg_mean"],
        }
        pairs = {
            "remote_minus_base": ("base_remote_tyg", "base"),
            "current_minus_base": ("base_current_tyg", "base"),
            "mean_minus_base": ("base_mean_tyg", "base"),
            "change_minus_base": ("base_change_adjusted", "base"),
            "trajectory_minus_base": ("base_trajectory", "base"),
            "current_minus_remote": ("base_current_tyg", "base_remote_tyg"),
            "current_minus_fpg": ("base_current_tyg", "base_fpg"),
            "mean_minus_fpg": ("base_mean_tyg", "base_fpg"),
        }
        selected = ["base", "base_fpg", "base_remote_tyg", "base_current_tyg", "base_mean_tyg", "base_trajectory"]
    else:
        base = assoc.DEMO
        d["log_tg_2011"] = np.log(d["newtg"])
        knots = d["tyg_2011"].quantile([0.1, 0.5, 0.9]).to_numpy()
        d["tyg_2011_rcs"] = assoc.rcs(d["tyg_2011"], knots)
        specs = {
            "base": base,
            "base_fpg": base + ["newglu"],
            "base_tyg": base + ["tyg_2011"],
            "base_logtg": base + ["log_tg_2011"],
            "base_crp": base + ["log_crp"],
            "base_fpg_tyg": base + ["newglu", "tyg_2011"],
            "base_tyg_rcs": base + ["tyg_2011", "tyg_2011_rcs"],
        }
        pairs = {
            "fpg_minus_base": ("base_fpg", "base"),
            "tyg_minus_base": ("base_tyg", "base"),
            "tyg_minus_fpg": ("base_tyg", "base_fpg"),
            "logtg_minus_fpg": ("base_logtg", "base_fpg"),
            "crp_minus_base": ("base_crp", "base"),
            "fpg_tyg_minus_fpg": ("base_fpg_tyg", "base_fpg"),
            "nonlinear_minus_fpg": ("base_tyg_rcs", "base_fpg"),
            "nonlinear_minus_linear": ("base_tyg_rcs", "base_tyg"),
        }
        selected = ["base", "base_fpg", "base_tyg", "base_tyg_rcs"]
    return d, specs, pairs, selected, outcome


def summarize(rows, key):
    long = pd.DataFrame(rows).melt(id_vars=["repeat", key], var_name="metric", value_name="value")
    result = long.groupby([key, "metric"])["value"].agg(repeat_mean="mean", repeat_sd="std", repeat_min="min", repeat_q02_5=lambda x: x.quantile(0.025), repeat_q97_5=lambda x: x.quantile(0.975), repeat_max="max", repeats="count").reset_index()
    result["interval_note"] = "Repeated-CV distribution, not a 95% confidence interval"
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--population", choices=["mixed", "baseline2015", "baseline2018", "baseline2020"], required=True)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--imputations", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    started = time.time()
    d, specs, pairs, selected, original_outcome = prepare(args.population)
    y = d[pu.OUTCOME].to_numpy(dtype=int)
    names = list(specs)
    predictions = np.full((args.repeats, len(d), len(names)), np.nan, dtype=np.float32)
    performance, deltas, audit, convergence = [], [], [], []
    tables, logs, derived = ROOT / "output" / "tables", ROOT / "output" / "logs", ROOT / "output" / "derived"
    print(f"{args.population}: N={len(d)}, events={y.sum()}, models={len(names)}", flush=True)
    for repeat in range(args.repeats):
        tick = time.time()
        splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=20261219 + repeat * 2017)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(d, y), 1):
            pred, audits, conv = pu.fit_fold(d.iloc[train_idx], d.iloc[test_idx], specs, args.imputations, 20261219 + repeat * 100000 + fold * 100)
            for j, name in enumerate(names):
                predictions[repeat, test_idx, j] = pred[name]
                convergence.append({"repeat": repeat + 1, "fold": fold, "model": name, "nonconverged": conv[name]})
            for row in audits:
                row.update({"repeat": repeat + 1, "fold": fold})
                audit.append(row)
        current = {name: predictions[repeat, :, j].astype(float) for j, name in enumerate(names)}
        for name, p in current.items():
            performance.append({"repeat": repeat + 1, "model": name, **pu.basic_metrics(y, p)})
        for label, (new, ref) in pairs.items():
            deltas.append({"repeat": repeat + 1, "comparison": label, **pu.delta_metrics(y, current[ref], current[new])})
        np.savez_compressed(derived / f"charls_{args.population}_simple_oof.npz", predictions=predictions, ids=d["ID"].to_numpy(dtype=str), communities=d["communityID"].to_numpy(dtype=str), outcome=y, model_names=np.array(names), completed_repeats=repeat + 1)
        print(f"Repeat {repeat + 1}/{args.repeats}: {time.time() - tick:.1f}s", flush=True)
    pd.DataFrame(performance).to_csv(tables / f"charls_{args.population}_simple_performance_by_repeat.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(deltas).to_csv(tables / f"charls_{args.population}_simple_deltas_by_repeat.csv", index=False, encoding="utf-8-sig")
    perf_summary = summarize(performance, "model")
    delta_summary = summarize(deltas, "comparison")
    perf_summary.to_csv(tables / f"charls_{args.population}_simple_performance_summary.csv", index=False, encoding="utf-8-sig")
    delta_summary.to_csv(tables / f"charls_{args.population}_simple_deltas_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(audit).to_csv(logs / f"charls_{args.population}_simple_imputation_audit.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(convergence).to_csv(logs / f"charls_{args.population}_simple_convergence.csv", index=False, encoding="utf-8-sig")
    mean_predictions = {name: predictions[:, :, j].mean(axis=0).astype(float) for j, name in enumerate(names)}
    boot_reps, boot_summary = pu.cluster_bootstrap(y, mean_predictions, d["communityID"], pairs, args.bootstrap)
    boot_reps.to_csv(tables / f"charls_{args.population}_simple_bootstrap_replicates.csv", index=False, encoding="utf-8-sig")
    boot_summary.to_csv(tables / f"charls_{args.population}_simple_bootstrap_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pu.decision_curves(y, {name: mean_predictions[name] for name in selected})).to_csv(tables / f"charls_{args.population}_simple_dca.csv", index=False, encoding="utf-8-sig")
    recal_rows = []
    for name in selected:
        recal = pu.crossfit_recalibration(y, mean_predictions[name], d["communityID"])
        recal_rows.append({"model": name, "stage": "before", **pu.basic_metrics(y, mean_predictions[name])})
        recal_rows.append({"model": name, "stage": "community_crossfit_recalibrated", **pu.basic_metrics(y, recal), "auc": pu.weighted_auc(y, mean_predictions[name])})
    pd.DataFrame(recal_rows).to_csv(tables / f"charls_{args.population}_simple_recalibration.csv", index=False, encoding="utf-8-sig")
    validation = {"population": args.population, "original_outcome": original_outcome, "n": len(d), "events": int(y.sum()), "communities": int(d["communityID"].nunique()), "repeats": args.repeats, "folds": args.folds, "imputations": args.imputations, "all_oof_finite": bool(np.isfinite(predictions).all()), "nonconverged_fits": int(pd.DataFrame(convergence)["nonconverged"].sum()), "estimand": "Binary wave-specific CMM prediction; ordinary ROC AUC, not time-dependent AUC", "runtime_seconds": time.time() - started}
    with open(logs / f"charls_{args.population}_simple_prediction_validation.json", "w", encoding="utf-8") as f:
        json.dump(validation, f, ensure_ascii=False, indent=2)
    print(perf_summary.loc[perf_summary["metric"] == "auc", ["model", "repeat_mean", "repeat_sd", "repeat_min", "repeat_max"]].to_string(index=False))
    print(json.dumps(validation, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
