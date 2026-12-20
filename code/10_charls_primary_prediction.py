"""Run repeated, nested-imputation CHARLS strict-landmark prediction."""
import argparse
import json
import platform
import time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
import charls_prediction_utils as pu


def summarize_repeats(rows, group_columns):
    d = pd.DataFrame(rows)
    long = d.melt(id_vars=group_columns, var_name="metric", value_name="value")
    return (long.groupby(group_columns + ["metric"], dropna=False)["value"]
            .agg(repeat_mean="mean", repeat_sd="std", repeat_min="min",
                 repeat_q02_5=lambda x: x.quantile(0.025),
                 repeat_q97_5=lambda x: x.quantile(0.975), repeat_max="max",
                 repeats="count").reset_index())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--imputations", type=int, default=10)
    parser.add_argument("--tag", default="primary")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--community", action="store_true", help="Use shuffled stratified community-group folds")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--c", type=float, default=1.0)
    args = parser.parse_args()
    started = time.time()
    tables = pu.ROOT / "output" / "tables"
    logs = pu.ROOT / "output" / "logs"
    derived = pu.ROOT / "output" / "derived"
    for directory in (tables, logs, derived):
        directory.mkdir(parents=True, exist_ok=True)
    d = pu.prepare_data()
    specs = pu.model_specs(pilot=args.pilot)
    names = list(specs)
    y = d[pu.OUTCOME].to_numpy(dtype=int)
    predictions = np.full((args.repeats, len(d), len(names)), np.nan, dtype=np.float32)
    performance_rows, delta_rows, dca_rows, audit_rows, convergence_rows = [], [], [], [], []
    print(f"N={len(d)}, events={y.sum()}, models={len(names)}, repeats={args.repeats}, folds={args.folds}, imputations={args.imputations}", flush=True)
    for repeat in range(args.repeats):
        repeat_started = time.time()
        if args.community:
            splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=20261219 + repeat * 1009)
            split_iterator = splitter.split(d, y, d["communityID"])
        else:
            splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=20261219 + repeat * 1009)
            split_iterator = splitter.split(d, y)
        for fold, (train_idx, test_idx) in enumerate(split_iterator, start=1):
            seed = 20261219 + repeat * 100000 + fold * 100
            fold_pred, audits, convergence = pu.fit_fold(
                d.iloc[train_idx], d.iloc[test_idx], specs,
                args.imputations, seed, c=args.c,
            )
            for j, name in enumerate(names):
                predictions[repeat, test_idx, j] = fold_pred[name]
                convergence_rows.append({"repeat": repeat + 1, "fold": fold, "model": name, "nonconverged_imputations": convergence[name]})
            for row in audits:
                row.update({"repeat": repeat + 1, "fold": fold})
                audit_rows.append(row)
        assert np.isfinite(predictions[repeat]).all()
        repeat_predictions = {name: predictions[repeat, :, j].astype(float) for j, name in enumerate(names)}
        for name, p in repeat_predictions.items():
            performance_rows.append({"repeat": repeat + 1, "model": name, **pu.basic_metrics(y, p)})
        for name, (new, ref) in pu.comparisons().items():
            if new in repeat_predictions and ref in repeat_predictions:
                delta_rows.append({"repeat": repeat + 1, "comparison": name, **pu.delta_metrics(y, repeat_predictions[ref], repeat_predictions[new])})
        if not args.pilot:
            for row in pu.decision_curves(y, {k: repeat_predictions[k] for k in ["core_fpg", "enriched_fpg", "enriched_fpg_tyg_mean", "enriched_fpg_trajectory"]}):
                row["repeat"] = repeat + 1
                dca_rows.append(row)
        np.savez_compressed(
            derived / f"charls_{args.tag}_oof_predictions.npz",
            predictions=predictions, ids=d["ID"].to_numpy(dtype=str),
            communities=d["communityID"].to_numpy(dtype=str), outcome=y,
            model_names=np.array(names), completed_repeats=repeat + 1,
        )
        primary_auc = [r["auc"] for r in performance_rows if r["repeat"] == repeat + 1 and r["model"] == "enriched_fpg_tyg_mean"][0]
        print(f"Repeat {repeat + 1}/{args.repeats} finished in {time.time() - repeat_started:.1f}s; primary AUC={primary_auc:.4f}", flush=True)
    performance = pd.DataFrame(performance_rows)
    deltas = pd.DataFrame(delta_rows)
    performance.to_csv(tables / f"charls_{args.tag}_performance_by_repeat.csv", index=False, encoding="utf-8-sig")
    deltas.to_csv(tables / f"charls_{args.tag}_deltas_by_repeat.csv", index=False, encoding="utf-8-sig")
    # Direct, transparent aggregation; ranges are repeat distributions, not CIs.
    performance_summary = summarize_repeats(performance_rows, ["model"])
    delta_summary = summarize_repeats(delta_rows, ["comparison"])
    performance_summary["interval_note"] = "Distribution across repeated CV; not a 95% confidence interval"
    delta_summary["interval_note"] = "Distribution across repeated CV; not a 95% confidence interval"
    performance_summary.to_csv(tables / f"charls_{args.tag}_performance_summary.csv", index=False, encoding="utf-8-sig")
    delta_summary.to_csv(tables / f"charls_{args.tag}_deltas_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(audit_rows).to_csv(logs / f"charls_{args.tag}_imputation_audit.csv", index=False, encoding="utf-8-sig")
    convergence = pd.DataFrame(convergence_rows)
    convergence.to_csv(logs / f"charls_{args.tag}_convergence.csv", index=False, encoding="utf-8-sig")
    if dca_rows:
        pd.DataFrame(dca_rows).to_csv(tables / f"charls_{args.tag}_decision_curves_by_repeat.csv", index=False, encoding="utf-8-sig")
    if not args.pilot:
        mean_predictions = {name: predictions[:, :, j].mean(axis=0).astype(float) for j, name in enumerate(names)}
        boot_replicates, boot_summary = pu.cluster_bootstrap(
            y, mean_predictions, d["communityID"], pu.comparisons(), n_boot=args.bootstrap,
        )
        boot_replicates.to_csv(tables / f"charls_{args.tag}_community_bootstrap_replicates.csv", index=False, encoding="utf-8-sig")
        boot_summary.to_csv(tables / f"charls_{args.tag}_community_bootstrap_summary.csv", index=False, encoding="utf-8-sig")
        recal_rows = []
        for name in ["core_fpg", "enriched_fpg", "enriched_fpg_tyg_mean", "enriched_fpg_trajectory", "posthoc_no_renal_tyg_mean"]:
            recal = pu.crossfit_recalibration(y, mean_predictions[name], d["communityID"])
            recal_rows.append({"model": name, "stage": "before", **pu.basic_metrics(y, mean_predictions[name])})
            recal_rows.append({"model": name, "stage": "community_crossfit_recalibrated", **pu.basic_metrics(y, recal), "auc": pu.weighted_auc(y, mean_predictions[name])})
        pd.DataFrame(recal_rows).to_csv(tables / f"charls_{args.tag}_recalibration.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(pu.decision_curves(y, {k: mean_predictions[k] for k in ["core_fpg", "enriched_fpg", "enriched_fpg_tyg_mean", "enriched_fpg_trajectory"]})).to_csv(tables / f"charls_{args.tag}_decision_curves_mean_oof.csv", index=False, encoding="utf-8-sig")

    validation = {
        "analysis": "Five-year binary CMM prediction; ordinary ROC AUC, not time-dependent AUC",
        "n": len(d), "events": int(y.sum()), "communities": int(d["communityID"].nunique()),
        "repeats": args.repeats, "folds": args.folds, "imputations_per_fold": args.imputations,
        "validation_scheme": "shuffled stratified community-group CV" if args.community else "shuffled stratified individual-level CV",
        "models": names, "ridge_c": args.c, "mice_max_iter": 5,
        "all_oof_finite": bool(np.isfinite(predictions).all()),
        "all_missingness_resolved": bool(all(r["train_missing_after"] == 0 and r["test_missing_after"] == 0 for r in audit_rows)),
        "total_nonconverged_fits": int(convergence["nonconverged_imputations"].sum()),
        "strict_outcome_definition": "Incident CMM by 2018 or 2020; non-event requires valid 2020 assessment",
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
        "runtime_seconds": time.time() - started,
    }
    with open(logs / f"charls_{args.tag}_prediction_validation.json", "w", encoding="utf-8") as f:
        json.dump(validation, f, ensure_ascii=False, indent=2)
    print(performance_summary.loc[performance_summary["metric"] == "auc", ["model", "repeat_mean", "repeat_sd", "repeat_min", "repeat_max"]].to_string(index=False), flush=True)
    print("\nKey repeated-CV deltas (not confidence intervals):", flush=True)
    print(delta_summary.loc[(delta_summary["comparison"].isin(["enriched_minus_core", "mean_residual", "trajectory_residual"])) & (delta_summary["metric"] == "delta_auc")].to_string(index=False), flush=True)
    print(json.dumps(validation, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
