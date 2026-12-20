"""Enriched 2011 primary-prevention prediction at 4 and 9 years.

Uses repeated CV with training-fold-only imputation and ridge logistic models.
The binary wave-specific AUC is deliberately distinct from IPCW survival AUC.
"""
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


def prepare(horizon):
    d = pd.read_csv(ROOT / "output" / "derived" / "charls_2011_zero_disease_clinical.csv",
                    low_memory=False, dtype={"ID": str, "communityID": str})
    outcome = f"cmm_event_{horizon}"
    d = d.loc[d[outcome].notna()].copy().reset_index(drop=True)
    d[pu.OUTCOME] = d[outcome].astype(int)
    d["region_code"] = d["region"].map({"West": 0, "East": 1, "Central": 2, "Northeast": 3})
    d["smoking_code"] = d["smoking_status"].map({"never": 0, "former": 1, "current": 2})
    d["log_tg_2011"] = np.log(d["newtg"])
    d["log_fpg_2011"] = np.log(d["newglu"])
    knots = d["tyg_2011"].quantile([0.1, 0.5, 0.9]).to_numpy()
    d["tyg_2011_rcs"] = assoc.rcs(d["tyg_2011"], knots)
    core = ["newglu" if v == "bl_glu" else v for v in pu.CORE]
    clinical = ["newglu" if v == "bl_glu" else v for v in pu.ENRICHED]
    core_no_fpg = [v for v in core if v != "newglu"]
    specs = {
        "core_clinical": core_no_fpg,
        "core_fpg": core,
        "core_tyg": core_no_fpg + ["tyg_2011"],
        "core_logtg": core_no_fpg + ["log_tg_2011"],
        "core_crp": core_no_fpg + ["log_crp"],
        "core_fpg_tyg": core + ["tyg_2011"],
        "core_tyg_rcs": core_no_fpg + ["tyg_2011", "tyg_2011_rcs"],
        "enriched_clinical": [v for v in clinical if v != "newglu"],
        "enriched_fpg": clinical,
        "enriched_tyg": [v for v in clinical if v != "newglu"] + ["tyg_2011"],
        "enriched_logtg": [v for v in clinical if v != "newglu"] + ["log_tg_2011"],
        "enriched_fpg_tyg": clinical + ["tyg_2011"],
        "enriched_fpg_logtg": clinical + ["log_tg_2011"],
        "enriched_fpg_tyg_rcs": clinical + ["tyg_2011", "tyg_2011_rcs"],
    }
    sequential = []
    for block in ["hba1c", "lipids", "renal_uric_acid", "inflammation_hematology", "bp_pulse", "physical_psychological_function"]:
        sequential += pu.BLOCKS[block]
        specs[f"hierarchy_plus_{block}"] = core_no_fpg + sequential.copy()
    pairs = {
        "core_fpg_minus_clinical": ("core_fpg", "core_clinical"),
        "core_tyg_minus_clinical": ("core_tyg", "core_clinical"),
        "core_tyg_minus_fpg": ("core_tyg", "core_fpg"),
        "core_logtg_minus_fpg": ("core_logtg", "core_fpg"),
        "core_tyg_minus_crp": ("core_tyg", "core_crp"),
        "core_fpg_tyg_minus_fpg": ("core_fpg_tyg", "core_fpg"),
        "core_rcs_minus_linear": ("core_tyg_rcs", "core_tyg"),
        "enriched_minus_core": ("enriched_fpg", "core_fpg"),
        "enriched_tyg_residual": ("enriched_fpg_tyg", "enriched_fpg"),
        "enriched_logtg_residual": ("enriched_fpg_logtg", "enriched_fpg"),
        "enriched_rcs_residual": ("enriched_fpg_tyg_rcs", "enriched_fpg"),
        "enriched_rcs_minus_linear": ("enriched_fpg_tyg_rcs", "enriched_fpg_tyg"),
        "enriched_logtg_minus_tyg": ("enriched_fpg_logtg", "enriched_fpg_tyg"),
    }
    previous = "core_clinical"
    for block in ["hba1c", "lipids", "renal_uric_acid", "inflammation_hematology", "bp_pulse", "physical_psychological_function"]:
        current = f"hierarchy_plus_{block}"
        pairs[f"hierarchy_{block}_increment"] = (current, previous)
        previous = current
    pairs["hierarchy_fpg_increment"] = ("enriched_fpg", previous)
    selected = ["core_fpg", "core_tyg", "core_tyg_rcs", "enriched_fpg", "enriched_fpg_tyg", "enriched_fpg_tyg_rcs"]
    return d, specs, pairs, selected, outcome, knots


def summarize(rows, key):
    long = pd.DataFrame(rows).melt(id_vars=["repeat", key], var_name="metric", value_name="value")
    result = long.groupby([key, "metric"])["value"].agg(
        repeat_mean="mean", repeat_sd="std", repeat_min="min",
        repeat_q02_5=lambda x: x.quantile(0.025), repeat_q97_5=lambda x: x.quantile(0.975),
        repeat_max="max", repeats="count").reset_index()
    result["interval_note"] = "Repeated-CV distribution, not a 95% confidence interval"
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", choices=["2015", "2020"], required=True)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--imputations", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    started = time.time()
    d, specs, pairs, selected, outcome, knots = prepare(args.horizon)
    y = d[pu.OUTCOME].to_numpy(dtype=int)
    names = list(specs)
    predictions = np.full((args.repeats, len(d), len(names)), np.nan, dtype=np.float32)
    performance, deltas, audit, convergence = [], [], [], []
    tables, logs, derived = ROOT / "output" / "tables", ROOT / "output" / "logs", ROOT / "output" / "derived"
    tag = f"baseline{args.horizon}_enriched" + (f"_{args.tag}" if args.tag else "")
    print(f"{tag}: N={len(d)}, events={y.sum()}, models={len(names)}", flush=True)
    for repeat in range(args.repeats):
        tick = time.time()
        splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=20261219 + repeat * 2017)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(d, y), 1):
            pred, audits, conv = pu.fit_fold(d.iloc[train_idx], d.iloc[test_idx], specs, args.imputations,
                                             20261219 + repeat * 100000 + fold * 100)
            for j, name in enumerate(names):
                predictions[repeat, test_idx, j] = pred[name]
                convergence.append({"repeat": repeat + 1, "fold": fold, "model": name, "nonconverged": conv[name]})
            for row in audits:
                row.update({"repeat": repeat + 1, "fold": fold})
                audit.append(row)
        assert np.isfinite(predictions[repeat]).all()
        current = {name: predictions[repeat, :, j].astype(float) for j, name in enumerate(names)}
        for name, p in current.items():
            performance.append({"repeat": repeat + 1, "model": name, **pu.basic_metrics(y, p)})
        for label, (new, ref) in pairs.items():
            deltas.append({"repeat": repeat + 1, "comparison": label, **pu.delta_metrics(y, current[ref], current[new])})
        np.savez_compressed(derived / f"charls_{tag}_oof.npz", predictions=predictions,
                            ids=d["ID"].to_numpy(dtype=str), communities=d["communityID"].to_numpy(dtype=str),
                            outcome=y, model_names=np.array(names), completed_repeats=repeat + 1)
        print(f"Repeat {repeat + 1}/{args.repeats}: {time.time() - tick:.1f}s", flush=True)
    pd.DataFrame(performance).to_csv(tables / f"charls_{tag}_performance_by_repeat.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(deltas).to_csv(tables / f"charls_{tag}_deltas_by_repeat.csv", index=False, encoding="utf-8-sig")
    perf_summary, delta_summary = summarize(performance, "model"), summarize(deltas, "comparison")
    perf_summary.to_csv(tables / f"charls_{tag}_performance_summary.csv", index=False, encoding="utf-8-sig")
    delta_summary.to_csv(tables / f"charls_{tag}_deltas_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(audit).to_csv(logs / f"charls_{tag}_imputation_audit.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(convergence).to_csv(logs / f"charls_{tag}_convergence.csv", index=False, encoding="utf-8-sig")
    mean_predictions = {name: predictions[:, :, j].mean(axis=0).astype(float) for j, name in enumerate(names)}
    boot_reps, boot_summary = pu.cluster_bootstrap(y, mean_predictions, d["communityID"], pairs, args.bootstrap)
    boot_reps.to_csv(tables / f"charls_{tag}_bootstrap_replicates.csv", index=False, encoding="utf-8-sig")
    boot_summary.to_csv(tables / f"charls_{tag}_bootstrap_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pu.decision_curves(y, {name: mean_predictions[name] for name in selected},
                                    thresholds=np.arange(0.005, 0.201, 0.0025))).to_csv(
        tables / f"charls_{tag}_dca.csv", index=False, encoding="utf-8-sig")
    recal_rows = []
    for name in selected:
        recal = pu.crossfit_recalibration(y, mean_predictions[name], d["communityID"])
        recal_rows.append({"model": name, "stage": "before", **pu.basic_metrics(y, mean_predictions[name])})
        recal_rows.append({"model": name, "stage": "community_crossfit_recalibrated", **pu.basic_metrics(y, recal),
                           "auc": pu.weighted_auc(y, mean_predictions[name])})
    pd.DataFrame(recal_rows).to_csv(tables / f"charls_{tag}_recalibration.csv", index=False, encoding="utf-8-sig")
    validation = {
        "population": "2011 zero-disease supporting cohort", "horizon": args.horizon,
        "original_outcome": outcome, "n": len(d), "events": int(y.sum()),
        "communities": int(d["communityID"].nunique()), "repeats": args.repeats,
        "folds": args.folds, "imputations": args.imputations, "ridge_c": 1.0,
        "rcs_knots": knots.tolist(), "all_oof_finite": bool(np.isfinite(predictions).all()),
        "all_missingness_resolved": bool(all(r["train_missing_after"] == 0 and r["test_missing_after"] == 0 for r in audit)),
        "nonconverged_fits": int(pd.DataFrame(convergence)["nonconverged"].sum()),
        "estimand": "Binary wave-specific CMM prediction; ordinary ROC AUC, not time-dependent AUC",
        "runtime_seconds": time.time() - started,
    }
    with open(logs / f"charls_{tag}_prediction_validation.json", "w", encoding="utf-8") as f:
        json.dump(validation, f, ensure_ascii=False, indent=2)
    print(perf_summary.loc[perf_summary["metric"] == "auc", ["model", "repeat_mean", "repeat_sd", "repeat_min", "repeat_max"]].to_string(index=False))
    print(json.dumps(validation, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
