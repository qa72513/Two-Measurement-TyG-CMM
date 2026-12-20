"""Finalize the strict primary analysis from its complete 20-repeat OOF archive.

This avoids repeating cross-validation after a post-CV software compatibility
failure. All predictions, identifiers, outcomes and model names come from the
saved formal archive; no model is refitted and no result is substituted.
"""
import argparse
import importlib.util
import json
import platform
import time

import numpy as np
import pandas as pd
import sklearn

import charls_prediction_utils as pu


def load_primary_module():
    path = pu.ROOT / "code" / "10_charls_primary_prediction.py"
    spec = importlib.util.spec_from_file_location("primary_prediction", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--imputations", type=int, default=10)
    parser.add_argument("--c", type=float, default=1.0)
    args = parser.parse_args()
    started = time.time()
    primary = load_primary_module()
    tables = pu.ROOT / "output" / "tables"
    logs = pu.ROOT / "output" / "logs"
    derived = pu.ROOT / "output" / "derived"
    archive_path = derived / "charls_primary_oof_predictions.npz"
    archive = np.load(archive_path)
    completed = int(archive["completed_repeats"])
    if completed != args.repeats:
        raise RuntimeError(f"Archive has {completed}/{args.repeats} repeats")
    predictions = archive["predictions"].astype(float)
    names = archive["model_names"].astype(str).tolist()
    y = archive["outcome"].astype(int)
    communities = archive["communities"].astype(str)
    if not np.isfinite(predictions).all():
        raise RuntimeError("Non-finite values in formal OOF archive")
    specs = pu.model_specs(pilot=False)
    if names != list(specs):
        raise RuntimeError("Archived model order differs from frozen model specification")

    performance_rows, delta_rows, dca_rows = [], [], []
    for repeat in range(args.repeats):
        repeat_predictions = {name: predictions[repeat, :, j] for j, name in enumerate(names)}
        for name, p in repeat_predictions.items():
            performance_rows.append({"repeat": repeat + 1, "model": name, **pu.basic_metrics(y, p)})
        for name, (new, ref) in pu.comparisons().items():
            if new in repeat_predictions and ref in repeat_predictions:
                delta_rows.append({"repeat": repeat + 1, "comparison": name,
                                   **pu.delta_metrics(y, repeat_predictions[ref], repeat_predictions[new])})
        for row in pu.decision_curves(y, {k: repeat_predictions[k] for k in
                                          ["core_fpg", "enriched_fpg", "enriched_fpg_tyg_mean", "enriched_fpg_trajectory"]}):
            row["repeat"] = repeat + 1
            dca_rows.append(row)

    performance = pd.DataFrame(performance_rows)
    deltas = pd.DataFrame(delta_rows)
    performance.to_csv(tables / "charls_primary_performance_by_repeat.csv", index=False, encoding="utf-8-sig")
    deltas.to_csv(tables / "charls_primary_deltas_by_repeat.csv", index=False, encoding="utf-8-sig")
    performance_summary = primary.summarize_repeats(performance_rows, ["model"])
    delta_summary = primary.summarize_repeats(delta_rows, ["comparison"])
    performance_summary["interval_note"] = "Distribution across repeated CV; not a 95% confidence interval"
    delta_summary["interval_note"] = "Distribution across repeated CV; not a 95% confidence interval"
    performance_summary.to_csv(tables / "charls_primary_performance_summary.csv", index=False, encoding="utf-8-sig")
    delta_summary.to_csv(tables / "charls_primary_deltas_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dca_rows).to_csv(tables / "charls_primary_decision_curves_by_repeat.csv", index=False, encoding="utf-8-sig")

    audit = pd.read_csv(logs / "charls_primary_imputation_audit.csv")
    convergence = pd.read_csv(logs / "charls_primary_convergence.csv")
    expected_fits = args.repeats * args.folds * len(names)
    if len(audit) == 0 or len(convergence) != expected_fits:
        raise RuntimeError(f"Incomplete audit/convergence logs: audit={len(audit)}, convergence={len(convergence)}, expected={expected_fits}")

    mean_predictions = {name: predictions[:, :, j].mean(axis=0) for j, name in enumerate(names)}
    boot_replicates, boot_summary = pu.cluster_bootstrap(
        y, mean_predictions, communities, pu.comparisons(), n_boot=args.bootstrap,
    )
    boot_replicates.to_csv(tables / "charls_primary_community_bootstrap_replicates.csv", index=False, encoding="utf-8-sig")
    boot_summary.to_csv(tables / "charls_primary_community_bootstrap_summary.csv", index=False, encoding="utf-8-sig")
    recal_rows = []
    for name in ["core_fpg", "enriched_fpg", "enriched_fpg_tyg_mean", "enriched_fpg_trajectory", "posthoc_no_renal_tyg_mean"]:
        recal = pu.crossfit_recalibration(y, mean_predictions[name], communities)
        recal_rows.append({"model": name, "stage": "before", **pu.basic_metrics(y, mean_predictions[name])})
        recal_rows.append({"model": name, "stage": "community_crossfit_recalibrated",
                           **pu.basic_metrics(y, recal), "auc": pu.weighted_auc(y, mean_predictions[name])})
    pd.DataFrame(recal_rows).to_csv(tables / "charls_primary_recalibration.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pu.decision_curves(y, {k: mean_predictions[k] for k in
                                        ["core_fpg", "enriched_fpg", "enriched_fpg_tyg_mean", "enriched_fpg_trajectory"]})).to_csv(
        tables / "charls_primary_decision_curves_mean_oof.csv", index=False, encoding="utf-8-sig")

    validation = {
        "analysis": "Five-year binary CMM prediction; ordinary ROC AUC, not time-dependent AUC",
        "n": len(y), "events": int(y.sum()), "communities": int(len(np.unique(communities))),
        "repeats": args.repeats, "folds": args.folds, "imputations_per_fold": args.imputations,
        "validation_scheme": "shuffled stratified individual-level CV",
        "models": names, "ridge_c": args.c, "mice_max_iter": 5,
        "all_oof_finite": True,
        "all_missingness_resolved": bool((audit["train_missing_after"] == 0).all() and (audit["test_missing_after"] == 0).all()),
        "total_nonconverged_fits": int(convergence["nonconverged_imputations"].sum()),
        "strict_outcome_definition": "Incident CMM by 2018 or 2020; non-event requires valid 2020 assessment",
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
        "source_archive": archive_path.name,
        "resume_rule": "Post-CV finalization only; all 20 OOF repeats loaded without refitting",
        "runtime_seconds_finalization": time.time() - started,
    }
    if not validation["all_missingness_resolved"] or validation["total_nonconverged_fits"] != 0:
        raise RuntimeError("Formal validation flags did not pass")
    with open(logs / "charls_primary_prediction_validation.json", "w", encoding="utf-8") as f:
        json.dump(validation, f, ensure_ascii=False, indent=2)
    print(performance_summary.loc[performance_summary["metric"] == "auc",
                                  ["model", "repeat_mean", "repeat_sd", "repeat_min", "repeat_max"]].to_string(index=False))
    print(json.dumps(validation, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
