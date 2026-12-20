"""Ridge-penalty and effective-degree-of-freedom sensitivity for strict CHARLS.

The CV sensitivity is deliberately smaller than the frozen 20 × 10-fold primary
analysis and is labelled as such. Imputation remains training-fold only.
"""
import argparse
import json
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.exceptions import ConvergenceWarning
import charls_prediction_utils as pu

ROOT = pu.ROOT
OUT = ROOT / "output"
TABLES, LOGS, DERIVED = OUT / "tables", OUT / "logs", OUT / "derived"


def effective_df(estimator, x, y, c):
    features = estimator.named_steps["features"]
    model = estimator.named_steps["model"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(x, y)
    nonconverged = int(any(issubclass(w.category, ConvergenceWarning) for w in caught))
    transformed = np.asarray(features.transform(x), dtype=float)
    design = np.column_stack([np.ones(len(transformed)), transformed])
    probability = np.clip(model.predict_proba(transformed)[:, 1], 1e-8, 1 - 1e-8)
    w = probability * (1 - probability)
    fisher = design.T @ (design * w[:, None])
    penalty = np.eye(design.shape[1]) / c
    penalty[0, 0] = 0.0
    edf = float(np.trace(np.linalg.solve(fisher + penalty, fisher)))
    return {"effective_df_including_intercept": edf, "fitted_parameters_including_intercept": design.shape[1],
            "nonconverged": nonconverged}


def summarize(rows):
    long = pd.DataFrame(rows).melt(id_vars=["C", "repeat", "model"], var_name="metric", value_name="value")
    result = long.groupby(["C", "model", "metric"])["value"].agg(
        repeat_mean="mean", repeat_sd="std", repeat_min="min",
        repeat_q02_5=lambda x: x.quantile(0.025), repeat_q97_5=lambda x: x.quantile(0.975),
        repeat_max="max", repeats="count").reset_index()
    result["interval_note"] = "Reduced-repeat sensitivity distribution, not a 95% confidence interval"
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--imputations", type=int, default=5)
    parser.add_argument("--edf-imputations", type=int, default=10)
    parser.add_argument("--c-values", default="0.03,0.1,0.3,1,3,10")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    started = time.time()
    c_values = [float(x) for x in args.c_values.split(",")]
    d = pu.prepare_data()
    all_specs = pu.model_specs()
    specs = {name: all_specs[name] for name in ["core_fpg", "enriched_fpg", "enriched_fpg_tyg_mean"]}
    names, y = list(specs), d[pu.OUTCOME].to_numpy(dtype=int)
    predictions = np.full((len(c_values), args.repeats, len(d), len(names)), np.nan, dtype=np.float32)
    rows, audits, convergence = [], [], []
    for ci, c in enumerate(c_values):
        for repeat in range(args.repeats):
            tick = time.time()
            splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=20261219 + repeat * 1009)
            for fold, (train_idx, test_idx) in enumerate(splitter.split(d, y), 1):
                pred, audit, conv = pu.fit_fold(d.iloc[train_idx], d.iloc[test_idx], specs, args.imputations,
                                                20261219 + repeat * 100000 + fold * 100, c=c)
                for j, name in enumerate(names):
                    predictions[ci, repeat, test_idx, j] = pred[name]
                    convergence.append({"C": c, "repeat": repeat + 1, "fold": fold, "model": name,
                                        "nonconverged": conv[name]})
                for row in audit:
                    row.update({"C": c, "repeat": repeat + 1, "fold": fold})
                    audits.append(row)
            for j, name in enumerate(names):
                rows.append({"C": c, "repeat": repeat + 1, "model": name,
                             **pu.basic_metrics(y, predictions[ci, repeat, :, j])})
            print(f"C={c:g}; repeat {repeat + 1}/{args.repeats}: {time.time() - tick:.1f}s", flush=True)
    suffix = f"_{args.tag}" if args.tag else ""
    tag = f"charls_ridge_sensitivity{suffix}"
    summary = summarize(rows)
    summary.to_csv(TABLES / f"{tag}_performance.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(TABLES / f"{tag}_by_repeat.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(audits).to_csv(LOGS / f"{tag}_imputation_audit.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(convergence).to_csv(LOGS / f"{tag}_convergence.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(DERIVED / f"{tag}_oof.npz", predictions=predictions, C=np.array(c_values),
                        model_names=np.array(names), ids=d["ID"].astype(str).to_numpy(), outcome=y,
                        completed_repeats=args.repeats)

    union = list(dict.fromkeys(v for features in specs.values() for v in features))
    edf_rows = []
    for imputation in range(args.edf_imputations):
        imputer = IterativeImputer(random_state=20271219 + imputation, max_iter=5, sample_posterior=True,
                                   initial_strategy="median", skip_complete=True, tol=1e-3)
        full = pu.clean_imputed(pd.DataFrame(imputer.fit_transform(d[union]), columns=union, index=d.index))
        assert np.isfinite(full.to_numpy()).all()
        for c in c_values:
            for name, features in specs.items():
                estimator = pu.make_estimator(features, pu.CATEGORICAL, c=c)
                result = effective_df(estimator, full[features], y, c)
                edf_rows.append({"imputation": imputation + 1, "C": c, "model": name, **result})
    edf = pd.DataFrame(edf_rows)
    edf.to_csv(TABLES / f"{tag}_effective_df_by_imputation.csv", index=False, encoding="utf-8-sig")
    edf_summary = edf.groupby(["C", "model"]).agg(
        effective_df_median=("effective_df_including_intercept", "median"),
        effective_df_min=("effective_df_including_intercept", "min"),
        effective_df_max=("effective_df_including_intercept", "max"),
        fitted_parameters=("fitted_parameters_including_intercept", "first"),
        imputations=("imputation", "count"), nonconverged=("nonconverged", "sum")).reset_index()
    edf_summary["note"] = "Full-data descriptive effective-df calculation; not a validation performance estimate"
    edf_summary.to_csv(TABLES / f"{tag}_effective_df_summary.csv", index=False, encoding="utf-8-sig")
    validation = {"n": len(d), "events": int(y.sum()), "models": names, "C_values": c_values,
                  "cv_repeats": args.repeats, "cv_folds": args.folds, "imputations_per_fold": args.imputations,
                  "edf_imputations": args.edf_imputations, "all_oof_finite": bool(np.isfinite(predictions).all()),
                  "all_missingness_resolved": bool(all(r["train_missing_after"] == 0 and r["test_missing_after"] == 0 for r in audits)),
                  "cv_nonconverged": int(pd.DataFrame(convergence)["nonconverged"].sum()),
                  "edf_nonconverged": int(edf["nonconverged"].sum()),
                  "role": "Reduced-repeat sensitivity analysis; frozen primary remains C=1 with 20 × 10-fold CV",
                  "runtime_seconds": time.time() - started}
    with open(LOGS / f"{tag}_validation.json", "w", encoding="utf-8") as f:
        json.dump(validation, f, ensure_ascii=False, indent=2)
    print(summary.loc[summary["metric"] == "auc"].to_string(index=False), flush=True)
    print(edf_summary.to_string(index=False), flush=True)
    print(json.dumps(validation, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
