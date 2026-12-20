"""Model-predicted CHARLS multistate occupancy with community bootstrap.

Transition probabilities come from coherent multinomial discrete-wave models,
not from the cause-specific binary transition OR models. Multiple-imputation
predictions are averaged before community resampling. Bootstrap intervals
represent community sampling variability of standardized occupancy with the
fitted transition models frozen; model-refitting uncertainty is not included.
"""
from pathlib import Path
import importlib.util
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
import charls_prediction_utils as pu

ROOT = pu.ROOT
OUT = ROOT / "output"
TABLES, LOGS, DERIVED = OUT / "tables", OUT / "logs", OUT / "derived"
spec = importlib.util.spec_from_file_location("multi", ROOT / "code" / "12_charls_multistate.py")
multi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(multi)
assoc = multi.assoc
N_IMPUTATIONS = 20
N_BOOT = 100


def prepare():
    path = OUT / "derived" / "charls_2011_cmmfree_clinical.csv"
    d = pd.read_csv(path, low_memory=False, dtype={"ID": str, "communityID": str})
    d = d.merge(multi.death_fields(d), on="ID", how="left", validate="one_to_one", suffixes=("", "_exit"))
    d["region_code"] = d["region"].map({"West": 0, "East": 1, "Central": 2, "Northeast": 3})
    d["smoking_code"] = d["smoking_status"].map({"never": 0, "former": 1, "current": 2})
    d["z_tyg_2011"] = assoc.zscore(d["tyg_2011"])
    d["tyg_quartile"] = pd.qcut(d["tyg_2011"], 4, labels=["Q1", "Q2", "Q3", "Q4"]).astype(str)
    transitions, states = multi.build_transitions(d)
    train = transitions.drop_duplicates(["ID", "interval_code", "start_state"]).copy()
    return d, train, states


def coherent_occupancy(d, train):
    covariates = assoc.DEMO + assoc.M3_EXTRA
    features = ["z_tyg_2011"] + covariates + ["interval_code"]
    imputations, audits = assoc.make_imputations(
        d, covariates,
        ["cmm_2013", "cmm_2015", "cmm_2018", "cmm_2020", "death_2013", "death_2015", "death_2018", "death_2020"],
        N_IMPUTATIONS,
    )
    pd.DataFrame(audits).to_csv(LOGS / "charls_occupancy_imputation_audit.csv", index=False, encoding="utf-8-sig")
    years = [2011, 2013, 2015, 2018, 2020]
    state_order = ["0", "1", "CMM", "Death"]
    accumulated = np.zeros((N_IMPUTATIONS, len(d), len(years), len(state_order)), dtype=np.float32)
    convergence = []
    for m, imp in enumerate(imputations):
        work = d.copy()
        work[imp.columns] = imp
        current = np.zeros((len(d), len(state_order)), dtype=float)
        baseline = multi.disease_state(work, 2011)
        assert baseline.isin(["0", "1"]).all()
        current[np.arange(len(d)), baseline.map({"0": 0, "1": 1}).to_numpy(dtype=int)] = 1.0
        accumulated[m, :, 0, :] = current
        train_imp = train.copy()
        for col in covariates:
            train_imp[col] = imp.iloc[train_imp["row_id"].to_numpy()][col].to_numpy()
        train_imp["z_tyg_2011"] = d.iloc[train_imp["row_id"].to_numpy()]["z_tyg_2011"].to_numpy()
        for interval in range(4):
            distributions = {}
            for start in ["0", "1", "CMM"]:
                fit_rows = train_imp.loc[train_imp["start_state"] == start].copy()
                model = pu.make_estimator(features, pu.CATEGORICAL + ["interval_code"], unpenalized=True)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    model.fit(fit_rows[features], fit_rows["end_state"])
                convergence.append({"imputation": m + 1, "interval": interval, "start_state": start,
                                    "nonconverged": int(any(issubclass(w.category, ConvergenceWarning) for w in caught))})
                predict_rows = work[[v for v in features if v != "interval_code"]].copy()
                predict_rows["interval_code"] = interval
                raw = model.predict_proba(predict_rows)
                classes = list(model.named_steps["model"].classes_)
                probs = np.zeros((len(d), len(state_order)), dtype=float)
                for j, label in enumerate(classes):
                    probs[:, state_order.index(label)] = raw[:, j]
                # Absorbing death is handled explicitly rather than fitted.
                distributions[start] = probs
            following = np.zeros_like(current)
            for s, start in enumerate(["0", "1", "CMM"]):
                following += current[:, s, None] * distributions[start]
            following[:, 3] += current[:, 3]
            assert np.allclose(following.sum(axis=1), 1.0, atol=1e-8)
            assert (following >= -1e-10).all()
            current = np.clip(following, 0, 1)
            accumulated[m, :, interval + 1, :] = current
        print(f"Occupancy imputation {m + 1}/{N_IMPUTATIONS} complete", flush=True)
    person = accumulated.mean(axis=0).astype(float)
    np.savez_compressed(DERIVED / "charls_predicted_state_probabilities.npz",
                        probabilities=person, ids=d["ID"].to_numpy(dtype=str), years=np.array(years), states=np.array(state_order))
    pd.DataFrame(convergence).to_csv(LOGS / "charls_occupancy_convergence.csv", index=False, encoding="utf-8-sig")
    return person, years, state_order, convergence


def bootstrap_occupancy(d, person, years, states):
    rng = np.random.default_rng(20261219)
    communities = d["communityID"].astype(str).to_numpy()
    unique = np.unique(communities)
    index = {c: np.flatnonzero(communities == c) for c in unique}
    rows, replicate_rows = [], []
    for b in range(N_BOOT + 1):
        if b == 0:
            selected = np.arange(len(d))
            boot = 0
        else:
            sampled = rng.integers(0, len(unique), len(unique))
            selected = np.concatenate([index[unique[j]] for j in sampled])
            boot = b
        for year in [2015, 2020]:
            t = years.index(year)
            for q in ["Q1", "Q2", "Q3", "Q4"]:
                qrows = selected[d["tyg_quartile"].to_numpy()[selected] == q]
                means = person[qrows, t, :].mean(axis=0)
                for s, state in enumerate(states):
                    target = rows if b == 0 else replicate_rows
                    target.append({"bootstrap": boot, "year": year, "tyg_quartile": q, "state": state,
                                   "predicted_percent": 100 * means[s], "n": len(qrows)})
    point = pd.DataFrame(rows)
    reps = pd.DataFrame(replicate_rows)
    point.to_csv(TABLES / "charls_predicted_state_occupancy.csv", index=False, encoding="utf-8-sig")
    reps.to_csv(TABLES / "charls_predicted_state_occupancy_bootstrap.csv", index=False, encoding="utf-8-sig")
    summary = point.rename(columns={"predicted_percent": "estimate_percent"}).drop(columns=["bootstrap"])
    low = reps.groupby(["year", "tyg_quartile", "state"])["predicted_percent"].quantile(0.025).rename("ci_low_percent")
    high = reps.groupby(["year", "tyg_quartile", "state"])["predicted_percent"].quantile(0.975).rename("ci_high_percent")
    summary = summary.merge(low, on=["year", "tyg_quartile", "state"]).merge(high, on=["year", "tyg_quartile", "state"])
    summary["method"] = "100 community cluster percentile bootstraps of MI-averaged person probabilities; transition models frozen"
    summary.to_csv(TABLES / "charls_predicted_state_occupancy_summary.csv", index=False, encoding="utf-8-sig")
    return summary


def main():
    d, train, _ = prepare()
    person, years, states, convergence = coherent_occupancy(d, train)
    summary = bootstrap_occupancy(d, person, years, states)
    validation = {
        "baseline_n": len(d), "imputations": N_IMPUTATIONS, "community_bootstrap": N_BOOT,
        "communities": int(d["communityID"].nunique()),
        "all_converged": all(x["nonconverged"] == 0 for x in convergence),
        "rows_sum_to_one": bool(np.allclose(person.sum(axis=2), 1.0, atol=1e-6)),
        "estimand": "G-computation state occupancy from multinomial discrete-wave transition models, averaged over 20 imputations",
        "bootstrap_scope": "Community resampling of standardized person-level probabilities with fitted models frozen; does not include model-refitting uncertainty",
        "distinction": "Distinct from cause-specific binary transition OR models and from observed occupancy with unknown states",
    }
    with open(LOGS / "charls_predicted_state_occupancy_validation.json", "w", encoding="utf-8") as f:
        json.dump(validation, f, ensure_ascii=False, indent=2)
    print(summary.loc[summary["state"].isin(["CMM", "Death"])].to_string(index=False), flush=True)
    print(json.dumps(validation, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
