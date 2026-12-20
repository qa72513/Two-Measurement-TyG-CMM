"""Cause-specific Cox and Fine-Gray models using CHARLS interval midpoints."""
from pathlib import Path
import importlib.util
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
import charls_prediction_utils as pu

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
TABLES, LOGS = OUT / "tables", OUT / "logs"
spec = importlib.util.spec_from_file_location("assoc", ROOT / "code" / "11_charls_associations.py")
assoc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assoc)
spec2 = importlib.util.spec_from_file_location("multi", ROOT / "code" / "12_charls_multistate.py")
multi = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(multi)
N_IMPUTATIONS = 20


def event_times(d, start, waves, rule="midpoint"):
    if rule not in {"midpoint", "upper"}:
        raise ValueError("rule must be 'midpoint' or 'upper'")
    rows = []
    for idx in range(len(d)):
        row = d.iloc[idx]
        last_known = float(start)
        outcome_time, cause = np.nan, 0
        for wave in waves:
            cmm = row[f"cmm_{wave}"]
            if cmm == 1:
                boundary = (last_known + wave) / 2 if rule == "midpoint" else float(wave)
                outcome_time = boundary - start
                cause = 1
                break
            if cmm == 0:
                last_known = float(wave)
            if pd.isna(cmm) and row.get(f"death_{wave}", np.nan) == 1:
                boundary = (last_known + wave) / 2 if rule == "midpoint" else float(wave)
                outcome_time = boundary - start
                cause = 2
                break
        if not np.isfinite(outcome_time):
            outcome_time = last_known - start
        rows.append({"row_id": idx, "time": outcome_time, "cause": cause, "last_known_wave": last_known})
    result = pd.DataFrame(rows, index=d.index)
    return result.loc[result["time"] > 0].copy()


def censoring_survival(time, cause, grid):
    # Loss to follow-up is the censoring event; CMM and death are not censoring.
    time = np.asarray(time, dtype=float)
    cause = np.asarray(cause, dtype=int)
    result = []
    survival = 1.0
    for t in grid:
        at_risk = np.sum(time >= t)
        loss = np.sum((time == t) & (cause == 0))
        if at_risk > 0 and loss > 0:
            survival *= 1 - loss / at_risk
        result.append(max(survival, 1e-6))
    return np.array(result)


def fit_cox(d, variables, scaling, mode):
    x_df = assoc.design(d, variables, scaling).drop(columns="Intercept")
    x = x_df.to_numpy(dtype=float)
    time = d["time"].to_numpy(dtype=float)
    cause = d["cause"].to_numpy(dtype=int)
    event_cause = 2 if mode == "cause_death" else 1
    event = cause == event_cause
    event_times_unique = np.unique(time[event])
    grid = np.unique(np.concatenate([time, event_times_unique]))
    g_values = censoring_survival(time, cause, grid)
    g_map = dict(zip(grid, g_values))
    n, p = x.shape
    initial = np.zeros(p)

    def components(beta, need_scores=False):
        eta = np.clip(x @ beta, -30, 30)
        z = np.exp(eta)
        loglik, gradient = 0.0, np.zeros(p)
        information = np.zeros((p, p))
        scores = np.zeros((n, p)) if need_scores else None
        for t in event_times_unique:
            at_event = event & (time == t)
            d_count = int(at_event.sum())
            if mode == "finegray":
                risk = (time >= t) | ((cause == 2) & (time < t))
                weights = np.ones(n)
                after_competing = (cause == 2) & (time < t)
                if np.any(after_competing):
                    weights[after_competing] = g_map[t] / np.array([g_map[v] for v in time[after_competing]])
            else:
                risk = time >= t
                weights = np.ones(n)
            rw = risk.astype(float) * weights
            s0 = np.sum(rw * z)
            s1 = np.sum((rw * z)[:, None] * x, axis=0)
            s2 = np.einsum("i,ij,ik->jk", rw * z, x, x)
            xbar = s1 / s0
            loglik += eta[at_event].sum() - d_count * np.log(s0)
            gradient += x[at_event].sum(axis=0) - d_count * xbar
            information += d_count * (s2 / s0 - np.outer(xbar, xbar))
            if need_scores:
                baseline = d_count * ((rw * z)[:, None] * (x - xbar)) / s0
                scores -= baseline
                scores[at_event] += x[at_event] - xbar
        if need_scores:
            return loglik, gradient, information, scores
        return loglik, gradient

    def objective(beta):
        loglik, gradient = components(beta)
        return -loglik / n, -gradient / n

    result = minimize(objective, initial, jac=True, method="BFGS", options={"maxiter": 1000, "gtol": 1e-7})
    if not result.success:
        result = minimize(objective, result.x, jac=True, method="L-BFGS-B", options={"maxiter": 1500, "gtol": 1e-7, "ftol": 1e-13})
    loglik, gradient, information, scores = components(result.x, True)
    inv_information = np.linalg.pinv(information)
    groups = d["communityID"].astype(str).to_numpy()
    unique, inverse = np.unique(groups, return_inverse=True)
    cluster_scores = np.zeros((len(unique), p))
    np.add.at(cluster_scores, inverse, scores)
    meat = cluster_scores.T @ cluster_scores
    g = len(unique)
    correction = (g / (g - 1)) * ((n - 1) / max(n - p, 1)) if g > 1 and n > p else 1.0
    covariance = inv_information @ (meat * correction) @ inv_information
    return {"terms": list(x_df.columns), "beta": result.x, "covariance": covariance, "converged": bool(result.success), "n": n, "events": int(event.sum())}


def prepare_population(name, time_rule="midpoint"):
    if name == "baseline":
        path, start, waves = OUT / "derived" / "charls_2011_zero_disease_clinical.csv", 2011, [2013, 2015, 2018, 2020]
        exposure = "tyg_2011"
    elif name == "mixed":
        path, start, waves = OUT / "derived" / "charls_mixed_landmark_clinical.csv", 2015, [2018, 2020]
        exposure = "tyg_mean"
    else:
        path, start, waves = OUT / "derived" / "charls_strict_landmark_clinical.csv", 2015, [2018, 2020]
        exposure = "tyg_mean"
    d = pd.read_csv(path, low_memory=False, dtype={"ID": str, "communityID": str})
    d = d.merge(multi.death_fields(d), on="ID", how="left", validate="one_to_one")
    times = event_times(d, start, waves, rule=time_rule)
    d = d.loc[times.index].copy().reset_index(drop=True)
    times = times.loc[times.index].copy()
    d["time"] = times["time"].to_numpy()
    d["cause"] = times["cause"].to_numpy().astype(int)
    d["region_code"] = d["region"].map({"West": 0, "East": 1, "Central": 2, "Northeast": 3})
    d["smoking_code"] = d["smoking_status"].map({"never": 0, "former": 1, "current": 2})
    d["z_exposure"] = assoc.zscore(d[exposure])
    return d, exposure


def main():
    all_tables, validation, counts = [], {}, []
    for population in ["baseline", "mixed", "strict"]:
        d, exposure = prepare_population(population)
        m2 = assoc.DEMO + (["disease_count_2015"] if population == "mixed" else [])
        m3 = m2 + assoc.M3_EXTRA
        covars = list(dict.fromkeys(m3))
        scaling = assoc.scaling_for(d, covars + ["z_exposure"])
        imputations, audits = assoc.make_imputations(d, covars, ["cause", "time"], N_IMPUTATIONS)
        pd.DataFrame(audits).to_csv(LOGS / f"charls_{population}_competing_imputation_audit.csv", index=False, encoding="utf-8-sig")
        counts.append({"population": population, "n": len(d), "cmm": int((d["cause"] == 1).sum()), "death": int((d["cause"] == 2).sum()), "censored": int((d["cause"] == 0).sum()), "max_time": d["time"].max()})
        validation[population] = []
        for model, covariates in [("M2", m2), ("M3", m3)]:
            for mode in ["cause_cmm", "cause_death", "finegray"]:
                fits = []
                for imp in imputations:
                    work = d.copy()
                    work[imp.columns] = imp
                    fits.append(fit_cox(work, ["z_exposure"] + covariates, scaling, mode))
                table, _, _ = assoc.pool_fits(fits, f"charls_{population}", population, model, f"{mode}_{exposure}", N_IMPUTATIONS)
                table["estimand"] = "SHR" if mode == "finegray" else "cause-specific HR"
                table = table.rename(columns={"or": "hazard_ratio", "ci_low": "hr_ci_low", "ci_high": "hr_ci_high"})
                all_tables.append(table)
                validation[population].append({"model": model, "mode": mode, "n": fits[0]["n"], "events": fits[0]["events"], "all_converged": all(f["converged"] for f in fits)})
                print(population, model, mode, fits[0]["n"], fits[0]["events"], validation[population][-1]["all_converged"], flush=True)
    coefficients = pd.concat(all_tables, ignore_index=True)
    coefficients.to_csv(TABLES / "charls_competing_risk_coefficients.csv", index=False, encoding="utf-8-sig")
    coefficients.loc[coefficients["term"] == "z_exposure"].to_csv(TABLES / "charls_competing_risk_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(counts).to_csv(LOGS / "charls_competing_risk_event_counts.csv", index=False, encoding="utf-8-sig")
    checks = {"imputations": N_IMPUTATIONS, "all_converged": all(v["all_converged"] for values in validation.values() for v in values), "models": validation, "time_rule": "Midpoint between last known CMM-free wave and first CMM/death wave; later censoring at last known wave", "finegray_weights": "Kaplan-Meier censoring G; competing deaths retained with G(t)/G(T_i)", "variance": "Community-cluster robust within imputation, Rubin pooled; censoring-estimate variability not separately propagated", "caution": "Wave-based interval approximation, not exact event dates"}
    with open(LOGS / "charls_competing_risk_validation.json", "w", encoding="utf-8") as f:
        json.dump(checks, f, ensure_ascii=False, indent=2)
    print(coefficients.loc[coefficients["term"] == "z_exposure", ["population", "model", "exposure", "estimand", "n", "events", "hazard_ratio", "hr_ci_low", "hr_ci_high", "p_value"]].to_string(index=False))
    print(json.dumps({"all_converged": checks["all_converged"]}, indent=2))


if __name__ == "__main__":
    main()
