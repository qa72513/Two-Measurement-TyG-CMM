"""Upper-bound event-time sensitivity for CHARLS competing-risk models."""
from pathlib import Path
import importlib.util
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
TABLES, LOGS = OUT / "tables", OUT / "logs"
spec = importlib.util.spec_from_file_location("cr", ROOT / "code" / "17_charls_competing_risks.py")
cr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cr)
assoc = cr.assoc
N_IMPUTATIONS = 20


def main():
    results, validation, counts = [], [], []
    for population in ["baseline", "mixed", "strict"]:
        d, exposure = cr.prepare_population(population, time_rule="upper")
        m2 = assoc.DEMO + (["disease_count_2015"] if population == "mixed" else [])
        m3 = m2 + assoc.M3_EXTRA
        covariates = list(dict.fromkeys(m3))
        scaling = assoc.scaling_for(d, covariates + ["z_exposure"])
        imputations, audits = assoc.make_imputations(d, covariates, ["cause", "time"], N_IMPUTATIONS)
        pd.DataFrame(audits).to_csv(LOGS / f"charls_{population}_upper_imputation_audit.csv", index=False, encoding="utf-8-sig")
        counts.append({"population": population, "n": len(d), "cmm": int((d["cause"] == 1).sum()),
                       "death": int((d["cause"] == 2).sum()), "censored": int((d["cause"] == 0).sum()),
                       "max_time": d["time"].max()})
        for model, covars in [("M2", m2), ("M3", m3)]:
            for mode in ["cause_cmm", "finegray"]:
                fits = []
                for imp in imputations:
                    work = d.copy()
                    work[imp.columns] = imp
                    fits.append(cr.fit_cox(work, ["z_exposure"] + covars, scaling, mode))
                table, _, _ = assoc.pool_fits(fits, f"charls_{population}_upper", population, model,
                                              f"{mode}_{exposure}", N_IMPUTATIONS)
                table["estimand"] = "SHR" if mode == "finegray" else "cause-specific HR"
                table = table.rename(columns={"or": "hazard_ratio", "ci_low": "hr_ci_low", "ci_high": "hr_ci_high"})
                results.append(table)
                validation.append({"population": population, "model": model, "mode": mode,
                                   "n": fits[0]["n"], "events": fits[0]["events"],
                                   "all_converged": all(f["converged"] for f in fits)})
                print(population, model, mode, fits[0]["n"], fits[0]["events"], validation[-1]["all_converged"], flush=True)
    coefficients = pd.concat(results, ignore_index=True)
    coefficients.to_csv(TABLES / "charls_upper_time_sensitivity_coefficients.csv", index=False, encoding="utf-8-sig")
    coefficients.loc[coefficients["term"] == "z_exposure"].to_csv(
        TABLES / "charls_upper_time_sensitivity_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(counts).to_csv(LOGS / "charls_upper_time_event_counts.csv", index=False, encoding="utf-8-sig")
    checks = {"imputations": N_IMPUTATIONS, "time_rule": "Upper boundary of the first CMM/death interval; censoring remains at last known CMM-free wave",
              "all_converged": all(x["all_converged"] for x in validation), "models": validation,
              "variance": "Community-cluster robust within imputation, Rubin pooled; censoring-estimate variability not separately propagated",
              "caution": "Interval boundary sensitivity, not exact event dates; midpoint is the primary approximation"}
    with open(LOGS / "charls_upper_time_sensitivity_validation.json", "w", encoding="utf-8") as f:
        json.dump(checks, f, ensure_ascii=False, indent=2)
    print(coefficients.loc[coefficients["term"] == "z_exposure",
                           ["population", "model", "estimand", "n", "events", "hazard_ratio", "hr_ci_low", "hr_ci_high", "p_value"]].to_string(index=False))


if __name__ == "__main__":
    main()
