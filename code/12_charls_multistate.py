"""CHARLS discrete-time multistate transition models with observed risk sets."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import charls_prediction_utils as pu
import importlib.util

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
TABLES, LOGS = OUT / "tables", OUT / "logs"
DATA = ROOT / "生信20261219" / "CHARLS"
spec = importlib.util.spec_from_file_location("assoc", ROOT / "code" / "11_charls_associations.py")
assoc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assoc)
N_IMPUTATIONS = 20


def std_id(series):
    values = series.astype("string").str.strip()
    return values.mask(values.str.len() == 11, values.str[:9] + "0" + values.str[9:])


def death_fields(ids):
    result = ids[["ID"]].copy()
    files = {
        2015: "CHARLS 第三波（2015）/Sample_Infor.dta",
        2018: "CHARLS 第四波（2018）/Sample_Infor.dta",
        2020: "CHARLS 第五波（2020）/Sample_Infor.dta",
    }
    for year, path in files.items():
        frame = pd.read_stata(DATA / path, columns=["ID", "died"], convert_categoricals=False)
        frame["ID"] = std_id(frame["ID"])
        assert frame["ID"].is_unique
        frame = frame.rename(columns={"died": f"death_{year}"})
        result = result.merge(frame, on="ID", how="left", validate="one_to_one")
    exit13 = pd.read_stata(DATA / "CHARLS 第二波（2013）/Exit_Interview.dta", columns=["ID", "exb001_1", "exb001_2"], convert_categoricals=False)
    exit13["ID"] = std_id(exit13["ID"])
    assert exit13["ID"].is_unique
    exit13["death_2013"] = np.where(exit13["exb001_1"].notna(), 1.0, np.nan)
    result = result.merge(exit13[["ID", "death_2013", "exb001_1", "exb001_2"]], on="ID", how="left", validate="one_to_one")
    return result


def disease_state(d, year):
    count = d[f"disease_count_{year}"]
    known = d[f"disease_all_known_{year}"] == 1
    cmm = d[f"cmm_{year}"]
    return pd.Series(np.select([cmm == 1, (cmm == 0) & (count == 0), known & (count == 1)], ["CMM", "0", "1"], default="unknown"), index=d.index)


def build_transitions(d):
    years = [2011, 2013, 2015, 2018, 2020]
    states = {year: disease_state(d, year) for year in years}
    rows = []
    for interval, (start, end) in enumerate(zip(years[:-1], years[1:])):
        start_state = states[start]
        end_state = states[end].copy()
        death = d[f"death_{end}"] == 1
        end_state = end_state.mask((end_state == "unknown") & death, "Death")
        for state in ["0", "1", "CMM"]:
            for target in (["1", "CMM", "Death"] if state == "0" else ["CMM", "Death"] if state == "1" else ["Death"]):
                mask = (start_state == state) & (end_state != "unknown")
                selected = d.loc[mask, ["ID", "communityID"]].copy()
                selected["row_id"] = np.flatnonzero(mask)
                selected["interval_code"] = interval
                selected["start_year"] = start
                selected["end_year"] = end
                selected["start_state"] = state
                selected["end_state"] = end_state.loc[mask].to_numpy()
                selected["transition"] = f"{state}_to_{target}"
                selected["y"] = (selected["end_state"] == target).astype(int)
                rows.append(selected)
    transitions = pd.concat(rows, ignore_index=True)
    return transitions, states


def observed_occupancy(d, states):
    death_states = {}
    for year in [2011, 2013, 2015, 2018, 2020]:
        if year == 2011:
            death_states[year] = states[year].copy()
            continue
        previous = death_states[year - (2 if year in [2013, 2015, 2018] else 0)] if False else None
        death_states[year] = states[year].copy()
    ordered = [2011, 2013, 2015, 2018, 2020]
    current = states[2011].copy()
    occupancy = {2011: current.copy()}
    for year in ordered[1:]:
        next_state = states[year].copy()
        next_state = next_state.mask((next_state == "unknown") & (d[f"death_{year}"] == 1), "Death")
        next_state = next_state.mask(current == "Death", "Death")
        occupancy[year] = next_state
        current = next_state
    d = d.copy()
    d["tyg_quartile"] = pd.qcut(d["tyg_2011"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    rows = []
    for year, state in occupancy.items():
        temp = pd.DataFrame({"state": state, "quartile": d["tyg_quartile"]})
        for quartile in ["Q1", "Q2", "Q3", "Q4"]:
            group = temp.loc[temp["quartile"] == quartile]
            counts = group["state"].value_counts()
            for label in ["0", "1", "CMM", "Death", "unknown"]:
                rows.append({"year": year, "tyg_quartile": quartile, "state": label, "n": int(counts.get(label, 0)), "total": len(group), "percent_of_quartile": 100 * counts.get(label, 0) / len(group), "estimand": "Observed wave-specific state; death carried forward once identified"})
    return pd.DataFrame(rows)


def main():
    path = OUT / "derived" / "charls_2011_cmmfree_clinical.csv"
    d = pd.read_csv(path, low_memory=False, dtype={"ID": str, "communityID": str})
    d = d.merge(death_fields(d), on="ID", how="left", validate="one_to_one", suffixes=("", "_exit"))
    d["region_code"] = d["region"].map({"West": 0, "East": 1, "Central": 2, "Northeast": 3})
    d["smoking_code"] = d["smoking_status"].map({"never": 0, "former": 1, "current": 2})
    d["z_tyg_2011"] = assoc.zscore(d["tyg_2011"])
    transitions, states = build_transitions(d)
    transitions.to_csv(OUT / "derived" / "charls_multistate_person_interval.csv", index=False, encoding="utf-8-sig")
    occupancy = observed_occupancy(d, states)
    occupancy.to_csv(TABLES / "charls_observed_state_occupancy.csv", index=False, encoding="utf-8-sig")
    m2 = assoc.DEMO
    m3 = assoc.DEMO + assoc.M3_EXTRA
    covariates = list(dict.fromkeys(m3))
    scaling = assoc.scaling_for(d, covariates + ["z_tyg_2011"])
    imputations, audits = assoc.make_imputations(d, covariates, ["cmm_2013", "cmm_2015", "cmm_2018", "cmm_2020", "death_2013", "death_2015", "death_2018", "death_2020"], N_IMPUTATIONS)
    pd.DataFrame(audits).to_csv(LOGS / "charls_multistate_imputation_audit.csv", index=False, encoding="utf-8-sig")
    assoc.CAT_LEVELS["interval_code"] = [0, 1, 2, 3]
    results, counts, convergence = [], [], []
    for model, covars in [("M2_demographic_region", m2), ("M3_plus_lifestyle_anthropometry", m3)]:
        variables = ["z_tyg_2011"] + covars + ["interval_code"]
        for transition in ["0_to_1", "0_to_CMM", "0_to_Death", "1_to_CMM", "1_to_Death", "CMM_to_Death"]:
            risk = transitions.loc[transitions["transition"] == transition].copy()
            counts.append({"model": model, "transition": transition, "person_intervals": len(risk), "events": int(risk["y"].sum()), "ids": risk["ID"].nunique()})
            fits = []
            for imp in imputations:
                work = risk.copy()
                imputed_rows = imp.iloc[work["row_id"].to_numpy()].reset_index(drop=True)
                for col in covariates:
                    work[col] = imputed_rows[col].to_numpy()
                work["z_tyg_2011"] = d.iloc[work["row_id"].to_numpy()]["z_tyg_2011"].to_numpy()
                fits.append(assoc.fit_logistic(work, variables, scaling))
            table, _, _ = assoc.pool_fits(fits, "charls_multistate", "baseline_2011_cmmfree", model, transition, N_IMPUTATIONS)
            results.append(table)
            convergence.append({"model": model, "transition": transition, "all_converged": all(f["converged"] for f in fits)})
            print(model, transition, len(risk), int(risk["y"].sum()), convergence[-1]["all_converged"], flush=True)
    coefficients = pd.concat(results, ignore_index=True)
    coefficients.to_csv(TABLES / "charls_multistate_transition_coefficients.csv", index=False, encoding="utf-8-sig")
    coefficients.loc[coefficients["term"] == "z_tyg_2011"].to_csv(TABLES / "charls_multistate_tyg_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(counts).drop_duplicates(["transition", "person_intervals", "events"]).to_csv(LOGS / "charls_multistate_risk_set_counts.csv", index=False, encoding="utf-8-sig")
    validation = {
        "baseline_n": len(d), "transitions_n": len(transitions),
        "imputations": N_IMPUTATIONS,
        "all_converged": all(x["all_converged"] for x in convergence),
        "convergence": convergence,
        "estimand": "Cause-specific discrete-wave transition odds ratios among observed risk sets; not continuous-time Cox or Fine-Gray estimates",
        "death_rule": "Wave-specific death indicator used only when next disease state is unknown; identified death is absorbing in observed occupancy",
        "occupancy": "Observed, not model-predicted; unknown state retained",
    }
    with open(LOGS / "charls_multistate_validation.json", "w", encoding="utf-8") as f:
        json.dump(validation, f, ensure_ascii=False, indent=2)
    print(coefficients.loc[coefficients["term"] == "z_tyg_2011", ["model", "exposure", "n", "events", "or", "ci_low", "ci_high", "p_value"]].to_string(index=False))
    print(json.dumps({"all_converged": validation["all_converged"]}, indent=2))


if __name__ == "__main__":
    main()
