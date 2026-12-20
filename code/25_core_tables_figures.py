"""Format core result tables and render verified analysis figures."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
TABLES, FIGURES = OUT / "tables", OUT / "figures"
FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
COLORS = ["#296A85", "#65A887", "#D5A343", "#A94E4E"]


def p_text(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def estimate_text(d, estimate="or", low="ci_low", high="ci_high"):
    return d.apply(lambda r: f"{r[estimate]:.3f} ({r[low]:.3f}–{r[high]:.3f})", axis=1)


def save(fig, name, note):
    fig.text(0.01, 0.005, note, fontsize=7, color="#4B5563")
    fig.savefig(FIGURES / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def core_tables():
    n = pd.read_csv(TABLES / "nhanes_primary_associations.csv")
    n = n.loc[n["model"].isin(["M2_social_lifestyle_primary", "M2_TyG_weighted_quartiles"])].copy()
    n.insert(0, "dataset", "NHANES")
    n["exposure"] = n["term"]
    n["analysis_set"] = "Complete case"
    n["effect_95ci"] = estimate_text(n)
    mice = pd.read_csv(TABLES / "nhanes_mice20_primary_summary.csv")
    mice.insert(0, "dataset", "NHANES")
    mice["exposure"] = "TyG_per_SD"
    mice["analysis_set"] = "20 multiple imputations"
    mice["effect_95ci"] = estimate_text(mice)
    c = pd.read_csv(TABLES / "charls_association_summary.csv")
    c = c.loc[((c["population"] == "mixed_landmark_2015_2020") & c["model"].str.startswith("M3")) |
              ((c["population"].str.startswith("baseline_zero")) & c["model"].str.startswith("M3") &
               c["exposure"].str.contains("TyG_2011_per_SD|log_FPG|log_TG"))].copy()
    c.insert(0, "dataset", "CHARLS")
    c["analysis_set"] = "20 multiple imputations"
    c["effect_95ci"] = estimate_text(c)
    columns = ["dataset", "population", "model", "exposure", "term", "analysis_set", "n", "events", "effect_95ci", "p_value"]
    for frame in [n, mice, c]:
        if "population" not in frame:
            frame["population"] = "Five-cycle cross-sectional"
        frame["p_value_formatted"] = frame["p_value"].map(p_text)
    table2 = pd.concat([n, mice, c], ignore_index=True)[columns + ["p_value_formatted"]]
    table2.to_csv(TABLES / "Table2_primary_associations.csv", index=False, encoding="utf-8-sig")

    multi = pd.read_csv(TABLES / "charls_multistate_tyg_summary.csv")
    multi["effect_95ci"] = estimate_text(multi)
    multi["p_value_formatted"] = multi["p_value"].map(p_text)
    multi.to_csv(TABLES / "Table3_multistate_transitions.csv", index=False, encoding="utf-8-sig")
    occ = pd.read_csv(TABLES / "charls_predicted_state_occupancy_summary.csv")
    occ["estimate_95ci"] = occ.apply(lambda r: f"{r['estimate_percent']:.2f}% ({r['ci_low_percent']:.2f}–{r['ci_high_percent']:.2f})", axis=1)
    occ.to_csv(TABLES / "Table3_predicted_state_occupancy.csv", index=False, encoding="utf-8-sig")

    competing = pd.read_csv(TABLES / "charls_competing_risk_summary.csv")
    competing["effect_95ci"] = estimate_text(competing, "hazard_ratio", "hr_ci_low", "hr_ci_high")
    competing["time_rule"] = "Midpoint"
    upper = pd.read_csv(TABLES / "charls_upper_time_sensitivity_summary.csv")
    upper["effect_95ci"] = estimate_text(upper, "hazard_ratio", "hr_ci_low", "hr_ci_high")
    upper["time_rule"] = "Upper interval boundary"
    additional = pd.read_csv(TABLES / "charls_additional_sensitivity_summary.csv")
    additional["effect_95ci"] = estimate_text(additional, "hazard_ratio", "hr_ci_low", "hr_ci_high")
    additional["time_rule"] = "Midpoint"
    table4 = pd.concat([competing, upper, additional], ignore_index=True)
    table4["p_value_formatted"] = table4["p_value"].map(p_text)
    table4.to_csv(TABLES / "Table4_competing_risks_and_sensitivity.csv", index=False, encoding="utf-8-sig")


def figures():
    curve = pd.read_csv(TABLES / "nhanes_tyg_rcs_curve.csv")
    prev = pd.read_csv(TABLES / "nhanes_weighted_cmm_prevalence.csv")
    quart = prev.loc[prev["group"].str.startswith("TyG Q")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(curve["tyg"], 100 * curve["weighted_predicted_cmm_probability"], color=COLORS[0], lw=2)
    axes[0].set(xlabel="Triglyceride–glucose index", ylabel="Predicted CMM prevalence (%)", title="A  Restricted cubic spline")
    axes[0].grid(axis="y", alpha=0.2)
    axes[1].bar(quart["group"], quart["weighted_cmm_percent"], color=COLORS[0])
    axes[1].set(xlabel="TyG quartile", ylabel="Weighted CMM prevalence (%)", title="B  Observed weighted prevalence")
    for i, value in enumerate(quart["weighted_cmm_percent"]):
        axes[1].text(i, value, f"{value:.1f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    save(fig, "Figure1_NHANES_dose_response.png", "NHANES five cycles. Survey-weighted M2 logistic model with three-knot RCS; population-averaged predictions. Shaded CI is not available in the saved curve.")

    rates = pd.read_csv(TABLES / "charls_mixed_trajectory_event_rates.csv")
    order = ["stable_low", "decreasing", "increasing", "stable_high"]
    rates["tyg_trajectory"] = pd.Categorical(rates["tyg_trajectory"], order, ordered=True)
    rates = rates.sort_values("tyg_trajectory")
    z = norm.ppf(0.975)
    p = rates["events"] / rates["n"]
    denom = 1 + z * z / rates["n"]
    center = (p + z * z / (2 * rates["n"])) / denom
    half = z * np.sqrt(p * (1 - p) / rates["n"] + z * z / (4 * rates["n"] ** 2)) / denom
    assoc = pd.read_csv(TABLES / "charls_association_summary.csv")
    traj = assoc.loc[(assoc["population"] == "mixed_landmark_2015_2020") & assoc["model"].str.startswith("M3") &
                     assoc["term"].isin(["trajectory_code_1", "trajectory_code_2", "trajectory_code_3"])].copy()
    traj["label"] = traj["term"].map({"trajectory_code_1": "Decreasing", "trajectory_code_2": "Increasing", "trajectory_code_3": "Stable high"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(4)
    axes[0].bar(x, rates["event_percent"], color=COLORS)
    axes[0].errorbar(x, 100 * center, yerr=[100 * (center - (center - half)), 100 * half], fmt="none", ecolor="black", capsize=3)
    axes[0].set_xticks(x, ["Stable low", "Decreasing", "Increasing", "Stable high"], rotation=20, ha="right")
    axes[0].set(ylabel="Five-year CMM incidence (%)", title="A  Observed incidence")
    y = np.arange(len(traj))[::-1]
    axes[1].errorbar(traj["or"], y, xerr=[traj["or"] - traj["ci_low"], traj["ci_high"] - traj["or"]], fmt="o", color=COLORS[0], capsize=3)
    axes[1].axvline(1, color="gray", ls="--", lw=1)
    axes[1].set_yticks(y, traj["label"])
    axes[1].set(xlabel="Adjusted OR (95% CI)", title="B  Trajectory association")
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    save(fig, "Figure2_CHARLS_trajectories.png", "CHARLS mixed landmark, n=4,095. Error bars: Wilson 95% CI (A); community-cluster robust, Rubin-pooled 95% CI from 20 imputations (B). Reference: stable low.")

    multi = pd.read_csv(TABLES / "charls_multistate_tyg_summary.csv")
    multi = multi.loc[multi["model"].str.startswith("M3")].copy()
    labels = {"0_to_1": "0 disease → 1", "0_to_CMM": "0 disease → CMM", "0_to_Death": "0 disease → death",
              "1_to_CMM": "1 disease → CMM", "1_to_Death": "1 disease → death", "CMM_to_Death": "CMM → death"}
    multi["label"] = multi["exposure"].map(labels)
    multi["order"] = multi["exposure"].map({key: i for i, key in enumerate(labels)})
    multi = multi.sort_values("order", ascending=False)
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    y = np.arange(len(multi))
    ax.errorbar(multi["or"], y, xerr=[multi["or"] - multi["ci_low"], multi["ci_high"] - multi["or"]], fmt="o", color=COLORS[0], capsize=4)
    ax.axvline(1, color="gray", ls="--")
    ax.set_yticks(y, multi["label"])
    ax.set(xlabel="TyG per SD: discrete-wave transition OR (95% CI)", title="Cardiometabolic state transitions")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    save(fig, "Figure3_multistate_transitions.png", "M3, 20 imputations. Cause-specific discrete-wave odds ratios among observed risk sets; not continuous-time hazard ratios.")

    occ = pd.read_csv(TABLES / "charls_predicted_state_occupancy_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, year in zip(axes, [2015, 2020]):
        current = occ.loc[occ["year"] == year]
        bottom = np.zeros(4)
        for state, color in zip(["0", "1", "CMM", "Death"], COLORS):
            values = current.loc[current["state"] == state].set_index("tyg_quartile").loc[["Q1", "Q2", "Q3", "Q4"], "estimate_percent"].to_numpy()
            ax.bar(["Q1", "Q2", "Q3", "Q4"], values, bottom=bottom, label=state, color=color)
            bottom += values
        ax.set(title=f"{year} model-predicted occupancy", xlabel="Baseline TyG quartile", ylim=[0, 100])
    axes[0].set_ylabel("State occupancy (%)")
    axes[1].legend(title="State", loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout(rect=[0, 0.07, 0.86, 1])
    save(fig, "Figure4_predicted_state_occupancy.png", "G-computation from multinomial discrete-wave M3 transition models, averaged over 20 imputations. Percentages sum to 100 within quartile and year.")

    competing = pd.read_csv(TABLES / "charls_competing_risk_summary.csv")
    competing = competing.loc[(competing["model"] == "M3") & competing["exposure"].str.startswith(("cause_cmm", "cause_death"))].copy()
    competing["population"] = pd.Categorical(competing["population"], ["baseline", "mixed", "strict"], ordered=True)
    competing = competing.sort_values(["exposure", "population"], ascending=[False, False])
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    y = np.arange(len(competing))
    colors = competing["exposure"].str.startswith("cause_cmm").map({True: COLORS[0], False: COLORS[3]})
    for i, (_, row) in enumerate(competing.iterrows()):
        ax.errorbar(row["hazard_ratio"], i, xerr=[[row["hazard_ratio"] - row["hr_ci_low"]], [row["hr_ci_high"] - row["hazard_ratio"]]], fmt="o", color=colors.iloc[i], capsize=4)
    ax.axvline(1, color="gray", ls="--")
    ax.set_yticks(y, [f"{r.population.title()}: {'CMM' if 'cmm' in r.exposure else 'Death'}" for r in competing.itertuples()])
    ax.set(xlabel="Cause-specific HR per SD TyG (95% CI)", title="Competing-risk associations")
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    save(fig, "Figure5_competing_risks.png", "M3, 20 imputations. Midpoint interval-approximated event times; community-cluster robust, Rubin-pooled intervals.")


def main():
    core_tables()
    figures()
    files = sorted(str(p.name) for p in FIGURES.glob("Figure*.png"))
    with open(OUT / "logs" / "core_tables_figures_validation.json", "w", encoding="utf-8") as f:
        json.dump({"figures": files, "tables": ["Table2_primary_associations.csv", "Table3_multistate_transitions.csv", "Table3_predicted_state_occupancy.csv", "Table4_competing_risks_and_sensitivity.csv"], "source": "Directly formatted from verified analysis output; no V5 target values copied"}, f, indent=2)
    print(json.dumps({"figures": files}, indent=2))


if __name__ == "__main__":
    main()
