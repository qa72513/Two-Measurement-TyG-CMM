"""Final cross-file consistency gate for the completed SCI analysis package."""
from pathlib import Path
import json
import zipfile
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
TABLES, LOGS, DERIVED, FIGURES = OUT / "tables", OUT / "logs", OUT / "derived", OUT / "figures"
DELIVERY = ROOT / "delivery"
checks = []


def check(name, condition, detail=""):
    checks.append({"check": name, "passed": bool(condition), "detail": str(detail)})
    if not condition:
        raise AssertionError(f"{name}: {detail}")


def read_json(name):
    with open(LOGS / name, encoding="utf-8") as f:
        return json.load(f)


def validate_prediction(tag, archive_name, validation_name, folds, models):
    v = read_json(validation_name)
    check(f"{tag}: 20 repeats", v["repeats"] == 20, v["repeats"])
    check(f"{tag}: folds", v["folds"] == folds, v["folds"])
    imputations = v.get("imputations", v.get("imputations_per_fold"))
    check(f"{tag}: 10 imputations", imputations == 10, imputations)
    check(f"{tag}: finite validation flag", v["all_oof_finite"] is True)
    check(f"{tag}: missingness validation flag", v.get("all_missingness_resolved", True) is True)
    nonconverged = v.get("total_nonconverged_fits", v.get("nonconverged_fits"))
    check(f"{tag}: converged", nonconverged == 0, nonconverged)
    archive = np.load(DERIVED / archive_name)
    pred = archive["predictions"].astype(float)
    check(f"{tag}: completed archive repeats", int(archive["completed_repeats"]) == 20)
    check(f"{tag}: archive dimensions", pred.shape == (20, v["n"], models), pred.shape)
    check(f"{tag}: all OOF finite", np.isfinite(pred).all())
    check(f"{tag}: OOF probabilities", ((pred >= 0) & (pred <= 1)).all())
    ids = archive["ids"].astype(str)
    check(f"{tag}: unique IDs", len(ids) == len(set(ids)) == v["n"])
    check(f"{tag}: event count", int(archive["outcome"].sum()) == v["events"])
    check(f"{tag}: community count", len(np.unique(archive["communities"].astype(str))) == v["communities"])
    by_repeat = pd.read_csv(TABLES / f"charls_{tag}_performance_by_repeat.csv")
    check(f"{tag}: repeat performance rows", len(by_repeat) == 20 * models, len(by_repeat))
    summary = pd.read_csv(TABLES / f"charls_{tag}_performance_summary.csv")
    check(f"{tag}: all summaries use 20 repeats", (summary["repeats"] == 20).all())
    check(f"{tag}: finite performance", np.isfinite(summary[["repeat_mean", "repeat_sd"]].to_numpy()).all())
    audit_name = LOGS / f"charls_{tag}_imputation_audit.csv"
    audit = pd.read_csv(audit_name)
    check(f"{tag}: training missingness resolved", (audit["train_missing_after"] == 0).all())
    check(f"{tag}: test missingness resolved", (audit["test_missing_after"] == 0).all())
    convergence_name = "total_nonconverged_fits" if tag in {"primary", "community"} else "nonconverged"
    convergence_file = LOGS / f"charls_{tag}_convergence.csv"
    convergence = pd.read_csv(convergence_file)
    column = "nonconverged_imputations" if tag in {"primary", "community"} else "nonconverged"
    check(f"{tag}: convergence log zero", convergence[column].sum() == 0)
    boot_name = f"charls_{tag}_community_bootstrap_replicates.csv" if tag in {"primary", "community"} else f"charls_{tag}_bootstrap_replicates.csv"
    boot = pd.read_csv(TABLES / boot_name)
    check(f"{tag}: 1000 bootstrap replicates", len(boot) == 1000, len(boot))


def validate_ipcw(tag, validation_name):
    v = read_json(validation_name)
    check(f"{tag}: IPCW source repeats", v["source_repeats"] == 20)
    check(f"{tag}: IPCW bootstrap setting", v["bootstrap"] == 1000)
    check(f"{tag}: IPCW communities", v["communities"] > 0)
    if "horizon_counts" in v:
        final_horizon = v["horizon_counts"][-1]
        check(f"{tag}: horizon CMM count", final_horizon["cmm_events_before_horizon"] == v["events_binary"], final_horizon)
        check(f"{tag}: no early competing death", final_horizon["competing_deaths_before_horizon"] == 0, final_horizon)
        check(f"{tag}: no early censoring", final_horizon["censored_before_horizon"] == 0, final_horizon)
    else:
        check(f"{tag}: total CMM count", v["cmm_events_survival"] == v["events_binary"], v["cmm_events_survival"])
        check(f"{tag}: binary-evaluable-set death caveat", v["competing_deaths"] == 0, v["competing_deaths"])
    boot = pd.read_csv(TABLES / f"charls_{tag}_ipcw_bootstrap_replicates.csv")
    check(f"{tag}: IPCW bootstrap rows", len(boot) == 1000, len(boot))
    summary = pd.read_csv(TABLES / f"charls_{tag}_ipcw_bootstrap_summary.csv")
    check(f"{tag}: IPCW bootstrap valid counts", (summary["bootstrap_valid_n"] == 1000).all())
    check(f"{tag}: IPCW finite estimates", np.isfinite(summary[["estimate", "ci_low", "ci_high"]].to_numpy()).all())


def validate_ridge():
    v = read_json("charls_ridge_sensitivity_validation.json")
    check("ridge: reduced CV settings", (v["cv_repeats"], v["cv_folds"], v["imputations_per_fold"]) == (5, 5, 5))
    check("ridge: C grid", v["C_values"] == [0.03, 0.1, 0.3, 1, 3, 10])
    check("ridge: finite and missingness", v["all_oof_finite"] and v["all_missingness_resolved"])
    check("ridge: convergence", v["cv_nonconverged"] == 0 and v["edf_nonconverged"] == 0)
    archive = np.load(DERIVED / "charls_ridge_sensitivity_oof.npz")
    check("ridge: OOF finite", np.isfinite(archive["predictions"].astype(float)).all())
    check("ridge: completed repeats", int(archive["completed_repeats"]) == 5)
    perf = pd.read_csv(TABLES / "charls_ridge_sensitivity_by_repeat.csv")
    check("ridge: repeat rows", len(perf) == 6 * 5 * 3, len(perf))
    edf = pd.read_csv(TABLES / "charls_ridge_sensitivity_effective_df_summary.csv")
    check("ridge: 10 EDF imputations", (edf["imputations"] == 10).all())
    check("ridge: EDF convergence", (edf["nonconverged"] == 0).all())


def main():
    prediction_specs = [
        ("primary", "charls_primary_oof_predictions.npz", "charls_primary_prediction_validation.json", 10, 18),
        ("community", "charls_community_oof_predictions.npz", "charls_community_prediction_validation.json", 5, 18),
        ("mixed_simple", "charls_mixed_simple_oof.npz", "charls_mixed_simple_prediction_validation.json", 10, 9),
        ("baseline2015_simple", "charls_baseline2015_simple_oof.npz", "charls_baseline2015_simple_prediction_validation.json", 10, 7),
        ("baseline2020_simple", "charls_baseline2020_simple_oof.npz", "charls_baseline2020_simple_prediction_validation.json", 10, 7),
        ("baseline2015_enriched", "charls_baseline2015_enriched_oof.npz", "charls_baseline2015_enriched_prediction_validation.json", 10, 20),
        ("baseline2020_enriched", "charls_baseline2020_enriched_oof.npz", "charls_baseline2020_enriched_prediction_validation.json", 10, 20),
    ]
    for spec in prediction_specs:
        validate_prediction(*spec)
    for tag in ["primary", "community", "mixed_simple", "baseline2015_simple", "baseline2020_simple", "baseline2015_enriched", "baseline2020_enriched"]:
        validate_ipcw(tag, f"charls_{tag}_ipcw_validation.json")
    validate_ridge()

    final = read_json("final_prediction_outputs_validation.json")
    for key in ["enriched2015_complete", "enriched2020_complete", "primary_complete", "community_complete", "ridge_complete"]:
        check(f"final outputs: {key}", final[key] is True)
    check("final outputs: DCA bootstrap", final["dca_bootstrap"] == 1000)
    dca = np.load(DERIVED / "charls_primary_dca_bootstrap.npz")
    check("DCA: bootstrap dimensions", dca["delta_net_benefit"].shape[0] == 1000, dca["delta_net_benefit"].shape)
    check("DCA: finite bootstrap", np.isfinite(dca["delta_net_benefit"]).all())

    figure_names = [
        "Figure1_NHANES_dose_response.png", "Figure2_CHARLS_trajectories.png", "Figure3_multistate_transitions.png",
        "Figure4_predicted_state_occupancy.png", "Figure5_competing_risks.png", "Figure6_supporting_prediction_auc.png",
        "Figure7_supporting_ipcw_increments.png", "Figure8_supporting_calibration.png", "Figure9_supporting_decision_curves.png",
        "Figure10_temporal_transport.png", "Figure11_CHARLS_to_NHANES_transport.png", "Figure12_2011_enriched_supporting_auc.png",
        "Figure13_2011_enriched_supporting_dca.png", "Figure14_strict_primary_auc.png", "Figure15_strict_primary_bootstrap_increments.png",
        "Figure16_strict_primary_recalibration.png", "Figure17_strict_primary_decision_curves.png", "Figure18_strict_primary_dca_uncertainty.png",
        "Figure19_strict_primary_ablation.png", "Figure20_components_and_posthoc_candidate.png", "Figure21_strict_primary_time_dependent_ipcw.png",
        "FigureS1_ridge_penalty_sensitivity.png",
    ]
    for name in figure_names:
        path = FIGURES / name
        check(f"figure exists: {name}", path.exists() and path.stat().st_size > 10000, path.stat().st_size if path.exists() else "missing")
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            check(f"figure dimensions: {name}", image.width >= 1000 and image.height >= 600, (image.width, image.height))

    manuscript = DELIVERY / "Two_Measurement_TyG_CMM_Manuscript.md"
    docx = DELIVERY / "Two_Measurement_TyG_CMM_Manuscript.docx"
    check("manuscript Markdown exists", manuscript.exists() and manuscript.stat().st_size > 20000)
    check("manuscript DOCX exists", docx.exists() and docx.stat().st_size > 1000000)
    text = manuscript.read_text(encoding="utf-8")
    build = read_json("manuscript_build_validation.json")
    check("manuscript strict N traceable", f"{build['primary_n']:,}" in text)
    check("manuscript NHANES N traceable", f"{build['nhanes_n']:,}" in text)
    check("manuscript source rule", build["source_rule"].startswith("All reported numerical results"))
    for forbidden in ["To be completed", "TODO", "[Author name]", "[Affiliation]"]:
        check(f"manuscript placeholder absent: {forbidden}", forbidden not in text)

    with zipfile.ZipFile(docx) as z:
        check("DOCX package CRC", z.testzip() is None)
        names = z.namelist()
        media = [n for n in names if n.startswith("word/media/") and n.lower().endswith(".png")]
        check("DOCX embeds 22 figures", len(media) == 22, len(media))
        document = z.read("word/document.xml").decode("utf-8")
        settings = z.read("word/settings.xml").decode("utf-8")
        footer = "".join(z.read(n).decode("utf-8") for n in names if n.startswith("word/footer") and n.endswith(".xml"))
        check("DOCX title present", "Two-Measurement Triglyceride" in document)
        check("DOCX table of contents", "TOC" in document and "Contents" in document)
        check("DOCX update fields", "updateFields" in settings)
        check("DOCX page number", "PAGE" in footer)
        check("DOCX headers", any(n.startswith("word/header") for n in names))
        for forbidden in ["To be completed", "TODO", "[Author name]", "[Affiliation]"]:
            check(f"DOCX placeholder absent: {forbidden}", forbidden not in document)
    content = read_json("docx_content_validation.json")
    check("DOCX content tables", content["tables"] == 17, content["tables"])
    check("DOCX content figures", content["figures"] == 22, content["figures"])
    with open(DELIVERY / "docx_content.json", encoding="utf-8") as f:
        payload = json.load(f)
    bad_cells = [(t["title"], i, j, v) for t in payload["tables"] for i, row in enumerate(t["rows"])
                 for j, v in enumerate(row) if isinstance(v, str) and v.strip().lower() in {"nan", "none", "null"}]
    check("DOCX table missing-value tokens", not bad_cells, bad_cells[:5])
    check("supporting outputs all cohorts", read_json("supporting_prediction_outputs_validation.json")["completed_supporting_cohorts"] == ["baseline2015", "mixed", "baseline2020"])

    report = {"status": "passed", "checks_passed": len(checks), "checks": checks,
              "manuscript": str(docx.resolve()), "figures": len(figure_names), "prediction_configs": len(prediction_specs)}
    with open(LOGS / "final_consistency_validation.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({"status": report["status"], "checks_passed": len(checks), "manuscript": report["manuscript"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        report = {"status": "failed", "error": str(error), "checks": checks}
        with open(LOGS / "final_consistency_validation.json", "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        raise
