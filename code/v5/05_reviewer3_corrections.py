from pathlib import Path
from lxml import etree
import json

root = Path(__file__).resolve().parents[2]
xml_path = root / "delivery_v5/work/unpacked/word/document.xml"
log_path = root / "delivery_v5/reviewer3_changes.json"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W14 = "http://schemas.microsoft.com/office/word/2010/wordml"
ns = {"w": W}
parser = etree.XMLParser(remove_blank_text=False)
tree = etree.parse(str(xml_path), parser)
changes = []

def save(change):
    changes.append(change)
    tree.write(str(xml_path), xml_declaration=True, encoding="UTF-8", standalone=True)

def replace_local(old, new, reason):
    hits = [n for n in tree.findall(".//w:t", ns) if n.text and old in n.text]
    if len(hits) != 1:
        raise RuntimeError(f"Expected one match, found {len(hits)}: {old[:100]}")
    node = hits[0]
    before = node.text
    node.text = before.replace(old, new)
    save({"location": "node-local", "reason": reason, "before": before, "after": node.text})

# Ensure every display item is explicitly called out in numerical order.
replace_local("Baseline, mixed landmark, and strict landmark samples were nested analysis sets.",
              "Baseline, mixed landmark, and strict landmark samples were nested analysis sets. Figure 1 summarizes the study architecture and validation pathway.",
              "Add the missing in-text callout for Figure 1")
replace_local("These nested samples addressed different landmarks and eligibility criteria.",
              "These nested samples addressed different landmarks and eligibility criteria. Table 1 summarizes their characteristics, and Supplementary Table S1 reports variable-level missingness.",
              "Add Table 1 and Supplementary Table S1 callouts")
replace_local("Across 20 imputations, the pooled continuous-TyG OR was 1.87 (1.69–2.07).",
              "Across 20 imputations, the pooled continuous-TyG OR was 1.87 (1.69–2.07). Table 2 presents the primary cross-sectional and longitudinal association estimates.",
              "Add Table 2 callout")
replace_local("Associations therefore varied across disease pathways and starting states.",
              "Figure 4 and Table 3 show that associations varied across disease pathways and starting states.",
              "Add Figure 4 and Table 3 callouts")
replace_local("The stacked areas show progressive redistribution toward single disease and CMM.",
              "The stacked areas in Figure 5 show progressive redistribution toward single disease and CMM.",
              "Add Figure 5 callout")
replace_local("The heat map shows the consistent CMM association alongside heterogeneous mortality estimates.",
              "The heat map in Figure 6 shows the consistent CMM association alongside heterogeneous mortality estimates. Table 4 provides the corresponding model estimates.",
              "Add Figure 6 and Table 4 callouts")
replace_local("Upper-bound and other sensitivity results are in Table 7.",
              "Upper-bound event-time sensitivity results are provided in Supplementary Table S2.",
              "Correct an erroneous cross-reference from Table 7 to Supplementary Table S2")
replace_local("TyG residuals became smaller after FPG and enriched predictors were available.",
              "TyG residuals became smaller after FPG and enriched predictors were available. Table 5 summarizes supporting-model performance.",
              "Add Table 5 callout")
replace_local("The dumbbell display separates individual and geographic validation for every representation.",
              "The dumbbell display in Figure 7 separates individual and geographic validation for every representation. Table 6 reports the corresponding performance values.",
              "Add Figure 7 and Table 6 callouts")
replace_local("Its community interval remained compatible with a small loss or gain.",
              "Its community interval remained compatible with a small loss or gain. Figure 8 and Table 7 present the paired increments and complementary reclassification metrics.",
              "Add Figure 8 and Table 7 callouts")
replace_local("No earlier censoring or competing deaths occurred in this binary evaluable set; consequently, the paired IPCW increments coincided with the binary increments.",
              "No earlier censoring or competing deaths occurred in this binary evaluable set; consequently, the paired IPCW increments coincided with the binary increments. Figure 9 and Table 8 summarize calibration and IPCW performance.",
              "Add Figure 9 and Table 8 callouts")
replace_local("The interval ribbon shows the thresholds at which incremental net benefit was supported within this internal analysis.",
              "The interval ribbon in Figure 10 shows the thresholds at which incremental net benefit was supported within this internal analysis.",
              "Add Figure 10 callout")
replace_local("This candidate remains exploratory because selection uncertainty was absent from its interval.",
              "Figure 11 and Table 9 summarize these analyses. This candidate remains exploratory because selection uncertainty was absent from its interval.",
              "Add Figure 11 and Table 9 callouts")
replace_local("Full primary validation nevertheless retained the frozen penalty and all 20 repeats.",
              "Full primary validation nevertheless retained the frozen penalty and all 20 repeats. Supplementary Table S3 reports the ridge-penalty and effective-degrees-of-freedom results.",
              "Add Supplementary Table S3 callout")
replace_local("Prevalent-disease transport provided higher AUCs than incident strict-cohort prediction.",
              "Prevalent-disease transport provided higher AUCs than incident strict-cohort prediction. Figure 12 and Table 10 summarize both transport analyses.",
              "Add Figure 12 and Table 10 callouts")

# Terminology, editorial style and version-independent reproducibility wording.
replace_local("Mean-TyG odds were 1.29 (1.18–1.41).", "The OR for mean TyG was 1.29 (1.18–1.41).",
              "Use odds ratio rather than the ambiguous term odds")
replace_local("V3 figures were redrawn using base R.", "Figures were redrawn using base R.",
              "Remove stale figure-version wording")
replace_local("V3 plotting used these finalized aggregates without refitting clinical models.", "R plotting used these finalized aggregates without refitting clinical models.",
              "Remove stale plotting-version wording")
replace_local("presentation changes introduced for V3.", "presentation changes.",
              "Remove stale version wording from reproducibility text")
replace_local("Favourable directions are ΔAUC/NRI/IDI >0 and ΔBrier <0.", "Favorable directions are ΔAUC/NRI/IDI > 0 and ΔBrier < 0.",
              "Standardize American English and mathematical spacing")
replace_local("centred at an odds ratio of 1.00", "centered at an odds ratio of 1.00",
              "Standardize American English")
replace_local("P values below 0.001 were summarized as P<0.001", "P values below 0.001 were summarized as P < 0.001",
              "Standardize statistical notation spacing")
replace_local("The restricted cubic spline supported nonlinearity (P=0.004).", "The restricted cubic spline supported nonlinearity (P = 0.004).",
              "Standardize statistical notation spacing")
replace_local("The mean-TyG spline provided little evidence of nonlinearity (P=0.647).", "The mean-TyG spline provided little evidence of nonlinearity (P = 0.647).",
              "Standardize statistical notation spacing")
replace_local("Table 1. Characteristics of the realized analytic cohorts", "Table 1. Characteristics of the analytic cohorts",
              "Remove unnecessary jargon from the table title")
replace_local("binary prediction development and internal-geographic validation", "binary prediction development and internal validation with geographic clustering",
              "Clarify internal-geographic validation wording")

log_path.write_text(json.dumps({"reviewer": 3, "scope": "Reader-facing language, figure/table callouts and supplementary cross-references", "change_count": len(changes), "changes": changes}, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"reviewer3_change_count": len(changes), "log": str(log_path)}, ensure_ascii=False, indent=2))
