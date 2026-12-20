from pathlib import Path
from lxml import etree
from decimal import Decimal, ROUND_HALF_UP
import json

root = Path(__file__).resolve().parents[2]
xml_path = root / "delivery_v5/work/unpacked/word/document.xml"
log_path = root / "delivery_v5/reviewer2_changes.json"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W14 = "http://schemas.microsoft.com/office/word/2010/wordml"
ns = {"w": W}
parser = etree.XMLParser(remove_blank_text=False)
tree = etree.parse(str(xml_path), parser)
changes = []

def save(change):
    changes.append(change)
    tree.write(str(xml_path), xml_declaration=True, encoding="UTF-8", standalone=True)

def paragraphs():
    return {p.get(f"{{{W14}}}paraId"): p for p in tree.findall(".//w:p", ns)}

def replace_prose(pid, new, reason):
    p = paragraphs()[pid]
    node = max(p.findall(".//w:t", ns), key=lambda n: len(n.text or ""))
    old = node.text or ""
    if old == new:
        return
    node.text = new
    save({"location": pid, "reason": reason, "before": old, "after": new})

def replace_local(old, new, reason):
    hits = [n for n in tree.findall(".//w:t", ns) if n.text and old in n.text]
    if len(hits) != 1:
        raise RuntimeError(f"Expected one match, found {len(hits)}: {old[:80]}")
    node = hits[0]
    before = node.text
    node.text = before.replace(old, new)
    save({"location": "node-local", "reason": reason, "before": before, "after": node.text})

# Abstract: name the validation setting, FPG comparator, and IPCW model explicitly.
replace_prose("60E8944E", " NHANES included 11,181 participants and 1,556 CMM cases. The adjusted odds ratio per standard deviation of TyG was 1.87 (95% CI 1.69–2.07). CHARLS mixed analyses included 4,095 participants and 837 events. Mean-TyG odds were 1.29 (1.18–1.41). The strict cohort included 2,423 participants and 237 events. During repeated individual cross-validation, mean AUCs were 0.6547 for core clinical variables plus FPG, 0.7374 for enriched clinical variables plus FPG, and 0.7410 after adding mean TyG. The paired clinical-enrichment increment was 0.0835 (0.0501–0.1184), and the residual mean-TyG increment was 0.0034 (−0.0016–0.0080). Five-year individual-validation IPCW AUC for the mean-TyG model was 0.7437 (0.7086–0.7743).", "Clarify model comparators and validation estimands in the abstract")

# Covariate definition: the actual CORE object includes clinical, lifestyle, adiposity, comorbidity and FPG variables.
replace_local("The core clinical model included age, sex, education, marital status, residence, and region. Smoking, alcohol use, body mass index, waist circumference, cancer, liver disease, and FPG were also included.",
              "The core model included age, sex, education, marital status, residence, region, smoking, alcohol use, body mass index, waist circumference, cancer, liver disease, and FPG.",
              "Remove ambiguity about whether FPG belongs to the core model")

# Separate reduced-repeat CV from the full-data effective-df calculation used alongside it.
replace_prose("6E209730", "Clinical-block ablation and a post hoc no-renal candidate were exploratory. The no-renal candidate emerged after inspection of block contributions. Its interval therefore omitted candidate-selection uncertainty. Reduced-repeat performance sensitivity used five repeats of five-fold cross-validation and five training-fold imputations. Six ridge penalties from 0.03 to 10 were evaluated. Accompanying full-data descriptive effective-degrees-of-freedom calculations used 10 imputations and were not validation performance estimates. These sensitivity analyses did not redefine the frozen primary model.", "Distinguish reduced-repeat validation from full-data effective-df calculations")

# Explain why paired mean-OOF contrasts need not equal differences between repeat-mean summaries.
replace_prose("647B8028", "Paired increments quantified these contrasts directly. For 2011→2015, TyG-minus-FPG ΔAUC was 0.0199 (95% CI −0.0044–0.0431). Adding both markers to FPG increased AUC by 0.0252 (0.0074–0.0435). Corresponding 2011→2020 increments were 0.0048 (−0.0111–0.0194) and 0.0116 (0.0023–0.0214). The longer horizon therefore produced a smaller TyG-minus-FPG point estimate. Nonlinear TyG did not improve discrimination beyond its linear counterpart in either supporting analysis. Paired increments were calculated from frozen 20-repeat mean out-of-fold predictions and need not equal arithmetic differences between separately summarized repeat-mean AUCs.", "Clarify the paired-increment calculation and its relationship to repeat-mean AUC")

# Explain numerical identity of binary and IPCW paired increments in this specific evaluable set.
replace_prose("3CA1D542", "Before recalibration, the mean-TyG model had a calibration slope of 0.83 and observed/expected ratio of 1.00. After community cross-fitted recalibration, the slope was 0.97 and the ratio remained 1.00. Ranking and AUC remained unchanged by construction. Five-year individual-validation IPCW AUCs were 0.6569 (0.6181–0.6920) for core+FPG and 0.7404 (0.7045–0.7716) for enriched+FPG. Mean TyG reached 0.7437 (0.7086–0.7743), with residual ΔAUC of 0.0034 (−0.0016–0.0080). No earlier censoring or competing deaths occurred in this binary evaluable set; consequently, the paired IPCW increments coincided with the binary increments.", "Clarify why IPCW and binary paired increments coincide")

# Clarify ablation direction and the source of its interval.
replace_prose("25D07CF6", "Clinical-block ablation identified greater dependence on blood pressure and functional predictors than on individual laboratory blocks. In paired mean-out-of-fold analyses, removing blood pressure and pulse reduced AUC by 0.0379 (community-bootstrap 95% CI 0.0156–0.0609). Removing physical and psychological function reduced AUC by 0.0343 (0.0158–0.0545). The post hoc no-renal candidate had a 0.0034 higher AUC than the frozen model (0.0003–0.0067). This candidate remains exploratory because selection uncertainty was absent from its interval.", "Clarify ablation estimands and post hoc comparison direction")

replace_prose("7F68C45A", "At the frozen C=1, median effective degrees of freedom were 37.30 among 38 fitted parameters, including the intercept. This full-data descriptive calculation used 10 imputations and accompanied the ridge sensitivity analysis; it was not a validation performance estimate. The result indicates substantial model flexibility relative to 237 events. Full primary validation nevertheless retained the frozen penalty and all 20 repeats.", "Report effective-df provenance without implying a cross-validation estimate")

# Recalculate unweighted CHARLS percentages directly from displayed counts at two decimals.
table = tree.findall(".//w:tbl", ns)[0]
rows = table.findall("./w:tr", ns)
percent_updates = {
    (2, 1): (237, 2423), (2, 2): (837, 4095), (2, 3): (934, 5379),
    (3, 1): (1291, 2423), (3, 2): (2290, 4095), (3, 3): (2856, 5379),
}
for (ridx, cidx), (events, total) in percent_updates.items():
    cell = rows[ridx].findall("./w:tc", ns)[cidx]
    nodes = cell.findall(".//w:t", ns)
    before = "".join(cell.itertext())
    label = before.split("(", 1)[0].strip()
    percent = (Decimal(events) * Decimal(100) / Decimal(total)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    after = f"{label} ({percent}%)"
    if before != after:
        nodes[0].text = after
        for n in nodes[1:]:
            n.text = ""
        save({"location": f"Table 1 row {ridx + 1} column {cidx + 1}", "reason": "Recalculate unweighted percentage from displayed counts", "before": before, "after": after})

log_path.write_text(json.dumps({"reviewer": 2, "scope": "Logic, estimand, validation and internal numerical consistency", "change_count": len(changes), "changes": changes}, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"reviewer2_change_count": len(changes), "log": str(log_path)}, ensure_ascii=False, indent=2))
