from pathlib import Path
from lxml import etree
from decimal import Decimal, ROUND_HALF_UP
import csv
import json
import re

root = Path(__file__).resolve().parents[2]
xml_path = root / "delivery_v5/work/unpacked/word/document.xml"
log_path = root / "delivery_v5/reviewer1_changes.json"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W14 = "http://schemas.microsoft.com/office/word/2010/wordml"
ns = {"w": W}
parser = etree.XMLParser(remove_blank_text=False)
tree = etree.parse(str(xml_path), parser)
changes = []

def rows_csv(name):
    with (root / "output/tables" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def fmt(value, digits):
    quantum = Decimal("1").scaleb(-digits)
    return str(Decimal(value).quantize(quantum, rounding=ROUND_HALF_UP))

def effect_from_text(text):
    values = re.findall(r"\d+\.\d+", text)
    return f"{fmt(values[0], 2)} ({fmt(values[1], 2)}–{fmt(values[2], 2)})"

def effect_raw(row, est="or", low="ci_low", high="ci_high"):
    return f"{fmt(row[est], 2)} ({fmt(row[low], 2)}–{fmt(row[high], 2)})"

def set_cell(cell, value):
    nodes = cell.findall(".//w:t", ns)
    if not nodes:
        raise RuntimeError("No text node in target table cell")
    old = "".join(cell.itertext())
    nodes[0].text = value
    for node in nodes[1:]:
        node.text = ""
    return old

def save(batch):
    tree.write(str(xml_path), xml_declaration=True, encoding="UTF-8", standalone=True)
    changes.extend(batch)

# Table 2: authoritative three-decimal aggregate estimates and exact P-value labels.
tables = tree.findall(".//w:tbl", ns)
data = rows_csv("Table2_primary_associations.csv")
rows = tables[1].findall("./w:tr", ns)
assert len(rows) == len(data) + 1 == 26
batch = []
for tr, record in zip(rows[1:], data):
    cells = tr.findall("./w:tc", ns)
    expected_n = f"{int(record['n']):,}/{int(record['events']):,}"
    if "".join(cells[4].itertext()) != expected_n:
        raise RuntimeError(f"Table 2 row mismatch: {expected_n}")
    for idx, value, field in [(5, effect_from_text(record["effect_95ci"]), "effect"), (6, record["p_value_formatted"], "P")]:
        old = set_cell(cells[idx], value)
        if old != value:
            batch.append({"location": f"Table 2/{record['exposure']}/{record['term']}/{field}", "before": old, "after": value, "source": "Table2_primary_associations.csv"})
save(batch)

# Table 3: use unrounded model outputs, not double-rounded intermediate display strings.
data = [r for r in rows_csv("Table3_multistate_transitions.csv") if r["model"] == "M3_plus_lifestyle_anthropometry"]
rows = tables[2].findall("./w:tr", ns)
assert len(data) == 6
batch = []
for tr, record in zip(rows[1:7], data):
    cells = tr.findall("./w:tc", ns)
    if "".join(cells[0].itertext()) != record["exposure"]:
        raise RuntimeError("Table 3 transition order mismatch")
    for idx, value, field in [(3, effect_raw(record), "effect"), (4, record["p_value_formatted"], "P")]:
        old = set_cell(cells[idx], value)
        if old != value:
            batch.append({"location": f"Table 3/{record['exposure']}/{field}", "before": old, "after": value, "source": "Table3_multistate_transitions.csv"})
save(batch)

# Table 4: fully adjusted midpoint analyses only, matching the visible nine rows.
data = [r for r in rows_csv("Table4_competing_risks_and_sensitivity.csv") if r["model"] == "M3" and r["time_rule"] == "Midpoint"][:9]
rows = tables[3].findall("./w:tr", ns)
assert len(data) == 9 and len(rows) == 10
batch = []
for tr, record in zip(rows[1:], data):
    cells = tr.findall("./w:tc", ns)
    if "".join(cells[1].itertext()) != record["exposure"]:
        raise RuntimeError("Table 4 exposure order mismatch")
    for idx, value, field in [(4, effect_raw(record, "hazard_ratio", "hr_ci_low", "hr_ci_high"), "effect"), (5, record["p_value_formatted"], "P")]:
        old = set_cell(cells[idx], value)
        if old != value:
            batch.append({"location": f"Table 4/{record['population']}/{record['exposure']}/{field}", "before": old, "after": value, "source": "Table4_competing_risks_and_sensitivity.csv"})
save(batch)

# Main-text transition estimates use the same unrounded values as Table 3 and Figure 4.
paragraphs = {p.get(f"{{{W14}}}paraId"): p for p in tree.findall(".//w:p", ns)}
p = paragraphs["521932CC"]
node = max(p.findall(".//w:t", ns), key=lambda n: len(n.text or ""))
before = node.text or ""
after = "Fully adjusted discrete-wave models showed positive associations for 0→1 and 0→CMM transitions. Their ORs per standard deviation were 1.17 (95% CI 1.12–1.23) and 1.28 (1.17–1.40). The 0→death OR was 1.14 (1.01–1.28). Among participants with one disease, the 1→CMM OR was 1.15 (1.09–1.22). The 1→death OR was 1.03 (0.91–1.17). The CMM→death OR was 1.26 (1.06–1.49). Associations therefore varied across disease pathways and starting states."
node.text = after
save([{"location": "Results 3.4/transition estimates", "before": before, "after": after, "source": "Table3_multistate_transitions.csv"}])

# References: correct obvious duplicate punctuation only; identifiers and DOI strings remain untouched.
texts = ["".join(p.itertext()) for p in tree.findall(".//w:p", ns)]
ref_start = texts.index("References") + 1
batch = []
for p in tree.findall(".//w:p", ns)[ref_start:]:
    for node in p.findall(".//w:t", ns):
        if not node.text:
            continue
        old = node.text
        new = old.replace("et al..", "et al.").replace("Front. Endocrinol..", "Front. Endocrinol.")
        if new != old:
            node.text = new
            batch.append({"location": "Reference punctuation", "before": old, "after": new, "source": "Editorial punctuation check"})
save(batch)

log_path.write_text(json.dumps({"reviewer": 1, "scope": "Full-text numerical, citation and reference audit", "change_count": len(changes), "changes": changes}, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"reviewer1_change_count": len(changes), "log": str(log_path)}, ensure_ascii=False, indent=2))
