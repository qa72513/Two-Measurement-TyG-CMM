from pathlib import Path
from lxml import etree
import json

root = Path(__file__).resolve().parents[2]
xml_path = root / "delivery_v5/work/unpacked/word/document.xml"
log_path = root / "delivery_v5/reviewer3_changes.json"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W14 = "http://schemas.microsoft.com/office/word/2010/wordml"
ns = {"w": W}
tree = etree.parse(str(xml_path))
p = next(p for p in tree.findall(".//w:p", ns) if p.get(f"{{{W14}}}paraId") == "0EC05AB4")
node = max(p.findall(".//w:t", ns), key=lambda n: len(n.text or ""))
old = node.text or ""
needle = "Participants with persistent or increasing TyG therefore had higher observed disease accumulation."
replacement = needle + " Figure 3 displays the observed incidence and adjusted associations for these joint patterns."
if needle not in old:
    raise RuntimeError("Figure 3 callout anchor missing")
node.text = old.replace(needle, replacement)
tree.write(str(xml_path), xml_declaration=True, encoding="UTF-8", standalone=True)
log = json.loads(log_path.read_text(encoding="utf-8"))
log["changes"].append({"location": "0EC05AB4", "reason": "Add the missing Figure 3 callout", "before": old, "after": node.text})
log["change_count"] = len(log["changes"])
log_path.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
print("Added Figure 3 in-text callout")
