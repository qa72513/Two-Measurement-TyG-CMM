from pathlib import Path
from lxml import etree
from urllib.request import Request, urlopen
from urllib.parse import quote
from urllib.error import HTTPError
import json
import re
import time
import unicodedata
import difflib

root = Path(__file__).resolve().parents[2]
xml_path = root / "delivery_v5/work/unpacked/word/document.xml"
out_path = root / "delivery_v5/reference_verification.json"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
ns = {"w": W}
tree = etree.parse(str(xml_path))
paras = tree.findall(".//w:p", ns)
texts = ["".join(p.itertext()) for p in paras]
start = texts.index("References") + 1
refs = texts[start:]

def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()

def first(data, key, default=""):
    value = data.get(key, default)
    if isinstance(value, list):
        return value[0] if value else default
    return value or default

results = []
for expected, ref in enumerate(refs, 1):
    number_match = re.match(r"(\d+)\.\s", ref)
    doi_match = re.search(r"doi:(10\.\d{4,9}/\S+?)\.?$", ref, re.I)
    doi = doi_match.group(1).rstrip(".") if doi_match else ""
    title_guess = ref.split("et al..", 1)[-1].split("et al.", 1)[-1]
    # Title is between the author list and journal/year; use DOI metadata as primary comparison below.
    record = {"number": expected, "number_correct": bool(number_match and int(number_match.group(1)) == expected),
              "doi": doi, "doi_format_valid": bool(doi), "reference": ref}
    if not doi:
        record.update({"live_verified": False, "error": "DOI not parsed"})
        results.append(record)
        continue
    url = "https://api.crossref.org/works/" + quote(doi, safe="")
    error = ""
    for attempt in range(3):
        try:
            req = Request(url, headers={"User-Agent": "ManuscriptReferenceAudit/1.0 (DOI metadata verification)", "Accept": "application/json"})
            with urlopen(req, timeout=25) as response:
                payload = json.load(response)["message"]
            doi_returned = payload.get("DOI", "")
            title = first(payload, "title")
            year_parts = first(payload, "published-print", {}) or first(payload, "published-online", {}) or first(payload, "issued", {})
            year = ""
            if isinstance(year_parts, dict):
                parts = year_parts.get("date-parts", [[]])
                if parts and parts[0]:
                    year = str(parts[0][0])
            record.update({
                "live_verified": doi_returned.lower() == doi.lower(),
                "doi_returned": doi_returned,
                "title": title,
                "journal": first(payload, "container-title"),
                "short_journal": first(payload, "short-container-title"),
                "year": year,
                "volume": payload.get("volume", ""),
                "issue": payload.get("issue", ""),
                "page": payload.get("page", ""),
                "article_number": payload.get("article-number", ""),
                "type": payload.get("type", ""),
                "publisher": payload.get("publisher", ""),
                "url": payload.get("URL", ""),
                "reference_title_present": norm(title) in norm(ref) if title else False,
                "reference_year_present": year in ref if year else False,
            })
            record["title_exact_normalized"] = bool(title and norm(title) in norm(ref))
            error = ""
            break
        except HTTPError as e:
            error = f"HTTP {e.code}"
            if e.code == 429:
                retry_after = e.headers.get("Retry-After")
                time.sleep(float(retry_after) if retry_after else 2 * (attempt + 1))
                continue
            if e.code in (500, 502, 503, 504) and attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            break
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            break
    if error:
        record.update({"live_verified": False, "error": error})
    results.append(record)
    time.sleep(0.15)

summary = {
    "reference_count": len(refs),
    "number_sequence_correct": all(r["number_correct"] for r in results),
    "doi_format_valid_count": sum(r["doi_format_valid"] for r in results),
    "live_verified_count": sum(bool(r.get("live_verified")) for r in results),
    "title_match_count": sum(bool(r.get("reference_title_present")) for r in results),
    "year_match_count": sum(bool(r.get("reference_year_present")) for r in results),
    "unverified": [{"number": r["number"], "doi": r["doi"], "error": r.get("error", "metadata mismatch")} for r in results if not r.get("live_verified")],
    "title_mismatches": [r["number"] for r in results if r.get("live_verified") and not r.get("reference_title_present")],
    "year_mismatches": [r["number"] for r in results if r.get("live_verified") and not r.get("reference_year_present")],
}
out_path.write_text(json.dumps({"summary": summary, "records": results}, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
