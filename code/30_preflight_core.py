"""Smoke-test currently available publication table builders."""
import importlib.util
from pathlib import Path

path = Path(__file__).resolve().parent / "30_prepare_docx_content.py"
spec = importlib.util.spec_from_file_location("delivery_tables", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
items = [module.table1(), module.table2(), module.table3(), module.table4()] + module.table5()
for item in items:
    assert len(item["headers"]) == len(item["widths"])
    assert sum(item["widths"]) <= 9000
    assert all(len(row) == len(item["headers"]) for row in item["rows"])
    assert item["rows"]
    print(item["title"], len(item["rows"]), "rows")
print("Core publication table preflight passed")
