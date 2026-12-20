"""Small deterministic checks for the IPCW survival metric implementation."""
from pathlib import Path
import importlib.util
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("surv", ROOT / "code" / "21_charls_survival_prediction.py")
surv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(surv)

time = np.array([1.0, 2.0, 3.0, 4.0])
cause = np.array([1, 2, 0, 0])
p = np.array([0.8, 0.2, 0.3, 0.4])
result = surv.metrics(time, cause, p, 4.0)
assert abs(result["ipcw_auc"] - 1.0) < 1e-12
# Censoring at year 3 leaves one of two at-risk individuals; the control at
# year 4 receives G(4)=1/2, hence IPCW weight 2. Competing death is excluded.
assert abs(result["ipcw_brier"] - 0.09) < 1e-12, result
g = surv.km_g_left(time, cause, np.array([4.0, 1.0, 3.0, 4.0]))
assert np.allclose(g, [1 / 2, 1.0, 1.0, 1 / 2])
checks = {"synthetic_auc": result["ipcw_auc"], "synthetic_brier": result["ipcw_brier"],
          "left_continuous_g": g.tolist(), "passed": True}
with open(ROOT / "output" / "logs" / "survival_metric_selfcheck.json", "w", encoding="utf-8") as f:
    json.dump(checks, f, indent=2)
print(json.dumps(checks, indent=2))
