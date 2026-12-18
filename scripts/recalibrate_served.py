"""Re-fit calibration (validation split only) for the checkpoints currently on disk and measure their test metrics.

The neural checkpoints in checkpoints/ were retrained after reports/metrics was generated, so the calibration copied
from those reports does not belong to them. This writes checkpoints/<model>/calibration.json for the served weights and
web/models/served_metrics.json (aggregate test metrics, no text). reports/ is left untouched.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data.datasets import load_all  # noqa: E402
from src.evaluation.adapters import load_adapter  # noqa: E402
from src.evaluation.evaluate import _probs, fit_calibration  # noqa: E402
from src.training.metrics import compute_task_metrics  # noqa: E402
import numpy as np  # noqa: E402

val, test = load_all("val"), load_all("test")
out = {}
for name in ("baseline", "bilstm", "transformer"):
    ad = load_adapter(name)
    cal = fit_calibration(ad, val)
    (ad.ckpt_dir / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    res = {"n_parameters": ad.n_parameters()}
    for task, d in test.items():
        p = _probs(task, ad.predict_logits(task, d.texts), cal["temperature"][task])
        thr = np.array(cal["emotion_thresholds"]) if task == "emotion" else None
        m = compute_task_metrics(task, d.labels, p, thr)
        res[task] = {"macro_f1": m["macro_f1"], "f1": m.get("f1"),
                     "by_language": {g: compute_task_metrics(task, d.labels[d.languages == g], p[d.languages == g], thr)["macro_f1"]
                                     for g in sorted(set(d.languages))}}
    out[name] = res
    print(name, json.dumps({t: round(res[t]["macro_f1"], 4) for t in ("sentiment", "emotion", "risk")}), flush=True)
(ROOT / "web" / "models" / "served_metrics.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
