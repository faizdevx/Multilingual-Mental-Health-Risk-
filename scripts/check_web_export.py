"""Check the browser exports against the original models on the full test splits.

Reports, per model and task, test macro-F1 for the original and the exported model and how often their predictions
agree. Also writes web/models/fixtures.json (a few texts with the original models' outputs) so the JavaScript port
can be checked against Python in the browser.

Usage: python scripts/check_web_export.py [--quick]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data.datasets import load_task  # noqa: E402
from src.evaluation.adapters import load_adapter  # noqa: E402
from src.inference import ModelRegistry, Predictor  # noqa: E402
from src.preprocessing import clean_text  # noqa: E402
from src.training.calibration import sigmoid, softmax  # noqa: E402

OUT = ROOT / "web" / "models"
QUICK = "--quick" in sys.argv
LIMIT = 300 if QUICK else None
TASKS = ("sentiment", "emotion", "risk")


def decide(task, lg, cal):
    T = cal["temperature"][task]
    if task == "emotion":
        return (sigmoid(lg, T) >= np.array(cal["emotion_thresholds"])).astype(int)
    return softmax(lg, T).argmax(1)


def score(task, y, pred):
    if task == "emotion":
        fs = [f1_score(y[y[:, j] >= 0, j], pred[y[:, j] >= 0, j], zero_division=0) for j in range(y.shape[1])]
        return float(np.mean(fs))
    return float(f1_score(y, pred, average="macro"))


def onnx_logits(sess, tok, texts, task, max_len, kind):
    out = []
    for t in texts:
        if kind == "bilstm":
            ids = np.array([tok.encode_one(t, max_len)], dtype=np.int64)
            res = sess.run(None, {"input_ids": ids})
        else:
            e = tok.tok([t], truncation=True, max_length=max_len, return_tensors="np")
            res = sess.run(None, {"input_ids": e["input_ids"].astype(np.int64), "attention_mask": e["attention_mask"].astype(np.int64)})
        out.append(res[TASKS.index(task)][0])
    return np.stack(out)


def main():
    report = {}
    data = {t: load_task(t, "test", LIMIT) for t in TASKS}
    for name, onnx_file in (("bilstm", "bilstm.onnx"), ("transformer", "muril_int8.onnx")):
        ad = load_adapter(name)
        cal = ad.calibration()
        sess = ort.InferenceSession(str(OUT / onnx_file), providers=["CPUExecutionProvider"])
        for task in TASKS:
            d = data[task]
            texts = [clean_text(t) for t in d.texts]
            ml = ad.meta["train_config"]["max_len"][task]
            a = decide(task, ad.predict_logits(task, texts), cal)
            b = decide(task, onnx_logits(sess, ad.tok, texts, task, ml, name), cal)
            agree = float((a == b).all(1).mean() if a.ndim == 2 else (a == b).mean())
            report[f"{name}/{task}"] = {"n": len(texts), "f1_original": round(score(task, d.labels, a), 4),
                                        "f1_export": round(score(task, d.labels, b), 4), "prediction_agreement": round(agree, 4)}
            print(name, task, report[f"{name}/{task}"], flush=True)
    (OUT / "export_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    samples = ["Yaar kuch bhi karne ka mann nahi karta", "Aaj bahut tension hai, exam ka pressure aur neend bhi nahi aa rahi",
               "मैं आज बहुत खुश हूँ", "I can't stop worrying about everything and I feel completely alone.",
               "Finally got the job offer, best day ever!", "Mujhe bahut gussa aa raha hai, koi meri baat nahi sunta 😡",
               "मुझे डर लग रहा है कि कल क्या होगा", "Email me at test@example.com or visit https://x.com — thanks!!"]
    pred = Predictor(ModelRegistry(["baseline", "bilstm", "transformer"], device="cpu"))
    fx = []
    for s in samples:
        row = {"text": s}
        for m in ("baseline", "bilstm", "transformer"):
            r = pred.analyze(s, m)
            row[m] = {k: r[k] for k in ("language_tag", "language_confidence", "sentiment_probabilities", "emotion_probabilities",
                                         "emotions_detected", "risk_probability")}
        fx.append(row)
    (OUT / "fixtures.json").write_text(json.dumps(fx, ensure_ascii=False, indent=1), encoding="utf-8")
    print("fixtures written")


if __name__ == "__main__":
    main()
