"""Extra test-set analysis for the paper, from saved run predictions only (no training, no new test choices).

Writes reports/results/extra_analysis.json:
  confusion   row = gold, column = predicted; mean count over the three seeds
  calibration ECE / Brier before and after temperature scaling, and the temperature, mean over seeds
  gap         English minus Hinglish sentiment macro-F1 per encoder, with CIs and a CI for the change
  planned     displayed comparisons: example bootstrap, seed+example bootstrap, p-value, Holm-adjusted p-value
  emotion     per-label F1 by language for XLM-R large

  python scripts/extra_analysis.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import EMOTION_LABELS, TASK_LABELS  # noqa: E402
from src.experiments.aggregate import _load, _metric  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

RUNS, B = ROOT / "runs", 10000
MT, STS, STE, STR = "C_MT_muril", "C_ST_sentiment_muril", "C_ST_emotion_muril", "C_ST_risk_head128"
HING, GA = "C_ST_sentiment_hingroberta", "E4_2_mbert_garg2026_sentiment"
XL, IB, XT, IT = "E4_4_xlmr_large_emotion", "E4_1_indicbertv2_single_emotion", "E5_3_xlmr_large_emotion_tuned", "E5_4_indicbertv2_emotion_tuned"
EN, HI, HD = "language:en-Latn", "language:hi-Latn", "language:hi-Deva"


def prep_tfidf(task):
    """TF-IDF has one seed and its own prediction file; probabilities are only stored for stress."""
    d = pd.read_csv(ROOT / "reports/metrics/predictions_baseline.csv", keep_default_na=False)
    d = d[d.task == task].sort_values("text_id").reset_index(drop=True)
    cells = [((d.true == l).to_numpy(), (d.pred == l).to_numpy()) for l in TASK_LABELS[task]]
    k = pd.DataFrame({"text_id": d.text_id, "y": (d.true == TASK_LABELS[task][1]).astype(int)})
    if task == "risk":
        k["p"] = d.risk_probability.astype(float)
    return [{"seed": 13, "d": k, "thr": None, "cells": cells, "ids": d.text_id.tolist()}]


def prep(exp, task, scope=None):
    """Per seed: gold/predicted masks per class, so every metric comes from weighted TP/FP/FN counts."""
    if exp == "tfidf":
        return prep_tfidf(task)
    out = []
    for seed, d, thr in _load(RUNS, exp, "test", task, scope):
        if task == "emotion":
            cells = []
            for j, e in enumerate(EMOTION_LABELS):
                y = d[f"y_{e}"].to_numpy()
                ok = y >= 0
                if ok.sum() and y[ok].sum():
                    cells.append(((y == 1) & ok, (d[f"p_{e}"].to_numpy() >= thr[j]) & ok))
        else:
            P = d[[f"p_{l}" for l in TASK_LABELS[task]]].to_numpy()
            y, p = d["y"].to_numpy(), P.argmax(1)
            cells = [(y == k, p == k) for k in range(P.shape[1])]
        out.append({"seed": seed, "d": d, "thr": thr, "cells": cells, "ids": d.text_id.tolist()})
    return out


def f1s(run, W, only=None):
    fs = []
    for k, (g, p) in enumerate(run["cells"]):
        if only is not None and k != only:
            continue
        tp, ng, np_ = W @ (g & p).astype(np.float32), W @ g.astype(np.float32), W @ p.astype(np.float32)
        fs.append(np.divide(2 * tp, ng + np_, out=np.zeros_like(tp), where=(ng + np_) > 0))
    return np.mean(fs, axis=0)


def score(run, W, metric):
    if metric == "macro_f1":
        return f1s(run, W)
    if metric == "f1":
        return f1s(run, W, only=1)
    y, p = run["d"]["y"].to_numpy(), run["d"].iloc[:, -1].to_numpy()
    return np.array([average_precision_score(y, p, sample_weight=w) for w in W])


def weights(n, rng):
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)]).astype(np.float32)


def ci(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def compare(a, b, task, metric, scope=None):
    A, Bb = prep(a, task, scope), prep(b, task, scope)
    assert all(r["ids"] == A[0]["ids"] for r in A + Bb)
    rng = np.random.default_rng(0)
    n = len(A[0]["ids"])
    W = weights(n, rng)
    one = np.ones((1, n), dtype=np.float32)
    sa, sb = np.stack([score(r, W, metric) for r in A]), np.stack([score(r, W, metric) for r in Bb])
    pa, pb = [float(score(r, one, metric)[0]) for r in A], [float(score(r, one, metric)[0]) for r in Bb]
    for r, v in zip(A if a != "tfidf" else [], pa):  # the fast counts must reproduce the repository metric
        assert abs(v - _metric(task, metric, r["d"], r["thr"])) < 1e-5, (a, v)
    diff = sb.mean(0) - sa.mean(0)
    ia, ib = rng.integers(0, len(A), (B, len(A))), rng.integers(0, len(Bb), (B, len(Bb)))
    col = np.arange(B)[:, None]
    both = sb[ib, col].mean(1) - sa[ia, col].mean(1)
    p = min(1.0, 2 * (1 + min((diff <= 0).sum(), (diff >= 0).sum())) / (B + 1))
    return {"a": a, "b": b, "task": task, "metric": metric, "scope": scope or "all", "n": n,
            "diff": float(np.mean(pb) - np.mean(pa)), "ci95": ci(diff), "ci95_seed_and_example": ci(both), "p": float(p)}


def holm(rows):
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p"])
    prev = 0.0
    for k, i in enumerate(order):
        prev = max(prev, min(1.0, (len(rows) - k) * rows[i]["p"]))
        rows[i]["p_holm"] = prev


def confusion(exp, task, scope=None):
    k = len(TASK_LABELS[task])
    M = np.zeros((k, k))
    runs = prep(exp, task, scope)
    for r in runs:
        for g in range(k):
            for p in range(k):
                M[g, p] += (r["cells"][g][0] & r["cells"][p][1]).sum()
    M /= len(runs)
    return {"labels": list(TASK_LABELS[task]), "mean_counts": M.round(1).tolist(), "row_percent": (100 * M / M.sum(1, keepdims=True)).round(1).tolist()}


def calibration(exp, task):
    ms = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((RUNS / exp).glob("seed_*/metrics.json"))]
    g = lambda f: float(np.mean([f(m) for m in ms]))
    return {"temperature": g(lambda m: m["calibration"]["temperature"][task]),
            "ece_before": g(lambda m: m["test"][task]["uncalibrated"]["ece"]), "ece_after": g(lambda m: m["test"][task]["ece"]),
            "brier_before": g(lambda m: m["test"][task]["uncalibrated"]["brier"]), "brier_after": g(lambda m: m["test"][task]["brier"])}


def youtube_by_video():
    """MuRIL vs HingRoBERTa on YouTube, resampling whole videos. Needs data/processed (not in the repository)."""
    f = ROOT / "data/processed/sentiment.csv"
    if not f.exists():
        return None
    g = pd.read_csv(f).set_index("text_id").group
    A, H = (prep(e, "sentiment", "source:youtube-hinglish") for e in (STS, HING))
    vid = g.loc[A[0]["ids"]].to_numpy()
    vids = np.unique(vid)
    W = weights(len(vids), np.random.default_rng(0))[:, np.searchsorted(vids, vid)]
    d = np.mean([score(r, W, "macro_f1") for r in H], 0) - np.mean([score(r, W, "macro_f1") for r in A], 0)
    return {"n_videos": len(vids), "ci95": ci(d)}


def gap():
    rng = np.random.default_rng(0)
    res, boots = {}, {}
    en, hi = prep(STS, "sentiment", EN), prep(STS, "sentiment", HI)
    We, Wh = weights(len(en[0]["ids"]), rng), weights(len(hi[0]["ids"]), rng)
    for exp in (STS, HING):
        E, H = prep(exp, "sentiment", EN), prep(exp, "sentiment", HI)
        o = lambda R: np.mean([score(r, np.ones((1, len(r["ids"])), dtype=np.float32), "macro_f1")[0] for r in R])
        boots[exp] = np.mean([score(r, We, "macro_f1") for r in E], 0) - np.mean([score(r, Wh, "macro_f1") for r in H], 0)
        res[exp] = {"gap": float(o(E) - o(H)), "ci95": ci(boots[exp])}
    d = boots[STS] - boots[HING]
    res["reduction"] = {"diff": res[STS]["gap"] - res[HING]["gap"], "ci95": ci(d),
                        "p": float(min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (B + 1)))}
    return res


if __name__ == "__main__":
    rows = [compare(STS, MT, "sentiment", "macro_f1"), compare(STE, MT, "emotion", "macro_f1"), compare(STR, MT, "risk", "f1"), compare(STR, MT, "risk", "pr_auc")]
    rows += [compare(STS, HING, "sentiment", "macro_f1", s) for s in (None, EN, HI, "source:tweets-hindi", "source:youtube-hinglish")]
    rows += [compare(GA, HING, "sentiment", "macro_f1", s) for s in (HI, EN)]
    rows += [compare(a, b, "emotion", "macro_f1", s) for a, b in ((IB, XL), (IT, XT)) for s in (EN, HD)]
    rows += [compare("tfidf", STS, "sentiment", "macro_f1"), compare("tfidf", STR, "risk", "f1"), compare("tfidf", STR, "risk", "pr_auc")]
    holm(rows)
    emo = {}
    for sc, nm in ((EN, "en"), (HD, "hi")):
        ms = [json.loads(f.read_text(encoding="utf-8"))["test"]["emotion"]["by_language"][sc.split(":")[1]]["per_class"] for f in sorted((RUNS / XL).glob("seed_*/metrics.json"))]
        emo[nm] = {e: (None if ms[0][e]["f1"] is None else float(np.mean([m[e]["f1"] for m in ms]))) for e in EMOTION_LABELS}
    out = {"n_resamples": B, "planned": rows, "gap": gap(), "youtube_by_video": youtube_by_video(),
           "confusion": {"stress_single": confusion(STR, "risk"), "muril_en": confusion(STS, "sentiment", EN), "hing_en": confusion(HING, "sentiment", EN),
                         "muril_hi": confusion(STS, "sentiment", HI), "hing_hi": confusion(HING, "sentiment", HI)},
           "calibration": {"stress": calibration(STR, "risk"), "stress_multi": calibration(MT, "risk"), "muril_sent": calibration(STS, "sentiment"),
                           "hing_sent": calibration(HING, "sentiment"), "xlmr_emo": calibration(XL, "emotion")},
           "emotion_f1_xlmr": emo}
    (ROOT / "reports/results/extra_analysis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for r in rows:
        print(r["a"][:22], "->", r["b"][:22], r["task"], r["metric"], r["scope"], f"{r['diff']:+.3f}", [round(x, 3) for x in r["ci95"]], "seed+ex", [round(x, 3) for x in r["ci95_seed_and_example"]], f"p={r['p']:.4f} holm={r['p_holm']:.4f}")
    print(json.dumps({k: out[k] for k in ("gap", "youtube_by_video", "confusion", "calibration", "emotion_f1_xlmr")}))
