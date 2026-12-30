"""Export the trained models for in-browser inference (GitHub Pages demo).

  baseline  -> TF-IDF vocabularies + idf + LR weights (JSON + float32 .bin), scored in JavaScript
  langid    -> same format for the Latin-script English / Romanized-Hindi classifier
  bilstm    -> ONNX (batch 1, no padding, so packing is not needed) + word vocabulary
  transformer -> ONNX with weight-only int8 weights (fp32 activations) + MuRIL tokenizer files

Usage: python scripts/export_web.py OUT_DIR
Outputs are verified against the PyTorch / sklearn models by scripts/check_web_export.py.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import CKPT_DIR, EMOTION_LABELS, RISK_LABELS, SENTIMENT_LABELS  # noqa: E402
from src.models.io import load_checkpoint  # noqa: E402
from src.models.multitask import masked_mean_max  # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "web" / "models")
OUT.mkdir(parents=True, exist_ok=True)


def word_char_ranges() -> str:
    """Python's Unicode \\w as a JS character class, so JS tokenisation matches Python exactly."""
    w = re.compile(r"\w")
    ranges, start, prev = [], None, None
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            ok = False
        else:
            ok = bool(w.match(chr(cp)))
        if ok and start is None:
            start = cp
        if not ok and start is not None:
            ranges.append((start, cp - 1))
            start = None
    if start is not None:
        ranges.append((start, 0x10FFFF))
    f = lambda c: f"\\u{{{c:x}}}"
    return "".join(f(a) if a == b else f"{f(a)}-{f(b)}" for a, b in ranges)


def vec_spec(v, offset: int) -> dict:
    p = v.get_params()
    return {"analyzer": p["analyzer"], "ngram_range": list(p["ngram_range"]), "lowercase": p["lowercase"],
            "sublinear_tf": p["sublinear_tf"], "norm": p["norm"], "offset": offset, "vocab": {k: int(i) for k, i in v.vocabulary_.items()}}


def write_bin(name: str, arrays: dict[str, np.ndarray]) -> dict:
    """Concatenate float32 arrays into one file; return {key: [offset, length, shape]} (offsets in floats)."""
    layout, chunks, off = {}, [], 0
    for k, a in arrays.items():
        a = np.ascontiguousarray(a, dtype=np.float32)
        layout[k] = [off, int(a.size), list(a.shape)]
        chunks.append(a.ravel())
        off += a.size
    np.concatenate(chunks).tofile(OUT / name)
    return layout


def export_baseline():
    b = joblib.load(CKPT_DIR / "baseline" / "model.joblib")
    nw = len(b.vec_w.vocabulary_)
    arrays = {"idf_w": b.vec_w.idf_, "idf_c": b.vec_c.idf_}
    heads = {}
    for task, m in b.models.items():
        if task == "emotion":
            arrays["coef_emotion"] = np.stack([mm.coef_[0] for mm in m])
            arrays["b_emotion"] = np.array([mm.intercept_[0] for mm in m])
            heads[task] = "decision"
        else:
            arrays[f"coef_{task}"] = m.coef_
            arrays[f"b_{task}"] = m.intercept_
            heads[task] = "binary_logproba" if m.coef_.shape[0] == 1 else "softmax_logproba"
    layout = write_bin("baseline.bin", arrays)
    spec = {"vectorizers": [vec_spec(b.vec_w, 0), vec_spec(b.vec_c, nw)], "n_features": nw + len(b.vec_c.vocabulary_),
            "heads": heads, "layout": layout, "bin": "baseline.bin"}
    (OUT / "baseline.json").write_text(json.dumps(spec, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("baseline", spec["n_features"], "features")


def export_langid():
    p = joblib.load(CKPT_DIR / "langid" / "latn_en_hi.joblib")
    v, lr = p.steps[0][1], p.steps[1][1]
    layout = write_bin("langid.bin", {"idf": v.idf_, "coef": lr.coef_, "b": lr.intercept_})
    spec = {"vectorizer": vec_spec(v, 0), "classes": list(lr.classes_), "layout": layout, "bin": "langid.bin"}
    (OUT / "langid.json").write_text(json.dumps(spec, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("langid classes", spec["classes"])


class LstmExport(nn.Module):
    """Batch-1 BiLSTM forward without packing (no padding at batch 1, so identical to the packed path)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids):
        mask = torch.ones_like(input_ids)
        out, _ = self.m.lstm(self.m.emb(input_ids))
        z = self.m.shared(masked_mean_max(out, mask))
        return self.m.heads["sentiment"](z), self.m.heads["emotion"](z), self.m.heads["risk"](z)


class TransformerExport(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        h = self.m.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        z = self.m.shared(self.m._pool(h, attention_mask))
        return self.m.heads["sentiment"](z), self.m.heads["emotion"](z), self.m.heads["risk"](z)


def export_bilstm():
    model, tok, meta = load_checkpoint(CKPT_DIR / "bilstm", "cpu")
    ids = torch.tensor([[5, 6, 7, 8]])
    torch.onnx.export(LstmExport(model).eval(), (ids,), OUT / "bilstm.onnx", input_names=["input_ids"],
                      output_names=["sentiment", "emotion", "risk"], dynamic_axes={"input_ids": {1: "seq"}}, opset_version=17, dynamo=False)
    (OUT / "bilstm_vocab.json").write_text(json.dumps(tok.itos, ensure_ascii=False), encoding="utf-8")
    print("bilstm onnx", (OUT / "bilstm.onnx").stat().st_size // 1024, "KB")


import onnx  # noqa: E402
from onnx import TensorProto, helper, numpy_helper  # noqa: E402


def weight_only_int8(src, dst):
    m = onnx.load(src)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    new_nodes, drop = [], set()
    for node in g.node:
        if node.op_type == "MatMul" and node.input[1] in inits and len(inits[node.input[1]].dims) == 2:
            name = node.input[1]
            W = numpy_helper.to_array(inits[name]).astype(np.float32)
            s = np.maximum(np.abs(W).max(0), 1e-12) / 127.0
            q = np.clip(np.round(W / s), -127, 127).astype(np.int8)
            g.initializer.extend([numpy_helper.from_array(q, name + "_q"), numpy_helper.from_array(s.astype(np.float32), name + "_s"),
                                  numpy_helper.from_array(np.zeros_like(s, dtype=np.int8), name + "_z")])
            new_nodes.append(helper.make_node("DequantizeLinear", [name + "_q", name + "_s", name + "_z"], [name + "_dq"], axis=1, name=name + "_DQ"))
            node.input[1] = name + "_dq"; drop.add(name)
        new_nodes.append(node)
    # word embeddings: gather int8 rows first, then scale (never dequantize the whole 197k x 768 table)
    out_nodes = []
    for node in new_nodes:
        if node.op_type == "Gather" and node.input[0] in inits and len(inits[node.input[0]].dims) == 2 and inits[node.input[0]].dims[0] > 100000:
            name, ids, out = node.input[0], node.input[1], node.output[0]
            E = numpy_helper.to_array(inits[name]).astype(np.float32)
            s = np.maximum(np.abs(E).max(1), 1e-12) / 127.0
            q = np.clip(np.round(E / s[:, None]), -127, 127).astype(np.int8)
            g.initializer.extend([numpy_helper.from_array(q, name + "_q"), numpy_helper.from_array(s.astype(np.float32), name + "_s"),
                                  numpy_helper.from_array(np.array([-1], dtype=np.int64), name + "_ax")])
            out_nodes += [helper.make_node("Gather", [name + "_q", ids], [out + "_gq"], axis=0),
                          helper.make_node("Cast", [out + "_gq"], [out + "_gf"], to=TensorProto.FLOAT),
                          helper.make_node("Gather", [name + "_s", ids], [out + "_gs"], axis=0),
                          helper.make_node("Unsqueeze", [out + "_gs", name + "_ax"], [out + "_gsu"]),
                          helper.make_node("Mul", [out + "_gf", out + "_gsu"], [out])]
            drop.add(name)
        else:
            out_nodes.append(node)
    del g.node[:]; g.node.extend(out_nodes)
    keep = [i for i in g.initializer if i.name not in drop]
    del g.initializer[:]; g.initializer.extend(keep)
    onnx.checker.check_model(m)
    onnx.save(m, dst)


def export_transformer():
    model, tok, meta = load_checkpoint(CKPT_DIR / "transformer", "cpu")
    enc = tok.tok(["hello world"], return_tensors="pt")
    tmp = OUT / "muril_fp32.onnx"
    torch.onnx.export(TransformerExport(model).eval(), (enc["input_ids"], enc["attention_mask"]), tmp,
                      input_names=["input_ids", "attention_mask"], output_names=["sentiment", "emotion", "risk"],
                      dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}},
                      opset_version=17, dynamo=False)
    # weight-only int8 (activations stay fp32): onnxruntime's dynamic int8 also quantizes activations and changed
    # ~45% of MuRIL's emotion predictions; weight-only keeps ~95-99% agreement at the same size.
    weight_only_int8(str(tmp), str(OUT / "muril_int8.onnx"))
    print("muril fp32", tmp.stat().st_size >> 20, "MB  int8", (OUT / "muril_int8.onnx").stat().st_size >> 20, "MB")
    for f in (CKPT_DIR / "transformer" / "tokenizer").iterdir():
        shutil.copy2(f, OUT / f.name)


def export_common():
    cal = {n: json.loads((CKPT_DIR / n / "calibration.json").read_text(encoding="utf-8")) for n in ("baseline", "bilstm", "transformer")}
    common = {"labels": {"sentiment": SENTIMENT_LABELS, "emotion": EMOTION_LABELS, "risk": RISK_LABELS}, "calibration": cal,
              "max_len": {"sentiment": 64, "emotion": 64, "risk": 128}}
    (OUT / "common.json").write_text(json.dumps(common, indent=1), encoding="utf-8")
    (OUT / "wordchars.txt").write_text(word_char_ranges(), encoding="utf-8")


if __name__ == "__main__":
    parts = sys.argv[2:] or ["common", "baseline", "langid", "bilstm", "transformer"]
    for p in parts:
        globals()[f"export_{p}"]()
