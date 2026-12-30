"""Write Python reference outputs (cleaning, token ids, baseline logits, language ID) for web/test/parity.mjs.
Output stays local (web/test/parity_ref.json is git-ignored): it contains dataset text."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import pandas as pd
from src.preprocessing import clean_text
from src.langid import detect_language
from src.models.baseline import TfidfBaseline
from src.models.tokenization import HFTokenizer, WordTokenizer

texts = []
for t in ("sentiment", "emotion", "risk"):
    df = pd.read_csv(ROOT / "data/processed" / f"{t}.csv", keep_default_na=False)
    texts += df[df.split == "test"].text.tolist()
texts += ["Email me at a.b+c@ex-ample.co.in, call +91 98765 43210 or @someone_x www.site.com/x", "ＦＵＬＬ　ｗｉｄｔｈ ①", "", "   ", "😀😀 !!",
          "café naïve Ångström", "#hashtag yaar kya scene hai", "१२३४५६७८९० phone", "tab\tnew\nline", "ड़ क़ ख़ ज़", "x" * 150]
b = TfidfBaseline.load(ROOT / "checkpoints/baseline/model.joblib")
w = WordTokenizer.from_json((ROOT / "checkpoints/bilstm/vocab.json").read_text(encoding="utf-8"))
h = HFTokenizer(str(ROOT / "checkpoints/transformer/tokenizer"))
out = []
cl = [clean_text(t) for t in texts]
bl = {k: b.predict_logits(k, cl) for k in ("sentiment", "emotion", "risk")}
for i, (t, c) in enumerate(zip(texts, cl)):
    lg = detect_language(c)
    out.append({"raw": t, "clean": c, "w64": w.encode_one(c, 64), "w128": w.encode_one(c, 128),
                "b64": h.tok(c, truncation=True, max_length=64)["input_ids"], "b128": h.tok(c, truncation=True, max_length=128)["input_ids"],
                "base": {k: [round(float(v), 6) for v in bl[k][i]] for k in bl}, "lang": [lg["language_tag"], lg["confidence"], lg["method"]]})
(Path(__file__).parent / "parity_ref.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
print(len(out), "cases")
