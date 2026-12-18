// node web/test/parity.mjs : compare the JS port with Python reference outputs (web/test/dump_parity.py)
import fs from "node:fs";
import { makeCore } from "../analyzer-core.js";
const M = new URL("../models/", import.meta.url);
const rd = (f) => fs.readFileSync(new URL(f, M));
const buf = (f) => { const b = rd(f); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const core = makeCore(rd("wordchars.txt").toString("utf8"));
const base = core.baselineModel(JSON.parse(rd("baseline.json")), buf("baseline.bin"));
const lid = core.langidModel(JSON.parse(rd("langid.json")), buf("langid.bin"));
const wenc = core.wordEncoder(JSON.parse(rd("bilstm_vocab.json")));
const benc = core.bertEncoder(JSON.parse(rd("tokenizer.json")));
const ref = JSON.parse(fs.readFileSync(new URL("parity_ref.json", import.meta.url)));
const bad = { clean: 0, w: 0, b: 0, base: 0, lang: 0, langconf: 0 }; const ex = {};
const eq = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
let maxd = 0;
for (const r of ref) {
  const c = core.cleanText(r.raw);
  if (c !== r.clean) { bad.clean++; ex.clean ??= [r.raw, c, r.clean]; }
  if (!eq(wenc(r.clean, 64), r.w64) || !eq(wenc(r.clean, 128), r.w128)) { bad.w++; ex.w ??= r.clean; }
  if (!eq(benc(r.clean, 64), r.b64) || !eq(benc(r.clean, 128), r.b128)) { bad.b++; ex.b ??= [r.clean, benc(r.clean, 128), r.b128]; }
  const lg = base.logits(r.clean);
  for (const k of ["sentiment", "emotion", "risk"]) lg[k].forEach((v, i) => { const d = Math.abs(v - r.base[k][i]); maxd = Math.max(maxd, d); if (d > 1e-3) { bad.base++; ex.base ??= [r.clean, k, lg[k], r.base[k]]; } });
  const L = lid(r.clean);
  const pyTag = r.lang[2] === "lingua" ? null : r.lang[0]; // lingua's other-Latin-language path is not ported
  if (pyTag && L.language_tag !== pyTag && !(r.lang[0] === "mr-Deva")) { bad.lang++; ex.lang ??= [r.clean, L, r.lang]; }
  if (r.lang[2] === "char-ngram-classifier" && Math.abs(L.confidence - r.lang[1]) > 1e-3) { bad.langconf++; ex.langconf ??= [r.clean, L.confidence, r.lang]; }
}
const mr = ref.filter((r) => r.lang[0] === "mr-Deva").length, lin = ref.filter((r) => r.lang[2] === "lingua").length;
console.log(`${ref.length} cases; mismatches:`, bad, `max |baseline logit diff| = ${maxd.toExponential(2)}; Python said Marathi for ${mr}, other Latin language for ${lin}`);
for (const [k, v] of Object.entries(ex)) console.log(k, JSON.stringify(v).slice(0, 600));
