import { makeCore, postprocess } from "./analyzer-core.js";

// MuRIL (227 MB, int8) is too big for GitHub Pages, so it is served from a Hugging Face model repo.
const M = "models/";
const LOCAL = ["localhost", "127.0.0.1"].includes(location.hostname);
const MURIL_URL = LOCAL ? M + "muril_int8.onnx" : "https://huggingface.co/Faizdevx/multilingual-mental-health-analyzer-onnx/resolve/main/muril_int8.onnx";
const MODELS = { transformer: "MuRIL transformer", bilstm: "BiLSTM", baseline: "TF-IDF + LogReg" };
const TASK_LANGUAGES = { sentiment: ["en-Latn", "hi-Latn"], emotion: ["en-Latn", "hi-Deva"], risk: ["en-Latn"] };
const EMO_COLORS = { anger: "#ff6b6b", disgust: "#a3d977", fear: "#b197fc", joy: "#ffd43b", sadness: "#74c0fc", surprise: "#ffa94d" };
const MAX_CHARS = 5000;

const $ = (s) => document.querySelector(s);
const state = { core: null, common: null, langid: null, baseline: null, wenc: null, benc: null, bilstm: null, muril: null };
const status = {};

function setStatus(name, text, cls) {
  status[name] = { text, cls };
  const el = document.querySelector(`[data-status="${name}"]`);
  if (el) { el.textContent = text; el.className = "pill " + (cls || ""); }
  updateButton();
}

const getJSON = (f) => fetch(M + f).then((r) => { if (!r.ok) throw new Error(f + " " + r.status); return r.json(); });
const getBuf = (f) => fetch(M + f).then((r) => { if (!r.ok) throw new Error(f + " " + r.status); return r.arrayBuffer(); });

// Download with progress, stored in the browser cache so later visits start instantly.
async function fetchCached(url, onProgress) {
  const cache = "caches" in self ? await caches.open("mh-analyzer-models-v1") : null;
  const hit = cache && (await cache.match(url));
  if (hit) return hit.arrayBuffer();
  const res = await fetch(url);
  if (!res.ok) throw new Error("download failed: " + res.status);
  const total = +res.headers.get("content-length") || 238153615;
  const reader = res.body.getReader();
  const parts = []; let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length; onProgress(got / total);
  }
  const blob = new Blob(parts);
  if (cache) { try { await cache.put(url, new Response(blob)); } catch (e) { /* quota: fine, just not cached */ } }
  return blob.arrayBuffer();
}

async function boot() {
  ort.env.wasm.numThreads = 1; // GitHub Pages cannot send the headers needed for threads
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
  ["baseline", "bilstm", "transformer"].forEach((m) => setStatus(m, "loading…", "wait"));
  const [wc, common] = await Promise.all([fetch(M + "wordchars.txt").then((r) => r.text()), getJSON("common.json")]);
  state.core = makeCore(wc); state.common = common;
  const [ls, lb] = await Promise.all([getJSON("langid.json"), getBuf("langid.bin")]);
  state.langid = state.core.langidModel(ls, lb);

  const pBase = Promise.all([getJSON("baseline.json"), getBuf("baseline.bin")]).then(([s, b]) => {
    state.baseline = state.core.baselineModel(s, b); setStatus("baseline", "ready", "ok");
  }).catch((e) => setStatus("baseline", "failed", "bad"));
  const pLstm = Promise.all([getJSON("bilstm_vocab.json"), getBuf("bilstm.onnx")]).then(async ([v, b]) => {
    state.wenc = state.core.wordEncoder(v);
    state.bilstm = await ort.InferenceSession.create(b, { executionProviders: ["wasm"] });
    setStatus("bilstm", "ready", "ok");
  }).catch((e) => { console.error(e); setStatus("bilstm", "failed", "bad"); });
  const pMuril = getJSON("tokenizer.json").then(async (tj) => {
    state.benc = state.core.bertEncoder(tj);
    const buf = await fetchCached(MURIL_URL, (p) => setStatus("transformer", `downloading ${Math.round(p * 100)}%`, "wait"));
    setStatus("transformer", "starting…", "wait");
    state.muril = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    setStatus("transformer", "ready", "ok");
  }).catch((e) => { console.error(e); setStatus("transformer", "failed — refresh to retry", "bad"); });
  await Promise.all([pBase, pLstm, pMuril]);
}

const toI64 = (ids) => new ort.Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, ids.length]);
const arr = (t) => Array.from(t.data);

async function neuralLogits(kind, text) {
  const ml = state.common.max_len;
  const run = async (len) => {
    if (kind === "bilstm") {
      const o = await state.bilstm.run({ input_ids: toI64(state.wenc(text, len)) });
      return { sentiment: arr(o.sentiment), emotion: arr(o.emotion), risk: arr(o.risk), n: state.wenc(text, len).length };
    }
    const ids = state.benc(text, len);
    const o = await state.muril.run({ input_ids: toI64(ids), attention_mask: toI64(ids.map(() => 1)) });
    return { sentiment: arr(o.sentiment), emotion: arr(o.emotion), risk: arr(o.risk), n: ids.length };
  };
  const short = await run(ml.sentiment); // sentiment / emotion use 64 tokens, risk uses 128 (as in training)
  const fullLen = kind === "bilstm" ? state.wenc(text, ml.risk).length : state.benc(text, ml.risk).length;
  const risk = fullLen > short.n ? (await run(ml.risk)).risk : short.risk;
  return { sentiment: short.sentiment, emotion: short.emotion, risk };
}

async function predict(model, rawText) {
  const text = state.core.cleanText(rawText).slice(0, MAX_CHARS);
  const lang = state.langid(text);
  const t0 = performance.now();
  const logits = model === "baseline" ? state.baseline.logits(text) : await neuralLogits(model, text);
  const ms = performance.now() - t0;
  const out = postprocess(logits, state.common.calibration[model], state.common.labels);
  const validated = Object.fromEntries(Object.entries(TASK_LANGUAGES).map(([t, ls]) => [t, ls.includes(lang.language_tag)]));
  return { ...out, lang, validated, ms, model };
}

const ready = (m) => (m === "baseline" ? state.baseline : m === "bilstm" ? state.bilstm : state.muril);
function selectedModels() { const v = $("#model").value; return v === "all" ? ["transformer", "bilstm", "baseline"] : [v]; }
function updateButton() {
  const btn = $("#go"); if (!btn || !state.core) return;
  const ok = selectedModels().some(ready);
  btn.disabled = !ok; btn.textContent = ok ? "Analyze text" : "Loading models…";
}

// ------------------------------------------------------------------ rendering
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pct = (p) => (p * 100).toFixed(1) + "%";
const bar = (label, p, color, mark) => `<div class="bar"><span class="bl">${label}</span><span class="bt"><i style="width:${pct(p)};background:${color}"></i>${mark != null ? `<b class="thr" style="left:${pct(mark)}" title="decision threshold ${mark.toFixed(2)}"></b>` : ""}</span><span class="bv">${pct(p)}</span></div>`;
const badge = (ok) => ok ? `<span class="vb ok">evaluated for this language</span>` : `<span class="vb no">not validated for this language</span>`;

function card(r) {
  const thr = state.common.calibration[r.model].emotion_thresholds;
  const sentC = { negative: "#ff6b6b", neutral: "#adb5bd", positive: "#51cf66" };
  const stress = r.risk === "stress";
  return `<div class="res">
   <div class="rh"><h3>${MODELS[r.model]}</h3><span class="ms">${r.ms.toFixed(0)} ms in your browser</span></div>
   <div class="kv"><div><small>Language</small><b>${esc(r.lang.language_name)}${r.lang.script !== "Zyyy" ? " · " + r.lang.script : ""}</b><small>${esc(r.lang.language_tag)} · confidence ${(r.lang.confidence * 100).toFixed(0)}%</small></div>
   <div><small>Sentiment</small><b class="s-${r.sentiment}">${r.sentiment}</b></div>
   <div><small>Emotion</small><b>${r.emotions_detected.length ? r.emotions_detected.map((e) => e.label).join(", ") : "none above threshold"}</b></div>
   <div><small>Stress-language signal</small><b class="${stress ? "warnc" : ""}">${stress ? "elevated" : "not elevated"} (${pct(r.risk_probability)})</b></div></div>
   <div class="cols">
    <div><h4>Sentiment ${badge(r.validated.sentiment)}</h4>${Object.entries(r.sentiment_probabilities).map(([k, v]) => bar(k, v, sentC[k])).join("")}</div>
    <div><h4>Emotion ${badge(r.validated.emotion)}</h4>${Object.entries(r.emotion_probabilities).map(([k, v], j) => bar(k, v, EMO_COLORS[k], thr[j])).join("")}</div>
    <div><h4>Stress language ${badge(r.validated.risk)}</h4>${bar("stress", r.risk_probability, "#f59f00", 0.5)}${bar("non-stress", 1 - r.risk_probability, "#4dabf7")}
     <p class="tiny">Trained on English Reddit posts (Dreaddit). For Hindi and Hinglish this output is an unvalidated zero-shot transfer.</p></div>
   </div></div>`;
}

async function analyze() {
  const text = $("#text").value.trim();
  if (!text) { $("#text").focus(); return; }
  const models = selectedModels().filter(ready);
  $("#go").disabled = true; $("#go").textContent = "Running…";
  try {
    const rs = [];
    for (const m of models) rs.push(await predict(m, text));
    const anyStress = rs.some((r) => r.risk === "stress");
    $("#out").innerHTML = (anyStress ? `<div class="safety"><b>This result indicates language associated with elevated distress. This tool is not a medical diagnostic system.</b> If this reflects an immediate safety concern, please seek help from a qualified professional or local emergency/crisis service. Directories: <a href="https://findahelpline.com" target="_blank" rel="noopener">Find a Helpline</a> · <a href="https://www.iasp.info/crisis-centres-helplines/" target="_blank" rel="noopener">IASP crisis centres</a>.</div>` : "")
      + rs.map(card).join("") + (models.length < selectedModels().length ? `<p class="tiny">MuRIL is still loading; its result will be available once the download finishes.</p>` : "");
  } catch (e) { console.error(e); $("#out").innerHTML = `<div class="safety">Something went wrong: ${esc(e.message)}</div>`; }
  updateButton();
}

async function batch() {
  const lines = $("#btext").value.split("\n").map((s) => s.trim()).filter(Boolean).slice(0, 200);
  const m = $("#bmodel").value;
  if (!lines.length || !ready(m)) return;
  $("#bgo").disabled = true;
  const rows = [];
  for (let i = 0; i < lines.length; i++) { $("#bgo").textContent = `Running ${i + 1}/${lines.length}…`; rows.push(await predict(m, lines[i])); }
  const head = ["text", "language", "sentiment", "emotions", "stress_probability"];
  const data = rows.map((r, i) => [lines[i], r.lang.language_tag, r.sentiment, r.emotions_detected.map((e) => e.label).join("|") || "none", r.risk_probability]);
  $("#bout").innerHTML = `<div class="tbl"><table><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr>${data.map((d) => `<tr>${d.map((c) => `<td>${esc(c)}</td>`).join("")}</tr>`).join("")}</table></div>`;
  const csvCell = (c) => { let s = String(c); if (/^[=+\-@\t\r]/.test(s)) s = "'" + s; return '"' + s.replace(/"/g, '""') + '"'; };
  const csv = [head, ...data].map((r) => r.map(csvCell).join(",")).join("\n");
  const a = $("#bdl"); a.href = URL.createObjectURL(new Blob(["﻿" + csv], { type: "text/csv" })); a.hidden = false;
  $("#bgo").disabled = false; $("#bgo").textContent = "Run batch";
}

document.addEventListener("DOMContentLoaded", () => {
  $("#go").onclick = analyze;
  $("#model").onchange = updateButton;
  $("#text").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) analyze(); });
  document.querySelectorAll(".chip").forEach((c) => (c.onclick = () => { $("#text").value = c.textContent; analyze(); }));
  $("#bgo").onclick = batch;
  boot().catch((e) => { console.error(e); $("#out").innerHTML = `<div class="safety">Could not load the models: ${esc(e.message)}</div>`; });
});

// exposed for the in-browser parity check (web/test/check.html)
window.__analyzer = { state, predict, ready };
