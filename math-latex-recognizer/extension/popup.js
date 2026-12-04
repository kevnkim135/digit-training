// Popup / window UI. Everything runs locally in the browser: preprocessing
// (lib/preprocess.js) and the CNN (lib/cnn.js, weights in model/). No server.

import { EmptyInputError, MAX_DIMENSION, IMG_SIZE, preprocessRGBA, renderStrokes } from "./lib/preprocess.js";
import { SymbolCNN } from "./lib/cnn.js";

const PAD_W = 340;
const PAD_H = 220;
const LINE_WIDTH = 6;

const $ = (id) => document.getElementById(id);

let model = null;
let autoCopy = true;
let wrap = true; // wrap in $$ ... $$ (off = bare LaTeX, for building up an expression)
let chosen = null; // the candidate currently chosen
let pending = null; // input waiting for the model to finish loading

// ------------------------------------------------------------------ UI helpers

function setStatus(msg, kind) {
  const el = $("status");
  el.textContent = msg;
  el.className = "status" + (kind ? " " + kind : "");
}

function showPanel(name) {
  for (const p of ["draw", "image"]) {
    const active = p === name;
    $("panel-" + p).hidden = !active;
    $("tab-" + p).classList.toggle("active", active);
    $("tab-" + p).setAttribute("aria-selected", String(active));
  }
}

$("tab-draw").addEventListener("click", () => showPanel("draw"));
$("tab-image").addEventListener("click", () => {
  showPanel("image");
  $("drop").focus();
});

$("autocopy").addEventListener("change", (e) => {
  autoCopy = e.target.checked;
  chrome.storage.sync.set({ autoCopy });
});

// Bare LaTeX gets a trailing space so consecutive pastes don't merge
// (e.g. "\\forall" followed by "x" must not become "\\forallx").
function formatLatex(latex) {
  return wrap ? `$$ ${latex} $$` : `${latex} `;
}

$("wrap").addEventListener("change", (e) => {
  wrap = e.target.checked;
  chrome.storage.sync.set({ wrap });
  if (chosen) $("docs").value = formatLatex(chosen.latex);
});

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const input = $("docs");
    input.value = text;
    input.select();
    document.execCommand("copy");
  }
}

// ------------------------------------------------------------------ prediction

// input: () => Float32Array(1024), so preprocessing errors are reported the same way
async function classify(makeInput) {
  if (!model) {
    pending = makeInput;
    setStatus("Loading model…");
    return;
  }
  const t0 = performance.now();
  let x;
  try {
    x = makeInput();
  } catch (err) {
    setStatus(err instanceof EmptyInputError ? "Nothing to recognise: " + err.message : "Error: " + err.message, "err");
    return;
  }
  const candidates = model.topK(x, 5);
  const ms = Math.round(performance.now() - t0);
  render(candidates, x);
  const docs = formatLatex(candidates[0].latex);
  if (autoCopy) {
    await copyText(docs);
    setStatus(`Copied ${docs.trim()}. Paste it into your doc. (${ms} ms)`, "ok");
  } else {
    setStatus(`${ms} ms`);
  }
}

function drawPreview(x) {
  const ctx = $("preview").getContext("2d");
  const img = ctx.createImageData(IMG_SIZE, IMG_SIZE);
  for (let i = 0; i < x.length; i++) {
    const v = x[i] ? 0 : 255;
    img.data.set([v, v, v, 255], 4 * i);
  }
  ctx.putImageData(img, 0, 0);
}

function render(candidates, x) {
  $("result").hidden = false;
  showChoice(candidates[0]);
  drawPreview(x);
  const list = $("cands");
  list.replaceChildren();
  candidates.forEach((c, i) => {
    const li = document.createElement("li");
    li.className = "cand" + (i === 0 ? " chosen" : "");
    li.title = "Use this symbol";
    const g = document.createElement("span");
    g.className = "g";
    g.textContent = c.unicode;
    const code = document.createElement("code");
    code.textContent = c.latex;
    const bar = document.createElement("div");
    bar.className = "bar";
    const fill = document.createElement("span");
    fill.style.width = (c.probability * 100).toFixed(1) + "%";
    bar.appendChild(fill);
    const pct = document.createElement("span");
    pct.className = "pct";
    pct.textContent = (c.probability * 100).toFixed(1) + "%";
    li.append(g, code, bar, pct);
    li.addEventListener("click", async () => {
      document.querySelectorAll(".cand").forEach((el) => el.classList.remove("chosen"));
      li.classList.add("chosen");
      showChoice(c);
      const text = formatLatex(c.latex);
      await copyText(text);
      setStatus(`Copied ${text.trim()}`, "ok");
    });
    list.appendChild(li);
  });
}

function showChoice(c) {
  chosen = c;
  $("glyph").textContent = c.unicode;
  $("latex").textContent = c.latex;
  $("name").textContent = c.name;
  $("docs").value = formatLatex(c.latex);
}

$("copy").addEventListener("click", async () => {
  await copyText($("docs").value);
  setStatus("Copied " + $("docs").value.trim(), "ok");
});

// ------------------------------------------------------------------ drawing

const canvas = $("pad");
const ctx = canvas.getContext("2d");
const dpr = window.devicePixelRatio || 1;
canvas.width = PAD_W * dpr;
canvas.height = PAD_H * dpr;
ctx.scale(dpr, dpr);

let strokes = [];
let current = null;
let predictTimer = null;

function redraw() {
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, PAD_W, PAD_H);
  ctx.strokeStyle = "#111";
  ctx.fillStyle = "#111";
  ctx.lineWidth = LINE_WIDTH;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (const s of strokes) {
    if (s.length === 1) {
      ctx.beginPath();
      ctx.arc(s[0][0], s[0][1], LINE_WIDTH / 2, 0, Math.PI * 2);
      ctx.fill();
      continue;
    }
    ctx.beginPath();
    ctx.moveTo(s[0][0], s[0][1]);
    for (let i = 1; i < s.length; i++) ctx.lineTo(s[i][0], s[i][1]);
    ctx.stroke();
  }
}

function pointFrom(e) {
  const r = canvas.getBoundingClientRect();
  return [(e.clientX - r.left) * (PAD_W / r.width), (e.clientY - r.top) * (PAD_H / r.height)];
}

function scheduleClassify(delay) {
  clearTimeout(predictTimer);
  const snapshot = strokes.map((s) => s.slice());
  predictTimer = setTimeout(() => {
    predictTimer = null;
    classify(() => renderStrokes(snapshot));
  }, delay);
}

canvas.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  canvas.setPointerCapture(e.pointerId);
  clearTimeout(predictTimer);
  current = [pointFrom(e)];
  strokes.push(current);
  redraw();
});
canvas.addEventListener("pointermove", (e) => {
  if (!current) return;
  const p = pointFrom(e);
  const last = current[current.length - 1];
  if (Math.hypot(p[0] - last[0], p[1] - last[1]) < 1.5) return;
  current.push(p);
  redraw();
});
function endStroke() {
  if (!current) return;
  current = null;
  scheduleClassify(250);
}
canvas.addEventListener("pointerup", endStroke);
canvas.addEventListener("pointercancel", endStroke);

function clearPad() {
  strokes = [];
  current = null;
  chosen = null;
  clearTimeout(predictTimer);
  redraw();
  $("result").hidden = true;
  setStatus("");
}

function undo() {
  strokes.pop();
  redraw();
  if (strokes.length) scheduleClassify(150);
  else clearPad();
}

$("clear").addEventListener("click", clearPad);
$("undo").addEventListener("click", undo);
window.addEventListener("keydown", (e) => {
  const typing = e.target instanceof HTMLInputElement;
  if (e.key === "Enter" && !e.shiftKey && !e.ctrlKey && !e.metaKey && !e.altKey && !e.repeat) {
    if (e.target instanceof HTMLButtonElement) return; // let Enter activate the focused button
    e.preventDefault();
    insertAndReset();
    return;
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !$("panel-draw").hidden && !typing) {
    e.preventDefault();
    undo();
  }
});

// ------------------------------------------------------------------ Enter: insert into the page

// Runs inside the active tab (MAIN world). Google Docs draws its text on a canvas
// and listens for input on a hidden iframe, so we hand it a synthetic paste
// event there, which Docs handles like a real paste (including LaTeX detection),
// falling back to typing the text if Docs doesn't take it.
// On other pages, insert into the focused text field.
function insertIntoPage(text) {
  const iframe = document.querySelector("iframe.docs-texteventtarget-iframe");
  if (iframe) {
    const doc = iframe.contentDocument;
    const target = doc && (doc.querySelector("[contenteditable=true]") || doc.body);
    if (!target) return "none";
    const win = iframe.contentWindow;
    const data = new win.DataTransfer();
    data.setData("text/plain", text);
    const evt = new win.ClipboardEvent("paste", { clipboardData: data, bubbles: true, cancelable: true });
    // Docs calls preventDefault() when it handles a paste; if it ignored ours, type it instead
    if (!target.dispatchEvent(evt)) return "docs";
    target.focus();
    return doc.execCommand("insertText", false, text) ? "docs" : "none";
  }
  const el = document.activeElement;
  if (el && (el.isContentEditable || el instanceof HTMLTextAreaElement ||
             (el instanceof HTMLInputElement && /^(text|search|url|email|)$/.test(el.type)))) {
    return document.execCommand("insertText", false, text) ? "field" : "none";
  }
  return "none";
}

async function sendToPage(text) {
  try {
    const [tab] = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
    if (!tab?.id || !/^https?:/.test(tab.url || "")) return "none";
    const [res] = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      world: "MAIN",
      func: insertIntoPage,
      args: [text],
    });
    return res?.result || "none";
  } catch {
    return "none"; // no access to this tab (e.g. chrome:// pages, or opened from the context menu)
  }
}

let inserting = false;

async function insertAndReset() {
  if (inserting) return;
  inserting = true;
  try {
    // finish a prediction that is still waiting on the debounce timer
    if (!$("panel-draw").hidden && strokes.length && predictTimer !== null) {
      clearTimeout(predictTimer);
      predictTimer = null;
      const snapshot = strokes.map((st) => st.slice());
      await classify(() => renderStrokes(snapshot));
    }
    if (!chosen) return;
    const text = formatLatex(chosen.latex);
    await copyText(text); // clipboard fallback either way
    const where = await sendToPage(text);
    if (!$("panel-draw").hidden) clearPad();
    else $("result").hidden = true;
    chosen = null;
    if (where === "docs") setStatus(`Inserted ${text.trim()} into Google Docs.`, "ok");
    else if (where === "field") setStatus(`Inserted ${text.trim()}.`, "ok");
    else setStatus(`Copied ${text.trim()}. Click in your doc and press ⌘V / Ctrl+V.`, "ok");
  } finally {
    inserting = false;
  }
}

// ------------------------------------------------------------------ images

function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("could not decode the image"));
    img.src = src;
  });
}

// Decodes any browser-supported image (PNG, JPEG, WebP, GIF, SVG, AVIF…) to
// RGBA pixels. Images larger than MAX_DIMENSION are scaled down to fit.
async function blobToRGBA(blob) {
  const url = URL.createObjectURL(blob);
  try {
    const img = await loadImageElement(url);
    const w0 = img.naturalWidth || 512; // SVGs may have no intrinsic size
    const h0 = img.naturalHeight || 512;
    const s = Math.min(1, MAX_DIMENSION / Math.max(w0, h0));
    const w = Math.max(1, Math.round(w0 * s));
    const h = Math.max(1, Math.round(h0 * s));
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const cctx = c.getContext("2d", { willReadFrequently: true });
    cctx.drawImage(img, 0, 0, w, h);
    return { data: cctx.getImageData(0, 0, w, h).data, width: w, height: h };
  } finally {
    URL.revokeObjectURL(url);
  }
}

async function handleImageBlob(blob) {
  showPanel("image");
  $("permission").hidden = true;
  if (!blob || !blob.type.startsWith("image/")) {
    setStatus("That isn't an image.", "err");
    return;
  }
  try {
    const { data, width, height } = await blobToRGBA(blob);
    const preview = $("source");
    if (preview.src.startsWith("blob:")) URL.revokeObjectURL(preview.src);
    preview.src = URL.createObjectURL(blob);
    preview.hidden = false;
    $("drop-hint").hidden = true;
    await classify(() => preprocessRGBA(data, height, width));
  } catch (err) {
    setStatus("Error: " + err.message, "err");
  }
}

async function fetchImage(src) {
  setStatus("Loading image…");
  try {
    const res = await fetch(src, { credentials: "include" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    await handleImageBlob(await res.blob());
  } catch (err) {
    setStatus(`Couldn't load the image (${err.message}). Copy it and paste here instead.`, "err");
  }
}

// Images from web pages (right-click menu or drag & drop). Access to the
// image's site is requested only when needed (optional_host_permissions).
async function loadImageFromUrl(src) {
  showPanel("image");
  let url;
  try {
    url = new URL(src);
  } catch {
    setStatus("Invalid image address.", "err");
    return;
  }
  if (url.protocol === "data:") {
    await fetchImage(src);
    return;
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") {
    setStatus(`This image (${url.protocol}) can't be read directly. Copy it and paste here instead.`, "err");
    return;
  }
  const origin = `${url.protocol}//${url.hostname}/*`;
  if (await chrome.permissions.contains({ origins: [origin] })) {
    await fetchImage(src);
    return;
  }
  $("permission-text").textContent = `Allow reading images from ${url.hostname}?`;
  $("permission").hidden = false;
  $("grant").onclick = async () => {
    // Must run inside the click handler (user gesture).
    const granted = await chrome.permissions.request({ origins: [origin] });
    $("permission").hidden = true;
    if (granted) await fetchImage(src);
    else setStatus("Permission denied. You can still copy the image and paste it here.", "err");
  };
}

$("file").addEventListener("change", (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (file) handleImageBlob(file);
});

const drop = $("drop");
drop.addEventListener("dragover", (e) => {
  e.preventDefault();
  drop.classList.add("over");
});
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  const file = [...e.dataTransfer.files].find((f) => f.type.startsWith("image/"));
  if (file) {
    handleImageBlob(file);
    return;
  }
  const uri = e.dataTransfer.getData("text/uri-list").split("\n").find((l) => l && !l.startsWith("#"));
  if (uri) loadImageFromUrl(uri.trim());
});

// Paste a screenshot anywhere in the popup (text pastes are left alone).
document.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (!item) return;
  e.preventDefault();
  handleImageBlob(item.getAsFile());
});

// ------------------------------------------------------------------ startup

(async () => {
  redraw();
  const settings = await chrome.storage.sync.get({ autoCopy: true, wrap: true });
  autoCopy = Boolean(settings.autoCopy);
  $("autocopy").checked = autoCopy;
  wrap = Boolean(settings.wrap);
  $("wrap").checked = wrap;

  const src = new URLSearchParams(location.search).get("src");
  if (src) loadImageFromUrl(src); // opened from the right-click menu

  try {
    model = await SymbolCNN.load(chrome.runtime.getURL("model/"));
    $("model-info").textContent = `model ${model.version}`;
    if (pending) {
      const make = pending;
      pending = null;
      await classify(make);
    }
  } catch (err) {
    setStatus("Could not load the model: " + err.message, "err");
  }
})();
