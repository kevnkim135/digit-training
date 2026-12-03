"use strict";

// Popup / window UI. Talks to the local FastAPI backend (default
// http://127.0.0.1:8000), which runs the trained CNN.

const DEFAULT_SERVER = "http://127.0.0.1:8000";
const MAX_IMAGE_CHARS = 2_900_000; // backend limit is 3,000,000 base64 chars
const MAX_IMAGE_SIDE = 2000;
const PAD_W = 340;
const PAD_H = 220;
const LINE_WIDTH = 6;

const $ = (id) => document.getElementById(id);

let server = DEFAULT_SERVER;
let autoCopy = true;
let requestSeq = 0;

// ------------------------------------------------------------------ settings

function isAllowedServer(url) {
  // host_permissions in manifest.json cover only these hosts (any port).
  try {
    const u = new URL(url);
    return u.protocol === "http:" && (u.hostname === "127.0.0.1" || u.hostname === "localhost");
  } catch {
    return false;
  }
}

async function loadSettings() {
  const s = await chrome.storage.sync.get({ serverUrl: DEFAULT_SERVER, autoCopy: true });
  server = isAllowedServer(s.serverUrl) ? s.serverUrl.replace(/\/+$/, "") : DEFAULT_SERVER;
  autoCopy = Boolean(s.autoCopy);
  $("server").value = server;
  $("server-shown").textContent = server;
  $("autocopy").checked = autoCopy;
}

$("autocopy").addEventListener("change", (e) => {
  autoCopy = e.target.checked;
  chrome.storage.sync.set({ autoCopy });
});

$("save-server").addEventListener("click", async () => {
  const value = $("server").value.trim().replace(/\/+$/, "");
  if (!isAllowedServer(value)) {
    setStatus("Backend must be http://127.0.0.1:<port> or http://localhost:<port>.", "err");
    return;
  }
  server = value;
  $("server-shown").textContent = server;
  await chrome.storage.sync.set({ serverUrl: server });
  setStatus("Saved.", "ok");
  checkBackend();
});

async function checkBackend() {
  try {
    const res = await fetch(server + "/healthz", { signal: AbortSignal.timeout(2500) });
    $("offline").hidden = res.ok;
  } catch {
    $("offline").hidden = false;
  }
}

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

function errorDetail(data) {
  if (typeof data.detail === "string") return data.detail;
  if (Array.isArray(data.detail) && data.detail[0]) return data.detail[0].msg;
  return "request failed";
}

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

async function predict(payload) {
  const seq = ++requestSeq;
  setStatus("Recognising…");
  let res;
  let data;
  try {
    res = await fetch(server + "/api/v1/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...payload, top_k: 5 }),
    });
    data = await res.json().catch(() => ({}));
  } catch {
    if (seq === requestSeq) {
      $("offline").hidden = false;
      setStatus("Can't reach the backend.", "err");
    }
    return;
  }
  if (seq !== requestSeq) return; // superseded by a newer request
  $("offline").hidden = true;
  if (!res.ok) {
    setStatus("Error: " + errorDetail(data), "err");
    return;
  }
  render(data);
  if (autoCopy) {
    await copyText(data.docs_latex);
    setStatus(`Copied ${data.docs_latex}. Paste it into your doc.`, "ok");
  } else {
    setStatus(`${data.latency_ms} ms`);
  }
}

function render(data) {
  $("result").hidden = false;
  showChoice(data.candidates[0]);
  $("preview").src = data.input_preview;
  const list = $("cands");
  list.replaceChildren();
  data.candidates.forEach((c, i) => {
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
      await copyText(`$$ ${c.latex} $$`);
      setStatus(`Copied $$ ${c.latex} $$`, "ok");
    });
    list.appendChild(li);
  });
}

function showChoice(c) {
  $("glyph").textContent = c.unicode;
  $("latex").textContent = c.latex;
  $("name").textContent = c.name;
  $("docs").value = `$$ ${c.latex} $$`;
}

$("copy").addEventListener("click", async () => {
  await copyText($("docs").value);
  setStatus("Copied " + $("docs").value, "ok");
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
  return [
    Math.round((e.clientX - r.left) * (PAD_W / r.width) * 10) / 10,
    Math.round((e.clientY - r.top) * (PAD_H / r.height) * 10) / 10,
  ];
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
  clearTimeout(predictTimer);
  predictTimer = setTimeout(() => predict({ strokes }), 350);
}
canvas.addEventListener("pointerup", endStroke);
canvas.addEventListener("pointercancel", endStroke);

function clearPad() {
  strokes = [];
  current = null;
  clearTimeout(predictTimer);
  requestSeq++; // ignore in-flight responses
  redraw();
  $("result").hidden = true;
  setStatus("");
}

function undo() {
  strokes.pop();
  redraw();
  if (strokes.length) {
    clearTimeout(predictTimer);
    predictTimer = setTimeout(() => predict({ strokes }), 200);
  } else {
    clearPad();
  }
}

$("clear").addEventListener("click", clearPad);
$("undo").addEventListener("click", undo);
window.addEventListener("keydown", (e) => {
  const typing = e.target instanceof HTMLInputElement;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !$("panel-draw").hidden && !typing) {
    e.preventDefault();
    undo();
  }
});

// ------------------------------------------------------------------ images

function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("could not decode the image"));
    img.src = src;
  });
}

// Re-encodes any browser-decodable image (PNG, JPEG, WebP, GIF, SVG, AVIF…)
// as a PNG data URL small enough for the backend.
async function blobToPngDataUrl(blob) {
  const objectUrl = URL.createObjectURL(blob);
  try {
    const img = await loadImageElement(objectUrl);
    const w0 = img.naturalWidth || 512; // SVGs may have no intrinsic size
    const h0 = img.naturalHeight || 512;
    let scale = Math.min(1, MAX_IMAGE_SIDE / Math.max(w0, h0));
    for (let attempt = 0; attempt < 6; attempt++) {
      const c = document.createElement("canvas");
      c.width = Math.max(1, Math.round(w0 * scale));
      c.height = Math.max(1, Math.round(h0 * scale));
      const cctx = c.getContext("2d");
      cctx.imageSmoothingQuality = "high";
      cctx.drawImage(img, 0, 0, c.width, c.height);
      const dataUrl = c.toDataURL("image/png");
      if (dataUrl.length <= MAX_IMAGE_CHARS) return dataUrl;
      scale *= 0.7;
    }
    throw new Error("image is too large");
  } finally {
    URL.revokeObjectURL(objectUrl);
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
    const dataUrl = await blobToPngDataUrl(blob);
    $("source").src = dataUrl;
    $("source").hidden = false;
    $("drop-hint").hidden = true;
    await predict({ image: dataUrl });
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
  await loadSettings();
  checkBackend();
  const src = new URLSearchParams(location.search).get("src");
  if (src) loadImageFromUrl(src); // opened from the right-click menu
})();
