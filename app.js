// KUMARSPHOTO Culling Studio: photo culling in the browser. Mirrors rank.py: sharpness, exposure,
// closed eyes, duplicate grouping (DCT perceptual hash), then tiers: picks, duplicates, flagged.
// The photographer can keep or reject any photo. Photos are read on this computer and never uploaded.
import { FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const LEFT_EYE = [159, 145, 33, 133];   // upper lid, lower lid, outer corner, inner corner
const RIGHT_EYE = [386, 374, 263, 362];
const MAX_SIDE = 1200;                  // same working size as rank.py
const TIER_NAMES = ["Pick", "Duplicate", "Flagged"];
const DECISION_KEY = "kumars-culling-decisions-v1";

const $ = (id) => document.getElementById(id);
const els = {
  files: $("files"), folder: $("folder"), picked: $("picked"),
  pickFiles: $("pickFiles"), pickFolder: $("pickFolder"),
  dropPick: $("dropPick"), dropFolder: $("dropFolder"), dropzone: $("dropzone"),
  workspace: $("workspace"),
  target: $("target"), dup: $("dup"), eye: $("eye"), eyeVal: $("eyeVal"),
  ckSharp: $("ckSharp"), ckExpo: $("ckExpo"), ckEyes: $("ckEyes"), ckDups: $("ckDups"),
  start: $("start"), saveFolder: $("saveFolder"), dlPicks: $("dlPicks"), dlCsv: $("dlCsv"),
  sortSel: $("sortSel"),
  statTotal: $("statTotal"), statPicks: $("statPicks"), statDup: $("statDup"), statBad: $("statBad"),
  nAll: $("nAll"), nShort: $("nShort"), nDup: $("nDup"), nBad: $("nBad"), nRej: $("nRej"),
  bar: $("bar"), pct: $("pct"), status: $("status"), warn: $("warn"),
  progress: $("progress"), summary: $("summary"), results: $("results"),
  modal: $("modal"), modalImg: $("modalImg"), modalName: $("modalName"),
  modalMeta: $("modalMeta"), modalWhy: $("modalWhy"), modalClose: $("modalClose"),
  modalKeep: $("modalKeep"), modalReject: $("modalReject"),
  modalPrev: $("modalPrev"), modalNext: $("modalNext"),
};

let landmarker = null;
let landmarkerError = null;
let lastRows = [];        // every analysed photo, in ranking order
let visible = [];         // photos shown in the grid right now
let selectedIdx = -1;     // index into visible
let previewRow = null;    // photo open in the preview, or null
let chosen = [];
let currentFilter = "all";
let objectUrls = [];
let skippedNames = [];    // files the last analysis could not read

// ---------- Decisions and shortlist ----------
// A photo is shortlisted if the photographer kept it, or if it is an automatic pick and not rejected.
const isShortlisted = (r) => r.decision === "keep" || (r.decision !== "reject" && r.pick);
const fileKey = (f) => `${f.name}|${f.size}|${f.lastModified}`;

function loadDecisions() {
  try { return JSON.parse(localStorage.getItem(DECISION_KEY)) || {}; } catch (e) { return {}; }
}
function persistDecision(r) {
  const map = loadDecisions();
  const key = fileKey(r.fileObj);
  if (r.decision) map[key] = r.decision; else delete map[key];
  try { localStorage.setItem(DECISION_KEY, JSON.stringify(map)); } catch (e) { /* storage full or blocked */ }
}
function setDecision(r, value) {
  r.decision = r.decision === value ? null : value; // pressing the same key again clears it
  persistDecision(r);
  refresh();
  if (previewRow === r) renderPreview();
}

// ---------- RAW files ----------
// RAW files are analysed through the JPEG preview each one contains, the same method as rank.py.
// The original RAW file is what gets saved or exported. RAW is slower than JPEG: the whole file is read first.
const RAW_EXT = /\.(dng|cr2|nef|nrw|arw|srf|sr2|pef|srw|erf|3fr|iiq)$/i;
const isRaw = (file) => RAW_EXT.test(file.name);

// Find the JPEG previews in a TIFF-based RAW file by reading its image directories.
// Returns Blobs, widest preview first.
function rawPreviews(buffer) {
  const len = buffer.byteLength;
  if (len < 8) return [];
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);
  let le;
  if (bytes[0] === 0x49 && bytes[1] === 0x49) le = true;        // "II": little-endian
  else if (bytes[0] === 0x4d && bytes[1] === 0x4d) le = false;  // "MM": big-endian
  else return [];
  if (view.getUint16(2, le) !== 42) return [];

  // Values of a SHORT or LONG entry, or null for other types or a corrupt entry.
  const readValues = (p, type, count) => {
    const unit = type === 3 ? 2 : type === 4 ? 4 : 0;
    if (!unit || count < 1 || unit * count > len) return null;
    const start = unit * count <= 4 ? p + 8 : view.getUint32(p + 8, le);
    if (start + unit * count > len) return null;
    const out = [];
    for (let k = 0; k < count; k++) {
      out.push(unit === 2 ? view.getUint16(start + 2 * k, le) : view.getUint32(start + 4 * k, le));
    }
    return out;
  };

  const found = [];
  const seen = new Set();
  const queue = [view.getUint32(4, le)];
  while (queue.length) {
    const off = queue.shift();
    if (seen.has(off) || off + 2 > len) continue;
    seen.add(off);
    const n = view.getUint16(off, le);
    const tags = new Map();
    for (let k = 0; k < n; k++) {
      const p = off + 2 + k * 12;
      if (p + 12 > len) break;
      const values = readValues(p, view.getUint16(p + 2, le), view.getUint32(p + 4, le));
      if (values) tags.set(view.getUint16(p, le), values);
    }
    const first = (tag) => (tags.has(tag) ? tags.get(tag)[0] : undefined);
    const width = first(256) || 0; // ImageWidth
    const addJpeg = (start, length) => {
      if (start === undefined || length === undefined || start + length > len) return;
      if (bytes[start] === 0xff && bytes[start + 1] === 0xd8) {
        found.push({ width, blob: new Blob([bytes.subarray(start, start + length)], { type: "image/jpeg" }) });
      }
    };
    if (first(513) !== undefined && first(514) !== undefined) addJpeg(first(513), first(514));
    const compression = first(259);
    if ((compression === 6 || compression === 7) && tags.has(273) && tags.has(279) && tags.get(273).length === 1) {
      addJpeg(first(273), first(279)); // JPEG in a single strip
    }
    if (tags.has(330)) queue.push(...tags.get(330)); // SubIFDs can hold the larger previews
    const nextPos = off + 2 + n * 12;
    if (nextPos + 4 <= len) queue.push(view.getUint32(nextPos, le));
  }
  found.sort((a, b) => b.width - a.width);
  return found.map((f) => f.blob);
}

// Open a photo for analysis. A RAW file opens through its first preview that decodes.
async function openImage(file) {
  if (!isRaw(file)) return createImageBitmap(file);
  const previews = rawPreviews(await file.arrayBuffer());
  for (const blob of previews) {
    try {
      return await createImageBitmap(blob);
    } catch (err) {
      // not a usable preview; try the next one
    }
  }
  throw new Error("no embedded JPEG preview in this RAW file");
}

// ---------- File selection ----------
const isJpeg = (file) => /\.(jpe?g)$/i.test(file.name);
const isSupported = (file) => isJpeg(file) || isRaw(file);

function setChosen(list) {
  chosen = [...list].filter(isSupported).sort((a, b) => a.name.localeCompare(b.name));
  const count = chosen.length;
  const rawCount = chosen.filter(isRaw).length;
  els.picked.textContent = count
    ? `${count} photo${count === 1 ? "" : "s"} ready` +
      (rawCount ? ` (${rawCount} RAW: slower; JPEG is faster)` : "")
    : "No JPEG or RAW photos in that selection.";
  els.start.disabled = count === 0;
  const skipped = list.length - count;
  els.warn.textContent = skipped ? `${skipped} file(s) skipped: not JPEG or RAW.` : "";
  els.warn.classList.toggle("err", skipped > 0);
  if (count === 0) {
    setProgress(0, 1, "No JPEG or RAW photos in that selection. Choose again.", true);
  } else {
    setProgress(0, count, `${count} photo(s) selected. Nothing is uploaded: they are read on this computer. Press Start culling.`);
  }
}

function showWorkspace(show) {
  els.dropzone.style.display = show ? "none" : "flex";
  els.workspace.classList.toggle("show", show);
}

els.pickFiles.addEventListener("click", () => els.files.click());
els.dropPick.addEventListener("click", () => els.files.click());
els.pickFolder.addEventListener("click", () => els.folder.click());
els.dropFolder.addEventListener("click", () => els.folder.click());
els.files.addEventListener("change", () => setChosen(els.files.files));
els.folder.addEventListener("change", () => setChosen(els.folder.files));

["dragenter", "dragover"].forEach((ev) =>
  els.dropzone.addEventListener(ev, (e) => { e.preventDefault(); els.dropzone.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) =>
  els.dropzone.addEventListener(ev, (e) => { e.preventDefault(); els.dropzone.classList.remove("over"); }));
els.dropzone.addEventListener("drop", (e) => {
  if (e.dataTransfer && e.dataTransfer.files.length) setChosen(e.dataTransfer.files);
});

els.eye.addEventListener("input", () => (els.eyeVal.textContent = Number(els.eye.value).toFixed(2)));

// ---------- MediaPipe face model ----------
async function getLandmarker() {
  if (landmarker || landmarkerError) return landmarker;
  try {
    const fileset = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );
    landmarker = await FaceLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: "models/face_landmarker.task" },
      runningMode: "IMAGE",
      numFaces: 10,
      minFaceDetectionConfidence: 0.5,
    });
  } catch (err) {
    landmarkerError = err;
    els.warn.textContent = "Closed-eye check unavailable (" + err.message + "). Other checks still run.";
  }
  return landmarker;
}

// ---------- Image decoding and measurements ----------
async function decodeScaled(file) {
  const bmp = await openImage(file);
  const scale = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height));
  const w = Math.max(1, Math.round(bmp.width * scale));
  const h = Math.max(1, Math.round(bmp.height * scale));
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bmp, 0, 0, w, h);
  bmp.close();
  return { canvas, ctx, w, h };
}

function grayAndStats(ctx, w, h) {
  const data = ctx.getImageData(0, 0, w, h).data;
  const gray = new Float32Array(w * h);
  let clipped = 0;
  for (let i = 0, p = 0; i < w * h; i++, p += 4) {
    const g = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
    gray[i] = g;
    if (g <= 5 || g >= 250) clipped++;
  }
  // Variance of the Laplacian (3x3 kernel), over interior pixels.
  let sum = 0, sumsq = 0, n = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const l = gray[i - w] + gray[i + w] + gray[i - 1] + gray[i + 1] - 4 * gray[i];
      sum += l;
      sumsq += l * l;
      n++;
    }
  }
  const mean = n ? sum / n : 0;
  const sharpness = n ? sumsq / n - mean * mean : 0;
  return { sharpness, clipped: clipped / (w * h) };
}

// 32-point DCT-II basis for the first 8 frequencies, with orthonormal scaling.
const DCT_BASIS = (() => {
  const rows = [];
  for (let u = 0; u < 8; u++) {
    const alpha = u === 0 ? Math.sqrt(1 / 32) : Math.sqrt(2 / 32);
    const row = new Float64Array(32);
    for (let x = 0; x < 32; x++) row[x] = alpha * Math.cos(((2 * x + 1) * u * Math.PI) / 64);
    rows.push(row);
  }
  return rows;
})();

// 64-bit perceptual hash (boolean array), the same idea as rank.py's dhash_bits.
function perceptualBits(gray32) {
  const R = [];
  for (let u = 0; u < 8; u++) {
    const r = new Float64Array(32);
    for (let y = 0; y < 32; y++) {
      let s = 0;
      for (let x = 0; x < 32; x++) s += gray32[y * 32 + x] * DCT_BASIS[u][x];
      r[y] = s;
    }
    R.push(r);
  }
  const coeffs = new Float64Array(64);
  for (let u = 0; u < 8; u++) {
    for (let v = 0; v < 8; v++) {
      let s = 0;
      for (let y = 0; y < 32; y++) s += R[u][y] * DCT_BASIS[v][y];
      coeffs[u * 8 + v] = s;
    }
  }
  const ac = Array.from(coeffs.slice(1)).sort((a, b) => a - b); // 63 values; skip DC term
  const median = ac[31];
  return Array.from(coeffs, (c) => c > median);
}

function perceptualHash(canvas) {
  const small = document.createElement("canvas");
  small.width = 32;
  small.height = 32;
  const sctx = small.getContext("2d", { willReadFrequently: true });
  sctx.imageSmoothingQuality = "high";
  sctx.drawImage(canvas, 0, 0, 32, 32);
  const d = sctx.getImageData(0, 0, 32, 32).data;
  const g = new Float64Array(1024);
  for (let p = 0; p < 1024; p++) {
    g[p] = 0.299 * d[p * 4] + 0.587 * d[p * 4 + 1] + 0.114 * d[p * 4 + 2];
  }
  return perceptualBits(g);
}

function eyeOpenness(landmarks, eye) {
  const [upper, lower, outer, inner] = eye.map((i) => landmarks[i]);
  const gap = Math.hypot(upper.x - lower.x, upper.y - lower.y);
  const width = Math.hypot(outer.x - inner.x, outer.y - inner.y) + 1e-9;
  return gap / width;
}

// ---------- Ranking (same rules as rank.py) ----------
function percentileRank(values) {
  const n = values.length;
  const order = [...values.keys()].sort((a, b) => values[a] - values[b] || a - b);
  const ranks = new Float64Array(n);
  order.forEach((id, pos) => (ranks[id] = pos / Math.max(n - 1, 1)));
  return ranks;
}

function groupDuplicates(bitsList, maxDistance) {
  const n = bitsList.length;
  const parent = Array.from({ length: n }, (_, i) => i);
  const find = (x) => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      let d = 0;
      const a = bitsList[i], b = bitsList[j];
      for (let k = 0; k < 64; k++) if (a[k] !== b[k]) d++;
      if (d <= maxDistance) {
        const ra = find(i), rb = find(j);
        if (ra !== rb) parent[rb] = ra;
      }
    }
  }
  return Array.from({ length: n }, (_, i) => find(i));
}

function rankItems(items, opts) {
  const n = items.length;
  const checks = opts.checks;
  const sharp = items.map((x) => x.sharpness);
  const clip = items.map((x) => x.clipped);
  const pSharp = percentileRank(sharp);
  const pClip = percentileRank(clip.map((c) => -c));
  const score = items.map((_, i) => 0.7 * pSharp[i] + 0.3 * pClip[i]);

  const sorted = [...sharp].sort((a, b) => a - b);
  const median = n % 2 ? sorted[(n - 1) / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;

  const flagged = items.map((x, i) =>
    (checks.sharp && sharp[i] < 0.3 * median) ||
    (checks.expo && clip[i] > 0.2) ||
    (checks.eyes && x.closed > 0));

  const groups = checks.dups
    ? groupDuplicates(items.map((x) => x.bits), opts.dup)
    : items.map((_, i) => i);

  // Tier: 0 = pick (best good photo in its group), 1 = duplicate, 2 = flagged.
  const tier = new Array(n).fill(2);
  const byGroup = new Map();
  items.forEach((_, i) => {
    if (flagged[i]) return;
    if (!byGroup.has(groups[i])) byGroup.set(groups[i], []);
    byGroup.get(groups[i]).push(i);
  });
  for (const members of byGroup.values()) {
    let best = members[0];
    for (const i of members) if (score[i] > score[best]) best = i;
    for (const i of members) tier[i] = 1;
    tier[best] = 0;
  }

  const rows = items.map((x, i) => {
    const reasons = [];
    if (tier[i] === 2) {
      if (checks.sharp && sharp[i] < 0.3 * median) reasons.push("Blurry: far softer than the rest of the shoot");
      if (checks.expo && clip[i] > 0.2) reasons.push("Exposure: large blown or crushed areas");
      if (checks.eyes && x.closed > 0) reasons.push(`Closed eyes on ${x.closed} of ${x.faces} face(s)`);
    } else if (tier[i] === 1) {
      reasons.push("Near-duplicate of a stronger frame");
    } else {
      const size = byGroup.get(groups[i]).length;
      reasons.push(size > 1 ? `Best of ${size} similar frames` : "Unique frame, sharp and well exposed");
    }
    return {
      file: x.file.name,
      fileObj: x.file,
      url: null,
      tier: tier[i],
      group: groups[i],
      score: score[i],
      sharpness: x.sharpness,
      clipped: x.clipped,
      faces: x.faces,
      closed: x.closed,
      flagged: flagged[i],
      reasons,
      decision: null,   // "keep", "reject", or null for automatic
      pick: false,
      rank: 0,
    };
  });
  rows.sort((a, b) => a.tier - b.tier || b.score - a.score);

  const rankOf = new Map();
  let picks = 0;
  rows.forEach((r, idx) => {
    r.rank = idx + 1;
    r.pick = r.tier === 0 && picks < opts.top;
    if (r.pick) picks++;
    if (r.tier === 0) rankOf.set(r.group, r.rank);
  });
  rows.forEach((r) => {
    if (r.tier === 1 && rankOf.has(r.group)) r.reasons = [`Near-duplicate of pick #${rankOf.get(r.group)}`];
  });
  return rows;
}

// ---------- Analysis ----------
function setProgress(done, total, text, isError = false) {
  els.progress.hidden = false;
  const frac = total ? done / total : 0;
  els.bar.style.width = (frac * 100).toFixed(1) + "%";
  els.pct.textContent = Math.round(frac * 100) + "%";
  els.status.textContent = text;
  els.status.classList.toggle("err", isError);
}

async function analyze(files, opts) {
  if (opts.checks.eyes && !landmarker) {
    setProgress(0, files.length, "Loading the face-detection model (first run only; needs internet)...");
  }
  const lm = opts.checks.eyes ? await getLandmarker() : null;
  const items = [];
  skippedNames = [];
  for (let i = 0; i < files.length; i++) {
    const f = files[i];
    setProgress(i, files.length, `${isRaw(f) ? "Reading RAW preview" : "Analyzing"} ${i + 1} of ${files.length}: ${f.name}`);
    try {
      const { canvas, ctx, w, h } = await decodeScaled(f);
      const { sharpness, clipped } = grayAndStats(ctx, w, h);
      const bits = perceptualHash(canvas);

      let faces = 0, closed = 0;
      if (lm) {
        const bmp = await createImageBitmap(canvas);
        const res = lm.detect(bmp);
        bmp.close();
        for (const face of res.faceLandmarks || []) {
          faces++;
          const openness = Math.min(eyeOpenness(face, LEFT_EYE), eyeOpenness(face, RIGHT_EYE));
          if (openness < opts.eye) closed++;
        }
      }
      items.push({ file: f, sharpness, clipped, bits, faces, closed });
    } catch (err) {
      skippedNames.push(f.name);
      console.warn("Skipping unreadable file:", f.name, err);
    }
    if (i % 5 === 4) await new Promise((r) => setTimeout(r, 0)); // keep the page responsive
  }
  return items;
}

// ---------- Views ----------
function clearObjectUrls() {
  objectUrls.forEach((u) => URL.revokeObjectURL(u));
  objectUrls = [];
}

function matchesFilter(r, f) {
  switch (f) {
    case "short": return isShortlisted(r);
    case "dup": return r.tier === 1;
    case "bad": return r.tier === 2;
    case "rej": return r.decision === "reject";
    default: return true;
  }
}

function updateStats(rows) {
  const count = (fn) => rows.filter(fn).length;
  const short = count(isShortlisted);
  const dup = count((r) => r.tier === 1);
  const bad = count((r) => r.tier === 2);
  const rej = count((r) => r.decision === "reject");
  els.statTotal.textContent = rows.length;
  els.statPicks.textContent = short;
  els.statDup.textContent = dup;
  els.statBad.textContent = bad;
  els.nAll.textContent = rows.length;
  els.nShort.textContent = short;
  els.nDup.textContent = dup;
  els.nBad.textContent = bad;
  els.nRej.textContent = rej;
  els.saveFolder.disabled = short === 0 || !("showDirectoryPicker" in window);
  els.saveFolder.title = "showDirectoryPicker" in window
    ? "Save the shortlisted photos into a folder you choose"
    : "Folder saving needs Chrome or Edge. Use Export shortlist (ZIP) instead.";
  els.dlPicks.disabled = short === 0;
  els.dlCsv.disabled = rows.length === 0;
}

function computeVisible() {
  const f = currentFilter;
  let list = lastRows.filter((r) => matchesFilter(r, f));
  if (els.sortSel.value === "name") list = [...list].sort((a, b) => a.file.localeCompare(b.file));
  visible = list;
  if (selectedIdx >= visible.length) selectedIdx = visible.length - 1;
}

function makeCard(r, idx) {
  const card = document.createElement("div");
  card.className = `card t${r.tier}` + (idx === selectedIdx ? " selected" : "") + (r.decision === "reject" ? " is-rej" : "");
  card.setAttribute("role", "button");
  card.tabIndex = 0;

  const thumb = document.createElement("div");
  thumb.className = "thumb";
  const img = document.createElement("img");
  img.loading = "lazy";
  img.alt = "";
  img.src = r.url;
  thumb.append(img);

  const body = document.createElement("div");
  body.className = "body";
  const top = document.createElement("div");
  top.className = "top";
  const badge = document.createElement("span");
  badge.className = "badge " + (r.decision ? "bo" : `b${r.tier}`);
  badge.textContent = r.decision === "keep" ? "Kept" : r.decision === "reject" ? "Rejected" : TIER_NAMES[r.tier];
  const rank = document.createElement("span");
  rank.className = "rank";
  rank.textContent = `#${r.rank}`;
  top.append(badge, rank);

  const fname = document.createElement("div");
  fname.className = "fname";
  fname.textContent = r.file;
  const why = document.createElement("div");
  why.className = "why";
  why.textContent = r.reasons.join(" · ");

  const acts = document.createElement("div");
  acts.className = "acts";
  const keep = document.createElement("button");
  keep.type = "button";
  keep.className = "keep" + (r.decision === "keep" ? " on" : "");
  keep.textContent = "Keep";
  const reject = document.createElement("button");
  reject.type = "button";
  reject.className = "reject" + (r.decision === "reject" ? " on" : "");
  reject.textContent = "Reject";
  keep.addEventListener("click", (e) => { e.stopPropagation(); selectRow(idx); setDecision(r, "keep"); });
  reject.addEventListener("click", (e) => { e.stopPropagation(); selectRow(idx); setDecision(r, "reject"); });
  acts.append(keep, reject);

  body.append(top, fname, why, acts);
  card.append(thumb, body);
  card.addEventListener("click", () => { selectRow(idx); openPreview(r); });
  return card;
}

function renderGrid() {
  const frag = document.createDocumentFragment();
  if (!visible.length) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = lastRows.length ? "No photos in this view." : "";
    frag.append(empty);
  } else {
    visible.forEach((r, idx) => frag.append(makeCard(r, idx)));
  }
  els.results.replaceChildren(frag);
  els.summary.textContent = `Showing ${visible.length} of ${lastRows.length}`;
}

function selectRow(idx) {
  selectedIdx = idx;
  document.querySelectorAll(".card").forEach((c, i) => c.classList.toggle("selected", i === idx));
  const el = document.querySelectorAll(".card")[idx];
  if (el) el.scrollIntoView({ block: "nearest" });
}

function refresh() {
  updateStats(lastRows);
  computeVisible();
  renderGrid();
  if (lastRows.length) {
    const short = lastRows.filter(isShortlisted).length;
    els.status.textContent = `Done. ${lastRows.length} photos ranked, ${short} shortlisted.`;
  }
}

function refreshTabCounts() {
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.filter === currentFilter));
}

// ---------- Preview ----------
function openPreview(r) {
  previewRow = r;
  els.modal.classList.add("show");
  renderPreview();
}

function renderPreview() {
  const r = previewRow;
  els.modalImg.src = r.url;
  els.modalName.textContent = r.file;
  const items = [
    ["Result", `${TIER_NAMES[r.tier]} · #${r.rank}`],
    ["Shortlist", isShortlisted(r) ? "Yes" : "No"],
    ["Your decision", r.decision === "keep" ? "Kept" : r.decision === "reject" ? "Rejected" : "Automatic"],
    ["Score", r.score.toFixed(2)],
    ["Sharpness", r.sharpness.toFixed(1)],
    ["Blown/crushed", (r.clipped * 100).toFixed(1) + "%"],
    ["Faces", String(r.faces)],
    ["Closed eyes", String(r.closed)],
  ];
  els.modalMeta.replaceChildren(...items.flatMap(([k, v]) => {
    const dt = document.createElement("dt");
    dt.textContent = k;
    const dd = document.createElement("dd");
    dd.textContent = v;
    return [dt, dd];
  }));
  els.modalWhy.replaceChildren(...r.reasons.map((text) => {
    const li = document.createElement("li");
    li.textContent = text;
    return li;
  }));
  updatePreviewDecision();
}

function updatePreviewDecision() {
  if (!previewRow) return;
  els.modalKeep.classList.toggle("on", previewRow.decision === "keep");
  els.modalReject.classList.toggle("on", previewRow.decision === "reject");
}

function closePreview() {
  els.modal.classList.remove("show");
  previewRow = null;
}

function stepPreview(delta) {
  if (!previewRow || !visible.length) return;
  let idx = visible.indexOf(previewRow);
  if (idx < 0) idx = selectedIdx < 0 ? 0 : selectedIdx;
  idx = Math.min(visible.length - 1, Math.max(0, idx + delta));
  selectedIdx = idx;
  openPreview(visible[idx]);
  selectRow(idx);
}

// ---------- Guide ----------
// The guide opens on a first visit and from the "How to use" button. Closing it on a first visit remembers that.
const helpEl = $("help");
const GUIDE_KEY = "kumars-culling-guide-seen-v1";
function openHelp() { helpEl.classList.add("show"); }
function closeHelp() {
  if (!helpEl.classList.contains("show")) return;
  helpEl.classList.remove("show");
  try { localStorage.setItem(GUIDE_KEY, "1"); } catch (e) { /* storage blocked */ }
}
$("helpOpen").addEventListener("click", openHelp);
$("helpClose").addEventListener("click", closeHelp);
helpEl.addEventListener("click", (e) => { if (e.target === helpEl) closeHelp(); });
try { if (!localStorage.getItem(GUIDE_KEY)) openHelp(); } catch (e) { openHelp(); }

els.modalClose.addEventListener("click", closePreview);
els.modal.addEventListener("click", (e) => { if (e.target === els.modal) closePreview(); });
els.modalKeep.addEventListener("click", () => previewRow && setDecision(previewRow, "keep"));
els.modalReject.addEventListener("click", () => previewRow && setDecision(previewRow, "reject"));
els.modalPrev.addEventListener("click", () => stepPreview(-1));
els.modalNext.addEventListener("click", () => stepPreview(1));

// Keyboard: K keep, X reject, arrows move, Enter opens, Esc closes.
document.addEventListener("keydown", (e) => {
  if (e.target.matches && e.target.matches("input, select, textarea")) return;
  if (e.key === "Escape") { closeHelp(); closePreview(); return; }
  if (helpEl.classList.contains("show")) return; // no culling keys while the guide is open
  if (!visible.length || !els.workspace.classList.contains("show")) return;
  const current = previewRow || visible[selectedIdx] || visible[0];
  const key = e.key.toLowerCase();
  if (key === "k") { e.preventDefault(); setDecision(current, "keep"); }
  else if (key === "x") { e.preventDefault(); setDecision(current, "reject"); }
  else if (e.key === "ArrowRight" || e.key === "ArrowDown") {
    e.preventDefault();
    if (previewRow) stepPreview(1); else selectRow(Math.min(visible.length - 1, Math.max(0, selectedIdx + 1)));
  } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
    e.preventDefault();
    if (previewRow) stepPreview(-1); else selectRow(Math.min(visible.length - 1, Math.max(0, selectedIdx - 1)));
  } else if (e.key === "Enter" && !previewRow && selectedIdx >= 0) {
    openPreview(visible[selectedIdx]);
  }
});

document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    currentFilter = tab.dataset.filter;
    selectedIdx = -1;
    refreshTabCounts();
    refresh();
  });
});
els.sortSel.addEventListener("change", refresh);

// ---------- Saving and exporting ----------
// The shortlist, best score first. Names carry the shortlist position so the folder reads in order.
function shortlistRows() {
  return lastRows.filter(isShortlisted).sort((a, b) => b.score - a.score);
}
const shortlistName = (pos, file) => `SHORTLISTED_${String(pos + 1).padStart(3, "0")}_${file}`;

function saveBlob(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function csvEscape(v) {
  const s = String(v);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

els.saveFolder.addEventListener("click", async () => {
  const list = shortlistRows();
  if (!list.length) return;
  let dir;
  try {
    dir = await window.showDirectoryPicker({ mode: "readwrite", id: "kumars-shortlist" });
  } catch (e) {
    return; // cancelled
  }
  setProgress(0, list.length, `Saving ${list.length} photo(s)...`);
  try {
    for (let i = 0; i < list.length; i++) {
      const r = list[i];
      const handle = await dir.getFileHandle(shortlistName(i, r.file), { create: true });
      const writable = await handle.createWritable();
      await writable.write(r.fileObj);
      await writable.close();
      setProgress(i + 1, list.length, `Saved ${i + 1} of ${list.length}`);
    }
    setProgress(list.length, list.length, `Saved ${list.length} shortlisted photo(s) to the folder you chose.`);
  } catch (err) {
    setProgress(0, 1, "Saving stopped: " + err.message, true);
    console.error(err);
  }
});

els.dlPicks.addEventListener("click", async () => {
  const list = shortlistRows();
  if (!list.length) return;
  setProgress(0, 100, `Building a ZIP of ${list.length} shortlisted photo(s)...`);
  try {
    const zip = new JSZip();
    list.forEach((r, i) => zip.file(shortlistName(i, r.file), r.fileObj));
    const blob = await zip.generateAsync({ type: "blob" }, (m) =>
      setProgress(Math.round(m.percent), 100, `Building a ZIP of ${list.length} shortlisted photo(s)...`));
    saveBlob(blob, "SHORTLISTED.zip");
    setProgress(1, 1, `ZIP ready: ${list.length} shortlisted photo(s) downloaded as SHORTLISTED.zip.`);
  } catch (err) {
    setProgress(0, 1, "ZIP failed: " + err.message, true);
    console.error(err);
  }
});

els.dlCsv.addEventListener("click", () => {
  const header = ["rank", "file", "result", "decision", "shortlisted", "score", "sharpness",
    "clipped_fraction", "faces", "closed_faces", "reasons"];
  const lines = [header.join(",")];
  for (const r of lastRows) {
    lines.push([r.rank, r.file, TIER_NAMES[r.tier], r.decision || "automatic",
      isShortlisted(r), r.score.toFixed(4), r.sharpness.toFixed(2), r.clipped.toFixed(4),
      r.faces, r.closed, r.reasons.join("; ")].map(csvEscape).join(","));
  }
  saveBlob(new Blob([lines.join("\n") + "\n"], { type: "text/csv" }), "culling-report.csv");
});

// ---------- Main flow ----------
function readOptions() {
  return {
    top: Math.max(1, parseInt(els.target.value, 10) || 200),
    dup: parseInt(els.dup.value, 10) || 8,
    eye: parseFloat(els.eye.value) || 0.18,
    checks: {
      sharp: els.ckSharp.checked,
      expo: els.ckExpo.checked,
      eyes: els.ckEyes.checked,
      dups: els.ckDups.checked,
    },
  };
}

els.start.addEventListener("click", async () => {
  if (!chosen.length) return;
  const opts = readOptions();
  const files = chosen;

  clearObjectUrls();
  lastRows = [];
  visible = [];
  selectedIdx = -1;
  currentFilter = "all";
  refreshTabCounts();
  updateStats([]);
  els.results.replaceChildren();
  els.warn.textContent = "";
  els.warn.classList.remove("err");
  els.start.disabled = true;
  showWorkspace(true);
  setProgress(0, files.length, `Starting with ${files.length} photo(s)...`);

  try {
    const items = await analyze(files, opts);
    if (skippedNames.length) {
      els.warn.classList.add("err");
      const shown = skippedNames.slice(0, 5).join(", ") + (skippedNames.length > 5 ? " and more" : "");
      els.warn.textContent = [els.warn.textContent, `Skipped ${skippedNames.length} file(s) that could not be read: ${shown}.`]
        .filter(Boolean).join(" ");
    }
    if (!items.length) {
      setProgress(0, 1, "No readable photos. Check the file types, then try again.", true);
      return;
    }
    setProgress(items.length, items.length, "Ranking photos...");
    lastRows = rankItems(items, opts);

    // Restore decisions the photographer made earlier on these same files.
    const saved = loadDecisions();
    lastRows.forEach((r) => {
      r.url = URL.createObjectURL(r.fileObj);
      objectUrls.push(r.url);
      const d = saved[fileKey(r.fileObj)];
      if (d === "keep" || d === "reject") r.decision = d;
    });

    refresh();
    setProgress(items.length, items.length, `Done. ${lastRows.length} photos ranked, ${shortlistRows().length} shortlisted.`);
  } catch (err) {
    setProgress(0, 1, "Something went wrong: " + err.message, true);
    console.error(err);
  } finally {
    els.start.disabled = chosen.length === 0;
  }
});
