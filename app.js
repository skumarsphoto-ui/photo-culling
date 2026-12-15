// KUMARSPHOTO Culling Studio: photo culling in the browser. Mirrors rank.py: sharpness, exposure,
// closed eyes, duplicate grouping (DCT perceptual hash), then tiers: picks, duplicates, flagged.
//
// Speed: each photo is read once, by several background workers at the same time (worker.js). The
// measurements and a small thumbnail are saved in this browser (IndexedDB), so adding the same photos
// again is instant, and changing a setting re-ranks from the saved measurements without reading again.
//
// Learning: every manual keep or reject is logged with the photo's measurements. Once there are enough
// of both, a small model trained on those decisions is blended into the score, so photos like the ones
// the photographer kept rank higher next time, and photos like the rejected ones rank lower.
// Every culling run is logged too. Everything stays in this browser; photos are never uploaded.
import { FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const { RAW_EXT, ANY_RAW_EXT, rawPreviews, stemOf, matchRaw } = self.KumarsRaw; // from raw.js

const LEFT_EYE = [159, 145, 33, 133];   // upper lid, lower lid, outer corner, inner corner
const RIGHT_EYE = [386, 374, 263, 362];
const TIER_NAMES = ["Pick", "Duplicate", "Flagged"];
const DECISION_KEY = "kumars-culling-decisions-v1";
const GUIDE_KEY = "kumars-culling-guide-seen-v1";
const LEARN_ON_KEY = "kumars-culling-learning-on";
const RAW_DEST_KEY = "kumars-culling-raw-dest";
const DB_NAME = "kumars-culling-cache";
const DB_VERSION = 2;
const STORE_PHOTOS = "photos";      // saved measurements and thumbnails, keyed by file
const STORE_LEARN = "learning";     // one entry per manual decision
const STORE_RUNS = "runs";          // one entry per culling run
const STORE_SETTINGS = "settings";  // remembered RAW folders
const CACHE_VERSION = "v1";         // change when the measurements change, so old saved results are not reused
const FEATURE_VERSION = 1;          // change when the learning features change, so old entries are not mixed in
const LEARN_MIN = 20;               // decisions needed (with at least 5 keeps and 5 rejects) before learning counts
const WORKER_COUNT = Math.max(2, Math.min(8, (navigator.hardwareConcurrency || 4) - 2));

const $ = (id) => document.getElementById(id);
const els = {
  files: $("files"), folder: $("folder"), picked: $("picked"),
  pickFiles: $("pickFiles"), pickFolder: $("pickFolder"),
  dropPick: $("dropPick"), dropFolder: $("dropFolder"), dropzone: $("dropzone"),
  workspace: $("workspace"), clearCache: $("clearCache"), steps: $("steps"),
  target: $("target"), dup: $("dup"), eye: $("eye"), eyeVal: $("eyeVal"),
  ckSharp: $("ckSharp"), ckExpo: $("ckExpo"), ckEyes: $("ckEyes"), ckDups: $("ckDups"),
  start: $("start"), saveFolder: $("saveFolder"), dlPicks: $("dlPicks"), dlCsv: $("dlCsv"),
  copyRaw: $("copyRaw"), dlNames: $("dlNames"),
  selCount: $("selCount"), selAll: $("selAll"), selKeep: $("selKeep"), selReject: $("selReject"),
  selAuto: $("selAuto"), selClear: $("selClear"),
  sortSel: $("sortSel"),
  statTotal: $("statTotal"), statPicks: $("statPicks"), statDup: $("statDup"), statBad: $("statBad"),
  nAll: $("nAll"), nShort: $("nShort"), nDup: $("nDup"), nBad: $("nBad"), nRej: $("nRej"),
  bar: $("bar"), pct: $("pct"), status: $("status"), warn: $("warn"),
  progress: $("progress"), summary: $("summary"), results: $("results"),
  modal: $("modal"), modalImg: $("modalImg"), modalName: $("modalName"),
  modalMeta: $("modalMeta"), modalWhy: $("modalWhy"), modalClose: $("modalClose"),
  modalKeep: $("modalKeep"), modalReject: $("modalReject"),
  modalPrev: $("modalPrev"), modalNext: $("modalNext"),
  learnOpen: $("learnOpen"), learnModal: $("learnModal"), learnStats: $("learnStats"),
  learnStatus: $("learnStatus"), learnRuns: $("learnRuns"), learnToggle: $("learnToggle"),
  learnExport: $("learnExport"), learnImport: $("learnImport"), learnImportFile: $("learnImportFile"),
  learnReset: $("learnReset"), learnClose: $("learnClose"),
  rawModal: $("rawModal"), rawIntro: $("rawIntro"), rawSrcName: $("rawSrcName"), rawSrcPick: $("rawSrcPick"),
  rawSrcAllow: $("rawSrcAllow"), rawDstRow: $("rawDstRow"), rawDstName: $("rawDstName"),
  rawDstPick: $("rawDstPick"), rawDstAllow: $("rawDstAllow"), rawGo: $("rawGo"), rawClose: $("rawClose"),
  sessionSave: $("sessionSave"), sessionOpen: $("sessionOpen"), sessionFile: $("sessionFile"), sessionNote: $("sessionNote"),
};

let landmarker = null;
let landmarkerError = null;
let lastItems = [];       // every photo read in the last run, with its measurements (input to ranking)
let lastRows = [];        // every photo, ranked
let visible = [];         // photos shown in the grid right now
let selectedIdx = -1;     // the highlighted photo (keyboard focus), index into visible
let previewRow = null;    // photo open in the preview, or null
let previewFullUrl = null;
let chosen = [];
let currentFilter = "all";
let objectUrls = [];
let skippedNames = [];    // files the last run could not read
let running = false;
let currentRunId = null;  // id of the last culling run in the history, so decisions can be linked to it
let learn = { entries: 0, n: 0, keeps: 0, rejects: 0, enabled: true, active: false, weight: 0, accuracy: null, model: null };
const selectedKeys = new Set(); // photos ticked for a bulk action
let lastClickedIdx = -1;

// ---------- Browser storage (IndexedDB) ----------
const dbReady = new Promise((resolve) => {
  try {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_PHOTOS)) db.createObjectStore(STORE_PHOTOS);
      if (!db.objectStoreNames.contains(STORE_LEARN)) db.createObjectStore(STORE_LEARN, { keyPath: "id", autoIncrement: true });
      if (!db.objectStoreNames.contains(STORE_RUNS)) db.createObjectStore(STORE_RUNS, { keyPath: "id", autoIncrement: true });
      if (!db.objectStoreNames.contains(STORE_SETTINGS)) db.createObjectStore(STORE_SETTINGS);
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => resolve(null);
    req.onblocked = () => resolve(null);
  } catch (e) {
    resolve(null); // private mode or storage blocked: everything still works, just without saving
  }
});

// Run fn(store) in one transaction. Resolves with the result of the request fn returns (if any), or
// undefined if storage is unavailable or the transaction fails.
function dbDo(storeName, mode, fn) {
  return dbReady.then((db) => {
    if (!db) return undefined;
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(storeName, mode);
        const req = fn(tx.objectStore(storeName));
        let result;
        if (req) req.onsuccess = () => { result = req.result; };
        tx.oncomplete = () => resolve(result);
        tx.onerror = () => resolve(undefined);
        tx.onabort = () => resolve(undefined);
      } catch (e) {
        resolve(undefined);
      }
    });
  });
}
const cacheKey = (f) => `${CACHE_VERSION}|${fileKey(f)}`;
async function cacheGetMany(keys) {
  const out = new Array(keys.length).fill(null);
  await dbDo(STORE_PHOTOS, "readonly", (s) => {
    keys.forEach((k, i) => { const r = s.get(k); r.onsuccess = () => { out[i] = r.result || null; }; });
  });
  return out;
}
const cachePut = (key, value) => dbDo(STORE_PHOTOS, "readwrite", (s) => s.put(value, key));
const settingGet = (key) => dbDo(STORE_SETTINGS, "readonly", (s) => s.get(key));
const settingPut = (key, value) => dbDo(STORE_SETTINGS, "readwrite", (s) => s.put(value, key));
const getAll = (store) => dbDo(store, "readonly", (s) => s.getAll()).then((r) => r || []);

// ---------- Decisions and shortlist ----------
// A photo is shortlisted if the photographer kept it, or if it is an automatic pick and not rejected.
const isShortlisted = (r) => r.decision === "keep" || (r.decision !== "reject" && r.pick);
const fileKey = (f) => `${f.name}|${f.size}|${f.lastModified}`;
const isRaw = (file) => RAW_EXT.test(file.name);
const isJpeg = (file) => /\.(jpe?g)$/i.test(file.name);
const isSupported = (file) => isJpeg(file) || isRaw(file);

function loadDecisions() {
  try { return JSON.parse(localStorage.getItem(DECISION_KEY)) || {}; } catch (e) { return {}; }
}
function saveDecisions(map) {
  try { localStorage.setItem(DECISION_KEY, JSON.stringify(map)); } catch (e) { /* storage full or blocked */ }
}
// Log manual decisions for learning: what was decided, what the tool had suggested, and the measurements.
function logDecisions(rows) {
  const t = Date.now();
  dbDo(STORE_LEARN, "readwrite", (s) => {
    for (const r of rows) {
      s.add({
        t, run: currentRunId, key: r.key, file: r.file, decision: r.decision || null,
        autoPick: r.pick, tier: r.tier, fv: FEATURE_VERSION, features: r.features,
      });
    }
  });
}
function setDecision(r, value) {
  r.decision = r.decision === value ? null : value; // pressing the same key again clears it
  const map = loadDecisions();
  if (r.decision) map[r.key] = r.decision; else delete map[r.key];
  saveDecisions(map);
  logDecisions([r]);
  refresh();
  if (previewRow === r) renderPreview();
}
// Set one decision ("keep", "reject", or null for automatic) on many photos at once.
function setDecisionMany(rows, value) {
  if (!rows.length) return;
  const map = loadDecisions();
  for (const r of rows) {
    r.decision = value;
    if (value) map[r.key] = value; else delete map[r.key];
  }
  saveDecisions(map);
  logDecisions(rows);
  refresh();
}

// ---------- Learning from manual decisions ----------
const sigmoid = (z) => 1 / (1 + Math.exp(-z));
const predict = (model, x) => sigmoid(model.b + x.reduce((s, v, k) => s + v * model.w[k], 0));

// Logistic regression with balanced classes and a little L2 regularisation. Small and fast: a few
// thousand decisions train in well under a second.
function trainModel(examples) {
  const d = examples[0].x.length;
  const n = examples.length;
  const pos = examples.filter((e) => e.y === 1).length;
  const weightOf = (y) => n / (2 * (y ? pos : n - pos));
  const w = new Array(d).fill(0);
  let b = 0;
  for (let it = 0; it < 500; it++) {
    const gw = new Array(d).fill(0);
    let gb = 0;
    for (const e of examples) {
      const g = (predict({ w, b }, e.x) - e.y) * weightOf(e.y);
      for (let k = 0; k < d; k++) gw[k] += g * e.x[k];
      gb += g;
    }
    for (let k = 0; k < d; k++) w[k] -= 0.5 * (gw[k] / n + 0.01 * w[k]);
    b -= 0.5 * gb / n;
  }
  const model = { w, b };
  const correct = examples.filter((e) => (predict(model, e.x) >= 0.5) === (e.y === 1)).length;
  return { ...model, accuracy: correct / n };
}

const learningEnabled = () => { try { return localStorage.getItem(LEARN_ON_KEY) !== "0"; } catch (e) { return true; } };

// Rebuild the learning state from the decision log: the latest decision per photo counts.
async function refreshLearning() {
  const entries = await getAll(STORE_LEARN);
  const latest = new Map();
  for (const e of entries) if (e.fv === FEATURE_VERSION && Array.isArray(e.features)) latest.set(e.key, e);
  const examples = [...latest.values()]
    .filter((e) => e.decision === "keep" || e.decision === "reject")
    .map((e) => ({ x: e.features, y: e.decision === "keep" ? 1 : 0 }));
  const keeps = examples.filter((e) => e.y === 1).length;
  const enabled = learningEnabled();
  learn = { entries: entries.length, n: examples.length, keeps, rejects: examples.length - keeps,
    enabled, active: false, weight: 0, accuracy: null, model: null };
  if (examples.length >= LEARN_MIN && keeps >= 5 && learn.rejects >= 5) {
    learn.model = trainModel(examples.slice(-5000));
    learn.accuracy = learn.model.accuracy;
    learn.active = enabled;
    learn.weight = enabled ? Math.min(0.5, examples.length / 200) : 0; // grows with data, never more than half
  }
  return learn;
}

// ---------- Steps ----------
function setStep(n) {
  els.steps.querySelectorAll("li").forEach((li) => {
    const s = Number(li.dataset.step);
    li.classList.toggle("done", s < n);
    li.classList.toggle("active", s === n);
  });
}

// ---------- File selection ----------
function setChosen(list) {
  if (running) {
    setProgress(0, 1, "Please wait: culling is still running. Add more photos when it finishes.", true);
    return;
  }
  chosen = [...list].filter(isSupported).sort((a, b) => a.name.localeCompare(b.name));
  const count = chosen.length;
  const rawCount = chosen.filter(isRaw).length;
  els.picked.textContent = count
    ? `${count} photo${count === 1 ? "" : "s"} added` + (rawCount ? ` (${rawCount} RAW: slower; JPEG is faster)` : "")
    : "No JPEG or RAW photos in that selection.";
  els.start.disabled = count === 0;
  const skipped = list.length - count;
  els.warn.textContent = skipped ? `${skipped} file(s) skipped: not JPEG or RAW.` : "";
  els.warn.classList.toggle("err", skipped > 0);
  if (count === 0) {
    setProgress(0, 1, "No JPEG or RAW photos in that selection. Choose again.", true);
    return;
  }
  runCulling(); // start straight away: no extra button to find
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

els.clearCache.addEventListener("click", async () => {
  if (!confirm("Remove the saved previews and measurements of all photos from this browser? " +
    "Your photos and your learning history are not touched. Photos are read again the next time you add them.")) return;
  await dbDo(STORE_PHOTOS, "readwrite", (s) => s.clear());
  setProgress(0, 1, "Saved previews removed from this browser.");
});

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

function eyeOpenness(landmarks, eye) {
  const [upper, lower, outer, inner] = eye.map((i) => landmarks[i]);
  const gap = Math.hypot(upper.x - lower.x, upper.y - lower.y);
  const width = Math.hypot(outer.x - inner.x, outer.y - inner.y) + 1e-9;
  return gap / width;
}

// ---------- Reading photos ----------
function setProgress(done, total, text, isError = false) {
  els.progress.hidden = false;
  const frac = total ? done / total : 0;
  els.bar.style.width = (frac * 100).toFixed(1) + "%";
  els.pct.textContent = Math.round(frac * 100) + "%";
  els.status.textContent = text;
  els.status.classList.toggle("err", isError);
}

function formatDuration(seconds) {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  return m < 60 ? `${m} min ${s % 60} s` : `${Math.floor(m / 60)} h ${m % 60} min`;
}

function makeItem(file, meta) {
  const thumbUrl = URL.createObjectURL(meta.thumb);
  objectUrls.push(thumbUrl);
  return {
    file, key: fileKey(file), name: file.name, thumbUrl, hasFile: file instanceof Blob,
    sharpness: meta.sharpness, clipped: meta.clipped, hash: meta.hash,
    eyeOpen: meta.eyeOpen || [], eyesDone: !!meta.eyesDone,
  };
}

// Read every photo once: saved results are reused; the rest are decoded by several workers at the same time,
// and the face model checks eyes on the main thread as each photo arrives. Returns items in file order.
async function ingest(files, opts) {
  skippedNames = [];
  if (typeof Worker === "undefined" || typeof OffscreenCanvas === "undefined") {
    throw new Error("this browser cannot read photos in the background. Use a current Chrome, Edge or Safari");
  }
  let lm = null;
  if (opts.checks.eyes) {
    if (!landmarker) setProgress(0, files.length, "Loading the face-detection model (first run only; needs internet)...");
    lm = await getLandmarker();
  }

  setProgress(0, files.length, "Checking for photos already read in this browser...");
  const saved = await cacheGetMany(files.map(cacheKey));
  const items = new Array(files.length).fill(null);
  const todo = [];
  files.forEach((f, i) => {
    const meta = saved[i];
    if (meta && meta.thumb && (!lm || meta.eyesDone)) items[i] = makeItem(f, meta);
    else todo.push(i);
  });
  const fromSaved = files.length - todo.length;
  if (!todo.length) return items;

  const t0 = performance.now();
  let done = 0;
  const report = (name) => {
    const elapsed = (performance.now() - t0) / 1000;
    const left = done ? (elapsed / done) * (todo.length - done) : 0;
    const eta = done >= 3 ? ` · about ${formatDuration(left)} left` : "";
    const savedNote = fromSaved ? ` (${fromSaved} already saved)` : "";
    setProgress(fromSaved + done, files.length,
      `Reading ${fromSaved + done} of ${files.length}${savedNote}${eta}${name ? ": " + name : ""}`);
  };
  report("");

  await new Promise((resolve) => {
    const workers = Array.from({ length: Math.min(WORKER_COUNT, todo.length) }, () => new Worker("worker.js"));
    const idle = [...workers];
    let next = 0;
    let waitingForEyes = 0;
    let chain = Promise.resolve();
    const finishOne = (name) => {
      done++;
      report(name);
      if (done === todo.length) {
        workers.forEach((w) => w.terminate());
        resolve();
      }
    };
    // Hand photos to idle workers, but not too far ahead of the face model, to limit memory.
    const pump = () => {
      while (idle.length && next < todo.length && waitingForEyes < WORKER_COUNT * 2) {
        const w = idle.pop();
        const i = todo[next++];
        w.currentId = i;
        w.postMessage({ id: i, file: files[i], wantBitmap: !!lm });
      }
    };
    workers.forEach((w) => {
      w.onmessage = (e) => {
        const r = e.data;
        const f = files[r.id];
        idle.push(w);
        if (!r.ok) {
          skippedNames.push(f.name);
          console.warn("Skipping unreadable file:", f.name, r.error);
          finishOne(f.name);
          pump();
          return;
        }
        waitingForEyes++;
        chain = chain.then(async () => {
          let eyeOpen = [];
          if (lm && r.bitmap) {
            try {
              const res = lm.detect(r.bitmap);
              eyeOpen = (res.faceLandmarks || []).map((face) =>
                Math.min(eyeOpenness(face, LEFT_EYE), eyeOpenness(face, RIGHT_EYE)));
            } catch (err) {
              console.warn("Face check failed:", f.name, err);
            }
          }
          if (r.bitmap) r.bitmap.close();
          const meta = { sharpness: r.sharpness, clipped: r.clipped, hash: r.hash, eyeOpen, eyesDone: !!lm, thumb: r.thumb };
          await cachePut(cacheKey(f), meta);
          items[r.id] = makeItem(f, meta);
          waitingForEyes--;
          finishOne(f.name);
          pump();
        });
        pump();
      };
      w.onerror = (e) => {
        e.preventDefault();
        const f = files[w.currentId];
        skippedNames.push(f ? f.name : "a photo");
        idle.push(w);
        finishOne(f ? f.name : "");
        pump();
      };
    });
    pump();
  });
  return items;
}

// ---------- Ranking (same rules as rank.py, plus learning) ----------
function percentileRank(values) {
  const n = values.length;
  const order = [...values.keys()].sort((a, b) => values[a] - values[b] || a - b);
  const ranks = new Float64Array(n);
  order.forEach((id, pos) => (ranks[id] = pos / Math.max(n - 1, 1)));
  return ranks;
}

function popcount32(x) {
  x = x - ((x >>> 1) & 0x55555555);
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  x = (x + (x >>> 4)) & 0x0f0f0f0f;
  return Math.imul(x, 0x01010101) >>> 24;
}

// Group photos whose 64-bit hashes differ by at most maxDistance bits.
function groupDuplicates(hashes, maxDistance) {
  const n = hashes.length;
  const parent = Array.from({ length: n }, (_, i) => i);
  const find = (x) => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  for (let i = 0; i < n; i++) {
    const [alo, ahi] = hashes[i];
    for (let j = i + 1; j < n; j++) {
      const d = popcount32(alo ^ hashes[j][0]) + popcount32(ahi ^ hashes[j][1]);
      if (d <= maxDistance) {
        const ra = find(i), rb = find(j);
        if (ra !== rb) parent[rb] = ra;
      }
    }
  }
  return Array.from({ length: n }, (_, i) => find(i));
}

function rankItems(items, opts, learnState) {
  const n = items.length;
  const checks = opts.checks;
  const sharp = items.map((x) => x.sharpness);
  const clip = items.map((x) => x.clipped);
  const closedOf = items.map((x) => (checks.eyes ? x.eyeOpen.filter((o) => o < opts.eye).length : 0));
  const pSharp = percentileRank(sharp);
  const pClip = percentileRank(clip.map((c) => -c));
  const ruleScore = items.map((_, i) => 0.7 * pSharp[i] + 0.3 * pClip[i]);

  const sorted = [...sharp].sort((a, b) => a - b);
  const median = n % 2 ? sorted[(n - 1) / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;

  const groups = checks.dups
    ? groupDuplicates(items.map((x) => x.hash), opts.dup)
    : items.map((_, i) => i);
  const groupSize = new Map();
  groups.forEach((g) => groupSize.set(g, (groupSize.get(g) || 0) + 1));

  // Learning features: measured relative to this shoot, so they carry over between shoots.
  const features = items.map((x, i) => {
    const faces = x.eyeOpen.length;
    const minOpen = faces ? Math.min(...x.eyeOpen) : 0.35;
    const ratio = Math.max(-3, Math.min(3, Math.log((sharp[i] + 1) / (median + 1))));
    return [
      pSharp[i], pClip[i], Math.min(1, clip[i] * 5), ratio / 3,
      Math.min(faces, 5) / 5, faces ? closedOf[i] / faces : 0, Math.min(1, minOpen / 0.35), faces ? 1 : 0,
      Math.min(1, Math.log2(groupSize.get(groups[i])) / 4), ruleScore[i],
    ];
  });
  const w = learnState && learnState.active ? learnState.weight : 0;
  const learned = w ? features.map((f) => predict(learnState.model, f)) : null;
  const score = items.map((_, i) => (w ? (1 - w) * ruleScore[i] + w * learned[i] : ruleScore[i]));

  const flagged = items.map((x, i) =>
    (checks.sharp && sharp[i] < 0.3 * median) ||
    (checks.expo && clip[i] > 0.2) ||
    (checks.eyes && closedOf[i] > 0));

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
    const faces = x.eyeOpen.length;
    if (tier[i] === 2) {
      if (checks.sharp && sharp[i] < 0.3 * median) reasons.push("Blurry: far softer than the rest of the shoot");
      if (checks.expo && clip[i] > 0.2) reasons.push("Exposure: large blown or crushed areas");
      if (checks.eyes && closedOf[i] > 0) reasons.push(`Closed eyes on ${closedOf[i]} of ${faces} face(s)`);
    } else if (tier[i] === 1) {
      reasons.push("Near-duplicate of a stronger frame");
    } else {
      const size = byGroup.get(groups[i]).length;
      reasons.push(size > 1 ? `Best of ${size} similar frames` : "Unique frame, sharp and well exposed");
    }
    if (learned && learned[i] >= 0.75) reasons.push("Learning: like photos you kept before");
    if (learned && learned[i] <= 0.25) reasons.push("Learning: like photos you rejected before");
    return {
      file: x.name, fileObj: x.file, hasFile: x.hasFile, key: x.key, url: x.thumbUrl,
      tier: tier[i], group: groups[i], score: score[i], learned: learned ? learned[i] : null,
      sharpness: x.sharpness, clipped: x.clipped, faces, closed: closedOf[i], flagged: flagged[i],
      features: features[i], reasons,
      decision: null,   // "keep", "reject", or null for automatic
      pick: false, rank: 0,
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
    if (r.tier === 1 && rankOf.has(r.group)) r.reasons[0] = `Near-duplicate of pick #${rankOf.get(r.group)}`;
  });
  return rows;
}

// Rank again from the saved measurements: instant, no photo is read again.
function rerank() {
  if (!lastItems.length) return;
  const opts = readOptions();
  const keepPreview = previewRow && previewRow.key;
  lastRows = rankItems(lastItems, opts, learn);
  const saved = loadDecisions();
  lastRows.forEach((r) => {
    const d = saved[r.key];
    if (d === "keep" || d === "reject") r.decision = d;
  });
  refresh();
  if (keepPreview) {
    const r = lastRows.find((x) => x.key === keepPreview);
    if (r) { previewRow = r; renderPreview(); }
  }
  const missingEyes = opts.checks.eyes ? lastItems.filter((x) => !x.eyesDone).length : 0;
  if (missingEyes) {
    els.warn.textContent = `The eye check has not run on ${missingEyes} photo(s). Press Run again to run it; ` +
      "photos already read are not read again.";
    els.warn.classList.remove("err");
  }
}

let rerankTimer = null;
function scheduleRerank() {
  if (!lastItems.length || running) return;
  clearTimeout(rerankTimer);
  rerankTimer = setTimeout(async () => {
    await refreshLearning();
    rerank();
    const session = await settingGet("session");
    if (session) settingPut("session", { ...session, settings: readOptions() });
    els.status.textContent = `Re-ranked with the new settings: ${lastRows.length} photos, ` +
      `${lastRows.filter(isShortlisted).length} shortlisted.`;
  }, 200);
}
els.target.addEventListener("input", scheduleRerank);
els.eye.addEventListener("input", scheduleRerank);
[els.dup, els.ckSharp, els.ckExpo, els.ckEyes, els.ckDups].forEach((el) => el.addEventListener("change", scheduleRerank));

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

const canPickFolder = () => "showDirectoryPicker" in window;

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
  const connected = rows.every((r) => r.hasFile);
  els.saveFolder.disabled = short === 0 || !canPickFolder() || !connected;
  els.saveFolder.title = canPickFolder()
    ? "Save the shortlisted photos into a folder you choose"
    : "Folder saving needs Chrome or Edge. Use Export shortlist (ZIP) instead.";
  els.copyRaw.disabled = short === 0 || !canPickFolder();
  els.copyRaw.title = canPickFolder()
    ? "Copy the RAW files with the same names as the shortlist"
    : "Copying RAW files needs Chrome or Edge. Use Export names list instead.";
  els.dlPicks.disabled = short === 0 || !connected;
  if (!connected) {
    els.saveFolder.title = els.dlPicks.title =
      "Restored session: add the same photos again (it takes seconds) to save or ZIP the JPEGs.";
  } else {
    els.dlPicks.title = "Download the shortlisted photos as one ZIP";
  }
  els.sessionSave.disabled = rows.length === 0;
  els.dlNames.disabled = short === 0;
  els.dlCsv.disabled = rows.length === 0;
}

function computeVisible() {
  let list = lastRows.filter((r) => matchesFilter(r, currentFilter));
  if (els.sortSel.value === "name") list = [...list].sort((a, b) => a.file.localeCompare(b.file));
  visible = list;
  if (selectedIdx >= visible.length) selectedIdx = visible.length - 1;
}

function makeCard(r, idx) {
  const card = document.createElement("div");
  card.className = `card t${r.tier}` + (idx === selectedIdx ? " selected" : "") +
    (r.decision === "reject" ? " is-rej" : "") + (selectedKeys.has(r.key) ? " ticked" : "");
  card.setAttribute("role", "button");
  card.tabIndex = 0;

  const thumb = document.createElement("div");
  thumb.className = "thumb";
  const img = document.createElement("img");
  img.loading = "lazy";
  img.decoding = "async";
  img.alt = "";
  img.src = r.url;
  const tick = document.createElement("input");
  tick.type = "checkbox";
  tick.className = "tick";
  tick.checked = selectedKeys.has(r.key);
  tick.title = "Select for a bulk action (Space). Shift-click selects a range.";
  tick.setAttribute("aria-label", `Select ${r.file}`);
  tick.addEventListener("click", (e) => { e.stopPropagation(); toggleSelect(idx, e.shiftKey); });
  thumb.append(img, tick);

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
    empty.textContent = lastRows.length ? "No photos in this view." : "Reading your photos. The ranked photos appear here when reading finishes.";
    frag.append(empty);
  } else {
    visible.forEach((r, idx) => frag.append(makeCard(r, idx)));
  }
  els.results.replaceChildren(frag);
  els.summary.textContent = `Showing ${visible.length} of ${lastRows.length}`;
}

function selectRow(idx) {
  selectedIdx = idx;
  const cards = els.results.querySelectorAll(".card");
  cards.forEach((c, i) => c.classList.toggle("selected", i === idx));
  if (cards[idx]) cards[idx].scrollIntoView({ block: "nearest" });
}

function refresh() {
  updateStats(lastRows);
  computeVisible();
  renderGrid();
  updateSelectionUi();
  if (lastRows.length && !running) {
    const short = lastRows.filter(isShortlisted).length;
    els.status.textContent = `${lastRows.length} photos ranked, ${short} shortlisted.`;
  }
}

function refreshTabCounts() {
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.filter === currentFilter));
}

// ---------- Selecting many photos ----------
function toggleSelect(idx, range) {
  const r = visible[idx];
  if (!r) return;
  if (range && lastClickedIdx >= 0 && lastClickedIdx < visible.length) {
    const a = Math.min(lastClickedIdx, idx);
    const b = Math.max(lastClickedIdx, idx);
    for (let i = a; i <= b; i++) selectedKeys.add(visible[i].key);
  } else if (selectedKeys.has(r.key)) {
    selectedKeys.delete(r.key);
  } else {
    selectedKeys.add(r.key);
  }
  lastClickedIdx = idx;
  updateSelectionUi();
}

function selectedRows() {
  return lastRows.filter((r) => selectedKeys.has(r.key));
}

function updateSelectionUi() {
  const n = selectedRows().length;
  els.selCount.textContent = n ? `${n} selected` : "None selected";
  [els.selKeep, els.selReject, els.selAuto, els.selClear].forEach((b) => (b.disabled = n === 0));
  els.selAll.disabled = visible.length === 0;
  els.results.querySelectorAll(".card").forEach((c, i) => {
    const on = !!visible[i] && selectedKeys.has(visible[i].key);
    c.classList.toggle("ticked", on);
    const t = c.querySelector(".tick");
    if (t) t.checked = on;
  });
}

els.selAll.addEventListener("click", () => {
  visible.forEach((r) => selectedKeys.add(r.key));
  updateSelectionUi();
});
els.selClear.addEventListener("click", () => {
  selectedKeys.clear();
  lastClickedIdx = -1;
  updateSelectionUi();
});
els.selKeep.addEventListener("click", () => setDecisionMany(selectedRows(), "keep"));
els.selReject.addEventListener("click", () => setDecisionMany(selectedRows(), "reject"));
els.selAuto.addEventListener("click", () => setDecisionMany(selectedRows(), null));

// ---------- Preview ----------
function openPreview(r) {
  previewRow = r;
  els.modal.classList.add("show");
  renderPreview();
}

// The full-size photo for the preview. RAW files show their embedded preview. Null if it cannot be shown.
async function fullImageUrl(r) {
  if (previewFullUrl) {
    URL.revokeObjectURL(previewFullUrl);
    previewFullUrl = null;
  }
  if (!r.hasFile) return null; // restored session: only the small preview is available
  let blob = r.fileObj;
  if (RAW_EXT.test(r.file)) {
    try { blob = rawPreviews(await r.fileObj.arrayBuffer())[0] || null; } catch (e) { blob = null; }
  }
  if (!blob) return null;
  previewFullUrl = URL.createObjectURL(blob);
  return previewFullUrl;
}

function renderPreview() {
  const r = previewRow;
  els.modalImg.src = r.url; // the small thumbnail shows at once, the full photo replaces it when ready
  fullImageUrl(r).then((url) => { if (url && previewRow === r) els.modalImg.src = url; });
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
  if (r.learned !== null) items.push(["Learning says", `${Math.round(r.learned * 100)}% keep`]);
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
  els.modalKeep.classList.toggle("on", r.decision === "keep");
  els.modalReject.classList.toggle("on", r.decision === "reject");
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

// ---------- Learning & history panel ----------
function fmtDate(t) {
  return new Date(t).toLocaleString(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
}

async function renderLearningPanel() {
  await refreshLearning();
  const runs = await getAll(STORE_RUNS);
  const entries = await getAll(STORE_LEARN);
  const photosCulled = runs.reduce((s, r) => s + (r.photos || 0), 0);
  const stat = (label, value) => {
    const d = document.createElement("div");
    d.className = "lstat";
    const v = document.createElement("b");
    v.textContent = value;
    const l = document.createElement("span");
    l.textContent = label;
    d.append(v, l);
    return d;
  };
  els.learnStats.replaceChildren(
    stat("cullings done", runs.length),
    stat("photos culled", photosCulled.toLocaleString()),
    stat("manual decisions logged", entries.length.toLocaleString()),
    stat("photos learned from", `${learn.n} (${learn.keeps} kept, ${learn.rejects} rejected)`),
  );
  els.learnToggle.checked = learn.enabled;
  if (!learn.model) {
    const need = Math.max(0, LEARN_MIN - learn.n);
    els.learnStatus.textContent = `Not learning yet. It starts after ${LEARN_MIN} decisions with at least 5 keeps and 5 rejects` +
      (need ? ` (${need} more decisions needed).` : " (more keeps or rejects needed).");
  } else if (!learn.enabled) {
    els.learnStatus.textContent = "Learning is switched off. Your decisions are still logged.";
  } else {
    els.learnStatus.textContent = `Learning is on. It counts for ${Math.round(learn.weight * 100)}% of each photo's score ` +
      `and agrees with ${Math.round(learn.accuracy * 100)}% of your past decisions. The share grows as you make more decisions, up to 50%.`;
  }
  const changesByRun = new Map();
  entries.forEach((e) => changesByRun.set(e.run, (changesByRun.get(e.run) || 0) + 1));
  const rows = runs.slice(-25).reverse().map((r) => {
    const tr = document.createElement("tr");
    [fmtDate(r.t), r.photos, r.shortlisted, changesByRun.get(r.id) || 0, formatDuration(r.seconds),
      r.learnWeight ? `${Math.round(r.learnWeight * 100)}%` : "off"].forEach((v) => {
      const td = document.createElement("td");
      td.textContent = String(v);
      tr.append(td);
    });
    return tr;
  });
  if (!rows.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 6;
    td.textContent = "No cullings yet.";
    tr.append(td);
    rows.push(tr);
  }
  els.learnRuns.replaceChildren(...rows);
}

els.learnOpen.addEventListener("click", async () => {
  await renderLearningPanel();
  els.learnModal.classList.add("show");
});
els.learnClose.addEventListener("click", () => els.learnModal.classList.remove("show"));
els.learnModal.addEventListener("click", (e) => { if (e.target === els.learnModal) els.learnModal.classList.remove("show"); });
els.learnToggle.addEventListener("change", async () => {
  try { localStorage.setItem(LEARN_ON_KEY, els.learnToggle.checked ? "1" : "0"); } catch (e) { /* blocked */ }
  await renderLearningPanel();
  rerank();
});
els.learnExport.addEventListener("click", async () => {
  const data = { app: "KUMARSPHOTO Culling Studio", format: 1, exported: new Date().toISOString(),
    learning: await getAll(STORE_LEARN), runs: await getAll(STORE_RUNS) };
  saveBlob(new Blob([JSON.stringify(data)], { type: "application/json" }),
    `kumarsphoto-learning-${new Date().toISOString().slice(0, 10)}.json`);
});
els.learnImport.addEventListener("click", () => els.learnImportFile.click());
els.learnImportFile.addEventListener("change", async () => {
  const f = els.learnImportFile.files[0];
  els.learnImportFile.value = "";
  if (!f) return;
  try {
    const data = JSON.parse(await f.text());
    if (data.app !== "KUMARSPHOTO Culling Studio" || !Array.isArray(data.learning)) throw new Error("not a learning file");
    const strip = ({ id, ...rest }) => rest; // new ids here, so imported entries never overwrite local ones
    await dbDo(STORE_LEARN, "readwrite", (s) => { data.learning.forEach((e) => s.add({ ...strip(e), run: null, imported: true })); });
    await dbDo(STORE_RUNS, "readwrite", (s) => { (data.runs || []).forEach((r) => s.add({ ...strip(r), imported: true })); });
    await renderLearningPanel();
    rerank();
    alert(`Imported ${data.learning.length} decisions and ${(data.runs || []).length} cullings.`);
  } catch (err) {
    alert("Could not import that file: " + err.message);
  }
});
els.learnReset.addEventListener("click", async () => {
  if (!confirm("Delete all logged decisions and culling history from this browser? Learning starts again from zero. " +
    "Export first if you want a copy.")) return;
  await dbDo(STORE_LEARN, "readwrite", (s) => s.clear());
  await dbDo(STORE_RUNS, "readwrite", (s) => s.clear());
  await renderLearningPanel();
  rerank();
});

// Keyboard: K keep, X reject, Space tick for a bulk action, arrows move, Enter opens, Esc closes.
const anyDialogOpen = () => [helpEl, els.learnModal, els.rawModal].some((m) => m.classList.contains("show"));
document.addEventListener("keydown", (e) => {
  if (e.target.matches && e.target.matches("input:not(.tick), select, textarea")) return;
  if (e.key === "Escape") {
    closeHelp();
    els.learnModal.classList.remove("show");
    els.rawModal.classList.remove("show");
    closePreview();
    return;
  }
  if (anyDialogOpen()) return; // no culling keys while a dialog is open
  if (!visible.length || !els.workspace.classList.contains("show")) return;
  const current = previewRow || visible[selectedIdx] || visible[0];
  const key = e.key.toLowerCase();
  if (key === "k") { e.preventDefault(); setDecision(current, "keep"); }
  else if (key === "x") { e.preventDefault(); setDecision(current, "reject"); }
  else if (e.key === " " && !previewRow) {
    e.preventDefault();
    toggleSelect(selectedIdx < 0 ? 0 : selectedIdx, e.shiftKey);
  } else if (e.key === "ArrowRight" || e.key === "ArrowDown") {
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
    lastClickedIdx = -1;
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
    setStep(4);
  } catch (err) {
    setProgress(0, 1, "Saving stopped: " + err.message, true);
    console.error(err);
  }
});

// A folder name inside dir that does not exist yet: base, then "base 2", "base 3" ... Nothing is overwritten.
async function freeFolderName(dir, base) {
  for (let n = 1; n < 1000; n++) {
    const name = n === 1 ? base : `${base} ${n}`;
    try {
      await dir.getDirectoryHandle(name);
    } catch (e) {
      if (e.name === "NotFoundError") return name;
      if (e.name !== "TypeMismatchError") throw e; // a file with that name: try the next name
    }
  }
  throw new Error(`too many ${base} folders`);
}

// ---------- RAW copy ----------
// The RAW folder and the destination folder are remembered (Chrome and Edge keep folder access between
// visits when you choose "Allow on every visit"), so after the first time the copy is one click.
let rawSrc = null;
let rawDst = null;
const rawDestMode = () => (document.querySelector('input[name="rawDest"]:checked') || {}).value || "inside";

async function permission(handle, mode) {
  if (!handle) return "none";
  try { return await handle.queryPermission({ mode }); } catch (e) { return "prompt"; }
}

async function updateRawDialog() {
  const inside = rawDestMode() === "inside";
  const n = shortlistRows().length;
  els.rawIntro.textContent = `Copies the RAW files with the same names as your ${n} shortlisted photo(s), ` +
    "for example DSC01234.jpg and DSC01234.ARW, into a new SHORTLISTED_RAW folder. RAW files are copied, never moved.";
  const srcMode = inside ? "readwrite" : "read";
  const srcState = await permission(rawSrc, srcMode);
  const dstState = inside ? "granted" : await permission(rawDst, "readwrite");
  els.rawSrcName.textContent = rawSrc ? `${rawSrc.name}${srcState === "granted" ? "  ✓" : ""}` : "Not chosen";
  els.rawSrcAllow.hidden = !rawSrc || srcState === "granted";
  els.rawDstRow.hidden = inside;
  els.rawDstName.textContent = rawDst ? `${rawDst.name}${dstState === "granted" ? "  ✓" : ""}` : "Not chosen";
  els.rawDstAllow.hidden = inside || !rawDst || dstState === "granted";
  els.rawGo.disabled = !(srcState === "granted" && dstState === "granted") || n === 0;
}

els.copyRaw.addEventListener("click", async () => {
  if (!canPickFolder()) {
    setProgress(0, 1, "Copying RAW files needs Chrome or Edge on a computer. Use Export names list instead.", true);
    return;
  }
  rawSrc = rawSrc || (await settingGet("rawSource")) || null;
  rawDst = rawDst || (await settingGet("rawDest")) || null;
  let saved = "inside";
  try { saved = localStorage.getItem(RAW_DEST_KEY) || "inside"; } catch (e) { /* blocked */ }
  const radio = document.querySelector(`input[name="rawDest"][value="${saved}"]`);
  if (radio) radio.checked = true;
  await updateRawDialog();
  els.rawModal.classList.add("show");
});
els.rawClose.addEventListener("click", () => els.rawModal.classList.remove("show"));
els.rawModal.addEventListener("click", (e) => { if (e.target === els.rawModal) els.rawModal.classList.remove("show"); });
document.querySelectorAll('input[name="rawDest"]').forEach((r) => r.addEventListener("change", () => {
  try { localStorage.setItem(RAW_DEST_KEY, rawDestMode()); } catch (e) { /* blocked */ }
  updateRawDialog();
}));
els.rawSrcPick.addEventListener("click", async () => {
  try {
    rawSrc = await window.showDirectoryPicker({ id: "kumars-raw", mode: rawDestMode() === "inside" ? "readwrite" : "read" });
    await settingPut("rawSource", rawSrc);
  } catch (e) { /* cancelled */ }
  updateRawDialog();
});
els.rawDstPick.addEventListener("click", async () => {
  try {
    rawDst = await window.showDirectoryPicker({ id: "kumars-raw-dest", mode: "readwrite" });
    await settingPut("rawDest", rawDst);
  } catch (e) { /* cancelled */ }
  updateRawDialog();
});
els.rawSrcAllow.addEventListener("click", async () => {
  try { await rawSrc.requestPermission({ mode: rawDestMode() === "inside" ? "readwrite" : "read" }); } catch (e) { /* denied */ }
  updateRawDialog();
});
els.rawDstAllow.addEventListener("click", async () => {
  try { await rawDst.requestPermission({ mode: "readwrite" }); } catch (e) { /* denied */ }
  updateRawDialog();
});

els.rawGo.addEventListener("click", async () => {
  const list = shortlistRows();
  if (!list.length || !rawSrc) return;
  const destRoot = rawDestMode() === "inside" ? rawSrc : rawDst;
  if (!destRoot) return;
  els.rawModal.classList.remove("show");
  els.warn.textContent = "";
  els.warn.classList.remove("err");
  try {
    setProgress(0, 1, `Looking for RAW files in "${rawSrc.name}"...`);
    const rawByStem = new Map();
    for await (const handle of rawSrc.values()) {
      if (handle.kind === "file" && ANY_RAW_EXT.test(handle.name)) {
        const stem = stemOf(handle.name);
        if (!rawByStem.has(stem)) rawByStem.set(stem, handle);
      }
    }
    const { matched, missing } = matchRaw(list, rawByStem);
    if (!matched.length) {
      setProgress(0, 1, `No matching RAW files in "${rawSrc.name}". RAW names must match the photo names, ` +
        "for example DSC01234.jpg and DSC01234.ARW.", true);
      return;
    }
    const position = new Map(list.map((r, i) => [r, i]));
    const outName = await freeFolderName(destRoot, `SHORTLISTED_RAW ${new Date().toISOString().slice(0, 10)}`);
    const outDir = await destRoot.getDirectoryHandle(outName, { create: true });
    for (let i = 0; i < matched.length; i++) {
      const { row, raw } = matched[i];
      setProgress(i, matched.length, `Copying RAW ${i + 1} of ${matched.length}: ${raw.name}`);
      const out = await outDir.getFileHandle(shortlistName(position.get(row), raw.name), { create: true });
      const writable = await out.createWritable();
      await writable.write(await raw.getFile());
      await writable.close();
    }
    setProgress(matched.length, matched.length, `Copied ${matched.length} RAW file(s) into "${destRoot.name}/${outName}".`);
    setStep(4);
    if (missing.length) {
      const shown = missing.slice(0, 8).map((r) => r.file).join(", ") + (missing.length > 8 ? " and more" : "");
      els.warn.textContent = `${missing.length} shortlisted photo(s) have no RAW file with the same name: ${shown}.`;
      els.warn.classList.add("err");
    }
  } catch (err) {
    setProgress(0, 1, "RAW copy stopped: " + err.message, true);
    console.error(err);
  }
});

els.dlNames.addEventListener("click", () => {
  const list = shortlistRows();
  if (!list.length) return;
  saveBlob(new Blob([list.map((r) => r.file).join("\n") + "\n"], { type: "text/plain" }), "shortlist-names.txt");
  setProgress(1, 1, `Names list ready: ${list.length} file name(s) saved as shortlist-names.txt.`);
  setStep(4);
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
    setStep(4);
  } catch (err) {
    setProgress(0, 1, "ZIP failed: " + err.message, true);
    console.error(err);
  }
});

els.dlCsv.addEventListener("click", () => {
  const header = ["rank", "file", "result", "decision", "shortlisted", "score", "sharpness",
    "clipped_fraction", "faces", "closed_faces", "learned_keep", "reasons"];
  const lines = [header.join(",")];
  for (const r of lastRows) {
    lines.push([r.rank, r.file, TIER_NAMES[r.tier], r.decision || "automatic",
      isShortlisted(r), r.score.toFixed(4), r.sharpness.toFixed(2), r.clipped.toFixed(4),
      r.faces, r.closed, r.learned === null ? "" : r.learned.toFixed(2), r.reasons.join("; ")].map(csvEscape).join(","));
  }
  saveBlob(new Blob([lines.join("\n") + "\n"], { type: "text/csv" }), "culling-report.csv");
});

// ---------- Session: saved automatically, restored after a refresh ----------
// The session is the list of photos in the last culling plus the settings. The measurements, previews and
// decisions are saved separately as each photo is read, so a refresh or a closed tab loses nothing.
const fileStub = (f) => ({ name: f.name, size: f.size, lastModified: f.lastModified });

function saveSession(files, opts, extra = {}) {
  return settingPut("session", { t: Date.now(), files: files.map(fileStub), settings: opts, ...extra });
}

function applyOptions(o) {
  if (!o) return;
  els.target.value = o.top;
  els.dup.value = String(o.dup);
  els.eye.value = o.eye;
  els.eyeVal.textContent = Number(o.eye).toFixed(2);
  if (o.checks) {
    els.ckSharp.checked = !!o.checks.sharp;
    els.ckExpo.checked = !!o.checks.expo;
    els.ckEyes.checked = !!o.checks.eyes;
    els.ckDups.checked = !!o.checks.dups;
  }
}

// Show the last session again from the saved previews and measurements. Photos that were not read before
// the page closed are listed, and are read when the same photos are added again.
async function restoreSession() {
  const session = await settingGet("session");
  if (!session || !session.files || !session.files.length) return false;
  applyOptions(session.settings);
  const stubs = session.files;
  const saved = await cacheGetMany(stubs.map(cacheKey));
  const items = [];
  stubs.forEach((f, i) => { if (saved[i] && saved[i].thumb) items.push(makeItem(f, saved[i])); });
  const missing = stubs.length - items.length;
  if (!items.length) {
    els.picked.textContent = `Last session (${stubs.length} photos) was not read yet. Add the same photos to continue.`;
    return false;
  }
  lastItems = items;
  currentRunId = session.runId ?? null;
  showWorkspace(true);
  await refreshLearning();
  rerank();
  setStep(3);
  const when = fmtDate(session.t);
  setProgress(items.length, stubs.length,
    `Restored your session from ${when}: ${items.length} photos, ${shortlistRows().length} shortlisted, decisions kept.`);
  els.warn.textContent = (missing
    ? `${missing} photo(s) were not read before the page closed. Add the same photos again to finish; the ${items.length} already read are not read again. `
    : "") + "To save or ZIP the JPEGs, add the same photos again: it takes seconds. RAW copy, names list and report work now.";
  els.warn.classList.remove("err");
  els.picked.textContent = `Restored ${items.length} of ${stubs.length} photos from ${when}.`;
  els.sessionNote.textContent = `Session saved automatically · ${when}`;
  return true;
}

// A session file: the photo list, settings and decisions, to keep a copy or continue in another browser.
els.sessionSave.addEventListener("click", () => {
  if (!lastRows.length) return;
  const decisions = {};
  lastRows.forEach((r) => { if (r.decision) decisions[r.key] = r.decision; });
  const data = { app: "KUMARSPHOTO Culling Studio", format: "session", version: 1, saved: new Date().toISOString(),
    settings: readOptions(), files: lastItems.map((x) => fileStub(x.file)), decisions,
    shortlist: shortlistRows().map((r) => r.file) };
  saveBlob(new Blob([JSON.stringify(data, null, 1)], { type: "application/json" }),
    `culling-session-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.json`);
  setProgress(1, 1, `Session file saved: ${lastRows.length} photos, ${Object.keys(decisions).length} decisions.`);
});
els.sessionOpen.addEventListener("click", () => els.sessionFile.click());
els.sessionFile.addEventListener("change", async () => {
  const f = els.sessionFile.files[0];
  els.sessionFile.value = "";
  if (!f || running) return;
  try {
    const data = JSON.parse(await f.text());
    if (data.app !== "KUMARSPHOTO Culling Studio" || data.format !== "session" || !Array.isArray(data.files)) {
      throw new Error("not a culling session file");
    }
    const map = loadDecisions();
    Object.assign(map, data.decisions || {});
    saveDecisions(map);
    await settingPut("session", { t: Date.parse(data.saved) || Date.now(), files: data.files, settings: data.settings });
    applyOptions(data.settings);
    const ok = await restoreSession();
    if (!ok) {
      showWorkspace(false);
      setProgress(0, 1, `Session opened: ${data.files.length} photos and ${Object.keys(data.decisions || {}).length} decisions. ` +
        "This browser has no previews of them yet, so add the same photos to continue.");
    }
  } catch (err) {
    setProgress(0, 1, "Could not open that session file: " + err.message, true);
  }
});

// While photos are being read, ask before the page is closed or refreshed. Work is saved either way.
window.addEventListener("beforeunload", (e) => {
  if (!running) return;
  e.preventDefault();
  e.returnValue = "";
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

async function runCulling() {
  if (!chosen.length || running) return;
  running = true;
  const opts = readOptions();
  const files = chosen;
  const t0 = performance.now();

  clearObjectUrls();
  lastItems = [];
  lastRows = [];
  visible = [];
  selectedIdx = -1;
  lastClickedIdx = -1;
  selectedKeys.clear();
  currentFilter = "all";
  refreshTabCounts();
  updateStats([]);
  renderGrid();
  els.warn.textContent = "";
  els.warn.classList.remove("err");
  els.start.disabled = true;
  showWorkspace(true);
  setStep(2);
  setProgress(0, files.length, `Starting with ${files.length} photo(s)...`);
  await saveSession(files, opts); // a refresh from here on restores whatever has been read
  els.sessionNote.textContent = "Session saved automatically as photos are read";

  try {
    const items = await ingest(files, opts);
    lastItems = items.filter(Boolean);
    if (skippedNames.length) {
      els.warn.classList.add("err");
      const shown = skippedNames.slice(0, 5).join(", ") + (skippedNames.length > 5 ? " and more" : "");
      els.warn.textContent = [els.warn.textContent, `Skipped ${skippedNames.length} file(s) that could not be read: ${shown}.`]
        .filter(Boolean).join(" ");
    }
    if (!lastItems.length) {
      setProgress(0, 1, "No readable photos. Check the file types, then try again.", true);
      return;
    }
    setProgress(lastItems.length, lastItems.length, "Ranking photos...");
    await refreshLearning();
    running = false;
    rerank();
    const secs = (performance.now() - t0) / 1000;
    const shortlisted = shortlistRows().length;
    currentRunId = await dbDo(STORE_RUNS, "readwrite", (s) => s.add({
      t: Date.now(), photos: lastItems.length, fromSaved: null, shortlisted, top: opts.top,
      settings: opts, seconds: secs, learnWeight: learn.weight, learnN: learn.n,
    })) ?? null;
    await saveSession(files, opts, { runId: currentRunId });
    els.sessionNote.textContent = `Session saved automatically · ${fmtDate(Date.now())}`;
    const learnNote = learn.active ? ` Learning from ${learn.n} of your past decisions is on.` : "";
    setProgress(lastItems.length, lastItems.length,
      `Done in ${formatDuration(secs)}. ${lastRows.length} photos ranked, ${shortlisted} shortlisted.${learnNote} ` +
      "Change any setting to re-rank instantly.");
    setStep(3);
    els.start.textContent = "Run again";
  } catch (err) {
    setProgress(0, 1, "Something went wrong: " + err.message, true);
    console.error(err);
  } finally {
    running = false;
    els.start.disabled = chosen.length === 0;
  }
}
els.start.addEventListener("click", runCulling);

setStep(1);
refreshLearning().then(() => restoreSession());
