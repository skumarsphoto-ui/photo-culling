// KUMARSPHOTO Culling Studio: photo reading worker. Several of these run at once, so photos are read
// in parallel instead of one at a time. For each photo a worker returns the measurements (sharpness,
// exposure, duplicate hash), a small JPEG thumbnail, and every face it finds: position, focus, how open
// the eyes are, and a face print used to recognise the same person in other photos.
// Photos never leave this computer.
const ASSET_VERSION = new URL(self.location.href).search; // the page adds ?v=..., so files never mix versions
importScripts("raw.js" + ASSET_VERSION, "vision.js" + ASSET_VERSION);
const V = self.KumarsVision;
const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const MEDIAPIPE = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/";


const MAX_SIDE = 1200;   // working size for measurements, same as rank.py
const THUMB_SIDE = 360;  // grid thumbnail size
const FOCUS_SIDE = 2400; // size for focus and faces: about what a client sees on a large screen
const MIN_FACE = 24;     // smallest face kept, in pixels at FOCUS_SIDE
const MIN_PRINT = 40;    // smallest face that gets a face print
const MAX_FACES = 40;
let models = null;       // {yunet, sface, eyes}; eyes may be null

async function openImage(file) {
  if (!self.KumarsRaw.RAW_EXT.test(file.name)) return createImageBitmap(file);
  const previews = self.KumarsRaw.rawPreviews(await file.arrayBuffer());
  for (const blob of previews) {
    try {
      return await createImageBitmap(blob);
    } catch (err) {
      // not a usable preview; try the next one
    }
  }
  throw new Error("no embedded JPEG preview in this RAW file");
}

function scaled(src, maxSide) {
  const scale = Math.min(1, maxSide / Math.max(src.width, src.height));
  const w = Math.max(1, Math.round(src.width * scale));
  const h = Math.max(1, Math.round(src.height * scale));
  const canvas = new OffscreenCanvas(w, h);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(src, 0, 0, w, h);
  return { canvas, ctx, w, h };
}

// Sharpness (variance of the Laplacian) and the share of blown or crushed pixels.
function grayAndStats(data, w, h) {
  const gray = new Float32Array(w * h);
  let clipped = 0;
  for (let i = 0, p = 0; i < w * h; i++, p += 4) {
    const g = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
    gray[i] = g;
    if (g <= 5 || g >= 250) clipped++;
  }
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
  return { sharpness: n ? sumsq / n - mean * mean : 0, clipped: clipped / (w * h) };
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

// 64-bit perceptual hash (same idea as rank.py's dhash_bits), packed into two 32-bit numbers.
function perceptualHash(src) {
  const small = new OffscreenCanvas(32, 32);
  const sctx = small.getContext("2d", { willReadFrequently: true });
  sctx.imageSmoothingQuality = "high";
  sctx.drawImage(src, 0, 0, 32, 32);
  const d = sctx.getImageData(0, 0, 32, 32).data;
  const g = new Float64Array(1024);
  for (let p = 0; p < 1024; p++) g[p] = 0.299 * d[p * 4] + 0.587 * d[p * 4 + 1] + 0.114 * d[p * 4 + 2];

  const R = [];
  for (let u = 0; u < 8; u++) {
    const r = new Float64Array(32);
    for (let y = 0; y < 32; y++) {
      let s = 0;
      for (let x = 0; x < 32; x++) s += g[y * 32 + x] * DCT_BASIS[u][x];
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
  const ac = Array.from(coeffs.slice(1)).sort((a, b) => a - b); // 63 values; skip the DC term
  const median = ac[31];
  let lo = 0, hi = 0;
  for (let i = 0; i < 64; i++) {
    if (coeffs[i] > median) {
      if (i < 32) lo |= 1 << i; else hi |= 1 << (i - 32);
    }
  }
  return [lo, hi];
}

// ---------- Models ----------
async function loadModels(files) {
  importScripts(ORT + "ort.wasm.min.js");
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = 1; // the workers already run in parallel
  const opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
  const yunet = await ort.InferenceSession.create(new Uint8Array(files.yunet), opts);
  const sface = await ort.InferenceSession.create(new Uint8Array(files.sface), opts);
  let eyes = null, eyesError = null;
  try {
    const mp = await import(MEDIAPIPE + "vision_bundle.mjs");
    const fileset = await mp.FilesetResolver.forVisionTasks(MEDIAPIPE + "wasm");
    eyes = await mp.FaceLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetBuffer: new Uint8Array(files.eyes) }, runningMode: "IMAGE", numFaces: 1,
      minFaceDetectionConfidence: 0.5,
    });
  } catch (err) {
    eyesError = String((err && err.message) || err);
  }
  models = { yunet, sface, eyes };
  return eyesError;
}

const canvas640 = new OffscreenCanvas(V.YUNET_SIZE, V.YUNET_SIZE);
const ctx640 = canvas640.getContext("2d", { willReadFrequently: true });
const canvas112 = new OffscreenCanvas(112, 112);
const ctx112 = canvas112.getContext("2d", { willReadFrequently: true });
ctx112.imageSmoothingQuality = "high";
const canvas256 = new OffscreenCanvas(256, 256);
const ctx256 = canvas256.getContext("2d", { willReadFrequently: true });
ctx256.imageSmoothingQuality = "high";

async function detect(src, sx, sy) {
  ctx640.fillStyle = "#000";
  ctx640.fillRect(0, 0, V.YUNET_SIZE, V.YUNET_SIZE);
  ctx640.drawImage(src, -sx, -sy);
  const t = new ort.Tensor("float32", V.toTensor(ctx640.getImageData(0, 0, V.YUNET_SIZE, V.YUNET_SIZE).data, V.YUNET_SIZE, false),
    [1, 3, V.YUNET_SIZE, V.YUNET_SIZE]);
  const out = await models.yunet.run({ [models.yunet.inputNames[0]]: t });
  const raw = {};
  for (const k of Object.keys(out)) raw[k] = out[k].data;
  return V.decodeYunet(raw, 0.6);
}

async function findFaces(big) {
  const all = [];
  const collect = (list, k) => list.forEach((f) => all.push({ x: f.x * k, y: f.y * k, w: f.w * k, h: f.h * k, score: f.score, pts: f.pts.map(([a, b]) => [a * k, b * k]) }));
  const small = scaled(big.canvas, V.YUNET_SIZE);
  collect(await detect(small.canvas, 0, 0), big.w / small.w);
  const mid = scaled(big.canvas, 2 * V.YUNET_SIZE);
  for (const t of V.tilesOf(mid.w, mid.h)) {
    const list = (await detect(mid.canvas, t.x, t.y)).filter((f) => !V.cutByTile(f, t, mid.w, mid.h));
    collect(list.map((f) => ({ ...f, x: f.x + t.x, y: f.y + t.y, pts: f.pts.map(([a, b]) => [a + t.x, b + t.y]) })), big.w / mid.w);
  }
  return V.mergeFaces(all).filter((f) => f.w >= MIN_FACE).sort((a, b) => b.w * b.h - a.w * a.h).slice(0, MAX_FACES);
}

async function readFace(big, f, eyesWanted) {
  const face = { x: f.x / big.w, y: f.y / big.h, w: f.w / big.w, h: f.h / big.h, px: f.w, score: f.score, blur: null, emb: null, eyes: null, crop: null };
  // Focus: the middle of the face only, so hair, veil and background do not count.
  const x0 = Math.max(0, Math.floor(f.x + 0.08 * f.w)), y0 = Math.max(0, Math.floor(f.y + 0.18 * f.h));
  const x1 = Math.min(big.w, Math.floor(f.x + 0.92 * f.w)), y1 = Math.min(big.h, Math.floor(f.y + 0.95 * f.h));
  if (x1 - x0 > 12 && y1 - y0 > 12) {
    const r = V.blurRadius(V.toGray(big.ctx.getImageData(x0, y0, x1 - x0, y1 - y0).data), x1 - x0, y1 - y0);
    if (r) face.blur = r.radius;
  }
  if (f.w >= MIN_PRINT && f.score >= 0.7) {
    ctx112.setTransform(1, 0, 0, 1, 0, 0);
    ctx112.clearRect(0, 0, 112, 112);
    ctx112.setTransform(...V.alignTransform(f.pts));
    ctx112.drawImage(big.canvas, 0, 0);
    const t = new ort.Tensor("float32", V.toTensor(ctx112.getImageData(0, 0, 112, 112).data, 112, true), [1, 3, 112, 112]);
    const out = await models.sface.run({ [models.sface.inputNames[0]]: t });
    face.emb = V.normalise(out[models.sface.outputNames[0]].data);
  }
  if (eyesWanted || face.emb) {
    const s = Math.max(f.w, f.h) * 1.7;
    ctx256.fillStyle = "#000";
    ctx256.fillRect(0, 0, 256, 256);
    ctx256.drawImage(big.canvas, f.x + f.w / 2 - s / 2, f.y + f.h / 2 - s / 2, s, s, 0, 0, 256, 256);
    if (eyesWanted && models.eyes) {
      const L = (models.eyes.detect(canvas256).faceLandmarks || [])[0];
      if (L) face.eyes = V.eyeOpenness(L);
    }
    if (face.emb) face.crop = await scaled(canvas256, 112).canvas.convertToBlob({ type: "image/jpeg", quality: 0.8 });
  }
  return face;
}

async function handle(file) {
  const bmp = await openImage(file);
  const big = scaled(bmp, FOCUS_SIDE);
  bmp.close();
  const work = scaled(big.canvas, MAX_SIDE);
  const stats = grayAndStats(work.ctx.getImageData(0, 0, work.w, work.h).data, work.w, work.h);
  const hash = perceptualHash(work.canvas);
  const thumb = await scaled(work.canvas, THUMB_SIDE).canvas.convertToBlob({ type: "image/jpeg", quality: 0.8 });
  const faces = [];
  if (models) {
    const found = await findFaces(big);
    const largest = found.length ? Math.max(...found.map((f) => f.w)) : 0;
    let eyeReads = 0;
    for (const f of found) {
      const eyesWanted = f.w >= 48 && f.w >= 0.5 * largest && eyeReads < 12;
      if (eyesWanted) eyeReads++;
      faces.push(await readFace(big, f, eyesWanted));
    }
  }
  // Without a face whose focus can be measured, use the sharpest parts of the whole picture.
  const largest = faces.reduce((m, f) => Math.max(m, f.px), 0);
  const needScene = !faces.some((f) => f.blur !== null && f.px >= 0.5 * largest);
  const sceneBlur = needScene
    ? V.sceneBlur((x, y, w, h) => V.toGray(big.ctx.getImageData(x, y, w, h).data), big.w, big.h) : null;
  return { sharpness: stats.sharpness, clipped: stats.clipped, hash, thumb, faces, sceneBlur, side: Math.max(big.w, big.h),
    facesDone: !!models, eyesDone: !!(models && models.eyes) };
}

onmessage = async (e) => {
  if (e.data.type === "init") {
    try {
      const eyesError = e.data.files ? await loadModels(e.data.files) : null;
      postMessage({ type: "ready", eyesError });
    } catch (err) {
      models = null;
      postMessage({ type: "ready", error: String((err && err.message) || err) });
    }
    return;
  }
  const { id, file } = e.data;
  try {
    postMessage({ id, ok: true, meta: await handle(file) });
  } catch (err) {
    postMessage({ id, ok: false, error: String((err && err.message) || err) });
  }
};
