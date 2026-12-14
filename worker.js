// KUMARSPHOTO Culling Studio: photo reading worker. Several of these run at once, so photos are read
// in parallel instead of one at a time. For each photo a worker returns the measurements (sharpness,
// exposure, duplicate hash), a small JPEG thumbnail for the grid, and, when the eye check is on, a
// 1200-pixel copy that the page passes to the face model. Photos never leave this computer.
importScripts("raw.js");

const MAX_SIDE = 1200;   // working size for measurements, same as rank.py
const THUMB_SIDE = 360;  // grid thumbnail size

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

onmessage = async (e) => {
  const { id, file, wantBitmap } = e.data;
  try {
    const bmp = await openImage(file);
    const work = scaled(bmp, MAX_SIDE);
    bmp.close();
    const stats = grayAndStats(work.ctx.getImageData(0, 0, work.w, work.h).data, work.w, work.h);
    const hash = perceptualHash(work.canvas);
    const thumbCanvas = scaled(work.canvas, THUMB_SIDE).canvas;
    const thumb = await thumbCanvas.convertToBlob({ type: "image/jpeg", quality: 0.8 });
    const bitmap = wantBitmap ? work.canvas.transferToImageBitmap() : null;
    postMessage({ id, ok: true, sharpness: stats.sharpness, clipped: stats.clipped, hash, thumb, bitmap },
      bitmap ? [bitmap] : []);
  } catch (err) {
    postMessage({ id, ok: false, error: String((err && err.message) || err) });
  }
};
