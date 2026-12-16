// KUMARSPHOTO Culling Studio: face and focus measurements, used by the reading workers (worker.js).
// Pure functions: no page or network access, so they can be tested outside the browser.
(() => {
  const YUNET_SIZE = 640;
  const REF = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];

  // ---------- Focus ----------
  function gaussKernel(sigma) {
    const r = Math.max(1, Math.round(sigma * 4));
    const k = new Float32Array(2 * r + 1);
    let s = 0;
    for (let i = -r; i <= r; i++) { k[i + r] = Math.exp(-(i * i) / (2 * sigma * sigma)); s += k[i + r]; }
    for (let i = 0; i < k.length; i++) k[i] /= s;
    return k;
  }
  function blur(src, w, h, sigma) {
    const k = gaussKernel(sigma), r = (k.length - 1) / 2;
    const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let s = 0;
        for (let i = -r; i <= r; i++) s += k[i + r] * src[y * w + Math.min(w - 1, Math.max(0, x + i))];
        tmp[y * w + x] = s;
      }
    }
    for (let y = 0; y < h; y++) {
      for (let i = -r; i <= r; i++) {
        const row = Math.min(h - 1, Math.max(0, y + i)) * w, c = k[i + r], o = y * w;
        for (let x = 0; x < w; x++) out[o + x] += c * tmp[row + x];
      }
    }
    return out;
  }
  const quantile = (sorted, q) => sorted[Math.min(sorted.length - 1, Math.max(0, Math.round(q * (sorted.length - 1))))];

  // Blur radius in pixels, measured at the strongest edges by blurring once more and comparing: a sharp
  // edge loses much of its gradient, a soft edge hardly changes. Unlike "variance of the Laplacian" this
  // is not fooled by noise or by how much detail the scene has. Four directions are measured and the
  // worst one counts, because motion blur only softens edges in one direction. null = too little detail.
  function blurRadius(gray, w, h) {
    if (w < 12 || h < 12) return null;
    const g = blur(gray, w, h, 1.3), r = blur(g, w, h, 1.0);
    const n = (w - 2) * (h - 2);
    const gx = new Float32Array(n), gy = new Float32Array(n), rx = new Float32Array(n), ry = new Float32Array(n);
    const sob = (a, i, ox, oy) => {
      const tl = a[i - w - 1], t = a[i - w], tr = a[i - w + 1], l = a[i - 1], rr = a[i + 1], bl = a[i + w - 1], b = a[i + w], br = a[i + w + 1];
      ox.v = tr + 2 * rr + br - tl - 2 * l - bl;
      oy.v = bl + 2 * b + br - tl - 2 * t - tr;
    };
    const ox = { v: 0 }, oy = { v: 0 };
    for (let y = 1, p = 0; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++, p++) {
        sob(g, y * w + x, ox, oy); gx[p] = ox.v; gy[p] = oy.v;
        sob(r, y * w + x, ox, oy); rx[p] = ox.v; ry[p] = oy.v;
      }
    }
    let worst = null, measured = 0;
    for (const [dx, dy] of [[1, 0], [0, 1], [Math.SQRT1_2, Math.SQRT1_2], [Math.SQRT1_2, -Math.SQRT1_2]]) {
      const idx = [], mag = [];
      for (let p = 0; p < n; p++) {
        const a = Math.abs(gx[p] * dx + gy[p] * dy);
        if (a > 0.92 * Math.hypot(gx[p], gy[p])) { idx.push(p); mag.push(a); }
      }
      if (idx.length < 40) continue;
      const th = Math.max(12, quantile(Float32Array.from(mag).sort(), 0.88));
      const s = [];
      for (let j = 0; j < idx.length; j++) {
        if (mag[j] < th) continue;
        const b = Math.abs(rx[idx[j]] * dx + ry[idx[j]] * dy);
        const R = Math.max(1.0005, mag[j] / (b + 1e-6));
        s.push(1 / Math.sqrt(R * R - 1));
      }
      if (s.length < 12) continue;
      measured++;
      const v = quantile(Float32Array.from(s).sort(), 0.3);
      if (worst === null || v > worst) worst = v;
    }
    return worst === null ? null : { radius: worst, directions: measured };
  }

  function toGray(d) {
    const g = new Float32Array(d.length / 4);
    for (let i = 0, p = 0; i < g.length; i++, p += 4) g[i] = 0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2];
    return g;
  }

  // For photos without a usable face: the blur radius of the sharpest parts of the picture.
  function sceneBlur(getGray, W, H) {
    const s = [];
    for (let a = 0; a < 5; a++) {
      for (let b = 0; b < 6; b++) {
        const x = Math.floor((b * W) / 6), y = Math.floor((a * H) / 5);
        const w = Math.floor(((b + 1) * W) / 6) - x, h = Math.floor(((a + 1) * H) / 5) - y;
        const g = getGray(x, y, w, h);
        let m = 0, v = 0;
        for (const t of g) m += t;
        m /= g.length;
        for (const t of g) v += (t - m) * (t - m);
        if (Math.sqrt(v / g.length) < 8) continue;
        const r = blurRadius(g, w, h);
        if (r && r.directions >= 2) s.push(r.radius);
      }
    }
    return s.length >= 3 ? quantile(s.sort((p, q) => p - q), 0.15) : null;
  }

  // ---------- Faces (YuNet) ----------
  // Turn the model's raw outputs into boxes {x, y, w, h, pts, score} in the 640 x 640 input's pixels.
  function decodeYunet(out, minScore) {
    const faces = [];
    for (const st of [8, 16, 32]) {
      const n = YUNET_SIZE / st;
      const cls = out[`cls_${st}`], obj = out[`obj_${st}`], box = out[`bbox_${st}`], kps = out[`kps_${st}`];
      for (let i = 0; i < n * n; i++) {
        const score = Math.sqrt(Math.min(1, Math.max(0, cls[i])) * Math.min(1, Math.max(0, obj[i])));
        if (score < minScore) continue;
        const c = i % n, r = Math.floor(i / n);
        const w = Math.exp(box[i * 4 + 2]) * st, h = Math.exp(box[i * 4 + 3]) * st;
        const pts = [];
        for (let k = 0; k < 5; k++) pts.push([(kps[i * 10 + 2 * k] + c) * st, (kps[i * 10 + 2 * k + 1] + r) * st]);
        faces.push({ x: (c + box[i * 4]) * st - w / 2, y: (r + box[i * 4 + 1]) * st - h / 2, w, h, pts, score });
      }
    }
    return faces;
  }
  // Keep the best box of each face.
  function mergeFaces(list) {
    const keep = [];
    for (const f of [...list].sort((a, b) => b.score - a.score)) {
      const hit = keep.some((s) => {
        const ix = Math.min(f.x + f.w, s.x + s.w) - Math.max(f.x, s.x), iy = Math.min(f.y + f.h, s.y + s.h) - Math.max(f.y, s.y);
        return ix > 0 && iy > 0 && ix * iy > 0.4 * Math.min(f.w * f.h, s.w * s.h);
      });
      if (!hit) keep.push(f);
    }
    return keep;
  }
  // Where to look: the whole photo at 640 px, then overlapping 640 px tiles of a 1280 px copy for small faces.
  function tilesOf(w, h) {
    const at = (n) => [...new Set([0, Math.max(0, Math.floor((n - YUNET_SIZE) / 2)), Math.max(0, n - YUNET_SIZE)])];
    return at(h).flatMap((y) => at(w).map((x) => ({ x, y })));
  }
  const cutByTile = (f, t, w, h) => (f.x < 4 && t.x > 0) || (f.y < 4 && t.y > 0) ||
    (f.x + f.w > YUNET_SIZE - 4 && t.x + YUNET_SIZE < w) || (f.y + f.h > YUNET_SIZE - 4 && t.y + YUNET_SIZE < h);

  // Rotation + scale + shift that puts the five face points on the positions SFace was trained with.
  // Returns canvas setTransform values [a, b, c, d, e, f] for a 112 x 112 canvas.
  function alignTransform(pts) {
    let mx = 0, my = 0, ux = 0, uy = 0;
    for (let i = 0; i < 5; i++) { mx += pts[i][0] / 5; my += pts[i][1] / 5; ux += REF[i][0] / 5; uy += REF[i][1] / 5; }
    let a = 0, b = 0, d = 0;
    for (let i = 0; i < 5; i++) {
      const x = pts[i][0] - mx, y = pts[i][1] - my, u = REF[i][0] - ux, v = REF[i][1] - uy;
      a += x * u + y * v; b += x * v - y * u; d += x * x + y * y;
    }
    a /= d; b /= d;
    return [a, b, -b, a, ux - a * mx + b * my, uy - b * mx - a * my];
  }

  // RGBA pixels to a 1 x 3 x size x size float tensor, in BGR (YuNet) or RGB (SFace) order.
  function toTensor(d, size, rgb) {
    const n = size * size, t = new Float32Array(3 * n);
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      t[i] = d[p + (rgb ? 0 : 2)]; t[n + i] = d[p + 1]; t[2 * n + i] = d[p + (rgb ? 2 : 0)];
    }
    return t;
  }
  function normalise(v) {
    let s = 0;
    for (const x of v) s += x * x;
    s = Math.sqrt(s) || 1;
    return Float32Array.from(v, (x) => x / s);
  }
  // How open each eye is (lid gap / eye width), from face landmarks on a square crop.
  function eyeOpenness(L) {
    const e = ([u, l, o, i]) => Math.hypot(L[u].x - L[l].x, L[u].y - L[l].y) / (Math.hypot(L[o].x - L[i].x, L[o].y - L[i].y) + 1e-9);
    return [e([159, 145, 33, 133]), e([386, 374, 263, 362])];
  }

  self.KumarsVision = { YUNET_SIZE, blurRadius, sceneBlur, toGray, decodeYunet, mergeFaces, tilesOf, cutByTile,
    alignTransform, toTensor, normalise, eyeOpenness };
})();
