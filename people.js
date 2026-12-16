// KUMARSPHOTO Culling Studio: who is who, and which photos tell the whole event.
// 1. groupPeople: the same face in many photos becomes one person.
// 2. guessRoles: suggests the couple and close family from who appears most, how large, and with whom.
// 3. chooseShortlist: picks photos one by one, always the one that adds the most: a person not covered
//    yet, a group not covered yet, the couple and family, then quality.
// Pure functions: no page or network access, so they can be tested outside the browser.
(() => {
  const DIM = 128;
  const SAME = 0.45;        // a face joins a person above this similarity
  const SAME_GROUPS = 0.5;  // two persons are merged above this similarity
  const DIFFERENT = 0.25;   // below this, two faces are clearly different people
  const dot = (a, ao, b, bo) => { let s = 0; for (let k = 0; k < DIM; k++) s += a[ao + k] * b[bo + k]; return s; };

  // faces: [{photo, emb, good, quality}]. Returns a person number per face (-1 = unclear).
  // links: pairs of face prints the photographer said are the same person.
  function groupPeople(faces, links = []) {
    const n = faces.length, who = new Int32Array(n).fill(-1);
    let P = []; // {sum, unit, faces, photos}
    const unit = (p) => { const s = Math.sqrt(dot(p.sum, 0, p.sum, 0)) || 1; for (let k = 0; k < DIM; k++) p.unit[k] = p.sum[k] / s; };
    const add = (p, i) => { for (let k = 0; k < DIM; k++) p.sum[k] += faces[i].emb[k]; p.faces.push(i); p.photos.add(faces[i].photo); unit(p); };
    const best = (i, min) => {
      let b = null, bs = min;
      for (const p of P) {
        const s = dot(p.unit, 0, faces[i].emb, 0);
        if (s > bs && !p.photos.has(faces[i].photo)) { bs = s; b = p; } // one person is in a photo only once
      }
      return b;
    };
    const order = [...faces.keys()].filter((i) => faces[i].good).sort((a, b) => faces[b].quality - faces[a].quality);
    for (const i of order) {
      let p = best(i, SAME);
      if (!p) { p = { sum: new Float32Array(DIM), unit: new Float32Array(DIM), faces: [], photos: new Set() }; P.push(p); }
      add(p, i);
    }
    const join = (a, b) => {
      for (let k = 0; k < DIM; k++) a.sum[k] += b.sum[k];
      a.faces.push(...b.faces); b.photos.forEach((x) => a.photos.add(x)); unit(a); b.gone = true;
    };
    for (let pass = 0; pass < 6; pass++) {
      const pairs = [];
      for (let a = 0; a < P.length; a++) for (let b = a + 1; b < P.length; b++) {
        const s = dot(P[a].unit, 0, P[b].unit, 0);
        if (s > SAME_GROUPS) pairs.push([s, P[a], P[b]]);
      }
      let merged = false;
      const touched = new Set();
      for (const [, a, b] of pairs.sort((x, y) => y[0] - x[0])) {
        if (touched.has(a) || touched.has(b) || [...b.photos].some((x) => a.photos.has(x))) continue;
        join(a, b); touched.add(a); touched.add(b); merged = true;
      }
      P = P.filter((p) => !p.gone);
      if (!merged) break;
    }
    // The photographer's own "same person" choices win over everything above.
    for (const [x, y] of links) {
      const a = nearest(P, x), b = nearest(P, y);
      if (a && b && a !== b) { join(a, b); P = P.filter((p) => !p.gone); }
    }
    P.sort((a, b) => b.photos.size - a.photos.size);
    P.forEach((p, id) => p.faces.forEach((i) => { who[i] = id; }));
    // Small or soft faces never start a person, but may belong to a known one.
    for (let i = 0; i < n; i++) {
      if (who[i] >= 0 || faces[i].good) continue;
      const p = best(i, SAME_GROUPS);
      if (p) { who[i] = P.indexOf(p); p.photos.add(faces[i].photo); }
    }
    return { who, people: P.map((p) => ({ unit: p.unit })) };
  }
  function nearest(P, emb, min = SAME_GROUPS) {
    let b = null, bs = min;
    for (const p of P) { const s = dot(p.unit, 0, emb, 0); if (s > bs) { bs = s; b = p; } }
    return b;
  }

  // Two photos show clearly different people: a clear face in one has no similar face in the other.
  function differentPeople(a, b) {
    if (!a.length || !b.length) return false;
    const alone = (xs, ys) => xs.some((x) => ys.every((y) => dot(x, 0, y, 0) < DIFFERENT));
    return alone(a, b) || alone(b, a);
  }

  // photos: [{people: [{id, size}], weight}] where size is the face size compared with the largest face in
  // the photo, and weight shrinks for bursts. fixed: Map id -> role chosen by the photographer.
  function guessRoles(photos, count, fixed = new Map()) {
    const role = new Array(count).fill("guest");
    const imp = new Float64Array(count), seen = new Float64Array(count);
    const together = new Map();
    const key = (a, b) => (a < b ? a * count + b : b * count + a);
    for (const ph of photos) {
      const ps = ph.people, small = ps.length <= 6 ? 1 : 0.4;
      for (const p of ps) { imp[p.id] += ph.weight * p.size * small; seen[p.id] += ph.weight; }
      for (let i = 0; i < ps.length; i++) for (let j = i + 1; j < ps.length; j++) {
        const k = key(ps[i].id, ps[j].id);
        together.set(k, (together.get(k) || 0) + ph.weight * small);
      }
    }
    const tog = (a, b) => together.get(key(a, b)) || 0;
    const free = [...imp.keys()].filter((i) => !fixed.has(i)).sort((a, b) => imp[b] - imp[a]).slice(0, 12);
    let couple = [...fixed].filter(([, r]) => r === "couple").map(([i]) => i);
    if (couple.length === 0) {
      let bs = 0, bp = null;
      for (let i = 0; i < free.length; i++) for (let j = i + 1; j < free.length; j++) {
        const a = free[i], b = free[j], t = tog(a, b);
        if (t < 2 || Math.min(seen[a], seen[b]) < 3) continue;
        const s = (imp[a] + imp[b]) * (0.5 + t / Math.min(seen[a], seen[b]));
        if (s > bs) { bs = s; bp = [a, b]; }
      }
      couple = bp || [];
    } else if (couple.length === 1) {
      const mate = free.filter((i) => tog(i, couple[0]) >= 2)
        .sort((a, b) => (tog(b, couple[0]) * 2 + imp[b]) - (tog(a, couple[0]) * 2 + imp[a]))[0];
      if (mate !== undefined) couple.push(mate);
    }
    couple.forEach((i) => { role[i] = "couple"; });
    if (couple.length) {
      const close = [...imp.keys()].filter((i) => role[i] !== "couple" && !fixed.has(i))
        .map((i) => [i, couple.reduce((s, c) => s + tog(i, c), 0)]).filter(([, s]) => s >= 2).sort((a, b) => b[1] - a[1]);
      const limit = Math.max(4, Math.min(14, Math.round(count / 8)));
      close.slice(0, limit).forEach(([i, s]) => { if (s >= 0.25 * close[0][1]) role[i] = "family"; });
    }
    fixed.forEach((r, i) => { if (i < count) role[i] = r; });
    return role;
  }

  const overlap = (a, b) => { let n = 0; a.forEach((x) => { if (b.has(x)) n++; }); return n / (a.size + b.size - n || 1); };

  // cands: [{score, people: [{id, ok}], faces}] (ok = this person is sharp with open eyes here).
  // Returns [{i, why}] in the order chosen, at most `top` photos.
  function chooseShortlist(cands, role, top) {
    const count = new Float64Array(role.length);
    const groups = [], picked = [], left = new Set(cands.keys());
    const sets = cands.map((c) => new Set(c.people.filter((p) => role[p.id] !== "hide").map((p) => p.id)));
    const novelty = cands.map(() => 1); // 1 = this set of people is not in the shortlist yet
    let scenes = 0;
    while (picked.length < top && left.size) {
      let bi = -1, bg = -1, bw = null;
      for (const i of left) {
        const c = cands[i];
        let fresh = 0, again = 0, n = 0, first = null;
        for (const p of c.people) {
          const r = role[p.id], k = count[p.id];
          if (r === "hide") continue;
          const full = r === "couple" ? Math.pow(0.95, k) : r === "family" ? 0.8 * Math.pow(0.8, k) : k < 1 ? 0.9 : 0.25 * Math.pow(0.4, k - 1);
          const g = p.ok ? full : full * 0.25;
          if (k < 1) { fresh += g; if (p.ok && (!first || r !== "guest")) first = r; } else { again += g; n++; }
        }
        const group = sets[i].size >= 3 ? 0.7 * novelty[i] : 0;
        const scene = c.faces === 0 ? 0.45 * Math.pow(0.97, scenes) : 0; // venue, decor, details
        const gain = (fresh + (n ? again / n : 0) + group + scene + 0.5 * c.score) * (0.35 + 0.65 * c.score);
        if (gain > bg) { bg = gain; bi = i; bw = { first, group: group > 0.2, n: sets[i].size }; }
      }
      left.delete(bi);
      const c = cands[bi];
      c.people.forEach((p) => { count[p.id] += p.ok ? 1 : 0.25; });
      if (c.faces === 0) scenes++;
      if (sets[bi].size >= 3) {
        groups.push(sets[bi]);
        for (const i of left) {
          if (sets[i].size < 3) continue;
          const o = overlap(sets[i], sets[bi]);
          novelty[i] = Math.min(novelty[i], o >= 0.7 ? 0 : 1 - o);
        }
      }
      picked.push({ i: bi, why: bw });
    }
    return picked;
  }

  self.KumarsPeople = { groupPeople, guessRoles, chooseShortlist, differentPeople, nearest };
})();
