// KUMARSPHOTO Culling Studio: RAW file helpers, shared by the page (app.js) and the photo workers (worker.js).
// RAW files are analysed through the JPEG preview each one contains, the same method as rank.py.
(function (scope) {
  // RAW formats whose preview can be read (TIFF-based). Only Adobe DNG has been tested.
  const RAW_EXT = /\.(dng|cr2|nef|nrw|arw|srf|sr2|pef|srw|erf|3fr|iiq)$/i;
  // Every common RAW extension, used to find RAW files that match shortlisted JPEGs by name.
  const ANY_RAW_EXT = /\.(dng|cr2|cr3|crw|nef|nrw|arw|srf|sr2|pef|srw|erf|3fr|iiq|raf|orf|rw2|mrw|x3f|dcr|kdc|rwl|raw)$/i;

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

    // Type of a JPEG block: the frame marker found by walking its segments (0xC0-0xC2 are normal photos;
    // 0xC3 is lossless JPEG, which Canon CR2 and some DNGs use for the raw sensor data), or -1.
    const frameType = (start, end) => {
      let i = start + 2;
      while (i + 4 <= end) {
        if (bytes[i] !== 0xff) return -1;
        const m = bytes[i + 1];
        if (m === 0xff) { i += 1; continue; }
        if (m === 0x01 || (m >= 0xd0 && m <= 0xd8)) { i += 2; continue; }
        if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc) return m;
        if (m === 0xda || m === 0xd9) return -1; // image data before any frame header
        i += 2 + ((bytes[i + 2] << 8) | bytes[i + 3]);
      }
      return -1;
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
        if (bytes[start] !== 0xff || bytes[start + 1] !== 0xd8) return;
        const type = frameType(start, start + length);
        if (type < 0xc0 || type > 0xc2) return; // skip raw sensor data and anything a browser cannot show
        found.push({ width, blob: new Blob([bytes.subarray(start, start + length)], { type: "image/jpeg" }) });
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

  // File name without its extension, lower case: "DSC01234.JPG" -> "dsc01234". Used to match JPEGs to RAW files.
  const stemOf = (name) => name.replace(/\.[^.]+$/, "").toLowerCase();

  // Pair shortlisted photos with RAW files of the same name. rawByStem maps stemOf(raw name) to any value.
  // Returns { matched: [{ row, raw }], missing: [row] }, in the order of rows.
  function matchRaw(rows, rawByStem) {
    const matched = [];
    const missing = [];
    for (const row of rows) {
      const raw = rawByStem.get(stemOf(row.file));
      if (raw) matched.push({ row, raw }); else missing.push(row);
    }
    return { matched, missing };
  }

  scope.KumarsRaw = { RAW_EXT, ANY_RAW_EXT, rawPreviews, stemOf, matchRaw };
})(typeof self !== "undefined" ? self : globalThis);
