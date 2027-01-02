/* Analisis foto di browser (versi 2).
   Model: OpenCLIP ViT-B-32 laion2b_s34b_b79k, model yang sama dengan skripsi, diubah ke ONNX (fp16, sekitar 180 MB).
   Foto -> embedding 512 angka -> kelompok terdekat dari 20 pusat kelompok skripsi (K-means) -> tema foto.
   Dipakai sebagai cadangan kalau server model tidak menjawab: di jalur ini foto tidak dikirim ke mana pun, semua dihitung di browser. */
(function (root) {
  "use strict";
  let session = null, loading = null;

  async function fetchWithProgress(url, onProgress) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(url + " " + r.status);
    const total = Number(r.headers.get("content-length")) || 0;
    if (!r.body || !total) return new Uint8Array(await r.arrayBuffer());
    const reader = r.body.getReader(), buf = new Uint8Array(total);
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf.set(value, got); got += value.length;
      onProgress && onProgress(got / total);
    }
    return buf;
  }

  /** muat model sekali saja (sekitar 180 MB, setelah itu tersimpan di cache browser) */
  function load(pm, onProgress) {
    if (session) return Promise.resolve(session);
    if (loading) return loading;
    if (!root.ort.env.wasm.wasmPaths) root.ort.env.wasm.wasmPaths = new URL("vendor/", document.baseURI).href;
    root.ort.env.wasm.numThreads = 1;
    // model dipecah jadi beberapa file (batas 100 MB per file di GitHub), lalu disambung lagi di sini
    const files = pm.encoder.files || [pm.encoder.file], done = files.map(() => 0);
    loading = Promise.all(files.map((f, i) => fetchWithProgress(f, (p) => {
      done[i] = p; onProgress && onProgress(done.reduce((a, b) => a + b, 0) / files.length);
    })))
      .then((parts) => {
        const all = new Uint8Array(parts.reduce((a, p) => a + p.length, 0));
        let o = 0; for (const p of parts) { all.set(p, o); o += p.length; }
        return root.ort.InferenceSession.create(all, { executionProviders: ["wasm"] });
      })
      .then((s) => (session = s))
      .catch((e) => { loading = null; throw e; });
    return loading;
  }

  /* Resize bicubic seperti PIL (dipakai preprocessing skripsi): dua tahap, mendatar lalu tegak,
     dibulatkan ke 0-255 di antara tahap. Supaya hasil di browser sama dengan di Python. */
  function cubic(x) {
    const a = -0.5; x = Math.abs(x);
    if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
    if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
    return 0;
  }
  function coeffs(inSize, outSize) {
    const scale = inSize / outSize, fs = Math.max(scale, 1), support = 2 * fs, out = [];
    for (let x = 0; x < outSize; x++) {
      const center = (x + 0.5) * scale;
      const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
      const xmax = Math.min(Math.trunc(center + support + 0.5), inSize);
      const w = []; let sum = 0;
      for (let xx = xmin; xx < xmax; xx++) { const v = cubic((xx - center + 0.5) / fs); w.push(v); sum += v; }
      out.push({ xmin, w: w.map((v) => (sum ? v / sum : 0)) });
    }
    return out;
  }
  const clip8 = (v) => (v < 0 ? 0 : v > 255 ? 255 : Math.round(v));
  function resizePIL(src, sw, sh, dw, dh) {          // src: RGBA Uint8ClampedArray
    const cx = coeffs(sw, dw), cy = coeffs(sh, dh);
    const mid = new Uint8Array(dw * sh * 3);
    for (let y = 0; y < sh; y++) for (let x = 0; x < dw; x++) {
      const { xmin, w } = cx[x]; let r = 0, g = 0, b = 0;
      for (let k = 0; k < w.length; k++) { const o = (y * sw + xmin + k) * 4; r += src[o] * w[k]; g += src[o + 1] * w[k]; b += src[o + 2] * w[k]; }
      const m = (y * dw + x) * 3; mid[m] = clip8(r); mid[m + 1] = clip8(g); mid[m + 2] = clip8(b);
    }
    const out = new Uint8Array(dw * dh * 3);
    for (let y = 0; y < dh; y++) {
      const { xmin, w } = cy[y];
      for (let x = 0; x < dw; x++) {
        let r = 0, g = 0, b = 0;
        for (let k = 0; k < w.length; k++) { const o = ((xmin + k) * dw + x) * 3; r += mid[o] * w[k]; g += mid[o + 1] * w[k]; b += mid[o + 2] * w[k]; }
        const m = (y * dw + x) * 3; out[m] = clip8(r); out[m + 1] = clip8(g); out[m + 2] = clip8(b);
      }
    }
    return out;
  }

  /** gambar -> tensor 1x3x224x224: sisi terpendek jadi 224 (bicubic), potong tengah, normalisasi seperti CLIP */
  async function toTensor(file, pm) {
    const S = pm.encoder.size;
    const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
    const sw = bmp.width, sh = bmp.height;
    const c0 = new OffscreenCanvas(sw, sh), x0 = c0.getContext("2d");
    x0.drawImage(bmp, 0, 0);
    const src = x0.getImageData(0, 0, sw, sh).data;
    const short = Math.min(sw, sh), long = Math.max(sw, sh), nl = Math.floor((S * long) / short);
    const dw = sw <= sh ? S : nl, dh = sw <= sh ? nl : S;
    const rs = resizePIL(src, sw, sh, dw, dh);
    const top = Math.floor((dh - S) / 2), left = Math.floor((dw - S) / 2);
    const n = S * S, out = new Float32Array(3 * n), { mean, std } = pm.encoder;
    const crop = new Uint8ClampedArray(n * 4);
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
      const i = y * S + x, o = ((y + top) * dw + (x + left)) * 3;
      for (let k = 0; k < 3; k++) { out[k * n + i] = (rs[o + k] / 255 - mean[k]) / std[k]; crop[i * 4 + k] = rs[o + k]; }
      crop[i * 4 + 3] = 255;
    }
    // thumbnail kecil untuk ditampilkan
    const c = new OffscreenCanvas(S, S); c.getContext("2d").putImageData(new ImageData(crop, S, S), 0, 0);
    const tc = new OffscreenCanvas(96, 96), tx = tc.getContext("2d");
    tx.imageSmoothingQuality = "high"; tx.drawImage(c, 0, 0, 96, 96);
    const thumb = URL.createObjectURL(await tc.convertToBlob({ type: "image/jpeg", quality: 0.8 }));
    bmp.close && bmp.close();
    return { tensor: new root.ort.Tensor("float32", out, [1, 3, S, S]), thumb };
  }

  function nearest(e, pm) {
    let best = -1, bd = Infinity;
    pm.centroids.forEach((c, j) => {
      let d = 0;
      for (let i = 0; i < c.length; i++) { const v = e[i] - c[i]; d += v * v; }
      if (d < bd) { bd = d; best = j; }
    });
    return { cluster: best, theme: pm.cluster_theme[best], dist: Math.sqrt(bd) };
  }

  /** satu foto -> {theme, cluster, thumb, embed} */
  async function classify(file, pm) {
    const s = await load(pm);
    const { tensor, thumb } = await toTensor(file, pm);
    const out = await s.run({ pixel_values: tensor });
    const e = out.embeds.data;
    return { ...nearest(e, pm), thumb, embed: Array.from(e) };
  }

  root.PhotoAI = { load, classify, nearest, toTensor };
})(typeof window !== "undefined" ? window : globalThis);
