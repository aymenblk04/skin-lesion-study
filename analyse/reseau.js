// Le petit réseau entraîné, recalculé ici sans bibliothèque.
// Quatre blocs : convolution 3 × 3, ReLU, max pooling (sauf au dernier). Puis moyenne et somme pondérée.
// La normalisation (BatchNorm) est déjà comptée dans les poids.
const octets = b => Uint8Array.from(atob(b), c => c.charCodeAt(0));
function demi(o) {            // nombres écrits sur 16 bits
  const v = new DataView(o.buffer), r = new Float32Array(o.length / 2);
  for (let i = 0; i < r.length; i++) {
    const h = v.getUint16(2 * i, true), e = h >> 10 & 31, m = h & 1023;
    r[i] = (h >> 15 ? -1 : 1) * (e ? 2 ** (e - 15) * (1 + m / 1024) : 2 ** -14 * m / 1024);
  }
  return r;
}
const CANAUX = [3, 16, 32, 64, 128];
const Reseau = (() => {
  const P = demi(octets(DON.poids)), blocs = [];
  let k = 0;
  const prend = n => P.subarray(k, k += n);
  for (let b = 0; b < 4; b++) blocs.push([prend(CANAUX[b + 1] * CANAUX[b] * 9), prend(CANAUX[b + 1])]);
  const w = prend(128), biais = prend(1)[0];
  function bloc(x, n, a, c, [W, B], pool) {   // x : a cartes de n × n ; rend c cartes
    const m = n + 2, pad = new Float32Array(a * m * m), y = new Float32Array(c * n * n);
    for (let i = 0; i < a; i++) for (let r = 0; r < n; r++) pad.set(x.subarray((i * n + r) * n, (i * n + r + 1) * n), (i * m + r + 1) * m + 1);
    for (let o = 0; o < c; o++) {
      const s = o * n * n;
      for (let i = 0; i < a; i++) {
        const q = (o * a + i) * 9, [p0, p1, p2, p3, p4, p5, p6, p7, p8] = W.subarray(q, q + 9);
        for (let r = 0; r < n; r++) {
          let u = (i * m + r) * m, d = s + r * n;
          for (let t = 0; t < n; t++, u++, d++)
            y[d] += p0 * pad[u] + p1 * pad[u + 1] + p2 * pad[u + 2] + p3 * pad[u + m] + p4 * pad[u + m + 1] + p5 * pad[u + m + 2] + p6 * pad[u + 2 * m] + p7 * pad[u + 2 * m + 1] + p8 * pad[u + 2 * m + 2];
        }
      }
      for (let d = s; d < s + n * n; d++) y[d] = Math.max(0, y[d] + B[o]);
    }
    if (!pool) return y;
    const h = n / 2, z = new Float32Array(c * h * h);
    for (let o = 0; o < c; o++) for (let r = 0; r < h; r++) for (let t = 0; t < h; t++) {
      const u = (o * n + 2 * r) * n + 2 * t;
      z[(o * h + r) * h + t] = Math.max(y[u], y[u + 1], y[u + n], y[u + n + 1]);
    }
    return z;
  }
  return photo => {             // photo : 3 × 64 × 64, de 0 à 1
    const cartes = [];
    let x = photo, n = 64;
    for (let b = 0; b < 4; b++) { x = bloc(x, n, CANAUX[b], CANAUX[b + 1], blocs[b], b < 3); if (b < 3) n /= 2; cartes.push(x) }
    // Le score est une moyenne sur 64 cases : chaque case y contribue pour une part exacte.
    const part = new Float32Array(64);
    for (let o = 0; o < 128; o++) for (let i = 0; i < 64; i++) part[i] += w[o] * x[o * 64 + i] / 64;
    return { cartes, part, biais, score: part.reduce((s, v) => s + v, biais) };
  };
})();
const PHOTOS = DON.photos.map(p => {
  const o = octets(p.px), x = new Float32Array(12288);
  for (let i = 0; i < 4096; i++) for (let c = 0; c < 3; c++) x[c * 4096 + i] = o[3 * i + c] / 255;
  return x;
});
// Les changements que le visiteur peut faire à la photo, dans cet ordre : gris, lumière, flou, zone cachée.
function modifie(x, { gris, lum, flou, cache }) {
  let y = x.slice();
  if (gris) for (let i = 0; i < 4096; i++) y[i] = y[i + 4096] = y[i + 8192] = (x[i] + x[i + 4096] + x[i + 8192]) / 3;
  if (lum !== 1) for (let i = 0; i < y.length; i++) y[i] *= lum;
  if (flou) {
    const z = new Float32Array(y.length), b = v => Math.min(63, Math.max(0, v)), n = (2 * flou + 1) ** 2;
    for (let c = 0; c < 3; c++) for (let r = 0; r < 64; r++) for (let t = 0; t < 64; t++) {
      let s = 0;
      for (let i = -flou; i <= flou; i++) for (let j = -flou; j <= flou; j++) s += y[(c * 64 + b(r + i)) * 64 + b(t + j)];
      z[(c * 64 + r) * 64 + t] = s / n;
    }
    y = z;
  }
  if (cache) for (let c = 0; c < 3; c++) {
    const m = y.subarray(c * 4096, (c + 1) * 4096).reduce((s, v) => s + v, 0) / 4096;
    for (let r = Math.max(0, cache[1] - 9); r < Math.min(64, cache[1] + 9); r++) for (let t = Math.max(0, cache[0] - 9); t < Math.min(64, cache[0] + 9); t++) y[(c * 64 + r) * 64 + t] = m;
  }
  return y;
}
