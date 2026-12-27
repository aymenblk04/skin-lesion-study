{
const $ = i => document.getElementById(i), EM = '#ff9d5c', IC = '#86b6ff', IN = '#f3f1ea', GR = '#8d93ad', LI = '#3b4263';
const fr = (x, d = 2) => x.toFixed(d).replace('-', '−').replace('.', ','), pc = x => Math.round(100 * x) + '\u00a0%';
const calme = matchMedia('(prefers-reduced-motion:reduce)').matches;
const NOMS = ['Carcinome basocellulaire', 'Mélanome', 'Carcinome basocellulaire', 'Mélanome', 'Lésion bénigne', 'Lésion bénigne', 'Lésion bénigne', 'Lésion bénigne'];
const Y = DON.y, S = DON.s, SEUIL = DON.seuil, NM = Y.filter(v => v).length, NB = Y.length - NM;
const ORIG = { gris: 0, lum: 1, flou: 0, cache: null };
const etat = { photo: 0, ...ORIG };
let photo, R;

/* La scène : des points placés dans l'espace, dont la taille suit les calculs du réseau */
const scene = $('scene'), g = scene.getContext('2d');
// Pour chaque bloc, on montre les filtres dont la réponse varie le plus sur les huit photos.
const PLANS = [[32, 2], [16, 3], [8, 4], [8, 4]];
const toutes = PHOTOS.map(p => Reseau(p).cartes);
const FILTRES = PLANS.map(([n, m], b) => {
  const nc = CANAUX[b + 1], v = [];
  for (let k = 0; k < nc; k++) {
    let s = 0, q = 0, mx = 0, t = 0;
    for (const c of toutes) for (let i = k * n * n; i < (k + 1) * n * n; i++) { const a = c[b][i]; s += a; q += a * a; t++; if (a > mx) mx = a }
    v.push({ k, var: q / t - (s / t) ** 2, max: mx || 1 });
  }
  return v.sort((a, b) => b.var - a.var).slice(0, m * m);
});
const X = [-1.55, -.72, -.05, .55, 1.08, 1.6], ETIQ = ['Photo', 'Bloc 1', 'Bloc 2', 'Bloc 3', 'Bloc 4', '64 parts'];
let pts = [], depart = -1e9, yaw = .82, tilt = .2, vise = null, W = 0, H = 0;
function construit() {
  pts = [];
  for (let r = 0; r < 64; r++) for (let t = 0; t < 64; t++) {
    const i = r * 64 + t, c = [0, 4096, 8192].map(d => Math.round(255 * Math.min(1, photo[i + d])));
    pts.push([X[0], (r / 63 - .5) * 1.25, (t / 63 - .5) * 1.25, .0125, `rgb(${c})`, 1, 0]);
  }
  PLANS.forEach(([n, m], b) => {
    const cote = 1.05 - b * .06, pas = cote / m, u = pas * .86 / n;
    FILTRES[b].forEach(({ k, max }, q) => {
      for (let i = 0; i < n * n; i++) {
        const a = Math.min(1, R.cartes[b][k * n * n + i] / max);
        if (a > .04) pts.push([X[b + 1], (Math.floor(q / m) + .5) * pas - cote / 2 + (Math.floor(i / n) - n / 2 + .5) * u, (q % m + .5) * pas - cote / 2 + (i % n - n / 2 + .5) * u, u * .62 * Math.sqrt(a), IN, .22 + .78 * a, b + 1]);
      }
    });
  });
  R.part.forEach((p, i) => pts.push([X[5], (Math.floor(i / 8) - 3.5) * .115, (i % 8 - 3.5) * .115, .005 + .042 * Math.min(1, Math.sqrt(Math.abs(p) / .12)), p > 0 ? EM : IC, 1, 5]));
}
function dessine(now) {
  const t = calme ? 9 : (now - depart) / 1000, a = yaw + (calme || vise ? 0 : Math.sin(now / 4000) * .07), c = Math.cos(a), s = Math.sin(a), ct = Math.cos(tilt), st = Math.sin(tilt);
  const etroit = W < 700, e = Math.min(W / 3.3, H / (etroit ? 1.7 : 1.9)), cx = W * .49, cy = H * (etroit ? .6 : .56);
  const proj = (x, y, z) => { const X1 = x * c + z * s, Z1 = z * c - x * s, Y1 = y * ct - Z1 * st, d = 9 / (9 + Z1 * ct + y * st); return [cx + X1 * d * e, cy + Y1 * d * e, d * e] };
  g.clearRect(0, 0, W, H);
  // Quelques fils entre les étages, pour suivre le trajet du calcul
  g.lineWidth = 1; g.strokeStyle = LI;
  for (let k = 0; k < 5; k++) for (const [y, z] of [[-1, -1], [-1, 1], [1, -1], [1, 1]]) {
    const h = q => q === 0 ? .64 : q === 5 ? .44 : .56 - q * .03, A = proj(X[k], y * h(k), z * h(k)), B = proj(X[k + 1], y * h(k + 1), z * h(k + 1));
    g.globalAlpha = .55; g.beginPath(); g.moveTo(A[0], A[1]); g.lineTo(B[0], B[1]); g.stroke();
  }
  for (const [x, y, z, r, col, o, b] of pts) {
    const v = b ? Math.min(1, Math.max(0, (t - b * .16) * 4)) : 1; if (!v) continue;
    const [px, py, k] = proj(x, y, z), q = r * k * (1 + (1 - v) * .8);
    g.globalAlpha = o * v; g.fillStyle = col;
    if (q < 1.6) g.fillRect(px - q, py - q, 2 * q, 2 * q); else { g.beginPath(); g.arc(px, py, q, 0, 6.3); g.fill() }
  }
  g.globalAlpha = 1; g.font = (etroit ? 12 : 14) + 'px Geist,sans-serif'; g.textAlign = 'center'; g.fillStyle = '#b0b4c8';
  ETIQ.forEach((n, i) => { const [px, py] = proj(X[i], i ? .72 : .78, 0); g.fillText(etroit && i > 0 && i < 5 ? i : n, px, py) });
}
let visible = true, raf = 0;
const boucle = now => { raf = 0; dessine(now); if (visible && !calme) raf = requestAnimationFrame(boucle) };
const reveille = () => { if (!raf) raf = requestAnimationFrame(boucle) };
new IntersectionObserver(e => { visible = e[0].isIntersecting; if (visible) reveille() }).observe(scene);
scene.addEventListener('pointerdown', e => { vise = [e.clientX, e.clientY, yaw, tilt]; scene.setPointerCapture(e.pointerId) });
scene.addEventListener('pointermove', e => { if (!vise) return; yaw = Math.min(1.45, Math.max(.1, vise[2] + (e.clientX - vise[0]) * .006)); if (e.pointerType === 'mouse') tilt = Math.min(.8, Math.max(-.4, vise[3] + (e.clientY - vise[1]) * .005)); reveille() });
for (const n of ['pointerup', 'pointercancel']) scene.addEventListener(n, () => vise = null);

/* La photo et les 64 parts du score */
const tampon = document.createElement('canvas'); tampon.width = tampon.height = 64;
function pixels(x, cible) {
  const im = new ImageData(64, 64);
  for (let i = 0; i < 4096; i++) { for (let c = 0; c < 3; c++) im.data[4 * i + c] = 255 * Math.min(1, x[i + c * 4096]); im.data[4 * i + 3] = 255 }
  cible.getContext('2d').putImageData(im, 0, 0);
}
function carte() {
  pixels(photo, tampon);
  const k = $('carte'), q = k.getContext('2d'); q.globalAlpha = 1; q.drawImage(tampon, 0, 0, 256, 256);
  q.fillStyle = '#04050c'; q.globalAlpha = .45; q.fillRect(0, 0, 256, 256);
  R.part.forEach((p, i) => { q.globalAlpha = .95; q.fillStyle = p > 0 ? EM : IC; q.beginPath(); q.arc(i % 8 * 32 + 16, (i >> 3) * 32 + 16, 1.5 + 13 * Math.min(1, Math.sqrt(Math.abs(p) / .12)), 0, 6.3); q.fill() });
  if (etat.cache) { q.globalAlpha = 1; q.strokeStyle = IN; q.lineWidth = 2; q.strokeRect((etat.cache[0] - 9) * 4, (etat.cache[1] - 9) * 4, 72, 72) }
}
$('carte').addEventListener('pointerdown', e => { const r = $('carte').getBoundingClientRect(); regle({ cache: [e.clientX - r.left, e.clientY - r.top].map(v => Math.round(v / r.width * 64)) }) });
$('carte').addEventListener('keydown', e => {
  const d = { ArrowLeft: [-4, 0], ArrowRight: [4, 0], ArrowUp: [0, -4], ArrowDown: [0, 4] }[e.key]; if (!d) return; e.preventDefault();
  const c = etat.cache || [32, 32]; regle({ cache: c.map((v, i) => Math.min(64, Math.max(0, v + d[i]))) });
});

/* La bande des 314 lésions */
const LO = -2.4, HI = 6.3, alea = S.map((_, i) => (i * .618034) % 1);
function toile(c) { const k = Math.min(2, devicePixelRatio || 1), w = c.clientWidth, h = c.clientHeight, q = c.getContext('2d'); if (c.width !== Math.round(w * k) || c.height !== Math.round(h * k)) { c.width = Math.round(w * k); c.height = Math.round(h * k) } q.setTransform(k, 0, 0, k, 0, 0); return [q, w, h] }
function bande() {
  const [q, w, h] = toile($('bande')), m = 26, x = v => m + (Math.max(LO, Math.min(HI, v)) - LO) / (HI - LO) * (w - 2 * m);
  q.clearRect(0, 0, w, h);
  S.forEach((s, i) => { q.globalAlpha = .75; q.fillStyle = Y[i] ? EM : IC; q.beginPath(); q.arc(x(s), 28 + alea[i] * (h - 62), 2.3, 0, 6.3); q.fill() });
  q.globalAlpha = 1; q.strokeStyle = GR; q.setLineDash([3, 4]); q.beginPath(); q.moveTo(x(SEUIL), 20); q.lineTo(x(SEUIL), h - 26); q.stroke(); q.setLineDash([]);
  q.strokeStyle = IN; q.lineWidth = 2; q.beginPath(); q.moveTo(x(R.score), 14); q.lineTo(x(R.score), h - 22); q.stroke(); q.lineWidth = 1;
  q.font = '13px Geist,sans-serif'; q.fillStyle = GR; q.textAlign = 'left'; q.fillText('moins suspecte', m, h - 7); q.textAlign = 'right'; q.fillText('plus suspecte', w - m, h - 7);
  q.textAlign = 'center'; q.fillText('limite', x(SEUIL), h - 7);
}

/* Tout recalculer après un geste */
function calcule(anime) {
  photo = modifie(PHOTOS[etat.photo], etat); R = Reseau(photo);
  const haut = R.score > SEUIL, p = DON.photos[etat.photo];
  $('score').textContent = $('mini').textContent = fr(R.score); $('mini').style.color = haut ? EM : IC; $('score').style.setProperty('--on', haut ? EM : IC);
  $('verdict').textContent = haut ? `Au-dessus de la limite (${fr(SEUIL)}) : suspecte` : `Sous la limite (${fr(SEUIL)}) : pas suspecte`;
  $('vrai').textContent = `Diagnostic réel : ${NOMS[etat.photo].toLowerCase()}. ${haut === !!p.y ? 'Le réseau a raison.' : p.y ? 'Le réseau rate ce cancer.' : 'Fausse alerte.'}`;
  let a = 0, b = 0; for (const v of R.part) v > 0 ? a += v : b += v;
  $('plus').textContent = '+' + fr(a); $('moins').textContent = fr(b); $('cst').textContent = (R.biais > 0 ? '+' : '') + fr(R.biais);
  $('lum').value = etat.lum * 100; $('olum').textContent = pc(etat.lum); $('flou').value = etat.flou; $('oflou').textContent = etat.flou || 'aucun';
  document.querySelector(`[name=gris][value="${+etat.gris}"]`).checked = true; document.querySelector(`[name=photo][value="${etat.photo}"]`).checked = true;
  $('remise').disabled = !etat.gris && etat.lum === 1 && !etat.flou && !etat.cache;
  construit(); carte(); bande(); if (anime) depart = performance.now(); reveille();
}
let prevu = 0;
function regle(o, anime) { Object.assign(etat, o); if (!prevu) prevu = requestAnimationFrame(() => { prevu = 0; calcule(anime) }) }
$('photos').innerHTML = DON.photos.map((p, i) => `<label><input type="radio" name="photo" value="${i}" aria-label="${NOMS[i]}, photo ${i + 1}"><canvas width="64" height="64"></canvas></label>`).join('');
document.querySelectorAll('#photos canvas').forEach((c, i) => pixels(PHOTOS[i], c));
$('photos').addEventListener('change', e => regle({ photo: +e.target.value, cache: null }, true));
$('lum').addEventListener('input', e => regle({ lum: e.target.value / 100 }));
$('flou').addEventListener('input', e => regle({ flou: +e.target.value }));
document.querySelectorAll('[name=gris]').forEach(r => r.addEventListener('change', e => regle({ gris: +e.target.value })));
$('remise').addEventListener('click', () => regle(ORIG, true));

/* Les expériences */
const ROUTES = [
  ['Flouter un cancer', 'Ce carcinome est juste au-dessus de la limite. Avec un peu de flou, il passe en dessous : le réseau le rate.', [['Nette', { photo: 2 }], ['Floue', { photo: 2, flou: 3 }]]],
  ['Baisser la lumière', 'Cette lésion bénigne a le score le plus bas des huit. Dans la pénombre, elle devient suspecte.', [['Pleine lumière', { photo: 7 }], ['40 %', { photo: 7, lum: .4 }]]],
  ['Retirer la couleur', 'En gris, les huit lésions passent au-dessus de la limite. Le réseau a appris à se servir de la couleur : sans elle, il ne sait plus trier.', [['En couleurs', { photo: 6 }], ['En gris', { photo: 6, gris: 1 }]]],
  ['Cacher une zone', 'Cachez le centre : le score chute. Cachez un coin : presque rien ne change. Sur cette photo, le réseau se sert bien de la lésion, pas du bord.', [['Le centre', { photo: 2, cache: [33, 33] }], ['Un coin', { photo: 2, cache: [57, 27] }]]],
  ['Voir ses erreurs', 'Un mélanome qu\'il ne voit pas, et une lésion bénigne qui l\'inquiète pour rien.', [['Cancer raté', { photo: 3 }], ['Fausse alerte', { photo: 4 }]]]];
$('routes').innerHTML = ROUTES.map(([t, p, b], i) => `<li><h3>${t}</h3><p>${p}</p><div class="go">${b.map(([n], j) => `<button data-r="${i}-${j}">${n}</button>`).join('')}</div></li>`).join('');
$('routes').addEventListener('click', e => { const r = e.target.dataset.r; if (!r) return; const [i, j] = r.split('-'); regle({ ...ORIG, ...ROUTES[i][2][j][1] }, true); $('reseau').scrollIntoView({ behavior: calme ? 'auto' : 'smooth' }) });

/* Bulle d'aide des graphiques */
const bulle = document.createElement('div'); bulle.id = 'bulle'; document.body.append(bulle);
const montre = e => { const c = e.target.closest?.('[data-t]'); if (!c) { bulle.style.opacity = 0; return } bulle.textContent = c.dataset.t; bulle.style.opacity = 1; const r = bulle.getBoundingClientRect(); bulle.style.left = Math.min(innerWidth - r.width - 8, Math.max(8, e.clientX + 14)) + 'px'; bulle.style.top = Math.max(8, e.clientY - r.height - 12) + 'px' };
addEventListener('pointermove', montre); addEventListener('pointerdown', montre); addEventListener('scroll', () => bulle.style.opacity = 0, { passive: true });

/* Graphiques */
const TX = (x, y, t, a = 'middle', c = '') => `<text x="${x}" y="${y}" text-anchor="${a}" class="${c}">${t}</text>`;
const TR = (x1, y1, x2, y2, c = LI, o = 1, d = '') => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${c}" opacity="${o}" stroke-dasharray="${d}"/>`;
const PT = (x, y, r, c, t, o = 1) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" opacity="${o}"/>` + (t ? `<circle cx="${x}" cy="${y}" r="16" fill="transparent" data-t="${t}"/>` : '');
const CH = (p, c, d = '') => `<path d="M${p.map(q => q.map(v => v.toFixed(1)).join(' ')).join('L')}" fill="none" stroke="${c}" stroke-width="2" stroke-linejoin="round" stroke-dasharray="${d}"/>`;
const AI = (h, b, c) => `<path d="M${[...h, ...b.slice().reverse()].map(q => q.join(' ')).join('L')}Z" fill="${c}" opacity=".16"/>`;
function cadre(id, y0, y1, ticks, fy = v => fr(v), m = { l: 44, r: 16, t: 16, b: 44 }) {
  const s = $(id), w = s.clientWidth, h = s.clientHeight; s.setAttribute('viewBox', `0 0 ${w} ${h}`);
  const y = v => m.t + (y1 - v) / (y1 - y0) * (h - m.t - m.b);
  return { s, w, h, m, y, dx: w - m.l - m.r, fond: ticks.map(v => TR(m.l, y(v), w - m.r, y(v), '#1c2033') + TX(m.l - 8, y(v) + 4, fy(v), 'end')).join('') };
}
// ResNet-50 sur ISIC 2024, entraîné sur Kaggle : époque, perte, AUC de validation
const RESNET = [[1, .286, .888], [2, .195, .904], [3, .170, .913], [4, .147, .901], [5, .127, .896], [6, .120, .899]];
// ResNet-50 sur PAD-UFES-20, validation croisée par patient, 2 298 images
const PAD = {
  // calculé par experiences/questionnaire.py : le score de la photo et les réponses, réunis par une régression logistique
  auc: [['Photo', .869, .850, .885], ['Sans les deux|questions', .911, .897, .924], ['Case vide|= « non »', .916, .902, .928], ['Cases vides|visibles', .941, .929, .952]],
  silence: [['Sexe', .665, 0], ['A grossi', .041, .323], ['A changé', .038, .321]],                 // non malins, malins
  rates: [['Mélanome', 44 / 52, 30 / 52], ['Épidermoïde', 88 / 192, 65 / 192], ['Basocellulaire', 316 / 845, 141 / 845]],   // photo, photo + réponses
  oui: [['Saigne', 0, .54], ['Fait mal', 0, .36], ['En relief', .27, .85], ['A changé', .79, .14]],   // mélanome, basocellulaire
  deux: [['10\u00a0% d\u2019alertes', 30, 19], ['19\u00a0% d\u2019alertes', 25, 13]],   // mélanomes ratés sur 52 : un modèle, deux modèles
  peau: [['Claire (1-2)', 1029], ['Mate (3-4)', 454], ['Foncée (5-6)', 11]] };
let epo = 'petit', limite = SEUIL, deg = 'flou', don = 'age';
const FPR = [], ordre = [...S].map((s, i) => [s, Y[i]]).sort((a, b) => b[0] - a[0]);
{ let a = 0, b = 0; FPR.push([0, 0]); for (const [, y] of ordre) { y ? a++ : b++; FPR.push([b / NB, a / NM]) } }
function seuil() {
  let vp = 0, fp = 0; S.forEach((s, i) => { if (s > limite) Y[i] ? vp++ : fp++ });
  $('lim').value = limite; $('olim').textContent = fr(limite);
  $('chiffres').innerHTML = [['e', vp, 'cancers repérés'], ['e', NM - vp, 'cancers ratés'], ['i', NB - fp, 'lésions bénignes rassurées'], ['i', fp, 'fausses alertes']].map(([c, n, t]) => `<div class="${c}"><strong>${n}</strong>${t}</div>`).join('');
  { const s = $('nuage'), w = s.clientWidth, h = s.clientHeight, x = v => 10 + (v - LO) / (HI - LO) * (w - 20); s.setAttribute('viewBox', `0 0 ${w} ${h}`);
    s.innerHTML = TX(10, 16, `Malins (${NM})`, 'start', 'b') + TX(10, h / 2 + 4, `Bénins (${NB})`, 'start', 'b') + S.map((v, i) => `<circle cx="${x(v)}" cy="${Y[i] ? 28 + alea[i] * (h / 2 - 62) : h / 2 + 16 + alea[i] * (h / 2 - 62)}" r="3" fill="${Y[i] ? EM : IC}" opacity="${(v > limite) === !!Y[i] ? .9 : .32}"/>`).join('') + TR(x(limite), 20, x(limite), h - 30, IN) + [-2, 0, 2, 4, 6].map(v => TX(x(v), h - 10, fr(v, 0))).join(''); }
  { const c = cadre('roc', 0, 1, [0, .5, 1], pc), x = v => c.m.l + v * c.dx;
    c.s.innerHTML = c.fond + TR(x(0), c.y(0), x(1), c.y(1), LI, 1, '3 4') + CH(FPR.map(([a, b]) => [x(a), c.y(b)]), IN) + PT(x(fp / NB), c.y(vp / NM), 7, EM, `Limite ${fr(limite)}\nCancers repérés : ${pc(vp / NM)}\nFausses alertes : ${pc(fp / NB)}`) + TX(x(.62), c.y(.55), 'au hasard', 'start', 'b') + TX(c.m.l + 6, 12, 'cancers repérés', 'start', 'b') + [0, .5, 1].map(v => TX(x(v), c.h - 24, pc(v))).join('') + TX(c.w - c.m.r, c.h - 6, 'fausses alertes', 'end', 'b'); }
}
$('lim').addEventListener('input', e => { limite = +e.target.value; seuil() });
const onglets = (id, l, lit, met) => { const f = () => $(id).innerHTML = l.map(([k, n]) => `<button data-k="${k}" aria-pressed="${k === lit()}">${n}</button>`).join(''); f(); $(id).addEventListener('click', e => { const k = e.target.dataset.k; if (k) { met(k); f(); $(id).querySelector(`[data-k="${k}"]`).focus(); graphes() } }) };
onglets('tdeg', [['flou', 'Flou'], ['lumiere', 'Lumière']], () => deg, k => deg = k);
onglets('tepo', [['petit', 'Petit réseau'], ['resnet', 'ResNet-50']], () => epo, k => epo = k);
onglets('tdon', [['age', 'Âge'], ['zone', 'Zone du corps']], () => don, k => don = k);
const ZONES = { 'anterior torso': 'Torse, devant', 'posterior torso': 'Dos', 'lower extremity': 'Jambes', 'upper extremity': 'Bras', 'head/neck': 'Tête et cou' };
function graphes() {
  { const d = DON.degrade[deg], c = cadre('gdeg', 0, 1, [0, .25, .5, .75, 1], pc), x = i => c.m.l + 14 + i / (d.length - 1) * (c.dx - 28);
    const A = d.map((r, i) => [x(i), c.y(1 - r[4])]), B = d.map((r, i) => [x(i), c.y(1 - r[5])]), n = d.length - 1;
    c.s.innerHTML = c.fond + CH(A, EM) + CH(B, IC) + d.map((r, i) => { const t = `${deg === 'flou' ? 'Flou ' + (r[0] || 'aucun') : 'Lumière ' + pc(r[0])}\nCancers ratés : ${pc(1 - r[4])}\nFausses alertes : ${pc(1 - r[5])}\nAUC : ${fr(r[1], 3)}`; return PT(A[i][0], A[i][1], 4, EM, t) + PT(B[i][0], B[i][1], 4, IC, t) + TX(x(i), c.h - 24, deg === 'flou' ? r[0] : pc(r[0])) }).join('')
      + TX(x(n), A[n][1] + (deg === 'flou' ? -12 : 20), 'cancers ratés', 'end', 'b') + TX(x(n), B[n][1] - 12, 'fausses alertes', 'end', 'b') + TX(c.w - c.m.r, c.h - 6, deg === 'flou' ? 'niveau de flou' : 'lumière', 'end', 'b');
    $('cdeg').textContent = deg === 'flou' ? 'Avec le flou, les cancers ratés doublent, de 31 à 64 %. L\'AUC, elle, bouge à peine (0,877 à 0,865) : le classement tient, mais presque tous les scores baissent et la limite n\'est plus au bon endroit.' : 'Une photo sombre fait surtout crier au loup : à 30 % de lumière, 59 % des lésions bénignes deviennent suspectes, contre 9 % en pleine lumière. L\'appli demande justement la lumière du jour.'; }
  { const grand = epo === 'resnet', d = grand ? RESNET.map(r => [r[1], r[2]]) : DON.epoques, c = cadre('gepo', .6, .95, [.6, .7, .8, .9]), n = d.length - 1, x = i => c.m.l + 8 + i / n * (c.dx - 16), k = d.reduce((b, r, i) => r[1] > d[b][1] ? i : b, 0);
    c.s.innerHTML = c.fond + TR(x(k), c.y(.95), x(k), c.y(.6), LI, 1, '3 4') + (grand ? '' : CH(d.map((r, i) => [x(i), c.y(r[0])]), GR, '5 4')) + CH(d.map((r, i) => [x(i), c.y(r[1])]), IN) + d.map((r, i) => PT(x(i), c.y(r[1]), i === k ? 6 : 2.5, IN, `Époque ${i + 1}\nValidation : ${fr(r[1], 3)}\n${grand ? 'Perte' : 'Entraînement'} : ${fr(r[0], 3)}`)).join('') + (grand ? [0, 1, 2, 3, 4, 5] : [0, 4, 9, 14, 19]).map(i => TX(x(i), c.h - 24, i + 1)).join('')
      + TX(c.m.l + 6, 12, 'AUC', 'start', 'b') + TX(c.w - c.m.r, c.h - 6, 'époque', 'end', 'b') + (grand ? RESNET.map((r, i) => TX(x(i), c.y(r[2]) - 14, fr(r[2], 3), i ? i === n ? 'end' : 'middle' : 'start')).join('') : `${TR(x(6), c.y(.71), x(7.4), c.y(.71), IN)}${TX(x(7.8), c.y(.71) + 5, 'validation', 'start', 'b')}${TR(x(6), c.y(.67), x(7.4), c.y(.67), GR, 1, '5 4')}${TX(x(7.8), c.y(.67) + 5, 'entraînement', 'start', 'b')}`);
    $('cepo').textContent = grand ? 'ResNet-50, déjà entraîné sur des photos ordinaires, apprend ici sur ISIC 2024. Après la 3e époque, il se trompe de moins en moins sur ses propres images (perte de 0,170 à 0,120) mais plus sur les nouvelles : on garde donc la 3e. Sur le test d\'ISIC, son AUC est de 0,911, intervalle à 95 % [0,859 ; 0,949].' : 'Une époque : le réseau a revu toutes les images d\'entraînement. On garde la 15e, la meilleure sur la validation. Les deux courbes restent proches : le réseau n\'apprend pas ses images par cœur.'; }
  { const s = $('gres'), w = s.clientWidth, h = s.clientHeight, X0 = 146, x = v => X0 + (v - .84) / .115 * (w - X0 - 50); s.setAttribute('viewBox', `0 0 ${w} ${h}`);
    s.innerHTML = [.86, .9, .94].map(v => TR(x(v), 6, x(v), h - 34, '#1c2033') + TX(x(v), h - 14, fr(v))).join('') + PAD.auc.map(([n, a, b, c], i) => { const y = 28 + i * 47; return n.split('|').map((t, j, l) => TX(0, y + 5 + (j - (l.length - 1) / 2) * 17, t, 'start', 'b')).join('') + `<line opacity="${i > 2 ? .5 : 1}" x1="${x(b)}" y1="${y}" x2="${x(c)}" y2="${y}" stroke="${GR}" stroke-width="3" stroke-linecap="round"/>` + PT(x(a), y, 6, IN, `${n.replace('|', ' ')}\nAUC ${fr(a, 3)}\nDe ${fr(b, 3)} à ${fr(c, 3)}`) + TX(x(c) + 10, y + 5, fr(a, 3), 'start', 'b') }).join(''); }
  { const s = $('gsil'), w = s.clientWidth, h = s.clientHeight, X0 = 92, l = w - X0 - 95, H1 = h / 3; s.setAttribute('viewBox', `0 0 ${w} ${h}`);
    s.innerHTML = PAD.silence.map(([n, b, m], i) => { const y = i * H1 + 12; return TX(0, y + 27, n, 'start', 'b') + [[m, EM, 'cancers'], [b, IC, 'autres']].map(([v, c, t], j) => `<rect x="${X0}" y="${y + j * 24}" width="${Math.max(2, v / .7 * l)}" height="20" rx="3" fill="${c}"/>` + TX(X0 + v / .7 * l + 8, y + j * 24 + 15, i ? pc(v) : `${pc(v)} ${t}`, 'start', 'b')).join('') + `<rect x="0" y="${y}" width="${w}" height="46" fill="transparent" data-t="${n}\nSans réponse, cancers : ${fr(100 * m, 1)} %\nSans réponse, autres : ${fr(100 * b, 1)} %"/>` }).join(''); }
  const barres = (id, d, X0, max, txt, col) => { const s = $(id), w = s.clientWidth, h = s.clientHeight, p = h / d.length; s.setAttribute('viewBox', `0 0 ${w} ${h}`); s.innerHTML = d.map(([n, v, t], i) => { const y = i * p + p / 2, L = Math.max(2, v / max * (w - X0 - 130)); return TX(0, y + 5, n, 'start', 'b') + `<rect x="${X0}" y="${y - 12}" width="${L}" height="24" rx="3" fill="${col}"/>` + TX(X0 + L + 8, y + 5, txt(v, t), 'start', 'b') }).join('') };
  // Deux barres par ligne ; les noms des barres sont écrits sur la première ligne
  const paires = (id, d, noms, max, txt) => { const s = $(id), w = s.clientWidth, h = s.clientHeight, X0 = 104, l = w - X0 - 134, H1 = h / d.length, e = Math.min(20, H1 * .36); s.setAttribute('viewBox', `0 0 ${w} ${h}`);
    s.innerHTML = d.map(([n, ...v], i) => { const y = i * H1 + (H1 - 2 * e - 4) / 2; return TX(0, y + e + 7, n, 'start', 'b') + v.map((q, j) => `<rect x="${X0}" y="${y + j * (e + 4)}" width="${Math.max(2, q / max * l)}" height="${e}" rx="3" fill="${j ? EM : GR}"/>` + TX(X0 + Math.max(2, q / max * l) + 8, y + j * (e + 4) + e / 2 + 5, txt(q) + (i ? '' : ' ' + noms[j]), 'start', 'b')).join('') + `<rect x="0" y="${y}" width="${w}" height="${2 * e + 4}" fill="transparent" data-t="${n}\n${v.map((q, j) => noms[j] + ' : ' + txt(q)).join('\n')}"/>` }).join('') };
  paires('gtyp', PAD.rates, ['photo', 'avec réponses'], .9, pc);
  paires('goui', PAD.oui.map(([n, m, b]) => [n, b, m]), ['basocellulaire', 'mélanome'], .9, pc);
  paires('gdeu', PAD.deux, ['un modèle', 'deux modèles'], 30, v => v + ' sur 52');
  barres('gpea', PAD.peau, 104, 1029, v => `${v.toLocaleString('fr-FR')} images`, GR);
  const moy = a => a.reduce((s, v) => s + v, 0) / a.length;
  if (DON.exp) {
    const parts = [.0625, .125, .25, .5, 1], ref = p => DON.exp.filter(r => r.nom === 'reference' && r.part === p), c = cadre('gtai', .6, .95, [.6, .7, .8, .9]), x = i => c.m.l + 18 + i / 4 * (c.dx - 36);
    const M = parts.map((p, i) => [x(i), c.y(moy(ref(p).map(r => r.auc)))]);
    c.s.innerHTML = c.fond + CH(M, IN) + parts.map((p, i) => ref(p).map(r => PT(x(i), c.y(r.auc), 3, GR, '', .7)).join('') + PT(...M[i], 5, IN, `Environ ${Math.round(moy(ref(p).map(r => r.n)))} images\nAUC moyenne : ${fr(moy(ref(p).map(r => r.auc)), 3)}`) + TX(x(i), c.h - 24, Math.round(moy(ref(p).map(r => r.n))))).join('') + TX(c.m.l + 6, 12, 'AUC', 'start', 'b') + TX(c.w - c.m.r, c.h - 6, 'images pour apprendre', 'end', 'b');
    const L = [['reference', 'Recette de base'], ['decoupage par image', 'Patients mélangés'], ['sans augmentation', 'Sans retourner'], ['sans couleur', 'En gris']], s = $('grec'), w = s.clientWidth, h = s.clientHeight, X0 = 140, xx = v => X0 + (v - .6) / .35 * (w - X0 - 12); s.setAttribute('viewBox', `0 0 ${w} ${h}`);
    s.innerHTML = [.6, .7, .8, .9].map(v => TR(xx(v), 10, xx(v), h - 44, '#1c2033') + TX(xx(v), h - 24, fr(v))).join('') + TX(w - 12, h - 6, 'AUC', 'end', 'b') + L.map(([k, n], i) => { const y = 40 + i * (h - 100) / 3, v = DON.exp.filter(r => r.nom === k && r.part === 1).map(r => r.auc), m = moy(v); return TX(0, y + 5, n, 'start', 'b') + v.map(a => PT(xx(a), y, 4, GR, '', .7)).join('') + `<rect x="${xx(m) - 1.5}" y="${y - 13}" width="3" height="26" rx="1.5" fill="${IN}"/>` + `<rect x="${X0}" y="${y - 20}" width="${w - X0}" height="40" fill="transparent" data-t="${n}\nMoyenne : ${fr(m, 3)}\nDe ${fr(Math.min(...v), 3)} à ${fr(Math.max(...v), 3)}"/>` }).join('');
  }
  { const d = DON.donnees[don].map(r => [ZONES[r[0]] || r[0], r[1], r[2], 1e4 * r[2] / r[1]]), s = $('gdon'), w = s.clientWidth, h = s.clientHeight, X0 = 104, mx = Math.max(...d.map(r => r[3])), pas = (h - 20) / d.length; s.setAttribute('viewBox', `0 0 ${w} ${h}`);
    s.innerHTML = d.map((r, i) => { const y = 10 + i * pas, l = r[3] / mx * (w - X0 - 50), b = Math.min(24, pas * .55); return TX(0, y + pas / 2 + 5, r[0], 'start', 'b') + `<rect x="${X0}" y="${y + pas / 2 - b / 2}" width="${l}" height="${b}" rx="3" fill="${EM}"/>` + TX(X0 + l + 8, y + pas / 2 + 5, fr(r[3], 0), 'start', 'b') + `<rect x="0" y="${y}" width="${w}" height="${pas}" fill="transparent" data-t="${r[0]}\n${r[2]} cas malins\n${r[1].toLocaleString('fr-FR')} images"/>` }).join('');
    $('cdon').textContent = 'Cas malins pour 10 000 images, dans tout ISIC 2024. ' + (don === 'age' ? 'Entre 30 ans et la soixantaine, la part de cas malins augmente nettement. L\'âge fait partie du questionnaire de l\'appli.' : 'La tête et le cou sortent du lot : 65 pour 10 000, contre 7 à 9 ailleurs. La zone du corps fait partie du questionnaire de l\'appli.'); }
}
const ic = DON.degrade.flou[0]; $('ic').textContent = `[${fr(ic[2], 3)} ; ${fr(ic[3], 3)}]`;
$('credits').innerHTML = DON.photos.map(p => `<li>${p.id}, ${p.par}, ${p.lic}</li>`).join('');
let largeur = 0;
function taille() { const k = Math.min(2, devicePixelRatio || 1); W = scene.clientWidth; H = scene.clientHeight; scene.width = W * k; scene.height = H * k; g.setTransform(k, 0, 0, k, 0, 0); if (R) { bande(); reveille() } if (innerWidth !== largeur) { largeur = innerWidth; seuil(); graphes() } }
calcule(true); taille(); addEventListener('resize', taille);
document.fonts?.ready.then(() => { bande(); reveille() });
}
