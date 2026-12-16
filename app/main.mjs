// GripLab page: live MuJoCo WebAssembly episodes rendered with three.js, plus the recorded real K2 Horizon runs.
import * as G from '../sim/griplab_sim.mjs';
import { MjViewer } from './viewer.mjs';

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const fmt = (x, n = 1) => (Math.abs(x) < 1e-9 ? 0 : x).toFixed(n);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const REDUCED = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
const C_GREEN = '#16803C', C_RED = '#D92D20', C_BLUE = '#0071E3';
const PNAME = {
  grasp_offset_x_m: ['Grasp offset', 100, 'cm', 1], grasp_height_m: ['Grasp height', 100, 'cm', 1],
  grip_force_n: ['Grip force', 1, 'N', 1], lift_accel_mps2: ['Lift accel.', 1, 'm/s²', 1], pregrasp_opening_m: ['Finger opening', 100, 'cm', 1],
};
const pv = (k, v) => { const [, m, u, d] = PNAME[k]; return `${fmt(v * m, d)} ${u}`; };
const PHASES = [['approach', 'Approach'], ['descend', 'Descend'], ['close', 'Close'], ['lift', 'Lift'], ['transport', 'Transport'], ['hold', 'Hold']];
const FAIL_TEXT = {
  APPROACH_KNOCKOVER: 'Fingers hit the object on the way down',
  SLIP_DROP: 'Object slid out of the fingers',
  TIP_TUMBLE: 'Object tumbled inside the grasp',
  FORCE_LIMIT_EXCEEDED: 'Squeezed past the fragile limit',
  TIMEOUT: 'Grasp did not settle',
};
const FAIL_SHORT = { APPROACH_KNOCKOVER: 'Knocked over', SLIP_DROP: 'Slipped', TIP_TUMBLE: 'Tumbled', FORCE_LIMIT_EXCEEDED: 'Crushed', TIMEOUT: 'Timed out' };
const short = (r) => (r.success ? 'Holds' : FAIL_SHORT[r.failure] || 'Fails');
// One-line, plain-language read of K2's recorded diagnosis for a case.
function crispDiag(c) {
  const o = c.object, n = c.naive_params, k = k2params(c);
  switch (c.before.failure) {
    case 'TIP_TUMBLE': return `The grip sat ${fmt(o.com_offset_x_m * 100, 1)} cm off the centre of mass, so the object twisted out — K2 moves the grip onto it.`;
    case 'APPROACH_KNOCKOVER': return `The fingers opened narrower than the object and clipped it on the way down — K2 widens the approach.`;
    case 'FORCE_LIMIT_EXCEEDED': return `A ${n.grip_force_n} N squeeze breaks the ${o.max_safe_force_n} N limit — K2 grips at ${k.grip_force_n} N and lifts gently.`;
    case 'SLIP_DROP': return `Too little friction to carry the load — K2 rebalances grip force and lift speed.`;
    default: return String((c.k2 && c.k2.diagnosis) || '').split(/(?<=\.)\s/)[0];
  }
}
const FIX_SHORT = { TIP_TUMBLE: 'Grip moved onto the centre of mass', APPROACH_KNOCKOVER: 'Wider opening, cleaner approach', FORCE_LIMIT_EXCEEDED: 'Gentler grip, slower lift', SLIP_DROP: 'More grip, slower lift' };
const firstSentence = (t) => String(t || '').split(/(?<=\.)\s/)[0];
const objLine = (o) => `${o.name} · ${fmt(o.mass_kg, 2)} kg · μ ${fmt(o.friction_mu, 2)} · CoM ${o.com_offset_x_m >= 0 ? '+' : ''}${fmt(o.com_offset_x_m * 100, 1)} cm${o.max_safe_force_n < 38 ? ` · fragile ${o.max_safe_force_n} N` : ''}`;

let mj = null, D = null;
const PLAYERS = [];

/* ------------------------------------------------------------------ MuJoCo boot */
async function loadMuJoCo() {
  const mod = await import('../vendor/mujoco/mujoco_wasm.js');
  const m = await mod.default();
  await G.installAssets(m, async (p) => {
    const r = await fetch('assets/yam/' + p); if (!r.ok) throw new Error(`asset ${p}: HTTP ${r.status}`);
    return new Uint8Array(await r.arrayBuffer());
  });
  return m;
}

/* ------------------------------------------------------------------ Player = MjViewer + live GraspEpisode */
class Player {
  constructor(box, o = {}) {
    this.box = box; this.o = o; this.viewer = new MjViewer(box, { home: o.home, preserve: true });
    this.visible = false; this.ep = null; this.ended = false;
    new IntersectionObserver((es) => { this.visible = es[0].isIntersecting; }, { threshold: 0.02 }).observe(box);
    const rb = box.querySelector('[data-reset]'); if (rb) rb.addEventListener('click', () => this.viewer.resetCamera());
    this.phaseEl = box.querySelector('.phase');
    if (this.phaseEl) this.phaseEl.innerHTML = PHASES.map(([k, l]) => `<span data-p="${k}">${l}</span>`).join('');
    this.verdict = box.querySelector('.verdict');
    PLAYERS.push(this);
  }
  load(obj, params) { this.spec = { obj, params }; this.restart(); }
  restart() {
    if (!this.spec) return;
    if (this.ep) this.ep.dispose();
    const t0 = performance.now();
    this.ep = new G.GraspEpisode(mj, this.spec.obj, this.spec.params);
    this.ep.freeRun = true;
    this.compileMs = performance.now() - t0;
    this.viewer.setEpisode(this.ep);
    this.ended = false; this.endAt = null; this.acc = 0; this.shown = false;
    if (this.verdict) this.verdict.classList.remove('show');
    this.viewer.sync(); this.viewer.render(); this.ui();
  }
  tick(dt) {
    const ep = this.ep; if (!ep || !this.visible || document.hidden) return;
    if (!this.ended) {
      this.acc += Math.min(dt, 0.05);
      const n = Math.floor(this.acc / G.TIMESTEP + 1e-9); this.acc -= n * G.TIMESTEP;
      if (n > 0) ep.step(n);                                  // real mj_step calls
      if (ep.result && this.endAt === null) {
        this.endAt = ep.result.success ? ep.T + 0.25 : Math.min(ep.T + 0.25, ep.result.t + 2.2);
        this.showVerdict();
      }
      if (this.endAt !== null && ep.t >= this.endAt) { this.ended = true; this.endWall = performance.now(); if (this.o.onEnd) this.o.onEnd(this); }
    } else if (this.o.loop && performance.now() - this.endWall > 2600) this.restart();
    this.viewer.sync(); this.viewer.render(); this.ui();
  }
  showVerdict() {
    const r = this.ep.result, v = this.verdict; if (!v || !r) return;
    v.className = 'verdict show ' + (r.success ? 'pass' : 'fail');
    v.querySelector('b').textContent = r.success ? 'Holds · carried to the target' : `${short(r)} · ${FAIL_TEXT[r.failure] || ''}`;
    v.querySelector('small').textContent = r.detail;
    if (this.o.onResult) this.o.onResult(this, r);
  }
  ui() {
    const ep = this.ep; if (!ep) return;
    if (this.phaseEl) {
      const idx = PHASES.findIndex(([k]) => k === ep.phase);
      $$('span', this.phaseEl).forEach((s, i) => { s.className = i === idx && !this.ended ? 'on' : i < idx || (this.ended && i <= idx) ? 'done' : ''; });
    }
    if (this.o.onFrame) this.o.onFrame(this);
  }
}

let lastT = performance.now();
function loop(now) {
  const dt = Math.min(0.05, Math.max(0, (now - lastT) / 1000)); lastT = now;
  for (const p of PLAYERS) { try { p.tick(dt); } catch (e) { console.error(e); } }
  requestAnimationFrame(loop);
}

/* ------------------------------------------------------------------ live HUD (reads mjData via the episode) */
const HUD_DEF = [
  { k: 'Lift', f: (e) => (e.last ? e.last.rise * 100 : 0), u: 'cm', d: 1, ok: (v) => v > -0.5, need: 'goal 15 cm' },
  { k: 'Tilt', f: (e) => (e.last ? e.last.tilt : 0), u: '°', d: 1, ok: (v) => v < 15, need: 'limit 15°' },
  { k: 'Finger Force', f: (e) => (e.last ? Math.max(e.last.L, e.last.R) : 0), u: 'N', d: 1, ok: (v, e) => v <= e.obj.max_safe_force_n, need: (e) => `limit ${e.obj.max_safe_force_n} N` },
  { k: 'Slip', f: (e) => (e.last ? e.last.slip * 100 : 0), u: 'cm', d: 2, ok: (v) => v < 2, need: 'limit 2 cm' },
];
function makeHUD(el) {
  el.innerHTML = HUD_DEF.map((d) => `<div><div class="k"><span>${d.k}</span><span class="tag"></span></div><div class="v live"></div><div class="need"></div></div>`).join('');
  const cells = $$(':scope > div', el);
  return (ep) => {
    HUD_DEF.forEach((d, i) => {
      const c = cells[i], v = d.f(ep), ok = d.ok(v, ep);
      const tg = $('.tag', c); tg.className = 'tag ' + (ok ? 'ok' : 'bad'); tg.textContent = ok ? 'OK' : 'OVER';
      const ve = $('.v', c); ve.className = 'v live ' + (ok ? '' : 'bad-c'); ve.innerHTML = `${fmt(v, d.d)}<small>${d.u}</small>`;
      $('.need', c).textContent = typeof d.need === 'function' ? d.need(ep) : d.need;
    });
  };
}

function initSeg(seg, onChange) {
  const thumb = $('.thumb', seg), btns = $$('button', seg);
  const place = () => { const b = btns.find((x) => x.classList.contains('on')); if (!b) return; thumb.style.left = b.offsetLeft + 'px'; thumb.style.width = b.offsetWidth + 'px'; };
  btns.forEach((b) => b.addEventListener('click', () => {
    if (b.classList.contains('on')) return;
    btns.forEach((x) => { x.classList.toggle('on', x === b); x.setAttribute('aria-selected', x === b); });
    seg.classList.toggle('k2', b.dataset.mode === 'k2'); place(); onChange(b.dataset.mode);
  }));
  window.addEventListener('resize', place); if (document.fonts) document.fonts.ready.then(place); place(); setTimeout(place, 300);
}

/* ------------------------------------------------------------------ data helpers */
let CASES, byId, ok, lat, latMin, latMax, latMean, nCases, nRepaired, nNaivePass;
function prepData() {
  CASES = D.cases; byId = (id) => CASES.find((c) => c.id === id);
  ok = CASES.filter((c) => c.after && c.after.success);
  lat = ok.map((c) => c.k2.latency_s); latMin = Math.min(...lat); latMax = Math.max(...lat); latMean = lat.reduce((a, b) => a + b, 0) / Math.max(1, lat.length);
  nCases = CASES.length; nRepaired = ok.length; nNaivePass = CASES.filter((c) => c.before.success).length;
}
const k2params = (c) => (c.k2 ? c.k2.repaired_params : c.naive_params);

/* ------------------------------------------------------------------ hero */
function initHero() {
  const hud = makeHUD($('#hero-hud'));
  const player = new Player($('#hero-box'), { loop: true, onFrame: (p) => hud(p.ep), home: { pos: [0.98, -0.86, 0.45], target: [0.17, 0.07, 0.03] } });
  let cur = CASES[0], mode = 'naive';
  const chips = $('#hero-cases');
  chips.innerHTML = CASES.map((c, i) => `<button class="chip${i ? '' : ' on'}" role="tab" data-id="${c.id}"><span class="dot"></span>${esc(c.title)}</button>`).join('');
  const update = () => {
    player.load(cur.object, mode === 'k2' ? k2params(cur) : cur.naive_params);
    $$('.chip .dot', chips).forEach((d) => d.style.background = mode === 'k2' ? C_GREEN : C_RED);
    $('#hero-sub').textContent = objLine(cur.object);
    const k = $('#hero-k2');
    if (mode === 'naive') {
      k.innerHTML = `<span class="badge red">${esc(short(cur.before))}</span><span>Grasp copied unchanged from a ${esc(cur.source.charAt(0).toLowerCase() + cur.source.slice(1))}.</span>`;
    } else if (cur.k2) {
      k.innerHTML = `<span class="badge">K2 diagnosis</span><span style="color:var(--ink)">${esc(crispDiag(cur))}</span>`;
    } else k.innerHTML = `<span class="badge gray">No K2 repair yet</span>`;
  };
  chips.addEventListener('click', (e) => { const b = e.target.closest('.chip'); if (!b) return; $$('.chip', chips).forEach((x) => x.classList.toggle('on', x === b)); cur = byId(b.dataset.id); update(); });
  initSeg($('#hero-mode'), (m) => { mode = m; update(); });
  $('#hero-replay').addEventListener('click', () => player.restart());
  const vb = $('#hero-vec'); vb.addEventListener('click', () => { player.viewer.showForces = !player.viewer.showForces; vb.classList.toggle('on', player.viewer.showForces); vb.setAttribute('aria-pressed', player.viewer.showForces); });
  update();
  $('#callout-b').textContent = `${nNaivePass} of ${nCases} naive grasps hold. ${nRepaired} of ${nCases} K2 repairs do.`;
  $('#callout-s').textContent = 'Every repair verified in the same physics.';
  window.GripLab.hero = { player, setMode: (m) => $(`#hero-mode button[data-mode="${m}"]`).click(), setCase: (id) => { const b = $(`#hero-cases .chip[data-id="${id}"]`); if (b) b.click(); } };
}

/* ------------------------------------------------------------------ highlights */
function forceChart(c) {
  const W = 760, H = 250, L = 48, R = 16, T = 18, B = 34;
  const tr = (s) => (s.trace || []).map((p) => [p.t, Math.max(p.fL, p.fR)]);
  const a = tr(c.before), b = tr(c.after), tmax = Math.max(...a.map((p) => p[0]), ...b.map((p) => p[0]), 1);
  const fmax = Math.max(20, ...a.map((p) => p[1]), ...b.map((p) => p[1])) * 1.08;
  const X = (t) => L + (t / tmax) * (W - L - R), Yp = (f) => H - B - (f / fmax) * (H - T - B);
  const path = (pts) => pts.map((p, i) => `${i ? 'L' : 'M'}${X(p[0]).toFixed(1)},${Yp(p[1]).toFixed(1)}`).join('');
  const lim = c.object.max_safe_force_n, ft = c.before.t_end;
  const ticks = []; for (let f = 0; f <= fmax; f += 5) ticks.push(f);
  return `<svg viewBox="0 0 ${W} ${H}" class="chart" role="img" aria-label="Finger contact force over time from MuJoCo">
    ${ticks.map((f) => `<line x1="${L}" x2="${W - R}" y1="${Yp(f)}" y2="${Yp(f)}" stroke="#ECECF0"/><text x="${L - 8}" y="${Yp(f) + 4}" font-size="11" fill="#86868B" text-anchor="end">${f}</text>`).join('')}
    <rect x="${L}" y="${T}" width="${W - L - R}" height="${Yp(lim) - T}" fill="#FDECEA" opacity=".55"/>
    <line x1="${L}" x2="${W - R}" y1="${Yp(lim)}" y2="${Yp(lim)}" stroke="${C_RED}" stroke-dasharray="5 4" stroke-width="1.5"/>
    <text x="${W - R - 4}" y="${Yp(lim) - 6}" font-size="12" fill="${C_RED}" text-anchor="end" font-weight="600">fragile limit ${lim} N</text>
    <path d="${path(a)}" fill="none" stroke="${C_RED}" stroke-width="2.4"/>
    <path d="${path(b)}" fill="none" stroke="${C_BLUE}" stroke-width="2.4"/>
    <line x1="${X(ft)}" x2="${X(ft)}" y1="${T}" y2="${H - B}" stroke="${C_RED}" stroke-width="1" opacity=".5"/>
    <text x="${X(ft) + 6}" y="${T + 14}" font-size="11" fill="${C_RED}">over the limit · ${ft.toFixed(2)} s</text>
    <text x="${L}" y="${H - 8}" font-size="11" fill="#86868B">0 s</text><text x="${W - R}" y="${H - 8}" font-size="11" fill="#86868B" text-anchor="end">${tmax.toFixed(1)} s</text>
    <g font-size="12" font-weight="600"><circle cx="${L + 14}" cy="${T + 12}" r="5" fill="${C_RED}"/><text x="${L + 24}" y="${T + 16}" fill="#1D1D1F">naive ${c.naive_params.grip_force_n} N</text>
    <circle cx="${L + 140}" cy="${T + 12}" r="5" fill="${C_BLUE}"/><text x="${L + 150}" y="${T + 16}" fill="#1D1D1F">K2 ${k2params(c).grip_force_n} N</text></g>
  </svg>`;
}
function initHighlights() {
  const cards = [];
  cards.push(`<div class="hcard"><h3>${nRepaired} of ${nCases} failed grasps repaired.<br><span>Verified in real physics.</span></h3><div class="viz" style="flex-direction:column;gap:26px"><div class="big-num">${nRepaired}/${nCases}</div><div class="mini-cases" style="grid-template-columns:repeat(${nCases},minmax(0,1fr))">${CASES.map((c) => `<div><span class="badge ${c.after && c.after.success ? 'green' : 'red'}">${c.after && c.after.success ? 'Holds' : 'Fails'}</span><b>${esc(c.short)}</b><span style="color:var(--ink2)">${esc(short(c.before).toLowerCase())} → fixed</span></div>`).join('')}</div></div><div class="foot">A repair counts only if the object reaches the target, stays level and stays under its force limit.</div></div>`);
  cards.push(`<div class="hcard"><h3>Finds the physical cause.<br><span>Then fixes exactly that.</span></h3><div class="viz"><div class="why">${CASES.map((c) => `<div><b>${esc(c.short)}</b><span class="bad-c">${esc(FAIL_TEXT[c.before.failure] || '')}</span><span class="fx">${esc(FIX_SHORT[c.before.failure] || '')}</span></div>`).join('')}</div></div><div class="foot">K2 Horizon reads contact force, tilt and slip straight from the simulation.</div></div>`);
  const bk = byId('beaker');
  if (bk && bk.before.trace && bk.after) cards.push(`<div class="hcard"><h3>Fragile glass, handled gently.<br><span>Every newton measured.</span></h3><div class="viz">${forceChart(bk)}</div><div class="foot">A ${bk.naive_params.grip_force_n} N squeeze crosses the ${bk.object.max_safe_force_n} N limit. K2's ${k2params(bk).grip_force_n} N grip stays under it and still lifts the beaker.</div></div>`);
  cards.push(`<div class="hcard"><h3>Real physics, not animation.<br><span>MuJoCo, running in your browser.</span></h3><div class="viz" style="flex-direction:column;gap:22px"><div class="stats" id="mj-stats"><div><b>…</b><span>loading</span></div></div></div><div class="foot">Change mass, friction or balance in the Playground — the model rebuilds instantly.</div></div>`);
  const car = $('#car'); car.innerHTML = cards.join('');
  const dots = $('#car-dots'); dots.innerHTML = cards.map((_, i) => `<button aria-label="Highlight ${i + 1}" class="${i ? '' : 'on'}"></button>`).join('');
  const items = $$('.hcard', car);
  const go = (i) => { i = clamp(i, 0, items.length - 1); car.scrollTo({ left: items[i].offsetLeft - items[0].offsetLeft, behavior: REDUCED ? 'auto' : 'smooth' }); };
  let idx = 0;
  const sync = () => {
    const sl = car.scrollLeft; let best = 0, bd = 1e9;
    items.forEach((it, i) => { const d = Math.abs(it.offsetLeft - items[0].offsetLeft - sl); if (d < bd) { bd = d; best = i; } });
    idx = best; $$('button', dots).forEach((b, i) => b.classList.toggle('on', i === best)); $('#car-prev').disabled = best === 0; $('#car-next').disabled = best === items.length - 1;
  };
  car.addEventListener('scroll', () => requestAnimationFrame(sync), { passive: true });
  $('#car-prev').addEventListener('click', () => go(idx - 1)); $('#car-next').addEventListener('click', () => go(idx + 1));
  $$('button', dots).forEach((b, i) => b.addEventListener('click', () => go(i)));
  car.addEventListener('keydown', (e) => { if (e.key === 'ArrowRight') { go(idx + 1); e.preventDefault(); } if (e.key === 'ArrowLeft') { go(idx - 1); e.preventDefault(); } });
  sync();
  new IntersectionObserver((es) => { if (es[0].isIntersecting) $$('.lat-row i', car).forEach((e) => e.style.width = e.dataset.w + '%'); }, { threshold: 0.3 }).observe(car);
}
function fillStats() {
  const c = CASES[0], ep = new G.GraspEpisode(mj, c.object, c.naive_params), m = ep.m;
  let verts = 0; for (let i = 0; i < m.nmesh; i++) verts += m.mesh_vertnum[i];
  const el = $('#mj-stats');
  if (el) el.innerHTML = [['6-DoF', 'I2RT YAM arm'], [`${Math.round(1 / G.TIMESTEP)} Hz`, 'physics rate'], [m.ngeom, 'geoms'], [verts.toLocaleString(), 'mesh vertices']]
    .map(([a, b]) => `<div><b>${a}</b><span>${b}</span></div>`).join('');
  ep.dispose();
}

/* ------------------------------------------------------------------ compare: two live MuJoCo sims */
function initCompare() {
  const mkFoot = (el) => {
    el.innerHTML = ['Lift', 'Tilt', 'Peak Force', 'Verdict'].map((k) => `<div><div class="k">${k}</div><div class="v"></div></div>`).join('');
    const v = $$('.v', el);
    return (p) => {
      const ep = p.ep, l = ep.last; if (!l) return;
      p.peakF = Math.max(p.peakF || 0, l.L, l.R); p.peakT = Math.max(p.peakT || 0, ep.phase === 'approach' ? 0 : l.tilt);
      v[0].textContent = `${fmt(l.rise * 100, 1)} cm`;
      v[1].textContent = `${fmt(p.peakT, 1)}°`; v[1].style.color = p.peakT > 15 ? C_RED : '';
      v[2].textContent = `${fmt(p.peakF, 1)} N`; v[2].style.color = p.peakF > ep.obj.max_safe_force_n ? C_RED : '';
      const r = ep.result; v[3].textContent = r ? short(r) : '…';
      v[3].style.color = r ? (r.success ? C_GREEN : C_RED) : '';
    };
  };
  const panes = ['#cmp-a', '#cmp-b'].map((id) => $(id));
  const foots = panes.map((p) => mkFoot($('.duo-foot', p)));
  const home = { pos: [1.1, -0.98, 0.5], target: [0.16, 0.07, 0.0] };
  const ends = new Set();
  const onEnd = (p) => { ends.add(p); if (ends.size === 2) setTimeout(() => { if (ends.size === 2) restartBoth(); }, 2600); };
  const setStatus = (pane, r) => { const s = $('.status', pane); s.className = 'status ' + (r ? (r.success ? 'pass' : 'fail') : ''); s.textContent = r ? (r.success ? 'Holds' : 'Fails') : 'Running'; };
  const players = panes.map((pane, i) => new Player($('.canvas-box', pane), {
    home, onEnd, onFrame: (p) => foots[i](p), onResult: (p, r) => setStatus(pane, r),
  }));
  const restartBoth = () => { ends.clear(); players.forEach((p, i) => { p.peakF = 0; p.peakT = 0; setStatus(panes[i], null); p.restart(); }); };
  let cur = CASES[0];
  const chips = $('#cmp-cases');
  chips.innerHTML = CASES.map((c, i) => `<button class="chip${i ? '' : ' on'}" data-id="${c.id}">${esc(c.short)}</button>`).join('');
  const detail = $('#cmp-detail');
  const show = () => {
    players[0].spec = { obj: cur.object, params: cur.naive_params }; players[1].spec = { obj: cur.object, params: k2params(cur) };
    restartBoth();
    $('.src', panes[0]).textContent = cur.source;
    $('.src', panes[1]).textContent = cur.k2 ? 'Re-planned by K2 Horizon' : 'No repair yet';
    const k = cur.k2, b = cur.before, a = cur.after;
    const rows = Object.keys(PNAME).map((p) => { const x = cur.naive_params[p], y = k2params(cur)[p], ch = Math.abs(x - y) > 1e-9;
      return `<div class="diff-row"><span>${PNAME[p][0]}</span><span class="nv">${pv(p, x)}</span><span class="kv${ch ? ' ch' : ''}">${pv(p, y)}</span></div>`; }).join('');
    const T = (s, key, mul, dec, unit) => (s && s.telemetry && s.telemetry[key] !== undefined ? `${fmt(s.telemetry[key] * mul, dec)}${unit === '°' ? '' : ' '}${unit}` : '—');
    const tele = [
      ['Lift', T(b, 'object_rise_m', 100, 1, 'cm'), T(a, 'object_rise_m', 100, 1, 'cm')],
      ['Tilt', T(b, 'max_tilt_during_lift_deg', 1, 1, '°'), T(a, 'max_tilt_during_lift_deg', 1, 1, '°')],
      ['Peak Force', T(b, 'max_finger_contact_force_n', 1, 1, 'N'), T(a, 'max_finger_contact_force_n', 1, 1, 'N')],
      ['Verdict', short(b), a ? short(a) : '—'],
    ];
    const vc = (n, x) => (n !== 'Verdict' ? '' : x === 'Holds' ? 'ok-c' : 'bad-c');
    detail.innerHTML = `<article class="ccard"><div class="ccard-h"><div><h3>What K2 changed</h3><div class="sub">${esc(cur.story)}</div></div></div>
        <div class="diff"><div class="diff-row diff-head"><span>Parameter</span><span class="nv">Naive</span><span class="kv">K2</span></div>${rows}</div>
        ${k ? `<p class="diag">${esc(crispDiag(cur))}</p>
        <details class="trace"><summary>K2's full reasoning</summary><pre class="thin-scroll">${esc(k.diagnosis)}${k.reasoning ? '\n\n' + esc(k.reasoning) : ''}</pre></details>` : ''}</article>
      <article class="ccard"><div class="ccard-h"><div><h3>What the physics says</h3><div class="sub">Same simulation, before and after.</div></div><span class="status ${a && a.success ? 'pass' : 'fail'}">${a && a.success ? 'Repaired' : 'Failed'}</span></div>
        <div class="diff"><div class="tele-row diff-head"><span>Outcome</span><span>Naive</span><span>K2</span></div>${tele.map(([n, x, y]) => `<div class="tele-row"><span>${n}</span><span class="${vc(n, x)}">${esc(x)}</span><span class="${vc(n, y)}" style="font-weight:600">${esc(y)}</span></div>`).join('')}</div></article>`;
  };
  chips.addEventListener('click', (e) => { const b = e.target.closest('.chip'); if (!b) return; $$('.chip', chips).forEach((x) => x.classList.toggle('on', x === b)); cur = byId(b.dataset.id); show(); });
  $('#cmp-replay').addEventListener('click', restartBoth);
  show();
  $('#cmp-sum').innerHTML = `<div><b class="bad-c">${nNaivePass}/${nCases}</b><span>naive grasps hold</span></div><div><b class="ok-c">${nRepaired}/${nCases}</b><span>K2 repairs hold</span></div><div><b>~${latMean.toFixed(0)} s</b><span>per repair</span></div>`;
  window.GripLab.compare = { players, select: (id) => { const b = $(`#cmp-cases .chip[data-id="${id}"]`); if (b) b.click(); }, restartBoth };
}

/* ------------------------------------------------------------------ loop diagram */
function initLoop() {
  const S = [
    { t: 'Simulate', s: 'MuJoCo', p: 'MuJoCo steps the arm, gripper and object 500 times a second.', spec: [['500 Hz', 'physics rate'], ['6-DoF', 'robot arm']] },
    { t: 'Diagnose', s: 'Telemetry', p: 'Contact force, tilt and slip pinpoint exactly how the grasp failed.', spec: [['4', 'failure checks'], ['Live', 'contact forces']] },
    { t: 'Synthesize', s: 'K2 Horizon', p: 'K2 Horizon reasons about the physical cause and returns a better grasp.', spec: [['5', 'grasp parameters'], [`~${latMean.toFixed(0)} s`, 'per repair']] },
    { t: 'Verify', s: 'Same physics', p: 'The new grasp re-runs in the same simulation — only a hold counts.', spec: [[`${nRepaired}/${nCases}`, 'repairs hold'], ['100%', 'verified in sim']] },
  ];
  const pos = [[160, 120], [440, 120], [440, 360], [160, 360]];
  $('#loop-svg').innerHTML = `<svg viewBox="0 0 600 480" role="img" aria-label="GripLab closed loop">
    <defs><marker id="ah" markerWidth="10" markerHeight="10" refX="7" refY="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#86868B"/></marker></defs>
    <path id="loop-path" d="M160,120 L440,120 L440,360 L160,360 Z" fill="none" stroke="#D2D2D7" stroke-width="2" stroke-dasharray="6 7"/>
    <path d="M300,120 l1,0" stroke="#86868B" marker-end="url(#ah)"/><path d="M440,240 l0,1" stroke="#86868B" marker-end="url(#ah)"/><path d="M300,360 l-1,0" stroke="#86868B" marker-end="url(#ah)"/><path d="M160,240 l0,-1" stroke="#86868B" marker-end="url(#ah)"/>
    <text x="300" y="232" text-anchor="middle" font-size="15" font-weight="600" fill="#1D1D1F">closed loop</text>
    <text x="300" y="254" text-anchor="middle" font-size="12" fill="#6E6E73">500 Hz physics · ~${latMean.toFixed(0)} s reasoning</text>
    ${S.map((s, i) => { const [x, y] = pos[i];
      return `<g class="lnode" data-i="${i}" tabindex="0" role="button" aria-label="${esc(s.t)}"><rect x="${x - 108}" y="${y - 46}" width="216" height="92" rx="22" fill="#fff" stroke="#D2D2D7" stroke-width="1.5"/>
      <text x="${x}" y="${y - 10}" text-anchor="middle" font-size="11" font-weight="600" fill="#0071E3">${i + 1} · ${esc(s.s.toUpperCase())}</text>
      <text x="${x}" y="${y + 18}" text-anchor="middle" font-size="22" font-weight="600" fill="#1D1D1F">${esc(s.t)}</text></g>`; }).join('')}
    <circle id="loop-dot" r="7" fill="#0071E3" stroke="#fff" stroke-width="3" pointer-events="none"/></svg>`;
  const det = $('#loop-detail'); let sel = 0, auto = true;
  const show = (i) => {
    sel = i; const s = S[i];
    $$('.lnode').forEach((g, j) => { const r = $('rect', g); r.setAttribute('fill', j === i ? '#1D1D1F' : '#fff'); r.setAttribute('stroke', j === i ? '#1D1D1F' : '#D2D2D7');
      $$('text', g).forEach((t, k) => t.setAttribute('fill', j === i ? (k === 0 ? '#4BA3FF' : '#fff') : (k === 0 ? '#0071E3' : '#1D1D1F'))); });
    det.innerHTML = `<div class="loop-tabs">${S.map((x, j) => `<button class="chip${j === i ? ' on' : ''}" data-i="${j}">${j + 1}</button>`).join('')}</div><div class="step">Step ${i + 1} of 4 · ${esc(s.s)}</div><h3>${esc(s.t)}</h3><p>${esc(s.p)}</p><div class="spec">${s.spec.map(([a, b]) => `<div><b>${esc(a)}</b>${esc(b)}</div>`).join('')}</div>`;
    $$('.loop-tabs .chip', det).forEach((b) => b.addEventListener('click', () => { auto = false; show(+b.dataset.i); }));
  };
  $$('.lnode').forEach((g) => { g.addEventListener('click', () => { auto = false; show(+g.dataset.i); }); g.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); auto = false; show(+g.dataset.i); } }); });
  show(0);
  const path = $('#loop-path'), dot = $('#loop-dot'), L = path.getTotalLength(), t0 = performance.now();
  const anim = (now) => { const u = (Math.max(0, now - t0) / 9000) % 1; const p = path.getPointAtLength(u * L); dot.setAttribute('cx', p.x); dot.setAttribute('cy', p.y);
    const seg = clamp(Math.floor(u * 4), 0, 3); if (auto && seg !== sel) show(seg); requestAnimationFrame(anim); };
  if (!REDUCED) requestAnimationFrame(anim); else { const p = path.getPointAtLength(0); dot.setAttribute('cx', p.x); dot.setAttribute('cy', p.y); }
  $('#speed-k2').textContent = `${latMin.toFixed(0)}–${latMax.toFixed(0)} s`;
}

/* ------------------------------------------------------------------ playground */
const SERVER = { ok: false, key: false, model: '' };
function initPlayground() {
  const hud = makeHUD($('#pg-hud'));
  const player = new Player($('#pg-box'), { onFrame: (p) => hud(p.ep), home: { pos: [0.98, -0.86, 0.45], target: [0.17, 0.07, 0.03] } });
  const st = { id: CASES[0].id, obj: null, naive: null, before: null };
  const loadPreset = (id) => { const c = byId(id); st.id = id; st.obj = { ...c.object }; st.naive = { ...c.naive_params }; };
  loadPreset(st.id);
  const objs = $('#pg-objs');
  objs.innerHTML = CASES.map((c) => `<button class="chip" data-id="${c.id}">${esc(c.short)}</button>`).join('');
  const SL = [
    { id: 'mass', label: 'Mass', min: 0.05, max: 1.5, step: 0.01, get: (o) => o.mass_kg, set: (o, v) => o.mass_kg = v, f: (v) => `${v.toFixed(2)} kg` },
    { id: 'mu', label: 'Friction μ', min: 0.1, max: 1.0, step: 0.01, get: (o) => o.friction_mu, set: (o, v) => o.friction_mu = v, f: (v) => v.toFixed(2) },
    { id: 'com', label: 'CoM offset', min: -6, max: 6, step: 0.1, get: (o) => o.com_offset_x_m * 100, set: (o, v) => o.com_offset_x_m = +(v / 100).toFixed(4), f: (v) => `${v >= 0 ? '+' : ''}${v.toFixed(1)} cm` },
    { id: 'crush', label: 'Fragile limit', min: 4, max: 60, step: 1, get: (o) => o.max_safe_force_n, set: (o, v) => o.max_safe_force_n = v, f: (v) => `${v.toFixed(0)} N` },
  ];
  $('#pg-sliders').innerHTML = '<h4>Customize the object</h4>' + SL.map((s) => `<div class="sl-row"><label for="sl-${s.id}"><span>${s.label}</span><b id="slv-${s.id}"></b></label><input type="range" id="sl-${s.id}" min="${s.min}" max="${s.max}" step="${s.step}"></div>`).join('');
  const fill = (e) => e.style.setProperty('--p', ((e.value - e.min) / (e.max - e.min) * 100) + '%');
  const showXML = () => { $('#pg-mjcf').textContent = G.objectXML(st.obj).replace(/\n\s+/g, '\n  '); };
  const syncUI = () => {
    $$('.chip', objs).forEach((b) => b.classList.toggle('on', b.dataset.id === st.id));
    SL.forEach((s) => { const e = $('#sl-' + s.id), v = s.get(st.obj); e.value = v; fill(e); $('#slv-' + s.id).textContent = s.f(+v); });
    showXML();
  };
  const out = $('#pg-out');
  const verdict = (r) => `<div class="fcodes"><span class="${r.success ? 'ok' : ''}">${r.success ? 'Holds · carried to the target' : esc(FAIL_TEXT[r.failure] || short(r))}</span></div>`;
  const rebuild = () => {               // rebuild the object model, run the naive grasp, then replay it live
    st.before = G.runEpisode(mj, st.obj, st.naive);
    player.load(st.obj, st.naive);
    $('#pg-sub').textContent = objLine(st.obj);
    out.innerHTML = `<h4>${st.before.success ? 'This grasp still holds.' : 'The naive grasp fails.'}</h4>${verdict(st.before)}<p style="color:var(--ink2)">${st.before.success ? 'Lower the friction, shift the CoM or drop the fragile limit until it breaks.' : 'Now let K2 repair it.'}</p>`;
  };
  let tmr = 0;
  SL.forEach((s) => { const e = $('#sl-' + s.id);
    e.addEventListener('input', () => { s.set(st.obj, +e.value); fill(e); $('#slv-' + s.id).textContent = s.f(+e.value); showXML(); clearTimeout(tmr); tmr = setTimeout(rebuild, 260); }); });
  objs.addEventListener('click', (e) => { const b = e.target.closest('.chip'); if (!b) return; loadPreset(b.dataset.id); syncUI(); rebuild(); });
  $('#pg-reset').addEventListener('click', () => { loadPreset(st.id); syncUI(); rebuild(); });
  $('#pg-test').addEventListener('click', () => player.load(st.obj, st.naive));
  const diffTable = (p) => `<div class="diff" style="background:var(--band)"><div class="diff-row diff-head"><span>Parameter</span><span class="nv">Naive</span><span class="kv">K2</span></div>${Object.keys(PNAME).map((k) => { const a = st.naive[k], b = +p[k], ch = Math.abs(a - b) > 1e-9; return `<div class="diff-row"><span>${PNAME[k][0]}</span><span class="nv">${pv(k, a)}</span><span class="kv${ch ? ' ch' : ''}">${pv(k, b)}</span></div>`; }).join('')}</div>`;
  const showRepair = (diag, params, after, reasoning) => {
    player.load(st.obj, params);
    out.innerHTML = `<h4>K2 repair · ${after.success ? '<span class="ok-c">Holds</span>' : '<span class="bad-c">Still fails</span>'}</h4>
      ${diag ? `<p>${esc(diag)}</p>` : ''}${diffTable(params)}${verdict(after)}
      ${reasoning ? `<details class="trace" style="background:var(--band)"><summary>K2's full reasoning</summary><pre class="thin-scroll">${esc(reasoning)}</pre></details>` : ''}`;
  };
  // Offline: replay K2's saved repair for this preset on the current object, re-run in this tab's physics.
  const offlineRepair = () => {
    const c = byId(st.id); if (!c.k2) return;
    const after = G.runEpisode(mj, st.obj, c.k2.repaired_params);
    showRepair(after.success ? crispDiag(c) : 'K2’s saved repair was made for the original object. Connect live K2 to repair this one.', c.k2.repaired_params, after, '');
  };
  // ---- live K2 through the local proxy; the browser re-runs every proposal in MuJoCo
  const kbtn = $('#pg-k2'), keyIn = $('#pg-key'), status = $('#pg-k2-status');
  const setStatus = () => {
    $('#pg-keywrap').style.display = SERVER.ok && !SERVER.key ? '' : 'none';
    status.innerHTML = SERVER.ok && SERVER.key ? '<span class="k2dot on"></span>Live K2 ready'
      : SERVER.ok ? '<span class="k2dot"></span>Enter a K2 key to go live' : '<span class="k2dot"></span>Offline demo mode';
  };
  fetch('api/health', { cache: 'no-store' }).then((r) => (r.ok ? r.json() : null)).then((j) => { if (j && j.ok) Object.assign(SERVER, { ok: true, key: !!j.k2_key_available, model: j.model }); setStatus(); }).catch(() => setStatus());
  setStatus();
  let busy = false;
  kbtn.addEventListener('click', async () => {
    if (busy) return;
    if (!st.before) rebuild();
    const before = st.before;
    if (before.success) { out.innerHTML = `<h4>Nothing to repair yet.</h4><p style="color:var(--ink2)">This grasp holds. Break it first — lower the friction, shift the CoM or drop the fragile limit.</p>`; return; }
    const key = keyIn.value.trim();
    if (!SERVER.ok) { offlineRepair(); return; }
    if (!SERVER.key && !key) { out.innerHTML = `<h4>Enter a K2 key.</h4><p style="color:var(--ink2)">Add a key above to run a live repair.</p>`; return; }
    busy = true; kbtn.disabled = true; const t0 = performance.now();
    const render = (head) => { out.innerHTML = `<h4>${head}</h4>`; };
    render(`<span class="spin"></span> K2 is diagnosing the failure… <span class="timer" id="pg-timer">0.0 s</span>`);
    const tick = setInterval(() => { const e = $('#pg-timer'); if (e) e.textContent = ((performance.now() - t0) / 1000).toFixed(1) + ' s'; }, 100);
    const previous = [];
    try {
      let final = null, last = null, err = '';
      for (let attempt = 1; attempt <= 3 && !final; attempt++) {
        const h = { 'Content-Type': 'application/json' }; if (key) h['X-K2-Api-Key'] = key;
        const failed = { ...before }; delete failed.trace;
        const r = await fetch('api/repair', { method: 'POST', headers: h, body: JSON.stringify({ title: `Custom ${st.obj.name}`, object: st.obj, naive_params: st.naive, failed, previous_attempts: previous }) });
        const j = await r.json().catch(() => ({}));
        if (!r.ok || !j.ok) { err = j.error || 'HTTP ' + r.status; console.warn('K2 repair:', err); if (r.status === 401 || r.status >= 500 && r.status !== 502) break; continue; }
        const k2 = j.k2, params = k2.repaired_params;
        const after = G.runEpisode(mj, st.obj, params);           // verified here, in this tab's MuJoCo
        last = { k2, params, after };
        if (after.success) final = last;
        else { previous.push({ repaired_params: params, mujoco_failure: after.failure, detail: after.detail, telemetry: after.telemetry }); render(`<span class="spin"></span> Refining the grasp… <span class="timer" id="pg-timer"></span>`); }
      }
      const res = final || last;
      if (!res) throw new Error(err || 'no usable reply');
      const k2 = res.k2;
      showRepair(firstSentence(k2.diagnosis), res.params, res.after, [k2.diagnosis, ...(k2.changes_summary || []).map((x) => '• ' + x), k2.reasoning || ''].filter(Boolean).join('\n\n'));
    } catch (e) {
      console.warn('K2 repair failed:', e);
      out.innerHTML = `<h4 class="bad-c">Live K2 is unavailable right now.</h4><p style="color:var(--ink2)">Please try again in a moment.</p>`;
    } finally { clearInterval(tick); busy = false; kbtn.disabled = false; }
  });
  syncUI(); rebuild();
  window.GripLab.playground = { player, st, rebuild, set(id, v) { const s = SL.find((x) => x.id === id); s.set(st.obj, v); syncUI(); rebuild(); }, select(id) { const b = $(`#pg-objs .chip[data-id="${id}"]`); if (b) b.click(); } };
}

/* ------------------------------------------------------------------ table + FAQ */
function initTable() {
  const rows = [
    ['Grasp', 'Copied from another gripper', 'Re-planned by K2 Horizon'],
    ['Physics', 'Assumed to transfer', 'Real rigid-body contact, simulated live'],
    ['Off-centre weight', 'Tumbles in the fingers', 'Grip moved onto the centre of mass'],
    ['Fragile glass', 'Squeezed past its limit', 'Grip tuned between slip and crush'],
    ['Tight clearance', 'Knocks the object over', 'Wider approach, new grasp height'],
    ['Verification', 'None', 'Every fix re-run in the same physics'],
    ['Result', `${nNaivePass} of ${nCases} hold`, `${nRepaired} of ${nCases} hold`],
    ['Explainability', 'No diagnosis', 'A clear physical diagnosis'],
  ];
  const mk = (v) => (v ? '<span class="mk y"></span>' : '<span class="mk n"></span>');
  $('#ctable tbody').innerHTML = rows.map((r) => `<tr><td>${r[0]}</td><td>${mk(0)}${esc(r[1])}</td><td class="k2c">${mk(1)}${esc(r[2])}</td></tr>`).join('');
}
function initFAQ() {
  const Q = [
    ['Is this real physics or an animation?', `<p>Real physics. MuJoCo — the simulator used across robotics research — runs right in this tab, 500 steps per simulated second. Every pose, contact and force arrow comes straight from the simulation.</p>`],
    ['How does K2 Horizon fix a failed grasp?', `<p>It reads what the simulation measured — contact force, tilt and slip — works out the physical cause, and returns a new grasp: position, height, grip force, lift speed and finger opening. The fix counts only once it holds in the same physics.</p>`],
    ['How is success judged?', `<p>The object must reach the target and stay there, tilt less than 15°, slip less than 2 cm, and never be squeezed past its fragile limit.</p>`],
    ['Can I test my own object?', `<p>Yes. In the <a href="#playground">Playground</a>, change mass, friction, centre of mass or fragility, run the grasp, and let K2 repair it.</p>`],
  ];
  const list = $('#faq-list'); list.innerHTML = Q.map(([q, a]) => `<details><summary>${q}</summary><div class="ans">${a}</div></details>`).join('');
  const btn = $('#faq-all');
  btn.addEventListener('click', () => { const ds = $$('details', list); const open = !ds.every((d) => d.open); ds.forEach((d) => d.open = open); btn.textContent = open ? 'Collapse all' : 'Expand all'; });
  list.addEventListener('toggle', () => { btn.textContent = $$('details', list).every((d) => d.open) ? 'Collapse all' : 'Expand all'; }, true);
}

/* ------------------------------------------------------------------ boot */
async function boot() {
  window.GripLab = { t0: performance.now(), G };
  const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } }), { threshold: 0.12 });
  $$('.reveal').forEach((e) => io.observe(e));
  const setLoading = (t) => $$('.loading .ltext').forEach((e) => e.textContent = t);
  try {
    const [data, m] = await Promise.all([
      fetch('data/griplab_runs.json', { cache: 'no-store' }).then((r) => { if (!r.ok) throw new Error('data/griplab_runs.json: HTTP ' + r.status); return r.json(); }),
      loadMuJoCo(),
    ]);
    D = data; mj = m; window.GripLab.mj = mj; window.GripLab.data = D;
  } catch (e) {
    console.error(e); setLoading('Physics could not start in this browser.'); $$('.loading .spin').forEach((s) => s.remove()); return;
  }
  prepData();
  initHero(); initHighlights(); initCompare(); initLoop(); initPlayground(); initTable(); initFAQ();
  fillStats();
  $$('.loading').forEach((e) => e.classList.add('hide'));
  window.GripLab.ready = true;
  requestAnimationFrame(loop);
}
boot();
