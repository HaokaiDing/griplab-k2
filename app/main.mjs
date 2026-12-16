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
  grasp_offset_x_m: ['grasp_offset_x', 100, 'cm', 1], grasp_height_m: ['grasp_height', 100, 'cm', 1],
  grip_force_n: ['grip_force', 1, 'N', 1], lift_accel_mps2: ['lift_accel', 1, 'm/s²', 1], pregrasp_opening_m: ['pregrasp_opening', 100, 'cm', 1],
};
const pv = (k, v) => { const [, m, u, d] = PNAME[k]; return `${fmt(v * m, d)} ${u}`; };
const PHASES = [['approach', 'Approach'], ['descend', 'Descend'], ['close', 'Close'], ['lift', 'Lift'], ['transport', 'Transport'], ['hold', 'Hold']];
const FAIL_TEXT = {
  APPROACH_KNOCKOVER: 'Fingers hit the object on the way down',
  SLIP_DROP: 'Object slid out of the fingers',
  TIP_TUMBLE: 'Object tumbled inside the grasp',
  FORCE_LIMIT_EXCEEDED: 'Squeezed past the fragile limit',
  TIMEOUT: 'Episode did not settle',
};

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
    this.verdict = box.querySelector('.verdict'); this.engine = box.querySelector('.engine');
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
    v.querySelector('b').textContent = r.success ? 'SUCCESS · held at the target' : `${r.failure} · ${FAIL_TEXT[r.failure] || ''}`;
    v.querySelector('small').textContent = `${r.detail} — t = ${r.t.toFixed(2)} s, measured live in mjData.`;
    if (this.o.onResult) this.o.onResult(this, r);
  }
  ui() {
    const ep = this.ep; if (!ep) return;
    if (this.phaseEl) {
      const idx = PHASES.findIndex(([k]) => k === ep.phase);
      $$('span', this.phaseEl).forEach((s, i) => { s.className = i === idx && !this.ended ? 'on' : i < idx || (this.ended && i <= idx) ? 'done' : ''; });
    }
    if (this.engine) this.engine.textContent = `MuJoCo WASM · mj_step × ${Math.round(ep.t / G.TIMESTEP).toLocaleString()} · t ${ep.t.toFixed(2)} s · ncon ${ep.d.ncon}`;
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
  { k: 'Object lift', f: (e) => (e.last ? e.last.rise * 100 : 0), u: 'cm', d: 1, ok: (v) => v > -0.5, need: 'goal 15 cm' },
  { k: 'Tilt', f: (e) => (e.last ? e.last.tilt : 0), u: '°', d: 1, ok: (v) => v < 15, need: 'limit 15°' },
  { k: 'Finger force', f: (e) => (e.last ? Math.max(e.last.L, e.last.R) : 0), u: 'N', d: 1, ok: (v, e) => v <= e.obj.max_safe_force_n, need: (e) => `limit ${e.obj.max_safe_force_n} N` },
  { k: 'Slip', f: (e) => (e.last ? e.last.slip * 100 : 0), u: 'cm', d: 2, ok: (v) => v < 2, need: 'limit 2 cm' },
  { k: 'Pad contacts', f: (e) => (e.last ? e.last.ncon : 0), u: '', d: 0, ok: () => true, need: (e) => `ncon ${e.d.ncon}` },
  { k: 'Sim time', f: (e) => e.t, u: 's', d: 2, ok: () => true, need: (e) => `${Math.round(e.t / G.TIMESTEP).toLocaleString()} mj_step` },
];
function makeHUD(el) {
  el.innerHTML = HUD_DEF.map((d) => `<div><div class="k"><span>${d.k}</span><span class="tag"></span></div><div class="v live"></div><div class="need"></div></div>`).join('');
  const cells = $$(':scope > div', el);
  return (ep) => {
    HUD_DEF.forEach((d, i) => {
      const c = cells[i], v = d.f(ep), ok = d.ok(v, ep);
      const tg = $('.tag', c); if (i < 4) { tg.className = 'tag ' + (ok ? 'ok' : 'bad'); tg.textContent = ok ? 'OK' : 'OVER'; } else tg.textContent = '';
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
let CASES, SUM, byId, ok, lat, latMin, latMax, latMean, tokOf, totalTok, nCases, nRepaired, nFirst, nNaivePass;
function prepData() {
  CASES = D.cases; SUM = D.summary; byId = (id) => CASES.find((c) => c.id === id);
  ok = CASES.filter((c) => c.after && c.after.success);
  lat = ok.map((c) => c.k2.latency_s); latMin = Math.min(...lat); latMax = Math.max(...lat); latMean = lat.reduce((a, b) => a + b, 0) / Math.max(1, lat.length);
  tokOf = (c) => (c.k2 && c.k2.usage && c.k2.usage.total_tokens) || 0; totalTok = ok.reduce((a, c) => a + tokOf(c), 0);
  nCases = CASES.length; nRepaired = ok.length; nFirst = CASES.filter((c) => c.first_try).length; nNaivePass = CASES.filter((c) => c.before.success).length;
}
const k2params = (c) => (c.k2 ? c.k2.repaired_params : c.naive_params);
const attemptLine = (a) => {
  if (a.after) return `<span class="badge ${a.after.success ? 'green' : 'red'}">#${a.attempt} · ${a.after.success ? 'SUCCESS in MuJoCo' : esc(a.after.failure)}</span><span>${a.latency_s.toFixed(2)} s · ${(a.usage.total_tokens || 0).toLocaleString()} tokens · finish_reason ${esc(a.finish_reason)}</span>`;
  return `<span class="badge gray">#${a.attempt} · rejected</span><span>${a.latency_s ? a.latency_s.toFixed(2) + ' s · ' : ''}${esc(a.error || '')}</span>`;
};

/* ------------------------------------------------------------------ hero */
function initHero() {
  $('#hero-tail').textContent = `K2 repairs it in real MuJoCo.`;
  const hud = makeHUD($('#hero-hud'));
  const player = new Player($('#hero-box'), { loop: true, onFrame: (p) => hud(p.ep), home: { pos: [0.98, -0.86, 0.45], target: [0.17, 0.07, 0.03] } });
  let cur = CASES[0], mode = 'naive';
  const chips = $('#hero-cases');
  chips.innerHTML = CASES.map((c, i) => `<button class="chip${i ? '' : ' on'}" role="tab" data-id="${c.id}"><span class="dot"></span>${esc(c.title)}</button>`).join('');
  const update = () => {
    player.load(cur.object, mode === 'k2' ? k2params(cur) : cur.naive_params);
    $$('.chip .dot', chips).forEach((d) => d.style.background = mode === 'k2' ? C_GREEN : C_RED);
    const o = cur.object;
    $('#hero-sub').textContent = `${o.name} · ${o.mass_kg} kg · μ ${o.friction_mu} · CoM ${o.com_offset_x_m >= 0 ? '+' : ''}${fmt(o.com_offset_x_m * 100, 1)} cm${o.max_safe_force_n < 38 ? ` · fragile ${o.max_safe_force_n} N` : ''}`;
    const k = $('#hero-k2');
    if (mode === 'naive') {
      k.innerHTML = `<span class="badge red">${esc(cur.before.failure)}</span><span>Parameters tuned on <b style="color:var(--ink);font-weight:500">${esc(cur.source)}</b>, transferred unchanged: ${Object.keys(PNAME).map((p) => `${PNAME[p][0]} ${pv(p, cur.naive_params[p])}`).join(' · ')}.</span>`;
    } else if (cur.k2) {
      k.innerHTML = `<span class="badge">K2 Horizon · ${cur.k2.latency_s.toFixed(2)} s · ${tokOf(cur).toLocaleString()} tokens</span><span><q>${esc(cur.k2.diagnosis)}</q></span>`;
    } else k.innerHTML = `<span class="badge gray">no successful K2 repair recorded</span>`;
  };
  chips.addEventListener('click', (e) => { const b = e.target.closest('.chip'); if (!b) return; $$('.chip', chips).forEach((x) => x.classList.toggle('on', x === b)); cur = byId(b.dataset.id); update(); });
  initSeg($('#hero-mode'), (m) => { mode = m; update(); });
  $('#hero-replay').addEventListener('click', () => player.restart());
  const vb = $('#hero-vec'); vb.addEventListener('click', () => { player.viewer.showForces = !player.viewer.showForces; vb.classList.toggle('on', player.viewer.showForces); vb.setAttribute('aria-pressed', player.viewer.showForces); });
  update();
  $('#callout-b').textContent = `${nNaivePass} / ${nCases} naive transfers survive MuJoCo. ${nRepaired} / ${nCases} K2 repairs hold.`;
  $('#callout-s').textContent = `Real K2 Horizon runs · ${nFirst}/${nCases} first try · ${latMin.toFixed(1)}–${latMax.toFixed(1)} s per repair.`;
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
    <text x="${X(ft) + 6}" y="${T + 14}" font-size="11" fill="${C_RED}">${esc(c.before.failure)} @ ${ft.toFixed(2)} s</text>
    <text x="${L}" y="${H - 8}" font-size="11" fill="#86868B">0 s</text><text x="${W - R}" y="${H - 8}" font-size="11" fill="#86868B" text-anchor="end">${tmax.toFixed(1)} s · sim time</text>
    <g font-size="12" font-weight="600"><circle cx="${L + 14}" cy="${T + 12}" r="5" fill="${C_RED}"/><text x="${L + 24}" y="${T + 16}" fill="#1D1D1F">naive ${c.naive_params.grip_force_n} N</text>
    <circle cx="${L + 140}" cy="${T + 12}" r="5" fill="${C_BLUE}"/><text x="${L + 150}" y="${T + 16}" fill="#1D1D1F">K2 ${k2params(c).grip_force_n} N</text></g>
  </svg>`;
}
function initHighlights() {
  const cards = [];
  cards.push(`<div class="hcard"><h3>${nRepaired} of ${nCases} transfer failures repaired<br><span>and re-verified in real MuJoCo.</span></h3><div class="viz" style="flex-direction:column;gap:26px"><div class="big-num">${nRepaired}/${nCases}</div><div class="mini-cases" style="grid-template-columns:repeat(${nCases},minmax(0,1fr))">${CASES.map((c) => `<div><span class="badge ${c.after && c.after.success ? 'green' : 'red'}">${c.after && c.after.success ? 'HOLDS' : 'FAILED'} · try ${c.attempts_used}</span><b>${esc(c.short)}</b><span style="color:var(--ink2)">${esc(c.before.failure.toLowerCase().replace(/_/g, ' '))} → fixed</span></div>`).join('')}</div></div><div class="foot">Each repair is judged by the same MuJoCo episode: carried to the green pad, held ≥ 0.8 s, tilt &lt; 15°, finger force under the fragile limit.</div></div>`);
  const maxL = Math.ceil(Math.max(...CASES.flatMap((c) => c.attempts.map((a) => a.latency_s || 0))) + 1);
  cards.push(`<div class="hcard"><h3>${latMin.toFixed(0)}–${latMax.toFixed(0)} seconds<br><span>per successful K2 diagnosis.</span></h3><div class="viz"><div class="lat-chart">${CASES.map((c) => `<div class="lat-row"><span>${esc(c.short)}</span><div class="t"><i data-w="${c.k2 ? c.k2.latency_s / maxL * 100 : 0}"></i></div><span class="n">${c.k2 ? c.k2.latency_s.toFixed(1) + ' s' : '—'}</span></div>`).join('')}<div class="lat-row" style="color:var(--ink2)"><span>Tokens</span><span>${CASES.map((c) => tokOf(c).toLocaleString()).join(' · ')}</span><span class="n">${(totalTok / 1000).toFixed(1)}k</span></div></div></div><div class="foot">Wall-clock latency of the accepted live K2 Horizon call (<code>reasoning_effort: "medium"</code>, <code>json_object</code>, <code>max_tokens 8000</code>). Replies cut off before <code>finish_reason: "stop"</code> are rejected and retried — ${CASES.reduce((a, c) => a + c.attempts.filter((x) => !x.after).length, 0)} were, all listed under Compare.</div></div>`);
  const bk = byId('beaker');
  if (bk && bk.before.trace && bk.after) cards.push(`<div class="hcard"><h3>Fragile glass, measured.<br><span>Finger force straight from mjData.</span></h3><div class="viz">${forceChart(bk)}</div><div class="foot">Max finger normal force (efc_force, 30 ms low-pass) over the whole episode. The naive ${bk.naive_params.grip_force_n} N squeeze crosses the ${bk.object.max_safe_force_n} N limit while closing; K2's ${k2params(bk).grip_force_n} N peaks at ${bk.after.telemetry.max_finger_contact_force_n} N and still lifts the beaker 15 cm.</div></div>`);
  const steps = CASES.reduce((a, c) => a + (c.before.mj_steps_total || 0) + c.attempts.reduce((s, x) => s + (x.after ? x.after.mj_steps_total || 0 : 0), 0), 0);
  cards.push(`<div class="hcard"><h3>Real physics, not animation.<br><span>MuJoCo 3 compiled to WebAssembly.</span></h3><div class="viz" style="flex-direction:column;gap:22px"><div class="stats" id="mj-stats"><div><b>…</b><span>loading model</span></div></div></div><div class="foot">The I2RT YAM MJCF (mjlab asset zoo, Apache-2.0) with position servos, a force-limited crank gripper and ${steps.toLocaleString()} recorded <code>mj_step</code> calls behind the benchmark above.</div></div>`);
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
  if (el) el.innerHTML = [[m.nq, 'qpos (6 arm + 2 finger + 7 free)'], [m.nu, 'actuators (6 servos + gripper)'], [m.ngeom, 'geoms'], [verts.toLocaleString(), 'mesh vertices'],
    [m.nbody, 'bodies'], [`${(G.TIMESTEP * 1000).toFixed(0)} ms`, 'timestep (500 Hz)'], ['elliptic', 'friction cones'], [`${ep.compileMs || '<'} ${Math.round(performance.now() - window.GripLab.t0)} ms`, 'page → physics ready']]
    .map(([a, b]) => `<div><b>${a}</b><span>${b}</span></div>`).join('');
  ep.dispose();
}

/* ------------------------------------------------------------------ compare: two live MuJoCo sims */
function initCompare() {
  const mkFoot = (el) => {
    el.innerHTML = ['Peak finger force', 'Max tilt', 'Object lift', 'Verdict'].map((k) => `<div><div class="k">${k}</div><div class="v"></div></div>`).join('');
    const v = $$('.v', el);
    return (p) => {
      const ep = p.ep, l = ep.last; if (!l) return;
      p.peakF = Math.max(p.peakF || 0, l.L, l.R); p.peakT = Math.max(p.peakT || 0, ep.phase === 'approach' ? 0 : l.tilt);
      v[0].textContent = `${fmt(p.peakF, 1)} N`; v[0].style.color = p.peakF > ep.obj.max_safe_force_n ? C_RED : '';
      v[1].textContent = `${fmt(p.peakT, 1)}°`; v[1].style.color = p.peakT > 15 ? C_RED : '';
      v[2].textContent = `${fmt(l.rise * 100, 1)} cm`;
      const r = ep.result; v[3].textContent = r ? (r.success ? 'SUCCESS' : r.failure.replace(/_/g, ' ')) : '…';
      v[3].style.color = r ? (r.success ? C_GREEN : C_RED) : ''; v[3].style.fontSize = r && !r.success ? '13px' : '';
    };
  };
  const panes = ['#cmp-a', '#cmp-b'].map((id) => $(id));
  const foots = panes.map((p) => mkFoot($('.duo-foot', p)));
  const home = { pos: [1.1, -0.98, 0.5], target: [0.16, 0.07, 0.0] };
  const ends = new Set();
  const onEnd = (p) => { ends.add(p); if (ends.size === 2) setTimeout(() => { if (ends.size === 2) restartBoth(); }, 2600); };
  const setStatus = (pane, r) => { const s = $('.status', pane); s.className = 'status ' + (r ? (r.success ? 'pass' : 'fail') : ''); s.textContent = r ? (r.success ? 'SUCCESS' : 'FAIL') : 'running'; };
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
    $('.src', panes[0]).textContent = `from ${cur.source}`;
    $('.src', panes[1]).textContent = cur.k2 ? `attempt ${cur.attempts_used} · ${cur.k2.latency_s.toFixed(2)} s · ${tokOf(cur).toLocaleString()} tokens` : 'no accepted repair';
    const k = cur.k2, b = cur.before, a = cur.after;
    const rows = Object.keys(PNAME).map((p) => { const x = cur.naive_params[p], y = k2params(cur)[p], ch = Math.abs(x - y) > 1e-9;
      return `<div class="diff-row"><code>${PNAME[p][0]}</code><span class="nv">${pv(p, x)}</span><span class="kv${ch ? ' ch' : ''}">${pv(p, y)}${ch ? '' : ' <span style="color:var(--ink3);font-weight:400">=</span>'}</span></div>`; }).join('');
    const T = (s, key, mul, dec, unit) => (s && s.telemetry && s.telemetry[key] !== undefined ? `${fmt(s.telemetry[key] * mul, dec)} ${unit}` : '—');
    const tele = [
      ['Result', b.success ? 'SUCCESS' : b.failure, a ? (a.success ? 'SUCCESS' : a.failure) : '—'],
      ['Peak finger force', T(b, 'max_finger_contact_force_n', 1, 1, 'N'), T(a, 'max_finger_contact_force_n', 1, 1, 'N')],
      ['Contact before closing', T(b, 'max_finger_contact_force_before_closing_n', 1, 1, 'N'), T(a, 'max_finger_contact_force_before_closing_n', 1, 1, 'N')],
      ['Max tilt during lift', T(b, 'max_tilt_during_lift_deg', 1, 1, '°'), T(a, 'max_tilt_during_lift_deg', 1, 1, '°')],
      ['Slip through pads', T(b, 'slip_through_pads_m', 100, 2, 'cm'), T(a, 'slip_through_pads_m', 100, 2, 'cm')],
      ['Object lift', T(b, 'object_rise_m', 100, 1, 'cm'), T(a, 'object_rise_m', 100, 1, 'cm')],
      ['mj_step calls', (b.mj_steps_total || 0).toLocaleString(), a ? (a.mj_steps_total || 0).toLocaleString() : '—'],
    ];
    const src = k && k.reasoning_source === 'reasoning_field' ? 'reasoning channel' : 'content before the JSON object';
    detail.innerHTML = `<article class="ccard"><div class="ccard-h"><div><h3>What K2 changed</h3><div class="sub">${esc(cur.title)} · ${esc(cur.story)}</div></div></div>
        <div class="diff"><div class="diff-row diff-head"><span>parameter</span><span class="nv">naive</span><span class="kv">K2 Horizon</span></div>${rows}</div>
        ${k ? `<p class="diag">${esc(k.diagnosis)}</p><ul style="margin:8px 0 0;padding-left:18px;font-size:14px;color:var(--ink2)">${(k.changes_summary || []).map((x) => `<li>${esc(x)}</li>`).join('')}</ul>` : ''}</article>
      <article class="ccard"><div class="ccard-h"><div><h3>What MuJoCo measured</h3><div class="sub">Recorded headless runs of the same episode (Node + the same WASM)</div></div><span class="status ${a && a.success ? 'pass' : 'fail'}">${a && a.success ? 'REPAIRED' : 'FAILED'}</span></div>
        <div class="diff"><div class="tele-row diff-head"><span>mjData telemetry</span><span>naive</span><span>K2</span></div>${tele.map(([n, x, y]) => `<div class="tele-row"><span>${n}</span><span class="${x === 'SUCCESS' ? 'ok-c' : n === 'Result' ? 'bad-c' : ''}">${esc(x)}</span><span class="${y === 'SUCCESS' ? 'ok-c' : n === 'Result' ? 'bad-c' : ''}" style="font-weight:600">${esc(y)}</span></div>`).join('')}</div>
        <div class="attempts">${cur.attempts.map((x) => `<div>${attemptLine(x)}</div>`).join('')}</div>
        ${k ? `<details class="trace"><summary>Real K2 Horizon reasoning trace <span class="badge gray" style="margin-left:auto">${k.reasoning.length.toLocaleString()} chars</span></summary>
          <div class="trace-note">Unedited ${src} · response <code style="font-size:11px">${esc(k.response_id || '')}</code> · ${esc(k.model)} · finish_reason ${esc(k.finish_reason)}</div>
          <pre class="thin-scroll">${esc(k.reasoning || '(the model returned the JSON object directly)')}</pre></details>` : ''}</article>`;
  };
  chips.addEventListener('click', (e) => { const b = e.target.closest('.chip'); if (!b) return; $$('.chip', chips).forEach((x) => x.classList.toggle('on', x === b)); cur = byId(b.dataset.id); show(); });
  $('#cmp-replay').addEventListener('click', restartBoth);
  show();
  const steps = CASES.reduce((a, c) => a + c.attempts.length, 0);
  $('#cmp-sum').innerHTML = `<div><b class="bad-c">${nNaivePass}/${nCases}</b><span>naive transfers hold</span></div><div><b class="ok-c">${nRepaired}/${nCases}</b><span>K2 repairs hold in MuJoCo</span></div><div><b>${latMean.toFixed(1)} s</b><span>mean accepted K2 latency</span></div><div><b>${steps}</b><span>K2 calls in total, ${nFirst} first-try</span></div>`;
  window.GripLab.compare = { players, select: (id) => { const b = $(`#cmp-cases .chip[data-id="${id}"]`); if (b) b.click(); }, restartBoth };
}

/* ------------------------------------------------------------------ loop diagram */
function initLoop() {
  const bk = byId('beaker') || CASES[0];
  const ptok = Math.round(ok.reduce((a, c) => a + (c.k2.usage.prompt_tokens || 0), 0) / Math.max(1, ok.length));
  const S = [
    { t: 'MuJoCo mj_step at 500 Hz', s: 'Fast loop', p: 'The YAM arm follows min-jerk Cartesian waypoints through damped-least-squares IK; six position servos and the force-limited crank gripper drive data.ctrl, and MuJoCo integrates contacts, friction, gravity and inertia every 2 ms.', spec: [['2 ms', 'timestep'], ['~3,500', 'mj_step per episode']] },
    { t: 'mjData Failure Telemetry', s: 'Interface', p: 'The episode is classified from mjData alone: object pose from qpos, tilt from the free-joint quaternion, slip of the pad anchor in the object frame, and per-finger normal force from efc_force on the finger–object contacts.', code: JSON.stringify({ code: bk.before.failure, detail: bk.before.detail, max_finger_contact_force_n: bk.before.telemetry.max_finger_contact_force_n }, null, 1), spec: [[`~${ptok}`, 'prompt tokens'], ['json_object', 'response format']] },
    { t: 'K2 Horizon 375B Causal Reasoning', s: 'Slow loop', p: 'K2 Horizon attributes the failure to a physical cause — lever arm, friction deficit, crush limit, clearance — and returns five bounded grasp parameters with a one-line diagnosis. It runs only when the fast loop reports a failure.', spec: [[`${latMean.toFixed(1)} s`, 'mean latency (real)'], ['medium', 'reasoning_effort']] },
    { t: 'Re-run in the Same MuJoCo', s: 'Verification', p: "K2's numbers are never trusted. The identical MuJoCo episode re-runs them; only a grasp that reaches the target and holds counts. Otherwise the new telemetry goes back to K2 with the rejected parameters.", spec: [[`${nRepaired}/${nCases}`, 'repairs hold'], [`${CASES.reduce((a, c) => a + c.attempts_used, 0)}`, 'K2 calls used']] },
  ];
  const pos = [[160, 120], [440, 120], [440, 360], [160, 360]];
  $('#loop-svg').innerHTML = `<svg viewBox="0 0 600 480" role="img" aria-label="GripLab closed loop">
    <defs><marker id="ah" markerWidth="10" markerHeight="10" refX="7" refY="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#86868B"/></marker></defs>
    <path id="loop-path" d="M160,120 L440,120 L440,360 L160,360 Z" fill="none" stroke="#D2D2D7" stroke-width="2" stroke-dasharray="6 7"/>
    <path d="M300,120 l1,0" stroke="#86868B" marker-end="url(#ah)"/><path d="M440,240 l0,1" stroke="#86868B" marker-end="url(#ah)"/><path d="M300,360 l-1,0" stroke="#86868B" marker-end="url(#ah)"/><path d="M160,240 l0,-1" stroke="#86868B" marker-end="url(#ah)"/>
    <text x="300" y="232" text-anchor="middle" font-size="15" font-weight="600" fill="#1D1D1F">closed loop</text>
    <text x="300" y="254" text-anchor="middle" font-size="12" fill="#6E6E73">500 Hz physics · ${latMean.toFixed(1)} s reasoning</text>
    ${S.map((s, i) => { const [x, y] = pos[i]; const w = s.t.split(' '), mid = Math.ceil(w.length / 2);
      return `<g class="lnode" data-i="${i}" tabindex="0" role="button" aria-label="${esc(s.t)}"><rect x="${x - 108}" y="${y - 46}" width="216" height="92" rx="22" fill="#fff" stroke="#D2D2D7" stroke-width="1.5"/>
      <text x="${x}" y="${y - 14}" text-anchor="middle" font-size="11" font-weight="600" fill="#0071E3">${i + 1} · ${s.s.toUpperCase()}</text>
      <text x="${x}" y="${y + 6}" text-anchor="middle" font-size="15" font-weight="600" fill="#1D1D1F">${esc(w.slice(0, mid).join(' '))}</text>
      <text x="${x}" y="${y + 25}" text-anchor="middle" font-size="15" font-weight="600" fill="#1D1D1F">${esc(w.slice(mid).join(' '))}</text></g>`; }).join('')}
    <circle id="loop-dot" r="7" fill="#0071E3" stroke="#fff" stroke-width="3" pointer-events="none"/></svg>`;
  const det = $('#loop-detail'); let sel = 0, auto = true;
  const show = (i) => {
    sel = i; const s = S[i];
    $$('.lnode').forEach((g, j) => { const r = $('rect', g); r.setAttribute('fill', j === i ? '#1D1D1F' : '#fff'); r.setAttribute('stroke', j === i ? '#1D1D1F' : '#D2D2D7');
      $$('text', g).forEach((t, k) => t.setAttribute('fill', j === i ? (k === 0 ? '#4BA3FF' : '#fff') : (k === 0 ? '#0071E3' : '#1D1D1F'))); });
    det.innerHTML = `<div class="loop-tabs">${S.map((x, j) => `<button class="chip${j === i ? ' on' : ''}" data-i="${j}">${j + 1}</button>`).join('')}</div><div class="step">Step ${i + 1} of 4 · ${s.s}</div><h3>${esc(s.t)}</h3><p>${esc(s.p)}</p>${s.code ? `<pre class="thin-scroll" style="font-family:var(--mono);font-size:12px;background:var(--band);border-radius:14px;padding:12px 14px;margin:0 0 16px;overflow:auto;letter-spacing:0;white-space:pre-wrap;word-break:break-word">${esc(s.code)}</pre>` : ''}<div class="spec">${s.spec.map(([a, b]) => `<div><b>${esc(a)}</b>${esc(b)}</div>`).join('')}</div>`;
    $$('.loop-tabs .chip', det).forEach((b) => b.addEventListener('click', () => { auto = false; show(+b.dataset.i); }));
  };
  $$('.lnode').forEach((g) => { g.addEventListener('click', () => { auto = false; show(+g.dataset.i); }); g.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); auto = false; show(+g.dataset.i); } }); });
  show(0);
  const path = $('#loop-path'), dot = $('#loop-dot'), L = path.getTotalLength(), t0 = performance.now();
  const anim = (now) => { const u = (Math.max(0, now - t0) / 9000) % 1; const p = path.getPointAtLength(u * L); dot.setAttribute('cx', p.x); dot.setAttribute('cy', p.y);
    const seg = clamp(Math.floor(u * 4), 0, 3); if (auto && seg !== sel) show(seg); requestAnimationFrame(anim); };
  if (!REDUCED) requestAnimationFrame(anim); else { const p = path.getPointAtLength(0); dot.setAttribute('cx', p.x); dot.setAttribute('cy', p.y); }
  $('#speed-k2').textContent = `${latMin.toFixed(1)}–${latMax.toFixed(1)} s`;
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
    { id: 'com', label: 'CoM offset (x)', min: -6, max: 6, step: 0.1, get: (o) => o.com_offset_x_m * 100, set: (o, v) => o.com_offset_x_m = +(v / 100).toFixed(4), f: (v) => `${v >= 0 ? '+' : ''}${v.toFixed(1)} cm` },
    { id: 'crush', label: 'Fragile limit', min: 4, max: 60, step: 1, get: (o) => o.max_safe_force_n, set: (o, v) => o.max_safe_force_n = v, f: (v) => `${v.toFixed(0)} N` },
  ];
  $('#pg-sliders').innerHTML = '<h4>Rewrite the object MJCF</h4>' + SL.map((s) => `<div class="sl-row"><label for="sl-${s.id}"><span>${s.label}</span><b id="slv-${s.id}"></b></label><input type="range" id="sl-${s.id}" min="${s.min}" max="${s.max}" step="${s.step}"></div>`).join('') + '<div class="k2-status" id="pg-naive"></div>';
  const fill = (e) => e.style.setProperty('--p', ((e.value - e.min) / (e.max - e.min) * 100) + '%');
  const syncUI = () => {
    $$('.chip', objs).forEach((b) => b.classList.toggle('on', b.dataset.id === st.id));
    SL.forEach((s) => { const e = $('#sl-' + s.id), v = s.get(st.obj); e.value = v; fill(e); $('#slv-' + s.id).textContent = s.f(+v); });
    $('#pg-naive').textContent = `Transferred naive params: ${Object.keys(PNAME).map((p) => `${PNAME[p][0]} ${pv(p, st.naive[p])}`).join(' · ')}`;
    $('#pg-mjcf').textContent = G.objectXML(st.obj).replace(/\n\s+/g, '\n  ');
  };
  const out = $('#pg-out');
  const fcodes = (s) => s.success ? '<div class="fcodes"><span class="ok">SUCCESS · held at the target</span></div>' : `<div class="fcodes"><span>${esc(s.failure)}</span></div>`;
  const rebuild = () => {               // recompile the MJCF, run the naive grasp headless, then replay it live
    const t0 = performance.now();
    st.before = G.runEpisode(mj, st.obj, st.naive);
    const ms = performance.now() - t0;
    player.load(st.obj, st.naive);
    $('#pg-sub').textContent = `${st.obj.name} · MJCF recompiled · naive grasp: ${st.before.success ? 'SUCCESS' : st.before.failure} (${st.before.mj_steps_total.toLocaleString()} mj_step in ${ms.toFixed(0)} ms)`;
    out.innerHTML = `<h4>${st.before.success ? 'This grasp still holds.' : 'The naive transfer fails in MuJoCo.'}</h4>${fcodes(st.before)}<p style="color:var(--ink2)">${esc(st.before.detail)}${st.before.success ? ' — push a slider (lower μ, shift the CoM, drop the fragile limit) until it breaks.' : ' — now ask K2 Horizon to repair it.'}</p>`;
  };
  let tmr = 0;
  SL.forEach((s) => { const e = $('#sl-' + s.id);
    e.addEventListener('input', () => { s.set(st.obj, +e.value); fill(e); $('#slv-' + s.id).textContent = s.f(+e.value); $('#pg-mjcf').textContent = G.objectXML(st.obj).replace(/\n\s+/g, '\n  '); clearTimeout(tmr); tmr = setTimeout(rebuild, 260); }); });
  objs.addEventListener('click', (e) => { const b = e.target.closest('.chip'); if (!b) return; loadPreset(b.dataset.id); syncUI(); rebuild(); });
  $('#pg-reset').addEventListener('click', (e) => { e.preventDefault(); loadPreset(st.id); syncUI(); rebuild(); });
  $('#pg-test').addEventListener('click', () => player.load(st.obj, st.naive));
  const diffTable = (p) => `<div class="diff" style="background:var(--band)"><div class="diff-row diff-head"><span>parameter</span><span class="nv">naive</span><span class="kv">repaired</span></div>${Object.keys(PNAME).map((k) => { const a = st.naive[k], b = +p[k], ch = Math.abs(a - b) > 1e-9; return `<div class="diff-row"><code>${PNAME[k][0]}</code><span class="nv">${pv(k, a)}</span><span class="kv${ch ? ' ch' : ''}">${pv(k, b)}</span></div>`; }).join('')}</div>`;
  $('#pg-rec').addEventListener('click', () => {
    const c = byId(st.id); if (!c.k2) return;
    const after = G.runEpisode(mj, st.obj, c.k2.repaired_params);
    player.load(st.obj, c.k2.repaired_params);
    out.innerHTML = `<h4>Recorded K2 repair, re-run on this MJCF · ${after.success ? '<span class="ok-c">HOLDS</span>' : '<span class="bad-c">FAILS</span>'}</h4>${fcodes(after)}<p style="color:var(--ink2)">${esc(after.detail)}. ${after.success ? '' : 'These parameters were derived for the preset object — ask live K2 to repair this one.'}</p>${diffTable(c.k2.repaired_params)}`;
  });
  // ---- live K2 through the local proxy (server.py); the browser re-runs every proposal in MuJoCo
  const kbtn = $('#pg-k2'), keyIn = $('#pg-key'), status = $('#pg-k2-status');
  const setStatus = () => {
    if (SERVER.ok && SERVER.key) { $('#pg-keywrap').style.display = 'none'; status.innerHTML = `<span class="ok-c">●</span> Connected to <code>server.py</code> · K2 key held server-side · ${esc(SERVER.model)}`; }
    else if (SERVER.ok) status.innerHTML = `<span style="color:var(--amber)">●</span> Connected to <code>server.py</code> without a server key — paste one above (sent only to your local proxy, never stored).`;
    else { $('#pg-keywrap').style.display = 'none'; status.innerHTML = `Static hosting: physics runs fully in this tab. Live K2 needs the local proxy — <code>K2_API_KEY=… python3 server.py</code>.`; }
  };
  fetch('api/health', { cache: 'no-store' }).then((r) => (r.ok ? r.json() : null)).then((j) => { if (j && j.ok) Object.assign(SERVER, { ok: true, key: !!j.k2_key_available, model: j.model }); setStatus(); }).catch(() => setStatus());
  setStatus();
  let busy = false;
  kbtn.addEventListener('click', async () => {
    if (busy) return;
    if (!st.before) rebuild();
    const before = st.before;
    if (before.success) { out.innerHTML = `<h4>Nothing to repair yet.</h4><p style="color:var(--ink2)">The naive grasp holds in MuJoCo. Break it first — drop μ below 0.25, push the CoM offset past 3 cm, or lower the fragile limit.</p>`; return; }
    const key = keyIn.value.trim();
    if (!SERVER.ok) { out.innerHTML = `<h4>Live K2 needs the local proxy.</h4><p style="color:var(--ink2)">Run <code>K2_API_KEY=… python3 server.py</code> and open <code>http://localhost:8765</code>. The key stays on your machine; everything else on this page runs without it.</p>`; return; }
    if (!SERVER.key && !key) { out.innerHTML = `<h4>Paste a K2 key.</h4><p style="color:var(--ink2)">The local server has no <code>K2_API_KEY</code>. A key typed above is sent only to <code>server.py</code> and kept in this tab's memory.</p>`; return; }
    busy = true; kbtn.disabled = true; const t0 = performance.now();
    const log = [];
    const render = (head) => { out.innerHTML = `<h4>${head}</h4><div class="attempts">${log.join('')}</div>`; };
    render(`<span class="spin"></span> K2 Horizon is diagnosing ${esc(before.failure)}… <span class="timer" id="pg-timer">0.0 s</span>`);
    const tick = setInterval(() => { const e = $('#pg-timer'); if (e) e.textContent = ((performance.now() - t0) / 1000).toFixed(1) + ' s'; }, 100);
    const previous = [];
    try {
      let final = null, last = null;
      for (let attempt = 1; attempt <= 3 && !final; attempt++) {
        const h = { 'Content-Type': 'application/json' }; if (key) h['X-K2-Api-Key'] = key;
        const failed = { ...before }; delete failed.trace;
        const r = await fetch('api/repair', { method: 'POST', headers: h, body: JSON.stringify({ title: `Custom ${st.obj.name}`, object: st.obj, naive_params: st.naive, failed, previous_attempts: previous }) });
        const j = await r.json().catch(() => ({}));
        if (!r.ok || !j.ok) { log.push(`<div><span class="badge gray">#${attempt} · rejected</span><span>${esc(j.error || 'HTTP ' + r.status)}</span></div>`); if (r.status === 401 || r.status >= 500 && r.status !== 502) break; continue; }
        const k2 = j.k2, params = k2.repaired_params;
        const after = G.runEpisode(mj, st.obj, params);           // verified here, in this tab's MuJoCo
        last = { k2, params, after };
        log.push(`<div><span class="badge ${after.success ? 'green' : 'red'}">#${attempt} · ${after.success ? 'SUCCESS in MuJoCo' : esc(after.failure)}</span><span>${k2.latency_s.toFixed(2)} s · ${((k2.usage || {}).total_tokens || 0).toLocaleString()} tokens</span></div>`);
        if (after.success) final = last;
        else { previous.push({ repaired_params: params, mujoco_failure: after.failure, detail: after.detail, telemetry: after.telemetry }); render(`<span class="spin"></span> MuJoCo rejected attempt ${attempt} — asking K2 again… <span class="timer" id="pg-timer"></span>`); }
      }
      const res = final || last;
      if (!res) throw new Error('K2 returned no usable reply');
      player.load(st.obj, res.params);
      const k2 = res.k2;
      out.innerHTML = `<h4>K2 Horizon repair · ${res.after.success ? '<span class="ok-c">HOLDS in MuJoCo</span>' : '<span class="bad-c">still fails</span>'}</h4>
        <div class="meta"><span class="badge">${k2.latency_s.toFixed(2)} s</span><span class="badge gray">${((k2.usage || {}).total_tokens || 0).toLocaleString()} tokens</span><span class="badge gray">${esc(k2.model || '')}</span></div>
        <p><b>Diagnosis.</b> ${esc(k2.diagnosis)}</p>${(k2.changes_summary || []).length ? `<ul>${k2.changes_summary.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>` : ''}
        ${diffTable(res.params)}${fcodes(res.after)}<div class="attempts">${log.join('')}</div>
        ${k2.reasoning ? `<details class="trace" style="background:var(--band)"><summary>Live K2 reasoning trace</summary><pre class="thin-scroll">${esc(k2.reasoning)}</pre></details>` : ''}`;
    } catch (err) {
      out.innerHTML = `<h4 class="bad-c">Live K2 call failed.</h4><p style="color:var(--ink2)">${esc(err.message || String(err))}</p><div class="attempts">${log.join('')}</div>`;
    } finally { clearInterval(tick); busy = false; kbtn.disabled = false; }
  });
  syncUI(); rebuild();
  window.GripLab.playground = { player, st, rebuild, set(id, v) { const s = SL.find((x) => x.id === id); s.set(st.obj, v); syncUI(); rebuild(); }, select(id) { const b = $(`#pg-objs .chip[data-id="${id}"]`); if (b) b.click(); } };
}

/* ------------------------------------------------------------------ table + FAQ */
function initTable() {
  const fail = (code) => CASES.filter((c) => c.before.failure === code).length;
  const rows = [
    ['Grasp parameters', 'Copied from the source gripper', 'Re-derived by K2 Horizon from MuJoCo telemetry', 0, 1],
    ['Physics', 'Assumed to transfer', 'MuJoCo 3 rigid-body contact on the real YAM MJCF, in the browser', 0, 1],
    ['Off-centre CoM', `${fail('TIP_TUMBLE')} of ${nCases} cases tumble in the fingers`, 'Grasp line moved onto the centre of mass', 0, 1],
    ['Fragile glass', `${fail('FORCE_LIMIT_EXCEEDED')} of ${nCases} cases squeeze past the limit`, 'Grip force lowered into the window between slip and crush', 0, 1],
    ['Approach clearance', `${fail('APPROACH_KNOCKOVER')} of ${nCases} cases hit the object on the way down`, 'Opening widened and grasp height re-chosen', 0, 1],
    ['Verification', 'None before execution', 'Every proposal re-run in the same MuJoCo episode', 0, 1],
    ['Benchmark result', `${nNaivePass} / ${nCases} hold`, `${nRepaired} / ${nCases} hold · ${nFirst} on the first K2 call`, 0, 1],
    ['Repair latency', '—', `${latMean.toFixed(1)} s mean accepted call (${latMin.toFixed(1)}–${latMax.toFixed(1)} s)`, -1, -1],
    ['Explainability', 'No diagnosis', 'One-line diagnosis plus the full reasoning trace', 0, 1],
  ];
  const mk = (v) => (v === 1 ? '<span class="mk y"></span>' : v === 0 ? '<span class="mk n"></span>' : '');
  $('#ctable tbody').innerHTML = rows.map((r) => `<tr><td>${r[0]}</td><td>${mk(r[3])}${esc(r[1])}</td><td class="k2c">${mk(r[4])}${esc(r[2])}</td></tr>`).join('');
}
function initFAQ() {
  const Q = [
    ['Is this real physics or an animation?', `<p>Real physics. <code>vendor/mujoco/mujoco_wasm.js</code> is MuJoCo 3 compiled to WebAssembly (mujoco-js 0.0.7). The page compiles an MJCF — the I2RT YAM arm from the mjlab asset zoo, a table, a target pad and a free-jointed object with its own mass, friction and centre of mass — then calls <code>mj_step</code> 500 times per simulated second. Every rendered pose is read back from <code>mjData.geom_xpos</code>/<code>geom_xmat</code>; the arrows are the live contact normals scaled by <code>efc_force</code>.</p>`],
    ['How is a grasp judged?', `<p>From mjData only, every step:</p><pre>APPROACH_KNOCKOVER    finger–object force &gt; 3 N, tilt &gt; 12° or shift &gt; 2 cm before closing
FORCE_LIMIT_EXCEEDED  either finger's normal force (30 ms low-pass) &gt; max_safe_force_n
TIP_TUMBLE            object tilt &gt; 15° after the lift starts
SLIP_DROP             pad anchor slides &gt; 2 cm through the object frame
SUCCESS               carried to the target pad and held ≥ 0.8 s</pre>`],
    ['What does K2 actually control?', `<p>Five set-points the waypoint controller consumes: <code>grasp_offset_x_m</code>, <code>grasp_height_m</code>, <code>grip_force_n</code> (written into the gripper actuator's <code>forcerange</code>), <code>lift_accel_mps2</code> (sets the min-jerk lift duration) and <code>pregrasp_opening_m</code>. A 500 Hz contact loop is no job for a 375B model; diagnosing why it failed is.</p>`],
    ['Are these real K2 results?', `<p>Yes. <code>scripts/run_k2_benchmarks.py</code> called <code>${esc(D.provider.model)}</code> at <code>api.ifm.ai</code> on ${esc(D.generated_at.slice(0, 10))} with <code>reasoning_effort: "medium"</code>, <code>json_object</code> and <code>max_tokens: 8000</code>, and re-ran every reply in the same MuJoCo episode headless (Node + this WASM). Replies that ended before <code>finish_reason: "stop"</code> are rejected and kept in the log. The page shows <code>data/griplab_runs.json</code> unedited. No API key is stored in the page, server, data or zip.</p>`],
    ['How do I run it?', `<p>Any static server works — GitHub Pages included — because the physics runs in the browser. For live K2 repairs in the Playground use the bundled proxy:</p><pre>K2_API_KEY=… python3 server.py     # http://localhost:8765
python3 scripts/run_k2_benchmarks.py   # regenerate data/griplab_runs.json (needs node)</pre><p><code>server.py</code> is standard-library Python: it serves the files with the right MIME types and proxies <code>POST /api/repair</code> to K2 Horizon. Keys come from the environment or a per-request header and are never logged.</p>`],
    ['Credits', `<p>MuJoCo (Google DeepMind, Apache-2.0) via mujoco-js; the I2RT YAM MJCF and meshes from the mjlab asset zoo (Apache-2.0); three.js (MIT). Everything is vendored — the page makes no CDN requests.</p>`],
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
    console.error(e); setLoading('Could not start MuJoCo: ' + (e.message || e) + ' — serve this folder over http(s).'); $$('.loading .spin').forEach((s) => s.remove()); return;
  }
  prepData();
  initHero(); initHighlights(); initCompare(); initLoop(); initPlayground(); initTable(); initFAQ();
  fillStats();
  $$('.loading').forEach((e) => e.classList.add('hide'));
  $('#foot-gen').textContent = `Benchmark: ${D.provider.model} · ${D.generated_at}`;
  window.GripLab.ready = true;
  requestAnimationFrame(loop);
}
boot();
