// GripLab page: live MuJoCo WebAssembly episodes rendered with three.js, plus the recorded real K2 Horizon runs.
import * as G from '../sim/griplab_sim.mjs';
import { MjViewer } from './viewer.mjs';
import { callK2Direct } from './k2.mjs';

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
const FAIL_SHORT = { APPROACH_KNOCKOVER: 'Hit on approach', SLIP_DROP: 'Slipped', TIP_TUMBLE: 'Tumbled', FORCE_LIMIT_EXCEEDED: 'Crushed', TIMEOUT: 'Timed out' };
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
const robotReader = (id) => async (p) => {
  const r = await fetch(`assets/${id}/` + p); if (!r.ok) throw new Error(`asset ${id}/${p}: HTTP ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
};
async function loadMuJoCo() {
  const mod = await import('../vendor/mujoco/mujoco_wasm.js');
  const m = await mod.default();
  await G.installRobot(m, 'yam', robotReader('yam'));
  return m;
}
// The Panda's meshes (~7 MB) load on first use; the page prefetches them once the YAM is running.
const robotLoads = new Map();
function ensureRobot(id) {
  if (G.robotInstalled(id)) return Promise.resolve();
  if (!robotLoads.has(id)) robotLoads.set(id, G.installRobot(mj, id, robotReader(id)).catch((e) => { robotLoads.delete(id); throw e; }));
  return robotLoads.get(id);
}
const RNAME = (id) => G.ROBOTS[id].name;
const DOF_TEXT = G.ROBOT_IDS.map((r) => G.ROBOTS[r].dof).join(' + ') + ' DoF';
// Segmented YAM <-> Panda switcher. onPick(robotId) may be async; rapid clicks always settle on the last pick.
function robotSwitch(el, onPick) {
  el.innerHTML = '<span class="thumb"></span>' + G.ROBOT_IDS.map((r, i) => { const R = G.ROBOTS[r];
    return `<button role="tab" data-mode="${r}" class="${i ? '' : 'on'}" aria-selected="${!i}"><b>${esc(R.name)}</b><span>· ${R.dof}-DoF</span></button>`; }).join('');
  initSeg(el, onPick);
}

/* ------------------------------------------------------------------ Player = MjViewer + live GraspEpisode */
class Player {
  constructor(box, o = {}) {
    this.box = box; this.o = o; this.homes = o.homes || { yam: o.home }; this.robot = 'yam';
    this.viewer = new MjViewer(box, { home: this.homes.yam, preserve: true });
    this.visible = false; this.ep = null; this.ended = false;
    new IntersectionObserver((es) => { this.visible = es[0].isIntersecting; }, { threshold: 0.02 }).observe(box);
    const rb = box.querySelector('[data-reset]'); if (rb) rb.addEventListener('click', () => this.viewer.resetCamera());
    this.phaseEl = box.querySelector('.phase');
    if (this.phaseEl) this.phaseEl.innerHTML = PHASES.map(([k, l]) => `<span data-p="${k}">${l}</span>`).join('');
    this.verdict = box.querySelector('.verdict');
    PLAYERS.push(this);
  }
  // The player keeps its own copies, so later slider edits can never leak into a running episode.
  load(obj, params, robot = 'yam') { this.spec = { obj: { ...obj }, params: { ...params }, robot }; this.restart(); }
  // Loading veil while a robot's meshes download (first Panda switch only).
  veil(text) { const l = $('.loading', this.box); if (!l) return; if (text) { $('.ltext', l).textContent = text; l.classList.remove('hide'); } else l.classList.add('hide'); }
  restart() {
    if (!this.spec) return;
    const old = this.ep, t0 = performance.now();
    let ep;
    try {
      ep = new G.GraspEpisode(mj, this.spec.obj, this.spec.params, this.spec.robot || 'yam');
    } catch (e) {                       // never leave the viewer drawing a freed model
      this.ep = null; this.viewer.clear(); if (old) old.dispose();
      throw e;
    }
    ep.freeRun = true;
    this.compileMs = performance.now() - t0;
    this.ep = ep;
    const rid = ep.robot.id;
    if (rid !== this.robot) {                // new robot: frame it from its own studio camera
      this.robot = rid; if (this.homes[rid]) { this.viewer.home = this.homes[rid]; this.viewer.resetCamera(); }
      const cv = $('canvas', this.box); if (cv && this.o.label) cv.setAttribute('aria-label', this.o.label(rid));
    }
    this.viewer.setEpisode(ep);
    if (old) old.dispose();             // freed exactly once, after the viewer has switched models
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
let CASES, byId, ok, lat, latMin, latMax, latMean, nCases, nRepaired, nNaivePass, nRobots;
const casesOf = (r) => CASES.filter((c) => (c.robot || 'yam') === r);
const baseOf = (c) => c.id.replace(/^panda_/, '');
const caseFor = (r, base) => casesOf(r).find((c) => baseOf(c) === base) || casesOf(r)[0];
const HOMES = { yam: { pos: [0.98, -0.86, 0.45], target: [0.17, 0.07, 0.03] }, panda: { pos: [1.12, -1.0, 0.66], target: [0.06, 0.06, 0.17] } };
const CMP_HOMES = { yam: { pos: [1.1, -0.98, 0.5], target: [0.16, 0.07, 0.0] }, panda: { pos: [1.18, -1.08, 0.66], target: [0.05, 0.06, 0.13] } };
const sceneLabel = (r) => `Live MuJoCo simulation of the ${G.ROBOTS[r].label} arm`;
function prepData() {
  CASES = D.cases.map((c) => ({ ...c, robot: c.robot || 'yam' })); byId = (id) => CASES.find((c) => c.id === id);
  ok = CASES.filter((c) => c.after && c.after.success);
  lat = ok.map((c) => c.k2.latency_s); latMin = Math.min(...lat); latMax = Math.max(...lat); latMean = lat.reduce((a, b) => a + b, 0) / Math.max(1, lat.length);
  nCases = CASES.length; nRepaired = ok.length; nNaivePass = CASES.filter((c) => c.before.success).length;
  nRobots = new Set(CASES.map((c) => c.robot)).size;
}
const k2params = (c) => (c.k2 ? c.k2.repaired_params : c.naive_params);

/* ------------------------------------------------------------------ hero */
function initHero() {
  const hud = makeHUD($('#hero-hud'));
  const player = new Player($('#hero-box'), { loop: true, onFrame: (p) => hud(p.ep), homes: HOMES, label: sceneLabel });
  let robot = 'yam', cur = caseFor(robot, 'tool'), mode = 'naive', pick = 0;
  const chips = $('#hero-cases');
  const paintChips = () => { chips.innerHTML = casesOf(robot).map((c) => `<button class="chip${c === cur ? ' on' : ''}" role="tab" data-id="${c.id}"><span class="dot"></span>${esc(c.title)}</button>`).join(''); };
  paintChips();
  const update = () => {
    player.load(cur.object, mode === 'k2' ? k2params(cur) : cur.naive_params, robot);
    $$('.chip .dot', chips).forEach((d) => d.style.background = mode === 'k2' ? C_GREEN : C_RED);
    $('#hero-sub').textContent = objLine(cur.object);
    const k = $('#hero-k2');
    if (mode === 'naive') {
      k.innerHTML = `<span class="badge red">${esc(short(cur.before))}</span><span>Grasp copied unchanged from a ${esc(cur.source.charAt(0).toLowerCase() + cur.source.slice(1))} to the ${esc(RNAME(robot))}.</span>`;
    } else if (cur.k2) {
      k.innerHTML = `<span class="badge">K2 diagnosis</span><span style="color:var(--ink)">${esc(crispDiag(cur))}</span>`;
    } else k.innerHTML = `<span class="badge gray">No K2 repair yet</span>`;
  };
  chips.addEventListener('click', (e) => { const b = e.target.closest('.chip'); if (!b) return; $$('.chip', chips).forEach((x) => x.classList.toggle('on', x === b)); cur = byId(b.dataset.id); update(); });
  initSeg($('#hero-mode'), (m) => { mode = m; update(); });
  robotSwitch($('#hero-robot'), async (r) => {
    const my = ++pick;
    if (!G.robotInstalled(r)) player.veil(`Loading ${RNAME(r)}…`);
    try { await ensureRobot(r); } catch (e) { console.error(e); if (my === pick) player.veil('This robot could not load.'); return; }
    if (my !== pick) return;
    player.veil(null); robot = r; cur = caseFor(r, baseOf(cur)); paintChips(); update();
  });
  $('#hero-replay').addEventListener('click', () => player.restart());
  const vb = $('#hero-vec'); vb.addEventListener('click', () => { player.viewer.showForces = !player.viewer.showForces; vb.classList.toggle('on', player.viewer.showForces); vb.setAttribute('aria-pressed', player.viewer.showForces); });
  update();
  $('#callout-b').textContent = `${nNaivePass} of ${nCases} naive grasps hold across ${nRobots} robots. ${nRepaired} of ${nCases} K2 repairs do.`;
  $('#callout-s').textContent = 'Every repair verified in the same physics.';
  window.GripLab.hero = { player, setMode: (m) => $(`#hero-mode button[data-mode="${m}"]`).click(), setCase: (id) => { const b = $(`#hero-cases .chip[data-id="${id}"]`); if (b) b.click(); },
    setRobot: (r) => $(`#hero-robot button[data-mode="${r}"]`).click(), robot: () => robot };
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
  const cell = (c) => `<div><span class="badge ${c.after && c.after.success ? 'green' : 'red'}">${c.after && c.after.success ? 'Holds' : 'Fails'}</span><b>${esc(c.short)}</b><span style="color:var(--ink2)">${esc(short(c.before).toLowerCase())} → fixed</span></div>`;
  const robotRows = G.ROBOT_IDS.filter((r) => casesOf(r).length).map((r) => `<div class="mc-robot"><span>${esc(G.ROBOTS[r].label)}</span><div class="mini-cases" style="grid-template-columns:repeat(${casesOf(r).length},minmax(0,1fr))">${casesOf(r).map(cell).join('')}</div></div>`).join('');
  cards.push(`<div class="hcard"><h3>${nRepaired} of ${nCases} failed grasps repaired.<br><span>Two robots. Verified in real physics.</span></h3><div class="viz" style="flex-direction:column;gap:14px"><div class="big-num sm">${nRepaired}/${nCases}</div><div class="mc-robots">${robotRows}</div></div><div class="foot">A repair counts only if the object reaches the target, stays level and stays under its force limit.</div></div>`);
  cards.push(`<div class="hcard"><h3>Finds the physical cause.<br><span>Then fixes exactly that.</span></h3><div class="viz"><div class="why">${casesOf('yam').map((c) => `<div><b>${esc(c.short)}</b><span class="bad-c">${esc(FAIL_TEXT[c.before.failure] || '')}</span><span class="fx">${esc(FIX_SHORT[c.before.failure] || '')}</span></div>`).join('')}</div></div><div class="foot">The same three failures on both arms. K2 Horizon reads contact force, tilt and slip straight from the simulation.</div></div>`);
  const bk = byId('beaker');
  if (bk && bk.before.trace && bk.after) cards.push(`<div class="hcard"><h3>Fragile glass, handled gently.<br><span>Every newton measured.</span></h3><div class="viz">${forceChart(bk)}</div><div class="foot">A ${bk.naive_params.grip_force_n} N squeeze crosses the ${bk.object.max_safe_force_n} N limit. K2's ${k2params(bk).grip_force_n} N grip stays under it and still lifts the beaker.</div></div>`);
  cards.push(`<div class="hcard"><h3>Real physics, not animation.<br><span>MuJoCo, running in your browser.</span></h3><div class="viz" style="flex-direction:column;gap:22px"><div class="stats" id="mj-stats"><div><b>…</b><span>loading</span></div></div></div><div class="foot">Switch arms or change mass, friction or balance in the Playground — the model rebuilds instantly.</div></div>`);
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
// Live model statistics, read from the compiled mjModels of every robot loaded so far.
function fillStats() {
  let geoms = 0, verts = 0;
  const rs = G.ROBOT_IDS.filter((r) => G.robotInstalled(r) && casesOf(r).length);
  for (const r of rs) {
    const c = casesOf(r)[0], ep = new G.GraspEpisode(mj, c.object, c.naive_params, r), m = ep.m;
    geoms += m.ngeom; for (let i = 0; i < m.nmesh; i++) verts += m.mesh_vertnum[i];
    ep.dispose();
  }
  const el = $('#mj-stats');
  const dof = rs.map((r) => G.ROBOTS[r].dof).join(' + ');
  if (el) el.innerHTML = [[`${dof} DoF`, rs.length > 1 ? 'two robot arms' : `${RNAME(rs[0])} arm`], [`${Math.round(1 / G.TIMESTEP)} Hz`, 'physics rate'], [geoms, 'geoms'], [verts.toLocaleString(), 'mesh vertices']]
    .map(([a, b]) => `<div><b>${a}</b><span>${b}</span></div>`).join('');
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
  const ends = new Set();
  const onEnd = (p) => { ends.add(p); if (ends.size === 2) setTimeout(() => { if (ends.size === 2) restartBoth(); }, 2600); };
  const setStatus = (pane, r) => { const s = $('.status', pane); s.className = 'status ' + (r ? (r.success ? 'pass' : 'fail') : ''); s.textContent = r ? (r.success ? 'Holds' : 'Fails') : 'Running'; };
  const players = panes.map((pane, i) => new Player($('.canvas-box', pane), {
    homes: CMP_HOMES, onEnd, onFrame: (p) => foots[i](p), onResult: (p, r) => setStatus(pane, r),
    label: (r) => `${i ? 'K2-repaired' : 'Naive'} grasp on the ${G.ROBOTS[r].label} in MuJoCo`,
  }));
  const restartBoth = () => { ends.clear(); players.forEach((p, i) => { p.peakF = 0; p.peakT = 0; setStatus(panes[i], null); p.restart(); }); };
  let robot = 'yam', cur = caseFor(robot, 'tool'), pick = 0;
  const chips = $('#cmp-cases');
  const paintChips = () => { chips.innerHTML = casesOf(robot).map((c) => `<button class="chip${c === cur ? ' on' : ''}" data-id="${c.id}">${esc(c.short)}</button>`).join(''); };
  paintChips();
  const detail = $('#cmp-detail');
  const show = () => {
    players[0].spec = { obj: cur.object, params: cur.naive_params, robot }; players[1].spec = { obj: cur.object, params: k2params(cur), robot };
    restartBoth();
    $('.src', panes[0]).textContent = `${cur.source} · on the ${RNAME(robot)}`;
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
    detail.innerHTML = `<article class="ccard"><div class="ccard-h"><div><h3>What K2 changed</h3><div class="sub">${esc(G.ROBOTS[robot].label)} · ${esc(cur.story)}</div></div></div>
        <div class="diff"><div class="diff-row diff-head"><span>Parameter</span><span class="nv">Naive</span><span class="kv">K2</span></div>${rows}</div>
        ${k ? `<p class="diag">${esc(crispDiag(cur))}</p>
        <details class="trace"><summary>K2's full reasoning</summary><pre class="thin-scroll">${esc(k.diagnosis)}${k.reasoning ? '\n\n' + esc(k.reasoning) : ''}</pre></details>` : ''}</article>
      <article class="ccard"><div class="ccard-h"><div><h3>What the physics says</h3><div class="sub">Same simulation, before and after.</div></div><span class="status ${a && a.success ? 'pass' : 'fail'}">${a && a.success ? 'Repaired' : 'Failed'}</span></div>
        <div class="diff"><div class="tele-row diff-head"><span>Outcome</span><span>Naive</span><span>K2</span></div>${tele.map(([n, x, y]) => `<div class="tele-row"><span>${n}</span><span class="${vc(n, x)}">${esc(x)}</span><span class="${vc(n, y)}" style="font-weight:600">${esc(y)}</span></div>`).join('')}</div></article>`;
  };
  chips.addEventListener('click', (e) => { const b = e.target.closest('.chip'); if (!b) return; $$('.chip', chips).forEach((x) => x.classList.toggle('on', x === b)); cur = byId(b.dataset.id); show(); });
  $('#cmp-replay').addEventListener('click', restartBoth);
  robotSwitch($('#cmp-robot'), async (r) => {
    const my = ++pick;
    if (!G.robotInstalled(r)) players.forEach((p) => p.veil(`Loading ${RNAME(r)}…`));
    try { await ensureRobot(r); } catch (e) { console.error(e); if (my === pick) players.forEach((p) => p.veil('This robot could not load.')); return; }
    if (my !== pick) return;
    players.forEach((p) => p.veil(null)); robot = r; cur = caseFor(r, baseOf(cur)); paintChips(); show();
  });
  show();
  $('#cmp-sum').innerHTML = `<div><b class="bad-c">${nNaivePass}/${nCases}</b><span>naive grasps hold</span></div><div><b class="ok-c">${nRepaired}/${nCases}</b><span>K2 repairs hold</span></div><div><b>${nRobots}</b><span>robot arms</span></div><div><b>~${latMean.toFixed(0)} s</b><span>per repair</span></div>`;
  window.GripLab.compare = { players, select: (id) => { const b = $(`#cmp-cases .chip[data-id="${id}"]`); if (b) b.click(); }, restartBoth,
    setRobot: (r) => $(`#cmp-robot button[data-mode="${r}"]`).click(), robot: () => robot };
}

/* ------------------------------------------------------------------ loop diagram */
const LOOP_ICONS = [
  '<path d="M12 2.8 20 7.3v9.4l-8 4.5-8-4.5V7.3z"/><path d="M4 7.3l8 4.5 8-4.5M12 11.8v9.4"/>',
  '<path d="M2.5 12h3.2l2.1-5.2 3.4 10.6 3.2-8.6 1.9 3.2h5.2"/>',
  '<path d="M10.5 3.2l1.8 5.1 5.1 1.8-5.1 1.8-1.8 5.1-1.8-5.1-5.1-1.8 5.1-1.8z"/><path d="M18 14.2l.8 2.2 2.2.8-2.2.8-.8 2.2-.8-2.2-2.2-.8 2.2-.8z"/>',
  '<path d="M12 2.8l7.5 3v5.6c0 4.6-3.2 8.4-7.5 9.9-4.3-1.5-7.5-5.3-7.5-9.9V5.8z"/><path d="M8.6 12.1l2.4 2.4 4.6-4.8"/>',
];
const icon = (i) => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${LOOP_ICONS[i]}</svg>`;
function initLoop() {
  const FAST = ['#16803C', '#3DD17F'], SLOW = ['#0071E3', '#5AAEFF'];
  // Each node takes the colour of the arc that leads into it: physics (fast) on the left/top, K2 (slow) on the right/bottom.
  const S = [
    { t: 'Simulate', s: 'MuJoCo', c: FAST, lp: ['fast', 'Fast loop', 'one physics step every 2 ms'], p: 'MuJoCo steps the arm, gripper and object 500 times a second.', spec: [['500 Hz', 'physics rate'], [DOF_TEXT, 'two robot arms']] },
    { t: 'Diagnose', s: 'Telemetry', c: FAST, lp: ['fast', 'Fast loop', 'contact checks on every step'], p: 'Contact force, tilt and slip pinpoint exactly how the grasp failed.', spec: [['4', 'failure checks'], ['Live', 'contact forces']] },
    { t: 'Synthesize', s: 'K2 Horizon', c: SLOW, lp: ['slow', 'Slow loop', 'runs only when a grasp fails'], p: 'K2 Horizon reasons about the physical cause and returns a better grasp.', spec: [['5', 'grasp parameters'], [`~${latMean.toFixed(0)} s`, 'per repair']] },
    { t: 'Verify', s: 'Same physics', c: SLOW, lp: ['slow', 'Slow loop', 'hands back to physics'], p: 'The new grasp re-runs in the same simulation — only a hold counts.', spec: [[`${nRepaired}/${nCases}`, 'repairs hold'], ['100%', 'verified in sim']] },
  ];
  const root = $('#loop-orbit');
  root.innerHTML = `<svg class="orbit-svg" aria-hidden="true"><defs>
      <linearGradient id="og-fast" gradientUnits="userSpaceOnUse"><stop offset="0" stop-color="#3E6E5C"/><stop offset=".45" stop-color="#16803C"/><stop offset="1" stop-color="#2FB26A"/></linearGradient>
      <linearGradient id="og-slow" gradientUnits="userSpaceOnUse"><stop offset="0" stop-color="#3D9BFF"/><stop offset=".55" stop-color="#0071E3"/><stop offset="1" stop-color="#2F6FD0"/></linearGradient>
      <filter id="og-glow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="2.2" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter><radialGradient id="og-halo"><stop offset="0" stop-color="currentColor" stop-opacity=".55"/><stop offset=".4" stop-color="currentColor" stop-opacity=".18"/><stop offset="1" stop-color="currentColor" stop-opacity="0"/></radialGradient></defs>
      <path class="o-rail"/><path class="o-arc" stroke="url(#og-fast)"/><path class="o-arc" stroke="url(#og-slow)"/><g class="o-chevs"></g>
      <g class="o-comet"><circle class="o-halo" r="24" fill="url(#og-halo)"/><g filter="url(#og-glow)"><path class="o-tail" stroke-opacity=".16"/><path class="o-tail" stroke-opacity=".34"/><path class="o-tail" stroke-opacity=".8"/>
      <circle class="o-head" r="5.2"/></g><circle class="o-core" r="1.9" fill="#fff"/></g></svg>
    ${S.map((s, i) => `<button class="onode" type="button" data-i="${i}" aria-pressed="false" aria-label="Step ${i + 1}: ${esc(s.t)}" style="--ac:${s.c[0]};--ac2:${s.c[1]}"><span class="on-ic">${icon(i)}</span><span class="on-tx"><small>${i + 1} · ${esc(s.s)}</small><b>${esc(s.t)}</b></span></button>`).join('')}
    <div class="ocore" role="img" aria-label="One loop, two speeds: a fast 500 Hz physics loop and a slow K2 reasoning loop">
      <div class="oc-side fast"><span class="oc-dot fast"></span><span><small>Fast loop</small><b>500 Hz physics</b></span></div>
      <span class="oc-swap"><svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M2.5 5.5h10M10 3l2.5 2.5L10 8M13.5 10.5h-10M6 8l-2.5 2.5L6 13"/></svg></span>
      <div class="oc-side slow"><span class="oc-dot slow"></span><span><small>Slow loop</small><b>K2 reasoning</b></span></div>
    </div>`;
  const svg = $('svg', root), rail = $('.o-rail', svg), [arcF, arcS] = $$('.o-arc', svg), chevs = $('.o-chevs', svg);
  const tails = $$('.o-tail', svg), halo = $('.o-halo', svg), head = $('.o-head', svg), core = $('.o-core', svg), comet = $('.o-comet', svg);
  const nodes = $$('.onode', root), gF = $('#og-fast'), gS = $('#og-slow');
  const det = $('#loop-detail');
  det.innerHTML = `<div class="ld-prog" role="tablist" aria-label="Loop steps">${S.map((s, j) => `<button role="tab" data-i="${j}" style="--bc:${s.c[0]}"><i></i><span>${j + 1} ${esc(s.t)}</span></button>`).join('')}</div><div class="ld-body"></div>`;
  const tabs = $$('.ld-prog button', det), body = $('.ld-body', det);
  let sel = -1, auto = true, idle = 0, G = null;
  const show = (i, ping) => {
    if (i === sel) return; sel = i; const s = S[i];
    nodes.forEach((n, j) => { n.classList.toggle('on', j === i); n.setAttribute('aria-pressed', j === i); });
    if (ping && !REDUCED) { const n = nodes[i]; n.classList.remove('ping'); void n.offsetWidth; n.classList.add('ping'); }
    tabs.forEach((b, j) => { b.classList.toggle('on', j === i); b.setAttribute('aria-selected', j === i); if (!auto || REDUCED) b.style.setProperty('--f', j === i ? 1 : 0); });
    det.style.setProperty('--ac', s.c[0]); det.style.setProperty('--ac2', s.c[1]);
    body.innerHTML = `<div class="ld-head"><span class="ld-ic">${icon(i)}</span><div><div class="step">Step ${i + 1} of 4 · ${esc(s.s)}</div><h3>${esc(s.t)}</h3></div></div><p>${esc(s.p)}</p><div class="ld-flow"><div><span>Loop</span><b><i class="sdot ${s.lp[0]}"></i>${esc(s.lp[1])}<em>${esc(s.lp[2])}</em></b></div><div><span>Next</span><button type="button" data-next="${(i + 1) % 4}">${icon((i + 1) % 4)}${esc(S[(i + 1) % 4].t)}<svg class="chev" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M6 3.5 10.5 8 6 12.5"/></svg></button></div></div><div class="spec">${s.spec.map(([a, b]) => `<div><b>${esc(a)}</b>${esc(b)}</div>`).join('')}</div>`;
    $('[data-next]', body).addEventListener('click', (e) => pick(+e.currentTarget.dataset.next));
    body.style.animation = 'none'; void body.offsetWidth; body.style.animation = '';
  };
  const pick = (i) => { auto = false; idle = performance.now(); tabs.forEach((b, j) => b.style.setProperty('--f', j === i ? 1 : 0)); show(i, true); };
  nodes.forEach((n) => n.addEventListener('click', () => pick(+n.dataset.i)));
  tabs.forEach((b) => b.addEventListener('click', () => pick(+b.dataset.i)));

  // Geometry: a rounded-rectangle orbit whose four 45° corner points carry the step cards.
  const layout = () => {
    const W = root.clientWidth, H = root.clientHeight; if (!W || !H) return;
    const compact = W < 540; root.classList.toggle('compact', compact);
    const cw = compact ? Math.min(160, W * 0.47) : Math.min(212, W * 0.35), ch = compact ? 56 : 70, pad = compact ? 2 : 8;
    const cx = cw / 2 + pad, cy = ch / 2 + pad, K = 1 - Math.SQRT1_2;
    let r = Math.min(W, H) * (compact ? 0.27 : 0.3);
    r = Math.min(r, (cx - 4) / K, (cy - 4) / K * 3);
    const x0 = cx - r * K, x1 = W - x0, y0 = Math.max(4, cy - r * K), y1 = H - y0;
    r = Math.min(r, (x1 - x0) / 2, (y1 - y0) / 2);
    const P = [[x0 + r * K, y0 + r * K], [x1 - r * K, y0 + r * K], [x1 - r * K, y1 - r * K], [x0 + r * K, y1 - r * K]];
    const A = (x, y) => `A${r},${r} 0 0 1 ${x.toFixed(2)},${y.toFixed(2)}`, L = (x, y) => `L${x.toFixed(2)},${y.toFixed(2)}`, M = (p) => `M${p[0].toFixed(2)},${p[1].toFixed(2)}`;
    const top = `${A(x0 + r, y0)}${L(x1 - r, y0)}${A(...P[1])}`, right = `${A(x1, y0 + r)}${L(x1, y1 - r)}${A(...P[2])}`;
    const bottom = `${A(x1 - r, y1)}${L(x0 + r, y1)}${A(...P[3])}`, left = `${A(x0, y1 - r)}${L(x0, y0 + r)}${A(...P[0])}`;
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    rail.setAttribute('d', M(P[0]) + top + right + bottom + left); rail.setAttribute('stroke-width', compact ? 9 : 12);
    arcF.setAttribute('d', M(P[3]) + left + top); arcS.setAttribute('d', M(P[1]) + right + bottom);
    [['x1', x0], ['y1', y1], ['x2', x1], ['y2', y0]].forEach(([k, v]) => gF.setAttribute(k, v));
    [['x1', x1], ['y1', y0], ['x2', x0], ['y2', y1]].forEach(([k, v]) => gS.setAttribute(k, v));
    const mx = (x0 + x1) / 2, my = (y0 + y1) / 2, sz = compact ? 3.2 : 4;
    chevs.innerHTML = [[mx, y0, 0, FAST], [x1, my, 90, SLOW], [mx, y1, 180, SLOW], [x0, my, 270, FAST]].map(([x, y, a, c]) =>
      `<path class="o-chev" stroke="${c[0]}" transform="translate(${x.toFixed(2)},${y.toFixed(2)}) rotate(${a})" d="M${-sz * 0.6},${-sz} L${sz * 0.5},0 L${-sz * 0.6},${sz}"/>`).join('');
    nodes.forEach((n, i) => { n.style.left = `${P[i][0]}px`; n.style.top = `${P[i][1]}px`; n.style.setProperty('--cw', `${cw}px`); n.style.setProperty('--ch', `${ch}px`); });
    const e = Math.PI * r / 4, a = 2 * e + (x1 - x0 - 2 * r), b = 2 * e + (y1 - y0 - 2 * r);
    G = { path: rail, len: rail.getTotalLength(), a, b, at: [0, a, a + b, 2 * a + b], tail: compact ? 70 : 120 };
  };
  layout();
  new ResizeObserver(() => { layout(); draw(lastU); }).observe(root);

  // Two speeds: the comet sweeps the physics half quickly and crawls through the K2 half.
  const PERIOD = 11000, WARP = 0.55;
  let lastU = 0.02;
  const posAt = (u) => { const { len, a, b } = G, c = (a - b) / 2; const w = u + WARP / (2 * Math.PI) * Math.sin(2 * Math.PI * u); return (((c + w * len) % len) + len) % len; };
  const draw = (u) => {
    if (!G) return; const { path, len, at, tail } = G, s = posAt(u);
    const fast = s >= at[3] || s < at[1], col = fast ? FAST : SLOW;
    const pts = []; const N = 22;
    for (let k = 0; k <= N; k++) { const q = path.getPointAtLength(((s - tail * (1 - k / N)) % len + len) % len); pts.push(`${q.x.toFixed(1)},${q.y.toFixed(1)}`); }
    const seg = (from) => 'M' + pts.slice(Math.round(from * N)).join('L');
    [[0, 8], [0.4, 5], [0.72, 3.2]].forEach(([f, w], k) => { tails[k].setAttribute('d', seg(f)); tails[k].setAttribute('stroke-width', w); tails[k].setAttribute('stroke', col[0]); });
    const h = path.getPointAtLength(s);
    halo.setAttribute('cx', h.x); halo.setAttribute('cy', h.y); comet.style.color = col[1];
    head.setAttribute('cx', h.x); head.setAttribute('cy', h.y); head.setAttribute('fill', col[0]);
    core.setAttribute('cx', h.x); core.setAttribute('cy', h.y);
    let cur = 0; for (let k = 0; k < 4; k++) if (s >= at[k]) cur = k;
    if (auto) {
      const next = cur === 3 ? len : at[cur + 1], f = (s - at[cur]) / Math.max(1, next - at[cur]);
      tabs.forEach((bt, j) => bt.style.setProperty('--f', j === cur ? f.toFixed(3) : 0));
      if (cur !== sel) show(cur, sel !== -1);
    }
  };
  let visible = true;
  new IntersectionObserver((es) => { visible = es[0].isIntersecting; }).observe(root);
  if (REDUCED) { show(0); draw(lastU); tails.forEach((t) => t.remove()); }
  else {
    const t0 = performance.now();
    const anim = (now) => {
      if (!auto && now - idle > 14000) auto = true;
      if (visible) { lastU = ((now - t0) / PERIOD) % 1; draw(lastU); }
      requestAnimationFrame(anim);
    };
    show(0); requestAnimationFrame(anim);
  }
  $('#speed-k2').textContent = `${latMin.toFixed(0)}–${latMax.toFixed(0)} s`;
}

/* ------------------------------------------------------------------ playground */
const SERVER = { ok: false, key: false, model: '' };
const OBJ_KEYS = ['mass_kg', 'friction_mu', 'com_offset_x_m', 'max_safe_force_n'];
const sameObject = (a, b) => OBJ_KEYS.every((k) => Math.abs(a[k] - b[k]) < 1e-9);
function initPlayground() {
  const hud = makeHUD($('#pg-hud'));
  const player = new Player($('#pg-box'), { onFrame: (p) => hud(p.ep), homes: HOMES, label: sceneLabel });
  const st = { robot: 'yam', id: caseFor('yam', 'tool').id, obj: null, naive: null, before: null, beforeKey: '' };
  const loadPreset = (id) => { const c = byId(id); st.id = id; st.robot = c.robot; st.obj = { ...c.object }; st.naive = { ...c.naive_params }; st.before = null; st.beforeKey = ''; };
  const objKey = () => JSON.stringify([st.robot, st.id, ...OBJ_KEYS.map((k) => st.obj[k])]);
  loadPreset(st.id);
  const objs = $('#pg-objs');
  const paintObjs = () => { objs.innerHTML = casesOf(st.robot).map((c) => `<button class="chip" data-id="${c.id}">${esc(c.short)}</button>`).join(''); };
  paintObjs();
  const SL = [
    { id: 'mass', label: 'Mass', min: 0.05, max: 1.5, step: 0.01, get: (o) => o.mass_kg, set: (o, v) => o.mass_kg = v, f: (v) => `${v.toFixed(2)} kg` },
    { id: 'mu', label: 'Friction μ', min: 0.1, max: 1.0, step: 0.01, get: (o) => o.friction_mu, set: (o, v) => o.friction_mu = v, f: (v) => v.toFixed(2) },
    { id: 'com', label: 'CoM offset', min: -6, max: 6, step: 0.1, get: (o) => o.com_offset_x_m * 100, set: (o, v) => o.com_offset_x_m = +(v / 100).toFixed(4), f: (v) => `${v >= 0 ? '+' : ''}${v.toFixed(1)} cm` },
    { id: 'crush', label: 'Fragile limit', min: 4, max: 60, step: 1, get: (o) => o.max_safe_force_n, set: (o, v) => o.max_safe_force_n = v, f: (v) => `${v.toFixed(0)} N` },
  ];
  $('#pg-sliders').innerHTML = '<h4>Customize the object</h4>' + SL.map((s) => `<div class="sl-row"><label for="sl-${s.id}"><span>${s.label}</span><b id="slv-${s.id}"></b></label><input type="range" id="sl-${s.id}" min="${s.min}" max="${s.max}" step="${s.step}"></div>`).join('');
  const fill = (e) => e.style.setProperty('--p', ((e.value - e.min) / (e.max - e.min) * 100) + '%');
  // Chips, sliders, caption and MJCF are always written from the same st.obj the scene is built from.
  const syncLabels = () => { $('#pg-sub').textContent = objLine(st.obj); $('#pg-mjcf').textContent = G.objectXML(st.obj).replace(/\n\s+/g, '\n  '); };
  const syncUI = () => {
    $$('.chip', objs).forEach((b) => { const on = b.dataset.id === st.id; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); });
    SL.forEach((s) => { const e = $('#sl-' + s.id), v = s.get(st.obj); e.value = v; fill(e); $('#slv-' + s.id).textContent = s.f(+v); });
    syncLabels();
  };
  const out = $('#pg-out');
  const verdict = (r) => `<div class="fcodes"><span class="${r.success ? 'ok' : ''}">${r.success ? 'Holds · carried to the target' : esc(FAIL_TEXT[r.failure] || short(r))}</span></div>`;
  const spinner = (t) => `<h4><span class="spin"></span> ${t}</h4>`;
  const showError = (e) => { console.error(e); out.innerHTML = `<h4 class="bad-c">The simulation stopped.</h4><p style="color:var(--ink2)">Press Reset to start this object again.</p>`; };

  // ---- one run token for every action: a newer action cancels whatever is still in flight
  const btnTest = $('#pg-test'), btnK2 = $('#pg-k2'), btnReset = $('#pg-reset');
  const LABEL = { test: btnTest.textContent, k2: btnK2.textContent };
  let runId = 0, busy = null, abortCtl = null, tmr = 0;
  const setBusy = (kind) => {
    busy = kind;
    btnTest.disabled = btnK2.disabled = !!kind;
    btnTest.innerHTML = kind === 'sim' ? '<span class="spin"></span>Simulating…' : LABEL.test;
    btnK2.innerHTML = kind === 'repair' ? '<span class="spin"></span>Repairing…' : LABEL.k2;
    btnTest.setAttribute('aria-busy', kind === 'sim'); btnK2.setAttribute('aria-busy', kind === 'repair');
  };
  const begin = (kind) => {
    runId++; clearTimeout(tmr);
    if (abortCtl) { abortCtl.abort(); abortCtl = null; }
    setBusy(kind);
    return runId;
  };
  const live = (id) => id === runId;
  const done = (id) => { if (live(id)) setBusy(null); };
  // Headless MuJoCo episode in time-boxed chunks (the page keeps painting); null once superseded.
  const evaluate = (id, obj, params, robot = st.robot) => G.runEpisodeAsync(mj, obj, params, { cancelled: () => !live(id), robot });
  const loadScene = (obj, params, robot = st.robot) => player.load(obj, params, robot);

  // What Repair will do right now: live K2 (server key or a typed key), K2's recorded fix (untouched preset), or the offline planner.
  const liveK2 = () => (SERVER.ok && SERVER.key) || !!$('#pg-key').value.trim();
  const isPreset = () => { const c = byId(st.id); return !!(c.k2 && sameObject(st.obj, c.object)); };
  const nextStep = () => (liveK2() ? 'Now let K2 repair it.'
    : isPreset() ? "Click Repair to replay K2's recorded fix, or enter a K2 key to run live."
    : 'Click Repair to run the offline physics planner, or enter a K2 key for live K2.');
  const naiveText = (r) => `<h4>${r.success ? 'This grasp still holds.' : 'The naive grasp fails.'}</h4>${verdict(r)}<p style="color:var(--ink2)"${r.success ? '' : ' id="pg-next"'}>${r.success ? 'Lower the friction, shift the CoM or drop the fragile limit until it breaks.' : esc(nextStep())}</p>`;
  const naiveResult = async (id) => {          // cached per object; recomputed only when the object changed
    const key = objKey();
    if (st.before && st.beforeKey === key) return st.before;
    const r = await evaluate(id, { ...st.obj }, { ...st.naive });
    if (!r || !live(id)) return null;
    st.before = r; st.beforeKey = key;
    return r;
  };
  const rebuild = async () => {               // the object changed: rebuild the model, replay the naive grasp, verify it
    const id = begin('sim');
    try {
      syncUI(); st.before = null;
      loadScene(st.obj, st.naive);
      out.innerHTML = spinner('Simulating the naive grasp…');
      const r = await naiveResult(id);
      if (r) out.innerHTML = naiveText(r);
    } catch (e) { if (live(id)) showError(e); } finally { done(id); }
  };
  SL.forEach((s) => { const e = $('#sl-' + s.id);
    e.addEventListener('input', () => {
      begin('sim');                            // cancel now; rebuild once the slider rests
      s.set(st.obj, +e.value); st.before = null; fill(e); $('#slv-' + s.id).textContent = s.f(+e.value); syncLabels();
      tmr = setTimeout(rebuild, 260);
    }); });
  objs.addEventListener('click', (e) => { const b = e.target.closest('.chip'); if (!b) return; loadPreset(b.dataset.id); rebuild(); });
  // Switching arms keeps the object exactly as customised; only the robot (and its transferred grasp) changes.
  let pick = 0;
  robotSwitch($('#pg-robot'), async (r) => {
    const my = ++pick; begin('sim');
    if (!G.robotInstalled(r)) { player.veil(`Loading ${RNAME(r)}…`); out.innerHTML = spinner(`Loading ${esc(RNAME(r))}…`); }
    try { await ensureRobot(r); } catch (e) { console.error(e); if (my === pick) { player.veil(null); showError(e); done(runId); } return; }
    if (my !== pick) return;
    player.veil(null);
    const c = caseFor(r, baseOf(byId(st.id)));
    st.robot = r; st.id = c.id; st.naive = { ...c.naive_params }; st.before = null; st.beforeKey = '';
    paintObjs(); rebuild();
  });
  btnReset.addEventListener('click', () => { loadPreset(st.id); rebuild(); });
  btnTest.addEventListener('click', async () => {
    if (busy) return;
    const id = begin('sim');
    try {
      loadScene(st.obj, st.naive);
      if (!(st.before && st.beforeKey === objKey())) out.innerHTML = spinner('Simulating the naive grasp…');
      const r = await naiveResult(id);
      if (r) out.innerHTML = naiveText(r);
    } catch (e) { if (live(id)) showError(e); } finally { done(id); }
  });

  // ---- repair result
  const diffTable = (naive, p, col) => `<div class="diff" style="background:var(--band)"><div class="diff-row diff-head"><span>Parameter</span><span class="nv">Naive</span><span class="kv">${col}</span></div>${Object.keys(PNAME).map((k) => { const a = naive[k], b = +p[k], ch = Math.abs(a - b) > 1e-9; return `<div class="diff-row"><span>${PNAME[k][0]}</span><span class="nv">${pv(k, a)}</span><span class="kv${ch ? ' ch' : ''}">${pv(k, b)}</span></div>`; }).join('')}</div>`;
  const showRepair = (obj, naive, res, robot) => {
    loadScene(obj, res.params, robot);
    const a = res.after, head = res.title || (res.source === 'planner' ? 'Physics repair' : res.source === 'recorded' ? 'K2 repair · recorded run' : 'K2 repair');
    const tag = res.impossible ? '<span class="bad-c">No safe grasp exists</span>' : a.success ? '<span class="ok-c">Holds</span>' : '<span class="bad-c">Still fails</span>';
    out.innerHTML = `<h4>${esc(head)} · ${tag}</h4>
      ${res.diag ? `<p>${esc(res.diag)}</p>` : ''}${diffTable(naive, res.params, res.source === 'planner' ? 'Repair' : 'K2')}${verdict(a)}
      ${res.foot ? `<p class="note">${esc(res.foot)}</p>` : ''}
      ${res.reasoning ? `<details class="trace" style="background:var(--band)"><summary>K2's full reasoning</summary><pre class="thin-scroll">${esc(res.reasoning)}</pre></details>` : ''}`;
  };
  const cm = (x) => `${x >= 0 ? '+' : ''}${fmt(x * 100, 1)} cm`;
  const plannerDiag = (obj, plan, p, robot) => {
    const lim = obj.max_safe_force_n;
    if (plan.reason === 'topples') return `The centre of mass sits ${cm(obj.com_offset_x_m)} off-centre, past the edge of the object's ${fmt(G.footprintHalfX(obj) * 100, 1)} cm half-base, so it falls over before the gripper arrives. No grasp can pick it up.`;
    if (plan.reason === 'fragile') return `Lifting ${fmt(obj.mass_kg, 2)} kg at μ ${fmt(obj.friction_mu, 2)} needs at least ${fmt(plan.minForceAny, 1)} N of grip, but the ${lim} N fragile limit allows only ${fmt(plan.maxForce, 1)} N. Any grip either crushes it or drops it.`;
    if (plan.reason === 'gripper') return `Lifting ${fmt(obj.mass_kg, 2)} kg at μ ${fmt(obj.friction_mu, 2)} needs at least ${fmt(plan.minForceAny, 1)} N of grip, more than the ${esc(G.ROBOTS[robot].gripper)}'s ${G.ROBOTS[robot].gripForceMax} N maximum. Make it lighter or less slippery.`;
    const parts = [`Needs at least ${fmt(plan.minForce, 1)} N of grip to stop slipping${plan.limitedBy === 'fragile' ? ` and at most ${fmt(plan.maxForce, 1)} N to stay under the ${lim} N limit` : ''}.`,
      `Grips at ${fmt(p.grip_force_n, 1)} N and lifts at ${fmt(p.lift_accel_mps2, 2)} m/s²`];
    if (Math.abs(obj.com_offset_x_m) > 0.003) parts[1] += Math.abs(p.grasp_offset_x_m - obj.com_offset_x_m) < 0.002 ? ', centred on the CoM' : ', as close to the CoM as the fingers allow';
    return parts.join(' ') + '.';
  };
  // Offline repair: K2's recorded fix for an untouched preset, otherwise a physics-derived grasp,
  // verified and refined in this tab's MuJoCo.
  const offlineRepair = async (id, obj, naive, before, onRun) => {
    const c = byId(st.id), robot = c.robot;
    if (c.k2 && sameObject(obj, c.object)) {
      onRun(1);
      const after = await evaluate(id, obj, c.k2.repaired_params, robot);
      if (!after) return null;
      if (after.success) return { source: 'recorded', params: c.k2.repaired_params, after, diag: crispDiag(c), reasoning: c.k2.diagnosis + (c.k2.reasoning ? '\n\n' + c.k2.reasoning : '') };
    }
    let n = 0;
    const r = await G.repairOffline(obj, naive, (p) => { onRun(++n); return evaluate(id, obj, p, robot); }, { robot });
    if (!r) return null;
    return { source: 'planner', params: r.params, after: r.after, impossible: !r.plan.feasible, diag: plannerDiag(obj, r.plan, r.params, robot),
      foot: !r.plan.feasible ? 'Showing the best possible grasp, simulated in MuJoCo.'
        : r.after.success ? `Planned from the object's physics and verified in MuJoCo in your browser (${r.attempts.length} run${r.attempts.length > 1 ? 's' : ''}).`
        : `None of ${r.attempts.length} grasps verified in MuJoCo held this object. Add a K2 key to let K2 search further.` };
  };
  // Live K2: through the local server's /api/repair, or straight from the browser with a visitor's key.
  // Every proposal is re-run here in MuJoCo; failures go back to K2 (closed loop, up to 3 proposals).
  const liveRepair = async (id, obj, naive, before, key, setHead, robot) => {
    const failed = { ...before }; delete failed.trace;
    const ac = new AbortController(); abortCtl = ac;
    const previous = []; let last = null, err = '';
    for (let attempt = 1; attempt <= 3; attempt++) {
      let k2;
      try {
        if (SERVER.ok) {
          const h = { 'Content-Type': 'application/json' }; if (key) h['X-K2-Api-Key'] = key;
          const r = await fetch('api/repair', { method: 'POST', headers: h, signal: ac.signal, body: JSON.stringify({ title: `Custom ${obj.name}`, robot, object: obj, naive_params: naive, failed, previous_attempts: previous }) });
          const j = await r.json().catch(() => ({}));
          if (!r.ok || !j.ok) { err = j.error || 'HTTP ' + r.status; if (r.status === 401 || (r.status >= 500 && r.status !== 502)) break; continue; }
          k2 = j.k2;
        } else {
          k2 = await callK2Direct(key, { title: `Custom ${obj.name}`, robot, object: obj, naive_params: naive }, failed, previous, { signal: ac.signal });
        }
      } catch (e) {
        if (!live(id)) return null;
        err = e.status === 401 || e.status === 403 ? 'the K2 key was rejected'
          : e.network || e.name === 'TypeError' ? 'the K2 key may be invalid, or the request was blocked before K2 answered'
          : e.message || String(e);
        if (e.status === 401 || e.status === 403 || e.network || e.name === 'TypeError') break;
        continue;
      }
      if (!live(id)) return null;
      setHead(`K2 proposal ${attempt} · verifying in MuJoCo…`);
      const params = k2.repaired_params, after = await evaluate(id, obj, params, robot);
      if (!after) return null;
      last = { source: 'k2', params, after, diag: firstSentence(k2.diagnosis),
        reasoning: [k2.diagnosis, ...(k2.changes_summary || []).map((x) => '• ' + x), k2.reasoning || ''].filter(Boolean).join('\n\n') };
      if (after.success) return last;
      previous.push({ repaired_params: params, mujoco_failure: after.failure, detail: after.detail, telemetry: after.telemetry });
      setHead('Refining the grasp with K2…');
    }
    return last || { error: err || 'no usable reply' };
  };
  const keyIn = $('#pg-key'), status = $('#pg-k2-status');
  btnK2.addEventListener('click', async () => {
    if (busy) return;
    const id = begin('repair');
    const obj = { ...st.obj }, naive = { ...st.naive }, robot = st.robot, t0 = performance.now();
    let head = 'Checking the naive grasp…';
    const paint = () => { if (live(id)) out.innerHTML = spinner(`${esc(head)} <span class="timer">${((performance.now() - t0) / 1000).toFixed(1)} s</span>`); };
    const setHead = (h) => { head = h; paint(); };
    const timer = setInterval(paint, 100); paint();
    try {
      const before = await naiveResult(id);
      if (!before) return;
      if (before.success) {
        loadScene(obj, naive, robot);
        out.innerHTML = `<h4>Nothing to repair yet.</h4><p style="color:var(--ink2)">This grasp holds. Break it first — lower the friction, shift the CoM or drop the fragile limit.</p>`;
        return;
      }
      const key = keyIn.value.trim();
      let res = null, note = '';
      if ((SERVER.ok && SERVER.key) || key) {
        setHead('K2 is diagnosing the failure…');
        res = await liveRepair(id, obj, naive, before, key, setHead, robot);
        if (!live(id)) return;
        if (res && res.error) { note = `Live K2 call failed: ${res.error}. Showing the offline repair instead.`; res = null; }
      }
      if (!res) {
        setHead('Planning a grasp from the physics…');
        res = await offlineRepair(id, obj, naive, before, (n) => setHead(`Verifying in MuJoCo · run ${n}…`));
        if (!res || !live(id)) return;
        if (note) res.foot = `${note} ${res.foot || ''}`.trim();
      }
      clearInterval(timer);
      showRepair(obj, naive, res, robot);
    } catch (e) { if (live(id)) showError(e); } finally { clearInterval(timer); done(id); }
  });

  // ---- K2 connection status: server key, a visitor's key (sent straight to K2), or offline physics repair
  const setStatus = () => {
    $('#pg-keywrap').style.display = SERVER.ok && SERVER.key ? 'none' : '';
    const typed = !!keyIn.value.trim();
    status.innerHTML = SERVER.ok && SERVER.key ? '<span class="k2dot on"></span>Live K2 ready'
      : typed ? '<span class="k2dot on"></span>Live K2 · your key stays in this tab'
      : '<span class="k2dot"></span>Offline physics repair · add a K2 key for live K2';
    const next = $('#pg-next'); if (next) next.textContent = nextStep();
  };
  keyIn.addEventListener('input', setStatus);
  fetch('api/health', { cache: 'no-store' }).then((r) => (r.ok ? r.json() : null)).then((j) => { if (j && j.ok) Object.assign(SERVER, { ok: true, key: !!j.k2_key_available, model: j.model }); setStatus(); }).catch(() => setStatus());
  setStatus();
  rebuild();
  window.GripLab.playground = {
    player, st, rebuild,
    set(id, v) { const s = SL.find((x) => x.id === id); s.set(st.obj, v); rebuild(); },
    select(id) { const b = $(`#pg-objs .chip[data-id="${id}"]`); if (b) b.click(); },
    setRobot: (r) => $(`#pg-robot button[data-mode="${r}"]`).click(),
    // What the visitor sees, for checks: selected chip, sliders, caption and the object inside the live model.
    state() {
      const ep = player.ep, on = $('#pg-objs .chip.on');
      return { runId, busy, robot: st.robot, sceneRobot: ep && ep.robot.id, chip: on && on.dataset.id, caption: $('#pg-sub').textContent,
        sliders: Object.fromEntries(SL.map((s) => [s.id, +$('#sl-' + s.id).value])), obj: { ...st.obj },
        scene: ep && { name: ep.obj.name, mass_kg: ep.obj.mass_kg, model_mass_kg: +ep.m.body_mass[ep.obody].toFixed(4), friction_mu: ep.obj.friction_mu,
          model_friction: +ep.m.geom_friction[3 * ep.firstObjGeom].toFixed(4), com_offset_x_m: ep.obj.com_offset_x_m, max_safe_force_n: ep.obj.max_safe_force_n,
          caption: objLine(ep.obj), params: { ...ep.params } } };
    },
  };
}

/* ------------------------------------------------------------------ table + FAQ */
function initTable() {
  const rows = [
    ['Grasp', 'Copied from another gripper', 'Re-planned by K2 Horizon'],
    ['Robots', 'Tuned for one gripper', 'One loop for a 6-DoF YAM and a 7-DoF Panda'],
    ['Physics', 'Assumed to transfer', 'Real rigid-body contact, simulated live'],
    ['Off-centre weight', 'Tumbles in the fingers', 'Grip moved onto the centre of mass'],
    ['Fragile glass', 'Squeezed past its limit', 'Grip tuned between slip and crush'],
    ['Tight clearance', 'Fingertips land on the object', 'Wider approach, new grasp height'],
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
    ['Why two different robots?', `<p>To show the loop is not tuned to one arm. The I2RT YAM is a compact 6-DoF arm with a 38 N crank gripper; the Franka Panda is a 7-DoF redundant arm with a 70 N Franka Hand, small rubber fingertip pads and a palm that sits just above them. The same MuJoCo telemetry, the same K2 Horizon request and the same verification repair both.</p>`],
    ['If the offline planner can repair custom objects, what does K2 Horizon add?', `<p>The offline planner is a hand-derived closed-form model calibrated for these two grippers and these four object parameters: it can only solve the failures it was coded for. K2 Horizon gets no solver. It reads the raw MuJoCo failure telemetry — contact forces, tilt, slip, what happened before the fingers closed — reasons out the physical cause, and synthesises all five grasp parameters itself. Both are held to the same test: the grasp must hold when MuJoCo re-runs it.</p>`],
    ['Can I test my own object?', `<p>Yes. In the <a href="#playground">Playground</a>, pick either arm, change mass, friction, centre of mass or fragility, run the grasp, and let K2 repair it.</p>`],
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
  window.GripLab.ensureRobot = ensureRobot;
  requestAnimationFrame(loop);
  // Prefetch the second arm once the first is on screen, so the first switch is instant.
  setTimeout(() => ensureRobot('panda').then(fillStats).catch((e) => console.error(e)), 1200);
}
boot();
