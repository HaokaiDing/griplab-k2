#!/usr/bin/env node
// Headless runner for the real MuJoCo WASM grasp episode (used by the K2 benchmark script and tests).
// stdin: {"jobs":[{"case_id":"tool","params":{...},"object":{...optional override...},"robot":"yam|panda"}], "trace":false}
// (robot defaults to the case's robot, else "yam")
// stdout: {"results":[summary, ...]}
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import loadMujoco from '../vendor/mujoco/mujoco_wasm.js';
import * as G from './griplab_sim.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
if (process.argv.includes('--describe')) {
  process.stdout.write(JSON.stringify({
    cases: G.CASES.map((c) => ({ ...c, param_bounds: G.paramBounds(c.object, c.robot) })),
    constants: { grip_force_max_n: G.GRIP_FORCE_MAX, opening_max_m: G.OPENING_MAX, lift_height_m: G.LIFT_HEIGHT,
      hold_s: G.HOLD_S, timestep_s: G.TIMESTEP, object_xy_m: G.OBJ_POS, target_xy_m: G.TARGET_POS },
    robots: Object.fromEntries(G.ROBOT_IDS.map((r) => { const R = G.ROBOTS[r];
      return [r, { name: R.name, label: R.label, dof: R.dof, arm: R.arm, grip_force_max_n: R.gripForceMax, opening_max_m: R.openingMax,
        grasp_height_min_m: R.graspHeightMin, fingertips_below_grasp_height_m: R.tipsBelow, palm_above_grasp_height_m: R.palmAbove ?? null }]; })),
    param_keys: G.PARAM_KEYS,
  }) + '\n');
  process.exit(0);
}
if (process.argv.includes('--k2-messages')) {   // the browser's K2 request, for the parity test with griplab_k2.py
  const { buildRepairMessages, buildRequestBody } = await import('../app/k2.mjs');
  const { case: c, failed, previous } = JSON.parse(fs.readFileSync(0, 'utf8'));
  process.stdout.write(JSON.stringify(buildRequestBody(buildRepairMessages(c, failed, previous))) + '\n');
  process.exit(0);
}
// WASM heap size, observed through Memory.grow (the module does not export its heap).
let wasmMem = null;
const grow = WebAssembly.Memory.prototype.grow;
WebAssembly.Memory.prototype.grow = function (pages) { wasmMem = this; return grow.call(this, pages); };
const heapMB = () => (wasmMem ? Math.round(wasmMem.buffer.byteLength / 1048576) : 0);
const input = JSON.parse(fs.readFileSync(0, 'utf8') || '{}');
const mj = await loadMujoco();
for (const r of G.ROBOT_IDS) await G.installRobot(mj, r, async (p) => fs.readFileSync(path.join(ROOT, 'assets', r, p)));
if (process.argv.includes('--lifecycle')) {
  // Model lifecycle checks for the playground: object switching, idempotent dispose, cancellation, heap.
  const out = { switches: [], heap_mb: [], robot_switch_heap_mb: [], robot_switches: [] };
  for (const id of ['tool', 'bottle', 'beaker', 'panda_tool', 'beaker', 'panda_beaker', 'panda_bottle', 'bottle']) {
    const c = G.CASES.find((x) => x.id === id);
    const obj = { ...c.object, mass_kg: +(c.object.mass_kg + 0.11).toFixed(2) };
    const ep = new G.GraspEpisode(mj, obj, c.naive_params, c.robot);
    ep.step(200);
    out.switches.push({ id, robot: c.robot, nu: ep.m.nu, mass_kg: obj.mass_kg, model_mass_kg: +ep.m.body_mass[ep.obody].toFixed(4),
      model_friction: +ep.m.geom_friction[3 * ep.firstObjGeom].toFixed(4), friction_mu: obj.friction_mu });
    ep.dispose(); ep.dispose(); ep.step(10);                      // second dispose and late step are no-ops
    out.double_dispose_ok = true;
  }
  let polls = 0;
  const c0 = G.CASES[0];
  out.cancelled = await G.runEpisodeAsync(mj, c0.object, c0.naive_params, { cancelled: () => ++polls > 2 });
  out.async_equals_sync = JSON.stringify(await G.runEpisodeAsync(mj, c0.object, c0.naive_params)) === JSON.stringify(G.runEpisode(mj, c0.object, c0.naive_params));
  for (let i = 0; i < (input.episodes || 24); i++) { const c = G.CASES[i % 3]; G.runEpisode(mj, c.object, c.naive_params); out.heap_mb.push(heapMB()); }
  // Rapid YAM <-> Panda switching, as the page's robot switcher does: build, step, dispose (twice), repeat.
  for (let i = 0; i < (input.robot_switches || 24); i++) {
    const c = G.casesFor(i % 2 ? 'panda' : 'yam')[i % 3];
    const ep = new G.GraspEpisode(mj, c.object, c.naive_params, c.robot);
    ep.step(400); out.robot_switches.push(`${c.robot}:${ep.m.nu}`);
    ep.dispose(); ep.dispose();
    out.robot_switch_heap_mb.push(heapMB());
  }
  { const c = G.casesFor('panda')[0]; out.panda_async_equals_sync = JSON.stringify(await G.runEpisodeAsync(mj, c.object, c.naive_params, { robot: 'panda' })) === JSON.stringify(G.runEpisode(mj, c.object, c.naive_params, 'panda')); }
  process.stdout.write(JSON.stringify(out) + '\n');
  process.exit(0);
}
const results = [];
for (const job of input.jobs || []) {
  const c = G.CASES.find((x) => x.id === job.case_id);
  const obj = { ...(c ? c.object : {}), ...(job.object || {}) };
  const params = { ...(c ? c.naive_params : {}), ...(job.params || {}) };
  const robot = job.robot || (c ? c.robot : 'yam');
  const t0 = Date.now();
  if (job.mode === 'repair_offline') {      // the playground's offline repair, verified in MuJoCo
    const before = G.runEpisode(mj, obj, params, robot);
    const r = await G.repairOffline(obj, params, (p) => G.runEpisode(mj, obj, p, robot), { robot });
    const strip = (x) => { const y = { ...x }; delete y.trace; return y; };
    results.push({ before: strip(before), plan: r.plan, params: r.params, after: strip(r.after), runs: r.attempts.length, wall_ms: Date.now() - t0 });
    continue;
  }
  const s = G.runEpisode(mj, obj, params, robot);
  if (!input.trace) delete s.trace;
  s.params = params; s.robot = robot; s.wall_ms = Date.now() - t0; s.engine = 'mujoco-js@0.0.7 (MuJoCo WebAssembly), mj_step @ 500 Hz';
  results.push(s);
}
process.stdout.write(JSON.stringify({ results }) + '\n');
