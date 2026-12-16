#!/usr/bin/env node
// Headless runner for the real MuJoCo WASM grasp episode (used by the K2 benchmark script and tests).
// stdin: {"jobs":[{"case_id":"tool","params":{...},"object":{...optional override...}}], "trace":false}
// stdout: {"results":[summary, ...]}
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import loadMujoco from '../vendor/mujoco/mujoco_wasm.js';
import * as G from './griplab_sim.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
if (process.argv.includes('--describe')) {
  process.stdout.write(JSON.stringify({
    cases: G.CASES.map((c) => ({ ...c, param_bounds: G.paramBounds(c.object) })),
    constants: { grip_force_max_n: G.GRIP_FORCE_MAX, opening_max_m: G.OPENING_MAX, lift_height_m: G.LIFT_HEIGHT,
      hold_s: G.HOLD_S, timestep_s: G.TIMESTEP, object_xy_m: G.OBJ_POS, target_xy_m: G.TARGET_POS },
    param_keys: G.PARAM_KEYS,
  }) + '\n');
  process.exit(0);
}
const input = JSON.parse(fs.readFileSync(0, 'utf8') || '{}');
const mj = await loadMujoco();
await G.installAssets(mj, async (p) => fs.readFileSync(path.join(ROOT, 'assets', 'yam', p)));
const results = [];
for (const job of input.jobs || []) {
  const c = G.CASES.find((x) => x.id === job.case_id);
  const obj = { ...(c ? c.object : {}), ...(job.object || {}) };
  const params = { ...(c ? c.naive_params : {}), ...(job.params || {}) };
  const t0 = Date.now();
  const s = G.runEpisode(mj, obj, params);
  if (!input.trace) delete s.trace;
  s.params = params; s.wall_ms = Date.now() - t0; s.engine = 'mujoco-js@0.0.7 (MuJoCo WebAssembly), mj_step @ 500 Hz';
  results.push(s);
}
process.stdout.write(JSON.stringify({ results }) + '\n');
