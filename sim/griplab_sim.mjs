// GripLab real-physics core: MuJoCo WebAssembly (mujoco-js 0.0.7) + I2RT YAM 6-DoF arm.
// Runs unchanged in Node (benchmarks/tests) and in the browser (live page).
// Every joint angle, finger displacement, object pose and contact force comes from mj_step.

export const GRIP_FORCE_MAX = 38;       // N, safe linear force limit of the YAM crank gripper (mjlab yam_constants)
export const OPENING_MAX = 0.074;       // m, inner gap between finger plates at full stroke
export const LIFT_HEIGHT = 0.15;        // m
export const HOLD_S = 1.0;              // s of verified hold at the target
export const TIMESTEP = 0.002;

export const PARAM_KEYS = ['grasp_offset_x_m', 'grasp_height_m', 'grip_force_n', 'lift_accel_mps2', 'pregrasp_opening_m'];
export function paramBounds(obj) {
  return {
    grasp_offset_x_m: [-0.08, 0.08],
    grasp_height_m: [0.025, Math.max(0.026, obj.height_m - 0.008)],
    grip_force_n: [2, GRIP_FORCE_MAX],
    lift_accel_mps2: [0.2, 4.0],
    pregrasp_opening_m: [0.02, OPENING_MAX],
  };
}

// ---------------------------------------------------------------------------------------------
// Benchmark scenarios (SI units). shape: tool = handle box + steel head, cylinder = bottle/beaker.
// ---------------------------------------------------------------------------------------------
export const CASES = [
  {
    id: 'tool', title: 'Off-Center Weighted Tool', short: 'Weighted Tool',
    story: 'A steel head pulls the centre of mass 4.5 cm down a smooth lacquered handle.',
    source: 'Parallel gripper tuned on a balanced bar',
    object: { name: 'Off-Center Weighted Tool', shape: 'tool', mass_kg: 0.62, friction_mu: 0.35, torsional_mu: 0.004,
      com_offset_x_m: 0.045, half_width_m: 0.016, height_m: 0.044, length_m: 0.22, max_safe_force_n: 60 },
    naive_params: { grasp_offset_x_m: 0.0, grasp_height_m: 0.028, grip_force_n: 20, lift_accel_mps2: 3.0, pregrasp_opening_m: 0.05 },
  },
  {
    id: 'bottle', title: 'Tall Slippery Bottle', short: 'Wet Bottle',
    story: 'Condensation drops friction to 0.25 on a 17 cm bottle that is wider than the source gripper expects.',
    source: 'Parallel gripper tuned on a 4 cm can',
    object: { name: 'Tall Slippery Bottle', shape: 'cylinder', mass_kg: 0.45, friction_mu: 0.25, torsional_mu: 0.003,
      com_offset_x_m: 0.0, half_width_m: 0.025, height_m: 0.17, max_safe_force_n: 60 },
    naive_params: { grasp_offset_x_m: 0.0, grasp_height_m: 0.15, grip_force_n: 10, lift_accel_mps2: 3.0, pregrasp_opening_m: 0.045 },
  },
  {
    id: 'beaker', title: 'Fragile Glass Beaker', short: 'Glass Beaker',
    story: 'Thin borosilicate wall rated for 12 N of contact force — the source policy squeezes at 35 N.',
    source: 'Parallel gripper tuned on a steel can',
    object: { name: 'Fragile Glass Beaker', shape: 'cylinder', glass: true, mass_kg: 0.28, friction_mu: 0.5, torsional_mu: 0.003,
      com_offset_x_m: 0.0, half_width_m: 0.03, height_m: 0.11, max_safe_force_n: 12 },
    naive_params: { grasp_offset_x_m: 0.0, grasp_height_m: 0.055, grip_force_n: 35, lift_accel_mps2: 3.0, pregrasp_opening_m: 0.072 },
  },
];

export const OBJ_POS = [0.30, 0.0];            // object centre on the table (m)
export const TARGET_POS = [0.20, 0.24];        // green placement pad
export const TABLE_Z = -0.15;                  // table surface; the YAM base sits on a 15 cm riser

// ---------------------------------------------------------------------------------------------
// MJCF scene builder
// ---------------------------------------------------------------------------------------------
const f = (x, n = 5) => (+x).toFixed(n).replace(/\.?0+$/, '') || '0';

export function objectXML(obj) {
  const m = obj.mass_kg, mu = obj.friction_mu, tmu = obj.torsional_mu ?? 0.003;
  const fr = `${f(mu)} ${f(tmu)} 0.0001`;
  const common = `condim="4" priority="1" friction="${fr}" solref="0.004 1" solimp="0.95 0.99 0.001"`;
  if (obj.shape === 'tool') {
    const L = obj.length_m / 2, w = obj.half_width_m, h = obj.height_m / 2;
    // inertia of a slender bar about its CoM (approx.)
    const ixx = m * (4 * w * w + 4 * h * h) / 12, iyy = m * (4 * L * L + 4 * h * h) / 12, izz = m * (4 * L * L + 4 * w * w) / 12;
    return `<body name="object" pos="${f(OBJ_POS[0])} ${f(OBJ_POS[1])} ${f(TABLE_Z + h + 0.0005)}">
      <freejoint name="object_free"/>
      <inertial pos="${f(obj.com_offset_x_m)} 0 0" mass="${f(m)}" diaginertia="${f(ixx, 7)} ${f(iyy, 7)} ${f(izz, 7)}"/>
      <geom name="obj_handle" type="box" size="${f(L - 0.02)} ${f(w)} ${f(h)}" pos="-0.02 0 0" ${common} rgba="0.74 0.52 0.32 1"/>
      <geom name="obj_head" type="box" size="0.02 ${f(w * 0.8)} ${f(h * 1.4)}" pos="${f(L - 0.02)} 0 ${f(h * 0.4)}" ${common} rgba="0.6 0.62 0.66 1"/>
    </body>`;
  }
  const r = obj.half_width_m, h = obj.height_m / 2;
  const ixx = m * (3 * r * r + 4 * h * h) / 12, izz = m * r * r / 2;
  return `<body name="object" pos="${f(OBJ_POS[0])} ${f(OBJ_POS[1])} ${f(TABLE_Z + h + 0.0005)}">
      <freejoint name="object_free"/>
      <inertial pos="${f(obj.com_offset_x_m)} 0 0" mass="${f(m)}" diaginertia="${f(ixx, 7)} ${f(ixx, 7)} ${f(izz, 7)}"/>
      <geom name="obj_body" type="cylinder" size="${f(r)} ${f(h)}" ${common} rgba="0.2 0.45 0.7 1"/>
    </body>`;
}

export function sceneXML(obj, params) {
  const F = Math.min(GRIP_FORCE_MAX, Math.max(0.5, +params.grip_force_n));
  return `<mujoco model="griplab">
  <include file="yam_griplab.xml"/>
  <option timestep="${TIMESTEP}" cone="elliptic" impratio="10" integrator="implicitfast"/>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 ${f(TABLE_Z)}" size="0.9 0.9 0.05" friction="0.8 0.005 0.0001" rgba="0.95 0.95 0.96 1"/>
    <geom name="riser" type="box" pos="-0.02 0 ${f(TABLE_Z / 2)}" size="0.07 0.07 ${f(-TABLE_Z / 2 - 0.0005)}" contype="0" conaffinity="0" rgba="0.2 0.2 0.22 1"/>
    <site name="target" pos="${f(TARGET_POS[0])} ${f(TARGET_POS[1])} ${f(TABLE_Z + 0.001)}" size="0.045 0.001" type="cylinder" rgba="0.1 0.6 0.3 0.4"/>
    ${objectXML(obj)}
  </worldbody>
  <keyframe><key name="home" qpos="0 1.047 1.05 -0.9 0 0 0.0185 -0.0185 ${f(OBJ_POS[0])} ${f(OBJ_POS[1])} ${f(TABLE_Z + obj.height_m / 2 + 0.0005)} 1 0 0 0"/></keyframe>
</mujoco>`.replace('<actuator>', '<actuator>').replace(/forcerange="-38 38"/, `forcerange="-${f(F)} ${f(F)}"`);
}

// ---------------------------------------------------------------------------------------------
// Runtime: one MuJoCo module, many models
// ---------------------------------------------------------------------------------------------
const ROBOT_FILES = ['yam_griplab.xml'];
const MESHES = ['d405.stl', 'model2.stl', ...Array.from({ length: 16 }, (_, i) => `model2__${i + 2}.stl`)];

export async function installAssets(mj, readFile) {
  // readFile(relativePath) -> Promise<Uint8Array|string>, relative to assets/yam/
  try { mj.FS.mkdir('/griplab'); mj.FS.mkdir('/griplab/assets'); } catch (_) { /* exists */ }
  const robot = await readFile('yam_griplab.xml');
  mj.FS.writeFile('/griplab/yam_griplab.xml', robot);
  await Promise.all(MESHES.map(async (m) => mj.FS.writeFile('/griplab/assets/' + m, await readFile('assets/' + m))));
}

export function compile(mj, obj, params) {
  let xml = sceneXML(obj, params);
  // gripper force limit = grip_force_n (the actuator saturates at this force when squeezing)
  mj.FS.writeFile('/griplab/scene.xml', xml);
  const model = mj.MjModel.loadFromXML('/griplab/scene.xml');
  const gid = actuatorId(mj, model, 'a_gripper');
  const F = Math.min(GRIP_FORCE_MAX, Math.max(0.5, +params.grip_force_n));
  model.actuator_forcerange[2 * gid] = -F; model.actuator_forcerange[2 * gid + 1] = F;
  return { model, xml };
}
const OBJ = (mj, key) => mj.mjtObj[key].value;
export const actuatorId = (mj, m, n) => mj.mj_name2id(m, OBJ(mj, 'mjOBJ_ACTUATOR'), n);
export const bodyId = (mj, m, n) => mj.mj_name2id(m, OBJ(mj, 'mjOBJ_BODY'), n);
export const geomId = (mj, m, n) => mj.mj_name2id(m, OBJ(mj, 'mjOBJ_GEOM'), n);
export const siteId = (mj, m, n) => mj.mj_name2id(m, OBJ(mj, 'mjOBJ_SITE'), n);

// ---------------------------------------------------------------------------------------------
// Small math
// ---------------------------------------------------------------------------------------------
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const minjerk = (u) => (u <= 0 ? 0 : u >= 1 ? 1 : u * u * u * (10 - 15 * u + 6 * u * u));
function solve6(A, b, lambda) { // (J J^T + λ²I) y = b  -> returns y (n=6 rows)
  const n = b.length, M = A.map((r, i) => r.slice()), y = b.slice();
  for (let i = 0; i < n; i++) M[i][i] += lambda * lambda;
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]]; [y[c], y[p]] = [y[p], y[c]];
    for (let r = c + 1; r < n; r++) { const k = M[r][c] / M[c][c]; for (let j = c; j < n; j++) M[r][j] -= k * M[c][j]; y[r] -= k * y[c]; }
  }
  for (let c = n - 1; c >= 0; c--) { let s = y[c]; for (let j = c + 1; j < n; j++) s -= M[c][j] * y[j]; y[c] = s / M[c][c]; }
  return y;
}
export function quatRotate(q, v) { // rotate v by unit quaternion q = [w,x,y,z]
  const [w, x, y, z] = q, [a, b, c] = v;
  const tx = 2 * (y * c - z * b), ty = 2 * (z * a - x * c), tz = 2 * (x * b - y * a);
  return [a + w * tx + y * tz - z * ty, b + w * ty + z * tx - x * tz, c + w * tz + x * ty - y * tx];
}
const quatConj = (q) => [q[0], -q[1], -q[2], -q[3]];
export function quatToTiltDeg(q) { // tilt of the object's z axis from world z
  const [w, x, y, z] = q; const zz = 1 - 2 * (x * x + y * y);
  return Math.acos(Math.max(-1, Math.min(1, zz))) * 180 / Math.PI;
}

// ---------------------------------------------------------------------------------------------
// Grasp episode: IK waypoints + gripper control + physics-based classification
// ---------------------------------------------------------------------------------------------
// Pad centre in grasp_site frame (measured from the YAM finger plate geometry).
// The YAM fingers carry two plates each (site x = +14 mm and -13 mm, inner faces at y = +/-18.9 mm) with
// friction-pad spheres at site z in [-4, 14] mm. The grip centre is therefore at site (0, 0, +5 mm);
// the plate tips reach 23 mm beyond it, so grasps lower than ~2.5 cm above the table hit the table.
const PAD_IN_SITE = [0.012, 0, 0.005];
const FINGER_SPEED = 0.06;   // m/s per finger while closing
const FORCE_TAU = 0.03;      // s, low-pass of the contact-force sensor (strips single-step impact spikes)

export class GraspEpisode {
  constructor(mj, obj, params) {
    this.mj = mj; this.obj = obj; this.params = { ...params };
    const { model, xml } = compile(mj, obj, params);
    this.m = model; this.xml = xml;
    this.d = new mj.MjData(model);
    this.ik = new mj.MjData(model);
    const m = model;
    this.sid = siteId(mj, m, 'grasp_site');
    this.obody = bodyId(mj, m, 'object');
    this.objGeoms = new Set(); for (let g = 0; g < m.ngeom; g++) if (m.geom_bodyid[g] === this.obody) this.objGeoms.add(g);
    this.firstObjGeom = Math.min(...this.objGeoms);
    this.leftBodies = new Set(['link_left_finger', 'lf_rot', 'lf_down'].map((n) => bodyId(mj, m, n)));
    this.rightBodies = new Set(['link_right_finger', 'rf_rot', 'rf_down'].map((n) => bodyId(mj, m, n)));
    this.tableGeom = geomId(mj, m, 'table');
    this.objQadr = m.jnt_qposadr[mj.mj_name2id(m, OBJ(mj, 'mjOBJ_JOINT'), 'object_free')];
    mj.mj_resetDataKeyframe(m, this.d, 0);
    mj.mj_forward(m, this.d);
    for (let i = 0; i < 6; i++) this.d.ctrl[i] = this.d.qpos[i];
    this.d.ctrl[6] = this.d.qpos[6];
    this.objStart = this.objPos();
    this.plan();
    this.t = 0; this.tele = []; this.events = []; this.result = null;
    this.maxForce = { left: 0, right: 0, total: 0 }; this.maxTilt = 0; this.maxTiltPre = 0; this.maxShiftPre = 0;
    this.holdOk = 0; this.phase = 'approach';
  }
  dispose() { try { this.d.delete(); this.ik.delete(); this.m.delete(); } catch (_) { /* */ } }

  objPos() { const a = this.objQadr, q = this.d.qpos; return [q[a], q[a + 1], q[a + 2]]; }
  objQuat() { const a = this.objQadr + 3, q = this.d.qpos; return [q[a], q[a + 1], q[a + 2], q[a + 3]]; }

  // --- forward kinematics of the pad centre on the scratch MjData
  padPose(q) {
    const { mj, m, ik } = this;
    for (let i = 0; i < 6; i++) ik.qpos[i] = q[i];
    mj.mj_kinematics(m, ik);
    const s = this.sid, p = ik.site_xpos, R = ik.site_xmat;
    const P = [p[3 * s], p[3 * s + 1], p[3 * s + 2]];
    const r = Array.from(R.slice(9 * s, 9 * s + 9));
    const X = [r[0], r[3], r[6]], Y = [r[1], r[4], r[7]], Z = [r[2], r[5], r[8]];
    const c = PAD_IN_SITE;
    return { p: [P[0] + X[0] * c[0] + Y[0] * c[1] + Z[0] * c[2], P[1] + X[1] * c[0] + Y[1] * c[1] + Z[1] * c[2], P[2] + X[2] * c[0] + Y[2] * c[1] + Z[2] * c[2]], X, Y, Z };
  }
  // damped least squares IK: pad centre -> target, site z down, site y along world y (fingers close across the object)
  solveIK(target, q0, iters = 60) {
    const q = q0.slice(); const Yd = [0, 1, 0], Zd = [0, 0, -1];
    const lo = [-2.6, 0, 0, -1.57, -1.57, -2.09], hi = [3.05, 3.66, 3.66, 1.57, 1.57, 2.09];
    for (let it = 0; it < iters; it++) {
      const P = this.padPose(q);
      const ep = [target[0] - P.p[0], target[1] - P.p[1], target[2] - P.p[2]];
      const a = cross(P.Y, Yd), b = cross(P.Z, Zd);
      const er = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])];
      const e = [...ep, ...er.map((v) => v * 0.3)];
      if (Math.hypot(...ep) < 2e-4 && Math.hypot(...er) < 2e-3) break;
      const J = Array.from({ length: 6 }, () => new Array(6).fill(0)); const h = 1e-5;
      for (let j = 0; j < 6; j++) {
        const qq = q.slice(); qq[j] += h; const Q = this.padPose(qq);
        const dp = [(Q.p[0] - P.p[0]) / h, (Q.p[1] - P.p[1]) / h, (Q.p[2] - P.p[2]) / h];
        const ca = cross(Q.Y, Yd), cb = cross(Q.Z, Zd);
        const dr = [0.5 * (ca[0] + cb[0]) - er[0], 0.5 * (ca[1] + cb[1]) - er[1], 0.5 * (ca[2] + cb[2]) - er[2]].map((v) => -v / h * 0.3);
        const col = [...dp, ...dr]; for (let i = 0; i < 6; i++) J[i][j] = col[i];
      }
      const JJt = Array.from({ length: 6 }, (_, i) => Array.from({ length: 6 }, (_, k) => { let s = 0; for (let j = 0; j < 6; j++) s += J[i][j] * J[k][j]; return s; }));
      const y = solve6(JJt, e, 0.02);
      for (let j = 0; j < 6; j++) { let dq = 0; for (let i = 0; i < 6; i++) dq += J[i][j] * y[i]; q[j] = Math.min(hi[j], Math.max(lo[j], q[j] + Math.max(-0.2, Math.min(0.2, dq)))); }
    }
    return q;
  }

  plan() {
    const p = this.params, o = this.obj;
    const gx = OBJ_POS[0] + p.grasp_offset_x_m, gy = OBJ_POS[1];
    const gz = TABLE_Z + Math.max(0.004, p.grasp_height_m);
    const above = TABLE_Z + Math.max(o.height_m, p.grasp_height_m) + 0.10;
    const a = Math.max(0.2, Math.min(4, p.lift_accel_mps2));
    const Tlift = Math.max(0.6, Math.sqrt(5.7735 * LIFT_HEIGHT / a)); // min-jerk peak accel = 5.77 D / T^2
    this.seg = [];
    const home = Array.from(this.d.qpos.slice(0, 6));
    const add = (name, dur, from, to, kind = 'lin') => this.seg.push({ name, dur, from, to, kind });
    const P0 = this.padPose(home).p;
    const Ppre = [gx, gy, above], Pgr = [gx, gy, gz], Plift = [gx, gy, gz + LIFT_HEIGHT];
    const Pt = [TARGET_POS[0], TARGET_POS[1], gz + LIFT_HEIGHT];
    add('approach', 1.4, P0, Ppre);
    add('descend', 1.3, Ppre, Pgr);
    add('close', 0.9, Pgr, Pgr);
    add('lift', Tlift, Pgr, Plift);
    add('transport', 1.6, Plift, Pt);
    add('hold', HOLD_S + 0.2, Pt, Pt);
    let t = 0; for (const s of this.seg) { s.t0 = t; t += s.dur; } this.T = t;
    this.qref = home;
    this.liftT = Tlift; this.gz = gz;
  }

  // reference pad position at time t (min-jerk along each straight segment)
  ref(t) {
    for (const s of this.seg) if (t < s.t0 + s.dur) { const u = minjerk((t - s.t0) / s.dur); return { s, p: s.from.map((v, i) => v + (s.to[i] - v) * u) }; }
    const s = this.seg[this.seg.length - 1]; return { s, p: s.to.slice() };
  }

  contacts() {
    const { d, m } = this; let L = 0, R = 0, n = 0, pts = [];
    for (let i = 0; i < d.ncon; i++) {
      const c = d.contact.get(i);
      const g1 = c.geom1, g2 = c.geom2;
      const o1 = this.objGeoms.has(g1), o2 = this.objGeoms.has(g2);
      if (o1 || o2) {
        const other = o1 ? g2 : g1, b = m.geom_bodyid[other];
        const fn = c.efc_address >= 0 ? d.efc_force[c.efc_address] : 0;
        const side = this.leftBodies.has(b) ? 'L' : this.rightBodies.has(b) ? 'R' : other === this.tableGeom ? 'T' : 'O';
        if (side === 'L') L += fn; else if (side === 'R') R += fn;
        if (side !== 'T') n++;
        const fr = c.frame, sg = o1 ? -1 : 1; // contact normal points geom1 -> geom2; store it pointing INTO the object
        pts.push({ side, pos: [c.pos[0], c.pos[1], c.pos[2]], n: [sg * fr[0], sg * fr[1], sg * fr[2]], f: fn });
      }
      c.delete();
    }
    return { L, R, n, pts };
  }

  // one control tick (called every physics step)
  control() {
    const { d } = this, t = this.t;
    const { s, p } = this.ref(t);
    if (!this._lastIK || t - this._lastIK >= 0.01) { this.qref = this.solveIK(p, this.qref, 8); this._lastIK = t; }
    for (let i = 0; i < 6; i++) d.ctrl[i] = this.qref[i];
    const open = Math.min(OPENING_MAX, Math.max(0.0, this.params.pregrasp_opening_m)) / 2;
    if (s.name === 'approach' || s.name === 'descend') d.ctrl[6] = open;
    else { // close at a finite finger speed (servo-limited), then keep squeezing: the actuator saturates at grip_force_n
      if (this.closeT0 === undefined) this.closeT0 = t;
      d.ctrl[6] = Math.max(-0.003, open - FINGER_SPEED * (t - this.closeT0));
    }
    this.phase = s.name;
  }

  step(n = 1) {
    const { mj, m, d } = this;
    for (let k = 0; k < n && (!this.result || this.freeRun); k++) {
      this.control();
      mj.mj_step(m, d);
      this.t = d.time;
      this.observe();
    }
    return this.result;
  }

  observe() {
    const t = this.t, o = this.obj, ph = this.phase;
    const pos = this.objPos(), tilt = quatToTiltDeg(this.objQuat());
    const con = this.contacts();
    const a = TIMESTEP / (FORCE_TAU + TIMESTEP);
    this.fL = (this.fL ?? 0) + a * (con.L - (this.fL ?? 0)); this.fR = (this.fR ?? 0) + a * (con.R - (this.fR ?? 0));
    con.L = this.fL; con.R = this.fR;
    const fmax = Math.max(con.L, con.R);
    if (ph !== 'approach' && ph !== 'descend') { this.maxForce.left = Math.max(this.maxForce.left, con.L); this.maxForce.right = Math.max(this.maxForce.right, con.R); this.maxForce.total = Math.max(this.maxForce.total, fmax); }
    const shift = Math.hypot(pos[0] - this.objStart[0], pos[1] - this.objStart[1]);
    if (ph === 'approach' || ph === 'descend') this.maxForcePre = Math.max(this.maxForcePre || 0, fmax);
    if (ph === 'approach' || ph === 'descend' || ph === 'close') { this.maxTiltPre = Math.max(this.maxTiltPre, tilt); this.maxShiftPre = Math.max(this.maxShiftPre, shift); }
    const pad = this.padPose(Array.from(this.d.qpos.slice(0, 6))).p;
    const rise = pos[2] - this.objStart[2];
    const padRise = pad[2] - this.gz;
    const quat = this.objQuat();
    if ((ph === 'lift' || ph === 'transport' || ph === 'hold') && !this.gripLocal) {
      // anchor: where the pad centre sits in the object frame at the moment the lift starts
      this.gripLocal = quatRotate(quatConj(quat), [pad[0] - pos[0], pad[1] - pos[1], pad[2] - pos[2]]);
    }
    let slip = 0;
    if (this.gripLocal) { const w = quatRotate(quat, this.gripLocal); slip = Math.hypot(pos[0] + w[0] - pad[0], pos[1] + w[1] - pad[1], pos[2] + w[2] - pad[2]); }
    this.last = { t, ph, pos, tilt, L: con.L, R: con.R, ncon: con.n, slip, rise, pts: con.pts };
    if ((Math.round(t / TIMESTEP) % 10) === 0) this.tele.push({ t: +t.toFixed(3), phase: ph, z: +pos[2].toFixed(4), tilt: +tilt.toFixed(2), fL: +con.L.toFixed(2), fR: +con.R.toFixed(2), slip: +slip.toFixed(4) });
    if (ph === 'lift' || ph === 'transport' || ph === 'hold') this.maxTilt = Math.max(this.maxTilt, tilt);
    // ---- classification from real physics ----
    const fail = (code, detail) => {
      if (this.result) return;
      this.result = { success: false, failure: code, detail, t: +t.toFixed(3), phase: ph };
      this.snapshot = this.telemetry();   // telemetry frozen at the failure instant
      this.peakAfter = { force: 0, tilt: 0 };
    };
    if (this.peakAfter) { this.peakAfter.force = Math.max(this.peakAfter.force, fmax); this.peakAfter.tilt = Math.max(this.peakAfter.tilt, tilt); }
    if ((ph === 'approach' || ph === 'descend') && (tilt > 12 || shift > 0.02 || fmax > 3)) {
      return fail('APPROACH_KNOCKOVER', fmax > 3 && tilt <= 12 && shift <= 0.02
        ? `fingertips struck the object during the descent (${fmax.toFixed(1)} N contact before closing)`
        : `object tilted ${tilt.toFixed(1)}° / shifted ${(shift * 100).toFixed(1)} cm while the fingers descended`);
    }
    if (fmax > o.max_safe_force_n + 1e-9 && ph !== 'approach' && ph !== 'descend') return fail('FORCE_LIMIT_EXCEEDED', `finger contact force ${fmax.toFixed(1)} N > fragile limit ${o.max_safe_force_n} N`);
    if (ph === 'lift' || ph === 'transport' || ph === 'hold') {
      if (tilt > 15) return fail('TIP_TUMBLE', `object rotated ${tilt.toFixed(1)}° inside the closed fingers during the ${ph}`);
      if (slip > 0.02 || (padRise > 0.06 && con.L + con.R < 0.05)) return fail('SLIP_DROP', `object slid ${(slip * 100).toFixed(1)} cm through the finger pads (object rose ${(rise * 100).toFixed(1)} cm while the gripper rose ${(padRise * 100).toFixed(1)} cm)`);
    }
    if (this.result) return;
    if (ph === 'hold') { this.holdOk += TIMESTEP; if (this.holdOk >= 0.8) this.result = { success: true, failure: null, detail: `held ${this.holdOk.toFixed(2)} s at ${(rise * 100).toFixed(1)} cm, tilt ${tilt.toFixed(1)}°`, t: +t.toFixed(3), phase: ph }; }
    if (t > this.T + 0.5 && !this.result) fail('TIMEOUT', 'episode did not settle');
  }

  telemetry() {
    const l = this.last || {};
    return {
      max_finger_contact_force_n: +this.maxForce.total.toFixed(2),
      max_finger_contact_force_left_n: +this.maxForce.left.toFixed(2), max_finger_contact_force_right_n: +this.maxForce.right.toFixed(2),
      fragile_limit_n: this.obj.max_safe_force_n,
      max_tilt_during_lift_deg: +this.maxTilt.toFixed(2), max_tilt_before_grasp_deg: +this.maxTiltPre.toFixed(2),
      max_shift_before_grasp_m: +this.maxShiftPre.toFixed(4),
      max_finger_contact_force_before_closing_n: +(this.maxForcePre || 0).toFixed(2),
      object_rise_m: +(l.rise ?? 0).toFixed(4), slip_through_pads_m: +(l.slip ?? 0).toFixed(4),
      tilt_deg: +(l.tilt ?? 0).toFixed(2), finger_contacts: l.ncon ?? 0, sim_time_s: +this.t.toFixed(3),
      mj_steps: Math.round(this.t / TIMESTEP),
    };
  }

  summary() {
    const r = this.result || { success: false, failure: 'INCOMPLETE' };
    const out = { success: !!r.success, failure: r.failure, detail: r.detail, t_end: r.t, phase_end: r.phase };
    if (r.success || !this.snapshot) out.telemetry = this.telemetry();
    else {
      out.telemetry = this.snapshot;
      // what the physics did next if the robot had kept executing the plan
      out.after_failure_if_execution_continued = {
        peak_finger_contact_force_n: +this.peakAfter.force.toFixed(2), peak_tilt_deg: +this.peakAfter.tilt.toFixed(2),
        object_rise_at_end_m: +((this.last || {}).rise ?? 0).toFixed(4), until_sim_time_s: +this.t.toFixed(3),
      };
    }
    out.mj_steps_total = Math.round(this.t / TIMESTEP);
    out.trace = this.tele;
    return out;
  }
}

// Headless run: the verdict is the FIRST failure (or success), but physics keeps stepping to the end of the
// planned trajectory so the telemetry reports the whole episode (e.g. the true peak squeeze force).
export function runEpisode(mj, obj, params) {
  const ep = new GraspEpisode(mj, obj, params);
  ep.freeRun = true;
  let guard = 0; while (ep.t < ep.T + 0.2 && guard++ < 20000) ep.step(50);
  const s = ep.summary(); ep.dispose(); return s;
}
