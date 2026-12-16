// GripLab real-physics core: MuJoCo WebAssembly (mujoco-js 0.0.7) + two real robot arms:
//   * I2RT YAM 6-DoF arm with its parallel crank gripper (mjlab asset zoo), and
//   * Franka Emika Panda 7-DoF arm with the Franka Hand (DeepMind MuJoCo Menagerie).
// Runs unchanged in Node (benchmarks/tests) and in the browser (live page).
// Every joint angle, finger displacement, object pose and contact force comes from mj_step.

export const GRIP_FORCE_MAX = 38;       // N, safe linear force limit of the YAM crank gripper (mjlab yam_constants)
export const OPENING_MAX = 0.074;       // m, inner gap between finger plates at full stroke
export const LIFT_HEIGHT = 0.15;        // m
export const HOLD_S = 1.0;              // s of verified hold at the target
export const TIMESTEP = 0.002;

// ---------------------------------------------------------------------------------------------
// Robot registry. Each entry is everything the episode, the planner and the renderer need to know.
// ---------------------------------------------------------------------------------------------
export const ROBOTS = {
  yam: {
    id: 'yam', name: 'I2RT YAM', label: 'I2RT YAM · 6-DoF', dof: 6, file: 'yam_griplab.xml',
    arm: 'I2RT YAM 6-DoF arm (MJCF from mjlab asset_zoo, Apache-2.0) with its parallel-jaw crank gripper',
    gripper: 'parallel crank gripper',
    gripForceMax: GRIP_FORCE_MAX, openingMax: OPENING_MAX, graspHeightMin: 0.025, tipsBelow: 0.023,
    homeQ: [0, 1.047, 1.05, -0.9, 0, 0], fingerHome: [0.0185, -0.0185],
    jointLo: [-2.6, 0, 0, -1.57, -1.57, -2.09], jointHi: [3.05, 3.66, 3.66, 1.57, 1.57, 2.09],
    // Pad centre in grasp_site frame (measured from the YAM finger plate geometry).
    // The YAM fingers carry two plates each (site x = +14 mm and -13 mm, inner faces at y = +/-18.9 mm) with
    // friction-pad spheres at site z in [-4, 14] mm. The grip centre is therefore at site (0, 0, +5 mm);
    // the plate tips reach 23 mm beyond it, so grasps lower than ~2.5 cm above the table hit the table.
    padInSite: [0.012, 0, 0.005],
    fingerCtrl: (half) => half, closeCtrl: -0.003, fingerSpeed: 0.06,
    leftBodies: ['link_left_finger', 'lf_rot', 'lf_down'], rightBodies: ['link_right_finger', 'rf_rot', 'rf_down'], palmBodies: [],
    nullGain: 0, velFF: 0, riser: true, base: null,
  },
  panda: {
    id: 'panda', name: 'Franka Panda', label: 'Franka Panda · 7-DoF', dof: 7, file: 'panda_griplab.xml',
    arm: 'Franka Emika Panda 7-DoF arm (MJCF from DeepMind MuJoCo Menagerie, Apache-2.0) with the Franka Hand parallel gripper',
    gripper: 'Franka Hand',
    // Franka Hand: 70 N continuous grasp force, 80 mm stroke; two 17 x 17 mm rubber fingertip pads.
    gripForceMax: 70, openingMax: 0.08, graspHeightMin: 0.015, tipsBelow: 0.0095,
    homeQ: [0, -0.25, 0, -2.2, 0, 1.95, 0.785398], fingerHome: [0.04, 0.04],
    jointLo: [-2.85, -1.74, -2.85, -3.05, -2.85, 0.0, -2.85], jointHi: [2.85, 1.74, 2.85, -0.09, 2.85, 3.7, 2.85],
    // grasp_site sits between the fingertip pads; the pad faces are flush with each finger's slide origin
    // (gap = 2 q), the fingertips reach 9.4 mm below the site and the palm starts 36.9 mm above it.
    padInSite: [0, 0, 0], palmAbove: 0.0369,
    fingerCtrl: (half) => half, closeCtrl: -0.005, fingerSpeed: 0.05,
    leftBodies: ['left_finger'], rightBodies: ['right_finger'], palmBodies: ['hand'],
    nullGain: 0.15, velFF: 0.1, riser: false, base: [-0.24, 0, -0.15],
  },
};
export const ROBOT_IDS = Object.keys(ROBOTS);
export const robotOf = (r) => (typeof r === 'object' && r ? r : ROBOTS[r || 'yam'] || ROBOTS.yam);

export const PARAM_KEYS = ['grasp_offset_x_m', 'grasp_height_m', 'grip_force_n', 'lift_accel_mps2', 'pregrasp_opening_m'];
export function paramBounds(obj, robot = 'yam') {
  const R = robotOf(robot);
  return {
    grasp_offset_x_m: [-0.08, 0.08],
    grasp_height_m: [R.graspHeightMin, Math.max(+(R.graspHeightMin + 0.001).toFixed(6), obj.height_m - 0.008)],
    grip_force_n: [2, R.gripForceMax],
    lift_accel_mps2: [0.2, 4.0],
    pregrasp_opening_m: [0.02, R.openingMax],
  };
}

// ---------------------------------------------------------------------------------------------
// Benchmark scenarios (SI units). shape: tool = handle box + steel head, cylinder = bottle/beaker.
// ---------------------------------------------------------------------------------------------
const YAM_CASES = [
  {
    id: 'tool', robot: 'yam', title: 'Off-Center Weighted Tool', short: 'Weighted Tool',
    story: 'A steel head pulls the centre of mass 4.5 cm down a smooth lacquered handle.',
    source: 'Parallel gripper tuned on a balanced bar',
    object: { name: 'Off-Center Weighted Tool', shape: 'tool', mass_kg: 0.62, friction_mu: 0.35, torsional_mu: 0.004,
      com_offset_x_m: 0.045, half_width_m: 0.016, height_m: 0.044, length_m: 0.22, max_safe_force_n: 60 },
    naive_params: { grasp_offset_x_m: 0.0, grasp_height_m: 0.028, grip_force_n: 20, lift_accel_mps2: 3.0, pregrasp_opening_m: 0.05 },
  },
  {
    id: 'bottle', robot: 'yam', title: 'Tall Slippery Bottle', short: 'Wet Bottle',
    story: 'Condensation drops friction to 0.25 on a 17 cm bottle that is wider than the source gripper expects.',
    source: 'Parallel gripper tuned on a 4 cm can',
    object: { name: 'Tall Slippery Bottle', shape: 'cylinder', mass_kg: 0.45, friction_mu: 0.25, torsional_mu: 0.003,
      com_offset_x_m: 0.0, half_width_m: 0.025, height_m: 0.17, max_safe_force_n: 60 },
    naive_params: { grasp_offset_x_m: 0.0, grasp_height_m: 0.15, grip_force_n: 10, lift_accel_mps2: 3.0, pregrasp_opening_m: 0.045 },
  },
  {
    id: 'beaker', robot: 'yam', title: 'Fragile Glass Beaker', short: 'Glass Beaker',
    story: 'Thin borosilicate wall rated for 12 N of contact force — the source policy squeezes at 35 N.',
    source: 'Parallel gripper tuned on a steel can',
    object: { name: 'Fragile Glass Beaker', shape: 'cylinder', glass: true, mass_kg: 0.28, friction_mu: 0.5, torsional_mu: 0.003,
      com_offset_x_m: 0.0, half_width_m: 0.03, height_m: 0.11, max_safe_force_n: 12 },
    naive_params: { grasp_offset_x_m: 0.0, grasp_height_m: 0.055, grip_force_n: 35, lift_accel_mps2: 3.0, pregrasp_opening_m: 0.072 },
  },
];

// The same three objects, transferred to the Franka Panda. The Panda's palm starts 3.7 cm above its fingertip
// pads, so the beaker's source grasp height is raised to clear the rim (its failure stays the 35 N squeeze).
const PANDA_CASES = YAM_CASES.map((c) => ({
  ...c, id: `panda_${c.id}`, robot: 'panda', object: { ...c.object },
  naive_params: { ...c.naive_params, ...(c.id === 'beaker' ? { grasp_height_m: 0.08 } : {}) },
}));
export const CASES = [...YAM_CASES, ...PANDA_CASES];
export const casesFor = (robot) => CASES.filter((c) => c.robot === robotOf(robot).id);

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

export function sceneXML(obj, params, robot = 'yam') {
  const R = robotOf(robot);
  const F = Math.min(R.gripForceMax, Math.max(0.5, +params.grip_force_n));
  const objQ = `${f(OBJ_POS[0])} ${f(OBJ_POS[1])} ${f(TABLE_Z + obj.height_m / 2 + 0.0005)} 1 0 0 0`;
  const armQ = [...R.homeQ, ...R.fingerHome].map((x) => f(x, 6)).join(' ');
  // YAM: 15 cm riser under the base. Panda: bolted straight onto the tabletop (base placed in installAssets).
  const riser = R.riser ? `
    <geom name="riser" type="box" pos="-0.02 0 ${f(TABLE_Z / 2)}" size="0.07 0.07 ${f(-TABLE_Z / 2 - 0.0005)}" contype="0" conaffinity="0" rgba="0.2 0.2 0.22 1"/>` : '';
  return `<mujoco model="griplab">
  <include file="${R.file}"/>
  <option timestep="${TIMESTEP}" cone="elliptic" impratio="10" integrator="implicitfast"/>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 ${f(TABLE_Z)}" size="0.9 0.9 0.05" friction="0.8 0.005 0.0001" rgba="0.95 0.95 0.96 1"/>${riser}
    <site name="target" pos="${f(TARGET_POS[0])} ${f(TARGET_POS[1])} ${f(TABLE_Z + 0.001)}" size="0.045 0.001" type="cylinder" rgba="0.1 0.6 0.3 0.4"/>
    ${objectXML(obj)}
  </worldbody>
  <keyframe><key name="home" qpos="${armQ} ${objQ}"/></keyframe>
</mujoco>`.replace(/forcerange="-38 38"/, `forcerange="-${f(F)} ${f(F)}"`);
}

// ---------------------------------------------------------------------------------------------
// Runtime: one MuJoCo module, many models. Each robot lives in /griplab/<id>/ with its own meshes.
// ---------------------------------------------------------------------------------------------
const installed = new Set();
export const robotInstalled = (robot) => installed.has(robotOf(robot).id);
// readFile(relativePath) -> Promise<Uint8Array|string>, relative to assets/<robot>/
export async function installRobot(mj, robot, readFile) {
  const R = robotOf(robot);
  if (installed.has(R.id)) return;
  const dir = `/griplab/${R.id}`;
  for (const p of ['/griplab', dir, dir + '/assets']) { try { mj.FS.mkdir(p); } catch (_) { /* exists */ } }
  let xml = await readFile(R.file);
  if (typeof xml !== 'string') xml = new TextDecoder().decode(xml);
  if (R.base) xml = xml.replace('<body name="link0" gravcomp="1"', `<body name="link0" gravcomp="1" pos="${R.base.join(' ')}"`);
  const meshes = [...new Set(Array.from(xml.matchAll(/<mesh\b[^>]*\bfile="([^"]+)"/g), (m) => m[1]))];
  const files = await Promise.all(meshes.map((m) => readFile('assets/' + m)));
  meshes.forEach((m, i) => mj.FS.writeFile(`${dir}/assets/${m}`, files[i]));
  mj.FS.writeFile(`${dir}/${R.file}`, xml);
  installed.add(R.id);
}
// Back-compatible: installs the YAM (the default robot).
export async function installAssets(mj, readFile) { return installRobot(mj, 'yam', readFile); }

export function compile(mj, obj, params, robot = 'yam') {
  const R = robotOf(robot);
  if (!installed.has(R.id)) throw new Error(`robot ${R.id} is not installed`);
  const xml = sceneXML(obj, params, R);
  // gripper force limit = grip_force_n (the actuator saturates at this force when squeezing)
  mj.FS.writeFile(`/griplab/${R.id}/scene.xml`, xml);
  const model = mj.MjModel.loadFromXML(`/griplab/${R.id}/scene.xml`);
  const gid = actuatorId(mj, model, 'a_gripper');
  const F = Math.min(R.gripForceMax, Math.max(0.5, +params.grip_force_n));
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
const FORCE_TAU = 0.03;      // s, low-pass of the contact-force sensor (strips single-step impact spikes)

export class GraspEpisode {
  constructor(mj, obj, params, robot = 'yam') {
    this.mj = mj; this.obj = obj; this.params = { ...params };
    const R = this.robot = robotOf(robot); this.nArm = R.dof;
    const { model, xml } = compile(mj, obj, params, R);
    this.m = model; this.xml = xml;
    try { this.d = new mj.MjData(model); this.ik = new mj.MjData(model); } catch (e) { this.dispose(); throw e; }
    const m = model;
    this.sid = siteId(mj, m, 'grasp_site');
    this.obody = bodyId(mj, m, 'object');
    this.objGeoms = new Set(); for (let g = 0; g < m.ngeom; g++) if (m.geom_bodyid[g] === this.obody) this.objGeoms.add(g);
    this.firstObjGeom = Math.min(...this.objGeoms);
    this.leftBodies = new Set(R.leftBodies.map((n) => bodyId(mj, m, n)));
    this.rightBodies = new Set(R.rightBodies.map((n) => bodyId(mj, m, n)));
    this.palmBodies = new Set(R.palmBodies.map((n) => bodyId(mj, m, n)));
    this.tableGeom = geomId(mj, m, 'table');
    this.objQadr = m.jnt_qposadr[mj.mj_name2id(m, OBJ(mj, 'mjOBJ_JOINT'), 'object_free')];
    mj.mj_resetDataKeyframe(m, this.d, 0);
    mj.mj_forward(m, this.d);
    for (let i = 0; i < this.nArm; i++) this.d.ctrl[i] = this.d.qpos[i];
    this.d.ctrl[this.nArm] = this.d.qpos[this.nArm];
    this.objStart = this.objPos();
    this.plan();
    this.t = 0; this.tele = []; this.events = []; this.result = null;
    this.maxForce = { left: 0, right: 0, total: 0 }; this.maxTilt = 0; this.maxTiltPre = 0; this.maxShiftPre = 0;
    this.holdOk = 0; this.phase = 'approach';
  }
  // Frees the MjData/MjModel exactly once; later calls are no-ops (never double-free).
  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    for (const k of ['d', 'ik', 'm']) { const o = this[k]; this[k] = null; try { if (o) o.delete(); } catch (_) { /* already freed */ } }
  }

  objPos() { const a = this.objQadr, q = this.d.qpos; return [q[a], q[a + 1], q[a + 2]]; }
  objQuat() { const a = this.objQadr + 3, q = this.d.qpos; return [q[a], q[a + 1], q[a + 2], q[a + 3]]; }

  // --- forward kinematics of the pad centre on the scratch MjData
  padPose(q) {
    const { mj, m, ik } = this;
    for (let i = 0, n = this.nArm; i < n; i++) ik.qpos[i] = q[i];
    mj.mj_kinematics(m, ik);
    const s = this.sid, p = ik.site_xpos, R = ik.site_xmat;
    const P = [p[3 * s], p[3 * s + 1], p[3 * s + 2]];
    const r = Array.from(R.slice(9 * s, 9 * s + 9));
    const X = [r[0], r[3], r[6]], Y = [r[1], r[4], r[7]], Z = [r[2], r[5], r[8]];
    const c = this.robot.padInSite;
    return { p: [P[0] + X[0] * c[0] + Y[0] * c[1] + Z[0] * c[2], P[1] + X[1] * c[0] + Y[1] * c[1] + Z[1] * c[2], P[2] + X[2] * c[0] + Y[2] * c[1] + Z[2] * c[2]], X, Y, Z };
  }
  // damped least squares IK: pad centre -> target, site z down, site y along world y (fingers close across the object).
  // A redundant arm (Panda, 7-DoF) adds a nullspace pull toward its elbow-up home posture, so the elbow never drifts.
  solveIK(target, q0, iters = 60) {
    const q = q0.slice(); const Yd = [0, 1, 0], Zd = [0, 0, -1];
    const R = this.robot, n = this.nArm, lo = R.jointLo, hi = R.jointHi, kNull = R.nullGain;
    for (let it = 0; it < iters; it++) {
      const P = this.padPose(q);
      const ep = [target[0] - P.p[0], target[1] - P.p[1], target[2] - P.p[2]];
      const a = cross(P.Y, Yd), b = cross(P.Z, Zd);
      const er = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])];
      const e = [...ep, ...er.map((v) => v * 0.3)];
      if (Math.hypot(...ep) < 2e-4 && Math.hypot(...er) < 2e-3 && !kNull) break;
      const J = Array.from({ length: 6 }, () => new Array(n).fill(0)); const h = 1e-5;
      for (let j = 0; j < n; j++) {
        const qq = q.slice(); qq[j] += h; const Q = this.padPose(qq);
        const dp = [(Q.p[0] - P.p[0]) / h, (Q.p[1] - P.p[1]) / h, (Q.p[2] - P.p[2]) / h];
        const ca = cross(Q.Y, Yd), cb = cross(Q.Z, Zd);
        const dr = [0.5 * (ca[0] + cb[0]) - er[0], 0.5 * (ca[1] + cb[1]) - er[1], 0.5 * (ca[2] + cb[2]) - er[2]].map((v) => -v / h * 0.3);
        const col = [...dp, ...dr]; for (let i = 0; i < 6; i++) J[i][j] = col[i];
      }
      const JJt = Array.from({ length: 6 }, (_, i) => Array.from({ length: 6 }, (_, k) => { let s = 0; for (let j = 0; j < n; j++) s += J[i][j] * J[k][j]; return s; }));
      const y = solve6(JJt, e, 0.02);
      let z = null;
      if (kNull) {   // nullspace posture term: z - J^T (J J^T + λ²I)^-1 J z, with z = k (q_home - q)
        z = R.homeQ.map((qh, j) => kNull * (qh - q[j]));
        const Jz = J.map((row) => row.reduce((s, v, j) => s + v * z[j], 0));
        const w = solve6(JJt, Jz, 0.02);
        for (let j = 0; j < n; j++) { let s = 0; for (let i = 0; i < 6; i++) s += J[i][j] * w[i]; z[j] -= s; }
      }
      for (let j = 0; j < n; j++) {
        let dq = 0; for (let i = 0; i < 6; i++) dq += J[i][j] * y[i];
        if (z) dq += z[j];
        q[j] = Math.min(hi[j], Math.max(lo[j], q[j] + Math.max(-0.2, Math.min(0.2, dq))));
      }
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
    const home = Array.from(this.d.qpos.slice(0, this.nArm));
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
    const { d, m } = this; let L = 0, R = 0, P = 0, n = 0, pts = [];
    // Every read of d.contact returns a fresh MjContactVec copy on the WASM heap; read it once and free it,
    // otherwise each episode leaks ~170 MB and the 2 GB heap aborts after a handful of runs.
    const vec = d.contact;
    try {
      for (let i = 0, nc = d.ncon; i < nc; i++) {
        const c = vec.get(i);
        const g1 = c.geom1, g2 = c.geom2;
        const o1 = this.objGeoms.has(g1), o2 = this.objGeoms.has(g2);
        if (o1 || o2) {
          const other = o1 ? g2 : g1, b = m.geom_bodyid[other];
          const fn = c.efc_address >= 0 ? d.efc_force[c.efc_address] : 0;
          const side = this.leftBodies.has(b) ? 'L' : this.rightBodies.has(b) ? 'R' : other === this.tableGeom ? 'T' : this.palmBodies.has(b) ? 'P' : 'O';
          if (side === 'L') L += fn; else if (side === 'R') R += fn; else if (side === 'P') P += fn;
          if (side !== 'T') n++;
          const fr = c.frame, sg = o1 ? -1 : 1; // contact normal points geom1 -> geom2; store it pointing INTO the object
          pts.push({ side, pos: [c.pos[0], c.pos[1], c.pos[2]], n: [sg * fr[0], sg * fr[1], sg * fr[2]], f: fn });
        }
        c.delete();
      }
    } finally { vec.delete(); }
    return { L, R, P, n, pts };
  }

  // one control tick (called every physics step)
  control() {
    const { d } = this, t = this.t;
    const { s, p } = this.ref(t);
    const R = this.robot, n = this.nArm;
    if (!this._lastIK || t - this._lastIK >= 0.01) {
      const prev = this.qref, dt = t - (this._lastIK || 0);
      this.qref = this.solveIK(p, this.qref, 8); this._lastIK = t;
      // Panda: velocity feed-forward through the PD servo (ctrl = q_ref + kv/kp * dq_ref), so the heavy 7-DoF arm
      // tracks the min-jerk path instead of lagging it by kv/kp = 0.1 s.
      if (R.velFF && dt > 0) this.qdotRef = this.qref.map((v, i) => (v - prev[i]) / dt);
    }
    for (let i = 0; i < n; i++) d.ctrl[i] = this.qref[i] + (this.qdotRef ? R.velFF * this.qdotRef[i] : 0);
    const open = Math.min(R.openingMax, Math.max(0.0, this.params.pregrasp_opening_m)) / 2;
    if (s.name === 'approach' || s.name === 'descend') d.ctrl[n] = R.fingerCtrl(open);
    else { // close at a finite finger speed (servo-limited), then keep squeezing: the actuator saturates at grip_force_n
      if (this.closeT0 === undefined) this.closeT0 = t;
      d.ctrl[n] = Math.max(R.closeCtrl, R.fingerCtrl(open) - R.fingerSpeed * (t - this.closeT0));
    }
    this.phase = s.name;
  }

  step(n = 1) {
    if (this.disposed) return this.result;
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
    if (this.palmBodies.size) {   // palm contact (Panda: the hand housing starts 3.7 cm above the pad centre)
      this.fP = (this.fP ?? 0) + a * (con.P - (this.fP ?? 0));
      if (ph === 'approach' || ph === 'descend') this.maxPalmPre = Math.max(this.maxPalmPre || 0, this.fP);
    }
    const palm = this.fP || 0;
    if (ph !== 'approach' && ph !== 'descend') { this.maxForce.left = Math.max(this.maxForce.left, con.L); this.maxForce.right = Math.max(this.maxForce.right, con.R); this.maxForce.total = Math.max(this.maxForce.total, fmax); }
    const shift = Math.hypot(pos[0] - this.objStart[0], pos[1] - this.objStart[1]);
    if (ph === 'approach' || ph === 'descend') this.maxForcePre = Math.max(this.maxForcePre || 0, fmax);
    if (ph === 'approach' || ph === 'descend' || ph === 'close') { this.maxTiltPre = Math.max(this.maxTiltPre, tilt); this.maxShiftPre = Math.max(this.maxShiftPre, shift); }
    const pad = this.padPose(Array.from(this.d.qpos.slice(0, this.nArm))).p;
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
    if ((ph === 'approach' || ph === 'descend') && (tilt > 12 || shift > 0.02 || fmax > 3 || palm > 3)) {
      if (palm > 3 && fmax <= 3 && tilt <= 12 && shift <= 0.02) return fail('APPROACH_KNOCKOVER', `the palm struck the top of the object during the descent (${palm.toFixed(1)} N contact before closing)`);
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
      ...(this.palmBodies.size ? { max_palm_contact_force_before_closing_n: +(this.maxPalmPre || 0).toFixed(2) } : {}),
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
const episodeDone = (ep) => ep.t >= ep.T + 0.2;
export function runEpisode(mj, obj, params, robot = 'yam') {
  const ep = new GraspEpisode(mj, obj, params, robot);
  ep.freeRun = true;
  try {
    let guard = 0; while (!episodeDone(ep) && guard++ < 20000) ep.step(50);
    return ep.summary();
  } finally { ep.dispose(); }
}

// Same episode, stepped in time-boxed chunks that yield to the event loop between chunks, so a browser tab
// stays responsive. Returns null (and frees the model) as soon as cancelled() turns true.
export async function runEpisodeAsync(mj, obj, params, { cancelled = () => false, budgetMs = 12, yieldFn, robot = 'yam' } = {}) {
  if (cancelled()) return null;
  const now = () => (globalThis.performance ? performance.now() : Date.now());
  const yld = yieldFn || (() => new Promise((r) => setTimeout(r, 0)));
  const ep = new GraspEpisode(mj, obj, params, robot);
  ep.freeRun = true;
  try {
    let guard = 0;
    while (!episodeDone(ep) && guard < 20000) {
      const t0 = now();
      while (!episodeDone(ep) && guard++ < 20000 && now() - t0 < budgetMs) ep.step(50);
      if (!episodeDone(ep)) { await yld(); if (cancelled()) return null; }
    }
    return ep.summary();
  } finally { ep.dispose(); }
}

// ---------------------------------------------------------------------------------------------
// Physics-aware grasp repair (used when no live K2 is available). Calibrated against this simulator, per robot:
//   * the grasp holds iff  mu * grip_force_n >= HOLD_RATIO * m * (g + lift_accel)   (two fingers, ~grip_force_n/2 each)
//   * the peak per-finger contact force is <= FINGER_SHARE * grip_force_n
// ---------------------------------------------------------------------------------------------
export const G_ACC = 9.81;
export const FINGER_SHARE = 0.55;
export const HOLD_RATIO = 1.04;   // measured slip threshold of mu * grip_force_n / (m * (g + a)) in this simulator (YAM)
// Panda (Franka Hand, rubber pads): slip sets in between mu*F/(m(g+a)) = 0.93 and 0.98, and the peak per-finger
// force measured 0.50-0.53 x grip_force_n across 0.2-0.6 kg objects and 10-70 N grips.
const CAL = { yam: { share: FINGER_SHARE, hold: HOLD_RATIO }, panda: { share: 0.55, hold: 1.0 } };
const LIFT_ACCELS = [2.0, 1.5, 1.0, 0.7, 0.5, 0.35, 0.2];
const clampv = (x, a, b) => Math.min(b, Math.max(a, x));
const rnd = (x, q) => Math.round(x / q) * q;
const num = (x, q, d) => +rnd(x, q).toFixed(d);

// Grip-force window for a lift acceleration a: [force that stops slip, force that stays under the limits].
export function graspWindow(obj, a = 0.2, robot = 'yam') {
  const R = robotOf(robot), c = CAL[R.id];
  const load = obj.mass_kg * (G_ACC + a);
  const fragileCap = obj.max_safe_force_n / c.share;
  return { load, minForce: c.hold * load / Math.max(1e-6, obj.friction_mu), maxForce: Math.min(R.gripForceMax, fragileCap),
    limitedBy: fragileCap < R.gripForceMax ? 'fragile' : 'gripper' };
}

// Half-length of the object's footprint along x: a CoM beyond it tips the object over on its own.
export const footprintHalfX = (obj) => (obj.shape === 'tool' ? obj.length_m / 2 : obj.half_width_m);

// Can the object be grasped at all? It must stand on its own, and some grip force must both lift it
// (at the gentlest lift) and stay under the gripper and fragile limits.
export function graspFeasibility(obj, robot = 'yam') {
  const w = graspWindow(obj, LIFT_ACCELS[LIFT_ACCELS.length - 1], robot);
  const stands = Math.abs(obj.com_offset_x_m) < 0.92 * footprintHalfX(obj);
  const reason = !stands ? 'topples' : w.minForce > w.maxForce ? (w.limitedBy === 'fragile' ? 'fragile' : 'gripper') : null;
  return { feasible: !reason, reason, minForce: w.minForce, maxForce: w.maxForce, limitedBy: w.limitedBy };
}

// Highest point of the object (the tool's steel head stands 40 % taller than its handle).
export const objectTop = (obj) => (obj.shape === 'tool' ? 1.4 * obj.height_m : obj.height_m);

function graspGeometry(obj, naive, robot = 'yam') {
  const R = robotOf(robot), b = paramBounds(obj, R);
  const off = obj.shape === 'tool'
    ? clampv(obj.com_offset_x_m, -0.08, 0.065)                      // stay on the handle (the narrower steel head starts at +7 cm)
    : clampv(obj.com_offset_x_m, -0.35 * obj.half_width_m, 0.35 * obj.half_width_m); // keep both pads square on the wall
  return {
    grasp_offset_x_m: num(off, 0.001, 3),
    grasp_height_m: num(clampv(R.palmAbove ? Math.max(naive.grasp_height_m, objectTop(obj) - R.palmAbove + 0.008) : naive.grasp_height_m,
      b.grasp_height_m[0], b.grasp_height_m[1]), 0.001, 3),                       // Panda: keep the palm clear of the rim
    pregrasp_opening_m: num(clampv(2 * obj.half_width_m + 0.022, b.pregrasp_opening_m[0], b.pregrasp_opening_m[1]), 0.001, 3),
  };
}

// First repair: centre the grip on the CoM, clear the object while descending, pick the fastest lift whose
// slip/crush window has room, and grip in the middle of that window.
export function planRepair(obj, naive, robot = 'yam') {
  const feas = graspFeasibility(obj, robot);
  const geo = graspGeometry(obj, naive, robot);
  const fMax = feas.maxForce;
  let a = LIFT_ACCELS[LIFT_ACCELS.length - 1], margin = 1;
  for (const want of [1.3, 1.12, 1.0]) {
    const hit = LIFT_ACCELS.find((x) => want * graspWindow(obj, x, robot).minForce <= fMax);
    if (hit !== undefined) { a = hit; margin = want; break; }
  }
  const fMin = graspWindow(obj, a, robot).minForce;
  let F = feas.feasible ? Math.max(margin * fMin, (margin * fMin + fMax) / 2) : fMax;
  F = Math.max(2, Math.min(rnd(F, 0.5), Math.floor(fMax * 2) / 2));   // 0.5 N steps, never rounded past the cap
  const params = { ...geo, grip_force_n: F, lift_accel_mps2: num(a, 0.05, 2) };
  return { params: Object.fromEntries(PARAM_KEYS.map((k) => [k, params[k]])), feasible: feas.feasible, reason: feas.reason,
    minForce: +graspWindow(obj, a, robot).minForce.toFixed(1), minForceAny: +feas.minForce.toFixed(1), maxForce: +fMax.toFixed(1), limitedBy: feas.limitedBy };
}

// Next repair after a verified MuJoCo failure, or null when nothing physical is left to change.
export function refineRepair(obj, params, after, plan, robot = 'yam') {
  const R = robotOf(robot);
  const p = { ...params }, b = paramBounds(obj, R), fMax = plan.maxForce;
  switch (after.failure) {
    case 'SLIP_DROP': p.grip_force_n = Math.min(fMax, p.grip_force_n * 1.2 + 1); p.lift_accel_mps2 = Math.max(0.2, p.lift_accel_mps2 * 0.6); break;
    case 'TIP_TUMBLE': p.grasp_offset_x_m = graspGeometry(obj, p, R).grasp_offset_x_m; p.grip_force_n = Math.min(fMax, p.grip_force_n * 1.3 + 2); p.lift_accel_mps2 = Math.max(0.2, p.lift_accel_mps2 * 0.4); break;
    case 'FORCE_LIMIT_EXCEEDED': p.grip_force_n = Math.max(2, p.grip_force_n * 0.85); p.lift_accel_mps2 = Math.max(0.2, p.lift_accel_mps2 * 0.6); break;
    case 'APPROACH_KNOCKOVER': p.pregrasp_opening_m = R.openingMax; p.grasp_height_m = Math.min(b.grasp_height_m[1], p.grasp_height_m + 0.008); break;
    default: p.lift_accel_mps2 = Math.max(0.2, p.lift_accel_mps2 * 0.7);
  }
  p.grip_force_n = num(Math.floor(p.grip_force_n * 2) / 2, 0.5, 1);
  p.lift_accel_mps2 = num(p.lift_accel_mps2, 0.05, 2);
  p.grasp_height_m = num(p.grasp_height_m, 0.001, 3);
  p.pregrasp_opening_m = num(p.pregrasp_opening_m, 0.001, 3);
  return PARAM_KEYS.some((k) => Math.abs(p[k] - params[k]) > 1e-9) ? p : null;
}

// Closed-loop offline repair: plan, verify in MuJoCo, refine, verify ... (at most maxRuns physics runs).
// evaluate(params) -> summary | null (null = cancelled; the loop stops and returns null).
export async function repairOffline(obj, naive, evaluate, { maxRuns = 4, robot = 'yam' } = {}) {
  const plan = planRepair(obj, naive, robot);
  const tried = [];
  let params = plan.params;
  for (let i = 0; i < maxRuns && params; i++) {
    const after = await evaluate(params);
    if (!after) return null;
    tried.push({ params, after });
    if (after.success || !plan.feasible) break;
    params = refineRepair(obj, params, after, plan, robot);
  }
  const best = tried.find((t) => t.after.success) || tried[tried.length - 1];
  return { plan, params: best.params, after: best.after, attempts: tried };
}
