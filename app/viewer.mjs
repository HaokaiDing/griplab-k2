// Three.js studio renderer for a live MuJoCo model. It draws exactly what mjModel/mjData contain:
// the robot visual meshes (I2RT YAM or Franka Panda) come from model.mesh_vert/mesh_face, and every frame
// each geom is placed at data.geom_xpos / data.geom_xmat. Contact arrows come from data.contact + data.efc_force.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { TABLE_Z, TARGET_POS } from '../sim/griplab_sim.mjs';

const BG = 0xF5F5F7;
const meshCache = new Map();     // robot + mesh id -> BufferGeometry (each robot is identical across models)

// smooth = use MuJoCo's own crease-aware vertex normals (mesh_normal / mesh_facenormal) for curved castings
// like the Panda's; otherwise flat face normals (the YAM's machined CAD parts).
function meshGeometry(m, id, robot = 'yam', smooth = false) {
  const key = `${robot}:${id}:${m.mesh_vertnum[id]}:${m.mesh_facenum[id]}`;
  if (meshCache.has(key)) return meshCache.get(key);
  const va = m.mesh_vertadr[id], vn = m.mesh_vertnum[id], fa = m.mesh_faceadr[id], fn = m.mesh_facenum[id];
  const V = m.mesh_vert, F = m.mesh_face;
  const pos = new Float32Array(fn * 9);
  for (let f = 0; f < fn; f++) {
    for (let k = 0; k < 3; k++) {
      const v = F[3 * (fa + f) + k];
      if (v < 0 || v >= vn) continue;
      pos[9 * f + 3 * k] = V[3 * (va + v)]; pos[9 * f + 3 * k + 1] = V[3 * (va + v) + 1]; pos[9 * f + 3 * k + 2] = V[3 * (va + v) + 2];
    }
  }
  let g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  let normals = null;
  if (smooth) {
    try {
      const na = m.mesh_normaladr[id], nn = m.mesh_normalnum[id], N = m.mesh_normal, FN = m.mesh_facenormal;
      normals = new Float32Array(fn * 9);
      for (let f = 0; f < fn; f++) for (let k = 0; k < 3; k++) {
        const n = FN[3 * (fa + f) + k]; if (n < 0 || n >= nn) { normals = null; break; }
        normals[9 * f + 3 * k] = N[3 * (na + n)]; normals[9 * f + 3 * k + 1] = N[3 * (na + n) + 1]; normals[9 * f + 3 * k + 2] = N[3 * (na + n) + 2];
      }
    } catch (_) { normals = null; }
  }
  if (normals) g.setAttribute('normal', new THREE.BufferAttribute(normals, 3)); else g.computeVertexNormals();
  meshCache.set(key, g);
  return g;
}

const MAT = {
  graphite: () => new THREE.MeshPhysicalMaterial({ color: 0x3A3A40, roughness: 0.42, metalness: 0.35, clearcoat: 0.3, clearcoatRoughness: 0.4 }),
  aluminium: () => new THREE.MeshPhysicalMaterial({ color: 0xE9E9EC, roughness: 0.32, metalness: 0.2, clearcoat: 0.6, clearcoatRoughness: 0.25 }),
  wood: () => new THREE.MeshPhysicalMaterial({ color: 0xB4835A, roughness: 0.5, metalness: 0.0, clearcoat: 0.7, clearcoatRoughness: 0.3 }),
  steel: () => new THREE.MeshPhysicalMaterial({ color: 0x9EA3AA, roughness: 0.28, metalness: 0.92 }),
  bottle: () => new THREE.MeshPhysicalMaterial({ color: 0x3E8E7E, roughness: 0.12, metalness: 0.0, transmission: 0.55, thickness: 0.02, ior: 1.46, transparent: true, opacity: 0.92, clearcoat: 1, clearcoatRoughness: 0.05 }),
  glass: () => new THREE.MeshPhysicalMaterial({ color: 0xBFDDF0, roughness: 0.06, metalness: 0.0, transmission: 0.55, thickness: 0.006, ior: 1.47, transparent: true, opacity: 0.78, clearcoat: 1, clearcoatRoughness: 0.02, side: THREE.DoubleSide }),
  // Franka Panda: gloss-white powder-coated castings, satin off-white covers, anodized dark-grey joints, status LEDs.
  pandaWhite: () => new THREE.MeshPhysicalMaterial({ color: 0xF2F2F4, roughness: 0.3, metalness: 0.0, clearcoat: 0.9, clearcoatRoughness: 0.18, sheen: 0.2, sheenColor: 0xFFFFFF }),
  pandaSatin: () => new THREE.MeshPhysicalMaterial({ color: 0xDCDFE3, roughness: 0.48, metalness: 0.05, clearcoat: 0.4, clearcoatRoughness: 0.35 }),
  pandaAnodized: () => new THREE.MeshPhysicalMaterial({ color: 0x45464C, roughness: 0.36, metalness: 0.6, clearcoat: 0.35, clearcoatRoughness: 0.3 }),
  led: (c) => new THREE.MeshStandardMaterial({ color: c, emissive: c, emissiveIntensity: 0.55, roughness: 0.3 }),
};
// Panda material from the MJCF material rgba (white / off_white / black / light_blue / green).
function pandaMaterial(r, g, b) {
  if (b > 0.6 && r < 0.2) return MAT.led(0x1E9BE0);
  if (g > 0.8 && r < 0.2) return MAT.led(0x2DBE6C);
  const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  return l > 0.97 ? MAT.pandaWhite() : l > 0.6 ? MAT.pandaSatin() : MAT.pandaAnodized();
}

function makeArrow() {
  const g = new THREE.Group();
  const mat = new THREE.MeshStandardMaterial({ color: 0x0071E3, roughness: 0.4, metalness: 0.1, emissive: 0x001a33 });
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 1, 12), mat);
  const head = new THREE.Mesh(new THREE.ConeGeometry(1, 1, 16), mat);
  g.add(shaft, head); g.userData = { shaft, head, mat }; g.visible = false;
  return g;
}
const Y = new THREE.Vector3(0, 1, 0);
function setArrow(a, origin, dir, len, color) {
  const { shaft, head, mat } = a.userData;
  const r = 0.0028, hl = Math.min(0.016, len * 0.45), sl = Math.max(0.001, len - hl);
  a.position.copy(origin);
  a.quaternion.setFromUnitVectors(Y, dir);
  shaft.scale.set(r, sl, r); shaft.position.set(0, sl / 2, 0);
  head.scale.set(r * 2.6, hl, r * 2.6); head.position.set(0, sl + hl / 2, 0);
  mat.color.set(color); a.visible = true;
}

export class MjViewer {
  constructor(box, opts = {}) {
    this.box = box; this.opts = opts;
    const canvas = box.querySelector('canvas');
    const r = this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, powerPreference: 'high-performance', preserveDrawingBuffer: !!opts.preserve });
    r.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFShadowMap; // three r187 folded PCFSoftShadowMap into PCFShadowMap (soft, uses shadow.radius)
    r.outputColorSpace = THREE.SRGBColorSpace; r.toneMapping = THREE.ACESFilmicToneMapping; r.toneMappingExposure = 1.05;
    r.setClearColor(BG, 1);
    const scene = this.scene = new THREE.Scene();
    scene.background = new THREE.Color(BG);
    scene.fog = new THREE.Fog(BG, 1.9, 4.6);
    const cam = this.camera = new THREE.PerspectiveCamera(34, 1, 0.01, 20);
    cam.up.set(0, 0, 1);
    this.home = opts.home || { pos: [0.95, -0.72, 0.42], target: [0.2, 0.08, -0.07] };
    const ctl = this.controls = new OrbitControls(cam, canvas);
    ctl.enableDamping = true; ctl.dampingFactor = 0.08; ctl.minDistance = 0.3; ctl.maxDistance = 3.2;
    ctl.maxPolarAngle = Math.PI * 0.495; ctl.enablePan = true; ctl.screenSpacePanning = true;
    this.resetCamera();
    // studio lights: hemisphere + key (shadows) + fill + rim
    scene.add(new THREE.HemisphereLight(0xFFFFFF, 0xD8D8DE, 1.15));
    const key = new THREE.DirectionalLight(0xFFFFFF, 2.4);
    key.position.set(0.9, -0.6, 1.6); key.target.position.set(0.2, 0.05, TABLE_Z);
    key.castShadow = true; key.shadow.mapSize.set(2048, 2048); key.shadow.radius = 4; key.shadow.bias = -0.0004; key.shadow.normalBias = 0.01;
    Object.assign(key.shadow.camera, { left: -0.7, right: 0.7, top: 0.7, bottom: -0.7, near: 0.2, far: 4 });
    scene.add(key, key.target);
    const fill = new THREE.DirectionalLight(0xEEF3FF, 0.7); fill.position.set(-1.0, -1.2, 0.6); scene.add(fill);
    const rim = new THREE.DirectionalLight(0xFFFFFF, 1.1); rim.position.set(-0.6, 1.4, 1.0); scene.add(rim);
    // studio tabletop + grid (the MuJoCo table plane sits at TABLE_Z)
    const floor = new THREE.Mesh(new THREE.CircleGeometry(9, 96), new THREE.MeshStandardMaterial({ color: 0xFBFBFC, roughness: 0.92 }));
    floor.position.z = TABLE_Z; floor.receiveShadow = true; scene.add(floor);
    const grid = new THREE.GridHelper(2.0, 40, 0xC9C9D0, 0xE2E2E7); grid.rotation.x = Math.PI / 2; grid.position.z = TABLE_Z + 0.0004;
    grid.material.transparent = true; grid.material.opacity = 0.7; scene.add(grid);
    // green target pad (the "target" site in the MJCF)
    const pad = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, 0.002, 64), new THREE.MeshStandardMaterial({ color: 0x2DBE6C, roughness: 0.6, transparent: true, opacity: 0.85 }));
    pad.rotation.x = Math.PI / 2; pad.position.set(TARGET_POS[0], TARGET_POS[1], TABLE_Z + 0.001); pad.receiveShadow = true; scene.add(pad);
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.047, 0.051, 64), new THREE.MeshBasicMaterial({ color: 0x16803C }));
    ring.position.set(TARGET_POS[0], TARGET_POS[1], TABLE_Z + 0.0022); scene.add(ring);
    this.root = new THREE.Group(); scene.add(this.root);
    this.arrows = []; this.arrowGroup = new THREE.Group(); scene.add(this.arrowGroup);
    for (let i = 0; i < 28; i++) { const a = makeArrow(); this.arrows.push(a); this.arrowGroup.add(a); }
    this.com = new THREE.Mesh(new THREE.SphereGeometry(0.0065, 20, 14), new THREE.MeshBasicMaterial({ color: 0xD92D20, depthTest: false }));
    this.com.renderOrder = 10; scene.add(this.com); this.com.visible = false;
    this.showForces = true; this.geoms = []; this.ep = null;
    this.ro = new ResizeObserver(() => this.resize()); this.ro.observe(box); this.resize();
    canvas.addEventListener('webglcontextlost', (e) => e.preventDefault());
  }
  resetCamera() {
    const h = this.home; this.camera.position.set(...h.pos); this.controls.target.set(...h.target); this.controls.update();
  }
  resize() {
    const w = this.box.clientWidth, h = this.box.clientHeight; if (!w || !h) return;
    this.renderer.setSize(w, h, false); this.camera.aspect = w / h;
    // keep the horizontal field of view of a 34° / 16:10 shot on narrow canvases (phones, side-by-side panes)
    const a = w / h, ref = Math.tan((34 / 2) * Math.PI / 180) * 1.6;
    this.camera.fov = a >= 1.6 ? 34 : Math.min(72, 2 * Math.atan(ref / a) * 180 / Math.PI); this.camera.updateProjectionMatrix();
  }
  // Build three.js objects for every visual geom of an episode's mjModel.
  clear() {
    for (const o of this.geoms) { this.root.remove(o.mesh); if (o.own) o.mesh.geometry.dispose(); o.mesh.material.dispose(); }
    this.geoms = []; this.ep = null;
    for (const a of this.arrows) a.visible = false;
    this.com.visible = false;
  }
  setEpisode(ep) {
    this.clear();
    this.ep = ep; const { m } = ep;
    const objBody = ep.obody, obj = ep.obj;
    for (let g = 0; g < m.ngeom; g++) {
      const type = m.geom_type[g], grp = m.geom_group[g], body = m.geom_bodyid[g];
      let mesh = null, own = true;
      const s = [m.geom_size[3 * g], m.geom_size[3 * g + 1], m.geom_size[3 * g + 2]];
      if (type === 7 && grp === 2) {               // robot visual mesh
        const rid = ep.robot ? ep.robot.id : 'yam', mi = m.geom_matid[g];
        let mat;
        if (rid === 'panda') mat = mi >= 0 ? pandaMaterial(m.mat_rgba[4 * mi], m.mat_rgba[4 * mi + 1], m.mat_rgba[4 * mi + 2]) : MAT.pandaWhite();
        else mat = mi >= 0 && m.mat_rgba[4 * mi] > 0.5 ? MAT.aluminium() : MAT.graphite();
        mesh = new THREE.Mesh(meshGeometry(m, m.geom_dataid[g], rid, rid === 'panda'), mat); own = false;
      } else if (body === objBody) {               // the free object: render its exact collision shapes
        if (type === 6) {
          const head = g !== ep.firstObjGeom;
          mesh = new THREE.Mesh(roundedBox(2 * s[0], 2 * s[1], 2 * s[2], Math.min(0.004, s[1] * 0.3, s[2] * 0.3)), head ? MAT.steel() : MAT.wood());
        } else if (type === 5) {
          const geo = new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 72, 1, !!obj.glass); geo.rotateX(Math.PI / 2);
          mesh = new THREE.Mesh(geo, obj.glass ? MAT.glass() : MAT.bottle());
        }
      } else if (type === 6 && body === 0 && m.geom_contype[g] === 0 && grp === 0) { // riser under the arm
        mesh = new THREE.Mesh(roundedBox(2 * s[0], 2 * s[1], 2 * s[2], 0.006), new THREE.MeshStandardMaterial({ color: 0x3A3A3E, roughness: 0.55, metalness: 0.2 }));
      }
      if (!mesh) continue;
      mesh.castShadow = true; mesh.receiveShadow = true; mesh.matrixAutoUpdate = false;
      this.root.add(mesh); this.geoms.push({ g, mesh, own });
    }
    this.sync();
  }
  sync() {
    const ep = this.ep; if (!ep) return;
    const d = ep.d, P = d.geom_xpos, R = d.geom_xmat, mat = new THREE.Matrix4();
    for (const { g, mesh } of this.geoms) {
      const r = 9 * g;
      mat.set(R[r], R[r + 1], R[r + 2], P[3 * g], R[r + 3], R[r + 4], R[r + 5], P[3 * g + 1], R[r + 6], R[r + 7], R[r + 8], P[3 * g + 2], 0, 0, 0, 1);
      mesh.matrix.copy(mat); mesh.matrixWorldNeedsUpdate = true;
    }
    // object centre of mass (mjData.xipos) and contact-force vectors (mjData.contact + efc_force)
    const b = ep.obody, X = d.xipos; this.com.position.set(X[3 * b], X[3 * b + 1], X[3 * b + 2]); this.com.visible = this.showForces;
    let i = 0; const last = ep.last;
    if (this.showForces && last && last.pts) {
      const lim = ep.obj.max_safe_force_n;
      for (const p of last.pts) {
        if (i >= this.arrows.length || p.f < 0.05) continue;
        const len = Math.min(0.11, 0.012 + p.f * (p.side === 'T' ? 0.0025 : 0.0042));
        const dir = new THREE.Vector3(p.n[0], p.n[1], p.n[2]).normalize();
        const tail = new THREE.Vector3(p.pos[0], p.pos[1], p.pos[2]).addScaledVector(dir, -len);
        const color = p.side === 'T' ? 0x9A9AA2 : (Math.max(last.L, last.R) > lim ? 0xD92D20 : 0x0071E3);
        setArrow(this.arrows[i++], tail, dir, len, color);
      }
    }
    for (; i < this.arrows.length; i++) this.arrows[i].visible = false;
  }
  render() { this.controls.update(); this.renderer.render(this.scene, this.camera); }
  dispose() { this.ro.disconnect(); this.renderer.dispose(); }
}

function roundedBox(w, h, d, r) {
  // simple bevelled box built from an extruded rounded rectangle (x-y), extruded along z
  r = Math.max(0.0005, Math.min(r, w / 2 - 1e-4, h / 2 - 1e-4, d / 2 - 1e-4));
  const s = new THREE.Shape(), x = -w / 2, y = -h / 2;
  s.moveTo(x + r, y); s.lineTo(x + w - r, y); s.quadraticCurveTo(x + w, y, x + w, y + r); s.lineTo(x + w, y + h - r);
  s.quadraticCurveTo(x + w, y + h, x + w - r, y + h); s.lineTo(x + r, y + h); s.quadraticCurveTo(x, y + h, x, y + h - r);
  s.lineTo(x, y + r); s.quadraticCurveTo(x, y, x + r, y);
  const g = new THREE.ExtrudeGeometry(s, { depth: d - 2 * r, bevelEnabled: true, bevelThickness: r, bevelSize: 0, bevelSegments: 3, curveSegments: 6 });
  g.translate(0, 0, -(d - 2 * r) / 2);
  return g;
}
