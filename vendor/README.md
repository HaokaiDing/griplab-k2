# Vendored dependencies (no CDN)

| Path | Package | License |
| --- | --- | --- |
| `mujoco/mujoco_wasm.js` | `mujoco-js@0.0.7` — MuJoCo compiled to WebAssembly (the `.wasm` is embedded in this ES module) | Apache-2.0 |
| `three/three.module.js`, `three/three.core.js` | `three@0.187.0` | MIT (`three/LICENSE`) |
| `three/addons/OrbitControls.js` | `three@0.187.0` examples/jsm/controls | MIT |

The YAM meshes are rendered straight from the compiled `mjModel` (`mesh_vert`/`mesh_face`), so no STL loader is needed in the browser.
