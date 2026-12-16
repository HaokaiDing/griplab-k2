# GripLab

**Live Demo:** https://haokaiding.com/griplab-k2/

**Transfer fails. K2 repairs it in real MuJoCo, on two different robots.** GripLab runs two real robot arms in **MuJoCo WebAssembly** (`mujoco-js@0.0.7`) inside the browser, rendered with three.js: the compact **I2RT YAM (6-DoF)** with its crank gripper, and the white **Franka Emika Panda (7-DoF)** with the Franka Hand. Grasp parameters tuned on a different gripper are transferred to each arm and fail in real rigid-body physics: an off-centre tool tumbles, a tall wet bottle gets hit on the way down, and a glass beaker is squeezed past its limit. **K2 Horizon** (`IFM/K2-Horizon-375B-A23B`) reads the mjData telemetry, diagnoses the physical cause and returns five grasp parameters. The same MuJoCo episode then re-runs them, and only a grasp that holds counts. The loop and the K2 request are the same for both arms; only the robot description changes.

## Run

```bash
python3 server.py                     # http://localhost:8765  (add K2_API_KEY=... for live K2 repairs)
```

GitHub Pages / any static host: publish the folder as-is and open `index.html`. The physics, rendering and recorded K2 runs all work without a server. On a static host the Playground repairs custom objects with a physics planner (grip force chosen inside the slip/crush window of the selected arm's gripper, grasp centred on the CoM, every candidate verified in MuJoCo in the tab, and objects no grasp can lift reported as such); a visitor who enters a K2 key gets live K2 straight from the browser. Browsers can't load ES modules or WASM from `file://`, so serve the folder over http(s).

## What's real

- **Physics.** Every joint angle, finger stroke, object pose, contact, slip and tumble comes from `mj_step` at 500 Hz (`timestep 0.002`, elliptic cones, `impratio 10`). The renderer reads `geom_xpos`/`geom_xmat` every frame. Contact arrows are live contact normals scaled by `efc_force`.
- **Robots.** One registry (`ROBOTS` in `sim/griplab_sim.mjs`) holds everything the episode, planner and renderer need per arm.
  - *I2RT YAM, 6-DoF.* MJCF and meshes from the mjlab asset zoo (Apache-2.0, `assets/yam/NOTICE.md`). `scripts/make_yam_griplab.py` adds position servos, armature and a force-limited crank-gripper servo (38 N, 7.4 cm stroke), using values from mjlab's `yam_constants.py`.
  - *Franka Emika Panda, 7-DoF + Franka Hand.* MJCF from DeepMind's MuJoCo Menagerie `franka_emika_panda` (Apache-2.0, `assets/panda/NOTICE.md`). `scripts/make_panda_griplab.py` keeps the upstream kinematics, inertials, fingertip pads, finger tendon and equality, re-encodes the visual meshes as binary STL (7 MB instead of 33 MB of OBJ), and adds position servos with the upstream PD gains and Panda torque limits, a force-limited hand servo (70 N, 8 cm stroke) and a grasp site between the 1.7 cm fingertip pads. The Panda's palm sits 3.7 cm above its pads, so a grasp too low on a tall object hits the rim with the palm.
- **Controller.** Damped-least-squares IK runs on a scratch `MjData` with a finite-difference Jacobian. On the redundant 7-DoF Panda a nullspace term pulls the arm toward its elbow-up home posture, and the servos get velocity feed-forward so the heavier arm tracks the path. Min-jerk Cartesian waypoints follow: home → pregrasp → descend → close → lift 15 cm → transport to the green pad → hold. `grip_force_n` is written into the gripper actuator's `forcerange`.
- **Verdict, from mjData only.**
  - `APPROACH_KNOCKOVER`: finger contact (or, on the Panda, palm contact) before closing.
  - `FORCE_LIMIT_EXCEEDED`: finger normal force above `max_safe_force_n`, using a 30 ms low-pass on `efc_force`.
  - `TIP_TUMBLE`: tilt above 15° after the lift starts.
  - `SLIP_DROP`: more than 2 cm of slip through the pads.
  - `SUCCESS`: held for 0.8 s at the target.
- **K2.** `scripts/run_k2_benchmarks.py` runs each naive grasp headless in the same WASM (`node sim/cli.mjs`). It sends the failure telemetry to K2 with `reasoning_effort: "medium"`, `json_object` and `max_tokens 8000`, re-runs K2's parameters, and feeds any remaining failure back to K2. Replies without `finish_reason: "stop"` are rejected and kept in the log. The system prompt and payload are built by one function for both arms; only the arm's name, gripper limits and finger geometry differ (the YAM prompt is byte-identical to the one its recorded runs used).

## Benchmark (`data/griplab_runs.json`)

| Robot | Scenario | Naive transfer in MuJoCo | K2 Horizon repair → MuJoCo |
| --- | --- | --- | --- |
| YAM 6-DoF | Off-Center Weighted Tool (0.62 kg, μ 0.35, CoM +4.5 cm) | `TIP_TUMBLE` (rotates 15° in the fingers, 89° if execution continues) | grasp moved +4.5 cm onto the CoM, 30 N, 2.5 m/s² → holds, tilt 1.0° at hold (1.1° peak) |
| YAM 6-DoF | Tall Slippery Bottle (0.45 kg, μ 0.25, Ø 5 cm) | `APPROACH_KNOCKOVER` (4.5 cm opening lands on the 5 cm bottle) | 6 cm opening, 28 N, 0.5 m/s² → holds |
| YAM 6-DoF | Fragile Glass Beaker (0.28 kg, limit 12 N) | `FORCE_LIMIT_EXCEEDED` (35 N squeeze, peaks at 17.8 N/finger) | 12 N grip, 1 m/s² → holds, peak 6.2 N |
| Panda 7-DoF | Off-Center Weighted Tool | `TIP_TUMBLE` (rotates 15° in the small fingertip pads, 94° if execution continues) | grasp moved +4.5 cm onto the CoM, 30 N, 2 m/s² → holds, tilt 0.6° at hold (0.9° peak) |
| Panda 7-DoF | Tall Slippery Bottle | `APPROACH_KNOCKOVER` (fingertips land on the bottle with 9.0 N) | 6 cm opening, 30 N, 0.5 m/s² → holds |
| Panda 7-DoF | Fragile Glass Beaker | `FORCE_LIMIT_EXCEEDED` (35 N squeeze, peaks at 18.2 N/finger) | 10 N grip, 0.5 m/s² → holds, peak 5.1 N |

Result: **0/6 naive grasps hold and 6/6 K2 repairs hold in MuJoCo, across two robots.** The Panda's beaker grasp is transferred 8 cm up the wall instead of 5.5 cm so the palm clears the rim; its failure is still the 35 N squeeze. The accepted K2 calls took 6–51 s and 4.5k–8.3k tokens each. All three Panda repairs were accepted on the first reply; on the YAM, 5 earlier replies were truncated at 8,000 tokens, rejected and retried. All 11 raw calls (6 accepted + 5 truncated retries, with response IDs, latencies, tokens and reasoning traces) are recorded in `data/griplab_runs.json`; the webpage shows the concise physical diagnosis and K2's expandable reasoning. The browser and Node runs are bit-identical (checked by the tests).

## Layout

| Path | Purpose |
| --- | --- |
| `index.html`, `app/main.mjs`, `app/viewer.mjs` | Page, UI (YAM ⇄ Panda switch in Hero, Compare and Playground) and three.js studio renderer |
| `sim/griplab_sim.mjs` | Robot registry, scene MJCF builder, IK + waypoint controller, telemetry, classifier and offline planner (browser + Node) |
| `sim/cli.mjs` | Headless MuJoCo runner used by the benchmark and tests |
| `griplab_k2.py`, `app/k2.mjs` | K2 prompt and request contract (Python and browser mirrors), reply parsing, Node bridge |
| `server.py` | Stdlib server: static files (`.wasm` → `application/wasm`, `.js`/`.mjs` → `application/javascript`) plus the `POST /api/repair` K2 proxy |
| `vendor/` | mujoco-js 0.0.7 and three.js 0.187 (no CDN) |
| `assets/yam/`, `assets/panda/` | YAM MJCF + STL meshes; Panda MJCF + STL meshes (each with its upstream `LICENSE` and a `NOTICE.md`) |
| `scripts/` | `run_k2_benchmarks.py`, `build_zip.py`, `make_yam_griplab.py`, `make_panda_griplab.py`, `secret_scan.py` |

## Keys and verification

The K2 key is read at runtime from `K2_API_KEY`, a per-request `X-K2-Api-Key` header to the local proxy, or — on a static host — a key the visitor types into the Playground, which is sent only to the K2 endpoint. It stays in memory and is never logged or written anywhere.

```bash
python3 scripts/run_k2_benchmarks.py     # live K2 + MuJoCo -> data/griplab_runs.json (keeps verified runs; --force re-runs)
python3 scripts/build_zip.py             # dist/griplab-showcase.zip, checked: 0 secrets, 0 CDN refs, < 18 MB
python3 -m unittest discover -s tests    # MuJoCo re-runs on both robots, data, K2 contract, page, server, zip
```

To rebuild the Panda assets: `git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie /tmp/menagerie && python3 scripts/make_panda_griplab.py --src /tmp/menagerie/franka_emika_panda`.
