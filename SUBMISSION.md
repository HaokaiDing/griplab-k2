# GripLab — K2 Horizon Ascent Challenge submission (Demo Showcase Project)

Live demo: https://haokaiding.com/griplab-k2/

---

## 1. What it is

GripLab tackles a common robotics problem: grasp parameters tuned on one gripper rarely survive transfer to another robot. The page runs **two real robot arms in MuJoCo WebAssembly inside the browser** — the compact black **I2RT YAM (6-DoF)** and the white **Franka Emika Panda (7-DoF + Franka Hand)** from DeepMind's MuJoCo Menagerie — rendered with three.js in a studio scene with soft shadows and live contact-force arrows. A segmented switch in the Hero, Compare and Playground sections swaps arms.

Each grasp is planned with damped-least-squares IK (with a nullspace pull toward the Panda's elbow-up posture on the redundant 7-DoF arm) and executed by each robot's position servos and force-limited gripper. Every joint angle, finger stroke, object pose, contact, slip and tumble comes from `mj_step`, with no animation. On both arms, three transfers fail for real:

- An off-centre weighted tool tumbles in the fingers.
- A tall wet bottle is struck by fingertips opened too narrow.
- A glass beaker is squeezed past its 12 N limit.

Judges can orbit the scene and flip between the naive and the K2-repaired grasp. In Compare, they watch both simulations run side by side. In the Playground, they pick an arm, rewrite the object's MJCF (mass, friction, centre of mass, fragility) and repair the new failure. Without an API key, the Playground repairs custom objects with a built-in physics planner calibrated to the selected arm's gripper and verifies the result in MuJoCo (unmodified presets replay K2's recorded fix). Entering a K2 API key (sent straight from the browser to the K2 endpoint) or running locally via `server.py` with `K2_API_KEY` calls live K2 Horizon.

## 2. How it uses K2 Horizon

K2 handles the slow, causal part of the loop and never the 500 Hz contact loop.

1. When MuJoCo reports a failure, GripLab sends `IFM/K2-Horizon-375B-A23B` (`reasoning_effort: "medium"`, `json_object`, `max_tokens 8000`) a compact report built from mjData: the failure code, finger normal forces from `efc_force`, tilt from the free-joint quaternion, slip through the pads, contact before closing, and parameter bounds.
2. K2 returns a numeric diagnosis and five set-points: grasp offset, grasp height, grip force (written into the gripper's `forcerange`), lift acceleration and pregrasp opening.
3. Those numbers are never trusted directly. The identical MuJoCo episode re-runs them, and any remaining failure goes back to K2.

The request is the same for both arms. Only the robot description changes: the arm's name, its gripper's force and stroke (38 N / 7.4 cm on the YAM, 70 N / 8 cm on the Panda) and its finger geometry (the Panda's 1.7 cm pads and the palm 3.7 cm above them).

Benchmark results, all from real and unedited K2 responses. Response IDs, latencies, tokens and the rejected retries are logged in `data/griplab_runs.json`; the webpage surfaces each physical diagnosis and K2's reasoning:

- **0/6 naive grasps hold; 6/6 K2 repairs hold in MuJoCo, across two robots.**
- Tool: on both arms K2 moved the grasp 4.5 cm onto the centre of mass. It holds with 1.0° of tilt on the YAM and 0.6° on the Panda instead of tumbling.
- Beaker: K2 cut the grip force from 35 N to 12 N on the YAM and 10 N on the Panda. The peak finger force is 6.2 N and 5.1 N against the 12 N limit, and the beaker still lifts 15 cm.
- Accepted calls took 6–51 s. All three Panda repairs were accepted on the first reply; on the YAM, five earlier replies hit the 8,000-token cap without `finish_reason: "stop"` and were rejected and retried (full raw logs in `data/griplab_runs.json`).

## 3. Why it matters and how to run it

The pattern is fast physics, slow LLM diagnosis and verification in the same simulator. It puts a large reasoning model into a physical loop without trusting it blindly, and GripLab makes every step visible. Running the same loop on a 6-DoF and a 7-DoF arm with different grippers shows it is not tuned to one robot.

**Run it:**

- `python3 server.py`, then open `http://localhost:8765`. Add `K2_API_KEY=...` for live repairs.
- Or publish the folder on GitHub Pages. Everything is vendored, with no CDN.

**Reproduce and test:**

- `scripts/run_k2_benchmarks.py` regenerates the benchmark from live K2 calls.
- `python3 -m unittest discover -s tests` re-runs every episode on both robots in MuJoCo and checks the data, server and zip.
