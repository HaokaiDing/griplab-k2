"""GripLab K2 Horizon repair contract + bridge to the real MuJoCo WebAssembly simulator.

Pure Python 3 standard library.

* The physics is NOT computed here. Every grasp outcome comes from
  ``sim/griplab_sim.mjs`` running MuJoCo WebAssembly (mujoco-js 0.0.7) with
  the I2RT YAM 6-DoF arm or the Franka Emika Panda 7-DoF arm -- in the browser,
  or headless through ``node sim/cli.mjs`` (``run_mujoco`` below).
* This module owns the exact request contract sent to K2 Horizon
  (system prompt, payload, request body) and the parser for its JSON reply.
  ``server.py`` (/api/repair) and ``scripts/run_k2_benchmarks.py`` share it.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent

K2_MODEL = "IFM/K2-Horizon-375B-A23B"
K2_BASE_URL = "https://api.ifm.ai/v1"

PARAM_KEYS = ("grasp_offset_x_m", "grasp_height_m", "grip_force_n", "lift_accel_mps2", "pregrasp_opening_m")
FAILURE_CODES = ("APPROACH_KNOCKOVER", "SLIP_DROP", "TIP_TUMBLE", "FORCE_LIMIT_EXCEEDED", "TIMEOUT")

ROBOT_IDS = ("yam", "panda")
ROBOT = {
    "arm": "I2RT YAM 6-DoF arm (MJCF from mjlab asset_zoo, Apache-2.0) with its parallel-jaw crank gripper",
    "simulator": "MuJoCo 3 WebAssembly (mujoco-js 0.0.7), mj_step at 500 Hz, elliptic friction cones, impratio 10",
    "controller": ("damped-least-squares IK on the grasp site, min-jerk Cartesian waypoints: "
                   "home -> pregrasp 10 cm above -> vertical descent -> close -> lift 15 cm -> "
                   "transport to the target pad -> hold"),
    "gripper": {
        "max_squeeze_force_n": 38.0,
        "max_opening_m": 0.074,
        "squeeze_split": "the finger actuator force grip_force_n is shared by the two coupled fingers (about grip_force_n/2 normal force per finger)",
        "finger_geometry": ("each finger has two vertical plates about 4 cm wide along the object's x axis; "
                            "the plate tips reach 2.3 cm below the grasp height, so grasp_height_m < 0.025 m hits the table"),
        "closing_speed_mps": 0.06,
    },
    "lift_profile": "min-jerk; peak vertical acceleration equals lift_accel_mps2 over a 0.15 m lift",
}
ROBOTS = {
    "yam": ROBOT,
    "panda": {
        "arm": ("Franka Emika Panda 7-DoF arm (MJCF from DeepMind MuJoCo Menagerie, Apache-2.0) with the Franka Hand "
                "parallel gripper"),
        "simulator": ROBOT["simulator"],
        "controller": ROBOT["controller"] + "; the redundant elbow is held near its elbow-up home posture by a nullspace bias",
        "gripper": {
            "max_squeeze_force_n": 70.0,
            "max_opening_m": 0.08,
            "squeeze_split": "the hand's tendon actuator force grip_force_n is shared by the two coupled fingers (about grip_force_n/2 normal force per finger)",
            "finger_geometry": ("each finger carries a 1.7 cm x 1.7 cm rubber fingertip pad; the fingertips reach 0.95 cm below the "
                                "grasp height and the palm starts 3.7 cm above it"),
            "closing_speed_mps": 0.05,
        },
        "lift_profile": ROBOT["lift_profile"],
    },
}

SUCCESS_RULE = ("SUCCESS = the object is carried to the target pad and held for >= 0.8 s with tilt < 15 deg, "
                "slip through the pads < 2 cm, and every finger contact force <= the object's max_safe_force_n "
                "(30 ms low-pass contact sensor read from mjData.efc_force).")

ARM_PHRASE = {"yam": "an I2RT YAM 6-DoF arm", "panda": "a Franka Emika Panda 7-DoF arm with the Franka Hand"}

SYSTEM_PROMPT_TEMPLATE = (
    "You are an expert robot manipulation and rigid-body contact-mechanics engineer. "
    "A grasp policy was transferred from a different source gripper to {arm} and FAILED inside a "
    "real MuJoCo rigid-body simulation. You receive the object specification, the robot/gripper specification, "
    "the naive transferred grasp parameters and the failed MuJoCo telemetry (failure code, physical detail, "
    "contact forces, tilt, slip). Diagnose the physical root cause with numbers and return repaired grasp "
    "parameters that will make the same simulation succeed.\n"
    "Reasoning budget: at most ~400 words. Take mechanics_notes as given (do not re-derive the contact model), "
    "do one back-of-envelope estimate per failure mode, choose values with a clear safety margin, then answer. "
    "The simulator re-runs your parameters and reports back if the grasp still fails.\n"
    "Return ONLY a JSON object with keys:\n"
    "- diagnosis: concise 1-2 sentence physical root-cause explanation with numbers\n"
    "- changes_summary: array of 2-5 short strings, one per parameter change and why\n"
    "- repaired_params: object with numeric keys grasp_offset_x_m, grasp_height_m, grip_force_n, "
    "lift_accel_mps2, pregrasp_opening_m (all inside parameter_bounds)"
)


def system_prompt(robot: str = "yam") -> str:
    return SYSTEM_PROMPT_TEMPLATE.format(arm=ARM_PHRASE[robot])


SYSTEM_PROMPT = system_prompt("yam")

PARAM_DOC = {
    "grasp_offset_x_m": "where the finger pads close along the object's long (x) axis, relative to the object's geometric centre",
    "grasp_height_m": "height of the finger-pad centre above the table when the gripper closes",
    "grip_force_n": "finger actuator force limit (the squeeze saturates at this force)",
    "lift_accel_mps2": "peak vertical acceleration of the lift",
    "pregrasp_opening_m": "inner gap between the finger plates while descending onto the object",
}


MECHANICS_NOTES = (
    "Steady squeeze: each finger presses with about grip_force_n/2 normal force (the reported finger force is a "
    "30 ms low-pass sensor, so at a failure instant during closing it may still be rising). "
    "Vertical hold needs mu * (sum of finger normal forces) > m*(g + lift_accel). "
    "A centre of mass away from the grasp line creates a torque m*(g + a)*|grasp_offset_x - com_offset_x| that the "
    "pads must resist with torsional friction, which is small. "
    "The plates must clear the object while descending: pregrasp_opening_m must exceed the object width. "
    "Fragile objects fail as soon as either finger force exceeds max_safe_force_n."
)
PALM_NOTE = (" The palm starts palm_above_grasp_height_m above the grasp height: if grasp_height_m plus that clearance "
             "is below the object's top, the palm strikes the object while descending.")


def mechanics_notes(robot: str = "yam") -> str:
    return MECHANICS_NOTES + (PALM_NOTE if robot == "panda" else "")


ROBOT_PAYLOAD = {
    "yam": {"arm": "I2RT YAM 6-DoF, top-down grasp, fingers close along the object's y axis",
            "gripper_max_force_n": 38.0, "gripper_max_opening_m": 0.074,
            "plate_tips_below_grasp_height_m": 0.023, "lift_height_m": 0.15},
    "panda": {"arm": "Franka Emika Panda 7-DoF with the Franka Hand, top-down grasp, fingers close along the object's y axis",
              "gripper_max_force_n": 70.0, "gripper_max_opening_m": 0.08,
              "fingertip_pad_size_m": 0.017, "fingertips_below_grasp_height_m": 0.0095,
              "palm_above_grasp_height_m": 0.0369, "lift_height_m": 0.15},
}
GRIPPER_LIMITS = {"yam": {"force": 38, "opening": 0.074, "height_min": 0.025},
                  "panda": {"force": 70, "opening": 0.08, "height_min": 0.015}}

TELEMETRY_KEYS = ("max_finger_contact_force_left_n", "max_finger_contact_force_right_n",
                  "max_finger_contact_force_before_closing_n", "max_palm_contact_force_before_closing_n", "max_tilt_before_grasp_deg",
                  "max_shift_before_grasp_m", "max_tilt_during_lift_deg", "object_rise_m",
                  "slip_through_pads_m", "tilt_deg", "sim_time_s")


def param_bounds(obj: dict, robot: str = "yam") -> dict:
    """Mirror of paramBounds() in sim/griplab_sim.mjs."""
    g = GRIPPER_LIMITS[robot]
    return {
        "grasp_offset_x_m": [-0.08, 0.08],
        "grasp_height_m": [g["height_min"], max(round(g["height_min"] + 0.001, 6), obj["height_m"] - 0.008)],
        "grip_force_n": [2, g["force"]],
        "lift_accel_mps2": [0.2, 4.0],
        "pregrasp_opening_m": [0.02, g["opening"]],
    }


def build_repair_messages(case: dict, failed: dict, previous_attempts=None) -> list:
    """case: {title, object, naive_params, param_bounds, robot?}; failed: MuJoCo summary of the naive run."""
    robot = case.get("robot") or "yam"
    if robot not in ROBOTS:
        raise ValueError(f"unknown robot {robot!r}")
    tel = failed.get("telemetry", {}) or {}
    payload = {
        "scenario": case.get("title", "custom object"),
        "object": case["object"],
        "robot": ROBOT_PAYLOAD[robot],
        "naive_params": {k: case["naive_params"][k] for k in PARAM_KEYS},
        "mujoco_failure": {
            "code": failed.get("failure"),
            "detail": failed.get("detail"),
            "phase": failed.get("phase_end"),
            "time_s": failed.get("t_end"),
            "telemetry_at_failure": {k: tel[k] for k in TELEMETRY_KEYS if k in tel},
            "if_execution_continued": failed.get("after_failure_if_execution_continued", {}),
        },
        "success_rule": SUCCESS_RULE,
        "mechanics_notes": mechanics_notes(robot),
        "parameter_meaning": PARAM_DOC,
        "parameter_bounds": case["param_bounds"],
    }
    if previous_attempts:
        payload["previous_repairs_that_still_failed_in_mujoco"] = previous_attempts
    return [
        {"role": "system", "content": system_prompt(robot)},
        {"role": "user", "content": json.dumps(payload, indent=1)},
    ]


def build_request_body(messages: list, model: str = K2_MODEL) -> dict:
    return {
        "model": model,
        "messages": messages,
        "temperature": 0.6,
        "top_p": 0.95,
        "max_tokens": 8000,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"reasoning_effort": "medium"},
    }


def parse_k2_content(content: str) -> dict:
    """Parse K2's JSON reply; falls back to the first balanced JSON object with repaired_params."""
    content = (content or "").strip()
    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    dec = json.JSONDecoder()
    for idx, ch in enumerate(content):
        if ch == "{":
            try:
                cand, _ = dec.raw_decode(content[idx:])
            except json.JSONDecodeError:
                continue
            if isinstance(cand, dict) and "repaired_params" in cand:
                return cand
    raise ValueError("K2 reply did not contain a JSON object with repaired_params")


def split_reasoning(content: str, reasoning: str) -> tuple:
    """Return (reasoning_trace, source). If the model leaked its reasoning into
    ``content`` before the JSON object, that prose is the trace."""
    if reasoning and reasoning.strip():
        return reasoning.strip(), "reasoning_field"
    content = content or ""
    idx = content.find("{")
    prefix = content[:idx].strip() if idx > 0 else ""
    return prefix, ("content_prefix" if prefix else "none")


def coerce_params(raw: dict, bounds: dict | None = None) -> tuple:
    """Return (params, clamped_keys). Values outside the bounds are clamped (and reported)."""
    out, clamped = {}, []
    for k in PARAM_KEYS:
        if k not in raw:
            raise ValueError(f"repaired_params missing {k}")
        v = float(raw[k])
        if v != v:
            raise ValueError(f"{k} is NaN")
        if bounds and k in bounds:
            lo, hi = bounds[k]
            if v < lo or v > hi:
                clamped.append(k)
                v = min(hi, max(lo, v))
        out[k] = v
    return out, clamped


# ---------------------------------------------------------------------------
# Bridge to the real MuJoCo WASM simulator (headless Node)
# ---------------------------------------------------------------------------
def node_bin() -> str:
    for cand in (os.environ.get("NODE"), shutil.which("node"), "/opt/homebrew/opt/node@24/bin/node", "/usr/local/bin/node"):
        if cand and pathlib.Path(cand).exists():
            return cand
    raise RuntimeError("node (>= 18) is required to run MuJoCo WASM headless")


def describe() -> dict:
    out = subprocess.run([node_bin(), str(ROOT / "sim" / "cli.mjs"), "--describe"],
                         capture_output=True, text=True, check=True, timeout=120)
    return json.loads(out.stdout)


def run_mujoco(jobs: list, trace: bool = False) -> list:
    """jobs: [{"case_id": "tool", "params": {...}, "object": {...optional}, "robot": "yam|panda"}] -> MuJoCo summaries."""
    out = subprocess.run([node_bin(), str(ROOT / "sim" / "cli.mjs")], input=json.dumps({"jobs": jobs, "trace": trace}),
                         capture_output=True, text=True, check=True, timeout=600)
    return json.loads(out.stdout)["results"]
