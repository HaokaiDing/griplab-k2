// Live K2 Horizon from the browser (static hosting): the same request griplab_k2.py / server.py send.
// The key is entered by the visitor, kept in memory only and sent only to the K2 endpoint over HTTPS.
import { PARAM_KEYS, paramBounds, ROBOTS } from '../sim/griplab_sim.mjs';

export const K2_MODEL = 'IFM/K2-Horizon-375B-A23B';
export const K2_URL = 'https://api.ifm.ai/v1/chat/completions';

const SUCCESS_RULE = 'SUCCESS = the object is carried to the target pad and held for >= 0.8 s with tilt < 15 deg, '
  + 'slip through the pads < 2 cm, and every finger contact force <= the object\'s max_safe_force_n '
  + '(30 ms low-pass contact sensor read from mjData.efc_force).';

const ARM_PHRASE = { yam: 'an I2RT YAM 6-DoF arm', panda: 'a Franka Emika Panda 7-DoF arm with the Franka Hand' };
export const systemPrompt = (robot = 'yam') => 'You are an expert robot manipulation and rigid-body contact-mechanics engineer. '
  + `A grasp policy was transferred from a different source gripper to ${ARM_PHRASE[robot]} and FAILED inside a `
  + 'real MuJoCo rigid-body simulation. You receive the object specification, the robot/gripper specification, '
  + 'the naive transferred grasp parameters and the failed MuJoCo telemetry (failure code, physical detail, '
  + 'contact forces, tilt, slip). Diagnose the physical root cause with numbers and return repaired grasp '
  + 'parameters that will make the same simulation succeed.\n'
  + 'Reasoning budget: at most ~400 words. Take mechanics_notes as given (do not re-derive the contact model), '
  + 'do one back-of-envelope estimate per failure mode, choose values with a clear safety margin, then answer. '
  + 'The simulator re-runs your parameters and reports back if the grasp still fails.\n'
  + 'Return ONLY a JSON object with keys:\n'
  + '- diagnosis: concise 1-2 sentence physical root-cause explanation with numbers\n'
  + '- changes_summary: array of 2-5 short strings, one per parameter change and why\n'
  + '- repaired_params: object with numeric keys grasp_offset_x_m, grasp_height_m, grip_force_n, '
  + 'lift_accel_mps2, pregrasp_opening_m (all inside parameter_bounds)';
export const SYSTEM_PROMPT = systemPrompt('yam');

const PARAM_DOC = {
  grasp_offset_x_m: "where the finger pads close along the object's long (x) axis, relative to the object's geometric centre",
  grasp_height_m: 'height of the finger-pad centre above the table when the gripper closes',
  grip_force_n: 'finger actuator force limit (the squeeze saturates at this force)',
  lift_accel_mps2: 'peak vertical acceleration of the lift',
  pregrasp_opening_m: 'inner gap between the finger plates while descending onto the object',
};

const MECHANICS_NOTES = 'Steady squeeze: each finger presses with about grip_force_n/2 normal force (the reported finger force is a '
  + '30 ms low-pass sensor, so at a failure instant during closing it may still be rising). '
  + 'Vertical hold needs mu * (sum of finger normal forces) > m*(g + lift_accel). '
  + 'A centre of mass away from the grasp line creates a torque m*(g + a)*|grasp_offset_x - com_offset_x| that the '
  + 'pads must resist with torsional friction, which is small. '
  + 'The plates must clear the object while descending: pregrasp_opening_m must exceed the object width. '
  + 'Fragile objects fail as soon as either finger force exceeds max_safe_force_n.';
const PALM_NOTE = ' The palm starts palm_above_grasp_height_m above the grasp height: if grasp_height_m plus that clearance '
  + "is below the object's top, the palm strikes the object while descending.";
const mechanicsNotes = (robot) => MECHANICS_NOTES + (robot === 'panda' ? PALM_NOTE : '');

// Mirror of griplab_k2.ROBOT_PAYLOAD: what K2 is told about each robot.
const ROBOT_PAYLOAD = {
  yam: { arm: "I2RT YAM 6-DoF, top-down grasp, fingers close along the object's y axis",
    gripper_max_force_n: ROBOTS.yam.gripForceMax, gripper_max_opening_m: ROBOTS.yam.openingMax,
    plate_tips_below_grasp_height_m: ROBOTS.yam.tipsBelow, lift_height_m: 0.15 },
  panda: { arm: "Franka Emika Panda 7-DoF with the Franka Hand, top-down grasp, fingers close along the object's y axis",
    gripper_max_force_n: ROBOTS.panda.gripForceMax, gripper_max_opening_m: ROBOTS.panda.openingMax,
    fingertip_pad_size_m: 0.017, fingertips_below_grasp_height_m: ROBOTS.panda.tipsBelow,
    palm_above_grasp_height_m: ROBOTS.panda.palmAbove, lift_height_m: 0.15 },
};

const TELEMETRY_KEYS = ['max_finger_contact_force_left_n', 'max_finger_contact_force_right_n',
  'max_finger_contact_force_before_closing_n', 'max_palm_contact_force_before_closing_n', 'max_tilt_before_grasp_deg',
  'max_shift_before_grasp_m', 'max_tilt_during_lift_deg', 'object_rise_m',
  'slip_through_pads_m', 'tilt_deg', 'sim_time_s'];

// Mirror of griplab_k2.build_repair_messages (the test-suite checks they produce the same payload).
export function buildRepairMessages(c, failed, previous) {
  const robot = c.robot || 'yam';
  if (!ROBOT_PAYLOAD[robot]) throw new Error(`unknown robot ${robot}`);
  const tel = failed.telemetry || {};
  const payload = {
    scenario: c.title || 'custom object',
    object: c.object,
    robot: ROBOT_PAYLOAD[robot],
    naive_params: Object.fromEntries(PARAM_KEYS.map((k) => [k, c.naive_params[k]])),
    mujoco_failure: {
      code: failed.failure, detail: failed.detail, phase: failed.phase_end, time_s: failed.t_end,
      telemetry_at_failure: Object.fromEntries(TELEMETRY_KEYS.filter((k) => k in tel).map((k) => [k, tel[k]])),
      if_execution_continued: failed.after_failure_if_execution_continued || {},
    },
    success_rule: SUCCESS_RULE,
    mechanics_notes: mechanicsNotes(robot),
    parameter_meaning: PARAM_DOC,
    parameter_bounds: c.param_bounds || paramBounds(c.object, robot),
  };
  if (previous && previous.length) payload.previous_repairs_that_still_failed_in_mujoco = previous;
  return [{ role: 'system', content: systemPrompt(robot) }, { role: 'user', content: JSON.stringify(payload, null, 1) }];
}

export function buildRequestBody(messages) {
  return { model: K2_MODEL, messages, temperature: 0.6, top_p: 0.95, max_tokens: 8000,
    response_format: { type: 'json_object' }, chat_template_kwargs: { reasoning_effort: 'medium' } };
}

// K2's JSON reply; falls back to the first balanced JSON object that carries repaired_params.
export function parseK2Content(content) {
  const s = String(content || '').trim();
  try { const j = JSON.parse(s); if (j && typeof j === 'object' && !Array.isArray(j)) return j; } catch (_) { /* scan below */ }
  for (let i = s.indexOf('{'); i >= 0; i = s.indexOf('{', i + 1)) {
    let depth = 0, str = false, esc = false;
    for (let j = i; j < s.length; j++) {
      const ch = s[j];
      if (str) { if (esc) esc = false; else if (ch === '\\') esc = true; else if (ch === '"') str = false; continue; }
      if (ch === '"') str = true; else if (ch === '{') depth++;
      else if (ch === '}' && --depth === 0) {
        try { const c = JSON.parse(s.slice(i, j + 1)); if (c && c.repaired_params) return c; } catch (_) { /* keep scanning */ }
        break;
      }
    }
  }
  throw new Error('K2 reply did not contain repaired_params');
}

export function coerceParams(raw, bounds) {
  const out = {}, clamped = [];
  for (const k of PARAM_KEYS) {
    let v = Number(raw && raw[k]);
    if (!Number.isFinite(v)) throw new Error(`repaired_params missing ${k}`);
    const [lo, hi] = bounds[k];
    if (v < lo || v > hi) { clamped.push(k); v = Math.min(hi, Math.max(lo, v)); }
    out[k] = v;
  }
  return { params: out, clamped };
}

// One K2 proposal (truncated replies are retried once). Throws on HTTP / network / parse errors.
export async function callK2Direct(key, c, failed, previous, { signal } = {}) {
  const messages = buildRepairMessages(c, failed, previous);
  for (let attempt = 0; attempt < 2; attempt++) {
    const t0 = performance.now();
    let r;
    try {
      r = await fetch(K2_URL, { method: 'POST', signal, cache: 'no-store', credentials: 'omit',
        headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' }, body: JSON.stringify(buildRequestBody(messages)) });
    } catch (e) {
      if (e && e.name === 'AbortError') throw e;
      // The browser hides the reason (an invalid key's 401 carries no CORS headers, so it surfaces as "Failed to fetch").
      const ne = new Error('The K2 key may be invalid, or the request was blocked before K2 answered.');
      ne.network = true; ne.cause = e; throw ne;
    }
    if (!r.ok) { const e = new Error(`K2 HTTP ${r.status}`); e.status = r.status; throw e; }
    const data = await r.json();
    const choice = (data.choices || [])[0] || {}, msg = choice.message || {};
    if (choice.finish_reason !== 'stop') continue;
    const parsed = parseK2Content(msg.content);
    const { params, clamped } = coerceParams(parsed.repaired_params, c.param_bounds || paramBounds(c.object, c.robot || 'yam'));
    const idx = String(msg.content || '').indexOf('{');
    return {
      diagnosis: String(parsed.diagnosis || ''), changes_summary: (parsed.changes_summary || []).map(String).slice(0, 8),
      repaired_params: params, clamped_params: clamped,
      reasoning: String(msg.reasoning || msg.reasoning_content || (idx > 0 ? msg.content.slice(0, idx) : '') || '').trim(),
      latency_s: +((performance.now() - t0) / 1000).toFixed(2), model: data.model || K2_MODEL, response_id: data.id || '',
    };
  }
  throw new Error('K2 replies were truncated');
}
