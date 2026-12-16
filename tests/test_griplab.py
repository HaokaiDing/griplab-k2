"""GripLab test-suite: real MuJoCo WASM episodes on both robots (I2RT YAM 6-DoF, Franka Panda 7-DoF),
recorded K2 runs, K2 contract, page, server, zip."""
from __future__ import annotations

import base64
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import griplab_k2 as k2  # noqa: E402
import server  # noqa: E402
from secret_scan import scan_text  # noqa: E402

DATA = json.loads((ROOT / "data" / "griplab_runs.json").read_text())
INDEX = (ROOT / "index.html").read_text()
ZIP = ROOT / "dist" / "griplab-showcase.zip"
BANNED = tuple(base64.b64decode(b).decode() for b in ('cHJlc3RlZXI=', 'dW1pLXRyYW5zZmVy', 'dW1pX3RyYW5zZmVy', 'Y3Jvc3MtZ3JpcHBlcg=='))  # confidential names, encoded
ROBOTS = ("yam", "panda")
robot_of = lambda c: c.get("robot", "yam")  # noqa: E731
WEB_FILES = [ROOT / "index.html", *sorted((ROOT / "app").glob("*.mjs")), *sorted((ROOT / "sim").glob("*.mjs"))]


class MuJoCoEpisodes(unittest.TestCase):
    """Re-run every recorded episode in real MuJoCo WASM (node sim/cli.mjs) and compare with the data."""

    @classmethod
    def setUpClass(cls):
        jobs = []
        for c in DATA["cases"]:
            jobs.append({"case_id": c["id"], "params": c["naive_params"]})
            jobs.append({"case_id": c["id"], "params": c["k2"]["repaired_params"]})
        cls.res = k2.run_mujoco(jobs)

    def test_every_naive_transfer_fails_and_every_k2_repair_holds(self):
        for i, c in enumerate(DATA["cases"]):
            naive, rep = self.res[2 * i], self.res[2 * i + 1]
            self.assertFalse(naive["success"], c["id"])
            self.assertIn(naive["failure"], k2.FAILURE_CODES)
            self.assertTrue(rep["success"], f"{c['id']}: {rep['failure']} {rep['detail']}")
            t = rep["telemetry"]
            self.assertGreater(t["object_rise_m"], 0.12)
            self.assertLess(t["max_tilt_during_lift_deg"], 15)
            self.assertLessEqual(t["max_finger_contact_force_n"], c["object"]["max_safe_force_n"])

    def test_three_distinct_failure_modes_on_each_robot(self):
        for robot in ROBOTS:
            modes = [self.res[2 * i]["failure"] for i, c in enumerate(DATA["cases"]) if robot_of(c) == robot]
            self.assertEqual(len(modes), 3, robot)
            self.assertEqual(set(modes), {"TIP_TUMBLE", "APPROACH_KNOCKOVER", "FORCE_LIMIT_EXCEEDED"}, robot)

    def test_six_naive_fail_six_k2_hold_across_two_robots(self):
        naive = [self.res[2 * i]["success"] for i in range(len(DATA["cases"]))]
        k2r = [self.res[2 * i + 1]["success"] for i in range(len(DATA["cases"]))]
        self.assertEqual((len(naive), sum(naive), sum(k2r)), (6, 0, 6))
        self.assertEqual({robot_of(c) for c in DATA["cases"]}, set(ROBOTS))
        self.assertEqual({self.res[2 * i]["robot"] for i, c in enumerate(DATA["cases"]) if robot_of(c) == "panda"}, {"panda"})

    def test_deterministic_and_identical_to_recorded_runs(self):
        for i, c in enumerate(DATA["cases"]):
            for got, rec in ((self.res[2 * i], c["before"]), (self.res[2 * i + 1], c["after"])):
                self.assertEqual(got["failure"], rec["failure"], c["id"])
                self.assertEqual(got["t_end"], rec["t_end"], c["id"])
                self.assertEqual(got["telemetry"], rec["telemetry"], c["id"])

    def test_naive_failure_is_physical_not_scripted(self):
        # The beaker's naive squeeze keeps rising past the limit if execution continues.
        for cid in ("beaker", "panda_beaker"):
            bk = next(c for c in DATA["cases"] if c["id"] == cid)
            cont = bk["before"]["after_failure_if_execution_continued"]
            self.assertGreater(cont["peak_finger_contact_force_n"], bk["object"]["max_safe_force_n"] * 1.3, cid)

    def test_k2_repairs_hold_with_margin(self):
        for i, c in enumerate(DATA["cases"]):
            t = self.res[2 * i + 1]["telemetry"]
            self.assertLess(t["max_tilt_during_lift_deg"], 5, c["id"])
            self.assertLess(t["slip_through_pads_m"], 0.005, c["id"])
            self.assertLess(t["max_finger_contact_force_n"], 0.8 * c["object"]["max_safe_force_n"], c["id"])


def run_cli(args, payload, timeout=300):
    out = subprocess.run([k2.node_bin(), "sim/cli.mjs", *args], cwd=ROOT, input=json.dumps(payload),
                         capture_output=True, text=True, check=True, timeout=timeout)
    return json.loads(out.stdout)


class PlaygroundLifecycle(unittest.TestCase):
    """The playground switches objects and rebuilds models constantly; the WASM heap must stay flat."""

    @classmethod
    def setUpClass(cls):
        cls.res = run_cli(["--lifecycle"], {"episodes": 30, "robot_switches": 30})

    def test_heap_stays_flat_across_many_episodes(self):
        # Regression: every read of mjData.contact copied the contact vector onto the WASM heap and never
        # freed it (~170 MB per episode); the 2 GB heap aborted after ~12 runs and froze the page.
        heap = self.res["heap_mb"]
        self.assertEqual(len(heap), 30)
        self.assertLessEqual(heap[-1] - heap[0], 16, heap)
        self.assertLess(heap[-1], 512, heap)

    def test_object_switching_builds_the_selected_object(self):
        for s in self.res["switches"]:
            self.assertAlmostEqual(s["model_mass_kg"], s["mass_kg"], places=4, msg=s["id"])
            self.assertAlmostEqual(s["model_friction"], s["friction_mu"], places=4, msg=s["id"])
        self.assertEqual([s["id"] for s in self.res["switches"]],
                         ["tool", "bottle", "beaker", "panda_tool", "beaker", "panda_beaker", "panda_bottle", "bottle"])
        self.assertEqual({s["robot"]: s["nu"] for s in self.res["switches"]}, {"yam": 7, "panda": 8})

    def test_rapid_yam_panda_switching_keeps_the_heap_flat(self):
        heap = self.res["robot_switch_heap_mb"]
        self.assertEqual(len(heap), 30)
        self.assertEqual(self.res["robot_switches"][:2], ["yam:7", "panda:8"])
        self.assertLessEqual(max(heap) - heap[0], 16, heap)
        self.assertLess(max(heap), 512, heap)

    def test_dispose_is_idempotent_and_async_run_cancels(self):
        self.assertTrue(self.res["double_dispose_ok"])
        self.assertIsNone(self.res["cancelled"])
        self.assertTrue(self.res["async_equals_sync"])
        self.assertTrue(self.res["panda_async_equals_sync"])


class OfflineRepair(unittest.TestCase):
    """Custom-parameter repair without K2 (static hosting): planned from the physics, verified in MuJoCo."""

    FEASIBLE = [
        ("tool", {"mass_kg": 1.0, "friction_mu": 0.45}),
        ("tool", {"mass_kg": 0.8, "friction_mu": 0.35, "com_offset_x_m": -0.03}),
        ("bottle", {"mass_kg": 0.85, "friction_mu": 0.4, "com_offset_x_m": 0.01}),
        ("bottle", {"mass_kg": 0.3, "friction_mu": 0.15}),
        ("beaker", {"mass_kg": 0.45, "max_safe_force_n": 9}),
        ("beaker", {"mass_kg": 0.2, "friction_mu": 0.3, "max_safe_force_n": 6}),
    ]
    IMPOSSIBLE = [
        ("bottle", {"mass_kg": 1.2, "friction_mu": 0.10, "max_safe_force_n": 5}, "fragile"),
        ("tool", {"mass_kg": 1.0, "friction_mu": 0.25}, "gripper"),
        ("bottle", {"mass_kg": 0.85, "friction_mu": 0.22, "com_offset_x_m": 0.025}, "topples"),
    ]

    PANDA_FEASIBLE = [
        ("panda_tool", {"mass_kg": 1.0, "friction_mu": 0.25}),        # beyond the YAM's 38 N, inside the Panda's 70 N
        ("panda_tool", {"mass_kg": 0.8, "friction_mu": 0.35, "com_offset_x_m": -0.03}),
        ("panda_bottle", {"mass_kg": 1.2, "friction_mu": 0.2}),
        ("panda_bottle", {"mass_kg": 0.3, "friction_mu": 0.15}),
        ("panda_beaker", {"mass_kg": 0.45, "max_safe_force_n": 9}),
        ("panda_beaker", {"mass_kg": 0.2, "friction_mu": 0.3, "max_safe_force_n": 6}),
    ]
    PANDA_IMPOSSIBLE = [
        ("panda_bottle", {"mass_kg": 1.2, "friction_mu": 0.10, "max_safe_force_n": 5}, "fragile"),
        ("panda_tool", {"mass_kg": 1.5, "friction_mu": 0.12}, "gripper"),
        ("panda_bottle", {"mass_kg": 0.85, "friction_mu": 0.22, "com_offset_x_m": 0.025}, "topples"),
    ]

    @classmethod
    def setUpClass(cls):
        cls.all_feasible = cls.FEASIBLE + cls.PANDA_FEASIBLE
        cls.all_impossible = cls.IMPOSSIBLE + cls.PANDA_IMPOSSIBLE
        jobs = [{"case_id": c, "object": o, "mode": "repair_offline"} for c, o in cls.all_feasible]
        jobs += [{"case_id": c, "object": o, "mode": "repair_offline"} for c, o, _ in cls.all_impossible]
        cls.res = run_cli([], {"jobs": jobs})["results"]

    def test_custom_objects_are_repaired_in_mujoco(self):
        for (cid, obj), r in zip(self.all_feasible, self.res):
            self.assertFalse(r["before"]["success"], (cid, obj))
            self.assertTrue(r["plan"]["feasible"], (cid, obj))
            self.assertTrue(r["after"]["success"], f"{cid} {obj}: {r['after']['failure']} {r['after']['detail']}")
            lim = obj.get("max_safe_force_n", next(c for c in DATA["cases"] if c["id"] == cid)["object"]["max_safe_force_n"])
            self.assertLessEqual(r["after"]["telemetry"]["max_finger_contact_force_n"], lim)
            self.assertLessEqual(r["runs"], 4)

    def test_repair_respects_bounds_and_the_slip_crush_window(self):
        for (cid, obj), r in zip(self.all_feasible, self.res):
            case = next(c for c in DATA["cases"] if c["id"] == cid)
            base = case["object"]
            bounds = k2.param_bounds({**base, **obj}, robot_of(case))
            for key, (lo, hi) in bounds.items():
                self.assertTrue(lo <= r["params"][key] <= hi, (cid, key, r["params"][key]))
            self.assertGreaterEqual(r["params"]["grip_force_n"], r["plan"]["minForce"] - 1e-6)
            self.assertLessEqual(r["params"]["grip_force_n"], r["plan"]["maxForce"] + 1e-6)
            self.assertGreater(r["params"]["pregrasp_opening_m"], 2 * base["half_width_m"])

    def test_impossible_objects_are_reported_not_hidden(self):
        for (cid, obj, reason), r in zip(self.all_impossible, self.res[len(self.all_feasible):]):
            self.assertFalse(r["plan"]["feasible"], (cid, obj))
            self.assertEqual(r["plan"]["reason"], reason, (cid, obj))
            self.assertFalse(r["after"]["success"], (cid, obj))
            self.assertEqual(r["runs"], 1)

    def test_each_robot_uses_its_own_force_envelope(self):
        caps = {cid: r["plan"]["maxForce"] for (cid, _), r in zip(self.all_feasible, self.res)}
        self.assertLessEqual(max(v for c, v in caps.items() if not c.startswith("panda_")), 38)
        self.assertGreater(max(v for c, v in caps.items() if c.startswith("panda_")), 38)
        self.assertLessEqual(max(caps.values()), 70)


class BrowserK2Request(unittest.TestCase):
    def test_browser_builds_the_same_k2_request_as_python(self):
        for cid in ("beaker", "panda_beaker"):
            self._check(next(x for x in DATA["cases"] if x["id"] == cid))

    def _check(self, c):
        robot = robot_of(c)
        case = {"title": c["title"], "robot": robot, "object": c["object"], "naive_params": c["naive_params"],
                "param_bounds": k2.param_bounds(c["object"], robot)}
        failed = {k: v for k, v in c["before"].items() if k != "trace"}
        prev = [{"repaired_params": c["naive_params"], "mujoco_failure": "SLIP_DROP", "detail": "d", "telemetry": {"tilt_deg": 1.0}}]
        for previous in (None, prev):
            js = run_cli(["--k2-messages"], {"case": case, "failed": failed, "previous": previous})
            py = k2.build_request_body(k2.build_repair_messages(case, failed, previous))
            self.assertEqual(js["messages"][0], py["messages"][0])
            self.assertEqual(json.loads(js["messages"][1]["content"]), json.loads(py["messages"][1]["content"]))
            self.assertEqual({k: v for k, v in js.items() if k != "messages"}, {k: v for k, v in py.items() if k != "messages"})
            payload = json.loads(py["messages"][1]["content"])
            self.assertEqual(payload["robot"]["gripper_max_force_n"], 70.0 if robot == "panda" else 38.0)
            self.assertIn("Franka" if robot == "panda" else "I2RT YAM", py["messages"][0]["content"])


class RecordedK2Runs(unittest.TestCase):
    def test_schema_and_provider(self):
        self.assertEqual(DATA["schema"], "griplab.runs.v2")
        p = DATA["provider"]
        self.assertEqual(p["model"], "IFM/K2-Horizon-375B-A23B")
        self.assertEqual(p["endpoint"], "https://api.ifm.ai/v1/chat/completions")
        self.assertEqual(p["request"]["max_tokens"], 8000)
        self.assertEqual(p["request"]["response_format"], {"type": "json_object"})
        self.assertEqual(p["request"]["chat_template_kwargs"], {"reasoning_effort": "medium"})
        self.assertIn("MuJoCo", DATA["physics"]["engine"])

    def test_every_case_repaired_by_a_complete_k2_reply(self):
        self.assertEqual(len(DATA["cases"]), 6)
        for c in DATA["cases"]:
            k = c["k2"]
            self.assertIsNotNone(k, c["id"])
            self.assertEqual(k["finish_reason"], "stop")
            self.assertTrue(k["response_id"])
            self.assertGreater(k["usage"]["total_tokens"], 0)
            self.assertTrue(k["diagnosis"])
            self.assertTrue(c["after"]["success"])
            self.assertEqual(c["attempts_used"], len(c["attempts"]))
            for a in c["attempts"]:  # rejected attempts are kept, never silently dropped
                self.assertTrue("after" in a or "error" in a)
        s = DATA["summary"]
        self.assertEqual((s["cases"], s["naive_failed"], s["repaired"]), (6, 6, 6))
        for r in ROBOTS:
            self.assertEqual(s["robots"][r], {"cases": 3, "naive_failed": 3, "repaired": 3}, r)

    def test_k2_prompt_logic_is_shared_across_robots(self):
        # The YAM prompt is byte-identical to the one the recorded YAM runs used; the Panda prompt differs only in the arm.
        p = DATA["provider"]
        self.assertEqual(p["system_prompt"], k2.SYSTEM_PROMPT)
        self.assertEqual(p["system_prompts"]["yam"], k2.SYSTEM_PROMPT)
        self.assertEqual(p["system_prompts"]["panda"].replace(k2.ARM_PHRASE["panda"], k2.ARM_PHRASE["yam"]), k2.SYSTEM_PROMPT)

    def test_no_secrets_or_banned_terms_in_data(self):
        text = json.dumps(DATA)
        self.assertEqual(scan_text(text), [])
        for b in BANNED:
            self.assertNotIn(b, text.lower())


class K2Contract(unittest.TestCase):
    def test_request_body(self):
        b = k2.build_request_body([{"role": "user", "content": "x"}])
        self.assertEqual(b["model"], "IFM/K2-Horizon-375B-A23B")
        self.assertEqual(b["max_tokens"], 8000)
        self.assertEqual(b["response_format"], {"type": "json_object"})
        self.assertEqual(b["chat_template_kwargs"], {"reasoning_effort": "medium"})

    def test_messages_carry_mujoco_telemetry(self):
        c = DATA["cases"][0]
        case = {k: c[k] for k in ("title", "object", "naive_params", "param_bounds")}
        payload = json.loads(k2.build_repair_messages(case, c["before"])[1]["content"])
        self.assertEqual(payload["mujoco_failure"]["code"], c["before"]["failure"])
        self.assertIn("telemetry_at_failure", payload["mujoco_failure"])
        self.assertNotIn("trace", payload["mujoco_failure"])

    def test_param_bounds_match_the_js_simulator(self):
        desc = k2.describe()
        for c in desc["cases"]:
            self.assertEqual(k2.param_bounds(c["object"], robot_of(c)), c["param_bounds"], c["id"])
        self.assertEqual(desc["robots"]["panda"]["dof"], 7)
        self.assertEqual(desc["robots"]["yam"]["dof"], 6)
        self.assertEqual((desc["robots"]["panda"]["grip_force_max_n"], desc["robots"]["panda"]["opening_max_m"]), (70, 0.08))
        self.assertEqual(tuple(desc["param_keys"]), k2.PARAM_KEYS)

    def test_parse_and_clamp(self):
        raw = ('thinking... {"diagnosis":"d","repaired_params":{"grasp_offset_x_m":0.5,"grasp_height_m":0.03,'
               '"grip_force_n":10,"lift_accel_mps2":1,"pregrasp_opening_m":0.06}}')
        parsed = k2.parse_k2_content(raw)
        params, clamped = k2.coerce_params(parsed["repaired_params"], {"grasp_offset_x_m": [-0.08, 0.08]})
        self.assertEqual(params["grasp_offset_x_m"], 0.08)
        self.assertEqual(clamped, ["grasp_offset_x_m"])
        self.assertEqual(k2.split_reasoning(raw, "")[1], "content_prefix")
        with self.assertRaises(ValueError):
            k2.coerce_params({"grasp_offset_x_m": 0})


class Page(unittest.TestCase):
    def test_seven_sections_and_module_entry(self):
        for sid in ('class="hero"', 'id="highlights"', 'id="compare"', 'id="loop"', 'id="playground"', 'id="side"', 'id="faq"'):
            self.assertIn(sid, INDEX)
        self.assertIn('<script type="module" src="app/main.mjs">', INDEX)
        self.assertIn('"three":"./vendor/three/three.module.js"', INDEX)
        for sid in ('id="hero-robot"', 'id="cmp-robot"', 'id="pg-robot"'):
            self.assertIn(sid, INDEX)

    def test_no_cdn_and_no_banned_terms(self):
        for f in WEB_FILES:
            text = f.read_text()
            for bad in ("https://cdn", "unpkg.com", "jsdelivr", "googleapis", '<script src="http', "from 'http", 'from "http'):
                self.assertNotIn(bad, text, f.name)
            self.assertEqual(scan_text(text), [], f.name)
            for b in BANNED:
                self.assertNotIn(b, text.lower(), f.name)

    def test_vendored_runtime_present(self):
        for p in ("vendor/mujoco/mujoco_wasm.js", "vendor/three/three.module.js", "vendor/three/three.core.js",
                  "vendor/three/addons/OrbitControls.js", "assets/yam/yam_griplab.xml", "assets/yam/LICENSE"):
            self.assertTrue((ROOT / p).is_file(), p)
        self.assertEqual(len(list((ROOT / "assets/yam/assets").glob("*.stl"))), 18)
        for p in ("assets/panda/panda_griplab.xml", "assets/panda/LICENSE", "assets/panda/NOTICE.md"):
            self.assertTrue((ROOT / p).is_file(), p)
        xml = (ROOT / "assets/panda/panda_griplab.xml").read_text()
        meshes = set(__import__("re").findall(r'file="([^"]+)"', xml))
        self.assertEqual(meshes, {p.name for p in (ROOT / "assets/panda/assets").iterdir()})   # no unused meshes shipped
        self.assertFalse(list((ROOT / "assets/panda").rglob("*.png")))


class Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = server.make_server("127.0.0.1", 0, key="test-key-not-real")
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def get(self, path):
        r = urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}")
        r.body = r.read()
        return r

    def post(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req)

    def test_static_files_and_mime_types(self):
        self.assertEqual(self.get("/").headers["Content-Type"], "text/html; charset=utf-8")
        self.assertEqual(self.get("/app/main.mjs").headers["Content-Type"], "application/javascript")
        self.assertEqual(self.get("/vendor/mujoco/mujoco_wasm.js").headers["Content-Type"], "application/javascript")
        self.assertEqual(self.get("/data/griplab_runs.json").headers["Content-Type"], "application/json")
        self.assertEqual(server.MIME[".wasm"], "application/wasm")
        for bad in ("/server.py", "/../server.py", "/vendor/../server.py", "/.git/config", "/scripts/secret_scan.py"):
            with self.assertRaises(urllib.error.HTTPError) as e:
                self.get(bad)
            self.assertEqual(e.exception.code, 404, bad)

    def test_health(self):
        j = json.loads(self.get("/api/health").body)
        self.assertTrue(j["ok"] and j["k2_key_available"])
        self.assertNotIn("test-key", json.dumps(j))

    def _body(self):
        c = next(x for x in DATA["cases"] if x["id"] == "beaker")
        failed = {k: v for k, v in c["before"].items() if k != "trace"}
        return {"title": c["title"], "object": c["object"], "naive_params": c["naive_params"], "failed": failed}

    def test_repair_proxies_k2_with_mujoco_telemetry(self):
        seen = {}

        def fake_call(key, messages):
            seen["key"], seen["payload"] = key, json.loads(messages[1]["content"])
            content = json.dumps({"diagnosis": "squeeze too hard", "changes_summary": ["grip 35 -> 12 N"],
                                  "repaired_params": {"grasp_offset_x_m": 0, "grasp_height_m": 0.055, "grip_force_n": 12,
                                                      "lift_accel_mps2": 1, "pregrasp_opening_m": 0.072}})
            return {"data": {"id": "r1", "model": k2.K2_MODEL, "usage": {"total_tokens": 10}}, "content": content,
                    "reasoning": "", "reasoning_source": "none", "latency_s": 0.1, "finish_reason": "stop"}

        orig = server.call_k2
        server.call_k2 = fake_call
        try:
            j = json.load(self.post("/api/repair", self._body()))
        finally:
            server.call_k2 = orig
        self.assertTrue(j["ok"])
        self.assertEqual(j["k2"]["repaired_params"]["grip_force_n"], 12)
        self.assertEqual(seen["key"], "test-key-not-real")
        self.assertEqual(seen["payload"]["mujoco_failure"]["code"], "FORCE_LIMIT_EXCEEDED")
        self.assertEqual(seen["payload"]["parameter_bounds"], k2.param_bounds(self._body()["object"]))

    def test_truncated_replies_are_rejected(self):
        orig = server.call_k2
        server.call_k2 = lambda key, m: {"data": {}, "content": "{", "reasoning": "", "reasoning_source": "none",
                                         "latency_s": 0.1, "finish_reason": "length"}
        try:
            with self.assertRaises(urllib.error.HTTPError) as e:
                self.post("/api/repair", self._body())
            self.assertEqual(e.exception.code, 422)
        finally:
            server.call_k2 = orig

    def test_repair_for_the_panda_uses_its_robot_contract(self):
        seen = {}

        def fake_call(key, messages):
            seen["system"], seen["payload"] = messages[0]["content"], json.loads(messages[1]["content"])
            content = json.dumps({"diagnosis": "d", "changes_summary": [],
                                  "repaired_params": {"grasp_offset_x_m": 0, "grasp_height_m": 0.08, "grip_force_n": 65,
                                                      "lift_accel_mps2": 1, "pregrasp_opening_m": 0.078}})
            return {"data": {"id": "r2", "usage": {}}, "content": content, "reasoning": "", "reasoning_source": "none",
                    "latency_s": 0.1, "finish_reason": "stop"}

        orig = server.call_k2
        server.call_k2 = fake_call
        try:
            j = json.load(self.post("/api/repair", {**self._body(), "robot": "panda"}))
        finally:
            server.call_k2 = orig
        self.assertEqual(j["k2"]["repaired_params"]["grip_force_n"], 65)   # inside the Panda's 70 N, outside the YAM's 38 N
        self.assertEqual(j["k2"]["clamped_params"], [])
        self.assertIn("Franka Emika Panda", seen["system"])
        self.assertEqual(seen["payload"]["parameter_bounds"]["grip_force_n"], [2, 70])

    def test_bad_input_is_400(self):
        body = self._body()
        body["failed"]["failure"] = "MADE_UP"
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.post("/api/repair", body)
        self.assertEqual(e.exception.code, 400)
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.post("/api/repair", {**self._body(), "robot": "robonaut"})
        self.assertEqual(e.exception.code, 400)


class Zip(unittest.TestCase):
    def test_zip_is_complete_small_and_clean(self):
        self.assertTrue(ZIP.exists(), "run scripts/build_zip.py")
        self.assertLess(ZIP.stat().st_size, 18 * 1024 * 1024)
        with tempfile.TemporaryDirectory() as td, zipfile.ZipFile(ZIP) as z:
            self.assertIsNone(z.testzip())
            names = set(z.namelist())
            for f in ("index.html", "app/main.mjs", "app/viewer.mjs", "sim/griplab_sim.mjs", "sim/cli.mjs",
                      "vendor/mujoco/mujoco_wasm.js", "vendor/three/three.module.js", "assets/yam/yam_griplab.xml",
                      "assets/panda/panda_griplab.xml", "assets/panda/LICENSE", "assets/panda/NOTICE.md", "scripts/make_panda_griplab.py",
                      "data/griplab_runs.json", "server.py", "griplab_k2.py", "README.md", "SUBMISSION.md"):
                self.assertIn(f"griplab-showcase/{f}", names)
            z.extractall(td)
            base = pathlib.Path(td) / "griplab-showcase"
            self.assertEqual((base / "index.html").read_text(), INDEX)
            for p in base.rglob("*"):
                if p.is_file() and p.suffix in (".html", ".mjs", ".py", ".md", ".json", ".xml"):
                    self.assertEqual(scan_text(p.read_text()), [], p.name)
            # the unzipped project serves itself and runs MuJoCo headless
            code = "import server;print(server.static_path('/vendor/mujoco/mujoco_wasm.js') is not None)"
            out = subprocess.run([sys.executable, "-c", code], cwd=base, capture_output=True, text=True, check=True,
                                 env={k: v for k, v in os.environ.items() if k != "K2_API_KEY"})
            self.assertEqual(out.stdout.strip(), "True")
            run = subprocess.run([k2.node_bin(), "sim/cli.mjs"], cwd=base, input='{"jobs":[{"case_id":"beaker"}]}',
                                 capture_output=True, text=True, check=True, timeout=120)
            self.assertEqual(json.loads(run.stdout)["results"][0]["failure"], "FORCE_LIMIT_EXCEEDED")
            run = subprocess.run([k2.node_bin(), "sim/cli.mjs"], cwd=base, input='{"jobs":[{"case_id":"panda_bottle"}]}',
                                 capture_output=True, text=True, check=True, timeout=120)
            self.assertEqual(json.loads(run.stdout)["results"][0]["failure"], "APPROACH_KNOCKOVER")


if __name__ == "__main__":
    unittest.main()
