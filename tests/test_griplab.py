"""GripLab test-suite: real MuJoCo WASM episodes, recorded K2 runs, K2 contract, page, server, zip."""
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
BANNED = tuple(base64.b64decode(b).decode() for b in ('cHJlc3RlZXI=', 'dW1pLXRyYW5zZmVy', 'dW1pX3RyYW5zZmVy'))  # confidential names, encoded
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

    def test_three_distinct_failure_modes(self):
        modes = {self.res[2 * i]["failure"] for i in range(len(DATA["cases"]))}
        self.assertEqual(modes, {"TIP_TUMBLE", "APPROACH_KNOCKOVER", "FORCE_LIMIT_EXCEEDED"})

    def test_deterministic_and_identical_to_recorded_runs(self):
        for i, c in enumerate(DATA["cases"]):
            for got, rec in ((self.res[2 * i], c["before"]), (self.res[2 * i + 1], c["after"])):
                self.assertEqual(got["failure"], rec["failure"], c["id"])
                self.assertEqual(got["t_end"], rec["t_end"], c["id"])
                self.assertEqual(got["telemetry"], rec["telemetry"], c["id"])

    def test_naive_failure_is_physical_not_scripted(self):
        # The beaker's naive squeeze keeps rising past the limit if execution continues.
        bk = next(c for c in DATA["cases"] if c["id"] == "beaker")
        cont = bk["before"]["after_failure_if_execution_continued"]
        self.assertGreater(cont["peak_finger_contact_force_n"], bk["object"]["max_safe_force_n"] * 1.3)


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
        self.assertEqual(len(DATA["cases"]), 3)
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
        self.assertEqual((s["naive_failed"], s["repaired"]), (3, 3))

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
            self.assertEqual(k2.param_bounds(c["object"]), c["param_bounds"], c["id"])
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

    def test_bad_input_is_400(self):
        body = self._body()
        body["failed"]["failure"] = "MADE_UP"
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.post("/api/repair", body)
        self.assertEqual(e.exception.code, 400)


class Zip(unittest.TestCase):
    def test_zip_is_complete_small_and_clean(self):
        self.assertTrue(ZIP.exists(), "run scripts/build_zip.py")
        self.assertLess(ZIP.stat().st_size, 15 * 1024 * 1024)
        with tempfile.TemporaryDirectory() as td, zipfile.ZipFile(ZIP) as z:
            self.assertIsNone(z.testzip())
            names = set(z.namelist())
            for f in ("index.html", "app/main.mjs", "app/viewer.mjs", "sim/griplab_sim.mjs", "sim/cli.mjs",
                      "vendor/mujoco/mujoco_wasm.js", "vendor/three/three.module.js", "assets/yam/yam_griplab.xml",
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


if __name__ == "__main__":
    unittest.main()
