"""الوكيل يُختبر بنموذج لغوي مزيف: يثبت الأدوات والحلقة، ولا يثبت فهم LLM حقيقي."""
import os, sys, unittest
from pathlib import Path
from unittest import mock
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parents[1] / "ml_pipeline")]
from client import TestClient
import agent
from api import app

AT = "2026-03-14T22:00"

def script(*steps):
    queue = list(steps)
    def model(system, messages):
        calls = queue.pop(0)
        if isinstance(calls, str):
            return {"role": "assistant", "content": calls}, calls, []
        return {"role": "assistant", "content": ""}, "", [(f"id{i}", n, a) for i, (n, a) in enumerate(calls)]
    return model

class AgentTests(unittest.TestCase):
    def test_every_tool_runs(self):
        for t in agent.TOOLS:
            need = t["input_schema"]["required"]
            args = {k: v for k, v in {"at": AT, "zone_id": "V-MT"}.items() if k in need}
            self.assertIsInstance(agent.run_tool(t["name"], args), dict, t["name"])

    def test_multi_step_loop_and_failures(self):
        r = agent.ask("س", script([("predict_crowd", {"at": AT, "zone_id": "V-MT"}), ("nope", {})],
                                  [("compare_scenarios", {"at": AT, "demand_change_pct": 20})], "انتهى 98765"))
        self.assertEqual([t["ok"] for t in r["trace"]], [True, False, True])
        self.assertEqual(r["unverified_numbers"], [98765.0])

    def test_allocation_respects_total(self):
        r = agent.optimize_resource_allocation(AT)
        self.assertEqual(sum(z["proposed"] for z in r["zones"]), sum(z["static"] for z in r["zones"]))
        self.assertTrue(all(m["travel_min"] <= 10 for m in r["moves"]))

    def test_api_and_web(self):
        c = TestClient(app)
        with mock.patch.dict(os.environ, {"BEENA_LLM_API_KEY": ""}):
            r = c.post("/agent/ask", json={"question": "ما حالة المطاف؟"}).json()
            self.assertEqual((r["mode"], r["understood"]), ("rules", True))
        self.assertEqual(c.post("/tools/predict_crowd", json={"at": "2020-01-01"}).status_code, 422)
        self.assertEqual(c.get("/live.html").status_code, 200)

class SettingsTests(unittest.TestCase):
    def test_env_file_loads_without_overriding(self):
        import tempfile, settings
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"BEENA_LLM_MODEL": "kept"}, clear=True):
            f = Path(d) / ".env"
            f.write_text('BEENA_LLM_MODEL=other\nBEENA_LLM_API_KEY="abc"\nPATH=x\n', encoding="utf-8")
            settings.load_env(f)
            self.assertEqual(dict(os.environ), {"BEENA_LLM_MODEL": "kept", "BEENA_LLM_API_KEY": "abc"})

    def test_env_file_is_not_served(self):
        self.assertEqual(TestClient(app).get("/.env").status_code, 404)

class MapTests(unittest.TestCase):
    def test_map_state_matches_engines(self):
        c = TestClient(app)
        m = c.get("/map/state", params={"at": AT}).json()
        cap = {z["zone_id"]: z for z in agent.get_zone_capacity(AT)["zones"]}
        self.assertEqual(len(m["zones"]), 10)
        self.assertTrue(all(z["occupancy"] == cap[z["id"]]["occupancy"] for z in m["zones"]))
        self.assertTrue(m["synthetic"] and m["movements"])
        self.assertEqual(c.get("/map/state", params={"at": "2031-01-01T00:00"}).status_code, 422)
        self.assertEqual(len(c.get("/agent/tools").json()), len(agent.TOOLS))

class LevelTests(unittest.TestCase):
    def test_bounds(self):
        import features as F
        for r, want in [(0, "low"), (.40, "low"), (.4001, "medium"), (.65, "medium"), (.6501, "high"),
                        (.85, "high"), (.8501, "critical"), (1.2, "critical")]:
            self.assertEqual(F.level_of(r), want, r)

    def test_map_level_matches_data(self):
        import engine
        c, raw = TestClient(app), engine.store()[0]
        for at in [AT, "2026-03-15T21:30", "2026-03-10T03:00", "2026-07-10T12:00"]:
            want = raw[raw.ts == at].set_index("zone_id").level.to_dict()
            got = {z["id"]: z["level"] for z in c.get("/map/state", params={"at": at}).json()["zones"]}
            self.assertEqual(got, want)

    def test_web_has_no_thresholds(self):
        web = Path(__file__).resolve().parents[1] / "web"
        for f in ("twin.js", "monitor.js", "home.js"):
            self.assertNotRegex((web / f).read_text(encoding="utf-8"), r"ratio\s*[<>]", f)

if __name__ == "__main__":
    unittest.main()
