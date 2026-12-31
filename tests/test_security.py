import json, os, re, sys, unittest
from pathlib import Path
from unittest import mock
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parents[1] / "ml_pipeline")]
from client import TestClient
import agent, security, storage as S
from api import app

AT, PW = "2026-03-14T22:00", "a-long-password-1"

class SecurityTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(lambda: S.db().executescript("delete from users; delete from sessions; delete from audit; delete from acks;"))

    def signed(self, name, role):
        security.add_user(name, role, PW)
        c = TestClient(app)
        self.assertEqual(c.post("/auth/login", json={"name": name, "password": PW}).status_code, 200)
        return c

    def test_open_only_to_this_device_without_users(self):
        self.assertEqual(TestClient(app).get("/status").status_code, 200)
        for c in (TestClient(app, host="10.0.0.5"), TestClient(app, base_url="http://evil.example")):
            self.assertEqual(c.get("/status").status_code, 401)
        self.assertEqual(TestClient(app).get("/status", headers={"x-forwarded-for": "8.8.8.8"}).status_code, 401)

    def test_login_required_after_first_user(self):
        security.add_user("sara", "viewer", PW)
        c = TestClient(app)
        for path in ("/status", "/map/state?at=" + AT, "/models", "/audit", "/home.js", "/monitor.json"):
            self.assertEqual(c.get(path).status_code, 401, path)
        r = c.get("/index.html")
        self.assertEqual((r.status_code, r.headers["location"]), (303, "/login.html"))
        self.assertEqual(c.get("/login.html").status_code, 200)

    def test_roles(self):
        v, o, a = (self.signed(n, r) for n, r in (("vera", "viewer"), ("omar", "operator"), ("adam", "admin")))
        body = {"at": AT, "zone_id": "V-MT", "action": "seen"}
        self.assertEqual([c.post("/alerts/ack", json=body).status_code for c in (v, o, a)], [403, 200, 200])
        self.assertEqual([c.get("/audit").status_code for c in (v, o, a)], [403, 403, 200])
        self.assertEqual(v.post("/agent/ask", json={"question": "ما الحالة؟"}).status_code, 403)
        self.assertEqual([x["user"] for x in o.get("/alerts/acks", params={"at": AT}).json()], ["omar", "adam"])

    def test_logout_and_cookie_flags(self):
        security.add_user("sara", "viewer", PW)
        c = TestClient(app)
        r = c.post("/auth/login", json={"name": "sara", "password": PW})
        self.assertIn("HttpOnly", r.headers["set-cookie"]); self.assertIn("SameSite=strict", r.headers["set-cookie"])
        token = c.cookies[security.COOKIE]
        self.assertNotIn(token, json.dumps(S.rows("select token from sessions")))
        c.post("/auth/logout", json={})
        self.assertEqual(TestClient(app).get("/status", headers={"cookie": f"{security.COOKIE}={token}"}).status_code, 401)

    def test_lock_after_failures(self):
        security.add_user("sara", "viewer", PW)
        c = TestClient(app)
        codes = [c.post("/auth/login", json={"name": "sara", "password": "wrong"}).status_code for _ in range(5)]
        self.assertEqual(codes, [401] * 5)
        self.assertEqual(c.post("/auth/login", json={"name": "sara", "password": PW}).status_code, 429)

    def test_password_rules_and_hash(self):
        with self.assertRaises(ValueError):
            security.add_user("sara", "viewer", "short")
        security.add_user("sara", "viewer", PW)
        self.assertNotIn(PW.encode(), S.db().execute("select hash from users").fetchone()[0])

    def test_agent_limits(self):
        with mock.patch.dict(os.environ, {"BEENA_LLM_API_KEY": "x"}), mock.patch.object(agent, "ask", return_value={"answer": "ok"}):
            c = TestClient(app)
            self.assertEqual([c.post("/agent/ask", json={"question": "سؤال"}).status_code for _ in range(6)], [200] * 5 + [429])
            with mock.patch.object(security, "ASK_PER_DAY", 5):
                self.assertEqual(TestClient(app).post("/agent/ask", json={"question": "سؤال"}).status_code, 429)

    def test_bad_requests(self):
        c = TestClient(app)
        for args in ({"at": AT, "demand_change_pct": 1e9}, {"at": AT, "staff_change_pct": -500}, {"at": AT, "demand_change_pct": "abc"},
                     {"at": AT, "demand_change_pct": True}, {"at": ["x"]}, {}):
            self.assertEqual(c.post("/tools/compare_scenarios", json=args).status_code, 422, args)
        self.assertEqual(c.post("/tools/compare_scenarios", content=b'{"at": NaN}', headers={"content-type": "application/json"}).status_code, 422)
        self.assertEqual(c.post("/agent/ask", json={"question": "س" * 9000}).status_code, 413)
        self.assertEqual(c.post("/alerts/ack", json={"at": AT, "zone_id": "V-MT", "action": "seen"}, headers={"origin": "http://evil.example"}).status_code, 403)
        for path in ("/docs", "/openapi.json", "/redoc", "/build.py", "/template.html", "/.env", "/%2e%2e/.env", "/../var/beena.db"):
            self.assertEqual(c.get(path).status_code, 404, path)

    def test_headers(self):
        r = TestClient(app).get("/index.html")
        policy = r.headers["content-security-policy"]
        self.assertNotIn("unsafe-inline", policy.split("script-src")[1].split(";")[0])
        self.assertIn("sha256-", policy)
        self.assertEqual(r.headers["x-content-type-options"], "nosniff")

class SnapshotTests(unittest.TestCase):
    def test_computed_once(self):
        import api
        c = TestClient(app)
        S.db().execute("delete from snapshots")
        with mock.patch.object(api, "build_state", wraps=api.build_state) as build:
            a, b = (c.get("/map/state", params={"at": AT}).json() for _ in range(2))
        self.assertEqual((build.call_count, a), (1, b))

if __name__ == "__main__":
    unittest.main()
