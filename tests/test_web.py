"""اختبارات الواجهة في متصفح حقيقي. تُتخطى إن لم يكن playwright مثبتاً."""
import os, socket, subprocess, sys, tempfile, time, unittest, urllib.request
from pathlib import Path
try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ml_pipeline")]
AR = {"low": "منخفض", "medium": "متوسط", "high": "عالٍ", "critical": "حرج"}
PW = "a-long-password-1"

@unittest.skipUnless(sync_playwright, "playwright غير مثبت")
class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0)); cls.port = s.getsockname()[1]
        cls.url, cls.dbfile = f"http://127.0.0.1:{cls.port}", str(Path(tempfile.mkdtemp()) / "web.db")
        cls.env = {**os.environ, "BEENA_DB": cls.dbfile, "BEENA_LLM_API_KEY": ""}
        cls.server = subprocess.Popen([sys.executable, "-m", "uvicorn", "api:app", "--app-dir", "ml_pipeline", "--port", str(cls.port)],
                                      cwd=ROOT, env=cls.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(60):
            try:
                urllib.request.urlopen(cls.url + "/map/state?at=2026-03-14T22:00", timeout=30); break
            except OSError:
                time.sleep(.5)
        cls.pw = sync_playwright().start(); cls.browser = cls.pw.chromium.launch()

    @classmethod
    def tearDownClass(cls):
        cls.browser.close(); cls.pw.stop(); cls.server.terminate(); cls.server.wait()

    def page(self, width=1366, **kw):
        ctx = self.browser.new_context(viewport={"width": width, "height": 850}, **kw)
        self.addCleanup(ctx.close)
        ctx.route("**/*", lambda r: r.continue_() if self.url in r.request.url else r.abort())
        p = ctx.new_page(); p.problems = []
        p.on("pageerror", lambda e: p.problems.append(str(e)))
        p.on("console", lambda m: p.problems.append(m.text) if "Content Security Policy" in m.text else None)
        return p

    def test_pages_load_without_errors_or_overflow(self):
        for width in (390, 1366):
            for name in ("index.html#home", "index.html#forecast", "index.html#official", "index.html#explain", "engine.html", "live.html", "login.html"):
                p = self.page(width)
                p.goto(f"{self.url}/{name}"); p.wait_for_timeout(700)
                self.assertEqual(p.problems, [], (width, name))
                self.assertLessEqual(p.evaluate("document.documentElement.scrollWidth"), width, (width, name))
                self.assertLessEqual(p.locator("#byn-bot").count(), 1)

    def test_map_shows_server_level_and_ack_is_saved(self):
        p = self.page()
        p.goto(self.url + "/index.html#monitor")
        p.wait_for_selector(".cc-link[data-mode=live]")
        zones = p.evaluate("fetch('/map/state?at=' + Monitor.frame(2, 44).at).then(r => r.json())")["zones"]
        want = {z["name"]: AR[z["level"]] for z in zones}
        got = dict(x.split("، ") for x in p.locator("#cc-twin .tw-zone").evaluate_all("e => e.map(x => x.getAttribute('aria-label'))"))
        self.assertEqual(got, want)
        p.locator("[data-ack] button", has_text="استلمت").first.click()
        p.wait_for_selector("text=تم الاستلام")
        p.reload(); p.wait_for_selector("text=تم الاستلام")

    def test_agent_answers_without_a_key(self):
        p = self.page(390)
        p.goto(self.url + "/live.html")
        p.locator("#eg button", has_text="ما حالة المطاف الآن؟").click()
        p.wait_for_selector("#ans >> text=من السعة")
        self.assertIn("دون نموذج لغوي", p.inner_text("#ans"))
        p.fill("#q", "ما عاصمة فرنسا؟"); p.click("#ask")
        p.wait_for_selector("#ans >> text=لم أفهم السؤال")
        self.assertEqual(p.problems, [])

    def test_offline_falls_back(self):
        p = self.page()
        p.route("**/map/state*", lambda r: r.abort())
        p.goto(self.url + "/index.html#monitor")
        p.wait_for_selector(".cc-link[data-mode=sim]")
        self.assertEqual(p.locator("#cc-twin .tw-zone").count(), 10)

    def test_z_login_flow(self):
        code = f"import sys; sys.path.insert(0, 'ml_pipeline'); import security; security.add_user('vera', 'viewer', '{PW}')"
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=self.env, check=True)
        p = self.page()
        p.goto(self.url + "/index.html"); self.assertIn("login.html", p.url)
        p.fill("[name=name]", "vera"); p.fill("[name=password]", "wrong"); p.click("button")
        p.wait_for_selector("text=غير صحيحة")
        p.fill("[name=password]", PW); p.click("button"); p.wait_for_selector("text=خروج (vera)")
        p.goto(self.url + "/index.html#monitor"); p.wait_for_selector(".cc-link[data-mode=live]"); p.wait_for_timeout(500)
        self.assertEqual(p.locator("[data-ack] button").count(), 0)
        p.click("text=خروج (vera)"); p.wait_for_url("**/login.html")

if __name__ == "__main__":
    unittest.main()
