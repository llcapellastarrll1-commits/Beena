"""46 سؤالاً على وضع القواعد: الأداة والوقت والمدخلات الصحيحة، ورفض ما هو خارج النطاق."""
import re, sys, unittest
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parents[1] / "ml_pipeline")]
import client, agent, rules

NOW = "2026-03-14T22:00"
CASES = [
    ("ما حالة المطاف الآن؟", "get_zone_capacity", {}, "المطاف"),
    ("كيف المسعى الحين", "get_zone_capacity", {}, "المسعى"),
    ("وين أكثر زحمة؟", "get_zone_capacity", {}, None),
    ("كم عدد الناس في المصلى؟", "get_zone_capacity", {}, "المصلى"),
    ("كم إشغال البوابة الشمالية الساعة 9 مساءً", "get_zone_capacity", {"at": "2026-03-14T21:00"}, "البوابة الشمالية"),
    ("ما حالة المطاف يوم 2026-03-15 21:30", "get_zone_capacity", {"at": "2026-03-15T21:30"}, "المطاف"),
    ("كيف كان وضع المطاف أمس الساعة ١٠ مساءً", "get_zone_capacity", {"at": "2026-03-13T22:00"}, "المطاف"),
    ("أين أعلى ازدحام بعد 30 دقيقة؟", "predict_crowd", {}, None),
    ("هل بيكون المطاف مزدحم بعد نصف ساعة؟", "predict_crowd", {}, "المطاف"),
    ("ما المستوى المتوقع في الممر الجنوبي؟", "predict_crowd", {}, "الممر الجنوبي"),
    ("توقع زحام البوابات", "predict_crowd", {}, "البوابة الشرقية"),
    ("كيف بيكون زحام المسعى بعد 3 ساعات", "forecast_occupancy", {"horizon": "3h"}, "المسعى"),
    ("كم الإشغال المتوقع في المسعى بعد ٣ ساعات؟", "forecast_occupancy", {"horizon": "3h"}, "المسعى"),
    ("كم عدد الناس المتوقع في المطاف بعد ساعة", "forecast_occupancy", {"horizon": "1h"}, "المطاف"),
    ("كم إشغال المصلى المتوقع بكرة", "forecast_occupancy", {"horizon": "24h"}, "المصلى"),
    ("كم الوافدين المتوقعين للبوابة الشمالية بعد ساعة؟", "forecast_arrivals", {"horizon": "1h"}, "البوابة الشمالية"),
    ("كم وافد للبوابات؟", "forecast_arrivals", {"horizon": "30m"}, "البوابة الجنوبية"),
    ("كيف نوزع الموظفين؟", "optimize_resource_allocation", {}, None),
    ("هل عندنا عجز موظفين في المطاف؟", "optimize_resource_allocation", {}, "المطاف"),
    ("كم موظف نحتاج في المسعى الساعة 21:30", "optimize_resource_allocation", {"at": "2026-03-14T21:30"}, "المسعى"),
    ("ماذا لو زاد الطلب 20%؟", "compare_scenarios", {"demand_change_pct": 20, "staff_change_pct": 0}, "+20%"),
    ("وش لو نقص الموظفين 15 بالمئة", "compare_scenarios", {"demand_change_pct": 0, "staff_change_pct": -15}, "−15%"),
    ("ماذا لو زاد الطلب 10% ونقص الموظفين 5%", "compare_scenarios", {"demand_change_pct": 10, "staff_change_pct": -5}, "−5%"),
    ("ماذا لو انخفض عدد المعتمرين 30%", "compare_scenarios", {"demand_change_pct": -30, "staff_change_pct": 0}, "−30%"),
    ("لماذا المطاف مزدحم؟", "explain_prediction", {"zone_id": "V-MT"}, "المطاف"),
    ("ليش المسعى حرج", "explain_prediction", {"zone_id": "V-SA"}, "المسعى"),
    ("هل توجد حركة غير معتادة؟", "detect_anomalies", {}, None),
    ("فيه شي غريب في المخارج؟", "detect_anomalies", {}, None),
    ("ما دقة النماذج؟", "inspect_model_performance", None, "بيانات حقيقية"),
    ("ابي توقع المطاف", "predict_crowd", {}, "المطاف"),
    ("أي منطقة بتكون حرجة", "predict_crowd", {}, None),
    ("إيش نسبة امتلاء المصلى", "get_zone_capacity", {}, "المصلى"),
    ("قارن المطاف والمسعى", "get_zone_capacity", {}, "المسعى"),
    ("الناس كثير بالممر الشمالي؟", "get_zone_capacity", {}, "الممر الشمالي"),
    ("هل نقدر نثق بالتوقع؟", "inspect_model_performance", None, "المعادلة"),
]
REFUSE = ["ما عاصمة فرنسا؟", "اكتب لي قصيدة", "من فاز في المباراة؟", "كم سعر الفندق؟", "شكراً", "هل الطقس حار؟",
          "متى يخف الزحام؟", "كم إشغال المطاف المتوقع بعد 5 ساعات", "كيف زحام المسعى بعد أسبوع", "كيف المطاف الساعة 21:17", "ما حالة المطاف 2031-01-01 10:00"]

class RulesTests(unittest.TestCase):
    def test_questions(self):
        for question, tool, args, words in CASES:
            with self.subTest(question):
                r = rules.answer(question)
                self.assertEqual([t["tool"] for t in r["trace"]][:1], [tool], r["answer"])
                self.assertTrue(all(t["ok"] for t in r["trace"]), r["answer"])
                want = {} if args is None else {"at": NOW, **args}
                got = r["trace"][0]["args"]
                self.assertEqual({k: got[k] for k in want}, want)
                if words:
                    self.assertIn(words, r["answer"])
                self.assertIn("محاكاة", r["answer"])

    def test_refuses_without_numbers(self):
        for question in REFUSE:
            with self.subTest(question):
                r = rules.answer(question)
                self.assertFalse(any(t["ok"] for t in r["trace"]), r["answer"])
                self.assertRegex(r["answer"], "لم أفهم السؤال|لا أستطيع الإجابة")

    def test_asks_for_missing_detail(self):
        self.assertIn("نسبة التغيير", rules.answer("لو جانا ضعف العدد وش يصير")["answer"])
        self.assertIn("منطقة واحدة", rules.answer("ليش الزحام عالي")["answer"])
        self.assertIn("قرار المختصين", rules.answer("هل البوابة الشرقية آمنة")["answer"])

    def test_numbers_match_tools(self):
        for question, tool, *_ in CASES:
            r = rules.answer(question)
            evidence = question + NOW + str([agent.run_tool(t["tool"], t["args"]) for t in r["trace"]])
            text = re.sub(r"\d{4}-\d\d-\d\d \d\d:\d\d", "", r["answer"])
            if tool not in ("inspect_model_performance", "get_zone_capacity") and "من السعة الحالية" not in text:   # نسب محسوبة من النتيجة
                self.assertEqual(agent.unverified(text, evidence), [], question)

if __name__ == "__main__":
    unittest.main()
