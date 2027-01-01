"""اختبار الاتصال الحقيقي: python ml_pipeline/check_llm.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import agent

QUESTION = "ما مستوى الازدحام المتوقع في المطاف بعد نصف ساعة؟ وهل نحتاج إلى نقل موظفين؟"

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    c = agent.config()
    print("المزود:", c["provider"], "| النموذج:", c["model"], "| المفتاح:", "موجود" if c["key"] else "غير موجود")
    if not c["key"]:
        sys.exit("المتغير BEENA_LLM_API_KEY غير مضبوط. التفاصيل في SETUP_LLM.md")
    try:
        r = agent.ask(QUESTION)
    except agent.LLMError as e:
        sys.exit(f"فشل الاتصال: {e}")
    for t in r["trace"]:
        print("أداة:", t["tool"], t["args"], "نجحت" if t["ok"] else "فشلت")
    print("\n" + r["answer"] + "\n")
    used, price = agent.USAGE, agent.PRICES.get(c["model"])
    print("الرموز:", used)
    if price:
        print(f"التكلفة التقريبية: {(used['input_tokens'] * price[0] + used['output_tokens'] * price[1]) / 1e6:.5f} دولار")
    if r["unverified_numbers"]:
        print("أرقام لم تظهر في نتائج الأدوات:", r["unverified_numbers"])
    ok = any(t["ok"] for t in r["trace"])
    print("النتيجة:", "نجح: الوكيل استدعى المحرك الفعلي" if ok else "لم يستدعِ النموذج أي أداة بنجاح")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
