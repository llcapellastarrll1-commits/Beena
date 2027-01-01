# تشغيل الوكيل بنموذج لغوي (اختياري)

الوكيل يعمل دون مفتاح. الخطوات التالية لمن يريد ربطه بـ Anthropic API، واستخدامه مدفوع.

## 1) إنشاء المفتاح
1. إنشاء حساب في https://platform.claude.com
2. إضافة رصيد من Settings ثم Billing، وضبط حد للصرف.
3. إنشاء مفتاح من API keys ثم Create key. يظهر المفتاح مرة واحدة فقط.

## 2) ضبط المفتاح (PowerShell داخل مجلد المشروع)
    $s = Read-Host "Paste API key" -AsSecureString
    $env:BEENA_LLM_API_KEY = [System.Net.NetworkCredential]::new('', $s).Password

لا يُحفظ المفتاح في ملف، ويبقى حتى إغلاق نافذة الطرفية.

بديل دائم: نسخ `.env.example` إلى `.env` وكتابة المفتاح فيه. الملف مستثنى من Git، لكنه قد يُزامَن مع السحابة إن كان المجلد داخل OneDrive.

## 3) الاختبار والتشغيل (في النافذة نفسها)
    python3.13 ml_pipeline/check_llm.py
    python3.13 -m uvicorn api:app --app-dir ml_pipeline

ثم تُفتح الصفحة http://127.0.0.1:8000/live.html

إذا انكشف المفتاح، يُحذف من صفحة API keys ويُنشأ غيره.
