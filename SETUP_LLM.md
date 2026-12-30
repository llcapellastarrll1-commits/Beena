# ربط وكيل BEENA بـ Anthropic API

## 0) الملفات
فكي beena-llm.zip داخل مجلد المشروع (الذي فيه ml_pipeline من حزمة المرحلة الثانية) ووافقي على الاستبدال.

## 1) المفتاح (تنفذينه بنفسك)
1. افتحي https://platform.claude.com وسجلي حساباً.
2. من Settings ثم Billing: أضيفي رصيداً مسبقاً، واضبطي حداً للصرف.
3. من API keys ثم Create key: سميه beena مع تاريخ انتهاء. انسخيه فوراً لأنه يظهر مرة واحدة.

## 2) إضافته (PowerShell داخل مجلد المشروع). لا يُحفظ في ملف ولا في سجل الأوامر
    $s = Read-Host "Paste API key" -AsSecureString
    $env:BEENA_LLM_API_KEY = [System.Net.NetworkCredential]::new('', $s).Password
يبقى حتى تغلقي الترمنال.

بديل دائم: انسخي .env.example إلى .env واكتبي المفتاح فيه. إن كان المجلد داخل OneDrive فسيُرفع الملف إلى السحابة.

## 3) الاختبار ثم التشغيل (في نفس الترمنال)
    python3.13 ml_pipeline/check_llm.py
    python3.13 -m uvicorn api:app --app-dir ml_pipeline
ثم افتحي http://127.0.0.1:8000/live.html

إن انكشف المفتاح: احذفيه من صفحة API keys وأنشئي غيره.
