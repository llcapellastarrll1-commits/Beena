"""وضع الوكيل دون نموذج لغوي: كلمات مفتاحية تختار الأداة، وقوالب تعرض نتيجتها.
لا يخمّن: سؤال خارج النطاق يُجاب بأنه غير مفهوم مع أمثلة. كل رقم من نتائج الأدوات."""
import re
import pandas as pd
import agent as A

LV = {"low": "منخفض", "medium": "متوسط", "high": "عالٍ", "critical": "حرج"}
HOR = {"30m": "30 دقيقة", "1h": "ساعة", "3h": "3 ساعات", "24h": "24 ساعة"}
FEATURE = {"ratio": "نسبة الإشغال الآن", "trend_ratio": "استمرار التغير الأخير", "ratio_delta": "التغير في آخر 30 دقيقة", "ratio_lag1": "الإشغال قبل 30 دقيقة",
           "ratio_lag2": "الإشغال قبل ساعة", "ratio_lag47": "الإشغال في الوقت نفسه أمس", "ratio_lag335": "الإشغال في الوقت نفسه الأسبوع الماضي",
           "external_in_rel": "الداخلون من الخارج", "transfer_in_rel": "القادمون من مناطق أخرى", "transfer_out_rel": "المنتقلون إلى مناطق أخرى",
           "external_out_rel": "المغادرون", "queue_rel": "الانتظار خارج البوابات", "city_ratio": "الإشغال الكلي", "feeding_rel": "المناطق المغذية",
           "turnover": "سرعة تبدل الموجودين", "upstream_ratio": "ازدحام المناطق السابقة", "downstream_ratio": "ازدحام المناطق التالية",
           "cap_change": "تغير السعة", "zone": "طبيعة المنطقة", "slot_sin": "وقت اليوم", "slot_cos": "وقت اليوم", "weekday": "يوم الأسبوع",
           "is_ramadan": "رمضان", "is_last_ten": "العشر الأواخر", "is_eid": "العيد", "is_weekend": "نهاية الأسبوع"}
EXAMPLES = ["ما حالة المطاف الآن؟", "أين أعلى ازدحام بعد 30 دقيقة؟", "كم الإشغال المتوقع في المسعى بعد 3 ساعات؟", "كيف نوزع الموظفين؟",
            "ماذا لو زاد الطلب 20%؟", "لماذا المطاف مزدحم؟", "هل توجد حركة غير معتادة؟", "ما دقة النماذج؟"]

def norm(s):
    s = re.sub("[\u064b-\u0652\u0640]", "", s.lower()).translate(str.maketrans("٠١٢٣٤٥٦٧٨٩٫٪أإآىة", "0123456789.%ااايه"))
    return re.sub(r"\s+", " ", s)

def has(q, *words):
    """الكلمة من أولها، مع السوابق (و، ف، ب، ل، ك، ال). تجنب مطابقة «ليه» داخل «الشمالية»."""
    return any(re.search(rf"(?<!\w)[وفبلك]{{0,2}}(?:ال|ل)?{re.escape(w.strip())}" + (r"(?!\w)" if w.endswith(" ") else ""), q) for w in words)

def zones_in(q):
    bare = lambda t: re.sub(r"(?<!\w)[وفبك]?(?:ال|لل)", "", t)
    found = [k for k, v in A.NAMES.items() if bare(norm(v)) in bare(q)]
    for word, ids in (("بوابات", ("V-GN", "V-GS", "V-GE")), ("ممرات", ("V-CN", "V-CS")), ("مخارج", ("V-EW", "V-ES"))):
        found += [i for i in ids if word in q and i not in found]
    return found

def time_in(q):
    """الوقت المذكور في السؤال، وإلا وقت المحاكاة الحالي."""
    now = pd.Timestamp(A.default_time())
    day = re.search(r"\b(20\d\d)-(\d{1,2})-(\d{1,2})\b", q)
    base = pd.Timestamp(day[0]) if day else now.normalize()
    if has(q, "امس"):
        base -= pd.Timedelta("1D")
    clock = re.search(r"\b(\d{1,2}):(\d{2})\b", q) or re.search(r"الساعه (\d{1,2})\b()", q)
    if not clock:
        return base + (now - now.normalize()) if day or has(q, "امس") else now
    h, m = int(clock[1]), int(clock[2] or 0)
    if h < 12 and has(q, "مساء", "الليل", "العشاء", "المغرب", "العصر", "الظهر"):
        h += 12
    elif h == 12 and has(q, "صباح", "الليل"):
        h = 0
    if h > 23 or m not in (0, 30):
        raise ValueError("الأوقات المتاحة على رأس نصف ساعة، مثل 21:00 أو 21:30")
    return base + pd.Timedelta(hours=h, minutes=m)

def horizon_in(q):
    if has(q, "24 ساعه", "بكره", "غدا", "بعد يوم", "اليوم التالي"):
        return "24h"
    if has(q, "3 ساعات", "ثلاث ساعات", "ثلاثه ساعات"):
        return "3h"
    other = re.search(r"بعد (\d+) (دقيقه|دقائق|ساعه|ساعات|يوم|ايام)", q) or re.search(r"بعد (ساعتين|يومين|اسبوع|شهر)", q)
    if other and other[0] not in ("بعد 30 دقيقه", "بعد 1 ساعه"):
        raise ValueError("آفاق التوقع المتاحة: 30 دقيقة، ساعة، 3 ساعات، 24 ساعة")
    return "1h" if re.search(r"بعد (1 )?ساعه", q) else "30m"

def percent_in(q, *subjects):
    """نسبة التغيير المرتبطة بأحد الموضوعات: سالبة عند النقص."""
    for part in re.split(r"[،,]| و(?=زاد|نقص|قل|انخفض|ارتفع)", q):
        n = re.search(r"(\d+(?:\.\d+)?) ?(%|بالمئه|بالميه|في المئه)", part)
        if n and has(part, *subjects):
            return float(n[1]) * (-1 if has(part, "نقص", "قل ", "قلل", "انخفض", "تراجع", "خفض", "غاب") else 1)
    return None

def intent(q):
    if has(q, "ماذا لو", "وش لو", "ايش لو", "لو زاد", "لو نقص", "لو قل", "لو ارتفع", "لو انخفض", "لو جا", "لو صار", "لو كان", "سيناريو", "افترض"):
        return "scenario"
    if has(q, "لماذا", "ليش", "ليه ", "سبب", "اسباب", "فسر", "تفسير", "العوامل"):
        return "why"
    if has(q, "دقه", "اداء النم", "اداء النظام", "موثوق", "نثق", "اثق", "حدود النم", "كاذب"):
        return "performance"
    if has(q, "غير معتاد", "شذوذ", "غريب", "غير طبيعي"):
        return "anomaly"
    if has(q, "موظف", "الفرق ", "فريق", "نوزع", "توزيع", "الموارد", "عجز"):
        return "staff"
    if has(q, "وافد", "القادمين", "القادمون", "الداخلين", "سيدخل", "يدخل"):
        return "arrivals"
    future = has(q, "بعد", "متوقع", "توقع", "سيكون", "بيكون", "راح", "القادم", "بكره", "غدا", "بتكون", "ستكون", "بيصير")
    crowd = has(q, "زحام", "زحمه", "مزدحم", "ازدحام", "حاله", "وضع", "مستوي", "كثاف", "حرج")
    count = has(q, "اشغال", "كم شخص", "عدد", "كم واحد", "سعه", "طاقه", "امتلاء", "ممتل", "ناس")
    if count and future:
        return "occupancy"
    if (crowd or count) and future:
        return "crowd"
    if has(q, "متي", "كم مره"):   # لا أداة تجيب عن «متى»
        return None
    if future and zones_in(q):
        return "crowd"
    if crowd or count or zones_in(q):
        return "now"

def say(n):
    return f"{n:,.0f}"

def answer(question):
    q, trace = norm(question), []
    def tool(name, **args):
        trace.append({"tool": name, "args": args, "ok": False})
        r = A.run_tool(name, args)
        trace[-1]["ok"] = True
        return r
    try:
        text = respond(q, tool)
    except ValueError as e:
        text = f"لا أستطيع الإجابة: {e}"
    if text is None:
        text = "لم أفهم السؤال، أو هو خارج ما تغطيه الأدوات. أمثلة أستطيع الإجابة عنها:\n" + "\n".join("• " + e for e in EXAMPLES)
    elif trace:
        text += "\n\nالبيانات محاكاة، والتوصيات اقتراحات يقرها المشغل."
    return {"answer": text, "trace": trace, "unverified_numbers": [], "mode": "rules", "understood": bool(trace), "synthetic": True}

def respond(q, tool):
    kind = intent(q)
    if kind in ("now", "crowd", "occupancy") and has(q, "امن ", "امنه", "خطر", "سلامه"):
        return "لا أستطيع الحكم على السلامة: هذا قرار المختصين. أستطيع عرض الإشغال والمستوى المتوقع للمنطقة."
    if kind is None:
        return None
    t, zones = time_in(q), zones_in(q)
    at, when = t.strftime("%Y-%m-%dT%H:%M"), t.strftime("%Y-%m-%d %H:%M")
    keep = lambda r: [z for z in r["zones"] if not zones or z["zone_id"] in zones]
    name = lambda z: A.NAMES[z["zone_id"]]
    if kind == "performance":
        r = tool("inspect_model_performance")
        b, odd = r["test_2026_new_seeds"]["base"], r["anomaly_new_seeds"]["v3_noisy"]
        pc = lambda v: f"{v * 100:.0f}%"
        return (f"على 5 نسخ محاكاة جديدة:\n• يكتشف الازدحام قبل أن يبدأ في {pc(b['crowd']['early_recall'])} من الحالات (معادلة بسيطة: {pc(b['trend']['early_recall'])})."
                f"\n• تصدق إنذاراته المبكرة {pc(b['crowd']['early_precision'])} من المرات (المعادلة: {pc(b['trend']['early_precision'])})."
                f"\n• تصدق تنبيهات الحركة غير المعتادة {pc(odd['precision'])} من المرات، مع ضجيج في العد.\nلم يُختبر أي منها على بيانات حقيقية.")
    if kind == "scenario":
        d, s = percent_in(q, "طلب", "معتمر", "اعداد", "عدد", "زوار", "حشود", "ناس", "اشغال"), percent_in(q, "موظف", "فرق", "فريق", "كادر")
        if d is None and s is None:
            return "حدد نسبة التغيير وما يتغير. مثال: ماذا لو زاد الطلب 20%؟"
        r = tool("compare_scenarios", at=at, demand_change_pct=d or 0, staff_change_pct=s or 0)
        a, b = r["baseline"], r["scenario"]
        what = "، ".join(f"{n} {'+' if v > 0 else '−'}{abs(v):g}%" for n, v in (("الطلب", d), ("الموظفون", s)) if v is not None)
        return (f"سيناريو ({what}) عند {when}:\n• العجز في الموظفين دون نقل: {say(b['static_deficit'])} بدل {say(a['static_deficit'])}."
                f"\n• العجز بعد التوزيع المقترح: {b['optimized_effective_deficit']:g} بدل {a['optimized_effective_deficit']:g}."
                "\nيعدّل هذا أرقام التوقع ولا يعيد تشغيل المحاكاة.")
    if kind == "why":
        if len(zones) != 1:
            return "حدد منطقة واحدة. مثال: لماذا المطاف مزدحم؟"
        r = tool("explain_prediction", at=at, zone_id=zones[0])
        z, c = r["zones"][0], r["current"]
        names = list(dict.fromkeys(FEATURE.get(f["name"], f["name"]) for f in z["top_features"]))
        return (f"{name(z)} عند {when}: الإشغال الآن {c['ratio'] * 100:.0f}% من السعة، والمتوقع بعد 30 دقيقة «{LV[z['level']]}» بثقة {z['confidence'] * 100:.0f}%."
                f"\nأكثر ما أثّر في التوقع: {'، '.join(names)}.\nهذا يشرح النموذج، ولا يثبت سبب الازدحام.")
    if kind == "anomaly":
        r = tool("detect_anomalies", at=at)
        odd = [z for z in keep(r) if z["anomalous"]]
        lines = "\n".join(f"• {name(z)}: {z['reason']}." for z in odd)
        return f"عند {when}: " + (f"\n{lines}\n{r['warning']}." if odd else "لا توجد حركة غير معتادة في " + ("المناطق المطلوبة." if zones else "أي منطقة."))
    if kind == "staff":
        r = tool("optimize_resource_allocation", at=at)
        moves = [m for m in r["moves"] if not zones or m["from"] in zones or m["to"] in zones]
        rows = [z for z in keep(r) if zones or z["proposed"] != z["static"]]
        text = f"لنصف الساعة بعد {when}: العجز {say(r['static_deficit'])} موظفاً، وينخفض إلى {r['optimized_effective_deficit']:g} بعد التوزيع المقترح."
        text += "".join(f"\n• {name(z)}: المطلوب {z['required']}، المجدول {z['static']}، المقترح {z['proposed']}." for z in rows)
        return text + ("".join(f"\n← نقل {m['staff']} من {A.NAMES[m['from']]} إلى {A.NAMES[m['to']]} ({m['travel_min']:g} دقيقة)." for m in moves) if moves else "\nلا يلزم نقل أحد.")
    if kind in ("occupancy", "arrivals"):
        h = horizon_in(q)
        r = tool("forecast_" + kind, at=at, horizon=h)
        label = "الإشغال" if kind == "occupancy" else "الوافدون"
        rows = sorted(keep(r), key=lambda z: -z["expected"])[:len(zones) or 5]
        return f"{label} المتوقع بعد {HOR[h]} من {when}" + ("" if zones else " (أعلى 5 مناطق)") + ":" + "".join(
            f"\n• {name(z)}: {say(z['expected'])} شخصاً (بين {say(z['interval80'][0])} و{say(z['interval80'][1])})." for z in rows)
    if kind == "crowd":
        h = horizon_in(q)
        if h != "30m":
            r, cap = tool("forecast_occupancy", at=at, horizon=h), {z["zone_id"]: z for z in tool("get_zone_capacity", at=at)["zones"]}
            import features as F
            rows = sorted(keep(r), key=lambda z: -z["expected"] / cap[z["zone_id"]]["effective_capacity"])[:len(zones) or 3]
            return f"المتوقع بعد {HOR[h]} من {when}:" + "".join(
                f"\n• {name(z)}: {(p := z['expected'] / cap[z['zone_id']]['effective_capacity']) * 100:.0f}% من السعة الحالية («{LV[F.level_of(p)]}»)." for z in rows)
        r = tool("predict_crowd", at=at)
        rank = list(LV)
        rows = sorted(keep(r), key=lambda z: (-rank.index(z["level"]), -z["confidence"]))
        if not zones:
            top = [z for z in rows if z["level"] in ("high", "critical")]
            if not top:
                return f"بعد 30 دقيقة من {when}: لا يُتوقع ازدحام عالٍ أو حرج في أي منطقة."
            rows = top
        return f"المتوقع بعد 30 دقيقة من {when}:" + "".join(f"\n• {name(z)}: {LV[z['level']]} (ثقة {z['confidence'] * 100:.0f}%)." for z in rows)
    r = tool("get_zone_capacity", at=at)
    import features as F
    rows = sorted(keep(r), key=lambda z: -z["ratio"])[:len(zones) or 3]
    return f"المقاس عند {when}" + ("" if zones else " (أعلى 3 مناطق)") + ":" + "".join(
        f"\n• {name(z)}: {say(z['occupancy'])} شخصاً، {z['occupancy'] / z['effective_capacity'] * 100:.0f}% من السعة («{LV[F.level_of(z['occupancy'] / z['effective_capacity'])]}»)." for z in rows)
