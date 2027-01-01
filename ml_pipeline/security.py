"""الدخول والأدوار وحدود الطلبات وترويسات الحماية.
بلا مستخدمين: الموقع مفتوح لهذا الجهاز فقط (127.0.0.1). بعد إضافة أول مستخدم يصبح الدخول إلزامياً للجميع."""
import base64, hashlib, hmac, os, re, secrets, time
from collections import defaultdict, deque
from pathlib import Path
from fastapi import HTTPException
from fastapi.responses import JSONResponse, RedirectResponse
import storage as S

ROLES = {"viewer": 0, "operator": 1, "admin": 2}
COOKIE, HOURS = "beena_session", 8
PUBLIC = re.compile(r"^/(auth/login|login\.html|login\.js|common\.css|theme\.css|favicon\.ico)$")
NEED = {"/agent/ask": "operator", "/alerts/ack": "operator", "/audit": "admin"}
LIMITS = {"/agent/ask": (5, 60), "/auth/login": (10, 60), "*": (240, 60)}   # عدد الطلبات، الثواني
ASK_PER_DAY = int(os.getenv("BEENA_ASK_PER_DAY") or 50)                       # لكل المستخدمين معاً، يحمي رصيد API
MAX_BODY, MAX_FAILS, LOCK_SECONDS = 10_000, 5, 900
_hits, _csp = defaultdict(deque), {}

def digest(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)

def add_user(name, role, password):
    if not re.fullmatch(r"[\w.-]{2,30}", name) or role not in ROLES:
        raise ValueError("اسم أو دور غير صالح")
    if len(password) < 10:
        raise ValueError("كلمة المرور 10 أحرف على الأقل")
    salt = secrets.token_bytes(16)
    S.db().execute("delete from sessions where name=?", (name,))
    S.db().execute("insert into users values(?,?,?,?,?) on conflict(name) do update set role=excluded.role, salt=excluded.salt, hash=excluded.hash",
                   (name, role, salt, digest(password, salt), time.time()))

def login(name, password):
    name = name[:30]
    fails = S.rows("select count(*) n from audit where action='login_failed' and user=? and at>?", name, time.time() - LOCK_SECONDS)[0]["n"]
    if fails >= MAX_FAILS:
        raise HTTPException(429, "محاولات كثيرة. يمكن إعادة المحاولة بعد 15 دقيقة")
    u = S.rows("select * from users where name=?", name)
    salt, want = (u[0]["salt"], u[0]["hash"]) if u else (b"0" * 16, b"0" * 64)   # الزمن نفسه لاسم غير موجود
    if not hmac.compare_digest(digest(password[:200], salt), want) or not u:
        S.audit(name, "login_failed")
        raise HTTPException(401, "الاسم أو كلمة المرور غير صحيحة")
    token = secrets.token_urlsafe(32)
    S.db().execute("delete from sessions where expires<?", (time.time(),))
    S.db().execute("insert into sessions values(?,?,?)", (hashlib.sha256(token.encode()).hexdigest(), name, time.time() + HOURS * 3600))
    S.audit(name, "login")
    return token

def logout(token):
    S.db().execute("delete from sessions where token=?", (hashlib.sha256((token or "").encode()).hexdigest(),))

def local(request):
    """طلب مباشر من هذا الجهاز، لا عبر وكيل ولا باسم نطاق آخر."""
    host = (request.headers.get("host") or "").rsplit(":", 1)[0]
    proxied = any(h in request.headers for h in ("x-forwarded-for", "forwarded", "x-real-ip", "via"))
    return bool(request.client) and request.client.host in ("127.0.0.1", "::1") and host in ("127.0.0.1", "localhost", "[::1]") and not proxied

def identify(request):
    if not S.rows("select 1 from users limit 1"):
        return {"name": "local", "role": "admin", "local": True} if local(request) else None
    token = request.cookies.get(COOKIE)
    r = S.rows("select u.name, u.role from sessions s join users u on u.name=s.name where s.token=? and s.expires>?",
               hashlib.sha256(token.encode()).hexdigest(), time.time()) if token else []
    return {**r[0], "local": False} if r else None

def limited(key, path):
    n, seconds = LIMITS.get(path, LIMITS["*"])
    q, now = _hits[(key, path if path in LIMITS else "*")], time.time()
    while q and q[0] < now - seconds:
        q.popleft()
    if len(q) >= n:
        return True
    q.append(now)
    if len(_hits) > 5000:
        _hits.clear()
    return False

def csp(path):
    """السكربتات المضمنة مسموحة ببصمتها فقط."""
    if not path.exists() or path.suffix != ".html":
        return "default-src 'none'; frame-ancestors 'none'"
    key = (path, path.stat().st_mtime_ns)
    if key not in _csp:
        text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        hashes = " ".join("'sha256-" + base64.b64encode(hashlib.sha256(s.encode()).digest()).decode() + "'"
                          for s in re.findall(r"<script>(.*?)</script>", text, re.S))
        _csp[key] = (f"default-src 'none'; script-src 'self' {hashes}; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
                     "font-src https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; frame-src https://maps.google.com https://www.google.com; "
                     "base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
    return _csp[key]

def install(app, web):
    @app.middleware("http")
    async def guard(request, call_next):
        path = request.url.path
        page = path.endswith(".html") or path == "/"
        user, error = identify(request), None
        request.state.user = user
        who = user["name"] if user else (request.client.host if request.client else "?")
        if limited(who, path):
            error = (429, "طلبات كثيرة. يُرجى الانتظار قليلاً")
        elif request.method not in ("GET", "HEAD", "POST"):
            error = (405, "غير مسموح")
        elif request.method == "POST" and not (request.headers.get("content-length") or "x").isdigit():
            error = (411, "حجم الطلب غير معروف")
        elif request.method == "POST" and int(request.headers["content-length"]) > MAX_BODY:
            error = (413, "الطلب كبير")
        elif request.method == "POST" and request.headers.get("origin") and request.headers["origin"].split("://")[-1] != request.headers.get("host"):
            error = (403, "مصدر الطلب غير مسموح")
        elif not user and not PUBLIC.match(path):
            error = (401, "يلزم تسجيل الدخول أولاً")
        elif user and ROLES[user["role"]] < ROLES[NEED.get(path, "viewer")]:
            error = (403, "صلاحية الحساب لا تسمح بهذا الإجراء")
        if error and error[0] == 401 and page:
            response = RedirectResponse("/login.html", 303)
        elif error:
            response = JSONResponse({"detail": error[1]}, error[0])
        else:
            response = await call_next(request)
        response.headers.update({"Content-Security-Policy": csp(web / ("index.html" if path == "/" else path.lstrip("/"))) if page else "default-src 'none'; frame-ancestors 'none'",
            "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY",
            "Permissions-Policy": "camera=(), microphone=(), geolocation=()"})
        if not path.endswith((".js", ".css")):
            response.headers["Cache-Control"] = "no-store"
        return response

def check_daily():
    used = S.rows("select count(*) n from audit where action='agent_ask' and at>?", time.time() - 86400)[0]["n"]
    if used >= ASK_PER_DAY:
        raise HTTPException(429, f"وصل الوكيل للحد اليومي ({ASK_PER_DAY} سؤالاً)")
