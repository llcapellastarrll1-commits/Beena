"""عميل اختبار من هذا الجهاز، وقاعدة بيانات مؤقتة لا تمس قاعدة المستخدم."""
import os, tempfile
from pathlib import Path
os.environ["BEENA_DB"] = str(Path(tempfile.mkdtemp()) / "test.db")
from fastapi.testclient import TestClient as Base

def TestClient(app, host="127.0.0.1", base_url="http://127.0.0.1:8000"):
    import security
    security._hits.clear()
    return Base(app, base_url=base_url, client=(host, 50000), follow_redirects=False)
