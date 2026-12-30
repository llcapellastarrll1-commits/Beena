"""يقرأ .env من جذر المشروع. متغير البيئة الموجود له الأولوية. لا يطبع أي قيمة."""
import os
from pathlib import Path

def load_env(path=Path(__file__).resolve().parents[1] / ".env"):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        key, sep, value = line.strip().partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if sep and value and key.startswith("BEENA_"):
            os.environ.setdefault(key, value)
