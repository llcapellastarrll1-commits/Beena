"""يولّد مجلد data/ من المحاكي. التشغيل: python make_data.py  (--force لإعادة التوليد)"""
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = ("anomalies crowd_density environment events flows gates historical_demand movements "
         "predictions_decisions resources spatial_zones temporal zone_links").split()

if "--force" not in sys.argv and all((ROOT / "data" / f"{n}.csv").exists() for n in FILES):
    sys.exit(print("data/ موجود مسبقاً"))
for d in ("data", "reports"):
    (ROOT / d).mkdir(exist_ok=True)
for script in ("generate.py", "models.py", "report.py"):
    print("...", script, flush=True)
    subprocess.run([sys.executable, str(ROOT / "simulator" / script)], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)
print("تم: data/")
