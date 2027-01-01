"""إدارة المستخدمين من الطرفية فقط. كلمة المرور تُكتب ولا تظهر.
python ml_pipeline/users.py add NAME viewer|operator|admin   |   list   |   remove NAME"""
import getpass, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import security, storage as S

def main(args):
    if args[:1] == ["add"] and len(args) == 3:
        first = getpass.getpass("كلمة المرور (10 أحرف على الأقل): ")
        if first != getpass.getpass("تأكيد كلمة المرور: "):
            sys.exit("غير متطابقة")
        try:
            security.add_user(args[1], args[2], first)
        except ValueError as e:
            sys.exit(str(e))
        S.audit("terminal", "user_saved", f"{args[1]} {args[2]}"); print("تم")
    elif args[:1] == ["list"]:
        for u in S.rows("select name, role from users"):
            print(u["name"], u["role"])
    elif args[:1] == ["remove"] and len(args) == 2:
        S.db().execute("delete from users where name=?", (args[1],)); S.audit("terminal", "user_removed", args[1]); print("تم")
    else:
        sys.exit(__doc__)

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8"); sys.stderr.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
