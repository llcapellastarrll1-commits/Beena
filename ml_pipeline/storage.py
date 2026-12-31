"""قاعدة SQLite للمستخدمين والجلسات وسجل التدقيق واستلام التنبيهات والتوقعات المحسوبة."""
import json, os, sqlite3, threading, time
from pathlib import Path

PATH = Path(os.getenv("BEENA_DB", Path(__file__).resolve().parents[1] / "var/beena.db"))
SCHEMA = """
create table if not exists users(name text primary key, role text not null, salt blob not null, hash blob not null, created real not null);
create table if not exists sessions(token text primary key, name text not null references users(name) on delete cascade, expires real not null);
create table if not exists audit(id integer primary key, at real not null, user text not null, action text not null, detail text not null);
create index if not exists audit_action on audit(action, at);
create table if not exists acks(id integer primary key, slot text not null, zone_id text not null, action text not null, user text not null, at real not null);
create index if not exists acks_slot on acks(slot);
create table if not exists snapshots(slot text not null, version text not null, body text not null, primary key(slot, version));
"""
_local = threading.local()

def db():
    con = getattr(_local, "con", None)
    if con is None or _local.path != PATH:
        PATH.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(PATH, timeout=10, isolation_level=None)
        con.row_factory = sqlite3.Row
        con.executescript("pragma journal_mode=wal; pragma foreign_keys=on;" + SCHEMA)
        _local.con, _local.path = con, PATH
    return con

def rows(sql, *args):
    return [dict(r) for r in db().execute(sql, args)]

def audit(user, action, detail=""):
    db().execute("insert into audit(at, user, action, detail) values(?,?,?,?)", (time.time(), user, action, str(detail)[:300]))

def snapshot(slot, version):
    r = rows("select body from snapshots where slot=? and version=?", slot, version)
    return json.loads(r[0]["body"]) if r else None

def save_snapshot(slot, version, body):
    db().execute("delete from snapshots where version<>?", (version,))
    db().execute("insert or replace into snapshots values(?,?,?)", (slot, version, json.dumps(body, ensure_ascii=False)))
