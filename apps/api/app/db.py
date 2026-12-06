"""SQLite storage. The audit table is append-only (enforced by triggers)."""
import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

from app.config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
  id TEXT PRIMARY KEY, source_id TEXT, text TEXT NOT NULL, status TEXT NOT NULL,
  record_json TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  text_hash TEXT, assignee TEXT);
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT NOT NULL, ts TEXT NOT NULL, actor TEXT NOT NULL,
  role TEXT NOT NULL, action TEXT NOT NULL, prev_state TEXT, new_state TEXT, detail_json TEXT);
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY, status TEXT NOT NULL, total INTEGER, done INTEGER DEFAULT 0, skipped INTEGER DEFAULT 0,
  failed INTEGER DEFAULT 0, case_ids TEXT DEFAULT '[]', errors TEXT DEFAULT '[]', actor TEXT,
  created_at TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS outbox (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, to_addr TEXT, subject TEXT, body TEXT,
  status TEXT, error TEXT, case_id TEXT);
CREATE TABLE IF NOT EXISTS ai_observability (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL,
  case_id TEXT,
  component TEXT NOT NULL,
  model_name TEXT NOT NULL,
  prompt_version TEXT,
  latency_ms INTEGER NOT NULL,
  cost_usd REAL NOT NULL DEFAULT 0.0,
  status TEXT NOT NULL,
  error TEXT);
CREATE INDEX IF NOT EXISTS idx_ai_obs_case ON ai_observability(case_id);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit
  BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit
  BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
"""
_ready: set[str] = set()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def text_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()


def _migrate(c) -> None:
    cols = {r["name"] for r in c.execute("PRAGMA table_info(cases)")}
    for col in ("text_hash", "assignee"):
        if col not in cols:
            c.execute(f"ALTER TABLE cases ADD COLUMN {col} TEXT")
    for r in c.execute("SELECT id, text FROM cases WHERE text_hash IS NULL").fetchall():
        c.execute("UPDATE cases SET text_hash=? WHERE id=?", (text_hash(r["text"]), r["id"]))
    c.execute("CREATE INDEX IF NOT EXISTS idx_cases_hash ON cases(text_hash)")


@contextmanager
def connect():
    path = settings.db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path)
    c.row_factory = sqlite3.Row
    try:
        if str(path) not in _ready:
            c.executescript(SCHEMA)
            _migrate(c)
            _ready.add(str(path))
        yield c
        c.commit()
    finally:
        c.close()


def init_db() -> None:
    with connect():
        pass


def audit(c, case_id, actor, role, action, prev=None, new=None, detail=None) -> None:
    c.execute("INSERT INTO audit(case_id,ts,actor,role,action,prev_state,new_state,detail_json) VALUES (?,?,?,?,?,?,?,?)",
              (case_id, _now(), actor, role, action, prev, new, json.dumps(detail, default=str) if detail else None))


def _row(r) -> dict:
    return {"id": r["id"], "source_id": r["source_id"], "status": r["status"], "text": r["text"],
            "assignee": r["assignee"], "record": json.loads(r["record_json"]),
            "created_at": r["created_at"], "updated_at": r["updated_at"]}


def create_case(source_id: str, text: str, record, actor: str, role: str) -> dict:
    cid = record.case_id or str(uuid.uuid4())
    with connect() as c:
        c.execute("INSERT INTO cases(id,source_id,text,status,record_json,created_at,updated_at,text_hash) VALUES (?,?,?,?,?,?,?,?)",
                  (cid, source_id, text, record.status, record.model_dump_json(), _now(), _now(), text_hash(text)))
        audit(c, cid, actor, role, "created", None, record.status,
              {"backend": record.backend, "model": record.model_version, "latency_ms": record.latency_ms})
        return _row(c.execute("SELECT * FROM cases WHERE id=?", (cid,)).fetchone())


def find_by_hash(h: str) -> dict | None:
    with connect() as c:
        r = c.execute("SELECT * FROM cases WHERE text_hash=? ORDER BY created_at LIMIT 1", (h,)).fetchone()
        return _row(r) if r else None


def get_case(cid: str) -> dict | None:
    with connect() as c:
        r = c.execute("SELECT * FROM cases WHERE id=?", (cid,)).fetchone()
        return _row(r) if r else None


def list_cases(status: str | None = None) -> list[dict]:
    with connect() as c:
        q, args = "SELECT * FROM cases", ()
        if status:
            q, args = q + " WHERE status=?", (status,)
        return [_row(r) for r in c.execute(q + " ORDER BY created_at DESC", args).fetchall()]


def save_record(cid: str, record, action: str, prev: str, actor: str, role: str, detail=None) -> dict:
    with connect() as c:
        c.execute("UPDATE cases SET status=?, record_json=?, updated_at=? WHERE id=?",
                  (record.status, record.model_dump_json(), _now(), cid))
        audit(c, cid, actor, role, action, prev, record.status, detail)
        return _row(c.execute("SELECT * FROM cases WHERE id=?", (cid,)).fetchone())


def set_assignee(cid: str, email: str, status: str, actor: str, role: str) -> dict:
    with connect() as c:
        c.execute("UPDATE cases SET assignee=?, updated_at=? WHERE id=?", (email, _now(), cid))
        audit(c, cid, actor, role, "assigned", status, status, {"assignee": email})
        return _row(c.execute("SELECT * FROM cases WHERE id=?", (cid,)).fetchone())


def list_audit(cid: str) -> list[dict]:
    with connect() as c:
        return [dict(r) for r in c.execute("SELECT * FROM audit WHERE case_id=? ORDER BY id", (cid,)).fetchall()]


def all_audit() -> list[dict]:
    with connect() as c:
        return [dict(r) for r in c.execute("SELECT * FROM audit ORDER BY id").fetchall()]


def created_states() -> dict[str, str]:
    with connect() as c:
        return {r["case_id"]: r["new_state"] for r in c.execute("SELECT case_id,new_state FROM audit WHERE action='created'")}


# ---- batch jobs ----
def create_job(total: int, actor: str) -> str:
    jid = str(uuid.uuid4())
    with connect() as c:
        c.execute("INSERT INTO jobs(id,status,total,actor,created_at,updated_at) VALUES (?,?,?,?,?,?)",
                  (jid, "queued", total, actor, _now(), _now()))
    return jid


def update_job(jid: str, **f) -> None:
    for k in ("case_ids", "errors"):
        if k in f:
            f[k] = json.dumps(f[k])
    f["updated_at"] = _now()
    sets = ", ".join(f"{k}=?" for k in f)  # keys are internal constants, never user input
    with connect() as c:
        c.execute(f"UPDATE jobs SET {sets} WHERE id=?", (*f.values(), jid))


def _job(r) -> dict:
    d = dict(r)
    d["case_ids"], d["errors"] = json.loads(d["case_ids"] or "[]"), json.loads(d["errors"] or "[]")
    return d


def get_job(jid: str) -> dict | None:
    with connect() as c:
        r = c.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
        return _job(r) if r else None


def list_jobs(limit: int = 20) -> list[dict]:
    with connect() as c:
        return [_job(r) for r in c.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()]


# ---- outbox ----
def add_outbox(to: str, subject: str, body: str, case_id: str | None) -> int:
    with connect() as c:
        cur = c.execute("INSERT INTO outbox(ts,to_addr,subject,body,status,case_id) VALUES (?,?,?,?,?,?)",
                        (_now(), to, subject, body, "queued", case_id))
        return cur.lastrowid


def mark_outbox(oid: int, status: str, error: str | None = None) -> None:
    with connect() as c:
        c.execute("UPDATE outbox SET status=?, error=? WHERE id=?", (status, error, oid))


def get_outbox(oid: int) -> dict:
    with connect() as c:
        return dict(c.execute("SELECT * FROM outbox WHERE id=?", (oid,)).fetchone())


def list_outbox(limit: int = 50) -> list[dict]:
    with connect() as c:
        return [dict(r) for r in c.execute("SELECT * FROM outbox ORDER BY id DESC LIMIT ?", (limit,)).fetchall()]


# ---- ai observability ----
def log_ai_call(
    *,
    ts: str,
    case_id: str | None,
    component: str,
    model_name: str,
    prompt_version: str | None,
    latency_ms: int,
    cost_usd: float,
    status: str,
    error: str | None,
) -> int:
    with connect() as c:
        cur = c.execute(
            "INSERT INTO ai_observability(ts,case_id,component,model_name,prompt_version,latency_ms,cost_usd,status,error) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (ts, case_id, component, model_name, prompt_version, int(latency_ms), float(cost_usd), status, error),
        )
        return cur.lastrowid


def list_ai_logs(case_id: str | None = None, component: str | None = None, limit: int = 100) -> list[dict]:
    clauses, args = [], []
    if case_id:
        clauses.append("case_id=?")
        args.append(case_id)
    if component:
        clauses.append("component=?")
        args.append(component)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    with connect() as c:
        return [dict(r) for r in c.execute(
            f"SELECT * FROM ai_observability{where} ORDER BY id DESC LIMIT ?", (*args, limit)
        ).fetchall()]
