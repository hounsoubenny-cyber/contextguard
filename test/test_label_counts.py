"""L'historique se résume à des compteurs : aucun prompt conservé (modèle factice)."""
import os
import sqlite3
import tempfile
from types import SimpleNamespace

os.environ.setdefault("CONTEXTGUARDURL", f"sqlite:///{tempfile.mkdtemp()}/import.db")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from contextguard.core import router as r  # noqa: E402
from contextguard.core.database import DBManager  # noqa: E402

SECRET = "ZZ-PROMPT-CONFIDENTIEL-ZZ"


def test_analyse_puis_health_ne_rend_que_des_chiffres(tmp_path, monkeypatch):
    monkeypatch.setattr(DBManager, "SQLURI", f"sqlite:///{tmp_path}/c.db")
    db = DBManager()

    async def fake(model, prompt, threshold):
        return prompt, 0.9, "injection"

    monkeypatch.setattr(r, "get_db", lambda: db)
    monkeypatch.setattr(r, "get_model", lambda: SimpleNamespace())
    monkeypatch.setattr(r, "_analyse_one", fake)
    app = FastAPI()
    app.state.limiter = r.limiter
    app.include_router(r.router)
    client = TestClient(app)

    creds = {"username": "label_counts_user", "password": "Str0ng!Passw0rd"}
    login = client.post("/login", json={**creds, "salt": "", "connect": False}).json()
    assert login["success"], login
    # le salt renvoyé est la représentation str() d'un bytes : on garde son contenu
    salt = login["salt"].removeprefix("b'").removesuffix("'")
    body = {**creds, "salt": salt, "token": login["token"], "verify_connect": True}
    for _ in range(3):  # le même prompt compte trois fois
        resp = client.post("/analyse", json={**body, "prompts": SECRET, "threasholds": 0.5})
        assert resp.status_code == 200 and resp.json()["history_update_with_success"], resp.text

    data = client.post("/health", json=body).json()
    assert data == {"history": {}, "username": creds["username"], "num_analyse": 3, "stats": {"injection": 3}}
    assert SECRET.encode() not in (tmp_path / "c.db").read_bytes()


def test_ancienne_base_prompts_effaces_et_compte_conserve(tmp_path, monkeypatch):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE user (id INTEGER NOT NULL PRIMARY KEY, username VARCHAR NOT NULL, "
                     "password BLOB NOT NULL, history JSON, created_at DATETIME NOT NULL)")
        conn.execute("INSERT INTO user VALUES (1, 'a', x'00', ?, '2026-01-01 00:00:00')",
                     ('{"%s": "x"}' % (SECRET * 500),))
    conn.close()
    monkeypatch.setattr(DBManager, "SQLURI", f"sqlite:///{path}")
    db = DBManager()
    assert SECRET.encode() not in path.read_bytes()
    assert db.get_user_by_name("a")["user"][0].id == 1
    DBManager()  # relancer ne fait rien
