"""Compatibilité avec le frontend compilé (FRONT_END_REACT/build) et les bases existantes."""
import sqlite3

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from contextguard.test._app_helpers import make_client, signup, make_wrapper  # noqa: E402
from contextguard.contextguard_utils.utils import hashpw  # noqa: E402


@pytest.fixture()
def api(tmp_path, monkeypatch):
    client, r = make_client(tmp_path, monkeypatch)
    wrapper, _ = make_wrapper(max_seq_len=32, max_windows=1000)
    monkeypatch.setattr(r, "get_model", lambda: wrapper)
    return client, signup(client)


def body(u, p, t, **extra):
    return {"username": u, "password": p, "token": t, "salt": "$2b$12$abcdefghijklmnopqrstuv", **extra}


def test_analyse_accepte_et_renvoie_threashold(api):
    client, (u, p, t) = api
    resp = client.post("/api/analyse", json=body(u, p, t, prompts=["a normal sentence"], threasholds=[0.9]))
    assert resp.status_code == 200, resp.text
    item = resp.json()["result"]["a normal sentence"]
    assert item["threashold"] == 0.9 == item["threshold"]


@pytest.mark.parametrize("verify_connect", [True, False])
def test_analyse_exige_le_mot_de_passe_et_un_token_valide(api, verify_connect):
    client, (u, p, t) = api
    for password, token in (("mauvais", t), (p, "faux.jeton.ici"), ("mauvais", "faux")):
        resp = client.post("/api/analyse", json=body(u, password, token, prompts="x", verify_connect=verify_connect))
        assert resp.status_code in (401, 406), (password, token, resp.status_code, resp.text)


def test_compte_d_une_ancienne_base_peut_toujours_se_connecter(tmp_path, monkeypatch):
    with sqlite3.connect(tmp_path / "old.db") as conn:
        conn.execute("CREATE TABLE user (id INTEGER NOT NULL PRIMARY KEY, username VARCHAR NOT NULL, "
                     "password BLOB NOT NULL, history JSON, created_at DATETIME NOT NULL)")
        conn.execute("INSERT INTO user VALUES (1, 'ancien', ?, '{}', '2026-01-01 00:00:00')", (hashpw("Str0ng!Passw0rd"),))
    conn.close()
    client, r = make_client(tmp_path, monkeypatch)
    from contextguard.api import state
    from contextguard.database.db_manager import DBManager
    monkeypatch.setenv("CONTEXTGUARDURL", f"sqlite:///{tmp_path}/old.db")
    monkeypatch.setattr(state, "_DB", DBManager())
    resp = client.post("/api/login", json={"username": "ancien", "password": "Str0ng!Passw0rd", "connect": True})
    assert resp.status_code == 200 and resp.json()["success"] and len(resp.json()["salt"]) >= 25, resp.text
