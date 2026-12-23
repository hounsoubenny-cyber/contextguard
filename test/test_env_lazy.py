"""Les variables d'environnement de ContextGuard ne sont plus exigées à l'IMPORT.

Avant : `import contextguard.api.config` (RuntimeError sans CONTEXTGUARD_JWT_SECRET) et
`import contextguard.database.db_manager` (ValueError sans CONTEXTGUARDURL) empêchaient la plateforme
Obsidian de démarrer, même avec un plan sans ContextGuard. Chaque cas tourne dans un sous-processus :
l'import doit être vierge, et `load_dotenv` est neutralisé pour qu'un `.env` local ne fausse rien.
"""
import os
import subprocess
import sys

import pytest

_PRELUDE = "import dotenv; dotenv.load_dotenv = lambda *a, **k: False\n"
_VARS = ("CONTEXTGUARD_JWT_SECRET", "CONTEXTGUARDURL")


def _run(code: str, **env_add):
    env = {k: v for k, v in os.environ.items() if k not in _VARS}
    env.update(env_add)
    return subprocess.run([sys.executable, "-c", _PRELUDE + code], env=env, capture_output=True, text=True)


def test_import_sans_variables_ne_leve_rien():
    r = _run("import contextguard.api.config, contextguard.database.db_manager")
    assert r.returncode == 0, r.stderr


def test_secret_manquant():
    r = _run("from contextguard.api.config import get_jwt_secret; get_jwt_secret()")
    assert r.returncode != 0 and "CONTEXTGUARD_JWT_SECRET" in r.stderr and "manquante" in r.stderr


def test_secret_trop_court():
    r = _run("from contextguard.api.config import get_jwt_secret; get_jwt_secret()", CONTEXTGUARD_JWT_SECRET="court")
    assert r.returncode != 0 and "trop court" in r.stderr


def test_secret_valide():
    r = _run("from contextguard.api.config import get_jwt_secret; print(get_jwt_secret())", CONTEXTGUARD_JWT_SECRET="x" * 40)
    assert r.returncode == 0 and r.stdout.strip() == "x" * 40


def test_validate_env_exige_aussi_l_url_de_la_base():
    r = _run("from contextguard.api.config import validate_env; validate_env()", CONTEXTGUARD_JWT_SECRET="x" * 40)
    assert r.returncode != 0 and "CONTEXTGUARDURL" in r.stderr


def test_validate_env_complet():
    r = _run("from contextguard.api.config import validate_env; validate_env()",
             CONTEXTGUARD_JWT_SECRET="x" * 40, CONTEXTGUARDURL="sqlite:///:memory:")
    assert r.returncode == 0, r.stderr


def test_dbmanager_exige_l_url_a_la_construction():
    r = _run("from contextguard.database.db_manager import DBManager; DBManager()")
    assert r.returncode != 0 and "CONTEXTGUARDURL" in r.stderr


def test_dbmanager_avec_url():
    r = _run("from contextguard.database.db_manager import DBManager; print(DBManager().SQLURI)",
             CONTEXTGUARDURL="sqlite:///:memory:")
    assert r.returncode == 0 and "sqlite:///:memory:" in r.stdout, r.stderr
