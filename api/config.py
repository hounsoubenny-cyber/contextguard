#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 20 19:24:01 2026

@author: hounsousamuel
"""

import os
from contextguard._vendor.model_paths import resolve_data_dir, models_dir_override
from dotenv import load_dotenv

load_dotenv()


MATCH = {
	0 : "safe",
	1 : "injection",
	2 : "jailbreak",
	3 : "exfiltration",
}
SAFE_CLASSE = "safe"

NOT_BEFORE = 0.1
EXP = 60 * 8
LIMITE = 30
IP = "127.0.0.1"
PORT = 8000
USE_ONNX = False

MODEL_BASENAME = "contextguard2"
BASEDIR = os.path.dirname(os.path.abspath(__file__))  # dev seulement, voir les chemins ci-dessous

# Même principe que sandbox_ia/configs/ml_configs.py : remonter un parent depuis BASEDIR ne
# marche qu'en dev. En prod, tout vit directement sous OBSIDIAN_MODELS_DIR/contextguard.
if models_dir_override():
    _CONTEXTGUARD_MODELS = resolve_data_dir(__file__, "contextguard")
    TOKENIZER_PATH = os.path.join(_CONTEXTGUARD_MODELS, "tokenizer")
    MODEL_PATH = os.path.join(_CONTEXTGUARD_MODELS, f"{MODEL_BASENAME}.pt")
    ONNX_PATH = os.path.join(_CONTEXTGUARD_MODELS, f"{MODEL_BASENAME}.onnx")
    STATIC_RULES_PATH = os.path.join(_CONTEXTGUARD_MODELS, "static_rule", "static_patterns.json")
else:
    TOKENIZER_PATH = os.path.join(BASEDIR, "..", "model", "models", "tokenizer")
    MODEL_PATH = os.path.join(BASEDIR, "..", "model", "models", f"{MODEL_BASENAME}.pt")
    ONNX_PATH = os.path.join(BASEDIR, "..", "model", "models", f"{MODEL_BASENAME}.onnx")
    STATIC_RULES_PATH = os.path.join(BASEDIR, "..", "model", "static_rule", "static_patterns.json")
JWT_SECRET_ENV = "CONTEXTGUARD_JWT_SECRET"
DB_URL_ENV = "CONTEXTGUARDURL"
JWT_SECRET_MIN_LENGTH = 32


def get_jwt_secret() -> str:
    """Secret de signature des JWT, lu et validé À L'USAGE (plus à l'import).

    Avant, cette vérification tournait à l'import de ce fichier : comme la plateforme Obsidian importe
    contextguard au démarrage, une variable manquante l'empêchait de démarrer même avec un plan sans
    ContextGuard.
    """
    load_dotenv()
    secret = os.environ.get(JWT_SECRET_ENV)
    if not secret:
        raise RuntimeError(f"La variable d'environnement {JWT_SECRET_ENV} est manquante (clé JWT de ContextGuard).")
    if len(secret) < JWT_SECRET_MIN_LENGTH:
        raise RuntimeError(
            f"{JWT_SECRET_ENV} trop court ({len(secret)} caractères, {JWT_SECRET_MIN_LENGTH} minimum). "
            'Génère-en un : python -c "import secrets; print(secrets.token_urlsafe(48))"'
        )
    return secret


def _env_int(name: str, default: int) -> int:
    try:
        return max(1, int(os.environ.get(name, "").strip() or default))
    except ValueError:
        return default


# Limites d'une requête /analyse (le coût d'analyse est proportionnel au texte) :
MAX_PROMPTS_PER_REQUEST = _env_int("CONTEXTGUARD_MAX_PROMPTS", 64)
MAX_PROMPT_CHARS = _env_int("CONTEXTGUARD_MAX_PROMPT_CHARS", 1_000_000)


def missing_model_files() -> list[str]:
    """Fichiers indispensables à l'analyse (tokenizer, poids, règles statiques) qui n'existent pas."""
    return [p for p in (TOKENIZER_PATH, MODEL_PATH, STATIC_RULES_PATH) if not os.path.exists(p)]


def validate_env() -> None:
    """Vérifie tout l'environnement qu'exige ContextGuard. À appeler au démarrage, si le module est utilisé."""
    get_jwt_secret()
    load_dotenv()
    if not os.environ.get(DB_URL_ENV):
        raise RuntimeError(f"La variable d'environnement {DB_URL_ENV} est manquante (URL de la base SQLite de ContextGuard).")
