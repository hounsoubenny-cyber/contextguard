#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Sep 19 11:28:43 2026

@author: hounsousamuel
"""

"""
ContextGuard — État partagé et helpers de vérification.

- ``USERS`` est un cache de sessions en mémoire (dict + RLock).
- Le JWT est signé avec ``CONTEXTGUARD_JWT_SECRET`` (env var).
- Le salt est généré au signup, stocké en DB, mis en cache à la
  connexion, et sert **uniquement** à dériver la clé Fernet.
"""

import os
import hmac
import time
import hashlib
import threading
from contextguard.model.onnx_utils import ONNXUtils
from contextguard.database.db_manager import DBManager
from contextguard.contextguard_utils.jwt_utils import verify_token
from contextguard.model.model_guard import PredictWrapper, ContextGuardModel, ModelLoadError, configure_torch_threads
from contextguard.api.utils import (
    VERIFY_CONNECT_ERROR,
    TOKEN_USURPATION_DETAIL,
)
from contextguard.api.config import (
    get_jwt_secret,
    MODEL_PATH,
    TOKENIZER_PATH,
)
from typing import Optional
from dataclasses import dataclass
from transformers import BertTokenizer
from fastapi import HTTPException, status
from contextguard._vendor.logger import get_logger

logger = get_logger("contextguard")


# ═══════════════════════════════════════════════════════════
# Cache de sessions (dict + RLock)
# ═══════════════════════════════════════════════════════════


@dataclass
class SessionSecrets:
    """Ce qu'il faut dériver UNE FOIS à la connexion (coûteux), au lieu de le refaire à chaque analyse.

    - `fernet` : FernetManager (dérivation `bcrypt.kdf`, ~370 ms) qui chiffre l'historique ;
    - `mac_key` / `password_mac` : empreinte HMAC du mot de passe, avec une clé aléatoire PAR SESSION,
      gardée en mémoire seulement. Elle remplace le `bcrypt.checkpw` (~230 ms) fait à chaque appel.
    """
    fernet: object
    mac_key: bytes
    password_mac: bytes


def make_session_secrets(password: str, salt: str) -> SessionSecrets:
    """Dérive les secrets de session. Coûteux (CPU) : à appeler dans un thread."""
    from contextguard.contextguard_utils.utils import FernetManager
    mac_key = os.urandom(32)
    return SessionSecrets(
        fernet=FernetManager(password, salt),
        mac_key=mac_key,
        password_mac=hmac.new(mac_key, password.encode(), hashlib.sha256).digest(),
    )


@dataclass
class SessionEntry:
    """Entrée de session en mémoire."""
    salt: str
    password_hash: bytes
    created_at: float
    expires_at: float | None  # None = pas d'expiration
    secrets: SessionSecrets | None = None

    @property
    def fernet(self):
        return self.secrets.fernet if self.secrets else None

    def check_password(self, password: str) -> bool | None:
        """Vérifie le mot de passe en temps constant, sans bcrypt.

        Renvoie None si la session n'a pas d'empreinte : l'appelant retombe alors sur bcrypt.
        """
        if self.secrets is None:
            return None
        candidate = hmac.new(self.secrets.mac_key, password.encode(), hashlib.sha256).digest()
        return hmac.compare_digest(candidate, self.secrets.password_mac)


class SessionCache:
    """
    Cache de sessions thread-safe basé sur un simple dict protégé
    par un :class:`threading.RLock`.

    Les opérations sont synchrones et très rapides — le GIL garantit
    déjà l'atomicité des accès dict simples, le lock est là pour
    sécuriser les opérations composées (get + purge d'expirés).
    """

    def __init__(self) -> None:
        self._data: dict[str, SessionEntry] = {}
        self._lock = threading.RLock()

    def set(
        self,
        username: str,
        salt: str,
        password_hash: bytes,
        ttl: float | None = None,
        secrets: SessionSecrets | None = None,
    ) -> None:
        """Enregistre (ou écrase) la session d'un utilisateur."""
        now = time.time()
        entry = SessionEntry(
            salt=salt,
            password_hash=password_hash,
            created_at=now,
            expires_at=now + ttl if ttl else None,
            secrets=secrets,
        )
        with self._lock:
            self._data[username] = entry

    def get(self, username: str) -> SessionEntry | None:
        """
        Récupère l'entrée de session.

        Retourne ``None`` si absente ou expirée (purge silencieuse).
        """
        with self._lock:
            entry = self._data.get(username)
            if entry is None:
                return None
            if entry.expires_at is not None and entry.expires_at < time.time():
                del self._data[username]
                return None
            return entry

    def delete(self, username: str) -> None:
        with self._lock:
            self._data.pop(username, None)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __contains__(self, username: str) -> bool:
        return self.get(username) is not None

    def __len__(self) -> int:
        return len(self._data)


USERS = SessionCache()


# ═══════════════════════════════════════════════════════════
# Singletons
# ═══════════════════════════════════════════════════════════
SESSION_TTL = 10 * 3600
_DB: Optional[DBManager] = None
_MODEL: Optional[PredictWrapper] = None
_ONNX_MODEL: Optional[ONNXUtils] = None


def get_db() -> DBManager:
    global _DB
    if not _DB:
        _DB = DBManager()
    return _DB


def get_onnx() -> ONNXUtils:
    global _ONNX_MODEL
    if not _ONNX_MODEL:
        _ONNX_MODEL = ONNXUtils()
    return _ONNX_MODEL


def get_model() -> PredictWrapper:
    global _MODEL
    if _MODEL is None:
        if not os.path.isfile(MODEL_PATH):  # échec immédiat, sans construire un modèle de 15 M de paramètres pour rien
            raise ModelLoadError(f"Fichier du modèle introuvable : {MODEL_PATH}")
        configure_torch_threads()
        tokenizer = BertTokenizer.from_pretrained(TOKENIZER_PATH)
        model = ContextGuardModel(
            vocab_size=tokenizer.vocab_size,
            d_model=128, max_seq_len=128,
            num_heads=4, feed_forward_factor=4,
            dropout=0.2, num_layer=3, num_classe=4,
        )
        model.load(MODEL_PATH)  # lève ModelLoadError : rien n'est mis en cache, la prochaine requête réessaie
        model.eval()
        _MODEL = PredictWrapper(tokenizer, model)
    return _MODEL


# ═══════════════════════════════════════════════════════════
# Vérifications
# ═══════════════════════════════════════════════════════════

def verify_username_is_avalable(name: str) -> bool:
    """``True`` si aucun utilisateur de ce nom n'existe en base."""
    try:
        db = get_db()
        users = db.get_user_by_name(name)
        return not users["user"]
    except Exception as e:
        logger.error("Erreur dans verify_username_is_avalable :", str(e))
        return True


def verify_username(
    name: str,
    token: str,
    verify_exp: bool = True,
    verify_connect: bool = True,
) -> bool:
    """
    Vérifie qu'un utilisateur est légitime.

    Parameters
    ----------
    name : str
        Nom attendu.
    token : str
        JWT fourni par le client.
    verify_exp : bool, default True
        Contrôle l'expiration du JWT (mettre ``False`` pour le refresh).
    verify_connect : bool, default True
        - ``True``  → exige en plus que l'utilisateur soit en session (présent dans ``USERS``).
        - ``False`` → ne vérifie pas la session (suppression de compte, par exemple).
        Dans les deux cas le JWT est TOUJOURS vérifié : signature (``CONTEXTGUARD_JWT_SECRET``),
        ``sub == name`` et, si ``verify_exp``, expiration.
    """
    if verify_connect:
        if name not in USERS:
            raise HTTPException(
                status_code=status.HTTP_406_NOT_ACCEPTABLE,
                detail=VERIFY_CONNECT_ERROR,
            )

    sub = verify_token(token, get_jwt_secret(), verify_exp=verify_exp)
    if sub != name:
        raise HTTPException(
            status_code=status.HTTP_406_NOT_ACCEPTABLE,
            detail=TOKEN_USURPATION_DETAIL,
        )
    return True


def verify_for_refresh(name: str, token: str) -> dict:
    """Valide un token pour /refresh_token : signature, expiré depuis < marge, session < durée max, sujet == name.
    Retourne les claims (dont auth_time à recopier dans le nouveau token)."""
    from contextguard._vendor.jwt_utils import verify_token_for_refresh
    claims = verify_token_for_refresh(token, get_jwt_secret())
    if claims["sub"] != name:
        raise HTTPException(
            status_code=status.HTTP_406_NOT_ACCEPTABLE,
            detail=TOKEN_USURPATION_DETAIL,
        )
    return claims
