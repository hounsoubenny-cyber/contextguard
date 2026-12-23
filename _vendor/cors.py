#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 05:55:33 2026

@author: hounsousamuel

CORS et contrôle d'Origin partagés par toutes les APIs Obsidian Hive.

Pourquoi ce module
------------------
- Une seule source de vérité pour les origines autorisées (plus de ["*"] recopié dans chaque app).
- allow_credentials reste à False : le front s'authentifie par l'en-tête Authorization, sans cookies.
  Avec ["*"] + credentials=True, Starlette renvoie l'Origin de l'appelant tel quel : n'importe quel site
  web peut alors appeler l'API depuis le navigateur de l'utilisateur.
- Les WebSockets ne sont PAS protégés par le CORS : le navigateur envoie bien l'en-tête Origin, mais
  c'est au serveur de le vérifier (reject_foreign_ws_origin).

Configuration
-------------
Variable d'environnement OBSIDIAN_ALLOWED_ORIGINS : origines séparées par des virgules, par exemple
"https://hive.mondomaine.com,http://192.168.1.20:3000".
Absente ou vide = origines de développement du front (localhost et 127.0.0.1, ports 3000 et 3001).
La valeur "*" est acceptée (choix explicite) mais déconseillée.
"""

import os
from threading import RLock
from contextguard._vendor.logger import get_logger
from contextguard._vendor.cors_env import ENV_ALLOWED_ORIGINS
from typing import Iterable, Optional

DEFAULT_DEV_ORIGINS = (
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:3001",
    "http://127.0.0.1:3001",
)

_log = get_logger("modules_utils.cors")
_lock = RLock()
_server_origins: set[str] = set()

def _normalize(origin: str) -> str:
    return origin.strip().rstrip("/").lower()


def register_server_origins(origins: Iterable[str]) -> list[str]:
    """Mémorise les origines sous lesquelles CE serveur est ouvert, et les renvoie.

    Le contrôle d'Origin des WebSockets (reject_foreign_ws_origin) n'a pas de paramètre `extra` : sans cette mémoire, il
    refuserait la page servie par le serveur lui-même.
    """
    origins = list(origins)
    with _lock:
        _server_origins.update(_normalize(o) for o in origins if _normalize(o))
    return origins


def get_allowed_origins(env_key: str = ENV_ALLOWED_ORIGINS, extra: Iterable[str] = ()) -> list[str]:
    """Origines autorisées : variable d'environnement (sinon origines de dev du front), origines du serveur, puis extra.
    Ne modifie jamais os.environ.
    """
    raw = os.environ.get(str(env_key), "")
    origins = [_normalize(o) for o in raw.split(",") if o.strip()] or list(DEFAULT_DEV_ORIGINS)
    with _lock:
        registered = sorted(_server_origins)
    for o in [*registered, *extra]:
        n = _normalize(o)
        if n and n not in origins:
            origins.append(n)
    return origins


# Adresses qui ne sont pas des origines utilisables par un navigateur (« écoute partout »).
_WILDCARD_HOSTS = ("", "0.0.0.0", "::", "[::]")
_DEFAULT_PORTS = {"http": 80, "https": 443}


def server_origins(host: Optional[str], port: Optional[int], scheme: str = "http") -> list[str]:
    """Origines (scheme://host:port) sous lesquelles le serveur lui-même peut être ouvert.

    Pourquoi : localhost et 127.0.0.1 sont deux origines DIFFÉRENTES pour un navigateur. Si la page
    est ouverte sur http://127.0.0.1:8000 mais appelle l'API sur http://localhost:8000, la requête est
    "cross-origin" et le préflight OPTIONS reçoit un 400 tant que l'origine n'est pas autorisée.

    Retourne toujours localhost et 127.0.0.1, plus `host` s'il est précis. Un host "0.0.0.0" ou "::"
    (écoute sur toutes les interfaces) n'est jamais une origine : on l'ignore.
    Le port par défaut (80 en http, 443 en https) est omis, comme le fait le navigateur.
    À passer à get_allowed_origins(extra=...).
    """
    hosts = ["localhost", "127.0.0.1"]
    clean = (host or "").strip()
    if clean.lower() not in _WILDCARD_HOSTS and clean.lower() not in hosts:
        hosts.append(clean)  # pas de doublon si host vaut déjà localhost ou 127.0.0.1
    show_port = port is not None and port != _DEFAULT_PORTS.get(scheme)
    suffix = f":{port}" if show_port else ""
    return [f"{scheme}://{h}{suffix}" for h in hosts]


def origin_allowed(origin: Optional[str], allowed: Optional[Iterable[str]] = None) -> bool:
    """True si l'origine est autorisée.

    Pas d'en-tête Origin = client non navigateur (agent, curl, tests) : autorisé, car le contrôle
    d'Origin ne vise que les navigateurs, qui l'envoient toujours.
    """
    if not origin:
        return True
    allowed_list = list(get_allowed_origins() if allowed is None else allowed)
    return "*" in allowed_list or _normalize(origin) in allowed_list


async def reject_foreign_ws_origin(websocket) -> bool:
    """À appeler au début d'un handler WebSocket, AVANT accept().

    Renvoie True si la connexion a été refusée (le handler doit alors faire `return`).
    Fermer avant accept() fait répondre 403 au handshake.
    """
    origin = websocket.headers.get("origin")
    if origin_allowed(origin):
        return False
    _log.warning("WebSocket refusé : origine non autorisée %r", origin)
    await websocket.close(code=1008)
    return True
