#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 09:39:02 2026

@author: hounsousamuel

Limiteur de débit (slowapi). La clé qui identifie un client est son adresse IP.

POURQUOI LA FONCTION client_key
    Derrière un reverse proxy (nginx, Traefik, passerelle Obsidian), l'adresse vue par l'API est celle du PROXY pour tout
    le monde : un seul attaquant épuisait le quota de tous les utilisateurs. On sait lire l'en-tête X-Forwarded-For,
    mais SEULEMENT si la connexion vient d'un proxy déclaré de confiance : sinon n'importe qui pourrait écrire
    « X-Forwarded-For: 1.2.3.4 » et changer d'identité à chaque requête pour contourner la limite.

CONFIGURATION
    TRUSTED_PROXIES="10.0.0.5,172.17.0.1"   (adresses des proxys ; vide par défaut = comportement d'avant)
"""

import os
from slowapi import Limiter
from slowapi.util import get_remote_address


def _trusted_proxies() -> set:
    return {p.strip() for p in os.environ.get("TRUSTED_PROXIES", "").split(",") if p.strip()}


def client_key(request) -> str:
    """IP du client : celle de la connexion, ou (si elle vient d'un proxy de confiance) la dernière IP de
    X-Forwarded-For qui n'est pas elle-même un proxy de confiance (les proxys ajoutent à DROITE ; la gauche est
    écrite par le client et ne vaut rien)."""
    direct = get_remote_address(request)
    trusted = _trusted_proxies()
    if direct not in trusted:
        return direct
    chain = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",") if p.strip()]
    for ip in reversed(chain):
        if ip not in trusted:
            return ip
    return direct


limiter = Limiter(key_func=client_key)
