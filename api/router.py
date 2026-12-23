#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 09:16:09 2026

@author: hounsousamuel
"""

import os, sys
sys.path.insert(1, os.path.dirname(os.path.abspath(os.path.join(__file__, "..", ".."))))

import bcrypt
import asyncio
from datetime import datetime, timezone
from collections import Counter
from fastapi.responses import JSONResponse
from fastapi import APIRouter, HTTPException, status, Request

from contextguard._vendor.limiter import limiter
from contextguard.api.models import (
    LoginData, AnalyseRequest, RefreshData, Data,
    DeleteAccountData, LogoutData
)
from contextguard.api.state import (
    make_session_secrets,
    get_db, get_model, get_onnx,
    verify_username, verify_for_refresh, USERS, SESSION_TTL,
    verify_username_is_avalable,
)
from contextguard.api.utils import (
    USERNAME_NOT_AVAILABLE_REASON,
    USER_NOT_REGISTERED_REASON,
    VERIFY_CONNECT_ERROR
)
from contextguard.model.model_guard import ModelLoadError
from contextguard.api.config import (
    LIMITE as limite, MATCH, ONNX_PATH, USE_ONNX,
    get_jwt_secret, MAX_PROMPTS_PER_REQUEST, MAX_PROMPT_CHARS,
)
from contextguard.contextguard_utils.utils import (
    FernetManager, checkpw, hashpw,
)
from contextguard.contextguard_utils.jwt_utils import create_token
from contextguard._vendor.logger import get_logger

logger = get_logger("contextguard")


router = APIRouter()


async def _require_password(entry, password: str) -> None:
    """401 si le mot de passe est faux. Sans bcrypt tant que la session porte son empreinte HMAC."""
    ok = entry.check_password(password)
    if ok is None:  # session sans empreinte (ne devrait plus arriver) : repli sur bcrypt, dans un thread
        ok = await asyncio.to_thread(checkpw, password, hashed=entry.password_hash)
    if not ok:
        raise HTTPException(detail="Mot de passe incorrect !", status_code=status.HTTP_401_UNAUTHORIZED)






# ═══════════════════════════════════════════════════════════
# /login
# ═══════════════════════════════════════════════════════════

@router.post("/login")
@limiter.limit(f"{limite}/minute")
async def login(request: Request, login_data: LoginData):
    try:
        name = login_data.username
        password = login_data.password
        connect = login_data.connect
        db = get_db()

        # ── Création de compte ────────────────────────────
        if not connect:
            if not await asyncio.to_thread(verify_username_is_avalable, name):
                return JSONResponse({
                    "state": "Unknown",
                    "success": False,
                    "username": name,
                    "reason": USERNAME_NOT_AVAILABLE_REASON,
                    "salt": "",
                    "token": "",
                }, status_code=status.HTTP_200_OK)

            salt = FernetManager._gen_salt().decode()
            password_hash = await asyncio.to_thread(hashpw, password)

            result = await asyncio.to_thread(db.add_user, username=name, password=password_hash, salt=salt)
            if not result["success"]:
                raise HTTPException(
                    detail=f"Erreur serveur : {result['error']}",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                )

            secrets = await asyncio.to_thread(make_session_secrets, password, salt)
            USERS.set(name, salt, password_hash, ttl=SESSION_TTL, secrets=secrets)

            return JSONResponse({
                "state": "new user",
                "username": name,
                "success": True,
                "reason": "",
                "salt": salt,
                "token": create_token(
                    {"username": name},
                    key=get_jwt_secret(),
                ),
            })

        # ── Connexion ─────────────────────────────────────
        result = await asyncio.to_thread(db.get_user_by_name, name)
        if result["error"]:
            raise HTTPException(
                detail=f"Erreur serveur : {result['error']}",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        if not (result["user"] and result["success"]):
            return JSONResponse({
                "state": "Unknown",
                "success": False,
                "reason": USER_NOT_REGISTERED_REASON,
                "salt": "",
                "token": "",
            })

        user = result["user"][0]
        if not await asyncio.to_thread(checkpw, password, hashed=user.password):
            raise HTTPException(
                detail="Mot de passe incorrect !",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )
        if not user.salt:
            raise HTTPException(
                detail="Salt manquant en base — veuillez recréer le compte.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        secrets = await asyncio.to_thread(make_session_secrets, password, user.salt)
        USERS.set(name, user.salt, user.password, ttl=SESSION_TTL, secrets=secrets)

        return JSONResponse({
            "state": "old user",
            "username": name,
            "success": True,
            "reason": "",
            "salt": user.salt,  
            "token": create_token(
                {"username": name},
                key=get_jwt_secret(),
            ),
        })

    except HTTPException:
        raise
        
    except Exception as e:
        logger.error("Erreur dans la route login :", str(e))
        raise HTTPException(
            detail="Erreur dans login",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


# ═══════════════════════════════════════════════════════════
# /health
# ═══════════════════════════════════════════════════════════

@router.post("/health")
@limiter.limit(f"{limite}/minute")
async def health(request: Request, data: Data):
    try:
        name = data.username
        password = data.password
        token = data.token
        verify_connect = data.verify_connect

        verify_username(name, token, verify_connect=verify_connect)

        entry = USERS.get(name)
        if entry is None:
            raise HTTPException(
                detail=VERIFY_CONNECT_ERROR,
                status_code=status.HTTP_401_UNAUTHORIZED,
            )
        await _require_password(entry, password)

        db = get_db()
        result = await asyncio.to_thread(db.get_user_by_name, name)
        if not (result["success"] and result["user"]):
            raise HTTPException(
                detail=USER_NOT_REGISTERED_REASON,
                status_code=status.HTTP_401_UNAUTHORIZED,
            )
        stats = await asyncio.to_thread(db.get_label_counts, result["user"][0].id)

        return JSONResponse({
            "history": {},  # plus aucun prompt conservé ; clé gardée pour le frontend et le SDK
            "username": name,
            "num_analyse": sum(stats.values()),
            "stats": stats,
        })

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Erreur dans la route health :", str(e))
        raise HTTPException(
            detail="Erreur dans health",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


# ═══════════════════════════════════════════════════════════
# /analyse
# ═══════════════════════════════════════════════════════════

@router.post("/analyse")
@limiter.limit(f"{limite + 20}/minute")
async def analyse(request: Request, analyse_data: AnalyseRequest):
    try:
        name = analyse_data.username
        password = analyse_data.password
        token = analyse_data.token
        verify_connect = analyse_data.verify_connect

        verify_username(name, token, verify_connect=verify_connect)

        entry = USERS.get(name)
        if entry is None:
            raise HTTPException(
                detail=VERIFY_CONNECT_ERROR,
                status_code=status.HTTP_401_UNAUTHORIZED,
            )
        await _require_password(entry, password)

        prompts = analyse_data.prompts
        thresholds = analyse_data.thresholds

        if not isinstance(prompts, list):
            prompts = [prompts]
        if not isinstance(thresholds, list):
            thresholds = [thresholds] * len(prompts)
        elif len(thresholds) == 1 and len(prompts) > 1:
            thresholds = thresholds * len(prompts)  # un seul seuil : valable pour tous
        thresholds = [th if 0 <= th <= 1 else 0.5 for th in thresholds]

        # Entrées validées AVANT tout calcul. Avant, un `thresholds` plus court que `prompts` faisait
        # disparaître en silence les prompts en trop (ni analysés, ni dans la réponse).
        if len(thresholds) != len(prompts):
            raise HTTPException(
                detail="THRESHOLDS_LENGTH_MISMATCH",
                status_code=422,
            )
        if len(prompts) > MAX_PROMPTS_PER_REQUEST:
            raise HTTPException(
                detail="TOO_MANY_PROMPTS",
                status_code=422,
            )
        if any(len(p) > MAX_PROMPT_CHARS for p in prompts):
            raise HTTPException(
                detail="PROMPT_TOO_LARGE",
                status_code=413,
            )

        # Le premier appel charge le modèle (plusieurs secondes) : hors de la boucle asyncio.
        model = await asyncio.to_thread(get_model)

        # L'inférence (torch + regex) est du calcul pur : dans un thread, sinon elle bloque la boucle asyncio,
        # donc TOUTE la plateforme (chat, WebSocket, jobs) pendant l'analyse.
        onnx = (get_onnx(), ONNX_PATH) if USE_ONNX else None
        verdicts = await asyncio.to_thread(model.analyse_texts, prompts, thresholds, onnx)

        results = {}
        counts = Counter()
        for prompt, th, v in zip(prompts, thresholds, verdicts):
            results[prompt] = {"threshold": th, "threashold": th}
            if v.source == "error":
                results[prompt]["label"] = "error"
                results[prompt]["prob"] = 1.0
            else:
                label = MATCH[v.label_idx]
                results[prompt]["label"] = label
                results[prompt]["prob"] = v.prob
                results[prompt]["source"] = v.source          # "rule" ou "model"
                results[prompt]["truncated"] = v.truncated    # True : une partie du texte n'a pas été analysée
                counts[label] += 1

        db = get_db()
        db_result = await asyncio.to_thread(db.get_user_by_name, name)
        if db_result["success"] and db_result["user"]:
            db_result = await asyncio.to_thread(db.add_label_counts, db_result["user"][0].id, counts)
        else:
            db_result = {"success": False}

        return JSONResponse({
            "result": results,
            "history_update_with_success": db_result["success"],
        })

    except HTTPException:
        raise
        
    except ModelLoadError as e:
        logger.error("Modèle ContextGuard indisponible :", str(e))
        raise HTTPException(
            detail="MODEL_UNAVAILABLE",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    except Exception as e:
        logger.error("Erreur dans la route analyse :", str(e))
        raise HTTPException(
            detail="Erreur dans analyse",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


# ═══════════════════════════════════════════════════════════
# /refresh_token
# ═══════════════════════════════════════════════════════════

@router.post("/refresh_token")
async def _refresh_token(request: Request, data: RefreshData):
    try:
        claims = verify_for_refresh(data.username, data.token)
        return {
            "token": create_token(
                {"username": data.username},
                key=get_jwt_secret(),
                auth_time=claims.get("auth_time", claims.get("iat")),
            ),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Erreur dans refresh_token :", str(e))
        raise HTTPException(
            detail="Erreur dans refresh_token",
            status_code=status.HTTP_400_BAD_REQUEST,
        )

# ═══════════════════════════════════════════════════════════
# /logout
# ═══════════════════════════════════════════════════════════

@router.post("/logout")
@limiter.limit(f"{limite}/minute")
async def logout(request: Request, data: LogoutData):
    """
    Révoque la session serveur d'un utilisateur.

    - Vérifie la signature du JWT (mais pas son expiration — un token
      fraîchement expiré peut quand même être révoqué).
    - Purge l'entrée correspondante dans ``USERS``.

    Idempotent : un logout sur une session déjà purgée renvoie succès.
    """
    try:
        # Vérifie que le token est bien signé pour ce username
        try:
            verify_username(
                name=data.username, token=data.token,
                verify_exp=False, verify_connect=False,
            )
        except HTTPException:
            raise

        # Purge la session
        USERS.delete(data.username)

        return JSONResponse({
            "success": True,
            "username": data.username,
            "message": "Session révoquée.",
        })

    except HTTPException:
        raise
        
    except Exception as e:
        logger.error("Erreur dans logout :", str(e))
        raise HTTPException(
            detail="Erreur dans logout",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


# ═══════════════════════════════════════════════════════════
# /delete_account
# ═══════════════════════════════════════════════════════════

@router.post("/delete_account")
@limiter.limit(f"{limite}/minute")
async def delete_account(request: Request, data: DeleteAccountData):
    """
    Supprime définitivement le compte d'un utilisateur.

    Sécurité :
    - Vérifie la signature du JWT.
    - Vérifie aussi le mot de passe.
    - Purge la session du cache.
    - Supprime la ligne en DB.

    ⚠️  Opération **irréversible**. Toute la donnée (historique inclus)
    est perdue.
    """
    try:
        name = data.username
        password = data.password
        token = data.token

        # 1. Token valide ?
        verify_username(name, token, verify_connect=False)

        # 2. Récupère l'utilisateur en DB
        db = get_db()
        result = await asyncio.to_thread(db.get_user_by_name, name)
        if result["error"]:
            raise HTTPException(
                detail=f"Erreur serveur : {result['error']}",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        if not (result["user"] and result["success"]):
            raise HTTPException(
                detail=USER_NOT_REGISTERED_REASON,
                status_code=status.HTTP_401_UNAUTHORIZED,
            )
        user = result["user"][0]

        # 3. Vérifie le password
        if not await asyncio.to_thread(checkpw, password, hashed=user.password):
            raise HTTPException(
                detail="Mot de passe incorrect !",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )

        # 4. Purge la session
        USERS.delete(name)

        # 5. Supprime en DB
        del_result = await asyncio.to_thread(db.delete_user_by_name, name)
        if not del_result["success"]:
            raise HTTPException(
                detail=f"Erreur suppression : {del_result['error']}",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        return JSONResponse({
            "success": True,
            "username": name,
            "message": "Compte supprimé.",
        })

    except HTTPException:
        raise
        
    except Exception as e:
        logger.error("Erreur dans delete_account :", str(e))
        raise HTTPException(
            detail="Erreur dans delete_account",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
        

@router.get("/salt")
@limiter.limit(f"{limite}/minute")
def _get_salt(request: Request):
    return {
        "salt": bcrypt.gensalt().decode(),
        "datetime": datetime.now(timezone.utc)
    }